; GPU model initialization, native weight staging and QMD construction.
; Model parameters and tensor spans come from GGUF or the ASMBIN v2 header.
; Decode and batched prefill share a head-major persistent KV cache.

bits 64
default rel

%include "constants.inc"
%include "gguf_consts.inc"
extern gg_parse, gg_upload, gg_layer_tensors, gg_has_norm, gg_has_bias, gg_arch
extern gg_weights_size, gg_layers_offset, gg_norm_offset, gg_output_offset
extern k_matvec_128, k_swiglu_128
extern k_matvec_swiglu_q8_0
%include "nvrm_consts.inc"

%define GPU_ALLOC_SYSMEM    1
%define GPU_ALLOC_CPU       2
%define GPU_ALLOC_CONTIG    4
%define GPU_ALLOC_LOW_VA    8
%define GPU_ALLOC_WC        16

; --- Shared symbols (tokenizer.asm, math.asm, syscalls.asm) ---
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_mmap_file
extern sys_mmap_anon
extern sys_munmap
extern init_rope_freqs
extern compute_rope_cs

; --- NVRM & SM86 SASS symbols ---
extern g_gpu
extern gpu_init
extern gpu_alloc
extern gpu_submit_compute
extern gpu_wait_u64
extern gpu_fill_qmd_base
extern gpu_dma_copy
extern sys_print_hex64
extern sys_write_str

extern sass_kernels_start
extern sass_kernels_end
extern k_embed_dequant
extern k_rmsnorm
extern k_matvec_q8_0
extern k_rmsnorm_matvec_q8_0
extern k_matvec_q8_0_4w
extern k_rmsnorm_matvec_swiglu_q8_0
extern k_fused_qk_rope_gqa_bias, k_fused_qk_rope_gqa_bias_f16
extern k_fused_qk_rope_gqa, k_fused_qk_rope_gqa_f16
extern k_argmax_p1
extern k_argmax_p2
extern k_embed_batch
extern k_rmsnorm_quant_q8_batch
extern k_quant_q8_batch
extern k_swiglu_quant_q8_batch
extern k_gemm_imma_q8_0
extern k_gemm_imma_16x16_sk4_q8_0
extern k_qk_norm_rope_kv_batch_bias, k_qk_norm_rope_kv_batch_bias_f16
extern k_qk_norm_rope_kv_batch, k_qk_norm_rope_kv_batch_f16
extern k_causal_gqa_batch, k_causal_gqa_batch_f16
extern k_causal_gqa_hmma_batch, k_causal_gqa_hmma_batch_f16
extern k_copy_last_x

; --- GPU Model State (g_gmod) ---
%define GMOD_VRAM_WEIGHTS   0
%define GMOD_VRAM_EMB       8
%define GMOD_VRAM_LAYERS    16
%define GMOD_VRAM_FNORM     24
%define GMOD_VRAM_CODE      32
%define GMOD_VRAM_ACTS      40
%define GMOD_VRAM_ROPE_COS  48
%define GMOD_VRAM_ROPE_SIN  56
%define GMOD_VRAM_KCACHE    64
%define GMOD_VRAM_VCACHE    72
%define GMOD_SYS_CTRL       80      ; low-VA sysmem (state, sem, pushbufs, prompt_ids, QMDs, chains)
%define GMOD_STATE_VA       88      ; +0x00000: {tok, pos, out_tok, pad, B, start_pos, B_pad}
%define GMOD_SEM_VA         96      ; +0x00100: u64 sem_done
%define GMOD_PB_PREFILL_VA  104     ; +0x00200
%define GMOD_PB_DECODE_VA   112     ; +0x00300
%define GMOD_QMDS_VA        120     ; slot i starts at base + i * 1024
%define GMOD_PB_PREF_DW     128     ; u32 dwords in pb_prefill
%define GMOD_PB_DEC_DW      132     ; u32 dwords in pb_decode
%define GMOD_PB_BP_DW       136     ; u32 dwords in pb_bp (batched prefill, no logits)
%define GMOD_PB_BPL_DW      140     ; u32 dwords in pb_bpl (batched prefill + logits)
%define GMOD_SEQ_COUNTER    144     ; u64 monotonic semaphore seq
; Activation buffer VAs (inside vram_acts)
%define GMOD_VA_X           152
%define GMOD_VA_XB          160
%define GMOD_VA_Q           168
%define GMOD_VA_K           176
%define GMOD_VA_V           184
%define GMOD_VA_ATT_OUT     192
%define GMOD_VA_GATE        200
%define GMOD_VA_UP          208
%define GMOD_VA_LOGITS      216
%define GMOD_STAGE_VA       224     ; 16 MiB sysmem staging for DMA upload / logits readback
%define GMOD_NUM_QMDS_PREF  232     ; u32
%define GMOD_NUM_QMDS_DEC   236     ; u32
%define GMOD_ATT_SCALE      240     ; f32 (1/sqrt(head_dim))
%define GMOD_GQA_RECIP      244     ; u32 ceil(65536 / query heads per KV head)
%define GMOD_INV_DIM        248     ; f32 (1/dim)
%define GMOD_INV_HDIM       252     ; f32 (1/head_dim)
%define GMOD_KV_HEAD_STRIDE 256     ; u32 (max_seq * head_dim * 4)
%define GMOD_LAYER_KV_BYTES 264     ; u64 (n_kv_heads * max_seq * head_dim * 4)
%define GMOD_TAIL_FLAG_VA   272     ; +0x00180: u64 tail completion flag for DEPENDENT_QMD0 chain
%define GMOD_CHAIN_PREF_VA  280     ; packed 256B chained QMDs for single-tok prefill
%define GMOD_CHAIN_DEC_VA   288     ; packed 256B chained QMDs for single-tok decode
; Batched Tensor Core (IMMA.16832) Prefill buffers & graphs:
%define GMOD_VRAM_PREFILL   296
%define GMOD_VA_PX          304
%define GMOD_VA_PQKV        312
%define GMOD_VA_PATT        320
%define GMOD_VA_PGU         328
%define GMOD_VA_PX_Q8       336
%define GMOD_VA_PX_SC       344
%define GMOD_PROMPT_IDS_VA  352     ; +0x01000: u32[512] prompt token IDs
%define GMOD_PB_BP_VA       360     ; +0x00400: batched prefill pb (no logits)
%define GMOD_PB_BPL_VA      368     ; +0x00500: batched prefill pb (+ logits/argmax)
%define GMOD_CHAIN_BP_VA    376     ; packed batched prefill chain (no logits)
%define GMOD_CHAIN_BPL_VA   384     ; packed batched prefill chain (+ logits)
%define GMOD_NUM_QMDS_BP    392     ; u32 (e.g. 281)
%define GMOD_NUM_QMDS_BPL   396     ; u32 (e.g. 286)
%define GMOD_SIZE           416

%define MAX_PREFILL_CHUNK   512
%define BATCH_PREFETCH_BYTES 16384
section .bss
alignb 8
bp_slot_base: resq 1
output_va: resq 1
argmax_scratch: resq 1
gqa_group: resd 1
gqa_pair: resd 1
global kv_fp16
kv_fp16: resd 1
%define QMD_SLOT_BYTES      1024    ; 256B QMD + 768B cbuf0 (aligned 256B)
%define STAGE_CHUNK_BYTES   (16 << 20)

; Helper macro: align reg up to 64 / 256 bytes
%macro ALIGN64 1
    add     %1, 63
    and     %1, -64
%endmacro

%macro ALIGN256 1
    add     %1, 255
    and     %1, -256
%endmacro

section .bss
alignb 64
global g_ctx
g_ctx:          resb CTX_SIZE
alignb 64
global g_gmod
g_gmod:         resb GMOD_SIZE

section .rodata
align 4
f_one_const:    dd 0x3f800000           ; 1.0f

section .text
global gpu_model_init
global gpu_forward
global gpu_prefill_batch
global gpu_read_logits

; ----------------------------------------------------------------------------
; Internal helper: dma_upload_cpu_to_vram(rdi = dst_vram_va, rsi = src_cpu_ptr, rdx = bytes)
; Streams via 16 MiB sysmem staging buffer + Ampere Copy Engine (0xC7B5)
; ----------------------------------------------------------------------------
dma_upload_cpu_to_vram:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; dst_vram
    mov     r13, rsi                    ; src_cpu
    mov     r14, rdx                    ; remaining
    lea     rbx, [rel g_gmod]
    mov     r15, [rbx + GMOD_STAGE_VA]
.lp:
    test    r14, r14
    jz      .done
    mov     rax, r14
    cmp     rax, STAGE_CHUNK_BYTES
    jbe     .sz_ok
    mov     rax, STAGE_CHUNK_BYTES
.sz_ok:
    push    rax
    ; Fast qword memcpy CPU -> staging sysmem
    mov     rdi, r15
    mov     rsi, r13
    mov     rcx, rax
    shr     rcx, 3
    rep     movsq
    mov     rcx, rax
    and     rcx, 7
    rep     movsb
    sfence

    pop     rdx                         ; chunk size
    push    rdx
    mov     rdi, r12                    ; dst_vram
    mov     rsi, r15                    ; src_staging
    call    gpu_dma_copy
    pop     rax

    add     r12, rax
    add     r13, rax
    sub     r14, rax
    jmp     .lp
.done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: get_kernel_va(rdi = kernel_sym_cpu_addr) -> rax = vram_code_va
; ----------------------------------------------------------------------------
get_kernel_va:
    lea     rcx, [rel sass_kernels_start]
    sub     rdi, rcx
    lea     rcx, [rel g_gmod]
    mov     rax, [rcx + GMOD_VRAM_CODE]
    add     rax, rdi
    ret

; ----------------------------------------------------------------------------
; Internal helper: patch_qmd_kernel(rdi = qmd_ptr, rsi = prog_va, edx = grid_x,
;                                   ecx = grid_y, r8d = dw17, r9d = dw18, r10d = dw20)
; Dynamically patches kernel VA, prefetch, grid_x/y, shmem, block_x & regs in a
; packed batched-prefill QMD. Preserves all regs except rax!
; ----------------------------------------------------------------------------
patch_qmd_kernel:
    mov     [rdi + 48*4], esi
    mov     rax, rsi
    shr     rax, 32
    and     eax, 0x1ffff
    mov     [rdi + 49*4], eax
    mov     rax, rsi
    shr     rax, 8
    mov     [rdi + 8*4], eax
    shr     rax, 32
    and     eax, 0x1ff
    or      eax, ((BATCH_PREFETCH_BYTES >> 8) << 9) | (QMD_SASS_SM86 << 24)
    mov     [rdi + 51*4], eax
    mov     [rdi + 12*4], edx
    mov     [rdi + 13*4], ecx
    mov     [rdi + 17*4], r8d
    mov     [rdi + 18*4], r9d
    mov     [rdi + 20*4], r10d
    ret

; ----------------------------------------------------------------------------
; Internal helper: alloc_qmd_slot(rdi = slot_idx, rsi = kernel_sym, rdx = grid_x,
;                                 rcx = block_x, r8d = regs, r9d = shmem)
; -> rax = qmd_ptr, rdx = cbuf0_ptr (qmd_ptr + 256)
; ----------------------------------------------------------------------------
alloc_qmd_slot:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    push    rdi                         ; save raw slot_idx for SMEM carveout check
    mov     r12, rdx                    ; grid_x
    mov     r13, rcx                    ; block_x
    mov     r14d, r8d                   ; regs
    mov     r15d, r9d                   ; shmem

    ; Compute qmd_ptr = g_gmod.qmds_va + slot_idx * 1024
    shl     rdi, 10
    lea     rax, [rel g_gmod]
    add     rdi, [rax + GMOD_QMDS_VA]
    mov     rbx, rdi                    ; rbx = qmd_ptr

    ; Resolve kernel VRAM VA
    mov     rdi, rsi
    call    get_kernel_va
    mov     rsi, rax                    ; prog_va

    ; Call gpu_fill_qmd_base(qmd_ptr, prog_va, prog_sz, cbuf0_va=qmd+256, regs, shmem)
    ; Decode prefetches 4096 bytes. Batched kernels prefetch 8192 bytes.
    mov     rdx, 4096
    mov     rax, [rsp]
    cmp     rax, [bp_slot_base]
    jb      .slot_psz_ok
    mov     rdx, 8192
.slot_psz_ok:
    mov     rdi, rbx
    lea     rcx, [rbx + 256]
    mov     r8d, r14d
    mov     r9d, r15d
    call    gpu_fill_qmd_base

    ; Set grid_x (dw12) and block_x (dw18[31:16] | 0x30)
    mov     [rbx + 12*4], r12d
    mov     eax, r13d
    shl     eax, 16
    or      eax, 0x30
    mov     [rbx + 18*4], eax

    ; Batched prefill QMDs use uniform 64KB SMEM carveout (smem_cfg=17)
    ; for 3 CTAs/SM on 64x64 GEMM & 8 CTAs/SM on 16x64 GEMM, while decode stays 96KB L1 (smem_cfg=9)!
    pop     rdi
    cmp     rdi, [bp_slot_base]
    jb      .slot_cfg_done
    mov     eax, [rbx + 17*4]
    and     eax, ~(0x3f << 18)
    or      eax, (17 << 18)
    mov     [rbx + 17*4], eax
    mov     eax, [rbx + 20*4]
    and     eax, ~(0x3f << 17)
    or      eax, (17 << 17)
    mov     [rbx + 20*4], eax
.slot_cfg_done:

    mov     rax, rbx
    lea     rdx, [rbx + 256]
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Internal helper: bake_packed_chain(rdi = dst_chain_va, rsi = src_qmds_va,
;                                    edx = num_qmds, r8 = tail_flag_va)
; Packs 256B QMDs contiguously and links each parent -> child via Ampere
; hardware DEPENDENT_QMD0 (DW15 = child_va >> 8, DW16[4:0] = 0x13).
; Tail QMD enables RELEASE0 writing u64(1) to tail_flag_va with FE_SYSMEMBAR.
; ----------------------------------------------------------------------------
bake_packed_chain:
.lp:
    mov     ecx, 32
    rep     movsq                       ; copy 256B QMD; rdi now points at next packed child
    add     rsi, QMD_SLOT_BYTES - QMD_SIZE
    dec     edx
    jz      .tail
    mov     rax, rdi                    ; child_va
    shr     rax, 8
    mov     [rdi - QMD_SIZE + QMD_DEP0_PTR_OFF], eax
    and     dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], ~QMD_DEP0_MASK
    or      dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], QMD_DEP0_LINK
    jmp     .lp
.tail:
    and     dword [rdi - QMD_SIZE + QMD_DEP0_CTRL_OFF], ~QMD_DEP0_MASK
    mov     [rdi - QMD_SIZE + 24*4], r8d
    mov     rax, r8
    shr     rax, 32
    and     eax, 0xff
    or      eax, QMD_REL0_FLAGS_64B
    mov     [rdi - QMD_SIZE + 25*4], eax
    mov     qword [rdi - QMD_SIZE + 26*4], 1
    ret

; ----------------------------------------------------------------------------
; Internal helper: build_pushbuf(rdi = pb_ptr, rsi = chain_root_va) -> eax = dwords
; 6-dword (24-byte!) pushbuffer: invalidates global L1 once, kicks root QMD 0;
; Ampere CWD hardware chains all 169/173 QMDs autonomously and tail QMD RELEASE0
; writes u64(1) to tail_flag_va with FE_SYSMEMBAR!
; ----------------------------------------------------------------------------
build_pushbuf:
    mov     r8, rdi                     ; pb_ptr
    mov     rax, rsi                    ; chain_root_va
    shr     rax, 8                      ; root_va >> 8

    xor     ecx, ecx
    ; 1. Invalidate L1 global data cache once so kernels see fresh CPU-written state.{tok,pos}
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_GLOBAL_DATA_VAL
    inc     ecx

    ; 2. ONE root PCAS launch -> Ampere CWD chains all 169/173 QMDs autonomously!
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc     ecx

    mov     eax, ecx                    ; 6 dwords (24 bytes!)
    ret

; ----------------------------------------------------------------------------
; Internal helper: build_pushbuf_sked(rdi = pb_ptr, rsi = chain_root_va) -> eax = dwords
; 8-dword (32-byte) pushbuffer for dynamically-patched batched prefill QMD chains:
; invalidates L1 global data + SKED QMD cache (0x0298) before kicking root QMD 0!
; ----------------------------------------------------------------------------
build_pushbuf_sked:
    mov     r8, rdi
    mov     rax, rsi
    shr     rax, 8

    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_GLOBAL_DATA_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INVALIDATE_SKED_CACHES, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_PCAS_A, 1)
    inc     ecx
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_SEND_SIGNALING_PCAS2_B, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_PCAS_PREFETCH_SCHEDULE
    inc     ecx
    mov     eax, ecx                    ; 8 dwords (32 bytes!)
    ret

; ============================================================================
; int64 gpu_model_init(const char *asmbin_path, uint64 max_seq_override, uint32 gpu_idx)
; rdi = path, rsi = max_seq_override (0 = default 2048), edx = gpu_idx
; Returns 0 on success, negative error code on failure.
; ============================================================================
gpu_model_init:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    ; Stack locals: STAT_SIZE(144) + layer_ptrs(128) + align = 280 bytes (6*8 + 280 + 8 = 336, 16B aligned)
    sub     rsp, 280
    ; [rsp + 0..143] = struct stat
    ; [rsp + 144] = max_seq_override
    ; [rsp + 152] = gpu_idx
    ; [rsp + 160] = layer_idx l
    ; [rsp + 168] = qmd_slot_idx
    ; [rsp + 176] = p_in_norm (VRAM VA)
    ; [rsp + 184] = p_q_norm
    ; [rsp + 192] = p_k_norm
    ; [rsp + 200] = p_post_norm
    ; [rsp + 208] = p_qkv_proj
    ; [rsp + 216] = p_o_proj
    ; [rsp + 224] = p_gate_up_proj
    ; [rsp + 232] = p_down_proj
    ; [rsp + 240] = k_cache_l_va
    ; [rsp + 248] = v_cache_l_va

    mov     [rsp + 144], rsi
    mov     [rsp + 152], rdx

    lea     rbx, [rel g_ctx]
    lea     rbp, [rel g_gmod]

    ; 1. Open and mmap .asmbin read-only
    call    sys_openat_ro
    test    rax, rax
    js      .err_open
    mov     r13, rax                    ; fd

    mov     rdi, r13
    mov     rsi, rsp
    call    sys_fstat
    test    rax, rax
    js      .err_close
    mov     r14, [rsp + STAT_ST_SIZE]   ; file_size

    mov     rdi, r14
    mov     rsi, r13
    call    sys_mmap_file
    mov     r15, rax                    ; mmap_base
    mov     rdi, r13
    call    sys_close
    test    r15, r15
    js      .err_mmap

    ; 2. Validate .asmbin v2 (FP16 scales required for our SM86 Q8_0 FP16-scale kernels!)
    cmp     r14, 24
    jb      .err_hdr
    mov     [rbx+CTX_MMAP_BASE], r15
    mov     [rbx+CTX_MMAP_SIZE], r14
    cmp     dword [r15], GGUF_MAGIC
    jne     .asmbin
    mov     rdi,r15
    mov     rsi,r14
    call    gg_parse
    cmp     eax,-2
    je      .err_type
    test    eax,eax
    jnz     .err_hdr
    mov     rax,[rbx+CTX_MAX_SEQ]
    mov     rcx,[rsp+144]
    test    rcx,rcx
    jz      .arena
    cmp     rax,rcx
    cmova   rax,rcx
    mov     [rbx+CTX_MAX_SEQ],rax
    jmp     .arena
.asmbin:
    cmp     r14,112
    jb      .err_hdr
    mov     dword [gg_has_norm],1
    cmp     dword [r15 + HDR_MAGIC], ASMBIN_MAGIC
    jne     .err_hdr
    cmp     dword [r15 + HDR_VERSION], ASMBIN_VERSION_V2
    jne     .err_hdr

    mov     [rbx + CTX_MMAP_BASE], r15
    mov     [rbx + CTX_MMAP_SIZE], r14
    mov     dword [rbx + CTX_FP16_SCALES], 1
    mov     dword [rbx + CTX_SCALE_SHIFT], 4

    ; Parse header dims into g_ctx
    mov     eax, [r15 + HDR_DIM]
    mov     [rbx + CTX_DIM], rax
    mov     eax, [r15 + HDR_HIDDEN_DIM]
    mov     [rbx + CTX_HIDDEN_DIM], rax
    mov     eax, [r15 + HDR_N_LAYERS]
    mov     [rbx + CTX_N_LAYERS], rax
    mov     eax, [r15 + HDR_N_HEADS]
    mov     [rbx + CTX_N_HEADS], rax
    mov     eax, [r15 + HDR_N_KV_HEADS]
    mov     [rbx + CTX_N_KV_HEADS], rax
    mov     eax, [r15 + HDR_HEAD_DIM]
    mov     [rbx + CTX_HEAD_DIM], rax

    mov     rax, [rbx + CTX_N_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_Q_DIM], rax
    mov     rax, [rbx + CTX_N_KV_HEADS]
    imul    rax, [rbx + CTX_HEAD_DIM]
    mov     [rbx + CTX_KV_DIM], rax

    mov     eax, [r15 + HDR_VOCAB_SIZE]
    mov     [rbx + CTX_VOCAB_SIZE], rax

    ; Cap max_seq to override (default 2048 if override == 0)
    mov     eax, [r15 + HDR_MAX_SEQ_LEN]
    mov     rcx, [rsp + 144]
    test    rcx, rcx
    jnz     .have_seq
    mov     ecx, 2048
.have_seq:
    cmp     rcx, rax
    ja      .use_hdr_seq
    mov     rax, rcx
.use_hdr_seq:
    mov     [rbx + CTX_MAX_SEQ], rax

    mov     rax, [r15 + HDR_LAYER_STRIDE]
    mov     [rbx + CTX_LAYER_STRIDE], rax
    mov     eax, [r15 + HDR_HT_MASK]
    mov     [rbx + CTX_HT_MASK], rax
    mov     eax, [r15 + HDR_EOS_1]
    mov     [rbx + CTX_EOS_1], rax
    mov     eax, [r15 + HDR_EOS_2]
    mov     [rbx + CTX_EOS_2], rax
    mov     eax, [r15 + HDR_RMS_EPS]
    mov     [rbx + CTX_RMS_EPS], eax
    mov     eax, [r15 + HDR_ROPE_THETA]
    mov     [rbx + CTX_ROPE_THETA], eax

    ; Tokenizer pointers (CPU mmap - used directly by shared/tokenizer.asm!)
    mov     rax, [r15 + HDR_OFF_TOKENIZER]
    add     rax, r15
    mov     rcx, [rax + TOKH_OFF_B2T]
    add     rcx, rax
    mov     [rbx + CTX_B2T_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_OFFSETS]
    add     rcx, rax
    mov     [rbx + CTX_TOK_OFFS_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_BYTES]
    add     rcx, rax
    mov     [rbx + CTX_TOK_BYTES_PTR], rcx
    mov     rcx, [rax + TOKH_OFF_HT]
    add     rcx, rax
    mov     [rbx + CTX_HT_PTR], rcx

.arena:
    mov     dword [rbx+CTX_FP16_SCALES],1
    mov     dword [rbx+CTX_SCALE_SHIFT],4
    ; Allocate prompt and generation arrays from the selected context.
    mov     rdi,[rbx+CTX_MAX_SEQ]
    lea     rdi,[rdi*8+4096]
    mov     [rbx+CTX_ARENA_SIZE],rdi
    call    sys_mmap_anon
    test    rax,rax
    js      .err_arena
    mov     [rbx+CTX_ARENA_BASE],rax
    mov     [rbx+CTX_BUF_PROMPT],rax
    mov     rcx,[rbx+CTX_MAX_SEQ]
    lea     rax,[rax+rcx*4]
    mov     [rbx+CTX_BUF_GEN],rax
    lea     rax,[rax+rcx*4+63]
    and     rax,-64
    mov     [rbx+CTX_BUF_INV_FREQ],rax
    lea     rcx,[rax+1024]
    mov     [rbx+CTX_BUF_COS],rcx
    lea     rcx,[rax+2048]
    mov     [rbx+CTX_BUF_SIN],rcx

    ; Precompute scalar constants in g_gmod
    ; inv_dim = 1.0f / dim, inv_hdim = 1.0f / head_dim, att_scale = 1.0f / sqrt(head_dim)
    vmovss  xmm1, [rel f_one_const]
    mov     rax, [rbx + CTX_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rbp + GMOD_INV_DIM], xmm2

    mov     rax, [rbx + CTX_HEAD_DIM]
    vcvtsi2ss xmm0, xmm0, rax
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rbp + GMOD_INV_HDIM], xmm2
    vsqrtss xmm0, xmm0, xmm0
    vdivss  xmm2, xmm1, xmm0
    vmovss  [rbp + GMOD_ATT_SCALE], xmm2

    ; A pair shares its KV tile for even group sizes. For odd sizes the CTA handles one head.
    mov     rax, [rbx + CTX_N_HEADS]
    xor     edx, edx
    div     qword [rbx + CTX_N_KV_HEADS]
    mov     [gqa_group],eax
    mov     ecx,2
    test    eax,1
    jz      .paired
    dec     ecx
.paired:
    mov     [gqa_pair],ecx
    mov     ecx,eax
    lea     eax,[rcx+65535]
    xor     edx,edx
    div     ecx
    mov     [rbp + GMOD_GQA_RECIP], eax

    ; kv_head_stride = max_seq * head_dim * 4
    mov     rax, [rbx + CTX_MAX_SEQ]
    imul    rax, [rbx + CTX_HEAD_DIM]
    shl     rax, 2
    cmp     dword [kv_fp16],0
    je      .kv_stride
    shr     rax,1
.kv_stride:
    mov     [rbp + GMOD_KV_HEAD_STRIDE], eax
    ; layer_kv_bytes = kv_head_stride * n_kv_heads
    imul    rax, [rbx + CTX_N_KV_HEADS]
    mov     rcx,rax
    dec     rcx
    shr     rcx,32
    jnz     .err_hdr
    mov     [rbp + GMOD_LAYER_KV_BYTES], rax

    ; 3. Initialize RTX 3090 via raw NVRM/UVM driver!
    mov     edi, [rsp + 152]
    call    gpu_init
    test    rax, rax
    js      .err_gpu

    ; 4. Allocate 16 MiB write-combined sysmem staging buffer (fast burst DMA upload!)
    mov     rdi, STAGE_CHUNK_BYTES
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_STAGE_VA], rax

    ; 5. Allocate VRAM for weights (off_embed .. file_size)
    ;    Fast path: try CPU WC mapping (ReBAR 32GB BAR1 -> ~80 ms direct memcpy!)
    ;    Fallback (256MB BAR1): pure VRAM + 16 MiB DMA Copy Engine streaming
    cmp     qword [gg_arch],0
    je      .asmbin_weights
    mov     rdi,[gg_weights_size]
    mov     esi,GPU_ALLOC_CPU | GPU_ALLOC_WC
    call    gpu_alloc
    mov     edx,1
    test    rax,rax
    jnz     .gg_vram
    xor     esi,esi
    mov     rdi,[gg_weights_size]
    call    gpu_alloc
    test    rax,rax
    jz      .err_alloc
    xor     edx,edx
.gg_vram:
    mov     [rbp+GMOD_VRAM_WEIGHTS],rax
    mov     [rbp+GMOD_VRAM_EMB],rax
    mov     rcx,[gg_layers_offset]
    add     rcx,rax
    mov     [rbp+GMOD_VRAM_LAYERS],rcx
    mov     rcx,[gg_norm_offset]
    add     rcx,rax
    mov     [rbp+GMOD_VRAM_FNORM],rcx
    mov     rcx,[gg_output_offset]
    add     rcx,rax
    mov     [output_va],rcx
    mov     rdi,rax
    mov     rsi,[rbp+GMOD_STAGE_VA]
    call    gg_upload
    jmp     .code
.asmbin_weights:
    mov     r12, [r15 + HDR_OFF_EMBED]
    mov     r13, r14
    sub     r13, r12                    ; weights_bytes = file_size - off_embed
    mov     rdi, r13
    mov     rsi, (GPU_ALLOC_CPU | GPU_ALLOC_WC)
    call    gpu_alloc
    test    rax, rax
    jnz     .weights_direct_copy

    mov     rdi, r13
    xor     esi, esi                    ; pure VRAM fallback
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_WEIGHTS], rax
    mov     [rbp + GMOD_VRAM_EMB], rax
    mov     rdi, rax
    lea     rsi, [r15 + r12]
    mov     rdx, r13
    call    dma_upload_cpu_to_vram
    mov     rax, [rbp + GMOD_VRAM_WEIGHTS]
    jmp     .weights_ptrs_done

.weights_direct_copy:
    mov     [rbp + GMOD_VRAM_WEIGHTS], rax
    mov     [rbp + GMOD_VRAM_EMB], rax
    ; Direct Write-Combining copy CPU -> GDDR6X over PCIe Gen4 ReBAR!
    mov     rdi, rax
    lea     rsi, [r15 + r12]
    mov     rcx, r13
    shr     rcx, 3
    rep     movsq
    mov     rcx, r13
    and     rcx, 7
    rep     movsb
    sfence
    mov     rax, [rbp + GMOD_VRAM_WEIGHTS]

.weights_ptrs_done:
    mov     [output_va],rax
    mov     rcx, [r15 + HDR_OFF_LAYERS]
    sub     rcx, r12
    add     rcx, rax
    mov     [rbp + GMOD_VRAM_LAYERS], rcx

    mov     rcx, [r15 + HDR_OFF_FINAL_NORM]
    sub     rcx, r12
    add     rcx, rax
    mov     [rbp + GMOD_VRAM_FNORM], rcx

.code:
    ; A QMD prefetch starts at the selected kernel, even near the end of
    ; the image. Cover the entire window across the following VRAM gap.
    lea     rdi,[rel sass_kernels_end]
    lea     rax,[rel sass_kernels_start]
    sub     rdi,rax
    add     rdi,BATCH_PREFETCH_BYTES
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_CODE], rax

    mov     rdi, rax
    lea     rsi, [rel sass_kernels_start]
    lea     rdx, [rel sass_kernels_end]
    sub     rdx, rsi
    call    dma_upload_cpu_to_vram

    ; 7. Precompute exact FP64->FP32 RoPE cos/sin tables [max_seq, head_dim/2] & upload to VRAM!
    mov     rdi, [rbx + CTX_BUF_INV_FREQ]
    mov     rsi, [rbx + CTX_HEAD_DIM]
    vmovss  xmm0, [rbx + CTX_ROPE_THETA]
    call    init_rope_freqs

    mov     r12, [rbx + CTX_HEAD_DIM]
    shr     r12, 1                      ; half_dim (64)
    mov     r13, [rbx + CTX_MAX_SEQ]
    imul    r13, r12
    shl     r13, 2                      ; table_bytes = max_seq * half_dim * 4 (e.g. 512 KiB)

    mov     rdi, r13
    shl     rdi, 1                      ; cos + sin together
    xor     esi, esi                    ; VRAM
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_ROPE_COS], rax
    lea     rcx, [rax + r13]
    mov     [rbp + GMOD_VRAM_ROPE_SIN], rcx

    ; Fill staging buffer with cos[0..max_seq-1] then sin[0..max_seq-1] using shared/math.asm!
    mov     r14, [rbp + GMOD_STAGE_VA]  ; staging cos base
    cmp     r13,STAGE_CHUNK_BYTES/2
    jbe     .rope_buffer
    lea     rdi,[r13*2]
    call    sys_mmap_anon
    test    rax,rax
    js      .err_arena
    mov     r14,rax
.rope_buffer:
    lea     r15, [r14 + r13]            ; staging sin base
    xor     r12d, r12d                  ; pos = 0
.rope_lp:
    cmp     r12, [rbx + CTX_MAX_SEQ]
    jae     .rope_upload
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shr     rcx, 1                      ; half_dim
    mov     rax, r12
    imul    rax, rcx
    shl     rax, 2                      ; pos * half_dim * 4
    lea     rdi, [r14 + rax]            ; cos_out
    lea     rsi, [r15 + rax]            ; sin_out
    mov     rdx, [rbx + CTX_BUF_INV_FREQ]
    mov     r8,  r12                    ; pos
    call    compute_rope_cs
    inc     r12
    jmp     .rope_lp

.rope_upload:
    sfence
    mov     rdi, [rbp + GMOD_VRAM_ROPE_COS]
    mov     rsi, r14
    mov     rdx, r13
    shl     rdx, 1
    cmp     r13,STAGE_CHUNK_BYTES/2
    ja      .large_rope
    call    gpu_dma_copy
    jmp     .rope_ready
.large_rope:
    call    dma_upload_cpu_to_vram
    mov     rdi,r14
    lea     rsi,[r13*2]
    call    sys_munmap
.rope_ready:

    ; Allocate activation buffers, argmax scratch and the persistent KV cache.
    mov     rdi,[rbx+CTX_DIM]
    add     rdi,[rbx+CTX_Q_DIM]
    add     rdi,[rbx+CTX_KV_DIM]
    add     rdi,[rbx+CTX_HIDDEN_DIM]
    shl     rdi,1
    add     rdi,[rbx+CTX_VOCAB_SIZE]
    lea     rdi,[rdi*4+4096]
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_ACTS], rax

    ; Lay out activation buffers (q/k/v contiguous, gate/up contiguous!)
    mov     r12, rax
    mov     [rbp + GMOD_VA_X], r12
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    add     r12, rax
    ALIGN256 r12
    mov     [rbp + GMOD_VA_XB], r12
    add     r12, rax
    ALIGN256 r12

    ; Contiguous Q, K, V
    mov     [rbp + GMOD_VA_Q], r12
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     r12, rax
    mov     [rbp + GMOD_VA_K], r12
    mov     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    add     r12, rax
    mov     [rbp + GMOD_VA_V], r12
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_ATT_OUT], r12
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    add     r12, rax
    ALIGN256 r12

    ; Contiguous Gate, Up
    mov     [rbp + GMOD_VA_GATE], r12
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 2
    add     r12, rax
    mov     [rbp + GMOD_VA_UP], r12
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_LOGITS], r12
    mov     rax,[rbx+CTX_VOCAB_SIZE]
    lea     rax,[r12+rax*4+255]
    and     rax,-256
    mov     [argmax_scratch],rax

    ; KV-cache in GDDR6X VRAM
    mov     r12, [rbp + GMOD_LAYER_KV_BYTES]
    imul    r12, [rbx + CTX_N_LAYERS]   ; total K-cache bytes
    mov     rdi, r12
    shl     rdi, 1                      ; K + V
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_KCACHE], rax
    add     rax, r12
    mov     [rbp + GMOD_VRAM_VCACHE], rax

    ; 8b. Allocate VRAM for Batched Tensor Core (IMMA.16832) Prefill buffers (MAX_PREFILL_CHUNK=512)
    ;     PX [512, dim] f32 + PQKV [512, q+2kv] f32 + PATT [512, q] f32 + PGU [512, 2*H] f32
    ;     + PX_Q8 [512, H] s8 + PX_SC [512, H/32] f32  (~28 MiB for Qwen3-0.6B)
    mov     r12, [rbx + CTX_DIM]
    shl     r12, 2
    imul    r12, MAX_PREFILL_CHUNK      ; PX bytes
    ALIGN256 r12
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK      ; PQKV bytes
    ALIGN256 rax
    add     r12, rax
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK      ; PATT bytes
    ALIGN256 rax
    add     r12, rax
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3                      ; 2 * hidden_dim * 4
    imul    rax, MAX_PREFILL_CHUNK      ; PGU bytes
    ALIGN256 rax
    add     r12, rax
    mov     rax, [rbx + CTX_HIDDEN_DIM] ; >= q_dim >= dim
    cmp     rax,[rbx+CTX_DIM]
    cmovb   rax,[rbx+CTX_DIM]
    cmp     rax, [rbx + CTX_Q_DIM]
    jae     .pxq8_max_ok
    mov     rax, [rbx + CTX_Q_DIM]
.pxq8_max_ok:
    mov     r13, rax                    ; max_K for PX_Q8
    imul    rax, MAX_PREFILL_CHUNK      ; PX_Q8 bytes
    ALIGN256 rax
    add     r12, rax
    mov     rax, r13
    shr     rax, 5
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK      ; PX_SC bytes
    ALIGN256 rax
    add     r12, rax
    add     r12, 4096

    mov     rdi, r12
    xor     esi, esi
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_VRAM_PREFILL], rax

    mov     r12, rax
    mov     [rbp + GMOD_VA_PX], r12
    mov     rax, [rbx + CTX_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PQKV], r12
    mov     rax, [rbx + CTX_Q_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    add     rax, [rbx + CTX_KV_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PATT], r12
    mov     rax, [rbx + CTX_Q_DIM]
    shl     rax, 2
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PGU], r12
    mov     rax, [rbx + CTX_HIDDEN_DIM]
    shl     rax, 3
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PX_Q8], r12
    mov     rax, r13
    imul    rax, MAX_PREFILL_CHUNK
    add     r12, rax
    ALIGN256 r12

    mov     [rbp + GMOD_VA_PX_SC], r12

    ; Slot budgets include the optional two standalone RMSNorm launches.
    imul    r12,[rbx+CTX_N_LAYERS],7
    add     r12,5
    mov     [bp_slot_base],r12
    imul    r13,[rbx+CTX_N_LAYERS],9
    add     r13,6
    lea     rdi,[r12+r13]
    imul    rdi,1536                    ; slot plus two packed chain copies
    add     rdi,8192
    mov     rsi, (GPU_ALLOC_SYSMEM | GPU_ALLOC_CPU | GPU_ALLOC_LOW_VA)
    call    gpu_alloc
    test    rax, rax
    jz      .err_alloc
    mov     [rbp + GMOD_SYS_CTRL], rax
    mov     [rbp + GMOD_STATE_VA], rax
    lea     rcx, [rax + 0x00100]
    mov     [rbp + GMOD_SEM_VA], rcx
    mov     qword [rcx], 0
    lea     rcx, [rax + 0x00180]
    mov     [rbp + GMOD_TAIL_FLAG_VA], rcx
    mov     qword [rcx], 0
    mov     qword [rbp + GMOD_SEQ_COUNTER], 0
    lea     rcx, [rax + 0x00200]
    mov     [rbp + GMOD_PB_PREFILL_VA], rcx
    lea     rcx, [rax + 0x00300]
    mov     [rbp + GMOD_PB_DECODE_VA], rcx
    lea     rcx, [rax + 0x00400]
    mov     [rbp + GMOD_PB_BP_VA], rcx
    lea     rcx, [rax + 0x00500]
    mov     [rbp + GMOD_PB_BPL_VA], rcx
    lea     rcx, [rax + 0x01000]
    mov     [rbp + GMOD_PROMPT_IDS_VA], rcx
    lea     rcx,[rax+8192]
    mov     [rbp+GMOD_QMDS_VA],rcx
    lea     rax,[r12+r13]
    shl     rax,10
    add     rcx,rax
    shl     r12,8
    shl     r13,8
    mov     [rbp+GMOD_CHAIN_PREF_VA],rcx
    add     rcx,r12
    mov     [rbp+GMOD_CHAIN_DEC_VA],rcx
    add     rcx,r12
    mov     [rbp+GMOD_CHAIN_BP_VA],rcx
    add     rcx,r13
    mov     [rbp+GMOD_CHAIN_BPL_VA],rcx

    ; ========================================================================
    ; Bake the per-layer decode graph and its optional logits suffix.
    ; ========================================================================
    mov     qword [rsp + 168], 0        ; slot = 0

    ; --- Slot 0: k_embed_dequant ---
    mov     rdi, 0
    lea     rsi, [rel k_embed_dequant]
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8                      ; grid_x = dim / 256
    mov     rcx, 256                    ; block_x
    mov     r8d, 24                     ; regs (uses R0..R15 + HW margin)
    mov     r9d, 0x400                  ; shmem
    call    alloc_qmd_slot              ; rdx = cbuf0
    mov     rax, [rbp + GMOD_VRAM_EMB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx                    ; dim_stride = dim + dim/16
    mov     [rdx + 0x17c], eax
    inc     qword [rsp + 168]

    ; --- Layer Loop: bake 9 QMD slots per layer (l = 0 .. n_layers-1) ---
    mov     qword [rsp + 160], 0
.bake_layer_lp:
    mov     r12, [rsp + 160]
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .bake_layers_done

%macro WEIGHT_VA 2
    mov     rax,[rdi+%1*gt_size+gt.dst]
    add     rax,[rbp+GMOD_VRAM_WEIGHTS]
    mov     [rsp+%2],rax
%endmacro
%macro LAYER_WEIGHTS 0
    cmp     qword [gg_arch],0
    je      %%legacy
    imul    rdi,r12,GG_LAYER_SLOTS*gt_size
    lea     rax,[gg_layer_tensors]
    add     rdi,rax
    WEIGHT_VA GG_IN,176
    WEIGHT_VA GG_QN,184
    WEIGHT_VA GG_KN,192
    WEIGHT_VA GG_POST,200
    WEIGHT_VA GG_Q,208
    WEIGHT_VA GG_O,216
    WEIGHT_VA GG_GATE,224
    WEIGHT_VA GG_DOWN,232
    WEIGHT_VA GG_UP,256
    mov     rax,[rdi+GG_Q*gt_size+gt.dst_stride]
    mov     r13,rax
    jmp     %%done
%%legacy:
    ; Compute all VRAM tensor VAs for layer l
    mov     rax, r12
    imul    rax, [rbx + CTX_LAYER_STRIDE]
    add     rax, [rbp + GMOD_VRAM_LAYERS]

    mov     [rsp + 176], rax            ; p_in_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 184], rax            ; p_q_norm
    mov     rcx, [rbx + CTX_HEAD_DIM]
    shl     rcx, 2
    add     rax, rcx
    mov     [rsp + 192], rax            ; p_k_norm
    add     rax, rcx
    mov     [rsp + 200], rax            ; p_post_norm
    mov     rcx, [rbx + CTX_DIM]
    shl     rcx, 2
    add     rax, rcx

    ; dim_stride = dim + (dim >> 4) -> r13
    mov     r13, [rbx + CTX_DIM]
    mov     rcx, r13
    shr     rcx, 4
    add     r13, rcx

    ALIGN64 rax
    mov     [rsp + 208], rax            ; p_qkv_proj (q, k, v contiguous!)
    mov     rcx, [rbx + CTX_Q_DIM]
    imul    rcx, r13
    add     rax, rcx
    ALIGN64 rax                         ; k_proj
    mov     rcx, [rbx + CTX_KV_DIM]
    imul    rcx, r13
    add     rax, rcx
    ALIGN64 rax                         ; v_proj
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 216], rax            ; p_o_proj [dim, q_dim]
    mov     r14, [rbx + CTX_Q_DIM]
    mov     rcx, r14
    shr     rcx, 4
    add     r14, rcx                    ; q_dim_stride
    imul    r14, [rbx + CTX_DIM]
    add     rax, r14

    ALIGN64 rax
    mov     [rsp + 224], rax            ; p_gate_proj
    mov     rcx, [rbx + CTX_HIDDEN_DIM]
    imul    rcx, r13
    add     rax, rcx
    ALIGN64 rax                         ; p_up_proj
    mov     [rsp + 256], rax
    add     rax, rcx

    ALIGN64 rax
    mov     [rsp + 232], rax            ; p_down_proj [dim, hidden_dim]

%%done:
%endmacro
    LAYER_WEIGHTS
    ; Layer K/V cache base VAs
    mov     rax, r12
    imul    rax, [rbp + GMOD_LAYER_KV_BYTES]
    mov     rcx, [rbp + GMOD_VRAM_KCACHE]
    add     rcx, rax
    mov     [rsp + 240], rcx            ; k_cache_l_va
    mov     rcx, [rbp + GMOD_VRAM_VCACHE]
    add     rcx, rax
    mov     [rsp + 248], rcx            ; v_cache_l_va

%macro BAKE_LAYER_NORM 1
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, %1
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x17c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x180], eax
    inc     qword [rsp + 168]

%endmacro
    cmp     qword [rbx+CTX_DIM],1024
    je      .qkv_slot
    BAKE_LAYER_NORM [rsp+176]
.qkv_slot:
    ; [L+0] FUSED k_rmsnorm_matvec_q8_0 (in_norm + QKV in ONE kernel! 6 QMDs/layer!)
    mov     r14, [rbx + CTX_Q_DIM]
    add     r14, [rbx + CTX_KV_DIM]
    add     r14, [rbx + CTX_KV_DIM]     ; M_qkv (4096)
    mov     rdi, [rsp + 168]
    lea     rsi,[rel k_rmsnorm_matvec_q8_0]
    lea     rax,[rel k_matvec_q8_0]
    cmp     qword [rbx+CTX_DIM],1024
    cmovne  rsi,rax
    lea     rax,[rel k_matvec_128]
    test    qword [rbx+CTX_DIM],128
    cmovnz  rsi,rax
    lea     rdx, [r14 + 3]
    shr     rdx, 2                      ; grid_x = (M+3)/4
    mov     rcx, 128
    mov     r8d, 40
    mov     r9d, 0x1200                 ; 4608B shmem (4KB xb + 20B reduce)
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_Q]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 208]            ; p_qkv_proj
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_X]      ; raw buf_x (fused in_norm!)
    cmp     qword [rbx+CTX_DIM],1024
    cmovne  rax,[rbp+GMOD_VA_XB]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r14d         ; M
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax          ; K
    mov     [rdx + 0x180], r13d         ; dim_stride
    mov     rax, [rsp + 176]            ; in_norm
    mov     [rdx + 0x190], rax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x198], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x19c], eax
    inc     qword [rsp + 168]

    ; [L+1] MEGA-FUSED k_fused_qk_rope_gqa (QK-Norm + RoPE + KV Store + 16-Warp GQA! 5 QMDs/layer!)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_fused_qk_rope_gqa]
    lea     rax,[rel k_fused_qk_rope_gqa_f16]
    cmp     dword [kv_fp16],0
    cmovne  rsi,rax
    cmp     dword [gg_has_bias],0
    je      .k_fused_qk_rope_gqa_selected
    lea     rsi,[rel k_fused_qk_rope_gqa_bias]
    lea     rax,[rel k_fused_qk_rope_gqa_bias_f16]
    cmp     dword [kv_fp16],0
    cmovne  rsi,rax
.k_fused_qk_rope_gqa_selected:
    mov     rdx, [rbx + CTX_N_HEADS]
    mov     rcx, 512
    mov     r8d, 48
    mov     r9d, 0x2800                 ; 10240B shmem (o/m/l + smem_q/k_cur/v_cur)
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_ATT_OUT]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_Q]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_K]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_VA_V]
    mov     [rdx + 0x178], rax
    mov     rax, [rsp + 184]            ; q_norm
    mov     [rdx + 0x180], rax
    mov     rax, [rsp + 192]            ; k_norm
    mov     [rdx + 0x188], rax
    mov     rax, [rsp + 240]            ; k_cache_l
    mov     [rdx + 0x190], rax
    mov     rax, [rsp + 248]            ; v_cache_l
    mov     [rdx + 0x198], rax
    mov     rax, [rbp + GMOD_VRAM_ROPE_COS]
    mov     [rdx + 0x1a0], rax
    mov     rax, [rbp + GMOD_VRAM_ROPE_SIN]
    mov     [rdx + 0x1a8], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x1b0], rax
    mov     eax, [rbp + GMOD_KV_HEAD_STRIDE]
    mov     [rdx + 0x1b8], eax
    mov     eax, [rbp + GMOD_GQA_RECIP]
    mov     [rdx + 0x1bc], eax
    mov     eax, [rbp + GMOD_ATT_SCALE]
    mov     [rdx + 0x1c0], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x1c4], eax
    mov     eax, [rbp + GMOD_INV_HDIM]
    mov     [rdx + 0x1c8], eax
    mov     eax,[gqa_group]
    mov     [rdx+0x1cc],eax
    mov     eax,[gg_has_norm]
    mov     [rdx+0x1d0],eax
%macro BIAS_POINTERS 1
    cmp     dword [gg_has_bias],0
    je      %%done
    imul    rax,[rsp+160],GG_LAYER_SLOTS*gt_size
    lea     rcx,[gg_layer_tensors+GG_QBIAS*gt_size]
    add     rcx,rax
    %assign bias_i 0
    %rep 3
        mov rax,[rcx+bias_i*gt_size+gt.dst]
        add rax,[rbp+GMOD_VRAM_WEIGHTS]
        mov [rdx+%1+8*bias_i],rax
        %assign bias_i bias_i+1
    %endrep
%%done:
%endmacro
    BIAS_POINTERS 0x1d8
    inc     qword [rsp + 168]

    ; [L+4] k_matvec_q8_0_4w(buf_x, W_o, buf_att_out, M=dim, K=q_dim, add_res=1)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_matvec_q8_0_4w]
    mov     rdx, [rbx + CTX_DIM]        ; 1 block (4 warps) per output row -> 100% occupancy!
    test    qword [rbx+CTX_Q_DIM],1023
    jz      .o_profile
    lea     rsi,[rel k_matvec_q8_0]
    lea     rax,[rel k_matvec_128]
    test    qword [rbx+CTX_Q_DIM],128
    cmovnz  rsi,rax
    shr     rdx,2
.o_profile:
    mov     rcx, 128
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 216]            ; p_o_proj
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_ATT_OUT]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_Q_DIM]
    mov     [rdx + 0x17c], eax
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx                    ; q_dim_stride
    mov     [rdx + 0x180], eax
    mov     dword [rdx + 0x184], 1      ; add_res = 1 (fused residual!)
    inc     qword [rsp + 168]

    cmp     qword [rbx+CTX_DIM],1024
    je      .gate_slot
    BAKE_LAYER_NORM [rsp+200]
.gate_slot:
    ; [L+4] TRIPLE-FUSED k_rmsnorm_matvec_swiglu_q8_0 (post_norm + Gate+Up + SwiGLU!)
    mov     r14, [rbx + CTX_HIDDEN_DIM]
    mov     rdi, [rsp + 168]
    lea     rsi,[rel k_rmsnorm_matvec_swiglu_q8_0]
    lea     rax,[rel k_matvec_swiglu_q8_0]
    cmp     qword [rbx+CTX_DIM],1024
    cmovne  rsi,rax
    lea     rax,[rel k_swiglu_128]
    test    qword [rbx+CTX_DIM],128
    cmovnz  rsi,rax
    lea     rdx, [r14 + 3]
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 48
    mov     r9d, 0x1200                 ; 4608B shmem
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_GATE]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 224]            ; p_gate_proj
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_X]      ; raw buf_x (fused post_norm!)
    cmp     qword [rbx+CTX_DIM],1024
    cmovne  rax,[rbp+GMOD_VA_XB]
    mov     [rdx + 0x170], rax
    mov     [rdx + 0x178], r14d
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     [rdx + 0x180], r13d         ; dim_stride
    mov     rax, [rsp + 256]            ; p_up_proj
    mov     [rdx + 0x188], rax
    mov     rax, [rsp + 200]            ; post_norm
    mov     [rdx + 0x190], rax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x198], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x19c], eax
    inc     qword [rsp + 168]

    ; [L+7] k_matvec_q8_0_4w(buf_x, W_down, buf_gate, M=dim, K=hidden_dim, add_res=1)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_matvec_q8_0_4w]
    mov     rdx, [rbx + CTX_DIM]        ; 1 block (4 warps) per output row -> 100% occupancy!
    test    qword [rbx+CTX_HIDDEN_DIM],1023
    jz      .down_profile
    lea     rsi,[rel k_matvec_q8_0]
    lea     rax,[rel k_matvec_128]
    test    qword [rbx+CTX_HIDDEN_DIM],128
    cmovnz  rsi,rax
    shr     rdx,2
.down_profile:
    mov     rcx, 128
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 232]            ; p_down_proj
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_GATE]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_HIDDEN_DIM]
    mov     [rdx + 0x17c], eax
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx                    ; hidden_stride
    mov     [rdx + 0x180], eax
    mov     dword [rdx + 0x184], 1      ; add_res = 1 (fused residual!)
    inc     qword [rsp + 168]

    inc     qword [rsp + 160]
    jmp     .bake_layer_lp

.bake_layers_done:
    ; Save count of prefill QMDs (embed + all layers, before final_norm/lm_head/argmax)
    mov     eax, [rsp + 168]
    mov     [rbp + GMOD_NUM_QMDS_PREF], eax

    ; --- Final RMSNorm ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VRAM_FNORM]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x17c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x180], eax
    inc     qword [rsp + 168]

    ; --- Tied LM Head: k_matvec_q8_0(buf_logits, W_emb, buf_xb, M=vocab, K=dim, add_res=0) ---
    mov     rdi, [rsp + 168]
    lea     rsi,[rel k_matvec_q8_0]
    lea     rax,[rel k_matvec_128]
    test    qword [rbx+CTX_DIM],128
    cmovnz  rsi,rax
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    add     rdx, 3
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax, [output_va]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx                    ; dim_stride
    mov     [rdx + 0x180], eax
    mov     dword [rdx + 0x184], 0
    inc     qword [rsp + 168]

    ; --- GPU Argmax Stage 1: k_argmax_p1 (64 blocks x 256 threads, LDG.E.128) ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p1]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax,[argmax_scratch]
    mov     [rdx + 0x168], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]

    ; --- GPU Argmax Stage 2: k_argmax_p2 (1 warp, zero BAR.SYNC -> state[+8]) ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p2]
    mov     rdx, 1
    mov     rcx, 32
    mov     r8d, 24
    mov     r9d, 0x400
    call    alloc_qmd_slot
    ; Ensure k_argmax_p2 uses L1_SYSMEMBAR so host sees state[+8] cleanly before tail_flag=1!
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rax,[argmax_scratch]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x168], rax
    inc     qword [rsp + 168]

    mov     eax, [rsp + 168]
    mov     [rbp + GMOD_NUM_QMDS_DEC], eax

    ; ========================================================================
    ; 10b. BAKE BATCHED TENSOR CORE (IMMA.16832) PREFILL QMD GRAPH
    ; ========================================================================
    mov     rax,[bp_slot_base]
    mov     [rsp+168],rax

    ; --- BP+0: k_embed_batch (grid_x = dim/256, grid_y = B [patched]) ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_embed_batch]
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 24
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VRAM_EMB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_PROMPT_IDS_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx                    ; dim_stride
    mov     [rdx + 0x17c], eax
    inc     qword [rsp + 168]

    ; --- Batched Prefill Layer Loop: 10 QMDs per layer ---
    mov     qword [rsp + 160], 0
.bake_bp_layer_lp:
    mov     r12, [rsp + 160]
    cmp     r12, [rbx + CTX_N_LAYERS]
    jae     .bake_bp_layers_done

    LAYER_WEIGHTS

    mov     rax, r12
    imul    rax, [rbp + GMOD_LAYER_KV_BYTES]
    mov     rcx, [rbp + GMOD_VRAM_KCACHE]
    add     rcx, rax
    mov     [rsp + 240], rcx            ; k_cache_l
    mov     rcx, [rbp + GMOD_VRAM_VCACHE]
    add     rcx, rax
    mov     [rsp + 248], rcx            ; v_cache_l

    ; [BP+0] k_rmsnorm_quant_q8_batch (in_norm: PX -> PX_Q8, PX_SC)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm_quant_q8_batch]
    mov     rdx, 64                     ; grid_x patched to B_pad
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x170], rax
    mov     rax, [rsp + 176]            ; in_norm
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x188], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x18c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x190], eax
    inc     qword [rsp + 168]

    ; [BP+1] k_gemm_imma_q8_0 (QKV: W_qkv[4096, dim] @ PX_Q8 -> PQKV, add_res=0)
    mov     r14, [rbx + CTX_Q_DIM]
    add     r14, [rbx + CTX_KV_DIM]
    add     r14, [rbx + CTX_KV_DIM]     ; M_qkv (4096)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_gemm_imma_q8_0]
    mov     rdx, r14
    shr     rdx, 6                      ; grid_x = M / 64 (grid_y patched to B_pad/64)
    mov     rcx, 256
    mov     r8d, 80                     ; 2-stage pipelined (3 CTAs/SM @ 64KB SMEM!)
    mov     r9d, 0x4800                 ; 18432B SMEM (2-stage 12.5KB + epilogue 17.4KB)
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PQKV]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 208]            ; p_qkv_proj
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     [rdx + 0x188], r14d         ; M
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x18c], eax          ; K
    mov     [rdx + 0x190], r13d         ; W_row_stride
    mov     dword [rdx + 0x194], 0      ; add_res = 0
    inc     qword [rsp + 168]

    ; [BP+2] k_qk_norm_rope_kv_batch (grid_x = nH + nKVH, grid_y = B [patched])
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_qk_norm_rope_kv_batch]
    lea     rax,[rel k_qk_norm_rope_kv_batch_f16]
    cmp     dword [kv_fp16],0
    cmovne  rsi,rax
    cmp     dword [gg_has_bias],0
    je      .k_qk_norm_rope_kv_batch_selected
    lea     rsi,[rel k_qk_norm_rope_kv_batch_bias]
    lea     rax,[rel k_qk_norm_rope_kv_batch_bias_f16]
    cmp     dword [kv_fp16],0
    cmovne  rsi,rax
.k_qk_norm_rope_kv_batch_selected:
    mov     rdx, [rbx + CTX_N_HEADS]
    add     rdx, [rbx + CTX_N_KV_HEADS]
    mov     rcx, 32
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PQKV]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 184]            ; q_norm
    mov     [rdx + 0x168], rax
    mov     rax, [rsp + 192]            ; k_norm
    mov     [rdx + 0x170], rax
    mov     rax, [rsp + 240]            ; k_cache_l
    mov     [rdx + 0x178], rax
    mov     rax, [rsp + 248]            ; v_cache_l
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + GMOD_VRAM_ROPE_COS]
    mov     [rdx + 0x188], rax
    mov     rax, [rbp + GMOD_VRAM_ROPE_SIN]
    mov     [rdx + 0x190], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x198], rax
    mov     [rdx + 0x1a0], r14d         ; qkv_dim (4096)
    mov     eax, [rbx + CTX_N_HEADS]
    mov     [rdx + 0x1a4], eax
    mov     eax, [rbx + CTX_N_KV_HEADS]
    mov     [rdx + 0x1a8], eax
    mov     eax, [rbp + GMOD_KV_HEAD_STRIDE]
    mov     [rdx + 0x1ac], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x1b0], eax
    mov     eax, [rbp + GMOD_INV_HDIM]
    mov     [rdx + 0x1b4], eax
    mov     eax,[gg_has_norm]
    mov     [rdx+0x1b8],eax
    BIAS_POINTERS 0x1c0
    inc     qword [rsp + 168]

    ; [BP+3] k_causal_gqa_batch V2 (8-warp 4x-unrolled FlashAttention-2 + fused Q8_0 quant!)
    ;        grid_x = nH/2, grid_y = ceil(B/4), block_x = 256, regs = 64, shmem = 0x4000
    ;        Writes PX_Q8 & PX_SC directly -> eliminates k_quant_q8_batch (9 QMDs/layer!)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_causal_gqa_batch]
    mov     rdx, [rbx + CTX_N_HEADS]
    shr     rdx, 1
    mov     rcx, 256
    mov     r8d, 64
    mov     r9d, 0x4000                 ; 16 KB SMEM (8KB K + 8KB V -> 4 CTAs/SM @ 64KB!)
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PQKV]
    mov     [rdx + 0x170], rax
    mov     rax, [rsp + 240]            ; k_cache_l
    mov     [rdx + 0x178], rax
    mov     rax, [rsp + 248]            ; v_cache_l
    mov     [rdx + 0x180], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x188], rax
    mov     [rdx + 0x190], r14d         ; qkv_dim
    mov     eax, [rbx + CTX_Q_DIM]
    mov     [rdx + 0x194], eax          ; q_dim
    mov     eax, [rbp + GMOD_KV_HEAD_STRIDE]
    mov     [rdx + 0x198], eax
    mov     eax, [rbp + GMOD_GQA_RECIP]
    mov     [rdx + 0x19c], eax
    mov     eax,[gqa_pair]
    mov     [rdx+0x1a4],eax
    mov     eax, [rbp + GMOD_ATT_SCALE]
    mov     [rdx + 0x1a0], eax
    inc     qword [rsp + 168]

    ; [BP+4] k_gemm_imma_16x16_sk4_q8_0 (O-proj: dynamically switched to 64x64 for B>=256)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_gemm_imma_16x16_sk4_q8_0]
    mov     rdx, [rbx + CTX_DIM]
    shr     rdx, 4                      ; grid_x = dim/16 = 64 CTAs
    mov     rcx, 128
    mov     r8d, 64
    mov     r9d, 0x2400                 ; 9 KB SMEM (Split-K=4 2-stage -> 6 CTAs/SM!)
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 216]            ; p_o_proj
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x188], eax          ; M
    mov     eax, [rbx + CTX_Q_DIM]
    mov     [rdx + 0x18c], eax          ; K
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx                    ; q_dim_stride
    mov     [rdx + 0x190], eax
    mov     dword [rdx + 0x194], 1      ; add_res = 1
    inc     qword [rsp + 168]

    ; [BP+6] k_rmsnorm_quant_q8_batch (post_norm: PX -> PX_Q8, PX_SC)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm_quant_q8_batch]
    mov     rdx, 64                     ; grid_x patched to B_pad
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x170], rax
    mov     rax, [rsp + 200]            ; post_norm
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x188], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x18c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x190], eax
    inc     qword [rsp + 168]

    ; [BP+7] k_gemm_imma_q8_0 (Gate+Up: W_gate_up[2*H, dim] @ PX_Q8 -> PGU, add_res=0)
    mov     r14, [rbx + CTX_HIDDEN_DIM]
    shl     r14, 1                      ; 2 * hidden_dim (6144)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_gemm_imma_q8_0]
    mov     rdx, r14
    shr     rdx, 6                      ; grid_x = 2*H/64 (grid_y patched to B_pad/64)
    mov     rcx, 256
    mov     r8d, 80
    mov     r9d, 0x4800
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PGU]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 224]            ; p_gate_up_proj
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     [rdx + 0x188], r14d         ; M = 2*H
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x18c], eax          ; K = dim
    mov     [rdx + 0x190], r13d         ; dim_stride
    mov     dword [rdx + 0x194], 0      ; add_res = 0
    inc     qword [rsp + 168]

    ; [BP+8] k_swiglu_quant_q8_batch (silu(gate)*up -> PX_Q8, PX_SC)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_swiglu_quant_q8_batch]
    mov     rdx, 64                     ; grid_x patched to B_pad
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PGU]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x178], rax
    mov     eax, [rbx + CTX_HIDDEN_DIM]
    mov     [rdx + 0x180], eax
    inc     qword [rsp + 168]

    ; [BP+9] k_gemm_imma_16x16_sk4_q8_0 (Down: dynamically switched to 64x64 for B>=256)
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_gemm_imma_16x16_sk4_q8_0]
    mov     rdx, [rbx + CTX_DIM]
    shr     rdx, 4                      ; grid_x = dim/16 = 64 CTAs
    mov     rcx, 128
    mov     r8d, 64
    mov     r9d, 0x2400                 ; 9 KB SMEM -> 6 CTAs/SM!
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x160], rax
    mov     rax, [rsp + 232]            ; p_down_proj
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_PX_Q8]
    mov     [rdx + 0x170], rax
    mov     rax, [rbp + GMOD_VA_PX_SC]
    mov     [rdx + 0x178], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x180], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x188], eax          ; M = dim
    mov     eax, [rbx + CTX_HIDDEN_DIM]
    mov     [rdx + 0x18c], eax          ; K = hidden_dim
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx                    ; hidden_stride
    mov     [rdx + 0x190], eax
    mov     dword [rdx + 0x194], 1      ; add_res = 1
    inc     qword [rsp + 168]

    inc     qword [rsp + 160]
    jmp     .bake_bp_layer_lp

.bake_bp_layers_done:
    mov     eax, [rsp + 168]
    sub     eax,[bp_slot_base]
    mov     [rbp + GMOD_NUM_QMDS_BP], eax

    ; --- Tail for compute_logits=1: k_copy_last_x + final_rmsnorm + lm_head + argmax1/2 ---
    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_copy_last_x]
    mov     rdx, [rbx + CTX_DIM]
    add     rdx, 255
    shr     rdx, 8
    mov     rcx, 256
    mov     r8d, 24
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_PX]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_rmsnorm]
    mov     rdx, 1
    mov     rcx, 256
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_VA_X]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VRAM_FNORM]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_RMS_EPS]
    mov     [rdx + 0x17c], eax
    mov     eax, [rbp + GMOD_INV_DIM]
    mov     [rdx + 0x180], eax
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi,[rel k_matvec_q8_0]
    lea     rax,[rel k_matvec_128]
    test    qword [rbx+CTX_DIM],128
    cmovnz  rsi,rax
    mov     rdx, [rbx + CTX_VOCAB_SIZE]
    add     rdx, 3
    shr     rdx, 2
    mov     rcx, 128
    mov     r8d, 40
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax, [output_va]
    mov     [rdx + 0x168], rax
    mov     rax, [rbp + GMOD_VA_XB]
    mov     [rdx + 0x170], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdx + 0x178], eax
    mov     eax, [rbx + CTX_DIM]
    mov     [rdx + 0x17c], eax
    mov     ecx, eax
    shr     ecx, 4
    add     eax, ecx
    mov     [rdx + 0x180], eax
    mov     dword [rdx + 0x184], 0
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p1]
    mov     rdx, 64
    mov     rcx, 256
    mov     r8d, 32
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     rax, [rbp + GMOD_VA_LOGITS]
    mov     [rdx + 0x160], rax
    mov     rax,[argmax_scratch]
    mov     [rdx + 0x168], rax
    mov     eax, [rbx + CTX_VOCAB_SIZE]
    mov     [rdx + 0x170], eax
    inc     qword [rsp + 168]

    mov     rdi, [rsp + 168]
    lea     rsi, [rel k_argmax_p2]
    mov     rdx, 1
    mov     rcx, 32
    mov     r8d, 24
    mov     r9d, 0x400
    call    alloc_qmd_slot
    mov     dword [rax + 11*4], QMD_DW11_SYSMEMBAR
    mov     rax,[argmax_scratch]
    mov     [rdx + 0x160], rax
    mov     rax, [rbp + GMOD_STATE_VA]
    mov     [rdx + 0x168], rax
    inc     qword [rsp + 168]

    mov     eax, [rsp + 168]
    sub     eax,[bp_slot_base]
    mov     [rbp + GMOD_NUM_QMDS_BPL], eax

    ; 11. Bake packed DEPENDENT_QMD0 hardware chains + single-root-PCAS pushbuffers!
    mov     rdi, [rbp + GMOD_CHAIN_PREF_VA]
    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_PREF]
    mov     r8,  [rbp + GMOD_TAIL_FLAG_VA]
    call    bake_packed_chain

    mov     rdi, [rbp + GMOD_CHAIN_DEC_VA]
    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_DEC]
    mov     r8,  [rbp + GMOD_TAIL_FLAG_VA]
    call    bake_packed_chain

    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     rax,[bp_slot_base]
    shl     rax,10
    add     rsi,rax
    mov     rdi, [rbp + GMOD_CHAIN_BP_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_BP]
    mov     r8,  [rbp + GMOD_TAIL_FLAG_VA]
    call    bake_packed_chain

    mov     rsi, [rbp + GMOD_QMDS_VA]
    mov     rax,[bp_slot_base]
    shl     rax,10
    add     rsi,rax
    mov     rdi, [rbp + GMOD_CHAIN_BPL_VA]
    mov     edx, [rbp + GMOD_NUM_QMDS_BPL]
    mov     r8,  [rbp + GMOD_TAIL_FLAG_VA]
    call    bake_packed_chain

    mov     rdi, [rbp + GMOD_PB_PREFILL_VA]
    mov     rsi, [rbp + GMOD_CHAIN_PREF_VA]
    call    build_pushbuf
    mov     [rbp + GMOD_PB_PREF_DW], eax

    mov     rdi, [rbp + GMOD_PB_DECODE_VA]
    mov     rsi, [rbp + GMOD_CHAIN_DEC_VA]
    call    build_pushbuf
    mov     [rbp + GMOD_PB_DEC_DW], eax

    mov     rdi, [rbp + GMOD_PB_BP_VA]
    mov     rsi, [rbp + GMOD_CHAIN_BP_VA]
    call    build_pushbuf_sked
    mov     [rbp + GMOD_PB_BP_DW], eax

    mov     rdi, [rbp + GMOD_PB_BPL_VA]
    mov     rsi, [rbp + GMOD_CHAIN_BPL_VA]
    call    build_pushbuf_sked
    mov     [rbp + GMOD_PB_BPL_DW], eax

    ; Flush GPU instruction, constant, and global caches ONCE after uploading code + cbufs
    mov     r8, [rbp + GMOD_STAGE_VA]
    mov     r9, [rbp + GMOD_SEM_VA]
    inc     qword [rbp + GMOD_SEQ_COUNTER]
    mov     r10, [rbp + GMOD_SEQ_COUNTER]
    xor     ecx, ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_INV_SHADER_CACHES_NO_WFI, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], NVC7C0_INV_ALL_CACHES_VAL
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(1, NVC7C0_WAIT_FOR_IDLE, 1)
    inc     ecx
    mov     dword [r8 + rcx*4], 0
    inc     ecx
    mov     dword [r8 + rcx*4], NVM_HDR(0, NVC56F_SEM_ADDR_LO, 5)
    inc     ecx
    mov     [r8 + rcx*4], r9d
    inc     ecx
    mov     rax, r9
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     [r8 + rcx*4], r10d
    inc     ecx
    mov     rax, r10
    shr     rax, 32
    mov     [r8 + rcx*4], eax
    inc     ecx
    mov     dword [r8 + rcx*4], NVC56F_SEM_EXEC_REL64
    inc     ecx
    sfence
    mov     rdi, r8
    mov     rsi, rcx
    call    gpu_submit_compute
    mov     rdi, r9
    mov     rsi, r10
    call    gpu_wait_u64

    xor     eax, eax                    ; SUCCESS!
    jmp     .ret

.err_type:  mov rax,-8
            jmp .ret
.err_open:  mov rax, -1
            jmp .ret
.err_close: mov rdi, r13
            call sys_close
            mov rax, -2
            jmp .ret
.err_mmap:  mov rax, -3
            jmp .ret
.err_hdr:   mov rax, -4
            jmp .ret
.err_arena: mov rax, -5
            jmp .ret
.err_gpu:   sub rax, 100                ; -101..-134 = gpu_init stage error
            jmp .ret
.err_alloc: mov rax, -200

.ret:
    add     rsp, 280
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; uint32 gpu_forward(uint32 token_id, uint32 pos, uint32 compute_logits)
; rdi = token_id, rsi = pos, rdx = compute_logits
; A single BAR0 doorbell write submits the complete decode graph
; + GPU argmax with ZERO intermediate CPU syncs!
; Returns the predicted ID when compute_logits != 0, or UINT32_MAX on invalid input.
; ============================================================================
gpu_forward:
    cmp     rsi,[g_ctx+CTX_MAX_SEQ]
    jae     .invalid
    cmp     edi,[g_ctx+CTX_VOCAB_SIZE]
    jae     .invalid
    push    rbx
    lea     rbx, [rel g_gmod]

    ; Write {token_id, pos} to gpu_state and reset tail completion flag to 0
    mov     r8, [rbx + GMOD_STATE_VA]
    mov     [r8 + 0], edi
    mov     [r8 + 4], esi
    mov     r8, [rbx + GMOD_TAIL_FLAG_VA]
    mov     qword [r8], 0
    sfence

    ; Select baked 6-dword pushbuffer: pb_decode if compute_logits != 0, else pb_prefill
    test    edx, edx
    jz      .use_prefill
    mov     rdi, [rbx + GMOD_PB_DECODE_VA]
    mov     esi, [rbx + GMOD_PB_DEC_DW]
    jmp     .go
.use_prefill:
    mov     rdi, [rbx + GMOD_PB_PREFILL_VA]
    mov     esi, [rbx + GMOD_PB_PREF_DW]

.go:
    ; ONE BAR0 DOORBELL WRITE -> kicks root QMD 0 -> GPU chains all 169/173 SASS kernels!
    call    gpu_submit_compute

    ; Spin directly on tail QMD RELEASE0 flag (FE_SYSMEMBAR guarantees state[+8] visible!)
    mov     rdi, [rbx + GMOD_TAIL_FLAG_VA]
    mov     esi, 1
    call    gpu_wait_u64

    ; Read GPU-computed argmax token (just 4 bytes from sysmem!)
    mov     r8, [rbx + GMOD_STATE_VA]
    mov     eax, [r8 + 8]
    pop     rbx
    ret
.invalid:
    mov     eax,-1
    ret


; ============================================================================
; uint32 gpu_prefill_batch(const uint32 *prompt_ids, uint64 n_tokens,
;                          uint64 start_pos, uint32 compute_logits)
; rdi = prompt_ids_ptr, rsi = n_tokens, rdx = start_pos, ecx = compute_logits
; Executes batched Ampere SM86 Tensor Core (IMMA.16832.S8.S8) + 16-warp tiled
; Flash-Attention prefill in chunks of up to MAX_PREFILL_CHUNK (512) tokens.
; Populates exact same KV-cache used by gpu_forward for seamless 750+ tok/s
; decode handoff. Returns argmax next_token_id in eax when compute_logits != 0.
; ============================================================================
gpu_prefill_batch:
    mov     rax,[g_ctx+CTX_MAX_SEQ]
    sub     rax,rdx
    jc      .invalid
    cmp     rsi,rax
    ja      .invalid
    test    rsi,rsi
    jz      .invalid
    mov     r8,[g_ctx+CTX_VOCAB_SIZE]
    xor     eax,eax
.check_token:
    cmp     [rdi+rax*4],r8d
    jae     .invalid
    inc     rax
    cmp     rax,rsi
    jb      .check_token
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 160                    ; local patch descriptors (16B-aligned!)
    lea     rbx, [rel g_gmod]
    lea     rbp, [rel g_ctx]
    mov     r12, rdi                    ; cur_ids_ptr
    mov     r13, rsi                    ; rem_tokens
    mov     r14, rdx                    ; cur_start_pos
    mov     r15d, ecx                   ; final_compute_logits

    ; The 256-thread quantizers require full warps across a 256-column
    ; tile. Use decode kernels for a final half tile in nonstandard models.
    mov     rax,[rbp+CTX_DIM]
    or      rax,[rbp+CTX_HIDDEN_DIM]
    test    eax,128
    jz      .batch_shapes
.serial_shape:
    test    r13,r13
    jz      .done
    mov     edi,[r12]
    mov     rsi,r14
    xor     edx,edx
    cmp     r13,1
    cmove   edx,r15d
    call    gpu_forward
    inc     r14
    add     r12,4
    dec     r13
    jmp     .serial_shape
.batch_shapes:
    ; Precompute kernel VRAM VAs once per call
    lea     rdi, [rel k_gemm_imma_q8_0]
    call    get_kernel_va
    mov     [rsp + 0], rax              ; va_64
    lea     rdi, [rel k_gemm_imma_16x16_sk4_q8_0]
    call    get_kernel_va
    mov     [rsp + 8], rax              ; va_16sk4
    lea     rdi, [rel k_causal_gqa_batch]
    lea     rax,[rel k_causal_gqa_batch_f16]
    cmp     dword [kv_fp16],0
    cmovne  rdi,rax
    call    get_kernel_va
    mov     [rsp + 120], rax            ; va_gqa_fp32
    lea     rdi, [rel k_causal_gqa_hmma_batch]
    lea     rax,[rel k_causal_gqa_hmma_batch_f16]
    cmp     dword [kv_fp16],0
    cmovne  rdi,rax
    call    get_kernel_va
    mov     [rsp + 128], rax            ; va_gqa_hmma

.chunk_lp:
    test    r13, r13
    jz      .done

    ; B = min(rem_tokens, MAX_PREFILL_CHUNK) -> r8
    mov     r8, r13
    cmp     r8, MAX_PREFILL_CHUNK
    jbe     .chunk_sz_ok
    mov     r8, MAX_PREFILL_CHUNK
.chunk_sz_ok:
    mov     [rsp + 16], r8              ; save B

    ; Copy B u32 token IDs into sysmem prompt_ids_va
    mov     rdi, [rbx + GMOD_PROMPT_IDS_VA]
    mov     rsi, r12
    mov     rcx, r8
    rep     movsd

    ; Compute dynamic grid dims:
    ;   B_pad  = (B <= 32) ? ((B + 15) & ~15) : ((B + 63) & ~63)
    ;   gy_64  = B_pad >> 6
    ;   gy_16  = (B + 15) >> 4
    ;   gy_gqa = (B + 3) >> 2
    lea     r9d, [r8d + 63]
    and     r9d, -64
    cmp     r8, 32
    ja      .bpad_ok
    lea     r9d, [r8d + 15]
    and     r9d, -16
.bpad_ok:
    mov     [rsp + 24], r9d             ; B_pad
    mov     eax, r9d
    shr     eax, 6
    mov     [rsp + 28], eax             ; gy_64
    lea     eax, [r8d + 15]
    shr     eax, 4
    mov     [rsp + 32], eax             ; gy_16
    lea     eax, [r8d + 3]
    shr     eax, 2
    mov     [rsp + 36], eax             ; gy_gqa

    ; Write batch metadata to gpu_state and clear tail_flag
    mov     rax, [rbx + GMOD_STATE_VA]
    mov     [rax + 16], r8d             ; batch_B
    mov     [rax + 20], r14d            ; start_pos
    mov     [rax + 24], r9d             ; batch_B_pad
    mov     rax, [rbx + GMOD_TAIL_FLAG_VA]
    mov     qword [rax], 0

    ; Select chain & pushbuf: use BPL only on final chunk when compute_logits != 0
    cmp     r8, r13
    jne     .use_bp
    test    r15d, r15d
    jz      .use_bp
    mov     rdi, [rbx + GMOD_CHAIN_BPL_VA]
    mov     rdx, [rbx + GMOD_PB_BPL_VA]
    mov     ecx, [rbx + GMOD_PB_BPL_DW]
    jmp     .sel_profiles
.use_bp:
    mov     rdi, [rbx + GMOD_CHAIN_BP_VA]
    mov     rdx, [rbx + GMOD_PB_BP_VA]
    mov     ecx, [rbx + GMOD_PB_BP_DW]

.sel_profiles:
    mov     [rsp + 40], rdx             ; pb_va
    mov     [rsp + 48], ecx             ; pb_dw

    ; Precompute M_qkv, M_gu, M_dim
    mov     rax, [rbp + CTX_Q_DIM]
    add     rax, [rbp + CTX_KV_DIM]
    add     rax, [rbp + CTX_KV_DIM]     ; M_qkv (4096)
    mov     rdx, [rbp + CTX_HIDDEN_DIM]
    shl     rdx, 1                      ; M_gu  (6144)
    mov     rcx, [rbp + CTX_DIM]        ; M_dim (1024)

    ; Profile for wide GEMMs (QKV, Gate+Up): 16x16_sk4 for B <= 32, 64x64 for B > 32
    cmp     r8, 32
    ja      .wide_64
    mov     rsi, [rsp + 8]              ; va_16sk4
    mov     [rsp + 56], rsi             ; wide_va
    shr     eax, 4
    mov     [rsp + 64], eax             ; gx_qkv
    shr     edx, 4
    mov     [rsp + 68], edx             ; gx_gu
    mov     eax, [rsp + 32]             ; gy_16
    mov     [rsp + 72], eax             ; gy_wide
    mov     dword [rsp + 76], 0x34442400 ; dw17 (shmem=0x2400, cfg=17)
    mov     dword [rsp + 80], 0x00800030 ; dw18 (blk=128)
    mov     dword [rsp + 84], 0x00224001 ; dw20 (regs=64, cfg=17)
    jmp     .sel_nar
.wide_64:
    mov     rsi, [rsp + 0]              ; va_64
    mov     [rsp + 56], rsi             ; wide_va
    shr     eax, 6
    mov     [rsp + 64], eax             ; gx_qkv
    shr     edx, 6
    mov     [rsp + 68], edx             ; gx_gu
    mov     eax, [rsp + 28]             ; gy_64
    mov     [rsp + 72], eax             ; gy_wide
    mov     dword [rsp + 76], 0x34444800 ; dw17 (shmem=0x4800, cfg=17)
    mov     dword [rsp + 80], 0x01000030 ; dw18 (blk=256)
    mov     dword [rsp + 84], 0x00225001 ; dw20 (regs=80, cfg=17)

.sel_nar:
    ; Profile for narrow-M GEMMs (O, Down): 16x16_sk4 for B <= 192, 64x64 for B > 192
    cmp     r8, 192
    ja      .nar_64
    mov     rsi, [rsp + 8]              ; va_16sk4
    mov     [rsp + 88], rsi             ; nar_va
    shr     ecx, 4
    mov     [rsp + 96], ecx             ; gx_nar
    mov     eax, [rsp + 32]             ; gy_16
    mov     [rsp + 100], eax            ; gy_nar
    mov     dword [rsp + 104], 0x34442400
    mov     dword [rsp + 108], 0x00800030
    mov     dword [rsp + 112], 0x00224001
    jmp     .sel_gqa
.nar_64:
    mov     rsi, [rsp + 0]              ; va_64
    mov     [rsp + 88], rsi             ; nar_va
    shr     ecx, 6
    mov     [rsp + 96], ecx             ; gx_nar
    mov     eax, [rsp + 28]             ; gy_64
    mov     [rsp + 100], eax            ; gy_nar
    mov     dword [rsp + 104], 0x34444800
    mov     dword [rsp + 108], 0x01000030
    mov     dword [rsp + 112], 0x00225001

.sel_gqa:
    ; Profile for GQA (+3): FP32 V2 for B <= 32, HMMA.16816.F32.F16 Tensor Core FlashAttention-2 for B > 32!
    mov     eax, [rbp + CTX_N_HEADS]
    xor     edx,edx
    div     dword [gqa_pair]
    mov     [rsp + 144], eax            ; gx_gqa = nH / 2 (8)
    cmp     r8, 32
    ja      .gqa_hmma
    mov     rsi, [rsp + 120]            ; va_gqa_fp32
    mov     [rsp + 136], rsi            ; gqa_va
    mov     eax, [rsp + 36]             ; gy_gqa = (B+3)>>2
    mov     [rsp + 148], eax
    mov     dword [rsp + 152], 0x01000030 ; dw18 (blk=256)
    mov     dword [rsp + 156], 0x00224001 ; dw20 (regs=64, cfg=17)
    jmp     .patch_chain
.gqa_hmma:
    mov     rsi, [rsp + 128]            ; va_gqa_hmma
    mov     [rsp + 136], rsi            ; gqa_va
    mov     eax, [rsp + 32]             ; gy_16 = (B+15)>>4
    mov     [rsp + 148], eax
    mov     dword [rsp + 152], 0x00400030 ; dw18 (blk=64)
    mov     dword [rsp + 156], 0x00228001 ; dw20 (regs=128, cfg=17)

.patch_chain:
    ; Patch dynamic grid & kernel variants across packed chain (takes ~3 us!)
    mov     [rdi + 13*4], r8d           ; QMD 0: k_embed_batch grid_y = B
    add     rdi, QMD_SIZE
    mov     r11, [rbp + CTX_N_LAYERS]
.patch_layer_lp:
    test    r11, r11
    jz      .patch_done

    mov     eax, [rsp + 24]             ; B_pad
    mov     [rdi + 0*QMD_SIZE + 12*4], eax  ; +0 rmsnorm_quant(in)  grid_x = B_pad
    mov     [rdi + 5*QMD_SIZE + 12*4], eax  ; +5 rmsnorm_quant(post)grid_x = B_pad
    mov     [rdi + 7*QMD_SIZE + 12*4], eax  ; +7 swiglu_quant       grid_x = B_pad
    mov     eax, [rsp + 16]             ; B
    mov     [rdi + 2*QMD_SIZE + 13*4], eax  ; +2 qk_norm_rope_kv    grid_y = B

    ; +1 QKV GEMM
    push    rdi
    add     rdi, 1 * QMD_SIZE
    mov     rsi, [rsp + 8 + 56]         ; wide_va
    mov     edx, [rsp + 8 + 64]         ; gx_qkv
    mov     ecx, [rsp + 8 + 72]         ; gy_wide
    mov     r8d, [rsp + 8 + 76]         ; dw17
    mov     r9d, [rsp + 8 + 80]         ; dw18
    mov     r10d, [rsp + 8 + 84]        ; dw20
    call    patch_qmd_kernel
    ; +6 Gate+Up GEMM (same wide_va/gy/dw17/18/20, only edx = gx_gu!)
    add     rdi, 5 * QMD_SIZE
    mov     edx, [rsp + 8 + 68]         ; gx_gu
    call    patch_qmd_kernel

    ; +3 Causal GQA + Fused Q8_0 (FP32 V2 or HMMA.16816.F32.F16!)
    mov     rdi, [rsp]
    add     rdi, 3 * QMD_SIZE
    mov     rsi, [rsp + 8 + 136]        ; gqa_va
    mov     edx, [rsp + 8 + 144]        ; gx_gqa (8)
    mov     ecx, [rsp + 8 + 148]        ; gy_gqa
    mov     r8d, 0x34444000             ; dw17 (shmem=0x4000, cfg=17)
    mov     r9d, [rsp + 8 + 152]        ; dw18
    mov     r10d, [rsp + 8 + 156]       ; dw20
    call    patch_qmd_kernel

    ; +4 O-proj GEMM
    mov     rdi, [rsp]
    add     rdi, 4 * QMD_SIZE
    mov     rsi, [rsp + 8 + 88]         ; nar_va
    mov     edx, [rsp + 8 + 96]         ; gx_nar
    mov     ecx, [rsp + 8 + 100]        ; gy_nar
    mov     r8d, [rsp + 8 + 104]        ; dw17
    mov     r9d, [rsp + 8 + 108]        ; dw18
    mov     r10d, [rsp + 8 + 112]       ; dw20
    call    patch_qmd_kernel
    ; +8 Down-proj GEMM (identical params!)
    add     rdi, 4 * QMD_SIZE
    call    patch_qmd_kernel
    pop     rdi

    add     rdi, 9 * QMD_SIZE
    dec     r11
    jmp     .patch_layer_lp

.patch_done:
    sfence
    mov     rdi, [rsp + 40]             ; pb_va
    mov     esi, [rsp + 48]             ; pb_dw
    call    gpu_submit_compute

    mov     rdi, [rbx + GMOD_TAIL_FLAG_VA]
    mov     esi, 1
    call    gpu_wait_u64

    mov     r8, [rsp + 16]              ; restore B
    lea     r12, [r12 + r8*4]
    add     r14, r8
    sub     r13, r8
    jmp     .chunk_lp

.done:
    mov     rax, [rbx + GMOD_STATE_VA]
    mov     eax, [rax + 8]
    add     rsp, 160
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret
.invalid:
    mov     eax,-1
    ret


; ============================================================================
; void gpu_read_logits(float *dst_cpu)
; Optional helper to DMA-read all vocab_size logits back to CPU for parity check
; ============================================================================
gpu_read_logits:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    lea     rbx, [rel g_gmod]
    lea     rax, [rel g_ctx]
    mov     r13, [rax + CTX_VOCAB_SIZE]
    shl     r13, 2                      ; vocab * 4 bytes

    mov     rdi, [rbx + GMOD_STAGE_VA]
    mov     rsi, [rbx + GMOD_VA_LOGITS]
    mov     rdx, r13
    call    gpu_dma_copy

    mov     rdi, r12
    mov     rsi, [rbx + GMOD_STAGE_VA]
    mov     rcx, r13
    shr     rcx, 3
    rep     movsq
    pop     r13
    pop     r12
    pop     rbx
    ret
