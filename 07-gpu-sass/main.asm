; ============================================================================
; main.asm - Pure x86-64 NASM + Hand-Assembled SM86 SASS GPU LLM Engine CLI
;            Zero libc. Zero libcuda.so. Zero nvcc. Zero ptxas.
;
; Usage:
;   ./asm-llm-gpu -m model-fp16s.asmbin [-p "prompt"] [-n 64] [--gpu 0]
;                 [--max-seq 2048] [--raw] [--think] [--tokens]
; ============================================================================

bits 64
default rel

%include "constants.inc"

extern g_ctx
extern g_gpu
extern gpu_model_init
extern gpu_forward
extern gpu_prefill_batch
extern g_gmod
extern tok_build_chat_prompt
extern tok_write_stdout
extern sys_clock_ns
extern sys_exit_group
extern str_eq
extern parse_u64
extern write_cstr
extern write_u64
extern write_f64_2dp

section .rodata
opt_m:          db "-m", 0
opt_p:          db "-p", 0
opt_n:          db "-n", 0
opt_gpu:        db "--gpu", 0
opt_maxseq:     db "--max-seq", 0
opt_raw:        db "--raw", 0
opt_think:      db "--think", 0
opt_tokens:     db "--tokens", 0
opt_serial:     db "--pp-serial", 0
opt_bench_pp:   db "--bench-pp", 0
opt_help:       db "-h", 0
opt_help2:      db "--help", 0

def_prompt:     db "Explain in 2 short sentences what x86-64 assembly is.", 0

msg_usage:      db "Usage: asm-llm-gpu -m <model-v2.asmbin> [-p prompt] [-n max_tok] [--gpu 0] [--max-seq 2048] [--raw] [--think] [--tokens]", 10, 0
msg_banner:     db "=== llm.asm Phase 07: Pure x86-64 NASM + Hand-Assembled Ampere SM86 SASS ===", 10
                db "    Zero libcuda.so | Zero libc | Zero nvcc/ptxas | Direct NVRM+GPFIFO+QMDv03_00", 10, 0
msg_load_ok:    db "[OK] Loaded .asmbin v2 into RTX 3090 GDDR6X VRAM + baked ", 0
msg_load_qmds:  db "-QMD chained GPU graph (", 0
msg_ms_end:     db " ms)", 10, 0
msg_load_err:   db "[FAIL] gpu_model_init failed: err=", 0
msg_rm_err:     db " rmStatus=", 0
msg_prompt_tok: db "[..] Prompt tokens: ", 0
msg_sep:        db 10, "--- Output ---", 10, 0
msg_stats1:     db 10, "--- Perf (RTX 3090, pure SM86 SASS, 0 libcuda) ---", 10, "Prefill: ", 0
msg_stats2:     db " tok in ", 0
msg_stats3:     db " ms (", 0
msg_stats4:     db " tok/s)", 10, "Decode:  ", 0
msg_stats5:     db " tok/s)", 10, 0
msg_tok_hdr:    db "Gen token IDs: ", 0
msg_sp:         db " ", 0
msg_nl:         db 10, 0

align 8
d_1e6:          dq 1000000.0
d_1e9:          dq 1000000000.0

section .bss
alignb 8
cfg_model:      resq 1
cfg_prompt:     resq 1
cfg_max_gen:    resq 1
cfg_gpu_idx:    resq 1
cfg_max_seq:    resq 1
cfg_raw:        resq 1
cfg_think:      resq 1
cfg_print_toks: resq 1
cfg_pp_serial:  resq 1
cfg_bench_pp:   resq 1

section .text
global _start

_start:
    ; Linux ELF entry: [rsp] = argc, [rsp+8] = argv[0], ...
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; 16-byte stack alignment

    ; Defaults
    mov     qword [rel cfg_model], 0
    lea     rax, [rel def_prompt]
    mov     [rel cfg_prompt], rax
    mov     qword [rel cfg_max_gen], 64
    mov     qword [rel cfg_gpu_idx], 0
    mov     qword [rel cfg_max_seq], 2048
    mov     qword [rel cfg_raw], 0
    mov     qword [rel cfg_think], 0
    mov     qword [rel cfg_print_toks], 0
    mov     qword [rel cfg_pp_serial], 0
    mov     qword [rel cfg_bench_pp], 0

    ; Parse CLI args
    mov     rbx, 1
.arg_lp:
    cmp     rbx, r12
    jae     .args_done
    mov     r14, [r13 + rbx*8]

    mov     rdi, r14
    lea     rsi, [rel opt_m]
    call    str_eq
    test    eax, eax
    jnz     .set_m

    mov     rdi, r14
    lea     rsi, [rel opt_p]
    call    str_eq
    test    eax, eax
    jnz     .set_p

    mov     rdi, r14
    lea     rsi, [rel opt_n]
    call    str_eq
    test    eax, eax
    jnz     .set_n

    mov     rdi, r14
    lea     rsi, [rel opt_gpu]
    call    str_eq
    test    eax, eax
    jnz     .set_gpu

    mov     rdi, r14
    lea     rsi, [rel opt_maxseq]
    call    str_eq
    test    eax, eax
    jnz     .set_maxseq

    mov     rdi, r14
    lea     rsi, [rel opt_raw]
    call    str_eq
    test    eax, eax
    jnz     .set_raw

    mov     rdi, r14
    lea     rsi, [rel opt_think]
    call    str_eq
    test    eax, eax
    jnz     .set_think

    mov     rdi, r14
    lea     rsi, [rel opt_tokens]
    call    str_eq
    test    eax, eax
    jnz     .set_tokens

    mov     rdi, r14
    lea     rsi, [rel opt_serial]
    call    str_eq
    test    eax, eax
    jnz     .set_serial

    mov     rdi, r14
    lea     rsi, [rel opt_bench_pp]
    call    str_eq
    test    eax, eax
    jnz     .set_bench_pp

    mov     rdi, r14
    lea     rsi, [rel opt_help]
    call    str_eq
    test    eax, eax
    jnz     .show_usage

    mov     rdi, r14
    lea     rsi, [rel opt_help2]
    call    str_eq
    test    eax, eax
    jnz     .show_usage

    inc     rbx
    jmp     .arg_lp

.set_m:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_model], rax
    inc     rbx
    jmp     .arg_lp

.set_p:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rax, [r13 + rbx*8]
    mov     [rel cfg_prompt], rax
    inc     rbx
    jmp     .arg_lp

.set_n:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_max_gen], rax
    inc     rbx
    jmp     .arg_lp

.set_gpu:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_gpu_idx], rax
    inc     rbx
    jmp     .arg_lp

.set_maxseq:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_max_seq], rax
    inc     rbx
    jmp     .arg_lp

.set_raw:
    mov     qword [rel cfg_raw], 1
    inc     rbx
    jmp     .arg_lp

.set_think:
    mov     qword [rel cfg_think], 1
    inc     rbx
    jmp     .arg_lp

.set_tokens:
    mov     qword [rel cfg_print_toks], 1
    inc     rbx
    jmp     .arg_lp

.set_serial:
    mov     qword [rel cfg_pp_serial], 1
    inc     rbx
    jmp     .arg_lp

.set_bench_pp:
    inc     rbx
    cmp     rbx, r12
    jae     .show_usage
    mov     rdi, [r13 + rbx*8]
    call    parse_u64
    mov     [rel cfg_bench_pp], rax
    inc     rbx
    jmp     .arg_lp

.show_usage:
    mov     edi, 2
    lea     rsi, [rel msg_usage]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.args_done:
    cmp     qword [rel cfg_model], 0
    je      .show_usage

    mov     edi, 2
    lea     rsi, [rel msg_banner]
    call    write_cstr

    ; 1. Load model + init RTX 3090 + DMA weights + bake 256 QMD graph
    call    sys_clock_ns
    mov     r14, rax                    ; t_load_0

    mov     rdi, [rel cfg_model]
    mov     rsi, [rel cfg_max_seq]
    mov     edx, [rel cfg_gpu_idx]
    call    gpu_model_init
    test    rax, rax
    jns     .loaded_ok

    neg     rax
    push    rax
    mov     edi, 2
    lea     rsi, [rel msg_load_err]
    call    write_cstr
    pop     rsi
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_rm_err]
    call    write_cstr
    lea     rax, [rel g_gpu]
    mov     esi, [rax + 84]
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr
    mov     edi, 1
    call    sys_exit_group

.loaded_ok:
    call    sys_clock_ns
    sub     rax, r14
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    sub     rsp, 16
    vmovsd  [rsp], xmm0
    mov     edi, 2
    lea     rsi, [rel msg_load_ok]
    call    write_cstr
    lea     rax, [rel g_gmod]
    mov     esi, [rax + 236]            ; GMOD_NUM_QMDS_DEC (e.g. 145)
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_load_qmds]
    call    write_cstr
    mov     edi, 2
    vmovsd  xmm0, [rsp]
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_ms_end]
    call    write_cstr
    add     rsp, 16

    ; 2. Tokenize prompt (or synthesize N tokens when --bench-pp N is set)
    lea     rbx, [rel g_ctx]
    mov     r12, [rel cfg_bench_pp]
    test    r12, r12
    jz      .do_tokenize
    cmp     r12, [rbx + CTX_MAX_SEQ]
    jbe     .bp_cap_ok
    mov     r12, [rbx + CTX_MAX_SEQ]
.bp_cap_ok:
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     ecx, ecx
.bp_fill_lp:
    cmp     rcx, r12
    jae     .tokens_ready
    lea     eax, [ecx + 100]
    and     eax, 0x3fff
    mov     [rbp + rcx*4], eax
    inc     rcx
    jmp     .bp_fill_lp

.do_tokenize:
    mov     rdi, [rel cfg_prompt]
    mov     rsi, [rbx + CTX_BUF_PROMPT]
    mov     rdx, MAX_PROMPT_TOKENS
    mov     rcx, [rel cfg_raw]
    mov     r8,  [rel cfg_think]
    call    tok_build_chat_prompt
    mov     r12, rax                    ; r12 = n_prompt_tokens
.tokens_ready:
    test    r12, r12
    jz      .exit_ok

    mov     edi, 2
    lea     rsi, [rel msg_prompt_tok]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_sep]
    call    write_cstr

    ; 3. Prefill: Batched Tensor Core (IMMA.16832) by default when n_prompt >= 2!
    call    sys_clock_ns
    mov     r14, rax                    ; t_pref_0

    xor     r13d, r13d                  ; pos = 0
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     r15d, r15d                  ; next_tok

    cmp     qword [rel cfg_pp_serial], 0
    jne     .prefill_lp
    cmp     r12, 2
    jb      .prefill_lp

    mov     rdi, rbp                    ; prompt_ids_ptr
    mov     rsi, r12                    ; n_tokens
    xor     edx, edx                    ; start_pos = 0
    mov     ecx, 1                      ; compute_logits = 1
    cmp     qword [rel cfg_max_gen], 0
    jne     .do_batch_pp
    xor     ecx, ecx                    ; -n 0 -> skip lm_head (apples-to-apples pp bench!)
.do_batch_pp:
    call    gpu_prefill_batch
    mov     r15d, eax                   ; first generated token (when compute_logits=1)
    mov     r13, r12                    ; pos = n_prompt_tokens
    jmp     .prefill_done

.prefill_lp:
    cmp     r13, r12
    jae     .prefill_done
    mov     edi, [rbp + r13*4]          ; tok_id
    mov     rsi, r13                    ; pos
    xor     edx, edx                    ; compute_logits = 0
    lea     rax, [r13 + 1]
    cmp     rax, r12
    jne     .do_pref_fwd
    cmp     qword [rel cfg_max_gen], 0
    je      .do_pref_fwd
    mov     edx, 1                      ; last prompt token -> compute logits + argmax!
.do_pref_fwd:
    call    gpu_forward
    mov     r15d, eax                   ; next_tok (valid on last prompt token)
    inc     r13
    jmp     .prefill_lp

.prefill_done:
    call    sys_clock_ns
    sub     rax, r14
    push    rax                         ; [rsp] = pref_ns

    ; 4. Decode loop (greedy argmax directly on RTX 3090!)
    call    sys_clock_ns
    mov     r14, rax                    ; t_dec_0

    xor     ebp, ebp                    ; n_gen = 0
    ; First generated token is already in r15d (from last prefill step!)
.decode_lp:
    cmp     rbp, [rel cfg_max_gen]
    jae     .decode_done
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .decode_done

    ; Check EOS
    cmp     r15, [rbx + CTX_EOS_1]
    je      .decode_done
    cmp     r15, [rbx + CTX_EOS_2]
    je      .decode_done

    ; Record token ID & stream decoded UTF-8 to stdout
    mov     rax, [rbx + CTX_BUF_GEN]
    mov     [rax + rbp*4], r15d
    inc     rbp

    mov     edi, r15d
    call    tok_write_stdout

    ; If we already hit max_gen or max_seq, skip trailing forward
    cmp     rbp, [rel cfg_max_gen]
    jae     .decode_done
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .decode_done

    ; Run next decode step on RTX 3090 (1 doorbell write -> 256 SM86 SASS kernels!)
    mov     edi, r15d
    mov     rsi, r13
    mov     edx, 1
    call    gpu_forward
    mov     r15d, eax
    inc     r13
    jmp     .decode_lp

.decode_done:
    call    sys_clock_ns
    sub     rax, r14                    ; rax = dec_ns
    pop     r14                         ; r14 = pref_ns
    push    rax                         ; [rsp] = dec_ns

    ; Optional: print raw generated token IDs for exact parity verification
    cmp     qword [rel cfg_print_toks], 0
    je      .print_stats
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr
    mov     edi, 2
    lea     rsi, [rel msg_tok_hdr]
    call    write_cstr
    xor     r13d, r13d
.ptok_lp:
    cmp     r13, rbp
    jae     .ptok_done
    mov     rax, [rbx + CTX_BUF_GEN]
    mov     esi, [rax + r13*4]
    mov     edi, 2
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_sp]
    call    write_cstr
    inc     r13
    jmp     .ptok_lp
.ptok_done:
    mov     edi, 2
    lea     rsi, [rel msg_nl]
    call    write_cstr

.print_stats:
    pop     r15                         ; r15 = dec_ns
    ; Print Prefill stats
    mov     edi, 2
    lea     rsi, [rel msg_stats1]
    call    write_cstr
    mov     edi, 2
    mov     rsi, r12
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_stats2]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r14
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_stats3]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, r14
    vdivsd  xmm0, xmm0, xmm1
    mov     edi, 2
    call    write_f64_2dp

    ; Print Decode stats (note: n_gen - 1 forward calls happened during decode loop,
    ; first token came from last prefill step; report (n_gen - 1) decode forwards!)
    mov     edi, 2
    lea     rsi, [rel msg_stats4]
    call    write_cstr
    mov     r13, rbp
    cmp     r13, 1
    jbe     .dec_zero
    dec     r13
    jmp     .dec_print
.dec_zero:
    xor     r13d, r13d
.dec_print:
    mov     edi, 2
    mov     rsi, r13
    call    write_u64
    mov     edi, 2
    lea     rsi, [rel msg_stats2]
    call    write_cstr
    vcvtsi2sd xmm0, xmm0, r15
    vdivsd  xmm0, xmm0, [rel d_1e6]
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_stats3]
    call    write_cstr
    test    r15, r15
    jz      .dec_zero_tps
    vcvtsi2sd xmm0, xmm0, r13
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, r15
    vdivsd  xmm0, xmm0, xmm1
    jmp     .dec_print_tps
.dec_zero_tps:
    vxorpd  xmm0, xmm0, xmm0
.dec_print_tps:
    mov     edi, 2
    call    write_f64_2dp
    mov     edi, 2
    lea     rsi, [rel msg_stats5]
    call    write_cstr

.exit_ok:
    xor     edi, edi
    call    sys_exit_group
