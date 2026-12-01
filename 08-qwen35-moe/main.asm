bits 64
default rel
%define CHUNK 512
%include "nvrm_consts.inc"
extern gpu_init,gpu_alloc,gpu_fill_qmd_base,gpu_submit_compute,gpu_wait_u64,gpu_dma_copy
extern sys_openat_ro,sys_close,sys_fstat,sys_mmap_file,sys_write_all
extern write_f64_2dp
extern sys_write_str,sys_print_u64,str_eq,str_len,parse_u64,sys_clock_ns
extern sass_begin,sass_end
%macro DECLARE_TYPES 1
extern %1 %+ _f32,%1 %+ _f16,%1 %+ _q8,%1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
%endmacro
DECLARE_TYPES k_gemv
DECLARE_TYPES k_embed
DECLARE_TYPES k_moe_expert_gate_up_swiglu
DECLARE_TYPES k_moe_expert_down_accum
extern k_argmax_tiles,k_argmax_token,k_l2_128,k_norm,k_add,k_swiglu,k_attn_gate,k_shared_gate,k_conv4,k_delta128
extern k_moe_router_topk_sm86,k_rope,k_attn128,k_attn256
extern k_embed_q8_fast,k_gemv_q8_1w,k_gemv_q8_4w,k_gemv_q8_swiglu_1w,k_gemv_q8_swiglu_4w
extern k_gemv_q4k_1w,k_moe_gate_up_swiglu_q4k,k_moe_down_q5k_accum,k_gemv_q6k_1w,k_gemv_f32_4w
extern k_rmsnorm_256,k_conv4_l2_fused,k_delta128_fast,k_rmsnorm_swiglu_heads
extern k_qk_norm_rope_kv,k_attn_gate_128,k_attn_gate_256
extern k_argmax_fast_p1,k_argmax_fast_p2,k_vec_add_128,k_moe_router_topk_256
extern k_gemm_q8_0_hmma_sm86,k_gemm_f32_hmma_sm86
extern k_moe_bucket_512,k_moe_grouped_q4k_hmma,k_moe_grouped_q5k_hmma,k_moe_scatter_add
extern k_moe_bucket_p1_cnt,k_moe_bucket_p2_scan,k_moe_bucket_p3_scatter
extern k_delta_gates_precompute,k_delta128_prefill,k_attn_gate_256_prefill
section .rodata
usage: db 'qwen35 -m MODEL --gpu N [-p TEXT | --chat | --token ID] [-n COUNT] [--raw] [--no-think] [--tokens] [--max-seq N] [--inspect | --upload | --tokenize]',10,0
m_opt: db '-m',0
gpu_opt: db '--gpu',0
inspect_opt: db '--inspect',0
upload_opt: db '--upload',0
uploaded: db 'VRAM upload complete',10,0
tensor_msg: db 'tensor count = ',0
token_opt: db '--token',0
chunk_opt: db '--prefill-chunk',0
max_opt: db '--max-seq',0
count_opt: db '-n',0
chat_opt: db '--chat',0
raw_opt: db '--raw',0
prompt_opt: db '-p',0
nothink_opt: db '--no-think',0
detok_opt: db '--detokenize',0
tokenize_opt: db '--tokenize',0
input_ids_opt: db '--input-ids',0
dump_opt: db '--dump-logits',0
bench_opt: db '--bench',0
ids_opt: db '--tokens',0
newline: db 10,0
section .bss
model_path: resq 1
inspect: resb 1
device: resd 1
first_id: resd 1
token_mode: resb 1
gen_count: resq 1
section .text
global _start
_start:
    mov dword [device],-1
    mov qword [max_seq],4096
    mov qword [gen_count],32
    mov qword [prompt_text],prompt_default
    pop r15
    dec r15
    lea r14,[rsp+8]
.options:
    test r15,r15
    jz .run
    mov r13,[r14]
    add r14,8
    dec r15
%macro OPTION 2
    mov rdi,r13
    lea rsi,[%1]
    call str_eq
    test eax,eax
    jnz %2
%endmacro
    OPTION m_opt,.model
    OPTION gpu_opt,.gpu
    OPTION inspect_opt,.inspect
    OPTION upload_opt,.upload
    OPTION token_opt,.token
    OPTION max_opt,.max
    OPTION chunk_opt,.chunk
    OPTION count_opt,.count
    OPTION prompt_opt,.prompt
    OPTION chat_opt,.chat
    OPTION raw_opt,.raw
    OPTION nothink_opt,.nothink
    OPTION tokenize_opt,.tokenize
    OPTION detok_opt,.detokenize
    OPTION ids_opt,.ids
    OPTION bench_opt,.bench
    OPTION dump_opt,.dump
    OPTION input_ids_opt,.input_ids
    jmp usage_error
.input_ids:
    call next_option
    mov [ids_file],rdi
    jmp .options
.dump:
    mov byte [dump_mode],1
    jmp .options
.bench:
    mov byte [bench_mode],1
    jmp .options
.prompt:
    call next_option
    mov [prompt_text],rdi
    jmp .options
.chat:
    mov byte [chat_mode],1
    jmp .options
.raw:
    mov byte [raw_mode],1
    jmp .options
.nothink:
    mov byte [no_think],1
    jmp .options
.detokenize:
    mov byte [encode_mode],2
    jmp .options
.tokenize:
    mov byte [encode_mode],1
    jmp .options
.ids:
    mov byte [show_ids],1
    jmp .options
.token:
    call next_option
    call number
    mov [first_id],eax
    mov byte [token_mode],1
    jmp .options
.chunk:
    call next_option
    call number
    test eax,eax
    jz usage_error
    cmp eax,CHUNK
    ja usage_error
    mov [prefill_limit],rax
    jmp .options
.max:
    call next_option
    call number
    mov [max_seq],rax
    jmp .options
.count:
    call next_option
    call number
    mov [gen_count],rax
    jmp .options
.model:
    call next_option
    mov [model_path],rdi
    jmp .options
.gpu:
    call next_option
    call number
    mov [device],eax
    jmp .options
.inspect:
    mov byte [inspect],1
    jmp .options
.upload:
    mov byte [inspect],2
    jmp .options
.run:
    mov rdi,[model_path]
    test rdi,rdi
    jz usage_error
    call gg_open
    cmp byte [inspect],1
    jne .configure
    call graph_init
    lea rdi,[tensor_msg]
    call sys_write_str
    mov rdi,[tensor_count]
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    jmp success
.configure:
    cmp byte [encode_mode],0
    je .inference
    call tokenizer_init
    cmp byte [encode_mode],2
    je detokenize_only
    jmp tokenize_only
.inference:
    call graph_init
    call tokenizer_init
    mov edi,[device]
    cmp edi,64
    jae usage_error
    call device_init
    cmp byte [inspect],2
    jne .allocate
    lea rdi,[uploaded]
    call sys_write_str
    jmp success
.allocate:
    call graph_alloc
    cmp byte [dump_mode],1
    je dump_logits
    cmp byte [bench_mode],1
    je benchmark
    cmp byte [chat_mode],1
    je chat_loop
    cmp byte [token_mode],1
    je .numbers
    call run_turn
    jmp success
.numbers:
    mov r15,[gen_count]
.generate:
    test r15,r15
    jz success
    mov edi,[first_id]
    call decode_step_and_head
    mov [first_id],eax
    mov edi,eax
    call sys_print_u64
    lea rdi,[newline]
    call sys_write_str
    dec r15
    jmp .generate
success:
    xor edi,edi
    mov eax,231
    syscall
next_option:
    test r15,r15
    jz usage_error
    mov rdi,[r14]
    add r14,8
    dec r15
    ret
number:
    xor eax,eax
    cmp byte [rdi],0
    je usage_error
.digit:
    movzx ecx,byte [rdi]
    test ecx,ecx
    jz .done
    sub ecx,'0'
    cmp ecx,9
    ja usage_error
    imul rax,rax,10
    add rax,rcx
    cmp rax,0x7fffffff
    ja usage_error
    inc rdi
    jmp .digit
.done:
    ret
usage_error:
    lea rdi,[usage]
fatal:
    call sys_write_str
    mov edi,1
    mov eax,231
    syscall
%include "gguf_qwen35.asm"
%include "host_device.asm"
%include "host_graph.asm"
%include "host_tokenizer.asm"
%include "host_chat.asm"
