%define CHUNK 16
%define MAX_WIDTH 32768
%define BUFFER_SIZE (CHUNK*MAX_WIDTH*4)
section .rodata
recurrent_key: db 'attention.recurrent_layers',0
one: dd 1.0
state_err: db 'Unsupported model geometry or tensor',10,0
seq_err: db 'Maximum sequence length exceeded',10,0
emb_name: db 'token_embd.weight',0
lm_name: db 'output.weight',0
final_norm_name: db 'output_norm.weight',0
%macro TABLE 1
    dq %1 %+ _f32,%1 %+ _f16,0,0,0,0,0,0,%1 %+ _q8,0,0,0
    dq %1 %+ _q4k,%1 %+ _q5k,%1 %+ _q6k
%endmacro
gemv_types: TABLE k_gemv
embed_types: TABLE k_embed
expert_gate_up_types: TABLE k_moe_expert_gate_up_swiglu
expert_down_types: TABLE k_moe_expert_down_accum
section .bss
nlayer: resq 1
nlinear: resq 1
interval: resq 1
recurrent_flags: resq 1
dim: resq 1
nhead: resq 1
nkv: resq 1
hdim: resq 1
rope_dim: resq 1
theta: resq 1
epsilon: resq 1
hkey: resq 1
hvalue: resq 1
experts: resq 1
topk: resq 1
qwidth: resq 1
kvwidth: resq 1
keywidth: resq 1
valuewidth: resq 1
convwidth: resq 1
vocab: resq 1
ffwidth: resq 1
sharedwidth: resq 1
expert_scale: resq 1
embed: resq 1
lm_head: resq 1
final_norm: resq 1
max_seq: resq 1
position: resq 1
batch: resq 1
keybuf: resb 128
layers: resq 64*40
state_ptrs: resq 64*2
ssm_bytes: resq 1
conv_bytes: resq 1
kv_bytes: resq 1
temp: resq 1
sx: resq 1
sx_norm: resq 1
sqkv: resq 1
sz: resq 1
sa: resq 1
sb: resq 1
sconv: resq 1
sq: resq 1
sk: resq 1
sout: resq 1
snorm: resq 1
sgate: resq 1
sup: resq 1
sdn: resq 1
sroute: resq 1
sids: resq 1
sprob: resq 1
srouted: resq 1
logits: resq 1
token_ids_va: resq 1
rope_va: resq 1
head_in: resq 1
kv_at: resq 1
rope_freq: resd 256
section .text
bad_shape:
    lea rdi,[state_err]
    jmp fatal
; Append a null-terminated string. Leave RDI on the terminating byte.
append_str:
    lodsb
    stosb
    test al,al
    jnz append_str
    dec rdi
    ret
; Read architecture-specific U32 or F32 scalar metadata, default zero.
parameter_address:
    push rdi
    lea rdi,[key_arch]
    call gg_meta
    mov rcx,[rax+4]
    lea rsi,[rax+12]
    lea rdi,[keybuf]
    rep movsb
    mov al,'.'
    stosb
    pop rsi
    call append_str
    lea rdi,[keybuf]
    jmp gg_meta
parameter:
    call parameter_address
    test rax,rax
    jz .done
    mov ecx,[rax]
    cmp ecx,4
    je .load
    cmp ecx,6
    jne bad_shape
.load:
    mov eax,[rax+4]
.done:
    ret
%macro PARAM 2
section .rodata
%%key: db %2,0
section .text
    lea rdi,[%%key]
    call parameter
    mov [%1],rax
%endmacro
%macro RANGE 3
    cmp qword [%1],%2
    jb bad_shape
    cmp qword [%1],%3
    ja bad_shape
%endmacro
%macro REQUIRED 2
    lea rdi,[%2]
    call gg_tensor
    test rax,rax
    jz bad_shape
    mov [%1],rax
%endmacro
graph_init:
    PARAM nlayer,'block_count'
    PARAM interval,'full_attention_interval'
    cmp qword [interval],0
    jne .interval
    mov qword [interval],4
.interval:
    lea rdi,[recurrent_key]
    call parameter_address
    mov [recurrent_flags],rax
    test rax,rax
    jz .schedule
    cmp dword [rax],9
    jne bad_shape
    cmp dword [rax+4],7
    jne bad_shape
    mov rcx,[rax+8]
    cmp rcx,[nlayer]
    jb bad_shape
.schedule:
    PARAM dim,'embedding_length'
    PARAM nhead,'attention.head_count'
    PARAM nkv,'attention.head_count_kv'
    PARAM hdim,'attention.key_length'
    PARAM rope_dim,'rope.dimension_count'
    PARAM theta,'rope.freq_base'
    PARAM epsilon,'attention.layer_norm_rms_epsilon'
    PARAM hkey,'ssm.group_count'
    PARAM hvalue,'ssm.time_step_rank'
    PARAM experts,'expert_count'
    PARAM topk,'expert_used_count'
    PARAM expert_scale,'expert_weights_scale'
    cmp dword [expert_scale],0
    jne .scale
    mov dword [expert_scale],0x3f800000
.scale:
    cmp qword [experts],0
    jne .expert_width
    PARAM ffwidth,'feed_forward_length'
    jmp .ff_size
.expert_width:
    PARAM ffwidth,'expert_feed_forward_length'
    PARAM sharedwidth,'expert_shared_feed_forward_length'
    RANGE sharedwidth,32,MAX_WIDTH
    test byte [sharedwidth],31
    jnz bad_shape
.ff_size:
    RANGE ffwidth,32,MAX_WIDTH
    test byte [ffwidth],31
    jnz bad_shape
    PARAM temp,'ssm.state_size'
    RANGE temp,128,128
    PARAM temp,'ssm.conv_kernel'
    RANGE temp,4,4
    RANGE nlayer,1,64
    RANGE dim,32,4096
    RANGE nhead,1,64
    RANGE nkv,1,64
    RANGE hkey,1,32
    RANGE hvalue,1,64
    RANGE rope_dim,2,256
    RANGE max_seq,1,32768
    test byte [dim],31
    jnz bad_shape
    test byte [rope_dim],1
    jnz bad_shape
    RANGE experts,0,512
    RANGE topk,0,16
    mov rax,[experts]
    cmp rax,[topk]
    jb bad_shape
    test rax,rax
    jnz .has_experts
    cmp qword [topk],0
    jne bad_shape
    jmp .dense
.has_experts:
    mov rax,[topk]
    imul rax,[dim]
    cmp rax,MAX_WIDTH
    ja bad_shape
    mov rax,[topk]
    imul rax,[ffwidth]
    cmp rax,MAX_WIDTH
    ja bad_shape
    cmp qword [topk],0
    je bad_shape
.dense:
    cmp qword [hdim],128
    je .hdim
    cmp qword [hdim],256
    jne bad_shape
.hdim:
    mov rax,[hdim]
    cmp rax,[rope_dim]
    jb bad_shape
    imul rax,[nhead]
    cmp rax,MAX_WIDTH/2
    ja bad_shape
    mov [qwidth],rax
    mov rax,[hdim]
    imul rax,[nkv]
    mov [kvwidth],rax
    imul rax,[max_seq]
    shl rax,2
    mov [kv_bytes],rax
    mov rax,[hkey]
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    shl rax,7
    mov [keywidth],rax
    mov rcx,[hvalue]
    shl rcx,7
    mov [valuewidth],rcx
    lea rax,[rcx+rax*2]
    mov [convwidth],rax
    imul rax,12
    mov [conv_bytes],rax
    shl rcx,9
    mov [ssm_bytes],rcx
    mov rax,[nhead]
    xor edx,edx
    div qword [nkv]
    test rdx,rdx
    jnz bad_shape
    lea rcx,[rax-1]
    test rax,rcx
    jnz bad_shape
    REQUIRED embed,emb_name
    mov ecx,[rax+tensor.n]
    mov [vocab],rcx
    cmp ecx,262144
    ja bad_shape
    lea rdi,[lm_name]
    call gg_tensor
    test rax,rax
    cmovz rax,[embed]
    mov [lm_head],rax
    REQUIRED final_norm,final_norm_name
    ; Verify physical shapes before transferring weights to the GPU. The final
    ; dimension indexes an expert, and row bytes always refer to one row.
%macro SHAPE 4-5 0
    mov rdi,%1
    test rdi,rdi
    jz bad_shape
    mov rax,%2
    cmp [rdi+tensor.k],eax
    jne bad_shape
    mov rax,%3
    cmp [rdi+tensor.n],eax
    jne bad_shape
    mov rax,%4
    cmp [rdi+tensor.experts],eax
    jne bad_shape
    mov eax,[rdi+tensor.type]
    %if %5
        test eax,eax
        jnz bad_shape
    %else
        cmp qword [gemv_types+rax*8],0
        je bad_shape
    %endif
%endmacro
    SHAPE [embed],[dim],[vocab],1
    SHAPE [lm_head],[dim],[vocab],1
    SHAPE [final_norm],[dim],1,1,1
    xor r12d,r12d
    lea r13,[layers]
.layer:
    lea rdi,[keybuf]
    mov dword [rdi],'blk.'
    add rdi,4
    mov eax,r12d
    cmp eax,10
    jb .digit
    xor edx,edx
    mov ecx,10
    div ecx
    add al,'0'
    stosb
    mov eax,edx
.digit:
    add al,'0'
    stosb
    mov al,'.'
    stosb
    mov r14,rdi
    %assign field 0
%macro FIELD 2
    %xdefine %1 (8*field)
    %assign field field+1
section .rodata
%%name: db %2,0
section .text
    mov rdi,r14
    lea rsi,[%%name]
    call append_str
    lea rdi,[keybuf]
    call gg_tensor
    mov [r13+%1],rax
%endmacro
    FIELD AN,'attn_norm.weight'
    FIELD PN,'post_attention_norm.weight'
    FIELD QKV,'attn_qkv.weight'
    FIELD Z,'attn_gate.weight'
    FIELD ALPHA,'ssm_alpha.weight'
    FIELD BETA,'ssm_beta.weight'
    FIELD CONV,'ssm_conv1d.weight'
    FIELD ACOEF,'ssm_a'
    FIELD DT,'ssm_dt.bias'
    FIELD SN,'ssm_norm.weight'
    FIELD SO,'ssm_out.weight'
    FIELD WQ,'attn_q.weight'
    FIELD WK,'attn_k.weight'
    FIELD WV,'attn_v.weight'
    FIELD WO,'attn_output.weight'
    FIELD QN,'attn_q_norm.weight'
    FIELD KN,'attn_k_norm.weight'
    FIELD DG,'ffn_gate.weight'
    FIELD DU,'ffn_up.weight'
    FIELD DDW,'ffn_down.weight'
    FIELD ROUTER,'ffn_gate_inp.weight'
    FIELD EG,'ffn_gate_exps.weight'
    FIELD EU,'ffn_up_exps.weight'
    FIELD ED,'ffn_down_exps.weight'
    FIELD SG,'ffn_gate_shexp.weight'
    FIELD SU,'ffn_up_shexp.weight'
    FIELD SD,'ffn_down_shexp.weight'
    FIELD SROUTER,'ffn_gate_inp_shexp.weight'
    mov rcx,[recurrent_flags]
    test rcx,rcx
    jz .interval_flag
    movzx edx,byte [rcx+r12+16]
    jmp .validate_flag
.interval_flag:
    lea rax,[r12+1]
    xor edx,edx
    div qword [interval]
.validate_flag:
    test edx,edx
    setnz al
    cmp qword [r13+QKV],0
    setne cl
    cmp al,cl
    jne bad_shape
    movzx eax,al
    add [nlinear],rax
    SHAPE [r13+AN],[dim],1,1,1
    SHAPE [r13+PN],[dim],1,1,1
    cmp qword [r13+QKV],0
    je .full_shapes
    SHAPE [r13+QKV],[dim],[convwidth],1
    SHAPE [r13+Z],[dim],[valuewidth],1
    SHAPE [r13+ALPHA],[dim],[hvalue],1
    SHAPE [r13+BETA],[dim],[hvalue],1
    SHAPE [r13+CONV],4,[convwidth],1,1
    SHAPE [r13+ACOEF],[hvalue],1,1,1
    SHAPE [r13+DT],[hvalue],1,1,1
    SHAPE [r13+SN],128,1,1,1
    SHAPE [r13+SO],[valuewidth],[dim],1
    jmp .ff_shapes
.full_shapes:
    mov rcx,[qwidth]
    add rcx,rcx
    SHAPE [r13+WQ],[dim],rcx,1
    SHAPE [r13+WK],[dim],[kvwidth],1
    SHAPE [r13+WV],[dim],[kvwidth],1
    SHAPE [r13+WO],[qwidth],[dim],1
    SHAPE [r13+QN],[hdim],1,1,1
    SHAPE [r13+KN],[hdim],1,1,1
.ff_shapes:
    cmp qword [experts],0
    je .ff_dense
    SHAPE [r13+ROUTER],[dim],[experts],1
    SHAPE [r13+EG],[dim],[ffwidth],[experts]
    SHAPE [r13+EU],[dim],[ffwidth],[experts]
    SHAPE [r13+ED],[ffwidth],[dim],[experts]
    SHAPE [r13+SG],[dim],[sharedwidth],1
    SHAPE [r13+SU],[dim],[sharedwidth],1
    SHAPE [r13+SD],[sharedwidth],[dim],1
    SHAPE [r13+SROUTER],[dim],1,1
    jmp .checked
.ff_dense:
    SHAPE [r13+DG],[dim],[ffwidth],1
    SHAPE [r13+DU],[dim],[ffwidth],1
    SHAPE [r13+DDW],[ffwidth],[dim],1
.checked:
    add r13,320
    inc r12
    cmp r12,[nlayer]
    jb .layer
    ret
; Allocate bounded token-major activation slots and the exact per-layer cache.
graph_alloc:
    mov edi,18*BUFFER_SIZE
    xor esi,esi
    call alloc_checked
    lea rdi,[sx]
    mov ecx,18
.buffers:
    stosq
    add rax,BUFFER_SIZE
    loop .buffers
    mov edi,1<<20
    xor esi,esi
    call alloc_checked
    mov [logits],rax
    mov rax,[ctrl]
    add rax,0x3000
    mov [token_ids_va],rax
    add rax,0x1000
    mov [rope_va],rax
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    mov rdi,[kv_bytes]
    mov r15,rdi
    cmp qword [r13+QKV],0
    je .alloc
    mov rdi,[conv_bytes]
    mov r15,[ssm_bytes]
.alloc:
    xor esi,esi
    call alloc_checked
    mov [r14],rax
    mov rdi,r15
    xor esi,esi
    call alloc_checked
    mov [r14+8],rax
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer
    ; Cache inverse frequencies. x87 implements 2^x with its integer and
    ; fractional parts. Inputs use the text MRoPE position on all axes.
    xor ecx,ecx
.freq:
    cvtsi2ss xmm0,ecx
    addss xmm0,xmm0
    cvtsi2ss xmm1,qword [rope_dim]
    divss xmm0,xmm1
    movss [temp],xmm0
    fld dword [temp]
    fchs
    fld dword [theta]
    fyl2x
    fld st0
    frndint
    fxch st1
    fsub st0,st1
    f2xm1
    fld1
    faddp
    fscale
    fstp st1
    fstp dword [rope_freq+rcx*4]
    inc ecx
    lea eax,[rcx*2]
    cmp rax,[rope_dim]
    jb .freq
clear_state:
    mov qword [position],0
    mov rdi,[stage]
    xor eax,eax
    mov rcx,[ssm_bytes]
    cmp rcx,[conv_bytes]
    cmovb rcx,[conv_bytes]
    shr rcx,3
    rep stosq
    sfence
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.zero:
    cmp qword [r13+QKV],0
    je .skip
    mov rdi,[r14]
    mov rsi,[stage]
    mov rdx,[conv_bytes]
    call gpu_dma_copy
    mov rdi,[r14+8]
    mov rsi,[stage]
    mov rdx,[ssm_bytes]
    call gpu_dma_copy
.skip:
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .zero
    ret
; Graph construction macros share the constant-buffer ABI with kernels.asm.
%macro ARG 2
    mov rax,%2
    mov [args+8*%1],rax
%endmacro
%macro WEIGHT 2
    mov rax,%2
    test rax,rax
    jz bad_shape
    cmp dword [rax+tensor.type],0
    jne bad_shape
    mov rax,[rax+tensor.offset]
    add rax,[weights]
    mov [args+8*%1],rax
%endmacro
%macro OP 2
    mov edi,%1
    mov rsi,%2
    call launch
%endmacro
; W, input VA, output VA, active ranks, input ranks, indexed flag.
%macro GEMV 3-7 1,1,0,gemv_types
    mov rdx,%1
    test rdx,rdx
    jz bad_shape
    ARG 0,[rdx+tensor.offset]
    mov rax,[weights]
    add [args],rax
    ARG 1,%2
    ARG 2,%3
    ARG 3,[sids]
    mov eax,[rdx+tensor.k]
    mov [args+32],rax
    mov rcx,[rdx+tensor.row]
    mov [args+40],rcx
    mov esi,[rdx+tensor.n]
    mov [args+48],rsi
    ARG 7,%4
    %ifnidn %7,expert_down_types
        mov [grid_z],eax
    %endif
    ARG 8,%5
    ARG 9,%6
    mov ecx,[rdx+tensor.type]
    mov edi,[%7+rcx*8]
    test edi,edi
    jz bad_shape
    call launch
    mov dword [grid_z],1
%endmacro
; x, learned scale or 0, destination, width, input head stride, input token
; stride, output token stride, number of heads. Omitting the scale selects L2.
%macro NORM 8
    ARG 0,%1
    %ifidn %2,0
        ARG 1,0
        ARG 9,0
    %else
        WEIGHT 1,%2
        ARG 9,1
    %endif
    ARG 2,%3
    ARG 3,%4
    ARG 4,%5
    ARG 5,%6
    ARG 6,%7
    ARG 7,[epsilon]
    movss xmm0,[one]
    %ifnidn %2,0
        cvtsi2ss xmm1,qword [args+24]
        divss xmm0,xmm1
    %endif
    movss [args+64],xmm0
    %ifidn %2,0
        OP k_l2_128,%8
    %else
        OP k_norm,%8
    %endif
%endmacro
%macro VECTOR 6
    ARG 0,%2
    ARG 1,%3
    ARG 2,%4
    ARG 3,%5
    ARG 4,%6
    mov rsi,[args+24]
    add rsi,31
    shr rsi,5
    OP %1,rsi
%endmacro

; Process a chunk at the current absolute position. RSI = host token IDs,
; EDX = token count. The final token's hidden state is retained for the head.
forward:
    test edx,edx
    jz bad_shape
    cmp edx,CHUNK
    ja bad_shape
    xor ecx,ecx
.ids:
    mov eax,[rsi+rcx*4]
    cmp rax,[vocab]
    jae bad_vocab
    inc ecx
    cmp ecx,edx
    jb .ids
    mov [batch],rdx
    mov [grid_y],edx
    mov rax,[position]
    add rax,rdx
    cmp rax,[max_seq]
    ja .capacity
    mov rdi,[token_ids_va]
    mov rcx,rdx
    rep movsd
    ; Compute the per-position rotary angles for the entire chunk once.
    xor ebx,ebx
    mov rdi,[rope_va]
.angle_token:
    mov rax,[position]
    add rax,rbx
    cvtsi2ss xmm0,rax
    xor ecx,ecx
    mov rdx,[rope_dim]
    shr rdx,1
.angle_pair:
    movss xmm1,[rope_freq+rcx*4]
    mulss xmm1,xmm0
    movss [temp],xmm1
    fld dword [temp]
    fsincos
    fstp dword [rdi+rcx*4]
    lea r8,[rdi+rdx*4]
    fstp dword [r8+rcx*4]
    inc rcx
    cmp rcx,rdx
    jb .angle_pair
    lea rdi,[rdi+rdx*8]
    inc rbx
    cmp rbx,[batch]
    jb .angle_token
    sfence
    mov rdx,[embed]
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args],rax
    ARG 2,[sx]
    ARG 3,[token_ids_va]
    ARG 4,[dim]
    ARG 5,[rdx+tensor.row]
    mov eax,[rdx+tensor.type]
    mov edi,[embed_types+rax*8]
    test edi,edi
    jz bad_shape
    mov esi,1
    call launch
    xor r12d,r12d
    lea r13,[layers]
    lea r14,[state_ptrs]
.layer:
    NORM [sx],[r13+AN],[sx_norm],[dim],[dim],[dim],[dim],1
    cmp qword [r13+QKV],0
    je .attention
    GEMV [r13+QKV],[sx_norm],[sqkv]
    GEMV [r13+Z],[sx_norm],[sz]
    GEMV [r13+ALPHA],[sx_norm],[sa]
    GEMV [r13+BETA],[sx_norm],[sb]
    ARG 0,[sqkv]
    WEIGHT 1,[r13+CONV]
    ARG 2,[r14]
    ARG 3,[sconv]
    ARG 4,[convwidth]
    ARG 5,[batch]
    mov dword [grid_y],1
    mov rsi,[convwidth]
    shr rsi,5
    OP k_conv4,rsi
    mov eax,[batch]
    mov [grid_y],eax
    NORM [sconv],0,[sq],128,128,[convwidth],[keywidth],[hkey]
    mov rax,[keywidth]
    shl rax,2
    add rax,[sconv]
    mov [temp],rax
    NORM [temp],0,[sk],128,128,[convwidth],[keywidth],[hkey]
    ARG 0,[sq]
    ARG 1,[sk]
    mov rax,[keywidth]
    shl rax,3
    add rax,[sconv]
    mov [args+16],rax
    ARG 3,[sa]
    ARG 4,[sb]
    WEIGHT 5,[r13+ACOEF]
    WEIGHT 6,[r13+DT]
    ARG 7,[r14+8]
    ARG 8,[sout]
    ARG 9,[hkey]
    ARG 10,[hvalue]
    ARG 11,[convwidth]
    ARG 12,[batch]
    mov dword [grid_y],1
    OP k_delta128,[valuewidth]
    mov eax,[batch]
    mov [grid_y],eax
    NORM [sout],[r13+SN],[snorm],128,128,[valuewidth],[valuewidth],[hvalue]
    VECTOR k_swiglu,[snorm],[sz],[snorm],[valuewidth],[valuewidth]
    GEMV [r13+SO],[snorm],[sout]
    jmp .ffn
.attention:
    GEMV [r13+WQ],[sx_norm],[sqkv]
    GEMV [r13+WK],[sx_norm],[sk]
    mov rax,[position]
    imul rax,[kvwidth]
    shl rax,2
    add rax,[r14+8]
    mov [kv_at],rax
    GEMV [r13+WV],[sx_norm],[kv_at]
    mov rax,[hdim]
    add rax,rax
    mov [temp],rax
    mov rax,[qwidth]
    add rax,rax
    mov [head_in],rax
    NORM [sqkv],[r13+QN],[sq],[hdim],[temp],[head_in],[qwidth],[nhead]
    NORM [sk],[r13+KN],[sk],[hdim],[hdim],[kvwidth],[kvwidth],[nkv]
    ARG 0,[sq]
    ARG 1,[sz]
    ARG 2,[rope_va]
    ARG 3,[hdim]
    ARG 4,[nhead]
    ARG 5,[rope_dim]
    ARG 6,0
    OP k_rope,[nhead]
    ARG 0,[sk]
    ARG 1,[r14]
    ARG 4,[nkv]
    ARG 6,[position]
    OP k_rope,[nkv]
    ARG 0,[sz]
    ARG 1,[r14]
    ARG 2,[r14+8]
    ARG 3,[sout]
    ARG 4,[nhead]
    ARG 5,[nkv]
    mov rax,[nhead]
    xor edx,edx
    div qword [nkv]
    mov [args+48],rax
    ARG 7,[position]
    cvtsi2ss xmm0,qword [hdim]
    sqrtss xmm0,xmm0
    movss xmm1,[one]
    divss xmm1,xmm0
    movss [args+64],xmm1
    mov edi,k_attn128
    cmp qword [hdim],128
    je .att
    mov edi,k_attn256
.att:
    mov rsi,[nhead]
    call launch
    mov rax,[hdim]
    dec rax
    mov [args+48],rax
    inc rax
    shl rax,2
    add rax,[sqkv]
    mov [temp],rax
    VECTOR k_attn_gate,[sout],[temp],[snorm],[qwidth],[head_in]
    GEMV [r13+WO],[snorm],[sout]
.ffn:
    VECTOR k_add,[sx],[sout],[sx],[dim],[dim]
    NORM [sx],[r13+PN],[sx_norm],[dim],[dim],[dim],[dim],1
    cmp qword [experts],0
    jne .moe
    GEMV [r13+DG],[sx_norm],[sgate]
    GEMV [r13+DU],[sx_norm],[sup]
    mov rdx,[r13+DU]
    mov eax,[rdx+tensor.n]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]
    GEMV [r13+DDW],[sup],[sdn]
    jmp .residual
.moe:
    GEMV [r13+ROUTER],[sx_norm],[sroute]
    ARG 0,[sroute]
    ARG 1,[sids]
    ARG 2,[sprob]
    ARG 3,[experts]
    ARG 4,[topk]
    ARG 5,[expert_scale]
    OP k_moe_router_topk_sm86,1
    mov rdx,[r13+EU]
    mov rcx,[r13+EG]
    mov eax,[rdx+tensor.type]
    cmp eax,[rcx+tensor.type]
    jne .mixed_gate_up
    mov rax,[rdx+tensor.offset]
    add rax,[weights]
    mov [args+80],rax
    GEMV [r13+EG],[sx_norm],[sup],[topk],1,1,expert_gate_up_types
    jmp .expert_down
.mixed_gate_up:
    GEMV [r13+EG],[sx_norm],[sgate],[topk],1,1
    GEMV [r13+EU],[sx_norm],[sup],[topk],1,1
    mov rax,[ffwidth]
    imul rax,[topk]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]
.expert_down:
    ARG 10,[sprob]
    GEMV [r13+ED],[sup],[srouted],[topk],[topk],1,expert_down_types
    GEMV [r13+SROUTER],[sx_norm],[sroute]
    GEMV [r13+SG],[sx_norm],[sgate]
    GEMV [r13+SU],[sx_norm],[sup]
    mov rdx,[r13+SU]
    mov eax,[rdx+tensor.n]
    mov [temp],rax
    VECTOR k_swiglu,[sup],[sgate],[sup],[temp],[temp]
    GEMV [r13+SD],[sup],[sdn]
    VECTOR k_shared_gate,[sdn],[sroute],[sdn],[dim],1
    VECTOR k_add,[sdn],[srouted],[sdn],[dim],[dim]
.residual:
    VECTOR k_add,[sx],[sdn],[sx],[dim],[dim]
    inc r12
    add r13,320
    add r14,16
    cmp r12,[nlayer]
    jb .layer
    mov rax,[batch]
    add [position],rax
    dec rax
    imul rax,[dim]
    shl rax,2
    add rax,[sx]
    mov [head_in],rax
    jmp flush_graph
.capacity:
    lea rdi,[seq_err]
    jmp fatal
project_head:
    mov dword [grid_y],1
    NORM [head_in],[final_norm],[snorm],[dim],[dim],[dim],[dim],1
    GEMV [lm_head],[snorm],[logits]
    ret
greedy_head:
    call project_head
    ARG 0,[logits]
    ARG 1,[sgate]
    ARG 2,[vocab]
    mov rsi,[vocab]
    add rsi,255
    shr rsi,8
    mov [temp],rsi
    OP k_argmax_tiles,rsi
    ARG 0,[sgate]
    mov rax,[ctrl]
    add rax,0x3800
    mov [args+8],rax
    ARG 2,[temp]
    OP k_argmax_token,1
    call flush_graph
    mov rax,[ctrl]
    mov eax,[rax+0x3800]
    ret
