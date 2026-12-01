section .rodata
devctl: db '/dev/nvidiactl',0
bad_gpu: db 'GPU selection, initialization or VRAM allocation failed',10,0
section .bss
cards: resb CARDINFO_SIZE*64
ctrl: resq 1
qmd_pool: resq 1
sequence: resq 1
pending: resq 1
alignb 64
qmd_host: resb 4096*1024
program: resq 1
stage: resq 1
weights: resq 1
args: resq 32
grid_y: resd 1
grid_z: resd 1
section .text
; NVML numbers the four assigned boards by PCI address. RM enumerates them in
; minor order, which can change after a reboot. Rank the live PCI tuples before
; calling gpu_init so the runtime never opens another board's device node.
pci_ordinal:
    mov r12d,edi
    mov eax,2
    lea rdi,[devctl]
    mov esi,2
    syscall
    test rax,rax
    js fail_gpu
    mov edi,eax
    mov eax,16
    mov esi,IOCTL_NV_CARD_INFO
    lea rdx,[cards]
    syscall
    test rax,rax
    js fail_gpu
    call sys_close
    lea rsi,[cards]
    xor edi,edi
    xor r8d,r8d
.outer:
    cmp edi,64
    je fail_gpu
    cmp byte [rsi],0
    je .next
    lea rdx,[cards]
    xor r9d,r9d
    mov ecx,64
.inner:
    cmp byte [rdx],0
    je .skip
    mov eax,[rdx+4]                  ; PCI domain
    cmp eax,[rsi+4]
    jb .lower
    ja .skip
    mov ax,[rdx+8]                   ; bus, device
    xchg al,ah
    mov r10w,[rsi+8]
    rol r10w,8
    cmp ax,r10w
    jae .skip
.lower:
    inc r9d
.skip:
    add rdx,CARDINFO_SIZE
    loop .inner
    cmp r9d,r12d
    je .found
    inc r8d
.next:
    inc edi
    add rsi,CARDINFO_SIZE
    jmp .outer
.found:
    mov edi,r8d
    ret
device_init:
    call pci_ordinal
    call gpu_init
    test rax,rax
    js fail_gpu
    mov edi,65536
    mov esi,1|2|8
    call alloc_checked
    mov [ctrl],rax
    mov edi,4<<20
    mov esi,2|8|16                   ; BAR-mapped VRAM for descriptor uploads
    call alloc_checked
    mov [qmd_pool],rax
    mov edi,sass_end
    sub edi,sass_begin
    add edi,4096
    mov esi,2|16
    call alloc_checked
    mov [program],rax
    mov rdi,rax
    mov esi,sass_begin
    mov ecx,sass_end
    sub ecx,esi
    rep movsb
    sfence
    mov edi,16<<20
    mov esi,2|16                     ; 16 MiB BAR window, then VRAM-to-VRAM DMA
    call alloc_checked
    mov [stage],rax
    mov rdi,[data_bytes]
    xor esi,esi
    call alloc_checked
    mov [weights],rax
    mov r12,rax
    mov r13,[data_base]
    mov r14,[data_bytes]
.upload:
    mov r15d,16<<20
    cmp r14,r15
    cmovb r15,r14
    mov rdi,[stage]
    mov rsi,r13
    mov rdx,r15
    call stream_to_gpu
    mov rdi,r12
    mov rsi,[stage]
    mov rdx,r15
    call gpu_dma_copy
    add r12,r15
    add r13,r15
    sub r14,r15
    jnz .upload
    mov dword [grid_y],1
    mov dword [grid_z],1
    ret
; Copy to a CPU-visible GPU mapping. Non-temporal stores coalesce the
; write-combined PCIe transactions for both weights and QMDs.
stream_to_gpu:
    mov rcx,rdx
    shr rcx,6
    jz .tail
.stream:
    movdqu xmm0,[rsi]
    movdqu xmm1,[rsi+16]
    movdqu xmm2,[rsi+32]
    movdqu xmm3,[rsi+48]
    movntdq [rdi],xmm0
    movntdq [rdi+16],xmm1
    movntdq [rdi+32],xmm2
    movntdq [rdi+48],xmm3
    add rsi,64
    add rdi,64
    dec rcx
    jnz .stream
.tail:
    mov rcx,rdx
    and ecx,63
    rep movsb
    sfence
    ret
alloc_checked:
    call gpu_alloc
    test rax,rax
    jz fail_gpu
    ret
fail_gpu:
    lea rdi,[bad_gpu]
    jmp fatal
; EDI = linked SASS symbol, ESI = grid width. The caller fills args, grid_y,
; and grid_z. Completion releases a CPU-visible 64-bit semaphore.
launch:
%ifdef TRACE
    push rdi
    push rsi
    mov eax,1
    mov edi,2
    mov rsi,rsp
    mov edx,16
    syscall
    mov eax,1
    lea rsi,[args]
    mov edx,128
    syscall
    pop rsi
    pop rdi
%endif
    push rbx
    push rsi
    sub edi,sass_begin
    mov rsi,[program]
    add rsi,rdi
    mov ebx,[pending]
    cmp ebx,4096
    jae bad_shape
    shl ebx,10
    add rbx,qmd_host
    mov rdi,rbx
    mov edx,4096
    lea rcx,[rbx+0x100]
    mov r8d,64
    mov r9d,1024
    call gpu_fill_qmd_base
    mov rax,rbx
    sub rax,qmd_host
    add rax,[qmd_pool]
    cmp qword [pending],0
    je .root
    mov rdx,rax
    shr rdx,8
    mov [rbx-1024+QMD_DEP0_PTR_OFF],edx
    or dword [rbx-1024+QMD_DEP0_CTRL_OFF],QMD_DEP0_LINK
.root:
    add rax,256
    mov [rbx+32*4],eax
    shr rax,32
    or eax,(0x30<<19)|(1<<18)
    mov [rbx+33*4],eax
    pop rax
    mov [rbx+48],eax
    mov eax,[grid_y]
    mov [rbx+52],eax
    mov eax,[grid_z]
    mov [rbx+56],eax
    mov word [rbx+74],32
    lea rdi,[rbx+0x260]
    lea rsi,[args]
    mov ecx,32
    rep movsq
    inc qword [pending]
    pop rbx
    ret

; Submit a complete linked device graph. No expert IDs, weights or
; intermediate activations are read by the CPU at a kernel boundary.
flush_graph:
    push rbx
    mov rbx,[pending]
    test rbx,rbx
    jz .done
    dec rbx
    shl rbx,10
    add rbx,qmd_host
    mov dword [rbx+44],QMD_DW11_SYSMEMBAR
    inc qword [sequence]
    mov rax,[ctrl]
    add rax,0x2000
    mov [rbx+96],eax
    shr rax,32
    or eax,QMD_REL0_FLAGS_64B
    mov [rbx+100],eax
    mov rax,[sequence]
    mov [rbx+104],rax
    mov rdx,[pending]
    shl rdx,10
    mov rdi,[qmd_pool]
    mov esi,qmd_host
    call stream_to_gpu
    mov rdi,[ctrl]
    add rdi,0x1000
    mov dword [rdi],NVM_HDR(1,NVC7C0_INV_SHADER_CACHES_NO_WFI,1)
    mov dword [rdi+4],NVC7C0_INV_ALL_CACHES_VAL
    mov dword [rdi+8],NVM_HDR(1,NVC7C0_INVALIDATE_SKED_CACHES,1)
    mov dword [rdi+12],0
    mov dword [rdi+16],NVM_HDR(1,NVC7C0_SEND_PCAS_A,1)
    mov rax,[qmd_pool]
    shr rax,8
    mov [rdi+20],eax
    mov dword [rdi+24],NVM_HDR(1,NVC7C0_SEND_SIGNALING_PCAS2_B,1)
    mov dword [rdi+28],NVC7C0_PCAS_PREFETCH_SCHEDULE
    sfence
    mov esi,8
    call gpu_submit_compute
    mov rdi,[ctrl]
    add rdi,0x2000
    mov rsi,[sequence]
    call gpu_wait_u64
    mov qword [pending],0
.done:
    pop rbx
    ret
