serial_init:
    mov dx,0x3f9
    xor al,al
    out dx,al
    mov dx,0x3fb
    mov al,0x80
    out dx,al
    mov dx,0x3f8
    mov al,1
    out dx,al
    inc dx
    xor al,al
    out dx,al
    mov dx,0x3fb
    mov al,3
    out dx,al
    mov dx,0x3fa
    mov al,0xc7
    out dx,al
    mov dx,0x3fc
    mov al,0x0b
    out dx,al
    ret
; Emit preserves all integer registers. The exception path uses UART alone.
emit:
    push rdx
    push rax
    mov dx,0x3fd
.wait:
    in al,dx
    test al,32
    jz .wait
    pop rax
    mov dx,0x3f8
    out dx,al
    pop rdx
    cmp byte [draw_enabled],0
    je .ret
    push rax
    push rcx
    push rdx
    push rdi
    push rsi
    push r8
    push r9
    call glyph
    pop r9
    pop r8
    pop rsi
    pop rdi
    pop rdx
    pop rcx
    pop rax
.ret:
    ret
glyph:
    cmp al,13
    je .cr
    cmp al,10
    je .lf
    cmp al,32
    jb .done
    cmp al,126
    ja .done
    movzx esi,al
    sub esi,32
    lea rax,[font]
    lea rsi,[rax+rsi*8]
    mov eax,[cursor_y]
    mov edi,[stride]
    imul rax,rdi
    mov edx,[cursor_x]
    add rax,rdx
    mov rdi,[fb]
    lea rdi,[rdi+rax*4]
    mov r9d,[stride]
    shl r9,2
    mov edx,8
.row:
    lodsb
    mov ecx,8
    mov r8,rdi
.pixel:
    shr al,1
    mov dword [r8],0
    jnc .black
    push rax
    mov eax,[foreground]
    mov [r8],eax
    pop rax
.black:
    add r8,4
    dec ecx
    jnz .pixel
    add rdi,r9
    dec edx
    jnz .row
    add dword [cursor_x],8
    mov eax,[width]
    sub eax,8
    cmp [cursor_x],eax
    jbe .done
    mov dword [cursor_x],0
.lf:
    add dword [cursor_y],8
    mov eax,[height]
    sub eax,8
    cmp [cursor_y],eax
    jbe .done
    mov dword [cursor_y],0
    ret
.cr:
    mov dword [cursor_x],0
.done:
    ret
puts:
    push rdi
.loop:
    mov al,[rdi]
    inc rdi
    test al,al
    jz .done
    call emit
    jmp .loop
.done:
    pop rdi
    ret
nl:
    mov al,13
    call emit
    mov al,10
    jmp emit
hex:
    push rbx
    push rcx
    mov rbx,rax
    mov ecx,16
.digit:
    rol rbx,4
    mov eax,ebx
    and eax,15
    add al,'0'
    cmp al,'9'
    jbe .emit
    add al,7
.emit:
    call emit
    loop .digit
    pop rcx
    pop rbx
    ret
report_gop:
    field k_fb,[fb]
    field k_bytes,[fb_size]
    say k_width
    mov eax,[width]
    call hex
    say k_height
    mov eax,[height]
    call hex
    say k_stride
    mov eax,[stride]
    call hex
    say k_format
    mov eax,[pixel_format]
    call hex
    field k_owner,[gop_owner]
    jmp nl
report_payload:
    lea r12,[payloads]
    mov r13d,2
.loop:
    field k_payload,[r12]
    field k_bytes,[r12+8]
    mov rsi,[r12]
    mov rcx,[r12+8]
    call crc32
    push rax
    say k_crc
    pop rax
    call hex
    call nl
    add r12,16
    dec r13d
    jnz .loop
    ret
report_mem:
    field k_descriptor,[desc_size]
    say k_version
    mov eax,[desc_version]
    call hex
    call nl
    mov r12,[map_ptr]
    mov r13,[map_len]
.desc:
    say k_type
    mov eax,[r12]
    call hex
    field k_pa,[r12+8]
    field k_pages,[r12+24]
    call nl
    add r12,[desc_size]
    sub r13,[desc_size]
    jnz .desc
    ret
report_pat:
    say k_pat
    mov ecx,0x277
    rdmsr
    shl rdx,32
    or rax,rdx
    call hex
    say k_cr3
    mov rax,cr3
    call hex
    say k_xcr
    xor ecx,ecx
    xgetbv
    call hex
    mov eax,1
    cpuid
    bt edx,12
    jnc .tsc
    say k_mtrr
    mov ecx,0x2ff
    rdmsr
    call hex
.tsc:
    say k_tsc
    rdtsc
    shl rdx,32
    or rax,rdx
    call hex
    jmp nl

guest_test:
    mov dx,[timer_port]
    test dx,dx
    jz .no_timer
    in eax,dx
    mov esi,eax
    mov ecx,10000
.timer:
    in eax,dx
    sub eax,esi
    and eax,0xffffff
    jnz .advanced
    loop .timer
    jmp .bad
.advanced:
    push rax
    say k_timer
    pop rax
    call hex
    call nl
.no_timer:
    mov rdi,HIGH_TEST+0x7ffffffff
    call translate_cpu
    cmp rax,rdi
    jne .bad
    mov eax,edx
    and eax,0x109b
    cmp eax,0x9b
    jne .bad
    push rdx
    say k_high
    pop rax
    call hex
    call nl
    mov rdi,[high_assigned]
    test rdi,rdi
    jz .fb
    call translate_cpu
    cmp rax,rdi
    jne .bad
    push rdx
    say k_bar_map
    pop rax
    call hex
    call nl
.fb:
    mov r12,[fb]
    mov dword [r12+4],0x5588aa
    sfence
    mov r13d,[cursor_x]
    mov r14d,[cursor_y]
    mov dword [cursor_x],0
    mov dword [cursor_y],0
    mov rax,r12
    and eax,4095
    mov rdi,HIGH_FB
    add rdi,rax
    mov [fb],rdi
    ; The high alias covers the same physical scan lines with the same PAT.
    mov al,'M'
    call glyph
    sfence
    mov [fb],r12
    mov [cursor_x],r13d
    mov [cursor_y],r14d
    ; Glyph M pixel (1,0) is white in the project font.
    mov rax,[fb]
    mov ecx,[rax+4]
    cmp ecx,[foreground]
    jne .bad
    say k_glyph
    mov rax,[probe_frame]
    test rax,rax
    jnz .probe
    call frame_alloc
    test rax,rax
    jz .bad
    mov [probe_frame],rax
.probe:
    mov qword [rax],0x610
    cmp qword [rax],0x610
    jne .bad
    push rax
    say k_frame
    pop rax
    call hex
    call nl
    int3
    call firmware_radix_test
    test eax,eax
    jz .bad
    call shared_selftest
    test eax,eax
    jnz .bad
    say pass_msg
    ret
.bad:
    say fail_test
    ret
shell:
    say prompt
    xor ebx,ebx
.read:
    mov dx,0x3fd
    in al,dx
    test al,1
    jnz .ready
    pause
    jmp .read
.ready:
    mov dx,0x3f8
    in al,dx
    cmp al,13
    je .line
    cmp al,10
    je .line
    cmp al,8
    je .back
    cmp al,127
    je .back
    cmp al,32
    jb .read
    cmp ebx,63
    jae .read
    lea rdi,[cmdline]
    mov [rdi+rbx],al
    inc ebx
    call emit
    jmp .read
.back:
    test ebx,ebx
    jz .read
    dec ebx
    jmp .read
.line:
    lea rdi,[cmdline]
    mov byte [rdi+rbx],0
    call nl
    test ebx,ebx
    jz shell
%macro command 2
    lea rsi,[%1]
    lea rdi,[cmdline]
%%cmp:
    lodsb
    scasb
    jne %%next
    test al,al
    jnz %%cmp
    call %2
    jmp shell
%%next:
%endmacro
    command c_help,show_help
    command c_memmap,report_mem
    command c_pci,report_pci
    command c_acpi,report_acpi
    command c_payload,report_payload
    command c_pat,report_pat
    command c_selftest,guest_test
    command c_shutdown,poweroff
    command c_reboot,reboot
    say unknown
    jmp shell
show_help:
    say help_msg
    ret
reboot:
    mov dx,0x64
.wait:
    in al,dx
    test al,2
    jnz .wait
    mov al,0xfe
    out dx,al
    jmp halt
poweroff:
    cmp byte [have_s5],1
    jne .unsupported
    mov dx,[pm1a]
    test dx,dx
    jz .unsupported
    say k_s5
    mov cl,[slp_b]
    mov dx,[pm1b]
    test dx,dx
    jz .a
    call .sleep
.a:
    mov cl,[slp_a]
    mov dx,[pm1a]
    call .sleep
    jmp halt
.sleep:
    in ax,dx
    and ax,0xc3ff
    shl cx,10
    and cx,0x1c00
    or ax,cx
    or ax,0x2000
    out dx,ax
    ret
.unsupported:
    say no_s5
    ret

; Software-only DMA rehearsal using actual preloaded image bytes. Allocate
; conventional frames once, copy, publish raw addresses and walk back every byte.
firmware_radix_test:
    mov r12,[payloads+16]
    add r12,[fw_ranges]
    cmp qword [fw_ranges+8],20563*4096
    jne .bad
    lea r13,[fw_frames]
    mov ebx,[fw_frame_count]
    cmp ebx,20563
    je .build
.copy:
    call frame_alloc
    test rax,rax
    jz .bad
    mov [r13+rbx*8],rax
    mov rdi,rax
    mov rsi,rbx
    shl rsi,12
    add rsi,r12
    mov ecx,512
    rep movsq
    inc ebx
    mov [fw_frame_count],ebx
    cmp ebx,20563
    jb .copy
.build:
    lea rdi,[fw_tables]
    mov esi,43*4096
    mov rdx,rdi
    mov rcx,r13
    mov r8d,20563
    call radix3_build
    cmp eax,43*4096
    jne .bad
    xor ebx,ebx
    mov rsi,r12
    lea r14,[fw_tables]
.walk:
    mov ecx,ebx
    shr ecx,18
    mov rdi,[r14+rcx*8]
    mov ecx,ebx
    shr ecx,9
    and ecx,511
    mov rdi,[rdi+rcx*8]
    mov ecx,ebx
    and ecx,511
    mov rdi,[rdi+rcx*8]
    cmp rdi,[r13+rbx*8]
    jne .bad
    mov ecx,512
    repe cmpsq
    jne .bad
    inc ebx
    cmp ebx,20563
    jb .walk
    say k_radix
    mov eax,1
    ret
.bad:
    xor eax,eax
    ret
