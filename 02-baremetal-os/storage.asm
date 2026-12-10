; Read-only AHCI block access. No ATA write command is implemented here.
bits 64
default rel

section .text
global storage_init
global storage_read_sector
global g_storage_state
global g_storage_sectors

%define PCI_ADDR        0xCF8
%define PCI_DATA        0xCFC
%define PCI_CLASS_AHCI  0x01060100
%define AHCI_GHC        0x04
%define AHCI_PI         0x0C
%define AHCI_CAP2       0x24
%define AHCI_BOHC       0x28
%define AHCI_PORT_BASE  0x100
%define AHCI_PORT_SIZE  0x80
%define P_CLB           0x00
%define P_FB            0x08
%define P_IS            0x10
%define P_CMD           0x18
%define P_TFD           0x20
%define P_SIG           0x24
%define P_SSTS          0x28
%define P_CI            0x38
%define CMD_ST          0x0001
%define CMD_FRE         0x0010
%define CMD_FR          0x4000
%define CMD_CR          0x8000
%define FIS_ATA_H2D     0x27
%define ATA_IDENTIFY    0xEC
%define ATA_READ_DMA_EXT 0x25
%define CMD_FIS         ahci_ct
%define CMD_PRDT        (ahci_ct + 128)

; int storage_init(void) -> 1 when the Toshiba's AHCI disk is ready, else 0.
storage_init:
    push    rbx
    mov     dword [rel g_storage_state], 0
    mov     qword [rel g_storage_sectors], 0
    ; PCI 00:1f.2, confirmed Intel 5 Series AHCI (8086:3b29) on the target.
    mov     dx, PCI_ADDR
    mov     eax, 0x8000FA08
    out     dx, eax
    mov     dx, PCI_DATA
    in      eax, dx
    and     eax, 0xFFFFFF00
    cmp     eax, PCI_CLASS_AHCI
    jne     .fail

    ; Enable PCI memory decoding and bus mastering.
    mov     dx, PCI_ADDR
    mov     eax, 0x8000FA04
    out     dx, eax
    mov     dx, PCI_DATA
    in      eax, dx
    or      eax, 6
    out     dx, eax

    ; BAR5 = AHCI MMIO base. Restrict this first implementation to <4 GiB.
    mov     dx, PCI_ADDR
    mov     eax, 0x8000FA24
    out     dx, eax
    mov     dx, PCI_DATA
    in      eax, dx
    test    eax, 1
    jnz     .fail
    and     eax, 0xFFFFFFF0
    test    eax, eax
    jz      .fail
    mov     [rel g_abar], rax
    mov     rbx, rax

    ; If BIOS/OS handoff is supported, ask firmware to release the HBA first.
    test    dword [rbx + AHCI_CAP2], 1
    jz      .reset_hba
    or      dword [rbx + AHCI_BOHC], 2  ; OOS
    mov     ecx, 1000000
.handoff_wait:
    test    dword [rbx + AHCI_BOHC], 1   ; BOS
    jz      .reset_hba
    pause
    dec     ecx
    jnz     .handoff_wait
    jmp     .fail

.reset_hba:
    ; Enable AHCI mode and reset the HBA.
    or      dword [rbx + AHCI_GHC], 0x80000000
    or      dword [rbx + AHCI_GHC], 1
    mov     ecx, 1000000
.reset_wait:
    test    dword [rbx + AHCI_GHC], 1
    jz      .reset_done
    pause
    dec     ecx
    jnz     .reset_wait
    jmp     .fail
.reset_done:
    or      dword [rbx + AHCI_GHC], 0x80000000
    mov     r8d, [rbx + AHCI_PI]
    test    r8d, r8d
    jz      .fail

    ; Find a connected ATA device among implemented ports.
    xor     r9d, r9d
.port_scan:
    test    r8d, 1
    jz      .next_port
    mov     eax, r9d
    imul    eax, AHCI_PORT_SIZE
    lea     rdx, [rbx + AHCI_PORT_BASE]
    add     rdx, rax
    mov     eax, [rdx + P_SSTS]
    and     eax, 0x0F0F
    cmp     eax, 0x0103
    jne     .next_port
    cmp     dword [rdx + P_SIG], 0x00000101
    je      .port_found
.next_port:
    shr     r8d, 1
    inc     r9d
    cmp     r9d, 32
    jb      .port_scan
    jmp     .fail
.port_found:
    mov     [rel g_port], rdx
    ; Stop command/FIS engines before installing our DMA structures.
    mov     eax, [rdx + P_CMD]
    and     eax, ~(CMD_ST | CMD_FRE)
    mov     [rdx + P_CMD], eax
    mov     ecx, 1000000
.stop_wait:
    mov     eax, [rdx + P_CMD]
    test    eax, CMD_CR | CMD_FR
    jz      .port_stopped
    pause
    dec     ecx
    jnz     .stop_wait
    jmp     .fail
.port_stopped:
    mov     qword [rel ahci_cl], 0
    mov     qword [rel ahci_fis], 0
    mov     qword [rel ahci_ct], 0
    mov     dword [rdx + P_CLB], ahci_cl
    mov     dword [rdx + P_CLB + 4], 0
    mov     dword [rdx + P_FB], ahci_fis
    mov     dword [rdx + P_FB + 4], 0
    mov     dword [rdx + P_IS], -1
    mov     eax, [rdx + P_CMD]
    or      eax, CMD_FRE | CMD_ST
    mov     [rdx + P_CMD], eax

    ; Set up slot 0: one PRDT entry targeting disk_sector.
    mov     dword [rel ahci_cl + 0], 0x00010005 ; CFL=5, PRDTL=1
    mov     dword [rel ahci_cl + 4], 0
    mov     dword [rel ahci_cl + 8], ahci_ct
    mov     dword [rel ahci_cl + 12], 0
    mov     dword [rel CMD_PRDT + 0], disk_sector
    mov     dword [rel CMD_PRDT + 4], 0
    mov     dword [rel CMD_PRDT + 12], 511

    ; IDENTIFY DEVICE. Capacity is words 100..103 (LBA48 sector count).
    mov     byte [rel CMD_FIS + 0], FIS_ATA_H2D
    mov     byte [rel CMD_FIS + 1], 0x80
    mov     byte [rel CMD_FIS + 2], ATA_IDENTIFY
    call    ahci_issue
    test    eax, eax
    jnz     .fail
    mov     eax, [rel disk_sector + 200]
    mov     edx, [rel disk_sector + 204]
    shl     rdx, 32
    or      rax, rdx
    test    rax, rax
    jz      .fail
    mov     [rel g_storage_sectors], rax
    mov     dword [rel g_storage_state], 1
    mov     eax, 1
    pop     rbx
    ret
.fail:
    xor     eax, eax
    pop     rbx
    ret

; int storage_read_sector(uint64 LBA in RDI, void *buffer in RSI)
; Synchronous 512-byte READ DMA EXT; -1 on failure. No write path exists.
storage_read_sector:
    push    rbx
    push    r12
    mov     r12, rsi
    cmp     dword [rel g_storage_state], 1
    jne     .read_fail
    cmp     rdi, [rel g_storage_sectors]
    jae     .read_fail
    mov     byte [rel CMD_FIS + 0], FIS_ATA_H2D
    mov     byte [rel CMD_FIS + 1], 0x80
    mov     byte [rel CMD_FIS + 2], ATA_READ_DMA_EXT
    mov     byte [rel CMD_FIS + 4], dil
    mov     rax, rdi
    shr     rax, 8
    mov     byte [rel CMD_FIS + 5], al
    shr     rax, 8
    mov     byte [rel CMD_FIS + 6], al
    mov     byte [rel CMD_FIS + 7], 0x40
    shr     rax, 8
    mov     byte [rel CMD_FIS + 8], al
    shr     rax, 8
    mov     byte [rel CMD_FIS + 9], al
    shr     rax, 8
    mov     byte [rel CMD_FIS + 10], al
    mov     byte [rel CMD_FIS + 12], 1
    mov     byte [rel CMD_FIS + 13], 0
    mov     dword [rel CMD_PRDT + 12], 511
    call    ahci_issue
    test    eax, eax
    jnz     .read_fail
    lea     rsi, [rel disk_sector]
    mov     rdi, r12
    mov     ecx, 256
    cld
    rep     movsw
    xor     eax, eax
    pop     r12
    pop     rbx
    ret
.read_fail:
    mov     rax, -1
    pop     r12
    pop     rbx
    ret

; Issue slot zero and poll to completion. No interrupt handling is required.
ahci_issue:
    push    rbx
    push    rcx
    mov     rbx, [rel g_port]
    mov     ecx, 10000000
.tfd_wait:
    test    dword [rbx + P_TFD], 0x88   ; BSY or DRQ
    jz      .tfd_ready
    pause
    dec     ecx
    jnz     .tfd_wait
    mov     eax, -1
    jmp     .ret
.tfd_ready:
    mov     dword [rbx + P_IS], -1
    mov     dword [rbx + P_CI], 1
    mov     ecx, 10000000
.wait:
    test    dword [rbx + P_CI], 1
    jz      .done
    pause
    dec     ecx
    jnz     .wait
    mov     eax, -1
    jmp     .ret
.done:
    mov     eax, [rbx + P_IS]
    test    eax, 0x40000000             ; TFES
    setnz   al
    movzx   eax, al
.ret:
    pop     rcx
    pop     rbx
    ret

section .bss
alignb 8
g_storage_state:    resd 1
g_storage_sectors:  resq 1
g_abar:             resq 1
g_port:             resq 1
alignb 1024
ahci_cl:            resb 1024
alignb 256
ahci_fis:           resb 256
alignb 256
ahci_ct:            resb 256
alignb 2
disk_sector:        resb 512
