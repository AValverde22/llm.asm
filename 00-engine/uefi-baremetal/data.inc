loaded_guid: dd 0x5b1b31a1
    dw 0x9562,0x11d2
    db 0x8e,0x3f,0,0xa0,0xc9,0x69,0x72,0x3b
fs_guid: dd 0x964e5b22
    dw 0x6459,0x11d2
    db 0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b
file_info_guid: dd 0x09576e92
    dw 0x6d3f,0x11d2
    db 0x8e,0x39,0,0xa0,0xc9,0x69,0x72,0x3b
gop_guid: dd 0x9042a9de
    dw 0x23dc,0x4a38
    db 0x96,0xfb,0x7a,0xde,0xd0,0x80,0x51,0x6a
acpi_guid: dd 0x8868e871
    dw 0xe4f1,0x11d3
    db 0xbc,0x22,0,0x80,0xc7,0x3c,0x88,0x81
align 8,db 0
gdt: dq 0,0x00af9a000000ffff,0x00cf92000000ffff,0,0
gdtr: dw 39
    dq 0
idtr: dw 4095
    dq 0
font:
%include "font8x8.inc"
welcome: db `M0 EFI x64 / boot-device filesystem\r\n`,0
failure: db `M0 ERROR `,0
survived: db `ExitBootServices OK / private stack GDT IDT CR3 active`,0
k_retry: db ` stale-key retries=`,0
k_bdf: db `PCI seg:BDF=`,0
k_id: db ` device:vendor=`,0
k_bar: db ` BAR`,0
k_ga102: db `GA102 10de:2204 matches=`,0
k_rsdp: db `ACPI RSDP=`,0
k_xsdt: db ` XSDT=`,0
k_mcfg: db ` MCFG=`,0
k_dmar: db ` DMAR=`,0
k_ivrs: db ` IVRS=`,0
k_vector: db `exception vector=`,0
k_rip: db ` RIP=`,0
k_cs: db ` CS=`,0
k_flags: db ` RFLAGS=`,0
k_cr2: db ` CR2=`,0
k_error: db ` error=`,0
k_fb: db `GOP base=`,0
k_bytes: db ` bytes=`,0
k_width: db ` width=`,0
k_height: db ` height=`,0
k_stride: db ` pitch(px)=`,0
k_format: db ` format=`,0
k_payload: db `payload PA=`,0
k_crc: db ` verified CRC32=`,0
k_type: db `EFI type=`,0
k_pa: db ` PA=`,0
k_pages: db ` pages=`,0
k_pat: db `IA32_PAT=`,0
k_cr3: db ` CR3=`,0
k_xcr: db ` XCR0=`,0
k_high: db `Synthetic 32 GiB BAR final 2 MiB PDE=`,0
k_glyph: db `GOP high-alias glyph and identity readback OK\r\n`,0
k_frame: db `Conventional frame write/read PA=`,0
pass_msg: db `R610 / GMMUv2 / Radix3 selftest PASS\r\n`,0
fail_test: db `selftest FAIL\r\n`,0
console_ready: db `COM1 RX/TX and GOP console online\r\n`,0
prompt: db `m0> `,0
help_msg: db `help memmap pci acpi pat payload selftest reboot shutdown\r\n`,0
unknown: db `Unknown command\r\n`,0
k_s5: db `ACPI S5 shutdown\r\n`,0
no_s5: db `ACPI S5 unavailable\r\n`,0
c_help: db `help`,0
c_memmap: db `memmap`,0
c_pci: db `pci`,0
c_acpi: db `acpi`,0
c_pat: db `pat`,0
c_payload: db `payload`,0
c_selftest: db `selftest`,0
c_reboot: db `reboot`,0
c_shutdown: db `shutdown`,0
k_model: db 'Loaded ASML v2 MODEL.DAT',0
k_firmware: db 'Loaded R610 ELF GSP.DAT',0
align 4, db 0
crc_table:
%assign i 0
%rep 256
    %assign v i
    %rep 8
        %if v & 1
            %assign v (v >> 1) ^ 0xedb88320
        %else
            %assign v v >> 1
        %endif
    %endrep
    dd v
    %assign i i+1
%endrep
pci_io_guid: dd 0x4cf5b200
    dw 0x68b8,0x4ca5
    db 0x9e,0xec,0xb2,0x3e,0x3f,0x50,0x02,0x9a
k_size: db ' size=',0
k_owner: db ' GOP owner=',0
k_bar_map: db 'High assigned BAR PTE=',0
k_timer: db 'ACPI PM timer advancing, ticks=',0
k_mtrr: db ' MTRR default=',0
k_tsc: db ' TSC=',0
k_expected: db ' expected=',0
k_crc_fail: db 'Payload CRC32 mismatch, observed=',0
k_bad_size: db 'Payload file size mismatch',13,10,0
k_bad_magic: db 'Payload magic mismatch',13,10,0
k_bad_read: db 'Premature EOF or oversized file read',13,10,0
k_radix: db 'R610 .fwimage: 20563 frames, 41 leaf pages, 176128 table bytes, 84226048 image bytes matched',13,10,0
k_descriptor: db 'EFI descriptor stride=',0
k_version: db ' version=',0
k_image: db 'DIR64 checked, loaded image base=',0
