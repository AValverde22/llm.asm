; ============================================================================
; pid1_gpu_os.asm - Pure x86-64 NASM Zero-Userspace Linux PID 1 + Multi-Turn
;                   Interactive SM86 SASS GPU LLM Appliance (RTX 3080 Ti / 3090)
;
; Zero libc. Zero systemd. Zero bash. Zero busybox. Zero udev. Zero modprobe.
; Zero libcuda.so. Static x86-64 ELF built ONLY with nasm + ld.
;
; Dual-mode execution:
;   - When PID == 1 (booted from USB / UEFI ISO):
;       1. Mounts devtmpfs (/dev), proc (/proc), sysfs (/sys).
;       2. Opens /dev/console (with optional non-blocking /dev/ttyS0 mirror
;          for dual monitor+USB-keyboard and serial console support).
;       3. Loads USB HID keyboard, storage/ISO9660, and NVIDIA kernel modules
;          via SYS_finit_module in dependency order from /modules/base.list
;          (plus optional KMS fbdev stack when asmllm.fbdev=1).
;       4. Creates /dev/nvidiactl, /dev/nvidia0..7, and dynamic-major
;          /dev/nvidia-uvm from /proc/devices via SYS_mknodat.
;       5. Auto-discovers model.asmbin (initramfs or read-only USB/ISO media).
;       6. Probes GPU VRAM (12 GB RTX 3080 Ti / 24 GB RTX 3090), auto-caps
;          max_seq safely, uploads weights + SM86 SASS kernels into VRAM.
;       7. Runs multi-turn interactive chat with persistent KV-cache
;          (/clear, /stats, /think, /dmesg, /lspci, /lsmod, /reboot, /poweroff).
;       8. Never exits PID 1: drops to safe diagnostic shell on no-GPU boot.
;
;   - When PID != 1 (standalone Linux executable for rig testing & benchmarks):
;       Runs interactive multi-turn chat or single-shot benchmark on --gpu N
;       without modifying mounts/modules and with /reboot /poweroff guarded.
; ============================================================================

bits 64
default rel

%include "constants.inc"
%include "nvrm_consts.inc"
%include "os_consts.inc"

; --- Engine & Shared Symbols (linked unmodified from 07-gpu-sass & shared) ---
extern g_ctx
extern g_gpu
extern g_gmod
extern gpu_model_init
extern gpu_forward
extern gpu_prefill_batch
extern tok_encode_bpe
extern tok_build_chat_prompt
extern sys_openat_ro
extern sys_close
extern sys_fstat
extern sys_write_all
extern sys_clock_ns
extern sys_exit_group
extern str_len
extern str_eq
extern parse_u64

; ============================================================================
; Read-only strings & constants
; ============================================================================
section .rodata

; CLI flags
opt_m:              db "-m", 0
opt_p:              db "-p", 0
opt_n:              db "-n", 0
opt_gpu:            db "--gpu", 0
opt_maxseq:         db "--max-seq", 0
opt_raw:            db "--raw", 0
opt_think:          db "--think", 0
opt_tokens:         db "--tokens", 0
opt_serial:         db "--pp-serial", 0
opt_bench_pp:       db "--bench-pp", 0
opt_help:           db "-h", 0
opt_help2:          db "--help", 0

; Kernel cmdline option prefixes
cmd_fbdev_on:       db "asmllm.fbdev=1", 0
cmd_think_on:       db "asmllm.think=1", 0
cmd_gpu_pfx:        db "asmllm.gpu=", 0
cmd_maxseq_pfx:     db "asmllm.max_seq=", 0
cmd_model_pfx:      db "asmllm.model=", 0
cmd_cons_ttys0:     db "console=ttyS0", 0
cmd_cons_tty0:      db "console=tty0", 0

; Filesystem paths & types
path_dev:           db "/dev", 0
path_proc:          db "/proc", 0
path_sys:           db "/sys", 0
path_mnt:           db "/mnt", 0
fs_devtmpfs:        db "devtmpfs", 0
fs_proc:            db "proc", 0
fs_sysfs:           db "sysfs", 0
fs_iso9660:         db "iso9660", 0
fs_vfat:            db "vfat", 0
fs_exfat:           db "exfat", 0

path_console:       db "/dev/console", 0
path_tty0:          db "/dev/tty0", 0
path_ttys0:         db "/dev/ttyS0", 0
path_cmdline:       db "/proc/cmdline", 0
path_devices:       db "/proc/devices", 0
path_modules:       db "/proc/modules", 0
path_meminfo:       db "/proc/meminfo", 0
path_partitions:    db "/proc/partitions", 0
path_pci_dir:       db "/sys/bus/pci/devices", 0
path_nv_gpus_dir:   db "/proc/driver/nvidia/gpus", 0

path_mod_dir:       db "/modules/", 0
path_base_list:     db "/modules/base.list", 0
path_fbdev_list:    db "/modules/fbdev.list", 0

path_nvidiactl:     db "/dev/nvidiactl", 0
path_nv_modeset:    db "/dev/nvidia-modeset", 0
path_nvidia_uvm:    db "/dev/nvidia-uvm", 0
path_nvidia_pfx:    db "/dev/nvidia", 0
str_nvidia_uvm_tok: db "nvidia-uvm", 0

path_initrd_model:  db "/model.asmbin", 0
path_mnt_model1:    db "/mnt/model.asmbin", 0
path_mnt_model2:    db "/mnt/models/model.asmbin", 0
path_dev_sr0:       db "/dev/sr0", 0
path_dev_sr1:       db "/dev/sr1", 0
path_dev_slash:     db "/dev/", 0

; PCI sysfs subfiles
sub_vendor:         db "/vendor", 0
sub_device:         db "/device", 0
sub_class:          db "/class", 0
sub_info:           db "/information", 0
key_model:          db "Model:", 0
key_fw:             db "GPU Firmware:", 0
key_minor:          db "Device Minor:", 0
key_busloc:         db "Bus Location:", 0

; Fallback module list if /modules/base.list is absent
fb_mod_xhci_ren:    db "xhci-pci-renesas.ko", 0
fb_mod_xhci:        db "xhci-pci.ko", 0
fb_mod_hid:         db "hid.ko", 0
fb_mod_usbhid:      db "usbhid.ko", 0
fb_mod_hidgen:      db "hid-generic.ko", 0
fb_mod_libahci:     db "libahci.ko", 0
fb_mod_ahci:        db "ahci.ko", 0
fb_mod_usbstor:     db "usb-storage.ko", 0
fb_mod_uas:         db "uas.ko", 0
fb_mod_nls1:        db "nls_iso8859-1.ko", 0
fb_mod_isofs:       db "isofs.ko", 0
fb_mod_drm:         db "drm.ko", 0
fb_mod_nv:          db "nvidia.ko", 0
fb_mod_nvuvm:       db "nvidia-uvm.ko", 0
fb_nv_params:       db "NVreg_EnableGpuFirmware=1 NVreg_OpenRmEnableUnsupportedGpus=1", 0
str_empty:          db 0

align 8
fallback_mods:
    dq fb_mod_xhci_ren, str_empty
    dq fb_mod_xhci,     str_empty
    dq fb_mod_hid,      str_empty
    dq fb_mod_usbhid,   str_empty
    dq fb_mod_hidgen,   str_empty
    dq fb_mod_libahci,  str_empty
    dq fb_mod_ahci,     str_empty
    dq fb_mod_usbstor,  str_empty
    dq fb_mod_uas,      str_empty
    dq fb_mod_nls1,     str_empty
    dq fb_mod_isofs,    str_empty
    dq fb_mod_drm,      str_empty
    dq fb_mod_nv,       fb_nv_params
    dq fb_mod_nvuvm,    str_empty
    dq 0, 0

; Interactive commands
cmd_clear:          db "/clear", 0
cmd_stats:          db "/stats", 0
cmd_think:          db "/think", 0
cmd_dmesg:          db "/dmesg", 0
cmd_lspci:          db "/lspci", 0
cmd_lsmod:          db "/lsmod", 0
cmd_mem:            db "/mem", 0
cmd_retry:          db "/retry", 0
cmd_help:           db "/help", 0
cmd_reboot:         db "/reboot", 0
cmd_poweroff:       db "/poweroff", 0
cmd_quit:           db "/quit", 0
cmd_exit:           db "/exit", 0

; UI / Banner / Log strings
ansi_clear:         db 27, "[2J", 27, "[H", 0
msg_usage:
    db "Usage: asm-llm-gpu-os -m <model-v2.asmbin> [--gpu 0] [--max-seq 4096]", 10
    db "       [-n 512] [-p prompt] [--think] [--raw] [--tokens] [--bench-pp N]", 10, 0

msg_banner_pid1:
    db "========================================================================", 10
    db "  asm-llm GPU OS  |  Pure x86-64 NASM PID 1 + Ampere SM86 SASS Engine", 10
    db "  Zero libc | Zero systemd | Zero bash | Zero libcuda | Zero shell", 10
    db "========================================================================", 10, 0

msg_banner_cli:
    db "=== asm-llm GPU OS (Standalone Mode) | Pure NASM + SM86 SASS | Zero libc/CUDA ===", 10, 0

msg_kernel:         db "[OK] Linux kernel ", 0
msg_pid1_mode:      db " | PID 1 userspace: 1 static NASM ELF", 10, 0
msg_vfs_ok:         db "[OK] Mounted /dev (devtmpfs), /proc (proc), /sys (sysfs)", 10, 0
msg_disp_efifb:     db "[OK] Display mode: preserved UEFI efifb console (zero modeset flicker)", 10, 0
msg_disp_kms:       db "[OK] Display mode: NVIDIA KMS fbdev (nvidia-modeset + nvidia-drm fbdev=1)", 10, 0
msg_serial_ok:      db "[OK] Dual console active: /dev/console + /dev/ttyS0 mirror", 10, 0
msg_kmod_ok:        db "[OK] finit_module: ", 0
msg_kmod_exist:     db "[OK] built-in/loaded: ", 0
msg_kmod_warn:      db "[WARN] finit_module ", 0
msg_err_eq:         db " err=-", 0
msg_uvm_ok:         db "[OK] /dev/nvidia-uvm created (major=", 0
msg_uvm_end:        db ", minor=0)", 10, 0
msg_uvm_miss:       db "[WARN] nvidia-uvm not found in /proc/devices (no GPU or module absent)", 10, 0
msg_dev_ok:         db "[OK] NVIDIA device nodes ready (/dev/nvidiactl, /dev/nvidia0..7)", 10, 0

msg_model_scan:     db "[..] Scanning for model.asmbin (initramfs / USB / ISO9660)...", 10, 0
msg_model_found:    db "[OK] Model ready: ", 0
msg_model_from:     db " via ", 0
msg_model_mib1:     db " (", 0
msg_model_mib2:     db " MiB)", 10, 0
msg_model_none:     db "[WARN] No model.asmbin found on initramfs or boot media.", 10, 0

msg_gpu_info:       db "[OK] GPU ", 0
msg_gpu_colon:      db ": ", 0
msg_gpu_vram:       db " | VRAM: ", 0
msg_gpu_mib:        db " MiB | GSP: ", 0
msg_gpu_bar1:       db " | BAR1: ", 0
msg_mib_nl:         db " MiB", 10, 0
msg_gpu_unknown:    db "NVIDIA Ampere GPU", 0
msg_fw_unknown:     db "GSP-RM", 0
msg_cap_seq:        db "[OK] Auto-capped max_seq=", 0
msg_cap_seq2:       db " for detected VRAM", 10, 0

msg_load_ok:        db "[OK] Model loaded to GDDR6X VRAM | ", 0
msg_load_qmds:      db " decode QMDs, ", 0
msg_load_bpq:       db " prefill QMDs (", 0
msg_ms_end:         db " ms)", 10, 0
msg_ms_nl:          db " ms", 10, 0
msg_boot_ready:     db "[OK] Boot-to-prompt ready in ", 0
msg_load_err:       db "[FAIL] gpu_model_init failed: err=-", 0
msg_rm_err:         db " rmStatus=", 0
msg_no_gpu:         db "[INFO] No NVIDIA GPU detected on PCIe bus (expected in QEMU without passthrough).", 10, 0

msg_chat_help:
    db "Commands: /clear  /stats  /think  /dmesg  /lspci  /lsmod  /reboot  /poweroff", 10, 0
msg_cli_help:
    db "Commands: /clear  /stats  /think  /dmesg  /lspci  /lsmod  /quit", 10, 0
msg_diag_banner:
    db 10, "--- Safe PID 1 Diagnostic Console (kernel will not panic) ---", 10
    db "Commands: /dmesg  /lspci  /lsmod  /mem  /retry  /help  /reboot  /poweroff", 10, 0

msg_you_p1:         db 10, "You [kv=", 0
msg_you_p2:         db "/", 0
msg_you_p3:         db "]> ", 0
msg_asst:           db "Assistant> ", 0
msg_diag_prompt:    db 10, "diag> ", 0

msg_footer_pp:      db 10, "[pp: ", 0
msg_footer_at:      db " tok @ ", 0
msg_footer_dec:     db " tok/s | dec: ", 0
msg_footer_kv:      db " tok/s | kv: ", 0
msg_footer_end:     db "]", 10, 0

msg_cleared:        db "[OK] KV-cache cleared (kv_pos = 0).", 10, 0
msg_think_on:       db "[OK] Qwen3 thinking mode: ON", 10, 0
msg_think_off:      db "[OK] Qwen3 thinking mode: OFF", 10, 0
msg_ctx_full:       db "[WARN] Context limit reached. Type /clear to reset KV-cache.", 10, 0
msg_no_exit_pid1:   db "[INFO] Cannot exit PID 1. Use /reboot or /poweroff.", 10, 0
msg_not_pid1_reb:   db "[GUARD] Not running as PID 1; skipping host reboot/poweroff and exiting.", 10, 0
msg_rebooting:      db "[..] Syncing filesystems and rebooting...", 10, 0
msg_powering_off:   db "[..] Syncing filesystems and powering off...", 10, 0
msg_unknown_cmd:    db "[WARN] Unknown command. Type /help for available commands.", 10, 0

msg_stats_hdr:      db "--- asm-llm GPU OS Stats ---", 10, 0
msg_stats_gpu:      db "  GPU:        ", 0
msg_stats_kv:       db "  KV-cache:   ", 0
msg_stats_turns:    db " tokens (", 0
msg_stats_turns2:   db " turns) | think=", 0
msg_stats_last_pp:  db "  Last pp:    ", 0
msg_stats_last_dec: db "  Last dec:   ", 0
msg_stats_tot_dec:  db "  Total dec:  ", 0
msg_stats_in:       db " tok in ", 0
msg_stats_ms:       db " ms (", 0
msg_stats_tps:      db " tok/s)", 10, 0
msg_stats_bin:      db "  Userspace:  Pure x86-64 NASM + SM86 SASS (0 libc, 0 libcuda, 0 shell)", 10, 0

msg_lspci_hdr:      db "--- PCI Devices (/sys/bus/pci/devices) ---", 10, 0
msg_lsmod_hdr:      db "--- Loaded Kernel Modules (/proc/modules) ---", 10, 0
msg_dmesg_hdr:      db "--- Kernel Ring Buffer (dmesg) ---", 10, 0
msg_mem_hdr:        db "--- Memory (/proc/meminfo) ---", 10, 0
msg_pci_class:      db "  class=", 0
msg_on:             db "ON", 10, 0
msg_off:            db "OFF", 10, 0

; One-shot benchmark messages (compatible with 07-gpu-sass)
msg_prompt_tok:     db "[..] Prompt tokens: ", 0
msg_sep:            db 10, "--- Output ---", 10, 0
msg_os_stats1:      db 10, "--- Perf (Pure NASM + SM86 SASS, 0 libc, 0 libcuda) ---", 10, "Prefill: ", 0
msg_os_dec_hdr:     db "Decode:  ", 0
msg_tok_hdr:        db "Gen token IDs: ", 0

msg_ts_l:           db "[", 0
msg_ts_r:           db " ms] ", 0
msg_colon:          db ":", 0
msg_sp:             db " ", 0
msg_sp2:            db "  ", 0
msg_nl:             db 10, 0
msg_0x:             db "0x", 0
hex_chars:          db "0123456789abcdef"

align 8
d_1e6:              dq 1000000.0
d_1e9:              dq 1000000000.0
d_100:              dq 100.0
d_half:             dq 0.5

; ============================================================================
; Uninitialized BSS state
; ============================================================================
section .bss
alignb 8
g_is_pid1:          resq 1
g_t_boot_0:         resq 1
g_serial_fd:        resq 1              ; -1 if disabled, else fd for /dev/ttyS0 mirror
g_gpu_ready:        resq 1

; Runtime configuration
cfg_model:          resq 1
cfg_prompt:         resq 1
cfg_max_gen:        resq 1
cfg_gpu_idx:        resq 1
cfg_max_seq:        resq 1
cfg_max_seq_set:    resq 1              ; 1 if user explicitly set --max-seq
cfg_raw:            resq 1
cfg_think:          resq 1
cfg_print_toks:     resq 1
cfg_pp_serial:      resq 1
cfg_bench_pp:       resq 1
cfg_fbdev_kms:      resq 1

; Multi-turn KV-cache & performance counters
g_kv_pos:           resq 1
g_turns:            resq 1
g_last_pref_tok:    resq 1
g_last_pref_ns:     resq 1
g_last_dec_tok:     resq 1
g_last_dec_ns:      resq 1
g_total_dec_tok:    resq 1
g_total_dec_ns:     resq 1
g_gpu_vram_mib:     resq 1
g_model_size:       resq 1

; String & I/O buffers
alignb 16
g_model_path_buf:   resb 256
g_model_dev_buf:    resb 64
g_model_fs_buf:     resb 32
g_gpu_name_buf:     resb 128
g_gpu_fw_buf:       resb 64
g_gpu_bus_buf:      resb 64
g_cmdline_buf:      resb 4096
g_input_buf:        resb 4096
g_line_tmp:         resb 512
g_path_tmp:         resb 256
g_path_tmp2:        resb 256
g_read_small:       resb 128
g_utsname:          resb 512
g_hdr_buf:          resb 128
g_stat_buf:         resb STAT_SIZE
g_probe_cards:      resb CARDINFO_SIZE * 64
g_probe_tmp:        resb 256
g_dents_buf:        resb 8192
g_io_buf:           resb 65536

; ============================================================================
; Code
; ============================================================================
section .text
global _start

; ----------------------------------------------------------------------------
; Console Output Layer (writes to fd 1 + mirrors to g_serial_fd if active)
; ----------------------------------------------------------------------------

; con_write(rdi = buf, rsi = len)
con_write:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi
    mov     r13, rsi
    test    r13, r13
    jz      .done

    mov     edi, 1
    mov     rsi, r12
    mov     rdx, r13
    call    sys_write_all

    mov     rbx, [rel g_serial_fd]
    test    rbx, rbx
    js      .done

    ; Best-effort non-blocking mirror write to /dev/ttyS0
    mov     r8, r12
    mov     r9, r13
.ser_lp:
    test    r9, r9
    jz      .done
    mov     edi, ebx
    mov     rsi, r8
    mov     rdx, r9
    mov     eax, SYS_write
    syscall
    cmp     rax, ERR_EINTR
    je      .ser_lp
    cmp     rax, ERR_EAGAIN
    je      .done                       ; UART TX buffer full -> never hang real PC
    test    rax, rax
    jle     .ser_disable                ; real error -> disable serial mirror
    add     r8, rax
    sub     r9, rax
    jmp     .ser_lp
.ser_disable:
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    mov     qword [rel g_serial_fd], -1
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; con_cstr(rdi = nul-terminated string)
con_cstr:
    push    rbx
    mov     rbx, rdi
    call    str_len
    mov     rdi, rbx
    mov     rsi, rax
    call    con_write
    pop     rbx
    ret

; con_u64(rdi = val)
con_u64:
    sub     rsp, 40                     ; 16B aligned after call
    mov     rax, rdi
    lea     rcx, [rsp + 32]
    mov     r8, rcx
    mov     r9d, 10
    test    rax, rax
    jnz     .lp
    dec     rcx
    mov     byte [rcx], '0'
    jmp     .emit
.lp:
    xor     edx, edx
    div     r9
    add     dl, '0'
    dec     rcx
    mov     [rcx], dl
    test    rax, rax
    jnz     .lp
.emit:
    mov     rdi, rcx
    mov     rsi, r8
    sub     rsi, rcx
    call    con_write
    add     rsp, 40
    ret

; con_hex64(rdi = val)
con_hex64:
    push    rbx
    sub     rsp, 32
    mov     rbx, rdi
    lea     rdi, [rel msg_0x]
    call    con_cstr
    lea     r8, [rel hex_chars]
    mov     rcx, 16
    lea     rdi, [rsp]
.lp:
    rol     rbx, 4
    mov     eax, ebx
    and     eax, 0xf
    mov     al, [r8 + rax]
    mov     [rdi], al
    inc     rdi
    dec     rcx
    jnz     .lp
    mov     rdi, rsp
    mov     rsi, 16
    call    con_write
    add     rsp, 32
    pop     rbx
    ret

; con_f64_2dp(xmm0 = val)
con_f64_2dp:
    push    rbx
    sub     rsp, 32
    vmulsd  xmm0, xmm0, [rel d_100]
    vaddsd  xmm0, xmm0, [rel d_half]
    vcvttsd2si rax, xmm0
    test    rax, rax
    jns     .pos
    xor     eax, eax
.pos:
    xor     edx, edx
    mov     rcx, 100
    div     rcx
    mov     rbx, rdx                    ; frac 0..99
    mov     rdi, rax
    call    con_u64
    mov     byte [rsp], '.'
    mov     rax, rbx
    xor     edx, edx
    mov     rcx, 10
    div     rcx
    add     al, '0'
    add     dl, '0'
    mov     [rsp + 1], al
    mov     [rsp + 2], dl
    mov     rdi, rsp
    mov     rsi, 3
    call    con_write
    add     rsp, 32
    pop     rbx
    ret

; con_write_tok(edi = token_id) -> writes UTF-8 token bytes to console + serial mirror
con_write_tok:
    lea     rax, [rel g_ctx]
    mov     edi, edi
    cmp     rdi, [rax + CTX_VOCAB_SIZE]
    jae     .ret
    mov     rcx, [rax + CTX_TOK_OFFS_PTR]
    mov     edx, [rcx + rdi*4]
    mov     r8d, [rcx + rdi*4 + 4]
    sub     r8, rdx
    jz      .ret
    mov     rsi, [rax + CTX_TOK_BYTES_PTR]
    add     rsi, rdx
    mov     rdi, rsi
    mov     rsi, r8
    jmp     con_write
.ret:
    ret

; log_ts() -> prints "[NNNN ms] " when in PID 1 mode
log_ts:
    cmp     qword [rel g_is_pid1], 0
    je      .ret
    push    rbx
    call    sys_clock_ns
    sub     rax, [rel g_t_boot_0]
    xor     edx, edx
    mov     rcx, 1000000
    div     rcx
    mov     rbx, rax
    lea     rdi, [rel msg_ts_l]
    call    con_cstr
    mov     rdi, rbx
    call    con_u64
    lea     rdi, [rel msg_ts_r]
    call    con_cstr
    pop     rbx
.ret:
    ret

; ----------------------------------------------------------------------------
; String & System Utility Helpers
; ----------------------------------------------------------------------------

; str_starts_with(rdi = str, rsi = prefix) -> eax = 1 if match, else 0
str_starts_with:
.lp:
    movzx   eax, byte [rsi]
    test    al, al
    jz      .yes
    cmp     al, [rdi]
    jne     .no
    inc     rdi
    inc     rsi
    jmp     .lp
.yes:
    mov     eax, 1
    ret
.no:
    xor     eax, eax
    ret

; str_copy(rdi = dst, rsi = src, rdx = max_bytes) -> rax = copied len (excl NUL)
str_copy:
    xor     ecx, ecx
    dec     rdx
    js      .done
.lp:
    cmp     rcx, rdx
    jae     .term
    movzx   eax, byte [rsi + rcx]
    test    al, al
    jz      .term
    mov     [rdi + rcx], al
    inc     rcx
    jmp     .lp
.term:
    mov     byte [rdi + rcx], 0
.done:
    mov     rax, rcx
    ret

; str_cat(rdi = dst, rsi = src, rdx = total_max)
str_cat:
    push    rbx
    push    r12
    push    r13
    mov     rbx, rdi
    mov     r12, rsi
    mov     r13, rdx
    call    str_len
    cmp     rax, r13
    jae     .done
    lea     rdi, [rbx + rax]
    mov     rsi, r12
    mov     rdx, r13
    sub     rdx, rax
    call    str_copy
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; str_contains(rdi = haystack, rsi = needle) -> rax = ptr to match or 0
str_contains:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
.outer:
    cmp     byte [rbx], 0
    je      .not_found
    mov     rdi, rbx
    mov     rsi, r12
    call    str_starts_with
    test    eax, eax
    jnz     .found
    inc     rbx
    jmp     .outer
.found:
    mov     rax, rbx
    pop     r12
    pop     rbx
    ret
.not_found:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; read_file_to_buf(rdi = path, rsi = buf, rdx = max_bytes) -> rax = bytes read (NUL-term) or <0
read_file_to_buf:
    push    rbx
    push    r12
    push    r13
    push    r14
    mov     r12, rsi
    mov     r13, rdx
    dec     r13                         ; leave room for NUL
    call    sys_openat_ro
    test    rax, rax
    js      .err
    mov     rbx, rax                    ; fd
    xor     r14d, r14d                  ; total read
.rd_lp:
    cmp     r14, r13
    jae     .close_ok
    mov     edi, ebx
    lea     rsi, [r12 + r14]
    mov     rdx, r13
    sub     rdx, r14
    mov     eax, SYS_read
    syscall
    cmp     rax, ERR_EINTR
    je      .rd_lp
    test    rax, rax
    jle     .close_ok
    add     r14, rax
    jmp     .rd_lp
.close_ok:
    mov     byte [r12 + r14], 0
    mov     rdi, rbx
    call    sys_close
    mov     rax, r14
    jmp     .ret
.err:
    mov     byte [r12], 0
.ret:
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; sleep_ms(rdi = milliseconds)
sleep_ms:
    sub     rsp, 24                     ; struct timespec + align
    mov     rax, rdi
    xor     edx, edx
    mov     rcx, 1000
    div     rcx                         ; rax = sec, rdx = rem ms
    mov     [rsp], rax
    imul    rdx, rdx, 1000000
    mov     [rsp + 8], rdx
    mov     rdi, rsp
    xor     esi, esi
    mov     eax, SYS_nanosleep
    syscall
    add     rsp, 24
    ret

; makedev_linux(rdi = major, rsi = minor) -> rax = dev_t
makedev_linux:
    mov     rax, rsi
    and     rax, 0xff                   ; minor & 0xff
    mov     rcx, rdi
    and     rcx, 0xfff
    shl     rcx, 8
    or      rax, rcx                    ; | ((major & 0xfff) << 8)
    mov     rcx, rsi
    and     rcx, ~0xff
    shl     rcx, 12
    or      rax, rcx                    ; | ((minor & ~0xff) << 12)
    mov     rcx, rdi
    and     rcx, ~0xfff
    shl     rcx, 32
    or      rax, rcx                    ; | ((major & ~0xfff) << 32)
    ret

; configure_tty(edi = fd, esi = disable_isig) -> eax = 0 on success, <0 on error
configure_tty:
    push    rbx
    push    r12
    sub     rsp, 40                     ; 36B kernel termios + align
    mov     ebx, edi
    mov     r12d, esi
    mov     edi, ebx
    mov     esi, TCGETS
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .done

    or      dword [rsp + TERMIOS_IFLAG], ICRNL
    or      dword [rsp + TERMIOS_OFLAG], (OPOST | ONLCR)
    or      dword [rsp + TERMIOS_LFLAG], (ICANON | ECHO | ECHOE | ECHOK)
    test    r12d, r12d
    jz      .keep_isig
    and     dword [rsp + TERMIOS_LFLAG], ~ISIG
.keep_isig:
    mov     edi, ebx
    mov     esi, TCSETS
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
.done:
    add     rsp, 40
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Interactive Dual-Console Line Reader (fd 0 + optional g_serial_fd via poll)
; con_read_line(rdi = buf, rsi = max_len) -> rax = line_len (>=0), or -1 on EOF
; ----------------------------------------------------------------------------
con_read_line:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    sub     rsp, 32                     ; pollfd[2] (16B) + char buf + align
    mov     r12, rdi                    ; dst buf
    lea     r13, [rsi - 1]              ; max chars (reserve NUL)
    xor     r14d, r14d                  ; cur len

    ; Fast path when no serial mirror: read 1 byte at a time from fd 0
    cmp     qword [rel g_serial_fd], 0
    jl      .fd0_only_lp

.poll_lp:
    mov     rbx, [rel g_serial_fd]
    test    rbx, rbx
    js      .fd0_only_lp

    mov     dword [rsp + 0], 0          ; pollfd[0].fd = 0
    mov     word  [rsp + 4], POLLIN
    mov     word  [rsp + 6], 0
    mov     dword [rsp + 8], ebx        ; pollfd[1].fd = g_serial_fd
    mov     word  [rsp + 12], POLLIN
    mov     word  [rsp + 14], 0

    mov     rdi, rsp
    mov     esi, 2
    mov     edx, -1                     ; infinite timeout
    mov     eax, SYS_poll
    syscall
    cmp     rax, ERR_EINTR
    je      .poll_lp
    test    rax, rax
    jle     .poll_lp

    ; Check serial errors first so we never spin on absent UART
    movzx   eax, word [rsp + 14]
    test    eax, (POLLERR | POLLHUP | POLLNVAL)
    jz      .chk_fd0_poll
    mov     edi, ebx
    mov     eax, SYS_close
    syscall
    mov     qword [rel g_serial_fd], -1
    jmp     .chk_fd0_poll

.chk_fd0_poll:
    movzx   eax, word [rsp + 6]
    test    eax, POLLIN
    jz      .chk_ser_poll
    mov     ebp, 0                      ; read from fd 0
    jmp     .drain_one

.chk_ser_poll:
    cmp     qword [rel g_serial_fd], 0
    jl      .poll_lp
    movzx   eax, word [rsp + 14]
    test    eax, POLLIN
    jz      .poll_lp
    mov     ebp, [rel g_serial_fd]      ; read from serial fd

.drain_one:
    mov     edi, ebp
    lea     rsi, [rsp + 24]
    mov     edx, 1
    mov     eax, SYS_read
    syscall
    cmp     rax, ERR_EINTR
    je      .drain_one
    cmp     rax, ERR_EAGAIN
    je      .poll_lp
    test    rax, rax
    js      .drain_err
    jz      .drain_eof
    movzx   eax, byte [rsp + 24]
    cmp     al, 10                      ; '\n'
    je      .finish_line
    cmp     al, 13                      ; '\r'
    je      .finish_line
    cmp     r14, r13
    jae     .drain_one
    mov     [r12 + r14], al
    inc     r14
    jmp     .drain_one

.drain_err:
    cmp     ebp, 0
    je      .eof_or_sleep
    mov     edi, ebp
    mov     eax, SYS_close
    syscall
    mov     qword [rel g_serial_fd], -1
    jmp     .poll_lp

.drain_eof:
    cmp     ebp, 0
    jne     .poll_lp
    jmp     .eof_or_sleep

.fd0_only_lp:
    mov     edi, 0
    lea     rsi, [rsp + 24]
    mov     edx, 1
    mov     eax, SYS_read
    syscall
    cmp     rax, ERR_EINTR
    je      .fd0_only_lp
    test    rax, rax
    jle     .eof_or_sleep
    movzx   eax, byte [rsp + 24]
    cmp     al, 10                      ; '\n'
    je      .finish_line
    cmp     al, 13                      ; '\r'
    je      .fd0_only_lp
    cmp     r14, r13
    jae     .fd0_only_lp
    mov     [r12 + r14], al
    inc     r14
    jmp     .fd0_only_lp

.eof_or_sleep:
    test    r14, r14
    jnz     .finish_line
    cmp     qword [rel g_is_pid1], 0
    je      .ret_eof
    ; Never exit PID 1 on EOF
    mov     rdi, 100
    call    sleep_ms
    jmp     .fd0_only_lp

.finish_line:
    ; Strip trailing spaces/CR
.trim_lp:
    test    r14, r14
    jz      .term
    movzx   eax, byte [r12 + r14 - 1]
    cmp     al, 13
    je      .trim_dec
    cmp     al, 10
    je      .trim_dec
    jmp     .term
.trim_dec:
    dec     r14
    jmp     .trim_lp
.term:
    mov     byte [r12 + r14], 0
    mov     rax, r14
    jmp     .ret
.ret_eof:
    mov     byte [r12], 0
    mov     rax, -1
.ret:
    add     rsp, 32
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; PID 1 Mount, Console, Cmdline, Module Loader, Devnodes & Model Discovery
; ----------------------------------------------------------------------------

; mount_vfs(rdi = target, rsi = fstype)
mount_vfs:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    ; mkdirat(AT_FDCWD, target, 0755)
    mov     rdi, AT_FDCWD
    mov     rsi, rbx
    mov     edx, MODE_DIR_0755
    mov     eax, SYS_mkdirat
    syscall
    ; mount(fstype, target, fstype, 0, NULL)
    mov     rdi, r12
    mov     rsi, rbx
    mov     rdx, r12
    xor     r10d, r10d
    xor     r8d, r8d
    mov     eax, SYS_mount
    syscall
    pop     r12
    pop     rbx
    ret

; setup_console() - Opens /dev/console for fds 0/1/2 + optional /dev/ttyS0 mirror
setup_console:
    push    rbx
    ; Create new session
    mov     eax, SYS_setsid
    syscall

    ; Open /dev/console, fallback /dev/tty0, fallback /dev/ttyS0
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_console]
    mov     edx, O_RDWR
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    jns     .got_con

    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_tty0]
    mov     edx, O_RDWR
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    jns     .got_con

    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_ttys0]
    mov     edx, O_RDWR
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .con_done

.got_con:
    mov     rbx, rax
    mov     edi, ebx
    mov     esi, TIOCSCTTY
    xor     edx, edx
    mov     eax, SYS_ioctl
    syscall

    mov     edi, ebx
    xor     esi, esi
    mov     eax, SYS_dup2
    syscall
    mov     edi, ebx
    mov     esi, 1
    mov     eax, SYS_dup2
    syscall
    mov     edi, ebx
    mov     esi, 2
    mov     eax, SYS_dup2
    syscall
    cmp     rbx, 2
    jbe     .cfg_fd0
    mov     rdi, rbx
    call    sys_close

.cfg_fd0:
    xor     edi, edi
    mov     esi, 1                      ; disable ISIG in PID 1
    call    configure_tty

    ; Read /proc/cmdline early to check whether /dev/console is already ttyS0
    lea     rdi, [rel path_cmdline]
    lea     rsi, [rel g_cmdline_buf]
    mov     rdx, 4096
    call    read_file_to_buf

    ; Check if console=ttyS0 appears AFTER console=tty0 (or without console=tty0)
    lea     rdi, [rel g_cmdline_buf]
    lea     rsi, [rel cmd_cons_ttys0]
    call    str_contains
    mov     rbx, rax                    ; ptr to console=ttyS0 (or 0)
    lea     rdi, [rel g_cmdline_buf]
    lea     rsi, [rel cmd_cons_tty0]
    call    str_contains                ; rax = ptr to console=tty0 (or 0)
    ; If ttyS0 is active AND (no tty0 OR ttyS0 appears after tty0), /dev/console IS ttyS0 -> no mirror needed
    test    rbx, rbx
    jz      .try_serial_mirror
    test    rax, rax
    jz      .con_done
    cmp     rbx, rax
    ja      .con_done

.try_serial_mirror:
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_ttys0]
    mov     edx, O_RDWR_NOCTTY_NONBLOCK
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .con_done
    mov     rbx, rax
    mov     edi, ebx
    mov     esi, 1
    call    configure_tty
    test    rax, rax
    js      .close_ser
    mov     [rel g_serial_fd], rbx
    jmp     .con_done
.close_ser:
    mov     rdi, rbx
    call    sys_close
.con_done:
    pop     rbx
    ret

; parse_proc_cmdline() - Parses asmllm.* parameters from g_cmdline_buf
parse_proc_cmdline:
    push    rbx
    push    r12
    lea     rbx, [rel g_cmdline_buf]
.tok_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done
    cmp     al, ' '
    je      .skip_ws
    cmp     al, 10
    je      .skip_ws
    cmp     al, 9
    je      .skip_ws

    ; Find end of token -> r12
    mov     r12, rbx
.end_lp:
    movzx   eax, byte [r12]
    test    al, al
    jz      .have_tok
    cmp     al, ' '
    je      .have_tok
    cmp     al, 10
    je      .have_tok
    cmp     al, 9
    je      .have_tok
    inc     r12
    jmp     .end_lp

.have_tok:
    ; Temporarily NUL-terminate token (save byte on stack)
    movzx   eax, byte [r12]
    push    rax
    mov     byte [r12], 0

    mov     rdi, rbx
    lea     rsi, [rel cmd_fbdev_on]
    call    str_eq
    test    eax, eax
    jz      .chk_think
    mov     qword [rel cfg_fbdev_kms], 1
    jmp     .next_tok

.chk_think:
    mov     rdi, rbx
    lea     rsi, [rel cmd_think_on]
    call    str_eq
    test    eax, eax
    jz      .chk_gpu
    mov     qword [rel cfg_think], 1
    jmp     .next_tok

.chk_gpu:
    mov     rdi, rbx
    lea     rsi, [rel cmd_gpu_pfx]
    call    str_starts_with
    test    eax, eax
    jz      .chk_maxseq
    lea     rdi, [rbx + 11]
    call    parse_u64
    mov     [rel cfg_gpu_idx], rax
    jmp     .next_tok

.chk_maxseq:
    mov     rdi, rbx
    lea     rsi, [rel cmd_maxseq_pfx]
    call    str_starts_with
    test    eax, eax
    jz      .chk_model
    lea     rdi, [rbx + 15]
    call    parse_u64
    mov     [rel cfg_max_seq], rax
    mov     qword [rel cfg_max_seq_set], 1
    jmp     .next_tok

.chk_model:
    mov     rdi, rbx
    lea     rsi, [rel cmd_model_pfx]
    call    str_starts_with
    test    eax, eax
    jz      .next_tok
    lea     rdi, [rel g_model_path_buf]
    lea     rsi, [rbx + 13]
    mov     rdx, 256
    call    str_copy
    lea     rax, [rel g_model_path_buf]
    mov     [rel cfg_model], rax

.next_tok:
    pop     rax
    mov     [r12], al
    mov     rbx, r12
    jmp     .tok_lp

.skip_ws:
    inc     rbx
    jmp     .tok_lp
.done:
    pop     r12
    pop     rbx
    ret

; load_one_kmod(rdi = filename, rsi = params_str) -> rax = 0 on ok/skip, <0 on err
load_one_kmod:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; filename (e.g. "nvidia.ko")
    mov     r13, rsi                    ; params

    ; Build "/modules/<filename>" in g_path_tmp
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_mod_dir]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    mov     rsi, r12
    mov     rdx, 256
    call    str_cat

    ; Open .ko read-only
    mov     rdi, AT_FDCWD
    lea     rsi, [rel g_path_tmp]
    mov     edx, O_RDONLY_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .missing                    ; optional or built-in -> skip cleanly
    mov     rbx, rax                    ; fd

    ; finit_module(fd, params, 0)
    mov     edi, ebx
    mov     rsi, r13
    xor     edx, edx
    mov     eax, SYS_finit_module
    syscall
    push    rax
    mov     rdi, rbx
    call    sys_close
    pop     rax

    test    rax, rax
    jz      .ok
    cmp     rax, ERR_EEXIST
    je      .exists

    ; Print warning with negated errno
    push    rax
    call    log_ts
    lea     rdi, [rel msg_kmod_warn]
    call    con_cstr
    mov     rdi, r12
    call    con_cstr
    lea     rdi, [rel msg_err_eq]
    call    con_cstr
    pop     rax
    push    rax
    neg     rax
    mov     rdi, rax
    call    con_u64
    lea     rdi, [rel msg_nl]
    call    con_cstr
    pop     rax
    jmp     .ret

.exists:
    call    log_ts
    lea     rdi, [rel msg_kmod_exist]
    call    con_cstr
    mov     rdi, r12
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr
    xor     eax, eax
    jmp     .ret

.ok:
    call    log_ts
    lea     rdi, [rel msg_kmod_ok]
    call    con_cstr
    mov     rdi, r12
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr
    xor     eax, eax
    jmp     .ret

.missing:
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; load_kmod_manifest(rdi = manifest_path) -> eax = 1 if manifest existed, 0 if not
load_kmod_manifest:
    push    rbx
    push    r12
    push    r13
    lea     rsi, [rel g_io_buf]
    mov     rdx, 65536
    call    read_file_to_buf
    test    rax, rax
    js      .not_found

    lea     rbx, [rel g_io_buf]
.line_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done_ok
    cmp     al, 10
    je      .skip_nl
    cmp     al, '#'
    je      .skip_comment

    ; Parse line: <filename.ko>|<params>\n (or <filename.ko>\n)
    mov     r12, rbx                    ; start of filename
    xor     r13d, r13d                  ; ptr to params (or 0)
.scan_line:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .line_end
    cmp     al, 10
    je      .line_end
    cmp     al, 13
    je      .line_cr
    cmp     al, '|'
    jne     .scan_next
    test    r13, r13
    jnz     .scan_next
    mov     byte [rbx], 0
    lea     r13, [rbx + 1]
    jmp     .scan_next
.line_cr:
    mov     byte [rbx], 0
.scan_next:
    inc     rbx
    jmp     .scan_line

.line_end:
    movzx   ecx, byte [rbx]
    mov     byte [rbx], 0
    test    ecx, ecx
    jz      .do_load
    inc     rbx                         ; advance past '\n'
.do_load:
    cmp     byte [r12], 0
    je      .line_lp
    mov     rdi, r12
    mov     rsi, r13
    test    rsi, rsi
    jnz     .call_ld
    lea     rsi, [rel str_empty]
.call_ld:
    call    load_one_kmod
    jmp     .line_lp

.skip_comment:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .done_ok
    inc     rbx
    cmp     al, 10
    jne     .skip_comment
    jmp     .line_lp

.skip_nl:
    inc     rbx
    jmp     .line_lp

.done_ok:
    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret
.not_found:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; load_all_kmods()
load_all_kmods:
    push    rbx
    lea     rdi, [rel path_base_list]
    call    load_kmod_manifest
    test    eax, eax
    jnz     .chk_fbdev

    ; Fallback static module list
    lea     rbx, [rel fallback_mods]
.fb_lp:
    mov     rdi, [rbx]
    test    rdi, rdi
    jz      .chk_fbdev
    mov     rsi, [rbx + 8]
    call    load_one_kmod
    add     rbx, 16
    jmp     .fb_lp

.chk_fbdev:
    cmp     qword [rel cfg_fbdev_kms], 0
    je      .done
    lea     rdi, [rel path_fbdev_list]
    call    load_kmod_manifest
.done:
    pop     rbx
    ret

; setup_nvidia_devnodes() - Creates /dev/nvidiactl, /dev/nvidia0..7, /dev/nvidia-uvm
setup_nvidia_devnodes:
    push    rbx
    push    r12
    push    r13

    ; /dev/nvidiactl (195, 255)
    mov     rdi, 195
    mov     rsi, 255
    call    makedev_linux
    mov     r10, rax
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nvidiactl]
    mov     edx, MODE_CHR_0666
    mov     eax, SYS_mknodat
    syscall

    ; /dev/nvidia0 .. /dev/nvidia7 (195, 0..7)
    xor     ebx, ebx
.nv_dev_lp:
    cmp     ebx, 8
    jae     .nv_devs_done
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_nvidia_pfx]
    mov     rdx, 32
    call    str_copy
    lea     rcx, [rel g_path_tmp]
    lea     eax, [ebx + '0']
    mov     [rcx + 11], al
    mov     byte [rcx + 12], 0
    mov     rdi, 195
    mov     rsi, rbx
    call    makedev_linux
    mov     r10, rax
    mov     rdi, AT_FDCWD
    lea     rsi, [rel g_path_tmp]
    mov     edx, MODE_CHR_0666
    mov     eax, SYS_mknodat
    syscall
    inc     ebx
    jmp     .nv_dev_lp

.nv_devs_done:
    cmp     qword [rel cfg_fbdev_kms], 0
    je      .dev_log
    mov     rdi, 195
    mov     rsi, 254
    call    makedev_linux
    mov     r10, rax
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nv_modeset]
    mov     edx, MODE_CHR_0666
    mov     eax, SYS_mknodat
    syscall

.dev_log:
    call    log_ts
    lea     rdi, [rel msg_dev_ok]
    call    con_cstr

    ; Parse /proc/devices for dynamic nvidia-uvm major
    lea     rdi, [rel path_devices]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 16384
    call    read_file_to_buf
    test    rax, rax
    jle     .uvm_missing

    lea     rbx, [rel g_io_buf]
.dev_line_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .uvm_missing
    ; Skip leading spaces
.sp_lp:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    jne     .chk_digit
    inc     rbx
    jmp     .sp_lp
.chk_digit:
    sub     eax, '0'
    cmp     eax, 9
    ja      .next_dev_line
    mov     rdi, rbx
    call    parse_u64
    mov     r12, rax                    ; candidate major
    ; Advance past digits & spaces to device name
.adv_dig:
    movzx   eax, byte [rbx]
    sub     eax, '0'
    cmp     eax, 9
    ja      .adv_sp
    inc     rbx
    jmp     .adv_dig
.adv_sp:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .adv_sp_inc
    cmp     al, 9
    je      .adv_sp_inc
    jmp     .cmp_uvm
.adv_sp_inc:
    inc     rbx
    jmp     .adv_sp
.cmp_uvm:
    mov     rdi, rbx
    lea     rsi, [rel str_nvidia_uvm_tok]
    call    str_starts_with
    test    eax, eax
    jz      .next_dev_line
    ; Verify exact word end (newline or NUL or space after "nvidia-uvm", not "nvidia-uvm-tools")
    movzx   eax, byte [rbx + 10]
    cmp     al, 10
    je      .found_uvm
    cmp     al, 13
    je      .found_uvm
    test    al, al
    jz      .found_uvm
    cmp     al, ' '
    je      .found_uvm

.next_dev_line:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .uvm_missing
    inc     rbx
    cmp     al, 10
    jne     .next_dev_line
    jmp     .dev_line_lp

.found_uvm:
    mov     rdi, r12
    xor     esi, esi                    ; minor 0
    call    makedev_linux
    mov     r10, rax
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nvidia_uvm]
    mov     edx, MODE_CHR_0666
    mov     eax, SYS_mknodat
    syscall

    call    log_ts
    lea     rdi, [rel msg_uvm_ok]
    call    con_cstr
    mov     rdi, r12
    call    con_u64
    lea     rdi, [rel msg_uvm_end]
    call    con_cstr
    jmp     .done

.uvm_missing:
    call    log_ts
    lea     rdi, [rel msg_uvm_miss]
    call    con_cstr
.done:
    pop     r13
    pop     r12
    pop     rbx
    ret

; check_asmbin_file(rdi = path) -> rax = file_size (>0) if valid ASML v2, else 0
check_asmbin_file:
    push    rbx
    push    r12
    call    sys_openat_ro
    test    rax, rax
    js      .bad
    mov     rbx, rax
    mov     rdi, rbx
    lea     rsi, [rel g_stat_buf]
    call    sys_fstat
    test    rax, rax
    js      .bad_close
    mov     r12, [rel g_stat_buf + STAT_ST_SIZE]
    cmp     r12, 128
    jb      .bad_close
    mov     edi, ebx
    lea     rsi, [rel g_hdr_buf]
    mov     edx, 128
    mov     eax, SYS_read
    syscall
    cmp     rax, 128
    jne     .bad_close
    mov     rdi, rbx
    call    sys_close
    cmp     dword [rel g_hdr_buf + HDR_MAGIC], ASMBIN_MAGIC
    jne     .bad
    cmp     dword [rel g_hdr_buf + HDR_VERSION], ASMBIN_VERSION_V2
    jne     .bad
    mov     rax, r12
    pop     r12
    pop     rbx
    ret
.bad_close:
    mov     rdi, rbx
    call    sys_close
.bad:
    xor     eax, eax
    pop     r12
    pop     rbx
    ret

; try_mount_and_find_model(rdi = dev_path) -> rax = file_size (>0) if found (keeps /mnt mounted!), else 0
try_mount_and_find_model:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdi                    ; dev_path

    ; Quick access check on device node
    mov     rdi, r12
    xor     esi, esi                    ; F_OK
    mov     eax, SYS_access
    syscall
    test    rax, rax
    js      .fail

    ; Try 3 read-only filesystems: iso9660, vfat, exfat
    xor     ebx, ebx
.fs_lp:
    cmp     ebx, 0
    je      .fs0
    cmp     ebx, 1
    je      .fs1
    cmp     ebx, 2
    je      .fs2
    jmp     .fail
.fs0:
    lea     r13, [rel fs_iso9660]
    jmp     .do_mnt
.fs1:
    lea     r13, [rel fs_vfat]
    jmp     .do_mnt
.fs2:
    lea     r13, [rel fs_exfat]

.do_mnt:
    mov     rdi, r12                    ; source
    lea     rsi, [rel path_mnt]         ; target
    mov     rdx, r13                    ; fstype
    mov     r10, MS_RDONLY              ; strictly read-only!
    xor     r8d, r8d                    ; data = NULL
    mov     eax, SYS_mount
    syscall
    test    rax, rax
    js      .next_fs

    ; Mounted! Check /mnt/model.asmbin then /mnt/models/model.asmbin
    lea     rdi, [rel path_mnt_model1]
    call    check_asmbin_file
    test    rax, rax
    jz      .chk_m2
    push    rax
    lea     rdi, [rel g_model_path_buf]
    lea     rsi, [rel path_mnt_model1]
    mov     rdx, 256
    call    str_copy
    jmp     .found_keep

.chk_m2:
    lea     rdi, [rel path_mnt_model2]
    call    check_asmbin_file
    test    rax, rax
    jz      .unmount_next
    push    rax
    lea     rdi, [rel g_model_path_buf]
    lea     rsi, [rel path_mnt_model2]
    mov     rdx, 256
    call    str_copy

.found_keep:
    lea     rdi, [rel g_model_dev_buf]
    mov     rsi, r12
    mov     rdx, 64
    call    str_copy
    lea     rdi, [rel g_model_fs_buf]
    mov     rsi, r13
    mov     rdx, 32
    call    str_copy
    lea     rax, [rel g_model_path_buf]
    mov     [rel cfg_model], rax
    pop     rax
    mov     [rel g_model_size], rax
    pop     r13
    pop     r12
    pop     rbx
    ret

.unmount_next:
    lea     rdi, [rel path_mnt]
    xor     esi, esi
    mov     eax, SYS_umount2
    syscall

.next_fs:
    inc     ebx
    jmp     .fs_lp

.fail:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; discover_model() -> rax = file_size (>0) if found, else 0
discover_model:
    push    rbx
    push    r12
    push    r13

    ; 1. Explicit path already configured?
    mov     rdi, [rel cfg_model]
    test    rdi, rdi
    jz      .chk_initrd
    call    check_asmbin_file
    test    rax, rax
    jz      .chk_initrd
    mov     [rel g_model_size], rax
    jmp     .log_found_direct

.chk_initrd:
    ; 2. Embedded /model.asmbin in initramfs?
    lea     rdi, [rel path_initrd_model]
    call    check_asmbin_file
    test    rax, rax
    jz      .scan_media
    mov     [rel g_model_size], rax
    lea     rdi, [rel g_model_path_buf]
    lea     rsi, [rel path_initrd_model]
    mov     rdx, 256
    call    str_copy
    lea     rax, [rel g_model_path_buf]
    mov     [rel cfg_model], rax
    jmp     .log_found_direct

.scan_media:
    call    log_ts
    lea     rdi, [rel msg_model_scan]
    call    con_cstr

    ; Up to 8 passes (4 seconds max) to allow USB 3.0 flash drive enumeration
    xor     r12d, r12d
.pass_lp:
    cmp     r12d, 8
    jae     .not_found

    ; Try optical / QEMU CD-ROM first
    lea     rdi, [rel path_dev_sr0]
    call    try_mount_and_find_model
    test    rax, rax
    jnz     .log_found_mnt

    lea     rdi, [rel path_dev_sr1]
    call    try_mount_and_find_model
    test    rax, rax
    jnz     .log_found_mnt

    ; Parse /proc/partitions and probe every block device / partition read-only
    lea     rdi, [rel path_partitions]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 16384
    call    read_file_to_buf
    test    rax, rax
    jle     .pass_sleep

    lea     rbx, [rel g_io_buf]
    ; Skip 2 header lines
    xor     ecx, ecx
.hdr_skip:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .pass_sleep
    inc     rbx
    cmp     al, 10
    jne     .hdr_skip
    inc     ecx
    cmp     ecx, 2
    jb      .hdr_skip

.part_line_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .pass_sleep
    cmp     al, 10
    je      .part_next_char

    ; Line format: "   8        0  31266816 sda\n" -> extract 4th column (name)
    xor     r13d, r13d                  ; field count
.fld_lp:
    ; Skip whitespace
.fws:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .pass_sleep
    cmp     al, 10
    je      .part_next_char
    cmp     al, ' '
    je      .fws_inc
    cmp     al, 9
    je      .fws_inc
    jmp     .f_start
.fws_inc:
    inc     rbx
    jmp     .fws

.f_start:
    cmp     r13d, 3
    je      .extract_name
    ; Skip non-whitespace field
.f_skip:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .pass_sleep
    cmp     al, 10
    je      .part_next_char
    cmp     al, ' '
    je      .f_next
    cmp     al, 9
    je      .f_next
    inc     rbx
    jmp     .f_skip
.f_next:
    inc     r13d
    jmp     .fld_lp

.extract_name:
    ; Build "/dev/<name>" in g_path_tmp
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_dev_slash]
    mov     rdx, 64
    call    str_copy
    lea     rdi, [rel g_path_tmp + 5]
    xor     ecx, ecx
.nm_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .nm_done
    cmp     al, 10
    je      .nm_done
    cmp     al, 13
    je      .nm_done
    cmp     al, ' '
    je      .nm_done
    cmp     ecx, 40
    jae     .nm_adv
    mov     [rdi + rcx], al
    inc     ecx
.nm_adv:
    inc     rbx
    jmp     .nm_lp
.nm_done:
    mov     byte [rdi + rcx], 0
    ; Skip to end of line
.eol_lp:
    movzx   eax, byte [rbx]
    test    al, al
    jz      .probe_part
    inc     rbx
    cmp     al, 10
    jne     .eol_lp

.probe_part:
    test    ecx, ecx
    jz      .part_line_lp
    ; Save rbx across mount probe
    push    rbx
    lea     rdi, [rel g_path_tmp]
    call    try_mount_and_find_model
    pop     rbx
    test    rax, rax
    jnz     .log_found_mnt
    jmp     .part_line_lp

.part_next_char:
    inc     rbx
    jmp     .part_line_lp

.pass_sleep:
    inc     r12d
    cmp     r12d, 8
    jae     .not_found
    mov     rdi, 500
    call    sleep_ms
    jmp     .pass_lp

.log_found_direct:
    call    log_ts
    lea     rdi, [rel msg_model_found]
    call    con_cstr
    mov     rdi, [rel cfg_model]
    call    con_cstr
    lea     rdi, [rel msg_model_mib1]
    call    con_cstr
    mov     rdi, [rel g_model_size]
    shr     rdi, 20
    call    con_u64
    lea     rdi, [rel msg_model_mib2]
    call    con_cstr
    mov     rax, [rel g_model_size]
    jmp     .ret

.log_found_mnt:
    call    log_ts
    lea     rdi, [rel msg_model_found]
    call    con_cstr
    mov     rdi, [rel cfg_model]
    call    con_cstr
    lea     rdi, [rel msg_model_from]
    call    con_cstr
    lea     rdi, [rel g_model_dev_buf]
    call    con_cstr
    lea     rdi, [rel msg_model_mib1]
    call    con_cstr
    mov     rdi, [rel g_model_size]
    shr     rdi, 20
    call    con_u64
    lea     rdi, [rel msg_model_mib2]
    call    con_cstr
    mov     rax, [rel g_model_size]
    jmp     .ret

.not_found:
    call    log_ts
    lea     rdi, [rel msg_model_none]
    call    con_cstr
    xor     eax, eax
.ret:
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; GPU Introspection: procfs name/firmware + NVRM exact VRAM probe (12G/24G)
; ----------------------------------------------------------------------------

; extract_kv_value(rdi = buf, rsi = key, rdx = dst, rcx = dst_max) -> eax = 1 if found
extract_kv_value:
    push    rbx
    push    r12
    push    r13
    mov     r12, rdx
    mov     r13, rcx
    push    rsi
    call    str_contains
    pop     rsi
    test    rax, rax
    jz      .not_found
    mov     rbx, rax
    mov     rdi, rsi
    call    str_len
    add     rbx, rax
.skip_ws:
    movzx   eax, byte [rbx]
    cmp     al, ' '
    je      .ws_inc
    cmp     al, 9
    je      .ws_inc
    jmp     .copy_val
.ws_inc:
    inc     rbx
    jmp     .skip_ws
.copy_val:
    xor     ecx, ecx
    dec     r13
.cp_lp:
    cmp     rcx, r13
    jae     .cp_done
    movzx   eax, byte [rbx + rcx]
    test    al, al
    jz      .cp_done
    cmp     al, 10
    je      .cp_done
    cmp     al, 13
    je      .cp_done
    mov     [r12 + rcx], al
    inc     rcx
    jmp     .cp_lp
.cp_done:
    mov     byte [r12 + rcx], 0
    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret
.not_found:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; inspect_gpu_procfs(edi = target_minor) - Populates g_gpu_name_buf & g_gpu_fw_buf
inspect_gpu_procfs:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    mov     r12d, edi                   ; target minor

    ; Defaults
    lea     rdi, [rel g_gpu_name_buf]
    lea     rsi, [rel msg_gpu_unknown]
    mov     rdx, 128
    call    str_copy
    lea     rdi, [rel g_gpu_fw_buf]
    lea     rsi, [rel msg_fw_unknown]
    mov     rdx, 64
    call    str_copy

    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nv_gpus_dir]
    mov     edx, O_RDONLY_DIR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .done
    mov     r13, rax                    ; dir fd

.dents_lp:
    mov     edi, r13d
    lea     rsi, [rel g_dents_buf]
    mov     edx, 8192
    mov     eax, SYS_getdents64
    syscall
    test    rax, rax
    jle     .close_dir
    mov     r14, rax                    ; nread
    xor     ebx, ebx                    ; pos
.ent_lp:
    cmp     rbx, r14
    jae     .dents_lp
    lea     rbp, [rel g_dents_buf + rbx]
    movzx   eax, word [rbp + DIRENT_RECLEN]
    add     rbx, rax
    lea     rsi, [rbp + DIRENT_NAME]
    cmp     byte [rsi], '.'
    je      .ent_lp

    ; Read /proc/driver/nvidia/gpus/<bdf>/information
    push    rsi
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_nv_gpus_dir]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_dev_slash + 4] ; "/"
    mov     rdx, 256
    call    str_cat
    pop     rsi
    lea     rdi, [rel g_path_tmp]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel sub_info]
    mov     rdx, 256
    call    str_cat

    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 4096
    call    read_file_to_buf
    test    rax, rax
    jle     .ent_lp

    ; Check Device Minor matches r12d
    lea     rdi, [rel g_io_buf]
    lea     rsi, [rel key_minor]
    lea     rdx, [rel g_read_small]
    mov     rcx, 32
    call    extract_kv_value
    test    eax, eax
    jz      .ent_lp
    lea     rdi, [rel g_read_small]
    call    parse_u64
    cmp     eax, r12d
    jne     .ent_lp

    ; Match! Extract Model, GPU Firmware, Bus Location
    lea     rdi, [rel g_io_buf]
    lea     rsi, [rel key_model]
    lea     rdx, [rel g_gpu_name_buf]
    mov     rcx, 128
    call    extract_kv_value

    lea     rdi, [rel g_io_buf]
    lea     rsi, [rel key_fw]
    lea     rdx, [rel g_gpu_fw_buf]
    mov     rcx, 64
    call    extract_kv_value

    lea     rdi, [rel g_io_buf]
    lea     rsi, [rel key_busloc]
    lea     rdx, [rel g_gpu_bus_buf]
    mov     rcx, 64
    call    extract_kv_value

.close_dir:
    mov     rdi, r13
    call    sys_close
.done:
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; probe_gpu_vram(edi = gpu_idx) -> rax = vram_mib (>=0 if GPU present; 0 if unknown size), or -1 if no GPU
; Uses lightweight temporary NVRM session and closes all fds cleanly before gpu_model_init!
probe_gpu_vram:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15
    sub     rsp, 104                    ; stack locals (16B aligned: 6*8 + 104 + 8 = 160)
    ; [rsp+0..31]  = NVOS21 / NVOS54
    ; [rsp+32..47] = NV2080_CTRL_FB_GET_INFO_PARAMS (16B)
    ; [rsp+48..55] = NV2080_CTRL_FB_INFO entry (8B)
    ; [rsp+56]     = minor
    ; [rsp+64]     = gpu_id
    ; [rsp+72]     = hRoot
    ; [rsp+80]     = hDev
    ; [rsp+88]     = hSubdev
    ; [rsp+96]     = fd_dev (-1)

    mov     r12d, edi                   ; target gpu_idx
    mov     qword [rsp + 96], -1
    mov     qword [rel g_gpu_vram_mib], 0

    ; Open /dev/nvidiactl
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_nvidiactl]
    mov     edx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .no_gpu
    mov     rbx, rax                    ; rbx = fd_ctl

    ; NV_ESC_CARD_INFO
    lea     rdi, [rel g_probe_cards]
    xor     eax, eax
    mov     rcx, CARDINFO_SIZE * 64
    rep     stosb
    mov     edi, ebx
    mov     rsi, IOCTL_NV_CARD_INFO
    lea     rdx, [rel g_probe_cards]
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .close_no_gpu

    ; Find valid entry #r12d
    lea     rsi, [rel g_probe_cards]
    xor     ecx, ecx
    xor     edx, edx
.scan:
    cmp     ecx, 64
    jae     .close_no_gpu
    cmp     byte [rsi + CARDINFO_VALID], 0
    je      .next_c
    cmp     edx, r12d
    je      .got_c
    inc     edx
.next_c:
    add     rsi, CARDINFO_SIZE
    inc     ecx
    jmp     .scan

.got_c:
    mov     eax, [rsi + CARDINFO_GPU_ID]
    mov     [rsp + 64], eax
    mov     eax, [rsi + CARDINFO_MINOR]
    mov     [rsp + 56], eax

    ; Populate GPU name & firmware from /proc/driver/nvidia/gpus
    mov     edi, eax
    call    inspect_gpu_procfs

    ; Open /dev/nvidia<minor> + REGISTER_FD
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel path_nvidia_pfx]
    mov     rdx, 32
    call    str_copy
    mov     eax, [rsp + 56]
    lea     rdi, [rel g_path_tmp + 11]
    cmp     eax, 10
    jb      .m1d
    xor     edx, edx
    mov     ecx, 10
    div     ecx
    add     al, '0'
    mov     [rdi], al
    inc     rdi
    mov     al, dl
.m1d:
    add     al, '0'
    mov     [rdi], al
    mov     byte [rdi + 1], 0

    mov     rdi, AT_FDCWD
    lea     rsi, [rel g_path_tmp]
    mov     edx, O_RDWR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    mov     [rsp + 96], rax
    mov     [rsp + 48], ebx
    mov     edi, eax
    mov     rsi, IOCTL_NV_REGISTER_FD
    lea     rdx, [rsp + 48]
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram

    ; RM_ALLOC(NV01_ROOT_CLIENT)
    mov     rdi, rsp
    xor     eax, eax
    mov     rcx, NVOS21_SIZE
    rep     stosb
    mov     dword [rsp + NVOS21_HCLASS], NV01_ROOT_CLIENT
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS21_STATUS], 0
    jne     .gpu_ok_unknown_vram
    mov     eax, [rsp + NVOS21_HNEW]
    mov     [rsp + 72], eax             ; hRoot

    ; NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2 -> deviceInstance
    lea     rdi, [rel g_probe_tmp]
    xor     eax, eax
    mov     rcx, CTRL_IDINFO_SIZE
    rep     stosb
    mov     eax, [rsp + 64]
    mov     [rel g_probe_tmp + CTRL_IDINFO_GPUID], eax
    mov     eax, [rsp + 72]
    mov     [rsp + NVOS54_HCLIENT], eax
    mov     [rsp + NVOS54_HOBJECT], eax
    mov     dword [rsp + NVOS54_CMD], NV0000_CTRL_CMD_GPU_GET_ID_INFO_V2
    mov     dword [rsp + NVOS54_FLAGS], 0
    lea     rax, [rel g_probe_tmp]
    mov     [rsp + NVOS54_PARAMS], rax
    mov     dword [rsp + NVOS54_PARAMSSIZE], CTRL_IDINFO_SIZE
    mov     dword [rsp + NVOS54_STATUS], 0
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS54_STATUS], 0
    jne     .gpu_ok_unknown_vram
    mov     r14d, [rel g_probe_tmp + CTRL_IDINFO_DEVINST]

    ; RM_ALLOC(NV01_DEVICE_0)
    lea     rdi, [rel g_probe_tmp]
    xor     eax, eax
    mov     rcx, NV0080_SIZE
    rep     stosb
    mov     [rel g_probe_tmp + NV0080_DEVICE_ID], r14d
    mov     eax, [rsp + 72]
    mov     [rel g_probe_tmp + NV0080_HCLIENT_SHARE], eax
    mov     [rsp + NVOS21_HROOT], eax
    mov     [rsp + NVOS21_HPARENT], eax
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], NV01_DEVICE_0
    lea     rax, [rel g_probe_tmp]
    mov     [rsp + NVOS21_PPARMS], rax
    mov     dword [rsp + NVOS21_PARMSSIZE], NV0080_SIZE
    mov     dword [rsp + NVOS21_STATUS], 0
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS21_STATUS], 0
    jne     .gpu_ok_unknown_vram
    mov     eax, [rsp + NVOS21_HNEW]
    mov     [rsp + 80], eax             ; hDev

    ; RM_ALLOC(NV20_SUBDEVICE_0)
    mov     dword [rel g_probe_tmp], 0
    mov     eax, [rsp + 72]
    mov     [rsp + NVOS21_HROOT], eax
    mov     eax, [rsp + 80]
    mov     [rsp + NVOS21_HPARENT], eax
    mov     dword [rsp + NVOS21_HNEW], 0
    mov     dword [rsp + NVOS21_HCLASS], NV20_SUBDEVICE_0
    lea     rax, [rel g_probe_tmp]
    mov     [rsp + NVOS21_PPARMS], rax
    mov     dword [rsp + NVOS21_PARMSSIZE], NV2080_SIZE
    mov     dword [rsp + NVOS21_STATUS], 0
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_ALLOC
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS21_STATUS], 0
    jne     .gpu_ok_unknown_vram
    mov     eax, [rsp + NVOS21_HNEW]
    mov     [rsp + 88], eax             ; hSubdev

    ; NV2080_CTRL_CMD_FB_GET_INFO (index = RAM_SIZE in KiB)
    mov     dword [rsp + 48], NV2080_CTRL_FB_INFO_RAM_SIZE
    mov     dword [rsp + 52], 0
    mov     dword [rsp + 32], 1         ; fbInfoListSize = 1
    mov     dword [rsp + 36], 0
    lea     rax, [rsp + 48]
    mov     [rsp + 40], rax             ; fbInfoList ptr

    mov     eax, [rsp + 72]
    mov     [rsp + NVOS54_HCLIENT], eax
    mov     eax, [rsp + 88]
    mov     [rsp + NVOS54_HOBJECT], eax
    mov     dword [rsp + NVOS54_CMD], NV2080_CTRL_CMD_FB_GET_INFO
    mov     dword [rsp + NVOS54_FLAGS], 0
    lea     rax, [rsp + 32]
    mov     [rsp + NVOS54_PARAMS], rax
    mov     dword [rsp + NVOS54_PARAMSSIZE], 16
    mov     dword [rsp + NVOS54_STATUS], 0
    mov     edi, ebx
    mov     rsi, IOCTL_NV_RM_CONTROL
    mov     rdx, rsp
    mov     eax, SYS_ioctl
    syscall
    test    rax, rax
    js      .gpu_ok_unknown_vram
    cmp     dword [rsp + NVOS54_STATUS], 0
    jne     .gpu_ok_unknown_vram

    mov     eax, [rsp + 52]             ; RAM size in KiB
    shr     eax, 10                     ; MiB!
    mov     [rel g_gpu_vram_mib], rax

.gpu_ok_unknown_vram:
    mov     rdi, [rsp + 96]
    test    rdi, rdi
    js      .close_ctl_ok
    call    sys_close
.close_ctl_ok:
    mov     rdi, rbx
    call    sys_close
    mov     rax, [rel g_gpu_vram_mib]
    jmp     .ret

.close_no_gpu:
    mov     rdi, rbx
    call    sys_close
.no_gpu:
    mov     rax, -1
.ret:
    add     rsp, 104
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; auto_cap_max_seq() - Safely caps cfg_max_seq for 12 GB RTX 3080 Ti / any VRAM
auto_cap_max_seq:
    push    rbx
    cmp     qword [rel cfg_max_seq_set], 0
    jne     .done                       ; honor explicit --max-seq
    mov     rdi, [rel cfg_model]
    call    check_asmbin_file
    test    rax, rax
    jz      .done

    mov     rbx, [rel g_gpu_vram_mib]
    test    rbx, rbx
    jnz     .have_vram
    mov     rbx, 12288                  ; conservative 12 GB assumption if unknown
.have_vram:
    ; Usable VRAM budget = (vram_mib - 1024) MiB (leaves 1 GiB headroom for GSP + fb + prefill)
    cmp     rbx, 2048
    jbe     .done
    sub     rbx, 1024
    shl     rbx, 20                     ; usable bytes

    ; Subtract weights_bytes = file_size - off_embed
    mov     rcx, rax
    sub     rcx, [rel g_hdr_buf + HDR_OFF_EMBED]
    cmp     rbx, rcx
    jbe     .cap_min
    sub     rbx, rcx                    ; bytes left for KV cache

    ; kv_per_tok = 2 * n_layers * n_kv_heads * head_dim * 4
    mov     eax, [rel g_hdr_buf + HDR_N_LAYERS]
    mov     ecx, [rel g_hdr_buf + HDR_N_KV_HEADS]
    imul    rax, rcx
    mov     ecx, [rel g_hdr_buf + HDR_HEAD_DIM]
    imul    rax, rcx
    shl     rax, 3                      ; * 8 (2 for K+V, 4 for f32)
    test    rax, rax
    jz      .done

    mov     rcx, rax
    mov     rax, rbx
    xor     edx, edx
    div     rcx                         ; rax = max_fit_seq
    cmp     rax, 512
    jae     .chk_cur
.cap_min:
    mov     eax, 512
.chk_cur:
    cmp     rax, [rel cfg_max_seq]
    jae     .done
    mov     [rel cfg_max_seq], rax
    call    log_ts
    lea     rdi, [rel msg_cap_seq]
    call    con_cstr
    mov     rdi, [rel cfg_max_seq]
    call    con_u64
    lea     rdi, [rel msg_cap_seq2]
    call    con_cstr
.done:
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Built-in Diagnostic & Appliance Commands
; ----------------------------------------------------------------------------

; cmd_do_dmesg()
cmd_do_dmesg:
    push    rbx
    lea     rdi, [rel msg_dmesg_hdr]
    call    con_cstr
    mov     edi, SYSLOG_ACTION_READ_ALL
    lea     rsi, [rel g_io_buf]
    mov     edx, 65535
    mov     eax, SYS_syslog
    syscall
    test    rax, rax
    jle     .done
    mov     rbx, rax
    ; Print tail (up to 8192 bytes) so serial/console stays crisp
    lea     rdi, [rel g_io_buf]
    cmp     rbx, 8192
    jbe     .wr
    add     rdi, rbx
    sub     rdi, 8192
    mov     rbx, 8192
.wr:
    mov     rsi, rbx
    call    con_write
    lea     rdi, [rel msg_nl]
    call    con_cstr
.done:
    pop     rbx
    ret

; cmd_do_lsmod()
cmd_do_lsmod:
    lea     rdi, [rel msg_lsmod_hdr]
    call    con_cstr
    lea     rdi, [rel path_modules]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 32768
    call    read_file_to_buf
    test    rax, rax
    jle     .done
    lea     rdi, [rel g_io_buf]
    mov     rsi, rax
    call    con_write
.done:
    ret

; cmd_do_meminfo()
cmd_do_meminfo:
    push    rbx
    lea     rdi, [rel msg_mem_hdr]
    call    con_cstr
    lea     rdi, [rel path_meminfo]
    lea     rsi, [rel g_io_buf]
    mov     rdx, 2048
    call    read_file_to_buf
    test    rax, rax
    jle     .done
    ; Print first 6 lines
    lea     rbx, [rel g_io_buf]
    xor     ecx, ecx
    xor     edx, edx
.ln_lp:
    cmp     rdx, rax
    jae     .wr
    cmp     byte [rbx + rdx], 10
    jne     .ln_next
    inc     ecx
    cmp     ecx, 6
    jae     .wr_inc
.ln_next:
    inc     rdx
    jmp     .ln_lp
.wr_inc:
    inc     rdx
.wr:
    mov     rdi, rbx
    mov     rsi, rdx
    call    con_write
.done:
    pop     rbx
    ret

; strip_nl_inplace(rdi = str)
strip_nl_inplace:
.lp:
    movzx   eax, byte [rdi]
    test    al, al
    jz      .ret
    cmp     al, 10
    je      .zero
    cmp     al, 13
    je      .zero
    inc     rdi
    jmp     .lp
.zero:
    mov     byte [rdi], 0
.ret:
    ret

; cmd_do_lspci() - Enumerates PCI devices from /sys/bus/pci/devices/
cmd_do_lspci:
    push    rbx
    push    rbp
    push    r12
    push    r13
    lea     rdi, [rel msg_lspci_hdr]
    call    con_cstr

    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_pci_dir]
    mov     edx, O_RDONLY_DIR_CLOEXEC
    xor     r10d, r10d
    mov     eax, SYS_openat
    syscall
    test    rax, rax
    js      .done
    mov     r12, rax

.dents_lp:
    mov     edi, r12d
    lea     rsi, [rel g_dents_buf]
    mov     edx, 8192
    mov     eax, SYS_getdents64
    syscall
    test    rax, rax
    jle     .close_dir
    mov     r13, rax
    xor     ebx, ebx
.ent_lp:
    cmp     rbx, r13
    jae     .dents_lp
    lea     rbp, [rel g_dents_buf + rbx]
    movzx   eax, word [rbp + DIRENT_RECLEN]
    add     rbx, rax
    lea     rsi, [rbp + DIRENT_NAME]
    cmp     byte [rsi], '.'
    je      .ent_lp

    ; Print BDF
    push    rsi
    mov     rdi, rsi
    call    con_cstr
    lea     rdi, [rel msg_sp2]
    call    con_cstr

    ; Build base path "/sys/bus/pci/devices/<bdf>" in g_path_tmp2
    lea     rdi, [rel g_path_tmp2]
    lea     rsi, [rel path_pci_dir]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp2]
    lea     rsi, [rel path_dev_slash + 4] ; "/"
    mov     rdx, 256
    call    str_cat
    pop     rsi
    lea     rdi, [rel g_path_tmp2]
    mov     rdx, 256
    call    str_cat

    ; Read vendor
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_path_tmp2]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel sub_vendor]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_read_small]
    mov     rdx, 32
    call    read_file_to_buf
    lea     rdi, [rel g_read_small]
    call    strip_nl_inplace
    lea     rdi, [rel g_read_small]
    call    con_cstr
    lea     rdi, [rel msg_colon]
    call    con_cstr

    ; Read device
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_path_tmp2]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel sub_device]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_read_small]
    mov     rdx, 32
    call    read_file_to_buf
    lea     rdi, [rel g_read_small]
    call    strip_nl_inplace
    ; Skip "0x" prefix if present for clean 0x10de:2204 look
    lea     rdi, [rel g_read_small]
    cmp     word [rdi], '0x'
    jne     .pr_dev
    add     rdi, 2
.pr_dev:
    call    con_cstr

    ; Read class
    lea     rdi, [rel msg_pci_class]
    call    con_cstr
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_path_tmp2]
    mov     rdx, 256
    call    str_copy
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel sub_class]
    mov     rdx, 256
    call    str_cat
    lea     rdi, [rel g_path_tmp]
    lea     rsi, [rel g_read_small]
    mov     rdx, 32
    call    read_file_to_buf
    lea     rdi, [rel g_read_small]
    call    strip_nl_inplace
    lea     rdi, [rel g_read_small]
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr
    jmp     .ent_lp

.close_dir:
    mov     rdi, r12
    call    sys_close
.done:
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; cmd_do_reboot(edi = reboot_cmd: RESTART or POWER_OFF)
cmd_do_reboot:
    push    rbx
    mov     ebx, edi
    ; Safety guard: NEVER reboot/poweroff host when running as non-PID-1!
    cmp     qword [rel g_is_pid1], 0
    jne     .real_reboot
    lea     rdi, [rel msg_not_pid1_reb]
    call    con_cstr
    xor     edi, edi
    call    sys_exit_group

.real_reboot:
    cmp     ebx, LINUX_REBOOT_CMD_POWER_OFF
    je      .msg_po
    lea     rdi, [rel msg_rebooting]
    call    con_cstr
    jmp     .do_sync
.msg_po:
    lea     rdi, [rel msg_powering_off]
    call    con_cstr
.do_sync:
    ; Unmount read-only /mnt cleanly if mounted
    lea     rdi, [rel path_mnt]
    xor     esi, esi
    mov     eax, SYS_umount2
    syscall
    mov     eax, SYS_sync
    syscall
    mov     rdi, 100
    call    sleep_ms
    mov     edi, LINUX_REBOOT_MAGIC1
    mov     esi, LINUX_REBOOT_MAGIC2
    mov     edx, ebx
    xor     r10d, r10d
    mov     eax, SYS_reboot
    syscall
    ; Never return from PID 1
.halt_lp:
    mov     rdi, 1000
    call    sleep_ms
    jmp     .halt_lp

; cmd_do_stats()
cmd_do_stats:
    push    rbx
    lea     rdi, [rel msg_stats_hdr]
    call    con_cstr

    ; GPU line
    lea     rdi, [rel msg_stats_gpu]
    call    con_cstr
    lea     rdi, [rel g_gpu_name_buf]
    call    con_cstr
    lea     rdi, [rel msg_gpu_vram]
    call    con_cstr
    mov     rdi, [rel g_gpu_vram_mib]
    call    con_u64
    lea     rdi, [rel msg_gpu_mib]
    call    con_cstr
    lea     rdi, [rel g_gpu_fw_buf]
    call    con_cstr
    lea     rdi, [rel msg_nl]
    call    con_cstr

    ; KV-cache line
    lea     rdi, [rel msg_stats_kv]
    call    con_cstr
    mov     rdi, [rel g_kv_pos]
    call    con_u64
    lea     rdi, [rel msg_you_p2]
    call    con_cstr
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_MAX_SEQ]
    call    con_u64
    lea     rdi, [rel msg_stats_turns]
    call    con_cstr
    mov     rdi, [rel g_turns]
    call    con_u64
    lea     rdi, [rel msg_stats_turns2]
    call    con_cstr
    cmp     qword [rel cfg_think], 0
    je      .st_th_off
    lea     rdi, [rel msg_on]
    jmp     .st_th_pr
.st_th_off:
    lea     rdi, [rel msg_off]
.st_th_pr:
    call    con_cstr

    ; Last prefill
    lea     rdi, [rel msg_stats_last_pp]
    call    con_cstr
    mov     rdi, [rel g_last_pref_tok]
    mov     rsi, [rel g_last_pref_ns]
    call    print_rate_line

    ; Last decode
    lea     rdi, [rel msg_stats_last_dec]
    call    con_cstr
    mov     rdi, [rel g_last_dec_tok]
    mov     rsi, [rel g_last_dec_ns]
    call    print_rate_line

    ; Total decode
    lea     rdi, [rel msg_stats_tot_dec]
    call    con_cstr
    mov     rdi, [rel g_total_dec_tok]
    mov     rsi, [rel g_total_dec_ns]
    call    print_rate_line

    lea     rdi, [rel msg_stats_bin]
    call    con_cstr
    pop     rbx
    ret

; print_rate_line(rdi = tokens, rsi = elapsed_ns) -> prints "N tok in X.XX ms (Y.YY tok/s)\n"
print_rate_line:
    push    rbx
    push    r12
    mov     rbx, rdi
    mov     r12, rsi
    mov     rdi, rbx
    call    con_u64
    lea     rdi, [rel msg_stats_in]
    call    con_cstr
    vcvtsi2sd xmm0, xmm0, r12
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    con_f64_2dp
    lea     rdi, [rel msg_stats_ms]
    call    con_cstr
    test    r12, r12
    jz      .zero_tps
    vcvtsi2sd xmm0, xmm0, rbx
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, r12
    vdivsd  xmm0, xmm0, xmm1
    jmp     .pr_tps
.zero_tps:
    vxorpd  xmm0, xmm0, xmm0
.pr_tps:
    call    con_f64_2dp
    lea     rdi, [rel msg_stats_tps]
    call    con_cstr
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Multi-Turn Incremental Qwen3 Tokenizer Builder
; tok_build_turn(rdi = user_text, rsi = out_toks, rdx = max_toks,
;                rcx = is_followup (kv_pos > 0), r8 = think_mode) -> rax = n_toks
; ----------------------------------------------------------------------------
tok_build_turn:
    push    rbx
    push    r12
    push    r13
    push    r14
    push    r15
    mov     r12, rdi                    ; user_text
    mov     r13, rsi                    ; out_toks
    mov     r14, rdx                    ; max_toks
    mov     r15, rcx                    ; is_followup
    mov     rbx, r8                     ; think_mode

    xor     ecx, ecx                    ; count = 0
    test    r15, r15
    jz      .first_turn
    ; Follow-up turn closes previous assistant turn first: <|im_end|> \n
    mov     dword [r13 + 0], TOK_IM_END
    mov     dword [r13 + 4], TOK_NL
    mov     ecx, 2
.first_turn:
    ; <|im_start|> user \n
    mov     dword [r13 + rcx*4 + 0], TOK_IM_START
    mov     dword [r13 + rcx*4 + 4], TOK_USER
    mov     dword [r13 + rcx*4 + 8], TOK_NL
    add     rcx, 3
    push    rcx                         ; save prefix token count

    mov     rdi, r12
    call    str_len
    mov     rsi, rax                    ; byte len
    pop     rcx
    push    rcx
    mov     rdi, r12
    lea     rdx, [r13 + rcx*4]
    mov     rax, r14
    sub     rax, rcx
    sub     rax, 16
    mov     rcx, rax
    call    tok_encode_bpe
    pop     rcx
    add     rcx, rax

    ; Suffix: <|im_end|> \n <|im_start|> assistant \n
    mov     dword [r13 + rcx*4 + 0],  TOK_IM_END
    mov     dword [r13 + rcx*4 + 4],  TOK_NL
    mov     dword [r13 + rcx*4 + 8],  TOK_IM_START
    mov     dword [r13 + rcx*4 + 12], TOK_ASSISTANT
    mov     dword [r13 + rcx*4 + 16], TOK_NL
    add     rcx, 5

    ; If think_mode == 0, append empty think block: <think>\n\n</think>\n\n
    test    rbx, rbx
    jnz     .done
    mov     dword [r13 + rcx*4 + 0],  TOK_THINK_START
    mov     dword [r13 + rcx*4 + 4],  TOK_NL2
    mov     dword [r13 + rcx*4 + 8],  TOK_THINK_END
    mov     dword [r13 + rcx*4 + 12], TOK_NL2
    add     rcx, 4

.done:
    mov     rax, rcx
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; GPU + Model Init Wrapper (called on boot & /retry)
; try_init_gpu_engine() -> eax = 1 on success, 0 on failure
; ----------------------------------------------------------------------------
try_init_gpu_engine:
    push    rbx
    push    r12
    push    r13

    mov     qword [rel g_gpu_ready], 0

    ; Ensure model exists
    cmp     qword [rel cfg_model], 0
    jne     .have_model_path
    call    discover_model
    test    rax, rax
    jz      .fail
.have_model_path:

    ; Probe GPU presence & exact VRAM (12 GB RTX 3080 Ti vs 24 GB RTX 3090)
    mov     edi, [rel cfg_gpu_idx]
    call    probe_gpu_vram
    test    rax, rax
    js      .no_gpu_found

    ; Auto-cap max_seq safely for detected VRAM
    call    auto_cap_max_seq

    ; Load model weights into GDDR6X VRAM + bake SM86 QMD graphs
    call    sys_clock_ns
    mov     r12, rax                    ; t0

    mov     rdi, [rel cfg_model]
    mov     rsi, [rel cfg_max_seq]
    mov     edx, [rel cfg_gpu_idx]
    call    gpu_model_init
    test    rax, rax
    jns     .init_ok

    neg     rax
    push    rax
    call    log_ts
    lea     rdi, [rel msg_load_err]
    call    con_cstr
    pop     rdi
    call    con_u64
    lea     rdi, [rel msg_rm_err]
    call    con_cstr
    lea     rax, [rel g_gpu]
    mov     edi, [rax + GPU_LAST_ERR]
    call    con_u64
    lea     rdi, [rel msg_nl]
    call    con_cstr
    jmp     .fail

.no_gpu_found:
    call    log_ts
    lea     rdi, [rel msg_no_gpu]
    call    con_cstr
    jmp     .fail

.init_ok:
    call    sys_clock_ns
    sub     rax, r12
    mov     r13, rax                    ; load_ns
    mov     qword [rel g_gpu_ready], 1
    mov     qword [rel g_kv_pos], 0
    mov     qword [rel g_turns], 0

    ; Print GPU details (Name, VRAM, GSP firmware, BAR1)
    call    log_ts
    lea     rdi, [rel msg_gpu_info]
    call    con_cstr
    mov     rdi, [rel cfg_gpu_idx]
    call    con_u64
    lea     rdi, [rel msg_gpu_colon]
    call    con_cstr
    lea     rdi, [rel g_gpu_name_buf]
    call    con_cstr
    lea     rdi, [rel msg_gpu_vram]
    call    con_cstr
    mov     rdi, [rel g_gpu_vram_mib]
    call    con_u64
    lea     rdi, [rel msg_gpu_mib]
    call    con_cstr
    lea     rdi, [rel g_gpu_fw_buf]
    call    con_cstr
    lea     rdi, [rel msg_gpu_bar1]
    call    con_cstr
    lea     rax, [rel g_gpu]
    mov     rdi, [rax + GPU_FB_SIZE]
    shr     rdi, 20
    call    con_u64
    lea     rdi, [rel msg_mib_nl]
    call    con_cstr

    ; Print QMD graph + load timing
    call    log_ts
    lea     rdi, [rel msg_load_ok]
    call    con_cstr
    lea     rax, [rel g_gmod]
    mov     edi, [rax + GMOD_NUM_QMDS_DEC]
    call    con_u64
    lea     rdi, [rel msg_load_qmds]
    call    con_cstr
    lea     rax, [rel g_gmod]
    mov     edi, [rax + GMOD_NUM_QMDS_BPL]
    call    con_u64
    lea     rdi, [rel msg_load_bpq]
    call    con_cstr
    vcvtsi2sd xmm0, xmm0, r13
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    con_f64_2dp
    lea     rdi, [rel msg_ms_end]
    call    con_cstr

    mov     eax, 1
    pop     r13
    pop     r12
    pop     rbx
    ret

.fail:
    xor     eax, eax
    pop     r13
    pop     r12
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Interactive Multi-Turn Chat Loop (Persistent KV-Cache!)
; ----------------------------------------------------------------------------
run_interactive_chat:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    cmp     qword [rel g_is_pid1], 0
    je      .show_cli_help
    call    log_ts
    lea     rdi, [rel msg_boot_ready]
    call    con_cstr
    call    sys_clock_ns
    sub     rax, [rel g_t_boot_0]
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    con_f64_2dp
    lea     rdi, [rel msg_ms_nl]
    call    con_cstr
    lea     rdi, [rel msg_chat_help]
    call    con_cstr
    jmp     .chat_lp

.show_cli_help:
    lea     rdi, [rel msg_cli_help]
    call    con_cstr

.chat_lp:
    ; Print "You [kv=X/Y]> "
    lea     rdi, [rel msg_you_p1]
    call    con_cstr
    mov     rdi, [rel g_kv_pos]
    call    con_u64
    lea     rdi, [rel msg_you_p2]
    call    con_cstr
    lea     rax, [rel g_ctx]
    mov     rdi, [rax + CTX_MAX_SEQ]
    call    con_u64
    lea     rdi, [rel msg_you_p3]
    call    con_cstr

    lea     rdi, [rel g_input_buf]
    mov     rsi, 4096
    call    con_read_line
    test    rax, rax
    js      .chat_eof
    jz      .chat_lp                    ; empty line -> reprompt

    ; Check slash commands
    cmp     byte [rel g_input_buf], '/'
    jne     .do_turn

    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_clear]
    call    str_eq
    test    eax, eax
    jz      .chk_c_stats
    mov     qword [rel g_kv_pos], 0
    mov     qword [rel g_turns], 0
    cmp     qword [rel g_is_pid1], 0
    je      .cl_msg
    lea     rdi, [rel ansi_clear]
    call    con_cstr
.cl_msg:
    lea     rdi, [rel msg_cleared]
    call    con_cstr
    jmp     .chat_lp

.chk_c_stats:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_stats]
    call    str_eq
    test    eax, eax
    jz      .chk_c_think
    call    cmd_do_stats
    jmp     .chat_lp

.chk_c_think:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_think]
    call    str_eq
    test    eax, eax
    jz      .chk_c_dmesg
    xor     qword [rel cfg_think], 1
    cmp     qword [rel cfg_think], 0
    je      .th_off_msg
    lea     rdi, [rel msg_think_on]
    jmp     .th_pr
.th_off_msg:
    lea     rdi, [rel msg_think_off]
.th_pr:
    call    con_cstr
    jmp     .chat_lp

.chk_c_dmesg:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_dmesg]
    call    str_eq
    test    eax, eax
    jz      .chk_c_lspci
    call    cmd_do_dmesg
    jmp     .chat_lp

.chk_c_lspci:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_lspci]
    call    str_eq
    test    eax, eax
    jz      .chk_c_lsmod
    call    cmd_do_lspci
    jmp     .chat_lp

.chk_c_lsmod:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_lsmod]
    call    str_eq
    test    eax, eax
    jz      .chk_c_mem
    call    cmd_do_lsmod
    jmp     .chat_lp

.chk_c_mem:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_mem]
    call    str_eq
    test    eax, eax
    jz      .chk_c_help
    call    cmd_do_meminfo
    jmp     .chat_lp

.chk_c_help:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_help]
    call    str_eq
    test    eax, eax
    jz      .chk_c_reboot
    cmp     qword [rel g_is_pid1], 0
    je      .h_cli
    lea     rdi, [rel msg_chat_help]
    jmp     .h_pr
.h_cli:
    lea     rdi, [rel msg_cli_help]
.h_pr:
    call    con_cstr
    jmp     .chat_lp

.chk_c_reboot:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_reboot]
    call    str_eq
    test    eax, eax
    jz      .chk_c_poweroff
    mov     edi, LINUX_REBOOT_CMD_RESTART
    call    cmd_do_reboot
    jmp     .chat_lp

.chk_c_poweroff:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_poweroff]
    call    str_eq
    test    eax, eax
    jz      .chk_c_quit
    mov     edi, LINUX_REBOOT_CMD_POWER_OFF
    call    cmd_do_reboot
    jmp     .chat_lp

.chk_c_quit:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_quit]
    call    str_eq
    test    eax, eax
    jnz     .do_quit
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_exit]
    call    str_eq
    test    eax, eax
    jz      .bad_cmd
.do_quit:
    cmp     qword [rel g_is_pid1], 0
    je      .chat_eof
    lea     rdi, [rel msg_no_exit_pid1]
    call    con_cstr
    jmp     .chat_lp

.bad_cmd:
    lea     rdi, [rel msg_unknown_cmd]
    call    con_cstr
    jmp     .chat_lp

; --- Execute Multi-Turn Inference with Persistent KV-Cache ---
.do_turn:
    lea     rbx, [rel g_ctx]
    lea     rdi, [rel g_input_buf]
    mov     rsi, [rbx + CTX_BUF_PROMPT]
    mov     rdx, MAX_PROMPT_TOKENS
    mov     rcx, [rel g_kv_pos]         ; is_followup = (kv_pos != 0)
    mov     r8,  [rel cfg_think]
    call    tok_build_turn
    mov     r12, rax                    ; r12 = n_new_tokens

    ; Check remaining KV-cache room
    mov     rax, [rel g_kv_pos]
    add     rax, r12
    add     rax, 16
    cmp     rax, [rbx + CTX_MAX_SEQ]
    jb      .kv_room_ok
    lea     rdi, [rel msg_ctx_full]
    call    con_cstr
    jmp     .chat_lp

.kv_room_ok:
    ; Incremental Batched Tensor Core Prefill from start_pos = g_kv_pos!
    call    sys_clock_ns
    mov     r14, rax                    ; t_pref_0

    mov     rdi, [rbx + CTX_BUF_PROMPT]
    mov     rsi, r12                    ; n_new_tokens (>= 12)
    mov     rdx, [rel g_kv_pos]         ; start_pos = persistent kv_pos!
    mov     ecx, 1                      ; compute_logits = 1
    call    gpu_prefill_batch
    mov     r15d, eax                   ; r15d = first generated token

    call    sys_clock_ns
    sub     rax, r14
    mov     [rel g_last_pref_tok], r12
    mov     [rel g_last_pref_ns], rax

    add     [rel g_kv_pos], r12
    mov     r13, [rel g_kv_pos]         ; r13 = live kv_pos

    ; Stream Assistant reply token-by-token
    lea     rdi, [rel msg_asst]
    call    con_cstr

    call    sys_clock_ns
    mov     r14, rax                    ; t_dec_0
    xor     ebp, ebp                    ; n_gen = 0
    xor     r12d, r12d                  ; hit_eos = 0

.dec_lp:
    cmp     rbp, [rel cfg_max_gen]
    jae     .dec_done
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .dec_done

    cmp     r15, [rbx + CTX_EOS_1]
    je      .hit_eos
    cmp     r15, [rbx + CTX_EOS_2]
    je      .hit_eos

    inc     rbp
    mov     edi, r15d
    call    con_write_tok

    cmp     rbp, [rel cfg_max_gen]
    jae     .dec_done
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .dec_done

    ; Single BAR0 doorbell -> 145 chained SM86 SASS kernels
    mov     edi, r15d
    mov     rsi, r13
    mov     edx, 1
    call    gpu_forward
    mov     r15d, eax
    inc     r13
    jmp     .dec_lp

.hit_eos:
    mov     r12d, 1

.dec_done:
    call    sys_clock_ns
    sub     rax, r14                    ; rax = dec_ns
    mov     r14, rax

    ; If we stopped due to max_gen cap (not EOS), feed the last emitted token into KV cache
    ; so Turn N+1 sees the complete assistant reply with zero missing token!
    test    r12d, r12d
    jnz     .kv_synced
    test    rbp, rbp
    jz      .kv_synced
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .kv_synced
    mov     edi, r15d
    mov     rsi, r13
    xor     edx, edx                    ; compute_logits = 0
    call    gpu_forward
    inc     r13
.kv_synced:
    mov     [rel g_kv_pos], r13
    inc     qword [rel g_turns]

    ; Record decode steps = max(0, n_gen - 1)
    mov     rax, rbp
    cmp     rax, 1
    jbe     .dec_z
    dec     rax
    jmp     .dec_save
.dec_z:
    xor     eax, eax
.dec_save:
    mov     [rel g_last_dec_tok], rax
    mov     [rel g_last_dec_ns], r14
    add     [rel g_total_dec_tok], rax
    add     [rel g_total_dec_ns], r14

    ; Print compact 1-line perf footer
    lea     rdi, [rel msg_footer_pp]
    call    con_cstr
    mov     rdi, [rel g_last_pref_tok]
    call    con_u64
    lea     rdi, [rel msg_footer_at]
    call    con_cstr
    mov     rax, [rel g_last_pref_ns]
    test    rax, rax
    jz      .pp_z
    vcvtsi2sd xmm0, xmm0, [rel g_last_pref_tok]
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    jmp     .pp_pr
.pp_z:
    vxorpd  xmm0, xmm0, xmm0
.pp_pr:
    call    con_f64_2dp

    lea     rdi, [rel msg_footer_dec]
    call    con_cstr
    mov     rdi, [rel g_last_dec_tok]
    call    con_u64
    lea     rdi, [rel msg_footer_at]
    call    con_cstr
    mov     rax, [rel g_last_dec_ns]
    test    rax, rax
    jz      .dc_z
    vcvtsi2sd xmm0, xmm0, [rel g_last_dec_tok]
    vmulsd  xmm0, xmm0, [rel d_1e9]
    vcvtsi2sd xmm1, xmm1, rax
    vdivsd  xmm0, xmm0, xmm1
    jmp     .dc_pr
.dc_z:
    vxorpd  xmm0, xmm0, xmm0
.dc_pr:
    call    con_f64_2dp

    lea     rdi, [rel msg_footer_kv]
    call    con_cstr
    mov     rdi, [rel g_kv_pos]
    call    con_u64
    lea     rdi, [rel msg_you_p2]
    call    con_cstr
    mov     rdi, [rbx + CTX_MAX_SEQ]
    call    con_u64
    lea     rdi, [rel msg_footer_end]
    call    con_cstr
    jmp     .chat_lp

.chat_eof:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ----------------------------------------------------------------------------
; Safe PID 1 Diagnostic Shell (when no GPU is present, e.g. QEMU+OVMF test)
; NEVER returns or exits PID 1!
; ----------------------------------------------------------------------------
run_diag_shell:
    call    cmd_do_lspci
    lea     rdi, [rel msg_diag_banner]
    call    con_cstr
    call    log_ts
    lea     rdi, [rel msg_boot_ready]
    call    con_cstr
    call    sys_clock_ns
    sub     rax, [rel g_t_boot_0]
    vcvtsi2sd xmm0, xmm0, rax
    vdivsd  xmm0, xmm0, [rel d_1e6]
    call    con_f64_2dp
    lea     rdi, [rel msg_ms_nl]
    call    con_cstr

.diag_lp:
    lea     rdi, [rel msg_diag_prompt]
    call    con_cstr
    lea     rdi, [rel g_input_buf]
    mov     rsi, 4096
    call    con_read_line
    test    rax, rax
    jle     .diag_lp

    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_dmesg]
    call    str_eq
    test    eax, eax
    jz      .d_lspci
    call    cmd_do_dmesg
    jmp     .diag_lp

.d_lspci:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_lspci]
    call    str_eq
    test    eax, eax
    jz      .d_lsmod
    call    cmd_do_lspci
    jmp     .diag_lp

.d_lsmod:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_lsmod]
    call    str_eq
    test    eax, eax
    jz      .d_mem
    call    cmd_do_lsmod
    jmp     .diag_lp

.d_mem:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_mem]
    call    str_eq
    test    eax, eax
    jz      .d_retry
    call    cmd_do_meminfo
    jmp     .diag_lp

.d_retry:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_retry]
    call    str_eq
    test    eax, eax
    jz      .d_help
    call    try_init_gpu_engine
    test    eax, eax
    jz      .diag_lp
    call    run_interactive_chat
    jmp     .diag_lp

.d_help:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_help]
    call    str_eq
    test    eax, eax
    jz      .d_reboot
    lea     rdi, [rel msg_diag_banner]
    call    con_cstr
    jmp     .diag_lp

.d_reboot:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_reboot]
    call    str_eq
    test    eax, eax
    jz      .d_poweroff
    mov     edi, LINUX_REBOOT_CMD_RESTART
    call    cmd_do_reboot
    jmp     .diag_lp

.d_poweroff:
    lea     rdi, [rel g_input_buf]
    lea     rsi, [rel cmd_poweroff]
    call    str_eq
    test    eax, eax
    jz      .d_unknown
    mov     edi, LINUX_REBOOT_CMD_POWER_OFF
    call    cmd_do_reboot
    jmp     .diag_lp

.d_unknown:
    lea     rdi, [rel msg_unknown_cmd]
    call    con_cstr
    jmp     .diag_lp

; ----------------------------------------------------------------------------
; One-Shot Benchmark / Prompt Mode (for CLI -p / --bench-pp verification)
; ----------------------------------------------------------------------------
run_oneshot_mode:
    push    rbx
    push    rbp
    push    r12
    push    r13
    push    r14
    push    r15

    lea     rbx, [rel g_ctx]
    mov     r12, [rel cfg_bench_pp]
    test    r12, r12
    jz      .os_tok
    cmp     r12, [rbx + CTX_MAX_SEQ]
    jbe     .os_bp_ok
    mov     r12, [rbx + CTX_MAX_SEQ]
.os_bp_ok:
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     ecx, ecx
.os_bp_lp:
    cmp     rcx, r12
    jae     .os_ready
    lea     eax, [ecx + 100]
    and     eax, 0x3fff
    mov     [rbp + rcx*4], eax
    inc     rcx
    jmp     .os_bp_lp

.os_tok:
    mov     rdi, [rel cfg_prompt]
    mov     rsi, [rbx + CTX_BUF_PROMPT]
    mov     rdx, MAX_PROMPT_TOKENS
    mov     rcx, [rel cfg_raw]
    mov     r8,  [rel cfg_think]
    call    tok_build_chat_prompt
    mov     r12, rax

.os_ready:
    test    r12, r12
    jz      .os_done

    lea     rdi, [rel msg_prompt_tok]
    call    con_cstr
    mov     rdi, r12
    call    con_u64
    lea     rdi, [rel msg_sep]
    call    con_cstr

    call    sys_clock_ns
    mov     r14, rax
    xor     r13d, r13d
    mov     rbp, [rbx + CTX_BUF_PROMPT]
    xor     r15d, r15d

    cmp     qword [rel cfg_pp_serial], 0
    jne     .os_pref_ser
    cmp     r12, 2
    jb      .os_pref_ser

    mov     rdi, rbp
    mov     rsi, r12
    xor     edx, edx
    mov     ecx, 1
    cmp     qword [rel cfg_max_gen], 0
    jne     .os_do_bp
    xor     ecx, ecx
.os_do_bp:
    call    gpu_prefill_batch
    mov     r15d, eax
    mov     r13, r12
    jmp     .os_pref_done

.os_pref_ser:
    cmp     r13, r12
    jae     .os_pref_done
    mov     edi, [rbp + r13*4]
    mov     rsi, r13
    xor     edx, edx
    lea     rax, [r13 + 1]
    cmp     rax, r12
    jne     .os_pf_call
    cmp     qword [rel cfg_max_gen], 0
    je      .os_pf_call
    mov     edx, 1
.os_pf_call:
    call    gpu_forward
    mov     r15d, eax
    inc     r13
    jmp     .os_pref_ser

.os_pref_done:
    call    sys_clock_ns
    sub     rax, r14
    push    rax                         ; [rsp] = pref_ns

    call    sys_clock_ns
    mov     r14, rax
    xor     ebp, ebp
.os_dec_lp:
    cmp     rbp, [rel cfg_max_gen]
    jae     .os_dec_done
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .os_dec_done
    cmp     r15, [rbx + CTX_EOS_1]
    je      .os_dec_done
    cmp     r15, [rbx + CTX_EOS_2]
    je      .os_dec_done

    mov     rax, [rbx + CTX_BUF_GEN]
    mov     [rax + rbp*4], r15d
    inc     rbp
    mov     edi, r15d
    call    con_write_tok

    cmp     rbp, [rel cfg_max_gen]
    jae     .os_dec_done
    cmp     r13, [rbx + CTX_MAX_SEQ]
    jae     .os_dec_done

    mov     edi, r15d
    mov     rsi, r13
    mov     edx, 1
    call    gpu_forward
    mov     r15d, eax
    inc     r13
    jmp     .os_dec_lp

.os_dec_done:
    call    sys_clock_ns
    sub     rax, r14
    pop     r14                         ; pref_ns
    push    rax                         ; dec_ns

    cmp     qword [rel cfg_print_toks], 0
    je      .os_stats
    lea     rdi, [rel msg_nl]
    call    con_cstr
    lea     rdi, [rel msg_tok_hdr]
    call    con_cstr
    xor     r13d, r13d
.os_pt_lp:
    cmp     r13, rbp
    jae     .os_pt_done
    mov     rax, [rbx + CTX_BUF_GEN]
    mov     edi, [rax + r13*4]
    call    con_u64
    lea     rdi, [rel msg_sp]
    call    con_cstr
    inc     r13
    jmp     .os_pt_lp
.os_pt_done:
    lea     rdi, [rel msg_nl]
    call    con_cstr

.os_stats:
    pop     r15                         ; dec_ns
    lea     rdi, [rel msg_os_stats1]
    call    con_cstr
    mov     rdi, r12
    mov     rsi, r14
    call    print_rate_line

    mov     rax, rbp
    cmp     rax, 1
    jbe     .os_dz
    dec     rax
    jmp     .os_dpr
.os_dz:
    xor     eax, eax
.os_dpr:
    push    rax
    lea     rdi, [rel msg_os_dec_hdr]
    call    con_cstr
    pop     rdi
    mov     rsi, r15
    call    print_rate_line

.os_done:
    pop     r15
    pop     r14
    pop     r13
    pop     r12
    pop     rbp
    pop     rbx
    ret

; ============================================================================
; Program Entry Point (_start)
; ============================================================================
_start:
    mov     r12, [rsp]                  ; argc
    lea     r13, [rsp + 8]              ; argv
    and     rsp, -16                    ; strict 16-byte stack alignment

    ; Initialize runtime globals
    mov     qword [rel g_serial_fd], -1
    mov     qword [rel cfg_model], 0
    mov     qword [rel cfg_prompt], 0
    mov     qword [rel cfg_max_gen], 512
    mov     qword [rel cfg_gpu_idx], 0
    mov     qword [rel cfg_max_seq], 4096
    mov     qword [rel cfg_max_seq_set], 0
    mov     qword [rel cfg_raw], 0
    mov     qword [rel cfg_think], 0
    mov     qword [rel cfg_print_toks], 0
    mov     qword [rel cfg_pp_serial], 0
    mov     qword [rel cfg_bench_pp], 0
    mov     qword [rel cfg_fbdev_kms], 0

    call    sys_clock_ns
    mov     [rel g_t_boot_0], rax

    ; Detect PID 1 vs standalone Linux CLI
    mov     eax, SYS_getpid
    syscall
    cmp     rax, 1
    sete    al
    movzx   eax, al
    mov     [rel g_is_pid1], rax

    ; Parse CLI arguments (when argc > 1)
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
    mov     qword [rel cfg_max_seq_set], 1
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
    cmp     qword [rel g_is_pid1], 0
    jne     .args_done
    lea     rdi, [rel msg_usage]
    call    con_cstr
    mov     edi, 1
    call    sys_exit_group

.args_done:
    cmp     qword [rel g_is_pid1], 0
    je      .standalone_entry

    ; ========================================================================
    ; PID 1 ZERO-USERSPACE LINUX BOOT SEQUENCE
    ; ========================================================================
    xor     edi, edi
    mov     eax, SYS_umask
    syscall

    ; 1. Mount /dev, /proc, /sys and prepare /mnt
    lea     rdi, [rel path_dev]
    lea     rsi, [rel fs_devtmpfs]
    call    mount_vfs
    lea     rdi, [rel path_proc]
    lea     rsi, [rel fs_proc]
    call    mount_vfs
    lea     rdi, [rel path_sys]
    lea     rsi, [rel fs_sysfs]
    call    mount_vfs
    mov     rdi, AT_FDCWD
    lea     rsi, [rel path_mnt]
    mov     edx, MODE_DIR_0755
    mov     eax, SYS_mkdirat
    syscall

    ; 2. Open & configure console (monitor + USB keyboard + optional serial mirror)
    call    setup_console
    call    parse_proc_cmdline

    ; 3. Clear screen and print PID 1 banner + kernel release
    lea     rdi, [rel ansi_clear]
    call    con_cstr
    lea     rdi, [rel msg_banner_pid1]
    call    con_cstr

    lea     rdi, [rel g_utsname]
    mov     eax, SYS_uname
    syscall
    call    log_ts
    lea     rdi, [rel msg_kernel]
    call    con_cstr
    lea     rdi, [rel g_utsname + UTSNAME_RELEASE]
    call    con_cstr
    lea     rdi, [rel msg_pid1_mode]
    call    con_cstr

    call    log_ts
    lea     rdi, [rel msg_vfs_ok]
    call    con_cstr

    cmp     qword [rel g_serial_fd], 0
    jl      .log_disp_mode
    call    log_ts
    lea     rdi, [rel msg_serial_ok]
    call    con_cstr

.log_disp_mode:
    call    log_ts
    cmp     qword [rel cfg_fbdev_kms], 0
    jne     .log_kms
    lea     rdi, [rel msg_disp_efifb]
    jmp     .pr_disp
.log_kms:
    lea     rdi, [rel msg_disp_kms]
.pr_disp:
    call    con_cstr

    ; 4. Load kernel modules in dependency order via SYS_finit_module
    call    load_all_kmods

    ; 5. Create / verify NVIDIA device nodes
    call    setup_nvidia_devnodes

    ; 6. Auto-discover model.asmbin + initialize GPU engine
    call    try_init_gpu_engine
    test    eax, eax
    jz      .pid1_diag

    call    run_interactive_chat
    ; If interactive chat ever returned in PID 1, drop to safe diag shell
.pid1_diag:
    call    run_diag_shell
    jmp     .pid1_diag

    ; ========================================================================
    ; STANDALONE LINUX CLI ENTRY (for rig GPU 3 testing & benchmarks)
    ; ========================================================================
.standalone_entry:
    cmp     qword [rel cfg_model], 0
    je      .show_usage

    lea     rdi, [rel msg_banner_cli]
    call    con_cstr

    call    try_init_gpu_engine
    test    eax, eax
    jz      .cli_fail

    ; One-shot mode if -p or --bench-pp specified, else interactive multi-turn chat!
    cmp     qword [rel cfg_prompt], 0
    jne     .do_oneshot
    cmp     qword [rel cfg_bench_pp], 0
    jne     .do_oneshot

    call    run_interactive_chat
    xor     edi, edi
    call    sys_exit_group

.do_oneshot:
    call    run_oneshot_mode
    xor     edi, edi
    call    sys_exit_group

.cli_fail:
    mov     edi, 1
    call    sys_exit_group
