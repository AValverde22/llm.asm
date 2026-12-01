# 09 - Bootable Zero-Userspace GPU ISO (Pure x86-64 NASM PID 1 + SM86 SASS)

A bootable hybrid UEFI + USB ISO that turns a bare PC with an NVIDIA Ampere GA102 GPU (**RTX 3080 Ti 12 GB** or **RTX 3090 24 GB**) into an instant-boot fullscreen LLM chat appliance running directly on the attached monitor and USB keyboard, without touching the installed OS on disk.

- **Zero general-purpose userspace:** No Ubuntu, no `systemd`, no `bash`, no `busybox`, no `udev`, no `modprobe`, no `libc`, no `libcuda.so`.
- **Single static pure-NASM ELF as Linux `PID 1` (`/init`):** `100,304` bytes (`98 KB`) assembled strictly with `nasm` + `ld -static -nostdlib`.
- **Direct Ampere SM86 SASS inference:** Links the hand-assembled SM86 machine code (`58,112` bytes, `nvdisasm -b SM86` 0 errors) and raw NVRM/UVM/GPFIFO driver from `07-gpu-sass/`.
- **Persistent multi-turn KV-cache:** Incremental batched Tensor Core prefill from `start_pos = kv_pos` with up to `4096+` context tokens, auto-capped for 12 GB or 24 GB VRAM.

---

## Architecture

### 1. Zero-Userspace Initramfs Layout (`initramfs.cpio.zst`, `99.4 MiB`)

```text
/init                                          # 100,304 B static NASM ELF (ONLY executable in userspace)
/dev/  /proc/  /sys/  /mnt/                    # Empty mountpoints populated by PID 1
/modules/base.list                             # Topologically sorted module manifest (resolved by modinfo)
/modules/fbdev.list                            # Optional KMS fbdev manifest (loaded only with asmllm.fbdev=1)
/modules/*.ko                                  # USB xHCI/HID, AHCI/USB-storage/ISO9660, drm, nvidia, nvidia-uvm
/lib/firmware/nvidia/<ver>/gsp_ga10x.bin       # Matched signed GA10x GSP firmware
```

`build_iso.sh` audits the initramfs before packing and aborts if any shared library (`*.so*`) or any executable other than `/init` is present.

### 2. Model Storage Strategy (0.6B Today, 4B/8B Ready)

By default, `model.asmbin` is placed on the **ISO9660 Level-3 root (`/model.asmbin`)** rather than inside `initramfs.cpio.zst` (pass `--embed-model` to embed inside initramfs instead):

- **Fast UEFI load:** GRUB only reads `vmlinuz` (`11.7 MiB`) + `initramfs.cpio.zst` (`99.4 MiB`) through UEFI firmware Disk I/O (~111 MiB total), avoiding slow firmware reads and UEFI memory exhaustion.
- **Supports 4B/8B models (> 4 GiB):** ISO9660 Level-3 has no 4 GiB file size limit (unlike FAT32).
- **Read-only discovery:** After loading `xhci-pci.ko`, `usb-storage.ko`, `uas.ko`, `ahci.ko`, and `isofs.ko` via `SYS_finit_module`, `PID 1` checks `/model.asmbin` first and otherwise probes `/dev/sr*` and `/proc/partitions` strictly with `MS_RDONLY`, validating the `ASML` v2 header magic before keeping `/mnt` mounted read-only. Non-matching partitions are unmounted immediately; local Windows disks are never written to.

### 3. Primary Monitor Display Preservation (RTX 3080 Ti / 3090)

Two GRUB boot entries ensure the monitor connected directly to the RTX 3080 Ti stays visible and sharp:

1. **Default (`Preserved UEFI efifb`):** Uses GRUB `set gfxmode=auto` + `set gfxpayload=keep` and kernel flags `fbcon=nodefer fbcon=font:TER16x32` while loading ONLY `drm.ko`, `nvidia.ko`, and `nvidia-uvm.ko` (omitting `nvidia-modeset.ko` and `nvidia-drm.ko`). Verified in NVIDIA Open Kernel Modules `610.43.02` (`nvidia/nv.c:nv_get_screen_info`): `nvidia.ko` reads Linux `screen_info` (including 64-bit ReBAR `ext_lfb_base`), preserves the UEFI GOP framebuffer mapping at BAR1 offset 0, and never calls `drm_aperture_remove_conflicting_pci_framebuffers`. Zero modeset, zero blanking, and large Terminus 16x32 typography on 1080p/1440p/4K displays.
2. **Alternate (`NVIDIA KMS fbdev`, `asmllm.fbdev=1`):** If a specific AIB VBIOS or DisplayPort/HDMI link disrupts `efifb` during GSP bring-up, selecting GRUB Entry 2 tells `PID 1` to also load `drm_kms_helper.ko`, `nvidia-modeset.ko`, and `nvidia-drm.ko` with `modeset=1 fbdev=1`, handing console scanout to NVIDIA's atomic KMS `drm_fbdev_generic_setup` framebuffer.

### 4. Dual-Mode Binary (`PID 1` vs Standalone Linux)

`pid1_gpu_os.asm` checks `SYS_getpid`:

- **`PID == 1`:** Executes the full Linux boot sequence (`umask(0)`, `mount` devtmpfs/proc/sysfs, `setsid`, `/dev/console` + optional non-blocking `/dev/ttyS0` mirror via `SYS_poll`, canonical termios with `ECHOE` backspace support and `ISIG` cleared, `SYS_finit_module`, `SYS_mknodat` with dynamic `/proc/devices` lookup for `nvidia-uvm`, read-only model discovery, NVRM VRAM probing, and interactive chat). Never exits `PID 1`: if no NVIDIA GPU is present, prints PCI diagnostics and enters a safe `diag>` shell (`/dmesg`, `/lspci`, `/lsmod`, `/mem`, `/retry`, `/reboot`, `/poweroff`).
- **`PID != 1`:** Runs directly on a normal Linux host (`--gpu N -m <model>`) for multi-turn chat or single-shot benchmarks (`-p`, `--bench-pp`). `/reboot` and `/poweroff` are guarded against running when `PID != 1`.

### 5. Interactive Appliance Commands

| Command | Action |
|---|---|
| `/clear` | Reset KV-cache (`kv_pos = 0`) and clear console |
| `/stats` | Show GPU model, VRAM MiB, GSP version, `kv_pos / max_seq`, prefill and decode tok/s |
| `/think` | Toggle Qwen3 thinking mode (`ON` / `OFF`) |
| `/dmesg` | Print tail of kernel ring buffer (`SYS_syslog`) |
| `/lspci` | Enumerate PCIe devices from `/sys/bus/pci/devices/` |
| `/lsmod` | Print loaded kernel modules from `/proc/modules` |
| `/mem` | Print summary from `/proc/meminfo` |
| `/reboot` | Unmount `/mnt`, `sync()`, clean hardware restart (`LINUX_REBOOT_CMD_RESTART`) |
| `/poweroff` | Unmount `/mnt`, `sync()`, clean ACPI power off (`LINUX_REBOOT_CMD_POWER_OFF`) |

---

## Build From Source

Requires `nasm`, GNU `ld`, `modinfo`, `cpio`, `zstd`, `grub-mkstandalone`, `mkfs.vfat`, `mtools` (`mmd`, `mcopy`), `xorriso`, and matched Linux kernel + NVIDIA kernel modules + GSP firmware on the build host.

```bash
cd 09-gpu-boot-iso

# 1. Assemble 98 KB pure-NASM static binary and verify static ELF + SM86 SASS
make
make verify-static
make verify-sass

# 2. Build hybrid UEFI + USB bootable ISO (auto-resolves kernel & NVIDIA versions)
./build_iso.sh \
  --binary ./build/asm-llm-gpu-os \
  --model /mnt/ssd/models/qwen3-0.6b/asm-q8_0/qwen3-0.6b-q8_0-fp16s.asmbin \
  --output /mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-qwen3-0.6b.iso
```

---

## Verified Test Results

All tests were executed on Linux `5.15.0-185-generic` with NVIDIA Open Kernel Modules `610.43.02` and `qwen3-0.6b-q8_0-fp16s.asmbin` (`643,469,504` bytes).

### Artifact Measurements

| Artifact | Value |
|---|---|
| Static PID 1 binary (`asm-llm-gpu-os`) | `100,304` bytes (`98 KB`), `ldd` -> `not a dynamic executable` |
| SM86 SASS kernel payload | `58,112` bytes, `nvdisasm -b SM86` -> `0` errors |
| Compressed initramfs (`initramfs.cpio.zst`) | `104,191,160` bytes (`99.4 MiB`), `0` `.so` files, `1` executable (`/init`) |
| Hybrid UEFI ISO (`asm-llm-gpu-qwen3-0.6b.iso`) | `777,885,696` bytes (`741.8 MiB`) |
| ISO GPT Layout | Part 1: `729.5 MiB` ISO9660 (`0700`); Part 2: `12.0 MiB` EFI System Partition (`EF00`) + El Torito UEFI |

### Live GPU Silicon Verification (RTX 3090, `--gpu 3`, `24,576 MiB` VRAM)

| Benchmark / Check | Result |
|---|---|
| Model upload + QMD graph bake (`145` decode, `258` prefill QMDs) | `340.47 ms` |
| `tg64` decode (`-n 64`, 63 decode steps) | **`760.01 tok/s`** (`82.89 ms`) |
| `tg512` decode (`-n 512`, 511 decode steps) | **`651.19 tok/s`** (`784.72 ms`) |
| `pp512` batched Tensor Core prefill (`--bench-pp 512 -n 0`) | **`38,166.80 tok/s`** (`13.41 ms`) |
| 3-turn persistent KV-cache (`--max-seq 4096`) | Turn 1 (`kv 0->60`, `739.16 tok/s`) -> Turn 2 (`kv 60->111`, `699.08 tok/s`, recalled Turn 1 codename) -> Turn 3 (`kv 111->185`, `679.38 tok/s`, recalled name + codename; `700.55 tok/s` avg) |
| `/clear` + `/think` verification | `/clear` reset `kv_pos=0` (confirmed model no longer recalled Turn 1 fact); `/think` toggled `<think>` block live |

### QEMU + OVMF UEFI End-to-End Boot Verification (Emulated VGA + Serial, No VFIO)

| Boot Path | Wall Time to Prompt | `/init` Time | Model Discovery | Shutdown Test |
|---|---|---|---|---|
| Optical UEFI CD-ROM (`-cdrom <iso>`) | `10.04 s` | `1,383.90 ms` | `/mnt/model.asmbin` via `/dev/sr0` (`613 MiB`) | `/lsmod`, `/mem`, `/poweroff` -> `rc=0` |
| xHCI USB 3.0 Raw Stick + USB Keyboard (`-device qemu-xhci -device usb-storage -device usb-kbd`) | `10.40 s` | `2,922.48 ms` | `/mnt/model.asmbin` via `/dev/sda` (`613 MiB`) | `/lspci`, `/reboot` -> `rc=0` |

Example QEMU + OVMF optical boot command:

```bash
cp /usr/share/OVMF/OVMF_VARS_4M.fd ./ovmf_vars.fd
qemu-system-x86_64 \
  -machine q35,accel=kvm -cpu host -m 2G -smp 2 \
  -drive if=pflash,unit=0,format=raw,readonly=on,file=/usr/share/OVMF/OVMF_CODE_4M.fd \
  -drive if=pflash,unit=1,format=raw,file=./ovmf_vars.fd \
  -cdrom /mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-qwen3-0.6b.iso \
  -boot order=d -vga std -display none -serial stdio -monitor none -no-reboot
```

---

## Flashing and Booting on a Windows PC with RTX 3080 Ti (Live Demo Checklist)

1. **Copy the ISO to Windows:**
   Download `/mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-qwen3-0.6b.iso` (`742 MiB`) from the rig to your Windows PC.
2. **Flash a USB 3.0 flash drive (>= 2 GB, >= 8 GB recommended):**
   - **Recommended (balenaEtcher):** Select `asm-llm-gpu-qwen3-0.6b.iso`, select the USB drive, click **Flash**.
   - **Alternative (Rufus):** Select the ISO and click **START**. Either **Write in DD Image mode** (recommended) or **ISO Image mode** works (`BOOTX64.EFI` is present in both the GPT ESP partition and the ISO tree).
   - **macOS / Linux:** `sudo dd if=asm-llm-gpu-qwen3-0.6b.iso of=/dev/sdX bs=4M status=progress oflag=sync`.
3. **Disable Secure Boot in UEFI BIOS (one-time for demo):**
   - Reboot into motherboard BIOS (`Del` or `F2`), set **Secure Boot = Disabled** (the bundled kernel and DKMS `nvidia.ko` are unsigned for Microsoft Secure Boot keys).
   - Ensure **Above 4G Decoding** is enabled (Resizable BAR can be enabled or disabled; both paths work automatically).
4. **Boot from USB without touching Windows:**
   - Plug the USB stick into a USB 3.0 port and plug a wired USB keyboard into the PC.
   - Power on and open the one-time **UEFI Boot Menu** (`F8` ASUS, `F11` MSI/ASRock, `F12` Gigabyte).
   - Select **UEFI: <Your USB Drive>**.
5. **Run the live demo:**
   - GRUB auto-boots Entry 1 (`Monitor + USB Keyboard`) after 2 seconds (or press `Enter` immediately).
   - If your specific monitor/DisplayPort ever blanks during GPU init, reboot and select GRUB Entry 2 (`NVIDIA KMS fbdev Console`).
   - Within ~10-15 seconds, the fullscreen black console displays the `asm-llm GPU OS` banner, detected `NVIDIA GeForce RTX 3080 Ti` (`12288 MiB` VRAM), and `You [kv=0/4096]> `.
   - Chat interactively across multiple turns, run `/stats` to show live tok/s and KV-cache depth, `/think` to toggle reasoning, `/clear` to reset context.
6. **Return cleanly to Windows:**
   - Type `/reboot`, unplug the USB stick during POST, and Windows boots untouched.
