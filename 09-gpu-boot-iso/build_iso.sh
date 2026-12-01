#!/usr/bin/env bash
# ============================================================================
# build_iso.sh - Reproducible Hybrid UEFI + USB Bootable ISO Builder
#                for asm-llm GPU OS (Zero-Userspace Pure NASM PID 1)
#
# Resolves exact kernel module dependencies via modinfo (zero hardcoded kernel
# or driver versions), bundles matched NVIDIA GSP firmware, verifies zero
# libc/shell/CUDA userspace in initramfs, and outputs a hybrid UEFI ISO
# flashable via Rufus, balenaEtcher, dd, or bootable directly in QEMU+OVMF.
# ============================================================================

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
KVER="$(uname -r)"
KERNEL_PATH=""
BINARY_PATH="${SCRIPT_DIR}/build/asm-llm-gpu-os"
MODEL_PATH=""
OUT_ISO="${SCRIPT_DIR}/out/asm-llm-gpu-os.iso"
STAGING_DIR="${SCRIPT_DIR}/staging"
EMBED_MODEL=0
INCLUDE_FBDEV_MODS=1
KEEP_STAGING=0

usage() {
    cat <<EOF
Usage: $0 [options]
  --model <path>        Path to .asmbin v2 model file (recommended)
  --output <path.iso>   Output hybrid UEFI ISO path (default: ${OUT_ISO})
  --binary <path>       Static pure-NASM PID 1 ELF (default: ${BINARY_PATH})
  --kernel <path>       Linux kernel bzImage (default: /boot/vmlinuz-\${KVER})
  --kver <version>      Target kernel version for modinfo (default: ${KVER})
  --staging <dir>       Working staging directory (default: ${STAGING_DIR})
  --embed-model         Embed model.asmbin inside initramfs instead of ISO root
  --no-fbdev-mods       Skip optional nvidia-modeset/nvidia-drm KMS fbdev modules
  --keep-staging        Preserve staging directory after build
  -h, --help            Show this help
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model)          MODEL_PATH="$2"; shift 2 ;;
        --output)         OUT_ISO="$2"; shift 2 ;;
        --binary)         BINARY_PATH="$2"; shift 2 ;;
        --kernel)         KERNEL_PATH="$2"; shift 2 ;;
        --kver)           KVER="$2"; shift 2 ;;
        --staging)        STAGING_DIR="$2"; shift 2 ;;
        --embed-model)    EMBED_MODEL=1; shift ;;
        --no-fbdev-mods)  INCLUDE_FBDEV_MODS=0; shift ;;
        --keep-staging)   KEEP_STAGING=1; shift ;;
        -h|--help)        usage; exit 0 ;;
        *)                echo "[ERROR] Unknown argument: $1" >&2; usage; exit 1 ;;
    esac
done

if [[ -z "${KERNEL_PATH}" ]]; then
    KERNEL_PATH="/boot/vmlinuz-${KVER}"
fi

# Check required host tools
for tool in modinfo cpio xorriso grub-mkstandalone mkfs.vfat mmd mcopy readelf stat; do
    if ! command -v "${tool}" >/dev/null 2>&1; then
        echo "[ERROR] Required tool not found: ${tool}" >&2
        exit 1
    fi
done

if [[ ! -f "${BINARY_PATH}" ]]; then
    echo "[ERROR] Static NASM binary not found: ${BINARY_PATH}" >&2
    echo "        Run 'make' in ${SCRIPT_DIR} first." >&2
    exit 1
fi

# Verify pure static ELF (zero dynamic linker, zero libc, zero libcuda)
if readelf -l "${BINARY_PATH}" | grep -q "INTERP"; then
    echo "[ERROR] ${BINARY_PATH} is NOT a static ELF (PT_INTERP present)!" >&2
    exit 1
fi

if [[ -n "${MODEL_PATH}" ]]; then
    if [[ ! -f "${MODEL_PATH}" ]]; then
        echo "[ERROR] Model file not found: ${MODEL_PATH}" >&2
        exit 1
    fi
    # Verify ASML magic bytes (0x4C4D5341 = "ASML")
    MAGIC="$(head -c 4 "${MODEL_PATH}" | tr -dc 'A-Z')"
    if [[ "${MAGIC}" != "ASML" ]]; then
        echo "[ERROR] ${MODEL_PATH} does not have ASML .asmbin header magic!" >&2
        exit 1
    fi
fi

# Resolve NVIDIA driver version & GSP firmware path dynamically
NV_VER="$(modinfo -k "${KVER}" -F version nvidia 2>/dev/null || true)"
if [[ -z "${NV_VER}" ]]; then
    echo "[ERROR] Could not resolve nvidia kernel module for kernel ${KVER}!" >&2
    exit 1
fi
GSP_FW="/lib/firmware/nvidia/${NV_VER}/gsp_ga10x.bin"
if [[ ! -f "${GSP_FW}" ]]; then
    echo "[ERROR] Matched GA10x GSP firmware not found: ${GSP_FW}" >&2
    exit 1
fi

echo "========================================================================"
echo " Building asm-llm GPU OS Hybrid UEFI ISO"
echo "   Kernel:      ${KVER} (${KERNEL_PATH})"
echo "   NVIDIA kmod: ${NV_VER} (GSP: ${GSP_FW})"
echo "   PID 1 ELF:   ${BINARY_PATH} ($(stat -c %s "${BINARY_PATH}") bytes)"
if [[ -n "${MODEL_PATH}" ]]; then
    MODEL_BYTES="$(stat -c %s "${MODEL_PATH}")"
    MODEL_MIB="$((MODEL_BYTES / 1048576))"
    echo "   Model:       ${MODEL_PATH} (${MODEL_MIB} MiB, embed=${EMBED_MODEL})"
else
    echo "   Model:       (none - diagnostic ISO)"
fi
echo "   Output ISO:  ${OUT_ISO}"
echo "========================================================================"

INITRD_DIR="${STAGING_DIR}/initrd"
ISO_DIR="${STAGING_DIR}/iso"
EFI_DIR="${STAGING_DIR}/efi"

rm -rf "${STAGING_DIR}"
mkdir -p \
    "${INITRD_DIR}/dev" \
    "${INITRD_DIR}/proc" \
    "${INITRD_DIR}/sys" \
    "${INITRD_DIR}/mnt" \
    "${INITRD_DIR}/modules" \
    "${INITRD_DIR}/lib/firmware/nvidia/${NV_VER}" \
    "${ISO_DIR}/boot/grub" \
    "${ISO_DIR}/EFI/BOOT" \
    "${EFI_DIR}" \
    "$(dirname "${OUT_ISO}")"

# 1. Install ONLY our static pure-NASM binary as /init (PID 1)
install -m 0755 "${BINARY_PATH}" "${INITRD_DIR}/init"

# 2. Automatic topological kernel module dependency resolver
declare -A MOD_ADDED=()
declare -A MOD_PARAMS=()
MOD_PARAMS["nvidia"]="NVreg_EnableGpuFirmware=1 NVreg_OpenRmEnableUnsupportedGpus=1"
MOD_PARAMS["nvidia-drm"]="modeset=1 fbdev=1"

copy_ko_uncompressed() {
    local src="$1"
    local dst_dir="$2"
    local base
    base="$(basename "${src}")"
    case "${base}" in
        *.ko.zst)
            local out="${dst_dir}/${base%.zst}"
            zstd -d -q -c "${src}" > "${out}"
            echo "${base%.zst}"
            ;;
        *.ko.xz)
            local out="${dst_dir}/${base%.xz}"
            xz -d -c "${src}" > "${out}"
            echo "${base%.xz}"
            ;;
        *.ko.gz)
            local out="${dst_dir}/${base%.gz}"
            gzip -d -c "${src}" > "${out}"
            echo "${base%.gz}"
            ;;
        *.ko)
            cp -f "${src}" "${dst_dir}/${base}"
            echo "${base}"
            ;;
        *)
            echo "[ERROR] Unsupported kernel module extension: ${src}" >&2
            return 1
            ;;
    esac
}

resolve_mod() {
    local mod="$1"
    local manifest="$2"
    local required="${3:-0}"

    # Normalize hyphens/underscores for dedup key
    local key="${mod//-/_}"
    if [[ -n "${MOD_ADDED[${key}]:-}" ]]; then
        return 0
    fi

    local fname
    fname="$(modinfo -k "${KVER}" -F filename "${mod}" 2>/dev/null || true)"
    if [[ -z "${fname}" ]]; then
        if [[ "${required}" -eq 1 ]]; then
            echo "[ERROR] Required kernel module not found: ${mod} (kver=${KVER})" >&2
            exit 1
        fi
        echo "  [skip] ${mod} (not present for ${KVER})"
        return 0
    fi
    if [[ "${fname}" == "(builtin)" ]]; then
        MOD_ADDED["${key}"]=1
        echo "  [built-in] ${mod}"
        return 0
    fi

    # Resolve dependencies first (depth-first topological order)
    local deps
    deps="$(modinfo -k "${KVER}" -F depends "${mod}" 2>/dev/null || true)"
    if [[ -n "${deps}" ]]; then
        local IFS=','
        for dep in ${deps}; do
            [[ -n "${dep}" ]] && resolve_mod "${dep}" "${manifest}" "${required}"
        done
    fi

    local ko_name
    ko_name="$(copy_ko_uncompressed "${fname}" "${INITRD_DIR}/modules")"
    MOD_ADDED["${key}"]=1

    local params="${MOD_PARAMS[${mod}]:-${MOD_PARAMS[${key}]:-}}"
    if [[ -n "${params}" ]]; then
        echo "${ko_name}|${params}" >> "${manifest}"
        echo "  [kmod] ${ko_name} (${params})"
    else
        echo "${ko_name}" >> "${manifest}"
        echo "  [kmod] ${ko_name}"
    fi
}

echo "[1/6] Resolving base kernel modules (USB HID, storage, ISO9660, NVIDIA compute)..."
BASE_MANIFEST="${INITRD_DIR}/modules/base.list"
: > "${BASE_MANIFEST}"

# USB 3.x host controller & USB keyboards (HID)
for m in xhci-pci hid hid-generic usbhid hid-logitech-dj hid-logitech-hidpp hid-apple; do
    resolve_mod "${m}" "${BASE_MANIFEST}" 0
done

# Boot media storage & filesystems (USB flash, SATA/AHCI CD-ROM, ISO9660, exFAT, virtio)
for m in ahci usb-storage uas nls_iso8859-1 nls_utf8 isofs exfat virtio_blk; do
    resolve_mod "${m}" "${BASE_MANIFEST}" 0
done

# Required NVIDIA compute stack
resolve_mod "drm"        "${BASE_MANIFEST}" 1
resolve_mod "nvidia"     "${BASE_MANIFEST}" 1
resolve_mod "nvidia-uvm" "${BASE_MANIFEST}" 1

if [[ "${INCLUDE_FBDEV_MODS}" -eq 1 ]]; then
    echo "[2/6] Resolving optional NVIDIA KMS fbdev display modules (asmllm.fbdev=1)..."
    FBDEV_MANIFEST="${INITRD_DIR}/modules/fbdev.list"
    : > "${FBDEV_MANIFEST}"
    for m in drm_kms_helper nvidia-modeset nvidia-drm; do
        resolve_mod "${m}" "${FBDEV_MANIFEST}" 0
    done
else
    echo "[2/6] Skipping optional NVIDIA KMS fbdev modules (--no-fbdev-mods)."
fi

# 3. Copy matched GA10x GSP firmware into initramfs
echo "[3/6] Bundling signed GSP firmware (${GSP_FW})..."
cp -f "${GSP_FW}" "${INITRD_DIR}/lib/firmware/nvidia/${NV_VER}/gsp_ga10x.bin"

if [[ -n "${MODEL_PATH}" && "${EMBED_MODEL}" -eq 1 ]]; then
    echo "      Embedding model.asmbin directly inside initramfs..."
    cp -f "${MODEL_PATH}" "${INITRD_DIR}/model.asmbin"
fi

# 4. Strict Zero-Userspace Audit & CPIO+zstd Packing
echo "[4/6] Auditing zero-userspace initramfs and packing initramfs.cpio.zst..."
SO_COUNT="$(find "${INITRD_DIR}" -name '*.so' -o -name '*.so.*' | wc -l)"
if [[ "${SO_COUNT}" -ne 0 ]]; then
    echo "[ERROR] Shared library detected in initramfs! Zero-userspace rule violated." >&2
    exit 1
fi
EXEC_LIST="$(find "${INITRD_DIR}" -type f -perm /111)"
if [[ "${EXEC_LIST}" != "${INITRD_DIR}/init" ]]; then
    echo "[ERROR] Unexpected executable(s) in initramfs:" >&2
    echo "${EXEC_LIST}" >&2
    exit 1
fi
echo "      [AUDIT OK] 0 shared libraries, 1 static NASM executable (/init), 0 shells."

INITRD_OUT="${ISO_DIR}/boot/initramfs.cpio.zst"
if command -v zstd >/dev/null 2>&1; then
    (cd "${INITRD_DIR}" && find . -print0 | LC_ALL=C sort -z | cpio --null -o --format=newc --quiet | zstd -3 -T0 -q > "${INITRD_OUT}")
else
    INITRD_OUT="${ISO_DIR}/boot/initramfs.cpio.gz"
    (cd "${INITRD_DIR}" && find . -print0 | LC_ALL=C sort -z | cpio --null -o --format=newc --quiet | gzip -6 > "${INITRD_OUT}")
fi
INITRD_NAME="$(basename "${INITRD_OUT}")"
echo "      Packed ${INITRD_NAME}: $(stat -c %s "${INITRD_OUT}") bytes ($(( $(stat -c %s "${INITRD_OUT}") / 1048576 )) MiB)"

# 5. Stage Linux kernel, GRUB2 UEFI bootloader, and external model.asmbin
echo "[5/6] Staging Linux kernel, GRUB2 UEFI bootloader, and ISO layout..."
if [[ -r "${KERNEL_PATH}" ]]; then
    cp -f "${KERNEL_PATH}" "${ISO_DIR}/boot/vmlinuz"
else
    sudo cp -f "${KERNEL_PATH}" "${ISO_DIR}/boot/vmlinuz"
    sudo chown "$(id -u):$(id -g)" "${ISO_DIR}/boot/vmlinuz"
fi
chmod 0644 "${ISO_DIR}/boot/vmlinuz"

cat > "${ISO_DIR}/.asm-llm-media" <<EOF
asm-llm-gpu-os
kver=${KVER}
nvidia=${NV_VER}
EOF

if [[ -n "${MODEL_PATH}" && "${EMBED_MODEL}" -eq 0 ]]; then
    echo "      Placing model.asmbin on ISO9660 Level-3 root (fast UEFI load, supports >4 GiB models)..."
    ln -f "${MODEL_PATH}" "${ISO_DIR}/model.asmbin" 2>/dev/null || cp -f "${MODEL_PATH}" "${ISO_DIR}/model.asmbin"
fi

cat > "${ISO_DIR}/boot/grub/grub.cfg" <<EOF
set timeout=2
set default=0
set gfxmode=auto
set gfxpayload=keep

menuentry "asm-llm GPU OS (RTX 3080 Ti / 3090 - Monitor + USB Keyboard)" {
    echo "Loading Linux ${KVER} + pure NASM PID 1 + NVIDIA ${NV_VER}..."
    linux /boot/vmlinuz console=ttyS0,115200n8 console=tty0 fbcon=nodefer fbcon=font:TER16x32 loglevel=3
    initrd /boot/${INITRD_NAME}
}

menuentry "asm-llm GPU OS (NVIDIA KMS fbdev Console - Alternate Display)" {
    echo "Loading Linux ${KVER} + pure NASM PID 1 + NVIDIA KMS fbdev..."
    linux /boot/vmlinuz console=ttyS0,115200n8 console=tty0 fbcon=nodefer fbcon=font:TER16x32 asmllm.fbdev=1 loglevel=3
    initrd /boot/${INITRD_NAME}
}

menuentry "asm-llm GPU OS (Serial Console ttyS0 / Headless Debug)" {
    echo "Loading Linux ${KVER} + pure NASM PID 1 (serial console)..."
    linux /boot/vmlinuz console=tty0 console=ttyS0,115200n8 fbcon=nodefer loglevel=6
    initrd /boot/${INITRD_NAME}
}
EOF

# Build self-contained UEFI GRUB binary BOOTX64.EFI with embedded boot search config
cat > "${EFI_DIR}/early-grub.cfg" <<'EOF'
search --no-floppy --set=root --file /.asm-llm-media
if [ -f ($root)/boot/grub/grub.cfg ]; then
    configfile ($root)/boot/grub/grub.cfg
else
    search --no-floppy --set=root --label ASM_LLM_OS
    configfile ($root)/boot/grub/grub.cfg
fi
EOF

grub-mkstandalone \
    -O x86_64-efi \
    -o "${EFI_DIR}/BOOTX64.EFI" \
    "boot/grub/grub.cfg=${EFI_DIR}/early-grub.cfg"

# Copy BOOTX64.EFI into ISO tree (supports Rufus ISO-extraction mode on FAT32 USB)
cp -f "${EFI_DIR}/BOOTX64.EFI" "${ISO_DIR}/EFI/BOOT/BOOTX64.EFI"

# Create 12 MiB FAT EFI System Partition image (supports DD/Etcher USB + El Torito UEFI)
EFI_IMG="${EFI_DIR}/efi.img"
dd if=/dev/zero of="${EFI_IMG}" bs=1M count=12 status=none
mkfs.vfat -n "ASMLLM_EFI" "${EFI_IMG}" >/dev/null
mmd -i "${EFI_IMG}" ::/EFI ::/EFI/BOOT
mcopy -i "${EFI_IMG}" "${EFI_DIR}/BOOTX64.EFI" ::/EFI/BOOT/BOOTX64.EFI

# 6. Assemble Hybrid UEFI + USB Bootable ISO via xorriso
echo "[6/6] Building hybrid UEFI + USB ISO with xorriso..."
rm -f "${OUT_ISO}"
xorriso -as mkisofs \
    -iso-level 3 \
    -full-iso9660-filenames \
    -volid "ASM_LLM_OS" \
    -R -J \
    -append_partition 2 0xef "${EFI_IMG}" \
    -appended_part_as_gpt \
    -eltorito-alt-boot \
    -e --interval:appended_partition_2:all:: \
    -no-emul-boot \
    -isohybrid-gpt-basdat \
    -o "${OUT_ISO}" \
    "${ISO_DIR}" 2>&1 | grep -v "^xorriso : UPDATE :" || true

if [[ ! -f "${OUT_ISO}" ]]; then
    echo "[ERROR] ISO generation failed!" >&2
    exit 1
fi

ISO_BYTES="$(stat -c %s "${OUT_ISO}")"
ISO_MIB="$((ISO_BYTES / 1048576))"
echo "========================================================================"
echo "[OK] Hybrid UEFI Bootable ISO created successfully!"
echo "     Path: ${OUT_ISO}"
echo "     Size: ${ISO_BYTES} bytes (${ISO_MIB} MiB)"
echo "========================================================================"

if [[ "${KEEP_STAGING}" -eq 0 ]]; then
    rm -rf "${STAGING_DIR}"
fi
