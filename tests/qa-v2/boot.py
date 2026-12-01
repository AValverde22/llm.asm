"""Boot the existing optical ISO with private OVMF variables and a writable GPT disk."""
import hashlib
import os
from pathlib import Path
import selectors
import shutil
import subprocess
import tempfile
import time

from rig import HERE, MODELS, ROOT, TARGETS, run

ISO = Path("/mnt/nvme2/scratch/asm-llm-iso/asm-llm-gpu-qwen3-0.6b.iso")


def boot(iso=ISO):
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        disk = Path(folder) / "dummy_win.img"
        with disk.open("xb") as f:
            f.truncate(80 << 20)
        run(["sfdisk", disk], "label: gpt\nstart=2048,size=131072,type=U\n")
        run(["mkfs.vfat", "-F", "32", "-n", "QA_ESP", "--offset=2048", disk, "65536"])
        before = hashlib.sha256(disk.read_bytes()).hexdigest()
        firmware = Path("/usr/share/OVMF")
        variables = shutil.copy(firmware / "OVMF_VARS_4M.fd", folder)
        args = ["qemu-system-x86_64", "-machine", "q35,accel=kvm", "-cpu", "host",
                "-m", "2048", "-smp", "2", "-nodefaults", "-device", "ich9-ahci,id=qa",
                "-drive", f"if=pflash,unit=0,format=raw,readonly=on,file={firmware}/OVMF_CODE_4M.fd",
                "-drive", f"if=pflash,unit=1,format=raw,file={variables}",
                "-drive", f"if=none,id=iso,format=raw,media=cdrom,readonly=on,file={iso}",
                "-device", "ide-cd,drive=iso,bus=qa.0,bootindex=1",
                "-drive", f"if=none,id=win,format=raw,file={disk}",
                "-device", "ide-hd,drive=win,bus=qa.1", "-vga", "std", "-display", "none",
                "-serial", "stdio", "-monitor", "none", "-no-reboot"]
        log = bytearray()
        commands = [b"/unknown-qa\n", b"\x03\n", b"/mem\n", b"/reboot\n"]
        sent = 0
        with subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT) as guest:
            try:
                with selectors.DefaultSelector() as events:
                    events.register(guest.stdout, selectors.EVENT_READ)
                    deadline = time.monotonic() + 100
                    while time.monotonic() < deadline:
                        if not events.select(1):
                            continue
                        block = os.read(guest.stdout.fileno(), 65536)
                        if not block:
                            break
                        log.extend(block)
                        if sent < len(commands) and log.count(b"diag> ") > sent:
                            guest.stdin.write(commands[sent])
                            guest.stdin.flush()
                            sent += 1
                    rc = guest.wait(timeout=5)
            finally:
                if guest.poll() is None:
                    guest.kill()
                    guest.wait()
        after = hashlib.sha256(disk.read_bytes()).hexdigest()
        transcript = log.decode(errors="replace")
        ok = (rc == 0 and sent == 4 and "MemTotal" in transcript and
              "Model ready:" in transcript and "via /dev/sr0" in transcript and
              "reboot: Restarting system" in transcript and before == after)
        return ok, dict(before=before, after=after, rc=rc, serial_commands=sent,
                        serial_tail=transcript[-1800:], iso_bytes=iso.stat().st_size)


def boot_current():
    """Exercise the worktree PID 1 when the supplied ISO contains a different build."""
    with tempfile.TemporaryDirectory(dir=HERE) as folder:
        work = Path(folder)
        image = work / "candidate.iso"
        kernel = work / "vmlinuz"
        metadata = work / "media"
        run(["xorriso", "-osirrox", "on", "-indev", ISO, "-extract", "/boot/vmlinuz", kernel,
             "-extract", "/.asm-llm-media", metadata])
        release = dict(line.split("=", 1) for line in metadata.read_text().splitlines() if "=" in line)["kver"]
        run(["bash", ROOT / "09-gpu-boot-iso/build_iso.sh", "--binary", TARGETS["09"],
             "--model", MODELS["asmbin"], "--kernel", kernel, "--kver", release,
             "--staging", work / "staging", "--output", image], timeout=300)
        ok, evidence = boot(image)
        evidence["pid1_sha256"] = hashlib.sha256(TARGETS["09"].read_bytes()).hexdigest()
        return ok, evidence
