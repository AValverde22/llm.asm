"""Shared rig configuration. Native programs see just the assigned GPU node."""
import ast
import os
from pathlib import Path
import re
import subprocess

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
TARGETS = {"07": ROOT / "07-gpu-sass/build/asm-llm-gpu",
           "q4k": ROOT / "07-gpu-sass/q4k/build/test_q4k_bench",
           "08": ROOT / "08-qwen35-moe/build/qwen35",
           "09": ROOT / "09-gpu-boot-iso/build/asm-llm-gpu-os"}
BENCH = Path("/mnt/ssd2/models/asm-llm-bench")
MODELS = {
    "0.6B": Path("/mnt/ssd/models/qwen3-0.6b/gguf/Qwen3-0.6B-Q8_0.gguf"),
    "4B": BENCH / "qwen3-4b/Qwen3-4B-Q8_0.gguf",
    "8B": BENCH / "qwen3-8b/Qwen3-8B-Q8_0.gguf",
    "0.8B": BENCH / "qwen35/Qwen3.5-0.8B-Q8_0.gguf",
    "35B": BENCH / "qwen35/Qwen3.5-35B-A3B-Q4_K_M.gguf",
    "asmbin": Path("/mnt/ssd/models/qwen3-0.6b/asm-q8_0/qwen3-0.6b-q8_0-fp16s.asmbin"),
    "MiniCPM": Path("/mnt/ssd/models/minicpm5-2b/gguf/minicpm5-2b-q4_k_m.gguf"),
    "Qwen-VL": Path("/mnt/ssd/models/comfyui/text_encoders/Qwen3-VL-32B-Instruct-MiniMax-H3-L0-49-Q4_K_M.gguf"),
}
LLAMA = Path("/mnt/nvme/engines/llama-cpp/llama.cpp/build/bin")
ENV = dict(os.environ, CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES="3",
           LC_ALL="C.UTF-8", PYTHONDONTWRITEBYTECODE="1")
BUS = "0000:c5:00.0"


def run(args, stdin="", timeout=180, check=True, merged=False):
    p = subprocess.run(args, input=stdin, text=True, errors="replace", env=ENV,
                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT if merged else subprocess.PIPE,
                       timeout=timeout, cwd=ROOT)
    if check and p.returncode:
        raise RuntimeError(f"exit {p.returncode}: {(p.stdout + (p.stderr or ''))[-500:]}")
    return p


def preflight():
    pci = run(["nvidia-smi", "-i", "3", "--query-gpu=pci.bus_id",
               "--format=csv,noheader"]).stdout.strip().lower()
    info = Path(f"/proc/driver/nvidia/gpus/{BUS}/information").read_text()
    if pci != "00000000:c5:00.0" or not re.search(r"Device Minor:\s+0\s*$", info, re.M):
        raise RuntimeError("GPU 3 no longer maps to c5:00.0 and minor 0")
    active = run(["nvidia-smi", "-i", "3", "--query-compute-apps=pid",
                  "--format=csv,noheader"]).stdout.strip()
    if active:
        raise RuntimeError(f"GPU 3 has an active compute process: {active}")


def guarded(module, *flags):
    args = ["bwrap", "--die-with-parent", "--ro-bind", "/", "/", "--dev", "/dev"]
    for name in ("nvidia0", "nvidiactl", "nvidia-uvm"):
        args.extend(["--dev-bind", "/dev/" + name, "/dev/" + name])
    return [*args, TARGETS[module], "--gpu", "3", *flags]


def native(module, model, *flags, **kwargs):
    return run(guarded(module, "-m", MODELS[model], *flags), **kwargs)


def tokens(model, prompt, literal=False):
    # --stdin trims a trailing newline in some builds. A direct argv preserves it.
    flags = ["--no-parse-special"] if literal else []
    result = run([LLAMA / "llama-tokenize", "-m", MODELS[model], "--ids", "--no-bos",
                  "--no-escape", "--log-disable", *flags, "-p", prompt])
    return ast.literal_eval(result.stdout.strip())


def id_line(text, label):
    match = re.search(re.escape(label) + r":[ \t]*([\d \t]*)", text)
    if match is None:
        raise ValueError(f"missing {label}: {text[-400:]}")
    return list(map(int, match[1].split()))
