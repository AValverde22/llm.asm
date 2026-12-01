# `00-engine` — Pure x86-64 NASM + Hand-Assembled SM86 SASS LLM Inference Engine

**Zero C. Zero C++. Zero `libc`. Zero `libcuda.so`. Zero `nvcc`/`ptxas`.**
Built strictly with `nasm` + `ld -static -nostdlib` directly targeting Linux syscalls, `/dev/nvidia*` NVRM ioctls, GPFIFO/QMDv03_00 ring buffers, and hand-assembled NVIDIA Ampere SM86 SASS machine code.

## Quickstart (Linux x86-64 + NVIDIA Ampere GPU)

```sh
cd 00-engine
make                  # Builds all core static binaries into 00-engine/bin/
make verify-static    # Proves 0 dynamic libraries / 0 libc / PT_GNU_STACK RW
make test-cpu         # Runs CPU test suites (http-server, cli, scheduler)

# Inspect any GGUF & plan VRAM budget (CPU-only, read-only):
./bin/llm-asm inspect /path/to/model.gguf
./bin/llm-asm vram-plan /path/to/model.gguf --context 8192 --cards 24

# Launch OpenAI-compatible HTTP/1.1 + SSE server directly on RTX 3090:
./bin/llm-asm serve /path/to/Qwen3-14B-Q4_K_M.gguf -- --port 8080
./bin/llm-asm serve /path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf -- --port 8080

# Query with standard curl or OpenAI Python SDK:
curl -N http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"/path/to/Qwen3.5-35B-A3B-Q4_K_M.gguf","messages":[{"role":"user","content":"Hello!"}],"max_tokens":64,"stream":true}'
```

## Architecture & Modules

| Directory | Output Binary (`00-engine/bin/`) | Role |
|---|---|---|
| `dense/` | `asm-llm-gpu` (~315 KB) | Dense `Qwen3` (`0.6B`–`32B`) SM86 SASS engine (IMMA/HMMA/dp4a, FP16 KV, deterministic sampling, `--serve-abi` with prefix KV reuse). **Won 20/20 CUDA comparisons vs `llama.cpp` on RTX 3090.** |
| `qwen35-moe/` | `qwen35` (~418 KB) | Sparse MoE + Gated DeltaNet SM86 engine (`Qwen3.5-0.8B` & `Qwen3.5-35B-A3B`, **64K context** on 1× 3090, 0/93 XU barrier hazards, `--serve-abi`). **Won 8/8 CUDA comparisons vs `llama.cpp` (`5,610 pp512`, `224.55 tg64`).** |
| `multi-arch/` | `multi-arch` (~316 KB) | Multi-architecture SM86 engine (`Llama 3`, `Qwen2.5`, `Qwen3`, `Qwen3-30B-A3B` MoE — `4,575 pp512` & `209 tg128` > CUDA, 67/67 kernels audited, `--serve-abi`). |
| `http-server/` | `asm-llm-server` (~49 KB) | Zero-libc `epoll` HTTP/1.1 + SSE OpenAI server (`/v1/chat/completions`, `/v1/completions`, `/v1/models`, `/health`, `/metrics`), ChatML/Qwen3/Llama3 templates, 16-byte framed `engine_abi.inc`. |
| `cli/` | `llm-asm` (~53 KB) | Unified CLI (`run`, `chat`, `inspect`, `vram-plan`, `bench`, `serve`), auto-routes GGUF architectures to sibling binaries in `bin/` and auto-wires `serve` to `--serve-abi`. |
| `boot-iso/` | `asm-llm-gpu-os` (~325 KB) | Bootable zero-userspace `PID 1` GPU OS ISO (boots straight from USB/CD with 0 `.so` and 0 shell). |
| `uefi-baremetal/` | `BOOTX64.EFI` (32 KB) | Pure NASM PE32+ UEFI M0 application + R610 GSP firmware & Ampere GMMU builders (Zero-Linux track). |
| `boot-studio/` | `boot_ui_demo` + ISO | Pure NASM UEFI GOP / BIOS DISPI / Linux `/dev/fb0` graphical boot UI + 60fps QEMU+OVMF capture harness. |
| `scheduler/` | `libscheduler.so` | Pure NASM Paged KV-cache allocator, compressed Radix Prefix-Cache, Continuous Batching scheduler, and lossless Speculative Decoding verifier. |
| `quant-lab/` | `dequant.so` + SM86 kernels | Bit-exact `Q2_K`/`Q3_K`/`Q5_K`/`IQ4_NL`/`IQ4_XS` quant lab, SM86 microkernels, and RTX 3090 Roofline model. |
| `sass-toolchain/` | Python CLI | Standalone SM86/SM89 SASS assembler, decoder, and static scoreboard hazard verifier (byte-for-byte parity with `nvdisasm` across 29,958 instructions / 141 kernels). |
