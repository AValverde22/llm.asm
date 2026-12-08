# SPEC-SASS — Live Self-Optimizing SM86 SASS + 1/64 Speculative Judge + Mind-Git Rollback

**Flagship #1** from the 9-agent systems × AI council (`THERMO-SASS × DRAFT-KERNEL × Mind-Git #8 × GPU Jail #12`), built and verified live on **NVIDIA GeForce RTX 3090 (Ampere SM86 / GA102, GPU 2)** inside `alesha-pro/llm.asm`.

## Overview

`SPEC-SASS` solves the core failure mode of AI-driven GPU assembly optimization: at the SM86 SASS level, one wrong control-code bit (a shortened cross-pipe stall or stripped `LDS` scoreboard `wait` barrier) does not crash—it triggers a **silent RAW numerical race**.

`SPEC-SASS` combines four real, hardware-grounded subsystems:

1. **SM86 Binary SASS Mutator + GPU Jail (`spec_sass/sass_mutator.py`, `csrc/spec_sass_runtime.cu`)**
   - Operates directly on 128-bit NVIDIA Ampere SM86 instructions in ELF64 `.cubin` `.text.<kernel>` sections and cross-verifies bit-exact control-word compatibility against [`00-engine/tools/sass-toolchain/codec.py`](../00-engine/tools/sass-toolchain/codec.py).
   - Five binary mutation classes over the straight-line hot compute basic block of **native GGML `Q4_K` Dequantization + Batched GEMM (`B=8..16`)** (past the 936 GB/s GDDR6X ridge point, genuinely ALU/unpack/`LDS`/register-bank/scoreboard bound):
     - **(M1)** Per-instruction control codes: 4-bit `stall`, `yield`, and auto-validated operand `.reuse` cache flags.
     - **(M2)** 6-scoreboard barrier optimization (`B0` read-barrier, `B1..B2` dedicated `LDG` write channels, `B3..B5` dedicated `LDS` write channels, preserving pre-BB live barriers across `BAR.SYNC`).
     - **(M3)** DAG-legal straight-line instruction scheduling (hoisting & pipe interleaving).
     - **(M4)** Bijective BB-local register-bank swizzling (`R % 4` / `R % 2` recoloring directly in 128-bit `Rd`/`Ra`/`Rb`/`Rc` operand bitfields, verified via `nvdisasm`).
     - **(M5)** Controlled fault injection (`strip_lds_wait`: strips scoreboard `wait` masks on `LDS`-consuming `FFMA`s, producing a loadable CUBIN with zero CUDA error and silent RAW corruption).
   - **GPU Jail:** Process+GMMU-isolated sandbox for untrusted CUBIN smoke testing (contains fatal SM traps like `CUDA_ERROR_ILLEGAL_INSTRUCTION` without affecting the primary inference context), `cuModuleLoadData` loading (`~0.1–0.25 ms`), and an atomic function-pointer dispatch table for `< 0.1 µs` token-boundary hot-swaps.

2. **Hardware-Grounded Potts / Ising Surrogate + 1,024-Replica GPU Parallel Tempering MCMC (`kernels/potts_mcmc.cu`, `spec_sass/potts_surrogate.py`)**
   - Extracts a 24-feature Potts/Ising representation (unary stall/yield/register-bank-conflict fields + pairwise `±12`-window `LDS`/`LDG` MIO congestion, latency hiding, barrier contention, and `.reuse` couplings) using the exact same `__device__` kernel for both surrogate fitting and MCMC.
   - Calibrates on real RTX 3090 timings using warmed-up **interleaved `ABBA`/`BAAB` CUDA events** (separate non-timed `%clock64` pass so `CS2R` never biases timing) plus explicit **A/A noise floor** verification.
   - Runs **1,024 Parallel Tempering replicas** across a geometric temperature ladder natively on GPU 2 with online active Hardware-in-the-Loop (HIL) refinement.

3. **Hardware-Partitioned 4/82-SM Green Context 1/64 Randomized-Phase Judge + `Mind-Git` Rollback (`csrc/spec_sass_runtime.cu`, `spec_sass/qwen3_q4k.py`)**
   - Uses NVIDIA CUDA 12.8 Driver API **`cuDevSmResourceSplitByCount(..., 4)` + `cuGreenCtxCreate`** to split RTX 3090's 82 SMs into **78/82 SMs (Primary Decode)** and **4/82 SMs (Reference Judge)**—verified live via hardware `%smid` recording (`smids = [0, 1, 2, 3]`).
   - Runs inside a complete 28-layer **Qwen3-0.6B** batched (`B=8`) decode loop where all 196 transformer linear projections execute native GGML `block_q4_K` weights on our live hot-swappable SM86 kernel.
   - Every 64-token window draws a **randomized phase offset** and random layer index so periodic bugs cannot hide.
   - **Mind-Git** maintains pinned-host DMA checkpoints of the complete 28-layer GPU KV-cache (strict invariant: only Judge-verified or Golden states are ever committed). When the Judge detects divergence, it immediately bans the mutant, flips back to Golden (`< 0.1 µs`), rolls back KV-cache via DMA, replays the unverified tail cleanly, and proves **100% bit-exact SHA-256 identity** on BOTH the full token stream AND full final GPU KV-cache.

4. **Live Terminal HUD & Fault-Injection Demo (`demo_spec_sass.py`)**
   - End-to-end ~15–25 s live demonstration on GPU 2 saving full structured JSON run reports under `/mnt/nvme/projects/spec-sass/runs/<UTC-ts>-demo/report.json`.

## Build & Run (RTX 3090 SM86, GPU 2)

```sh
cd /mnt/nvme/projects/spec-sass/src
make -j4

# Full 7-test unit, Green Context %smid, GPU Jail fault containment, ABBA, and SHA-256 suite:
CUDA_VISIBLE_DEVICES=2 flock /tmp/gpu2_bench.lock python3 -m unittest -v tests/test_spec_sass.py

# Live SPEC-SASS Demo (full):
CUDA_VISIBLE_DEVICES=2 flock /tmp/gpu2_bench.lock python3 demo_spec_sass.py

# Live SPEC-SASS Demo (fast ~15s mode / non-TTY plain output):
CUDA_VISIBLE_DEVICES=2 flock /tmp/gpu2_bench.lock python3 demo_spec_sass.py --fast --plain
```

## Directory Layout

- Local repository: `07-spec-sass/`
  - `kernels/q4k_gemm_sm86.cu` — Target SM86 native GGML `Q4_K` Dequant+GEMM (`B=8`, `B=16`)
  - `kernels/qwen3_ops_sm86.cu` — Qwen3-0.6B batched ops (RMSNorm, QK-Norm + NeoX RoPE, GQA Attention, SwiGLU, LM-Head, ULP Judge comparator)
  - `kernels/potts_mcmc.cu` — Batched 1,024-replica Potts/Ising Parallel Tempering MCMC
  - `csrc/spec_sass_runtime.cu` — CUDA Driver API runtime (`libspec_sass.so`)
  - `spec_sass/sass_mutator.py` — SM86 ELF `.cubin` binary mutator, DAG analyzer, bank swizzler, fault injector
  - `spec_sass/potts_surrogate.py` — Silicon-grounded Potts/Ising EBM + active HIL Parallel Tempering loop
  - `spec_sass/qwen3_q4k.py` — Exact GGML `Q4_K` quantizer, zero-dependency BPE tokenizer, Mind-Git speculative decoder
  - `spec_sass/runtime_bridge.py` — Typed `ctypes` runtime + process-isolated GPU Jail wrapper
  - `demo_spec_sass.py` — Live terminal HUD demo
  - `tests/test_spec_sass.py` — Full verification suite
- Rig runtime paths (`/home/alexey/AGENTS.md` compliant):
  - Source & build: `/mnt/nvme/projects/spec-sass/src/`
  - Quantized Qwen3-0.6B Q4_K cache: `/mnt/nvme/projects/spec-sass/cache/qwen3_0.6b_q4k.pack`
  - Model weights (read-only): `/mnt/ssd/models/qwen3-0.6b/bf16/`
  - Run reports: `/mnt/nvme/projects/spec-sass/runs/<UTC-timestamp>-demo/report.json`

## Verified RTX 3090 (GPU 2) Measurements

Measured on **NVIDIA GeForce RTX 3090 (SM86, 82 SMs)** under `CUDA_VISIBLE_DEVICES=2 flock /tmp/gpu2_bench.lock` with idle GPU 2 silicon (run artifact: `/mnt/nvme/projects/spec-sass/runs/20261208T061229Z-demo/report.json`).

### 1. Kernel Evolution (`q4k_gemm_b8`, `M=4096, K=4096, B=8`, 378-insn compute BB, 6-round ABBA/BAAB)

| Comparison | Baseline (µs) | Evolved Champion `slot=41` (µs) | ABBA/BAAB Delta | `%clock64` Delta | Bit-Exact |
|---|---:|---:|---:|---:|---|
| **A/A Noise Floor** (`Cons` vs `Cons`, warmed) | `84.10` | `84.10` | **`0.000%`** | — | `True` |
| **vs Conservative SM86 SASS** (`00-engine` style) | `87.85` | `65.65` | **`+25.27%`** | **`+23.10%`** | `True` (`0.0e+00`) |
| **vs `ptxas -O1`** (77 regs) | `79.92` | `66.84` | **`+16.37%`** | **`+15.17%`** | `True` (`0.0e+00`) |
| **vs Stock `nvcc 12.8 -O3` (`ptxas -O3`, 94 regs)** | `70.16` | `68.40` | **`+2.50%`** | `-7.80%`* | `True` (`0.0e+00`) |

*\*Note on `%clock64` vs CUDA events for `slot=41` vs `ptxas -O3`: `slot=41` was discovered by GPU Parallel Tempering MCMC (`1,146,880` proposals @ `0.49M props/s`, `35,644` PT replica swaps, `bank4_conflicts: 70 -> 68`, `sum_stall: 553 -> 462`). Individual CTA `%clock64` is longer when CTAs overlap more aggressively across the 78 SMs, while aggregate grid wall-clock time measured by 6-round ABBA/BAAB CUDA events improves by `+2.50%`.*

- **Potts/Ising Surrogate (24 couplings, 5-fold CV):** Spearman $\rho = +0.248\text{..}+0.301$, Pearson $r = +0.368$, MAE $= 2.33\text{ µs}$.
- **`cuModuleLoadData` Load Latency:** `0.12–0.23 ms`.
- **Atomic Hot-Swap Pointer Flip:** `0.030 µs` (`30 ns`, target `< 5 µs`).

### 2. Live Qwen3-0.6B Native GGML `Q4_K` Decode (`B=8`, 28 Layers, 196 `Q4_K` Projections, 128 Steps = 1,024 Tokens)

| Mode | Throughput (`tok/s`) | Wall Time (ms) | Delta | SHA-256 Match vs Golden |
|---|---:|---:|---:|---|
| Conservative SM86 SASS | `1,064.1` | `962.3` | baseline | `True` |
| Stock `ptxas -O3` (Golden Reference) | `1,167.9` | `876.8` | `+9.75%` vs Cons | `True` (ref) |
| **SPEC-SASS Evolved (`slot=41`) + 1/64 Judge** | **`1,174.0`** | `872.2` | **`+10.33%` vs Cons / `+0.52%` vs `-O3`** | **`True` (100% bit-exact)** |

### 3. Hardware 4/82-SM Green Context Judge, Fault Injection & Mind-Git Rollback

- **Hardware SM Partitioning (`cuGreenCtxCreate`):** Primary Compute = `78/82 SMs`, Speculative Judge = `4/82 SMs` (live hardware `%smid` proof: Judge ran exclusively on SMs `[0, 1, 2, 3]`).
- **1/64 Randomized-Phase Judge Overhead:** **`0.079%`** (`avg 229 µs/check`, matching Opus 5.5's theoretical `(4/82)*(1/64) ≈ 0.08%`).
- **Mind-Git DMA Snapshot / Rollback (`234.9 MB` full 28-layer KV-cache):**
  - Commit (DtoH pinned): **`17.84 ms`** median
  - Rollback (HtoD pinned): **`18.00 ms`**
- **Live Fault Injection (`strip_lds_wait`, 26 patched `LDS` scoreboard `wait` sites, ZERO CUDA error):**
  - Hot-swapped in at step `64` (`0.030 µs`), caught by 1/64 Randomized-Phase Judge at step `122` (`nan_blocks=64`, `judge_SMs=4/82`), immediately banned `slot=72`, rolled back KV-cache in `18.00 ms`, replayed `96` unverified steps `[27..122]` cleanly on Golden Reference:
  - `FINAL TOKEN STREAM SHA256 == GOLDEN SHA256`: **`MATCH (100% BIT-EXACT)`** (`9b6fd5efce7488f5a6553b46749b98ff7626b5fc7460a60bc5ef120c7dcef4ec`)
  - `FINAL KV-CACHE SHA256     == GOLDEN SHA256`: **`MATCH (100% BIT-EXACT)`** (`6139c73af3d03c6f21f6c47db42994d85cd0fdf71fb8c2e14d6e0a522baeac21`)
- **Full Verification Suite (`tests/test_spec_sass.py`):** **7/7 tests passed in `7.00 s`**, including process+GMMU GPU Jail hard-fault containment (`CUDA_ERROR_ILLEGAL_INSTRUCTION` absorbed with zero impact on parent CUDA contexts).
- **Total End-to-End Live Demo Time:** **`15.7 s`**.

## Honest Limitations & Next Steps

1. **Potts Surrogate Out-of-Sample Correlation ($\rho \approx 0.25\text{–}0.37$):** Near the `ptxas -O3` Pareto frontier (`63–70 µs`), subtle warp-scheduler & operand-collector effects have narrow dynamic range (~3–5%), so a 24-feature linear Potts model has moderate CV correlation; adding pairwise opcode-pair embeddings + CUPTI PC Sampling stall histograms (`stall_reg_bank`, `stall_mio_throttle`, `stall_short_scoreboard`) as training targets is the clear next upgrade.
2. **Mind-Git Prefix-Only DMA:** Currently snapshots the full pre-allocated `max_seq=256` KV-cache (`234.9 MB`, `17.8 ms`). Copying only the active `0..pos` prefix (or per-layer incremental delta ring) cuts commit/rollback to `< 4 ms`.
3. **Synchronous vs Fully Overlapped 4-SM Judge:** Even with synchronous 4/82-SM Judge checks, measured 1/64 overhead is already `0.079%`; overlapping Judge stream execution across token boundaries via CUDA events removes even that `0.079%` from the critical path.

