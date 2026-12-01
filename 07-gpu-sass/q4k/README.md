# Hand-Assembled Ampere SM86 SASS Kernels for Native GGML Q4_K and Q6_K

100% pure x86-64 NASM and hand-assembled NVIDIA Ampere SM86 (GA102) machine code kernels operating directly on native `GGML_TYPE_Q4_K` (4.5 bpw, 144 bytes per 256-weight super-block) and `GGML_TYPE_Q6_K` (6.5625 bpw, 210 bytes per 256-weight super-block) weight layouts in VRAM with zero weight expansion, zero `libc`, zero `libcuda.so`, and zero `nvcc`/`ptxas` at build or runtime.

## Overview

`Q4_K_M` GGUF models store most linear projections in `GGML_TYPE_Q4_K` (`type=12`) and sensitive tensors (`attn_v`, `ffn_down`, `token_embd`, `output.weight`) in `GGML_TYPE_Q6_K` (`type=14`). Executing directly against these native quantized formats keeps 32B/35B-class `Q4_K_M` models within a single 24 GB RTX 3090 and 14B `Q4_K_M` models within a single 12 GB RTX 3080 Ti.

### Exported Kernels (11 Total)

All kernels live inside `.rodata` between `sass_q4k_kernels_start` and `sass_q4k_kernels_end` (256-byte aligned, **46,592 bytes** total machine code, **0 errors** under offline `nvdisasm -b SM86`). See [ABI.md](ABI.md) for the exact `cbuf0` argument offsets and launch parameters.

| Category | Kernel | Grid / Block / Regs / SMEM | Description |
|---|---|---|---|
| Embedding | `k_embed_q4_k` | `(dim/256)` / `256` / `32` / `0x400` | Q4_K token embedding row lookup and FP32 dequantization |
| Embedding | `k_embed_q6_k` | `(dim/256)` / `256` / `32` / `0x400` | Q6_K token embedding row lookup and FP32 dequantization |
| Decode GEMV | `k_matvec_q4_k` | `((M+3)/4)` / `128` / `48` / `0x400` | 1-warp/row (4 rows/CTA) 2-stage pipelined Q4_K GEMV + optional `add_res` |
| Decode GEMV | `k_matvec_q4_k_4w` | `(M)` / `128` / `48` / `0x400` | 4-warp/row cooperative 2-stage pipelined Q4_K GEMV + optional `add_res` |
| Decode FFN | `k_matvec_swiglu_q4_k` | `((M+3)/4)` / `128` / `64` / `0x400` | Fused `SiLU(W_gate @ x) * (W_up @ x)` reading `x` once |
| Decode GEMV | `k_matvec_q6_k` | `((M+3)/4)` / `128` / `48` / `0x400` | 1-warp/row (4 rows/CTA) alignment-safe Q6_K GEMV + optional `add_res` |
| Decode GEMV | `k_matvec_q6_k_4w` | `(M)` / `128` / `48` / `0x400` | 4-warp/row cooperative alignment-safe Q6_K GEMV + optional `add_res` |
| MoE Decode | `k_matvec_q4_k_indexed` | `(M)` / `128` / `48` / `0x400` | Zero-CPU-roundtrip Q4_K GEMV reading `expert_id` and `expert_weight` from VRAM |
| MoE Decode | `k_matvec_q6_k_indexed` | `(M)` / `128` / `48` / `0x400` | Zero-CPU-roundtrip Q6_K GEMV reading `expert_id` and `expert_weight` from VRAM |
| Prefill GEMM | `k_gemm_q4_k_hmma_sm86` | `(M/64, ceil(B/64))` / `128` / `128` / `0x4000` | Batched `HMMA.16816.F32.F16` Q4_K Tensor Core GEMM + optional `add_res` |
| Prefill GEMM | `k_gemm_q6_k_hmma_sm86` | `(M/64, ceil(B/64))` / `128` / `128` / `0x4000` | Batched `HMMA.16816.F32.F16` Q6_K Tensor Core GEMM + optional `add_res` |

## Architecture and Micro-Optimizations

1. **Exact GGML Dequantization Formulae**:
   - `Q4_K`: `w = d * sc * q4 - dmin * m`, with bit-exact 6-bit packed `scales[12]` extraction across all 8 sub-blocks and 4 chunks of 32-byte nibble pairs.
   - `Q6_K`: `w = d * sc[sub] * (q6 - 32)`, combining 4-bit `ql[128]` and 2-bit `qh[64]` across 16 signed `int8` sub-block scales.
2. **Zero-`I2FP` IEEE-754 Magic-Float Unpacking**:
   - On SM86 (GA102), `I2FP.F32.S32` executes on the quarter-rate conversion pipe. All decode inner loops replace `I2FP` and `PRMT` with full-rate `LOP3.LUT` + `FADD` exponent insertion (`0x4b000000` / `0x49000000` / `0x47000000` / `0x45000000`, plus fused `-32` constants for Q6_K and biased signed `int8` scale conversion).
   - Both Tensor Core prefill GEMMs perform packed FP16x2 dequantization directly in registers via `PRMT` + `LOP3.LUT` + `HADD2` + `HFMA2`/`HMUL2` (`0x64006400` / `0x54005400` for Q4_K low/high nibbles without shifting; `0x64006400` / `0xe420e420` for fused `q6 - 32` in Q6_K), bypassing both `I2FP` and `F2FP.PACK_AB`.
3. **2-Stage GDDR6X Software Pipelining in Q4_K Decode**:
   - `k_matvec_q4_k`, `k_matvec_q4_k_4w`, and `k_matvec_q4_k_indexed` overlap GDDR6X fetches of super-block `i + 1` (`hdr` + `qs`) with FP32 dot-product and header arithmetic for super-block `i` inside 48 registers (40 warps/SM, 288 bytes/warp in flight).
4. **Alignment-Safe 210-Byte Q6_K Access**:
   - Because `sizeof(block_q6_K) = 210` (`210 % 4 == 2`), odd super-blocks and odd-`K/256` rows are only 2-byte aligned. Decode Q6_K uses coalesced `LDG.E.U16` and `LDG.E.S8`. Prefill `k_gemm_q6_k_hmma_sm86` uses masked 8-byte-aligned `3x LDG.E.64` (`ptr & ~7`) with `SEL` + `SHF.R.U32` extraction, cutting weight load instructions by 2.67x while staying strictly within the 210-byte block bounds on every block.
5. **Ampere Tensor Core Prefill Pipeline (`BM=64, BN=64, BK=32`)**:
   - 2-stage double-buffered `16 KB` XOR-swizzled FP16 shared memory (`c_swiz = c ^ ((r >> 1) & 3)`) gives zero bank conflicts on `STS.128` and `LDSM.16.M88.4` and achieves 4 CTAs/SM (16 warps/SM) at 64 KB carveout (`smem_cfg=17`, `regs=128`).
   - Bank-conflict-free `16 KB` XOR-swizzled SMEM epilogue transpose (`m_swiz = m ^ (((b >> 1) & 3) * 8)`) writes outputs via 128-bit coalesced `LDS.128` + `STG.E.128`.

## Files

- `sass_q4k_ext.inc` - Verified SM86 instruction encoding macros supplementing `../sass_sm86.inc` (`LOP3` 3-input LUT, `SHF.R.U32` funnel shift, negated `FFMA`, `HADD2`/`HFMA2`/`HMUL2`, `LDG.E.U8`, `LDS.64`/`STS.64`).
- `kernels_q4k_sm86.asm` - 9 decode, embedding, fused SwiGLU, and indexed MoE SM86 SASS kernels (includes `kernels_q4k_prefill_sm86.asm`).
- `kernels_q4k_prefill_sm86.asm` - 2 batched `HMMA.16816.F32.F16` Tensor Core prefill GEMM kernels (`k_gemm_q4_k_hmma_sm86`, `k_gemm_q6_k_hmma_sm86`).
- `test_q4k_bench.asm` - Standalone pure-NASM verification and benchmark binary with an embedded GGUF v3 parser, exact GGML FP64 CPU reference, 31 numerical parity tests, and chained `DEPENDENT_QMD0` throughput benchmarks.
- `ABI.md` - Complete `cbuf0` and QMD launch contract for engine integration.
- `Makefile` - Pure `nasm` + `ld -static -nostdlib` build plus offline `nvdisasm -b SM86` verification target.

## Build and Verification

```sh
make clean && make
make verify-disasm
./build/test_q4k_bench --gpu 1 --gguf /path/to/model-q4_k_m.gguf
```

Optional flags: `--test-only`, `--bench-only`, `--gpu N`.

### Binary and Disassembly Audit

- Executable: `build/test_q4k_bench` = **78 KB** (`ELF 64-bit LSB executable, x86-64, statically linked, stripped`, `ldd` reports `not a dynamic executable`).
- Raw SM86 SASS `.rodata` image: **46,592 bytes** across all 11 kernels.
- Offline disassembly check: `nvdisasm -b SM86` passes with **0 errors**.

## Numerical Parity Results (RTX 3090, GPU 1)

All **31/31 tests pass** against the exact GGML FP64 CPU reference on synthetic inputs (including odd-`K/256` 210-byte Q6_K strides, `n_blks < 4` cooperative warps, `add_res = 1`, and non-tile-aligned `B = 73`) and on real `Q4_K_M` GGUF tensors loaded verbatim to VRAM.

### Synthetic Suite (23/23 Passed)

| Kernel | Test Case | `max_abs` | `rel_l2` |
|---|---|---|---|
| `k_embed_q4_k` | `dim=1024, tok=7` | `0.000000` | `0.000000` |
| `k_embed_q6_k` | `dim=768, tok=5 (odd 210B)` | `0.000000` | `0.000000` |
| `k_matvec_q4_k` | `M=131, K=1024, res=0 / res=1` | `0.000019` / `0.000031` | `0.000000` |
| `k_matvec_q4_k_4w` | `M=128, K=768 (nblk=3<4) / K=1536 (res=1)` | `0.000017` / `0.000031` | `0.000000` |
| `k_matvec_swiglu_q4_k` | `M=128, K=1024` | `0.001953` | `0.000000` |
| `k_matvec_q6_k` | `M=131, K=768 (odd 210B), res=0 / res=1` | `0.000061` / `0.000061` | `0.000000` |
| `k_matvec_q6_k_4w` | `M=128, K=768 (nblk=3<4) / K=1536 (res=1)` | `0.000076` / `0.000122` | `0.000000` |
| `k_matvec_q4_k_indexed` | `E=8, id=5, M=128, K=1024 (weight+res)` | `0.000008` | `0.000000` |
| `k_matvec_q6_k_indexed` | `E=8, id=6, M=128, K=768 (weight+res)` | `0.000061` | `0.000000` |
| `k_gemm_q4_k_hmma_sm86` | `B=16, 32, 73(res=1), 128, 512; M=192, K=768` | `0.0997..0.1308` | `0.000306..0.000365` |
| `k_gemm_q6_k_hmma_sm86` | `B=16, 32, 73(res=1), 128, 512; M=192, K=768` | `0.4075..0.5698` | `0.000353..0.000357` |

### Real GGUF Tensors (8/8 Passed per Model)

| Model (`Q4_K_M` GGUF) | Tensor | `k_embed` (`max_abs`/`rel_l2`) | `k_matvec` / `_4w` (`max_abs`/`rel_l2`) | `k_gemm_hmma` `B=32` (`max_abs`/`rel_l2`) |
|---|---|---|---|---|
| `minicpm5-2b-q4_k_m.gguf` | Real `Q4_K` (`K=2048`) | `0.000000` / `0.000000` | `0.000000` / `0.000000` | `0.001820` / `0.000734` |
| `minicpm5-2b-q4_k_m.gguf` | Real `Q6_K` (`K=2048`) | `0.000000` / `0.000000` | `0.000000` / `0.000000` | `0.000681` / `0.000328` |
| `Qwen3-VL-32B-...-Q4_K_M.gguf` | Real `Q4_K` (`K=5120`) | `0.000000` / `0.000000` | `0.000001` / `0.000000` | `0.004386` / `0.000694` |
| `Qwen3-VL-32B-...-Q4_K_M.gguf` | Real `Q6_K` (`K=5120`) | `0.000000` / `0.000000` | `0.000000` / `0.000000` | `0.001843` / `0.000338` |

## RTX 3090 Benchmarks (GPU 1, Chained `DEPENDENT_QMD0`)

Measured on an NVIDIA GeForce RTX 3090 (GA102, 82 SMs, 936 GB/s GDDR6X peak, 71.2 TFLOP/s dense `HMMA.16816.F32.F16` peak at 1695 MHz, 300 W chassis power cap). Note that sustained long-running sweeps on the larger 14B/32B shapes trigger the 300 W software power cap (clocks throttle from 1695 MHz down to 1050-1455 MHz while GDDR6X stays at 9751 MHz).

### Decode GEMV Effective Bandwidth (GB/s)

| Shape (`M x K`, Qwen3 Layer) | `k_matvec_q4_k` | `k_matvec_q4_k_4w` | `k_matvec_swiglu_q4_k` | `k_matvec_q6_k` | `k_matvec_q6_k_4w` |
|---|---|---|---|---|---|
| `4096 x 4096` (8B Q/O) | `573.69 GB/s` (16.5 us) | `667.79 GB/s` (14.2 us) | - | `662.70 GB/s` (20.8 us) | `756.78 GB/s` (18.2 us) |
| `12288 x 4096` (8B Gate/Up) | **`764.43 GB/s`** (37.1 us) | `722.16 GB/s` (39.3 us) | **`819.53 GB/s`** (69.2 us) | **`831.17 GB/s`** (49.8 us) | `828.24 GB/s` (49.9 us) |
| `4096 x 12288` (8B Down) | `486.92 GB/s` (58.3 us) | **`759.68 GB/s`** (37.4 us) | - | `676.81 GB/s` (61.1 us) | **`828.95 GB/s`** (49.9 us) |
| `5120 x 5120` (14B/32B Q/O) | `590.87 GB/s` (25.0 us) | `666.06 GB/s` (22.2 us) | - | `670.99 GB/s` (32.1 us) | `698.45 GB/s` (30.9 us) |
| `17408 x 5120` (14B Gate/Up) | `639.47 GB/s` (78.5 us) | `601.94 GB/s` (83.4 us) | `712.08 GB/s` (140.9 us) | `783.40 GB/s` (93.4 us) | `756.61 GB/s` (96.8 us) |
| `5120 x 17408` (14B Down) | `555.35 GB/s` (90.4 us) | `637.47 GB/s` (78.8 us) | - | `634.89 GB/s` (115.3 us) | `676.27 GB/s` (108.3 us) |
| `25600 x 5120` (32B Gate/Up) | `523.69 GB/s` (141.0 us) | `488.84 GB/s` (151.1 us) | `580.24 GB/s` (254.3 us) | `720.85 GB/s` (149.3 us) | `683.59 GB/s` (157.5 us) |
| `5120 x 25600` (32B Down) | `544.87 GB/s` (135.5 us) | `459.93 GB/s` (160.6 us) | - | `617.26 GB/s` (174.4 us) | `491.66 GB/s` (218.9 us) |

### Tensor Core Prefill GEMM Effective Throughput (TFLOP/s)

| Shape (`M x K`) | Q4_K `B=32` | Q4_K `B=128` | Q4_K `B=512` | Q6_K `B=32` | Q6_K `B=128` | Q6_K `B=512` |
|---|---|---|---|---|---|---|
| `4096 x 4096` | `9.76` | `29.13` | `44.36` | `9.08` | `25.04` | `38.01` |
| `12288 x 4096` | `22.14` | `41.24` | **`57.20`** | `19.70` | `33.57` | `43.04` |
| `4096 x 12288` | `9.76` | `30.55` | `48.27` | `9.00` | `31.05` | `40.98` |
| `5120 x 5120` | `13.70` | `41.25` | **`56.46`** (peak `61.00`) | `12.51` | `36.58` | **`48.92`** (peak `49.84`) |
| `17408 x 5120` | **`29.57`** | `45.66` | `50.14` | **`24.30`** | `40.11` | `35.46` |
| `5120 x 17408` | `12.17` | `35.06` | `54.90` | `11.00` | `33.01` | `38.79` |
| `25600 x 5120` | `21.68` | `44.24` | `45.25` | `18.31` | **`40.93`** | `33.76` |
| `5120 x 25600` | `12.39` | `44.52` | `43.40` | `11.92` | `40.18` | `35.59` |
