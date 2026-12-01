# Qwen3.5 SM86 Engineering Report (Wave 1 Baseline and Wave 2 Turbo)

## Models and Reference

The reference build on the rig is `/mnt/nvme/engines/llama-cpp/llama.cpp-inkling2-b12590-mix-d0b2b99`. Graph and math verification used `src/models/qwen35moe.cpp`, `src/models/qwen35.cpp`, `src/models/models.h`, and `ggml/src/ggml-cuda/gated_delta_net.cu`.

Both GGUF models live in `/mnt/ssd2/models/asm-llm-bench/qwen35/`:

| File | Hugging Face repository | Download revision |
| --- | --- | --- |
| Qwen3.5-35B-A3B-Q4_K_M.gguf | unsloth/Qwen3.5-35B-A3B-GGUF | bc014a17be43adabd7066b7a86075ff935c6a4e2 |
| Qwen3.5-0.8B-Q8_0.gguf | unsloth/Qwen3.5-0.8B-GGUF | 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0 |

The 35B file (`20.49 GiB`, `34.66B` parameters) contains 733 tensors: 301 `F32`, 311 `Q8_0`, 80 `Q4_K`, 40 `Q5_K`, and 1 `Q6_K`. Its embedding width is `2048`, expert count is `256` with `8` active routed experts plus `1` shared expert, FFN width is `512`, and layer schedule is `30` Gated DeltaNet + `10` Full Gated Attention layers. The 0.8B file (`763.78 MiB`, `752.39M` parameters) contains 320 tensors (`18` Gated DeltaNet + `6` Full Gated Attention layers). Both models use `64` rotary channels in a `256`-element attention head.

All Wave 2 verification and benchmarks ran on dedicated physical GPU 1 (`PCI 0000:41:00.0`, RTX 3090 24 GiB). Live `strace` confirmed `build/qwen35 --gpu 1` opened `/dev/nvidia2` exclusively. Reference CUDA runs used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1`.

## Same-Device Throughput (Wave 1 vs Wave 2 vs `llama.cpp` CUDA)

All measurements use three runs on the exact same RTX 3090 (`PCI 0000:41:00.0`), excluding model loading. Native `qwen35 --bench` includes on-device greedy argmax once per prompt for prefill and once per token for generation. Reference command: `llama-bench -ngl 99 -p 128,512 -n 64,128 -r 3`.

### Qwen3.5-35B-A3B-Q4_K_M (34.66B MoE + Gated DeltaNet)

| Workload | Wave 1 NASM/SM86 (tok/s) | `llama.cpp` CUDA (tok/s, 3 runs) | Wave 2 NASM/SM86 (tok/s, 3 runs) | Speedup vs Wave 1 | Ratio vs CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 44.66 ± 0.22 | 2,922.88 ± 112.62 | **2,436.09 ± 9.23** | **54.5x** | 0.83x |
| `pp512` | 43.82 ± 0.08 | 5,091.18 ± 30.74 | **4,150.91 ± 22.89** | **94.7x** | 0.82x |
| `tg64` | 23.49 ± 0.01 | 152.74 ± 0.19 | **210.86 ± 0.26** | **8.98x** | **1.38x (+38%)** |
| `tg128` | 22.72 ± 0.01 | 154.09 ± 0.30 | **205.99 ± 0.71** | **9.07x** | **1.34x (+34%)** |

### Qwen3.5-0.8B-Q8_0 (752.39M Dense + Gated DeltaNet)

| Workload | Wave 1 NASM/SM86 (tok/s) | `llama.cpp` CUDA (tok/s, 3 runs) | Wave 2 NASM/SM86 (tok/s, 3 runs) | Speedup vs Wave 1 | Ratio vs CUDA |
| --- | ---: | ---: | ---: | ---: | ---: |
| `pp128` | 311 | 12,588.13 ± 1,928.59 | **13,877.35 ± 71.96** | **44.6x** | **1.10x (+10%)** |
| `pp512` | 308 | 26,257.45 ± 689.43 | **21,756.86 ± 138.86** | **70.6x** | 0.83x |
| `tg64` | 81 | 415.53 ± 1.28 | **688.90 ± 15.38** | **8.5x** | **1.66x (+66%)** |
| `tg128` | 80 | 421.62 ± 0.10 | **683.54 ± 0.47** | **8.5x** | **1.62x (+62%)** |

## Wave 2 Architecture and Key Optimizations

### 1. Single-Token Decode (`23.5 -> 210.9 tok/s` on 35B, `81 -> 689 tok/s` on 0.8B)

- **Persistent Single-Submit Decode Graph (`host_device.asm`, `host_graph.asm`):** Pre-bakes all `515` chained QMDs on 35B (`215` on 0.8B) into BAR-mapped VRAM (`dec_pool`) once at initialization. Each decode step writes `token_id` and `start_pos` into mapped control state, streams 256 bytes of RoPE angles to WC VRAM, and rings BAR0 once with `INV_GLOBAL_DATA + INV_SKED` (`0` host syncs per layer).
- **Zero-`I2FP` Magic-Float Dequantization (`kernels_decode.asm`):** Replaces SM86 quarter-rate `I2FP` instructions across `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` with `LOP3.LUT` exponent insertion and `FADD` bias subtraction.
- **High-Occupancy 128-Thread Pipelined GEMV & Projection Fusion:**
  - `k_gemv_q8_1w` / `k_gemv_q8_4w`: 2-stage software-pipelined `Q8_0` GEMV fusing all 4 DeltaNet input projections (`QKV + Z + Alpha + Beta`) into 1 QMD and all 3 Full Attention projections (`Q + K + V`) into 1 QMD, achieving `~783 GB/s` aggregate across 120 QMDs.
  - `k_gemv_q6k_1w`: 2-stage pipelined `Q6_K` LM head (`248,320 x 2048` = `416.6 MB`) completing in `468.0 us` (`890.2 GB/s`, 95% of RTX 3090 peak memory bandwidth).
  - `k_gemv_q8_swiglu_1w/4w`: Fused shared-expert `Gate + Up + SwiGLU` reading `sx_norm` once.
- **Parallel Multi-Expert MoE Dispatch:** Single-QMD `k_moe_router_topk_256` top-8 selection + softmax normalization (`5.1 us`), single-QMD `k_moe_gate_up_swiglu_q4k` (`grid_y = 8`, `16.2 us/layer`, `583 GB/s`), and single-QMD `k_moe_down_q5k_accum` (`11.6 us/layer`, `497 GB/s`, direct weighted accumulation into residual `sx`).
- **Fused DeltaNet and Attention Decode Kernels:** `k_delta128_fast` (4 warps/CTA, 128-bit `LDG.E.128`/`STG.E.128`, exact Kahan softplus, `4.5 us/layer`, `889 GB/s`), `k_conv4_l2_fused` (`2.7 us/layer`), `k_qk_norm_rope_kv` (`4.6 us/layer`), `k_attn_gate_256` 4-warp FlashDecoding + sigmoid gate (`5.4 us/layer`), and 2-stage `k_argmax_fast_p1/p2` (`6.1 us`).

### 2. Batched Tensor Core Prefill (`43.8 -> 4,151 tok/s` on 35B, `308 -> 21,757 tok/s` on 0.8B)

- **Compact `CHUNK = 512` Activation Arena (`host_graph.asm`):** Allocates exact per-buffer token-major slots for `512`-token chunks while holding total 35B VRAM with 32K hybrid state to `22.00 GiB` (0.4 GiB less than Wave 1's `22.4 GiB`).
- **4-Step 8B-Aligned `Q8_0` Tensor Core GEMM (`k_gemm_q8_0_hmma_sm86`):** `64x64x32` `HMMA.16816.F32.F16` tiles, 16 KiB 2-stage XOR-swizzled double-buffered SMEM (`smem_cfg = 17`, `64 KiB` SMEM/SM, `4` CTAs/SM), and a 4-step unrolled loop (`K % 128 == 0`, `W_va % 8 == 0`) using 8-byte aligned `LDG.E.64` + 1-cycle `SHFL.BFLY` scale sharing (cutting weight loads from `10` predicated scalar/U16 `LDG`s to `3.0` `LDG`s per 32 K-cols with zero `PRMT` repack on odd steps).
- **Parallel 64-CTA `VOTE.ANY` + `POPC` Expert Bucketing (`k_moe_bucket_p1_cnt`, `k_moe_bucket_p2_scan`, `k_moe_bucket_p3_scatter`):** Atomic-free deterministic 3-stage bucketing with 1 warp per expert across 64 CTAs, warp-uniform skip when ballot mask is zero, exact 1-instruction `IMAD.WIDE` magic division for `slot // topk`, and Kogge-Stone exclusive prefix scan (`2.73 ms` total across 40 layers at `pp512`, down from `9.08 ms`).
- **Grouped MoE `Q4_K` & `Q5_K` Tensor Core GEMMs (`k_moe_grouped_q4k_hmma`, `k_moe_grouped_q5k_hmma`, `k_moe_scatter_add`):** Zero-`I2FP` FP16x2 2-stage pipelined HMMA kernels with parallel `grid_z = ceil(B/64)` token tiles, fused `silu(sgate)` in Up mode, zero-shift high-nibble `PRMT` (`0x1404`/`0x3424`) for `Q5_K` Down with fused routing-weight multiply, and deterministic 128-bit rank-ordered `k_moe_scatter_add`.
- **Prefill DeltaNet, Conv4, Full Attention, and RoPE:**
  - `k_delta_gates_precompute` + `k_delta128_prefill`: Precomputes `g` and `beta_sig` once per layer (`1.8 us/layer`), eliminating `MUFU` instructions from the `T`-loop, and processes 4 `v_cols`/warp (`16`/CTA) with 4-way batched `SHFL.BFLY` and 128-bit `v`/`out` transfers (`22.16 ms -> 18.39 ms`).
  - `k_conv4_l2_fused` 2D chunking: Splits `T` into 16-token parallel chunks (`grid_y = ceil(T/16)`) with race-free `conv_state` ownership on chunk 0 (`8.54 ms -> 1.39 ms`, 6.1x faster).
  - `k_attn_gate_256_prefill`: 4-query-per-warp shared-KV FlashAttention with 4-way batched `SHFL.BFLY`, causal fast-path bypass, and 128-bit coalesced gate/output I/O (`10.66 ms -> 5.40 ms` on 35B; `3.60 ms -> 1.92 ms` on 0.8B).
  - Cached host `rope_host` streamed via non-temporal `movntdq` to BAR-mapped WC VRAM `rope_va`, eliminating uncached sysmem stores and speeding up `k_qk_norm_rope_kv` by `3.9x` (`1.09 ms -> 0.28 ms`).

## Hardware GPU Per-Stage Latency Profiles

Measured directly via hardware 4-word 64-bit GPU nanosecond timestamps on `RELEASE0` across every QMD on GPU 1 (`PCI 0000:41:00.0`).

### 35B Single-Token Decode (`515` QMDs, `4.604 ms` GPU = `217.2 tok/s`)

| Kernel | Calls | Total GPU Time | Share | Avg / Call |
| --- | ---: | ---: | ---: | ---: |
| `k_gemv_q8_1w` | 120 | 1.902 ms | 41.3% | 15.8 us |
| `k_moe_gate_up_swiglu_q4k` | 40 | 0.647 ms | 14.1% | 16.2 us |
| `k_gemv_q6k_1w` (LM head) | 1 | 0.468 ms | 10.2% | 468.0 us |
| `k_moe_down_q5k_accum` | 40 | 0.464 ms | 10.1% | 11.6 us |
| `k_gemv_f32_4w` (router) | 40 | 0.206 ms | 4.5% | 5.1 us |
| `k_moe_router_topk_256` | 40 | 0.206 ms | 4.5% | 5.1 us |
| `k_gemv_q8_swiglu_4w` (shared) | 40 | 0.188 ms | 4.1% | 4.7 us |
| `k_rmsnorm_256` | 81 | 0.147 ms | 3.2% | 1.8 us |
| `k_delta128_fast` | 30 | 0.135 ms | 2.9% | 4.5 us |
| `k_conv4_l2_fused` | 30 | 0.082 ms | 1.8% | 2.7 us |
| `k_attn_gate_256` | 10 | 0.054 ms | 1.2% | 5.4 us |
| `k_rmsnorm_swiglu_heads` | 30 | 0.052 ms | 1.1% | 1.7 us |
| `k_qk_norm_rope_kv` | 10 | 0.046 ms | 1.0% | 4.6 us |
| `k_argmax_fast_p1` + `p2` | 2 | 0.006 ms | 0.1% | 3.0 us |

### 35B Batched Prefill `pp512` (`971` QMDs, `121.67 ms` GPU = `4,208.0 tok/s`)

| Kernel | Calls | Total GPU Time | Share | Avg / Call |
| --- | ---: | ---: | ---: | ---: |
| `k_gemm_q8_0_hmma_sm86` | 250 | 39.51 ms | 32.5% | 158.1 us |
| `k_moe_grouped_q4k_hmma` | 80 | 28.95 ms | 23.8% | 361.8 us |
| `k_delta128_prefill` | 30 | 18.39 ms | 15.1% | 613.1 us |
| `k_moe_grouped_q5k_hmma` | 40 | 16.18 ms | 13.3% | 404.6 us |
| `k_attn_gate_256_prefill` | 10 | 5.40 ms | 4.4% | 540.0 us |
| `k_gemm_f32_hmma_sm86` | 40 | 2.38 ms | 2.0% | 59.6 us |
| `k_moe_scatter_add` | 40 | 2.02 ms | 1.7% | 50.5 us |
| `k_gemv_q8_1w` (`alpha`/`beta`) | 60 | 1.87 ms | 1.5% | 31.2 us |
| `k_moe_bucket_p3_scatter` | 40 | 1.55 ms | 1.3% | 38.8 us |
| `k_conv4_l2_fused` | 30 | 1.39 ms | 1.1% | 46.4 us |
| `k_moe_bucket_p1_cnt` | 40 | 1.10 ms | 0.9% | 27.4 us |
| `k_rmsnorm_swiglu_heads` | 30 | 0.92 ms | 0.8% | 30.7 us |
| `k_rmsnorm_256` | 80 | 0.57 ms | 0.5% | 7.1 us |
| `k_moe_router_topk_256` | 40 | 0.52 ms | 0.4% | 13.1 us |
| Other (`swiglu`, `qk_rope`, `f32_4w`, `p2_scan`, `delta_gates`) | 150 | 0.91 ms | 0.7% | 6.1 us |

## Correctness, Parity, Logit Cosine, and Persistent State Verification

### Greedy Token Parity (`tests/test_parity.py`)

Exact 16/16 greedy token parity with pinned `llama.cpp` CUDA on all three reference prompts:

- `Qwen3.5-35B-A3B-Q4_K_M.gguf` (thinking): matched `16/16` input IDs and `16/16` output IDs (`Thinking Process:\n\n1.  **Identify the core question:** The user`).
- `Qwen3.5-35B-A3B-Q4_K_M.gguf` (`--no-think`): matched `18/18` input IDs and `16/16` output IDs (`The capital of France is **Paris**.`).
- `Qwen3.5-0.8B-Q8_0.gguf` (thinking): matched `16/16` input IDs and `16/16` output IDs.

### Full-Vocabulary FP32 Logit Cosine Similarity (`248,320` logits)

Compared Wave 2 (`--prefill-chunk 512`) against pinned `llama.cpp` CUDA, single-token Wave 2 decode (`--prefill-chunk 1`), and Wave 1 baseline across short (`21` tokens), medium (`172` tokens), and multi-chunk (`718` tokens) prompts:

| Model | Prompt (tokens) | Wave 2 vs `llama.cpp` CUDA | Wave 2 chunk-512 vs chunk-1 | Top-1 Argmax Match |
| --- | --- | ---: | ---: | --- |
| 0.8B Q8_0 | `chat_21` (21) | `0.998819` | `0.999999` | `90700 == 90700` (exact) |
| 0.8B Q8_0 | `raw_172` (172) | `0.999918` | `1.000000` (`0.9999997`) | `3299 == 3299` (exact) |
| 0.8B Q8_0 | `raw_718` (718) | `0.999924` | `1.000000` (`0.9999997`) | `9341 == 9341` (exact) |
| 35B Q4_K_M | `chat_21` (21) | `0.999509` | `1.000000` (`0.9999995`) | `90700 == 90700` (exact) |
| 35B Q4_K_M | `raw_172` (172) | `0.998584` | `0.999525` | `3299 == 3299` (exact) |
| 35B Q4_K_M | `raw_718` (718) | `0.999001` | `0.999271` | `9341 == 9341` (exact) |

Wave 2 vs Wave 1 baseline on `chat_21`: `0.9999985` on 0.8B and `0.9999995` on 35B.

### Synthetic Multi-Format Tests (`tests/test_model.py`)

All four quantization mixtures and GGUF/BPE/raw-control checks passed on GPU 1:

| Expert gate, up, down types | Maximum absolute logit error vs CPU |
| --- | ---: |
| `Q4_K, Q4_K, Q5_K` | `3.35e-7` |
| `Q6_K, Q8_0, Q6_K` | `1.45e-6` |
| `F32, F32, F16` | `6.27e-7` |
| `F16, F16, Q8_0` | `4.60e-7` |

### Persistent 32K Hybrid State and Peak VRAM (`tests/test_chat.py`)

- Three-turn `"cobalt orchid"` recall and replay matched all 4 output tokens at positions `[27, 53, 86, 0]`, with `/clear` properly resetting recurrent and KV state.
- Long-context prefill processed `4,137` tokens with `--max-seq 32768` and recalled `"cobalt orchid"`. Entire test (two 35B loads, multi-turn chat, replay, and 4,137-token recall) completed in `18.20 s`.
- Sampled peak VRAM on GPU 1 during the 4,137-token 32K run: **`22,524 MiB` (`22.00 GiB`)**, well under the `23.5 GiB` ceiling.

## Build and Binary Verification

- Static ELF `build/qwen35`: `304,176` bytes (`SHA-256: f18279273d63bf6020d9dcf2c5b6f4b732c14df7e8fa1ebb338fa470173f9bd0`).
- SM86 machine code image `build/sm86.bin`: `211,792` bytes (`13,237` SASS instructions, `SHA-256: 0831f5c5191a9162428394db6e1377150339c003d890a0905b785163e686c655`).
- `ldd build/qwen35`: `not a dynamic executable`; `readelf -l` confirms no `INTERP` segment.
- `/usr/local/cuda/bin/nvdisasm -b SM86 build/sm86.bin`: `0` errors.
- Static SM86 control-word scan: `0` illegal `stall >= 12 & yield == 1` instruction slots across all `13,237` instructions.

## Reproduction Commands

```sh
make clean && make verify DISASM=/usr/local/cuda/bin/nvdisasm
python3 tests/test_model.py build/qwen35 --gpu 1
python3 tests/test_parity.py build/qwen35 "$M35" --gpu 1 --dense "$M08"
python3 tests/test_chat.py build/qwen35 "$M35" --gpu 1 --long-tokens 4096
build/qwen35 --gpu 1 -m "$M35" --bench
build/qwen35 --gpu 1 -m "$M08" --bench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1
"$LLAMA_BIN/llama-bench" -m "$M35" -ngl 99 -p 128,512 -n 64,128 -r 3
"$LLAMA_BIN/llama-bench" -m "$M08" -ngl 99 -p 128,512 -n 64,128 -r 3
```
