# Qwen3.5 on SM86

This directory builds a static x86-64 Linux executable (`304 KB`, zero external runtime libraries) for single-file GGUF v3 text models using the Qwen3.5 dense (`0.8B`) and sparse MoE (`35B-A3B`) hybrid Gated DeltaNet + Full Gated Attention architectures. The host uses pure NASM and raw Linux syscalls. NVIDIA Ampere SM86 kernels are hand-assembled directly in NASM data sections. Phase 07 supplies the read-only NVRM/UVM transport and base SM86 instruction encodings.

```sh
make
make verify DISASM=/usr/local/cuda/bin/nvdisasm
build/qwen35 -m "$MODEL" --inspect
build/qwen35 -m "$MODEL" --gpu 1 --max-seq 4096 -p "Name the capital of France." --no-think -n 24
build/qwen35 -m "$MODEL" --gpu 1 --max-seq 32768 --chat --no-think
```

The GPU ordinal uses PCI bus order. The binary resolves it to the live RM ordinal before opening a device node. The Linux NVIDIA driver and matching SM86 hardware are required for inference. NASM and GNU ld build the executable. The verification target additionally uses binutils and `nvdisasm`.

## Architecture and Kernels

The loader reads tensor names, shapes, data types, and offsets directly from GGUF v3 and uploads packed weights to VRAM once via a 16 MiB write-combined BAR staging buffer and the GPU copy engine. The activation arena uses compact per-buffer sizing for `CHUNK = 512` tokens, keeping peak 35B VRAM at `22.00 GiB` with a full `32,768`-token persistent hybrid state.

### Single-Token Decode Engine (`211 tok/s` on 35B-A3B, `689 tok/s` on 0.8B)

- **Persistent Single-Doorbell QMD Graph:** All 40 layers plus final RMSNorm, LM head, and 2-stage GPU argmax (`515` chained QMDs on 35B; `215` on 0.8B) are pre-baked into BAR-mapped VRAM once at startup and launched with a single BAR0 doorbell ring per token (zero host-to-GPU syncs per layer).
- **Zero-`I2FP` Magic-Float Dequantization:** IEEE-754 bit-manipulation dequantization (`LOP3.LUT` + `FADD` / `HADD2`) across `Q8_0`, `Q4_K`, `Q5_K`, and `Q6_K` avoids SM86 quarter-rate `I2FP` stalls.
- **High-Occupancy Pipelined GEMV & Fused Projections:** 128-thread CTAs with 2-stage software-pipelined 128-bit/64-bit loads (`k_gemv_q8_1w/4w`, `k_gemv_q4k_1w`, `k_gemv_q6k_1w` at `890 GB/s` on the `248,320`-vocab LM head), 4-projection fused DeltaNet `QKV+Z+Alpha+Beta`, 3-projection fused Full Attention `Q+K+V`, and fused shared-expert `Gate+Up+SwiGLU`.
- **Parallel Multi-Expert MoE Dispatch:** Single-QMD `grid_y = top_k` fused `Gate+Up+SwiGLU` (`k_moe_gate_up_swiglu_q4k`) and `Down` + weighted reduction (`k_moe_down_q5k_accum`), paired with a single-QMD 256-expert top-k softmax router (`k_moe_router_topk_256`).
- **Fused Hybrid State Kernels:** Register-resident 4-warp DeltaNet recurrence (`k_delta128_fast` with Kahan softplus), fused causal 4-tap convolution + SiLU + Q/K L2-norm (`k_conv4_l2_fused`), fused Q/K RMSNorm + partial RoPE + KV cache store (`k_qk_norm_rope_kv`), and 4-warp FlashDecoding with interleaved sigmoid gating (`k_attn_gate_128/256`).

### Batched Tensor Core Prefill Engine (`4,151 tok/s` on 35B-A3B, `21,757 tok/s` on 0.8B)

- **Ampere `HMMA.16816.F32.F16` Dense GEMMs (`CHUNK = 512`):** `64x64x32` tiles with 2-stage 16 KiB XOR-swizzled bank-conflict-free shared memory (`4` CTAs/SM at `64 KiB` SMEM) and 4-step 8-byte aligned `LDG.E.64` Q8_0 loading (`k_gemm_q8_0_hmma_sm86`) plus F32 router GEMM (`k_gemm_f32_hmma_sm86`).
- **Parallel GPU Expert Bucketing + Grouped MoE HMMA:** Atomic-free 3-stage deterministic bucketing (`k_moe_bucket_p1_cnt` 64-CTA `VOTE.ANY` + `POPC` histogram, `k_moe_bucket_p2_scan` Kogge-Stone prefix sum, `k_moe_bucket_p3_scatter` 64-CTA deterministic scatter) feeding grouped Tensor Core `Q4_K` Gate/Up+SwiGLU (`k_moe_grouped_q4k_hmma`), zero-shift `Q5_K` Down (`k_moe_grouped_q5k_hmma`), and vectorized rank-ordered reduction (`k_moe_scatter_add`).
- **Prefill Recurrence, Convolution, and Attention:** Precomputed DeltaNet gates (`k_delta_gates_precompute`) with 4-column/warp batched-shuffle recurrence (`k_delta128_prefill`), 2D chunk-parallel race-free `k_conv4_l2_fused`, 4-query shared-KV `k_attn_gate_256_prefill`, and cached host RoPE generation streamed to write-combined VRAM.

## Interactive Chat and Diagnostics

Chat accepts one user message per line. `/stats` prints the current token position, capacity, layer counts, and allocated cache bytes. `/clear` resets the token position and convolution and recurrent states. Subsequent attention reads are bounded by the new position. `/quit` exits. History consists of the exact emitted token sequence, including any reasoning the model generated.

```sh
build/qwen35 -m "$MODEL" --tokenize --raw -p "Hello"
build/qwen35 -m "$MODEL" --gpu 1 --raw -p "Hello" --tokens -n 16
build/qwen35 -m "$MODEL" --gpu 1 --token 9707 --dump-logits > logits.f32
build/qwen35 -m "$MODEL" --gpu 1 --bench
python3 tests/test_model.py build/qwen35
python3 tests/test_model.py build/qwen35 --gpu 1
python3 tests/test_parity.py build/qwen35 "$MODEL" --gpu 1 --dense "$DENSE_MODEL"
python3 tests/test_chat.py build/qwen35 "$MODEL" --gpu 1 --long-tokens 4096
```

`--tokenize` emits decimal IDs without initializing a GPU. `--raw` accepts formatted text including Qwen control tokens. The default prompt format adds the user and assistant ChatML roles and opens a reasoning block. `--no-think` emits the closed reasoning prefix. `--dump-logits` writes the final prompt's FP32 logits in little-endian vocabulary order. `--prefill-chunk N` (`1..512`) overrides the prefill batch size for comparison. `--bench` reports elapsed nanoseconds and tokens per second for `pp128`, `pp512`, `tg64`, and `tg128` after a warmup and a cache reset before each run.

An exact replay can supply little-endian 32-bit IDs with `--input-ids FILE`. The `--detokenize` option decodes that file without initializing a GPU.

The synthetic tests validate GGUF spans and tokenization. With a GPU argument they also compare full logits with a CPU calculation for four mixtures of expert formats, including tied router scores and nonadjacent selected experts. The parity test checks exact greedy IDs against the pinned `llama.cpp` CUDA build and GGUF revisions documented in [REPORT.md](REPORT.md).

The supported geometry uses 128-element DeltaNet states, four convolution taps, and 128- or 256-element full-attention heads. This executable targets text inference; vision, MTP, and multi-file GGUF loading are outside its scope.
