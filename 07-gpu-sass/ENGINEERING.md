# Native GGUF inference on Ampere SM86

## Model loading

The executable maps the input file once. The first four bytes select the ASMBIN v2 layout or the little-endian GGUF v2/v3 reader. Both end in the same decode and prefill graphs. GGUF loading requires no intermediate weight file.

GGUF tensor dimensions, types and data extents are checked before GPU initialization. The loader reads the declared data alignment, model dimensions, head counts, RMS epsilon, RoPE base and training context. It derives the head dimension from the embedding dimension and head count if the key length is absent. The attention kernels use 128 dimensions per head. An absent output tensor ties the head to the embeddings. Q/K normalization and QKV bias are selected from tensor presence.

The loader supports native zero-expansion upload for Q8_0, Q4_K and Q6_K matrices:

- `Q8_0` (`ggml_type = 8`, 32 elements / 34 bytes): preserves all 32 signed quants and both FP16 scale bytes of each input block. A GPU row of width K contains K int8 bytes followed by K/32 contiguous FP16 scales.
- `Q4_K` (`ggml_type = 12`, 256 elements / 144 bytes): verbatim super-block copy with zero expansion in VRAM (4.5 bpw).
- `Q6_K` (`ggml_type = 14`, 256 elements / 210 bytes): verbatim super-block copy with zero expansion in VRAM (6.56 bpw).

The loader can write directly through a CPU-mapped BAR or split the upload into groups of whole rows through the 16 MiB DMA staging allocation. Float vectors retain FP32 precision on device. F16 and F32 matrices are quantized to the Q8 execution format at load time. The Llama path reverses the GGUF Q/K row permutation for split-half RoPE. Preserving native K-quant super-blocks allows 14B and 32B `Q4_K_M` models to run on a single 24 GiB GPU alongside an FP16 KV-cache.

The tokenizer builds its byte-to-ID map, decoded token offsets, special-token index and ranked merge table from the GGUF vocabulary. Byte-level pretokenization recognizes Unicode letters, numbers, whitespace, contractions and control tokens. The decoder streams the bytes associated with each generated ID. The engine supports dense byte-BPE models. SentencePiece models, sliding-window attention and extended RoPE scaling require additional architecture-specific handling.

## Kernel and loader interfaces

- `gguf_consts.inc` defines the `gt` tensor view. `src` is the checked CPU address, `cols` and `rows` are the logical dimensions, `type` is the source `ggml_type`, `rank` records presence, `dst` is the offset from the VRAM weight base, and `bytes` is the device extent. `src_stride` and `dst_stride` record bytes per row.
- `gg_emb`, `gg_fn` and `gg_out` describe the global weights. Index a layer tensor at `gg_layer_tensors + (layer * GG_LAYER_SLOTS + slot) * gt_size`. The `GG_*` slot names cover the two residual norms, Q/K norms, seven projections and three biases. Both graph builders use these offsets.
- `gg_matrix_formats[type]` is a 32-byte `gf` record with source and device block element counts and byte sizes, the row packer address, and a reserved word. Extent validation and both upload paths use these fields. A row packer receives the source in RSI, the destination in RDI and the logical width in R15. It advances both pointers and preserves RDX, R10 and callee-saved registers. `Q8_0` uses `32/34`, `Q4_K` uses `256/144` (`pack_q4k_row`), and `Q6_K` uses `256/210` (`pack_q6k_row`). Unsupported matrix codecs return initialization error 8.
- Mixed-quant per-tensor dispatch in `gpu_model.asm` inspects each tensor's `gt.type` individually (`Q8_0`, `Q4_K` or `Q6_K`), supporting real `Q4_K_M` checkpoints that mix `Q4_K` and `Q6_K` inside the same transformer block (for example `Q/K/O/Gate/Up` in `Q4_K` with `V`, `Down`, embeddings and LM head in `Q6_K`). When `Q`, `K` and `V` share the same quant class (`Q8_0` or `Q4_K`), they execute as a fused QKV projection. When `V` differs from `Q` and `K`, the graph splits `Q+K` and `V` cleanly and writes directly into `PQKV` via the optional `ldY` output stride (`c0[0x190]`). Likewise, `Gate+Up` fuses when both share `Q8_0` or `Q4_K` and dispatches separate projections plus SwiGLU (`k_swiglu_vec` in decode, `k_swiglu_batch_f32` in prefill) on mixed layers.
- `Q8_0` decode uses the fused 1024-wide norm path for the small model and standalone RMSNorm ahead of QKV/SwiGLU matvec at other widths. Four-warp matvec covers 1024-column tiles and a 128-column kernel covers half tiles.
- `Q4_K` and `Q6_K` decode (`q4k/kernels_q4k_dp4a_sm86.asm`) quantizes activations on device to `Q8_1` (`int8` quants in `GMOD_VA_PX_Q8` and `{f32 d_x, f32 s_x8}` block metadata in `GMOD_VA_PX_SC`, reusing prefill scratch with zero extra VRAM) via 1024-thread fused `k_rmsnorm_q8_1` and `k_quant_q8_1_vec`. Projections run 2-stage ping-pong INT8 `IDP.4A.S8.S8` (`dp4a`) kernels (`k_matvec_q4_k_q8_1`, `k_matvec_q4_k_q8_1_4w`, `k_matvec_swiglu_q4_k_q8_1`, `k_matvec_q6_k_q8_1`, `k_matvec_q6_k_q8_1_4w`) at 48 registers per thread. Switching K-quant decode from FP32 dequantization to `dp4a` cuts inner-loop instruction count by ~2.5x, shrinks activation traffic 4x (fitting `K = 25,600` in L1), and avoids power-limit clock throttling under the 300 W GPU cap.
- `Q8_0` batched prefill (`kernels_prefill_sm86.asm`) runs IMMA (`IMMA.16832.S8.S8`) Tensor Core kernels with a dynamic patch table (`bp_patches`, 2,048 entries). The tile selector chooses `k_gemm_imma_16x16_sk4_q8_0` for `B <= 32` or `(M <= 1024 && B <= 192)`, `k_gemm_imma_64x128_q8_0` (`BM=64, BN=128, BK=64`, 30 KiB 2-stage shared memory, 128 registers, hybrid Magic-Float + `I2F_S32` epilogue, 16 KiB XOR-swizzled `STG.E.128` store) for `B > 64 && (M/64)*(B_pad/128) >= 40`, and L2-swizzled `k_gemm_imma_q8_0` (`64x64`, `ctaid.x=bn, ctaid.y=bm`) otherwise. For widths outside the 256-column batched activation quantizer, prefill falls back to serial decode kernels.
- `Q4_K` and `Q6_K` batched prefill (`q4k/kernels_q4k_prefill_sm86.asm`) runs `k_gemm_q4_k_hmma_sm86` and `k_gemm_q6_k_hmma_sm86` (`64x64` `HMMA.16816.F32.F16` with on-the-fly FP32-to-FP16 activation conversion, optional `ldY` stride at `c0[0x190]`, and L2 CTA swizzle at `c0[0x194]`), paired with `k_embed_batch_q4_k`, `k_embed_batch_q6_k`, `k_rmsnorm_batch_f32`, `k_swiglu_batch_f32`, and FP32-output causal GQA variants (`k_causal_gqa_*_outf32`).
- The QMD arena reserves `14 * layers + 8` decode slots and `14 * layers + 8` batched slots, plus space for two packed chains of each kind. This covers 40-layer (14B, 385 QMDs) and 64-layer (32B, 613 QMDs) models with split mixed-quant projections. Each slot has a 256-byte descriptor and a 768-byte constant buffer. Decode QMDs use 8 KiB instruction prefetch and batched QMDs use 16 KiB prefetch. The code allocation extends 16 KiB beyond the last kernel to cover the maximum prefetch window before the next 2 MiB-aligned RoPE allocation.

## Persistent context

The cache allocation in bytes is `2 * layers * kv_heads * max_seq * head_dim * element_bytes`. Both attention paths use the same head-major memory layout. FP16 cache entries occupy two bytes and FP32 entries four. Accumulation remains FP32. Tensor Core prefill loads FP16 keys and values directly into its shared-memory tile.

`gpu_prefill_batch(ids, n, start_pos, logits)` updates only the specified sequence interval. Each chunk advances the absolute position. RoPE and KV writes use the absolute token index, while query activations use the local chunk index. The query-dependent causal mask includes the existing prefix and the valid portion of the current chunk. Invalid positions and token IDs are rejected before submission.

Chat advances the cache after each user fragment, each emitted assistant token, and the turn terminator. A ChatML turn reserves two positions for the end token and newline. A rejected input turn leaves the KV position intact. Clearing the context resets the visible sequence length. Entries beyond that length are excluded by the causal mask.

## Verification

Build with NASM and GNU `ld` on x86-64 Linux. The following commands run the independent format/layout test, disassemble the complete instruction stream, verify standalone K-quant kernels, and compare GPU output with llama.cpp. Python and the reference tools are test dependencies.

```sh
make clean && make
make test-gguf-cpu
objcopy -O binary -j .rodata build/kernels_sm86.o build/kernels.bin
nvdisasm -b SM86 build/kernels.bin >/dev/null
ldd build/asm-llm-gpu
stat -c %s build/asm-llm-gpu
make -C q4k clean && make -C q4k && make -C q4k verify-disasm
./q4k/build/test_q4k_bench --gpu 0 --test-only
python3 verify_gguf.py MODEL.gguf /path/to/llama.cpp/build/bin --long
```

The Linux x86-64 executable built on the rig is 270,992 bytes (SHA-256 `42291fd62342ab83261e3ca35ec18f6083ee0bfb74383f772b400ddf1681af6a`). GNU `ldd` reports `not a dynamic executable`, and `readelf -lW` confirms `PT_GNU_STACK` is explicit `RW` (`-z noexecstack`) on both `build/asm-llm-gpu` and `q4k/build/test_q4k_bench`. NVIDIA `nvdisasm` 11.5.119 decoded all 220,160 bytes of integrated kernel code (13,760 instruction slots, including Q8_0, Q4_K, Q6_K, dp4a and HMMA/IMMA prefill kernels) for SM86 with zero errors. Static scans across all 13,760 instruction slots found zero occurrences of stall values 12 through 15 combined with the no-yield bit and zero unwaited XU (`MUFU`/`I2F`/`F2I`) write-barrier reuses. The standalone `q4k/test_q4k_bench --gpu 0 --test-only` suite passed 23/23 kernel parity checks against FP64 GGML references (`nvdisasm -b SM86` 0 errors across 47,104 bytes).

The CPU fixture covers both GGUF versions, tied and untied heads, optional norms and biases, F32/F16/Q8_0/Q4_K/Q6_K source matrices, Llama Q/K reordering, direct and staged uploads, and malformed metadata or data extents. Fourteen native weight images matched the expected bytes. Three malformed inputs were rejected. Eight sparse GGUF fixtures exercise 28, 36, 40 and 64 layers (both uniform Q8_0 and mixed Q4_K/Q6_K) at embedding widths from 1024 to 5120. Their calculated device extents matched independent totals, including tensors with file offsets above 4 GiB. With the model RoPE base of 1,000,000, the maximum absolute error against double-precision sine and cosine was 2.97e-8 across all 64 frequencies at positions 4095, 8191, 16383 and 32767.

All final GPU checks used the RTX 3090 (24 GiB VRAM, 300 W power cap) at PCI `0000:01:00.0`, UUID `GPU-87547215-f876-fd2b-9970-f899e1cb5dd5`, with driver 610.43.02. The PCI-sorted NVRM selector opens `/dev/nvidia3` for `--gpu 0`. CUDA reference processes used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`.

All five GGUF models (`0.6B Q8_0`, `4B Q8_0`, `8B Q8_0`, `14B Q4_K_M`, `32B Q4_K_M`) matched `llama-tokenize` on seven prompts covering UTF-8, code, digits, whitespace and ChatML. For the greedy question "What is the capital of France?", serial and batched prefill produced the exact same ID sequence as `llama-cli` in both FP16 and FP32 cache modes. `Qwen3-0.6B` ASMBIN v2 produced the same IDs with both prefill paths.

| Qwen3 model | Quant | Greedy answer | Generated IDs |
|---|---|---|---|
| 0.6B, 4B and 32B | Q8_0 / Q4_K_M | `The capital of France is **Paris**.` | `785 6722 315 9625 374 3070 59604 334 13` |
| 8B and 14B | Q8_0 / Q4_K_M | `The capital of France is Paris.` | `785 6722 315 9625 374 12095 13` |

On a 32-token greedy prompt ("Explain in two sentences what a GPU warp is.") with FP16 KV-cache:

- `Qwen3-32B-Q4_K_M` matched `llama-cli` on 32/32 generated tokens verbatim.
- `Qwen3-14B-Q4_K_M` matched 10/32 prefix tokens before a phrasing divergence and generated a coherent 32-token technical explanation.

Each of the five models matched full-transcript replay token for token on three incremental turns with FP16 KV. Each turn prefilled only its new fragment (29, 43 and 28 prompt tokens). `0.6B` answered `OK.`, `OK.` and `7349` (positions 33, 80 and 114). `4B`, `8B`, `14B Q4_K_M` and `32B Q4_K_M` answered `OK`, `OK` and `7349` (positions 32, 78 and 112). In all cases `/clear` returned the position to zero.

Long-context needle retrieval with FP16 KV-cache recovered the exact access code `7349`:

| Model | FP16 KV capacity | Actual prompt | Prefill ms | Prefill tok/s | Decode ms (3 tok) | Decode tok/s |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3-8B Q8_0 | 8,192 | 4,115 | 1,975.97 | 2,082.52 | 59.07 | 50.78 |
| Qwen3-8B Q8_0 | 16,384 | 8,210 | 4,369.19 | 1,879.06 | 75.88 | 39.53 |
| Qwen3-14B Q4_K_M | 8,192 | 4,115 | 2,883.22 | 1,427.22 | 69.01 | 43.47 |
| Qwen3-14B Q4_K_M | 16,384 | 8,210 | 6,712.06 | 1,223.17 | 89.07 | 33.68 |
| Qwen3-32B Q4_K_M | 4,608 | 4,061 | 6,208.41 | 654.11 | 150.47 | 19.94 |

Peak GPU 0 VRAM usage measured via `nvidia-smi` at `--kv-fp16 --max-seq 4096`:

- `Qwen3-14B-Q4_K_M.gguf` (8.38 GiB file, 40 layers, 385-QMD graph): **9,364 MiB** peak VRAM.
- `Qwen3-32B-Q4_K_M.gguf` (18.40 GiB file, 64 layers, 613-QMD graph): **20,060 MiB** peak VRAM (leaving >4.4 GiB headroom inside 24,576 MiB).

### Timing method

The engine reports total model initialization time, including metadata and tokenizer processing, device initialization, upload, RoPE tables and graph construction. Prefill-only tests skip the final vocabulary projection. Decode-only tests prefill a single seed token and time exactly N subsequent forward calls with output streaming and EOS stopping disabled. Reference throughput uses `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 llama-bench -ngl 99 -r 5 -p 128,512 -n 64,128` (plus `-p 32 -n 512` for `0.6B`).

Serial prefill uses FP32 activations. Batched Q8_0 projections quantize activations to Q8; batched K-quant projections convert FP32 activations to FP16 on the fly inside HMMA GEMMs. Greedy ID parity is an empirical property of the tested prompts; arbitrary prompts can diverge near tied logits.

### Five-repeat measurements on physical GPU 0

Each entry is the arithmetic mean across five runs in tokens per second. Native Q8_0 throughput used `--kv-fp32` (default) and native Q4_K_M throughput used `--kv-fp16 --max-seq 4096`. `llama-bench` build 10635 (`fc35562ba`) used its default FP16 KV, 99 offloaded layers, batch 2048, microbatch 512 and five iterations per setting.

| Engine and model | pp32 | pp128 | pp512 | tg64 | tg128 | tg512 |
|---|---:|---:|---:|---:|---:|---:|
| Native 0.6B Q8_0 GGUF | 8,193.68 | 22,738.73 | 44,747.26 | 780.71 | 757.74 | 670.95 |
| Native 0.6B Q8_0 ASMBIN | 8,585.87 | 22,778.94 | 44,740.63 | 775.47 | 756.69 | 670.22 |
| llama.cpp 0.6B Q8_0 GGUF | 7,234.19 | 15,128.58 | 28,630.45 | 521.74 | 518.65 | 507.43 |
| Native 4B Q8_0 GGUF | | 6,839.73 | 9,680.88 | 168.15 | 166.83 | |
| llama.cpp 4B Q8_0 GGUF | | 5,719.39 | 7,999.85 | 147.28 | 147.17 | |
| Native 8B Q8_0 GGUF | | 4,555.30 | 4,846.76 | 98.03 | 94.71 | |
| llama.cpp 8B Q8_0 GGUF | | 3,660.15 | 4,645.98 | 90.97 | 91.00 | |
| Native 14B Q4_K_M GGUF | | 1,740.59 | 1,729.27 | 70.94 | 68.89 | |
| llama.cpp 14B Q4_K_M GGUF | | 2,227.50 | 2,641.21 | 71.70 | 71.37 | |
| Native 32B Q4_K_M GGUF | | 733.44 | 733.79 | 30.29 | 29.75 | |
| llama.cpp 32B Q4_K_M GGUF | | 1,016.01 | 1,160.62 | 31.85 | 31.76 | |

Highlights versus `llama.cpp` CUDA on GPU 0:

- **Q8_0 models (0.6B, 4B, 8B):** The native engine beats `llama.cpp` on every measured prefill and decode setting. With `k_gemm_imma_64x128_q8_0` and L2-swizzled `64x64`, `0.6B pp512` increased to 44,747 tok/s (+56.3% vs `llama.cpp`), `4B pp128`/`pp512` increased 1.80x/1.95x to 6,840 / 9,681 tok/s (+19.6% / +21.0% vs `llama.cpp`), and `8B pp128`/`pp512` increased 2.48x/2.02x to 4,555 / 4,847 tok/s (+24.5% / +4.3% vs `llama.cpp`). Decode remains ahead across all three models (+46.1% on `0.6B`, +13.4% on `4B`, +4.1% on `8B` at `tg128`).
- **Q4_K_M models (14B, 32B):** Native `dp4a` decode reaches 70.94 / 68.89 tok/s on `14B` (98.9% / 96.5% of `llama.cpp`) and 30.29 / 29.75 tok/s on `32B` (95.1% / 93.7% of `llama.cpp`). Batched `HMMA.16816.F32.F16` prefill sustains ~51 TFLOP/s on `14B` (1,729 tok/s `pp512`, 65.5% of `llama.cpp` INT8-tc/dp4a) and ~48 TFLOP/s on `32B` (734 tok/s `pp512`, 63.2% of `llama.cpp`).

| Native model | Fresh processes | Mean initialization, ms | Minimum, ms | Maximum, ms |
|---|---:|---:|---:|---:|
| 0.6B Q8_0 GGUF | 30 | 324.95 | 296.43 | 524.26 |
| 0.6B Q8_0 ASMBIN | 30 | 315.04 | 281.92 | 647.36 |
| 4B Q8_0 GGUF | 20 | 1,076.45 | 1,055.60 | 1,102.97 |
| 8B Q8_0 GGUF | 20 | 2,034.08 | 2,010.99 | 2,070.48 |
| 14B Q4_K_M GGUF | 20 | 2,282.12 | 2,242.41 | 2,380.64 |
| 32B Q4_K_M GGUF | 20 | 5,187.73 | 4,958.18 | 5,280.38 |

To reproduce a native Q8_0 prefill sample, run `build/asm-llm-gpu --gpu 0 -m MODEL --kv-fp32 --bench-pp 512 -n 0`. For K-quant models with 4K FP16 KV-cache, run `build/asm-llm-gpu --gpu 0 -m MODEL --kv-fp16 --max-seq 4096 --bench-pp 512 -n 0` (or `--bench-pp 1 --bench-tg 128` for decode). Raw per-process samples and `llama-bench` JSON output are saved on the rig under `/mnt/nvme/projects/asm-llm/w2-dense-q4k/runs/20261201-final-gpu0/`.
