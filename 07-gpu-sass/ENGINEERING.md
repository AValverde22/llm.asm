# Native GGUF inference on Ampere SM86

## Model loading

The executable maps the input file once. The first four bytes select the ASMBIN v2 layout or the little-endian GGUF v2/v3 reader. Both end in the same decode and prefill graphs. GGUF loading requires no intermediate weight file.

GGUF tensor dimensions, types and data extents are checked before GPU initialization. The loader reads the declared data alignment, model dimensions, head counts, RMS epsilon, RoPE base and training context. It derives the head dimension from the embedding dimension and head count if the key length is absent. The attention kernels use 128 dimensions per head. An absent output tensor ties the head to the embeddings. Q/K normalization and QKV bias are selected from tensor presence.

The Q8_0 upload preserves all 32 signed quants and both FP16 scale bytes of each input block. A GPU row of width K contains K int8 bytes followed by K/32 contiguous FP16 scales. The loader can write directly through a CPU-mapped BAR or split the upload into groups of whole rows through the 16 MiB DMA staging allocation. Float vectors retain FP32 precision on device. F16 and F32 matrices are quantized to the Q8 execution format at load time. The Llama path reverses the GGUF Q/K row permutation for split-half RoPE.

The tokenizer builds its byte-to-ID map, decoded token offsets, special-token index and ranked merge table from the GGUF vocabulary. Byte-level pretokenization recognizes Unicode letters, numbers, whitespace, contractions and control tokens. The decoder streams the bytes associated with each generated ID. The engine supports dense byte-BPE models. SentencePiece models, sliding-window attention and extended RoPE scaling require additional architecture-specific handling.

## Kernel and loader interfaces

- `gguf_consts.inc` defines the `gt` tensor view. `src` is the checked CPU address, `cols` and `rows` are the logical dimensions, `type` is the source `ggml_type`, `rank` records presence, `dst` is the offset from the VRAM weight base, and `bytes` is the device extent. `src_stride` and `dst_stride` record bytes per row.
- `gg_emb`, `gg_fn` and `gg_out` describe the global weights. Index a layer tensor at `gg_layer_tensors + (layer * GG_LAYER_SLOTS + slot) * gt_size`. The `GG_*` slot names cover the two residual norms, Q/K norms, seven projections and three biases. Both graph builders use these offsets.
- `gg_matrix_formats[type]` is a 32-byte `gf` record with source and device block element counts and byte sizes, the row packer address, and a reserved word. Extent validation and both upload paths use these fields. A row packer receives the source in RSI, the destination in RDI and the logical width in R15. It advances both pointers and preserves RDX, R10 and callee-saved registers. Q8_0 is 32/34. Q4_K and Q6_K reserve 256/144 and 256/210 with null packers. Unsupported matrix codecs return initialization error 8. Native K-quant integration must supply the device layout and select the corresponding kernels in the QMD builder. Mixed QKV or gate/up types require separate projection dispatch or a common packed format before fusion.
- Decode uses the fused 1024-wide norm path for the small model. Other widths use a standalone RMSNorm ahead of the QKV or SwiGLU matvec. Four-warp matvec uses complete 1024-column tiles. A 128-column kernel covers half tiles. For widths outside the 256-column batched activation quantizer, prefill uses the corresponding serial kernels.
- The QMD arena reserves `7 * layers + 5` decode slots and `9 * layers + 6` batched slots, plus space for two packed chains of each kind. Each slot has a 256-byte descriptor and a 768-byte constant buffer. Decode QMDs retain 4096-byte instruction prefetch. The code allocation extends 16 KiB beyond the last kernel for the maximum batch prefetch window. This covers the gap before the next 2 MiB-aligned RoPE allocation at long contexts.

## Persistent context

The cache allocation in bytes is `2 * layers * kv_heads * max_seq * head_dim * element_bytes`. Both attention paths use the same head-major memory layout. FP16 cache entries occupy two bytes and FP32 entries four. Accumulation remains FP32. Tensor Core prefill can load FP16 keys and values directly into its shared-memory tile.

`gpu_prefill_batch(ids, n, start_pos, logits)` updates only the specified sequence interval. Each chunk advances the absolute position. RoPE and KV writes use the absolute token index, while query activations use the local chunk index. The query-dependent causal mask includes the existing prefix and the valid portion of the current chunk. Invalid positions and token IDs are rejected before submission.

Chat advances the cache after each user fragment, each emitted assistant token, and the turn terminator. A ChatML turn reserves two positions for the end token and newline. A rejected input turn leaves the KV position intact. Clearing the context resets the visible sequence length. Entries beyond that length are excluded by the causal mask.

## Verification

Build with NASM and GNU `ld` on x86-64 Linux. The following commands run the independent format/layout test, disassemble the complete instruction stream, and compare GPU output with llama.cpp. Python and the reference tools are test dependencies.

```sh
make
make test-gguf-cpu
objcopy -O binary -j .rodata build/kernels_sm86.o build/kernels.bin
nvdisasm -b SM86 build/kernels.bin >/dev/null
ldd build/asm-llm-gpu
stat -c %s build/asm-llm-gpu
python3 verify_gguf.py MODEL.gguf /path/to/llama.cpp/build/bin --long
```

The Linux x86-64 executable built on the rig is 155,024 bytes (SHA-256 `607e0145714b28545139cb311d34b2d17eded8247c3236cd8c1feb82509816f5`). GNU `ldd` reports `not a dynamic executable`. NVIDIA nvdisasm 11.5.119 on the rig and 12.8.90 offline decoded all 108,288 bytes of kernel code for SM86 without an error. A scan of all 6,768 instruction slots found zero occurrences of stall values 12 through 15 combined with the no-yield bit.

The CPU fixture covers both GGUF versions, tied and untied heads, optional norms and biases, F32/F16/Q8_0 source matrices, Llama Q/K reordering, direct and staged uploads, and malformed metadata or data extents. Twelve native weight images matched the expected bytes. Three malformed inputs were rejected. Six sparse GGUF fixtures exercise 28, 36, 40 and 64 layers at embedding widths from 1024 to 5120. Their calculated device extents matched independent totals, including tensors with file offsets above 4 GiB. These fixtures use a 256-token vocabulary and exercise parsing and layout only. With the model RoPE base of 1,000,000, the maximum absolute error against double-precision sine and cosine was 2.97e-8 across all 64 frequencies at positions 4095, 8191, 16383 and 32767.

All final GPU checks used the RTX 3090 at PCI `0000:01:00.0`, UUID `GPU-87547215-f876-fd2b-9970-f899e1cb5dd5`, with driver 610.43.02. The driver assigned this card minor 3. The selector now orders the RM card records by PCI address. A syscall trace confirmed that `--gpu 0` opened `/dev/nvidia3`. CUDA reference processes used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0`. Earlier native samples used the baseline RM ordinal at PCI `c5:00.0` and are excluded from the measurements below.

All three GGUF models matched llama-tokenize on seven prompts covering UTF-8, code, digits, whitespace and ChatML. For the greedy question “What is the capital of France?”, serial and batched prefill produced the same ID sequence as llama-cli in both FP16 and FP32 cache modes. Qwen3-0.6B ASMBIN v2 produced the same IDs with both prefill paths.

| Qwen3 model | Greedy answer | Generated IDs |
|---|---|---|
| 0.6B and 4B | `The capital of France is **Paris**.` | `785 6722 315 9625 374 3070 59604 334 13` |
| 8B | The capital of France is Paris. | `785 6722 315 9625 374 12095 13` |

Each model also matched full-transcript replay token for token on three incremental turns with FP16 KV. Each turn prefilled only its new fragment, respectively 29, 43 and 28 prompt tokens. The 0.6B answers were `OK.`, `OK.` and `7349`, with final positions 33, 80 and 114. The 4B and 8B answered `OK`, `OK` and `7349`, with positions 32, 78 and 112. In all three cases `/clear` returned the position to zero. A separate 64-position chat rejected an oversized user turn and kept the position at 16. Both `/exit` and `/quit` returned status zero.

Qwen3-8B recalled the exact access code `7349` with its needle starting at token 94. Each decode measurement below covers the three forwards following the first predicted digit.

| FP16 KV capacity | Actual prompt | Prefill ms | Prefill tok/s | Decode ms | Decode tok/s |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 4,115 | 1,975.97 | 2,082.52 | 59.07 | 50.78 |
| 16,384 | 8,210 | 4,369.19 | 1,879.06 | 75.88 | 39.53 |

Separate Qwen3-0.6B boundary runs processed 4,095 tokens with `--max-seq 4096` in 195.78 ms and 32,767 tokens with `--max-seq 32768` in 6,400.20 ms. Both requested one generated token. These synthetic capacity checks complement the 8B retrieval tests.

The 4B file came from the Qwen3-4B Q8_0 GGUF release. The 8B Q8_0 file was generated from the rig's Qwen3-8B BF16 weights. GPU inference coverage is 0.6B, 4B and 8B. The 1.7B and 14B layouts have sparse-fixture coverage. Real Llama 3 and Qwen2.5 checkpoints were unavailable for reference generation in this run. GPU decode on one-layer Qwen3, Qwen2 and Llama fixtures matched an independent NumPy calculation for both raw prompts. These fixtures exercise the 128-column kernel, optional normalization, QKV biases, and Q/K row permutation. Two vocabulary rows tied for the maximum in each fixture. The GPU selected the lower ID in each case.

### Timing method

The engine reports total model initialization time, including metadata and tokenizer processing, device initialization, upload, RoPE tables and graph construction. Prefill-only tests skip the final vocabulary projection. Decode-only tests prefill a single seed token and time exactly N subsequent forward calls with output streaming and EOS stopping disabled. Reference throughput uses `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0 llama-bench -ngl 99 -r 5 -p 128,512 -n 64,128`.

Serial prefill uses FP32 activations. Batched projections quantize the activations to Q8. Greedy ID parity is an empirical property of the tested prompts. Arbitrary prompts can diverge near tied logits.

### Five-repeat measurements on physical GPU 0

Each entry is the arithmetic mean in tokens per second. Native throughput used FP32 KV, matching the engine default. llama-bench build 10635 (`fc35562ba`) used its default FP16 KV, 99 offloaded layers and five iterations per setting. Its batch and microbatch sizes were 2048 and 512. The small-model sweep also included pp32 and tg512.

| Engine and model | pp32 | pp128 | pp512 | tg64 | tg128 | tg512 |
|---|---:|---:|---:|---:|---:|---:|
| Native 0.6B GGUF | 8,596.24 | 23,313.82 | 37,975.18 | 772.30 | 750.89 | 667.42 |
| Native 0.6B ASMBIN | 8,571.75 | 23,275.99 | 37,984.35 | 772.38 | 748.95 | 668.46 |
| llama.cpp 0.6B GGUF | 7,249.66 | 15,216.66 | 28,705.79 | 523.80 | 522.70 | 511.49 |
| Native 4B GGUF | | 3,790.17 | 4,952.31 | 167.58 | 166.49 | |
| llama.cpp 4B GGUF | | 5,683.35 | 8,061.05 | 147.63 | 147.55 | |
| Native 8B GGUF | | 1,840.34 | 2,403.77 | 97.86 | 95.04 | |
| llama.cpp 8B GGUF | | 3,645.55 | 4,689.19 | 91.17 | 91.19 | |

The 0.6B GGUF met the pp512 and tg128 targets. At tg512 it averaged 667.42 tok/s, within 0.2% of ASMBIN. Native tg128 exceeded llama.cpp by 12.8% for 4B and 4.2% for 8B. Native pp512 reached 61.4% and 51.3% of llama.cpp throughput, respectively.

| Native model | Fresh processes | Mean initialization, ms | Minimum, ms | Maximum, ms |
|---|---:|---:|---:|---:|
| 0.6B GGUF | 30 | 310.61 | 293.88 | 351.85 |
| 0.6B ASMBIN | 30 | 289.39 | 267.77 | 323.93 |
| 4B GGUF | 20 | 1,036.75 | 992.53 | 1,074.30 |
| 8B GGUF | 20 | 2,010.02 | 1,950.47 | 2,057.74 |

To reproduce a native prefill sample, run `build/asm-llm-gpu --gpu 0 -m MODEL --kv-fp32 --bench-pp 512 -n 0`. For decode use `--bench-pp 1 --bench-tg 128`. The rig retained the per-process samples, reference JSON, device-selection trace and parity transcripts under `/mnt/nvme/projects/asm-llm/wt-gguf-engine/runs/20261201T0814Z-pci-01-final/`.
