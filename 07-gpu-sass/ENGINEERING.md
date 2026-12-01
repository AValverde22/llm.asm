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
- The QMD arena reserves `7 * layers + 5` decode slots and `9 * layers + 6` batched slots, plus space for two packed chains of each kind. Each slot has a 256-byte descriptor and a 768-byte constant buffer. Decode QMDs retain 4096-byte instruction prefetch.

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

The local Linux ELF is 155,024 bytes. GNU `ldd` reports `not a dynamic executable`. NVIDIA nvdisasm 12.8.90 decoded all 108,288 bytes of kernel code for SM86 without an error. A scan of all 6,768 instruction slots found zero occurrences of stall values 12 through 15 combined with the no-yield bit.

The CPU fixture covers both GGUF versions, tied and untied heads, optional norms and biases, F32/F16/Q8_0 source matrices, Llama Q/K reordering, direct and staged uploads, and malformed metadata or data extents. Twelve native weight images matched the expected bytes. Three malformed inputs were rejected. Six sparse GGUF fixtures exercise 28, 36, 40 and 64 layers at embedding widths from 1024 to 5120. Their calculated device extents matched independent totals, including tensors with file offsets above 4 GiB. These fixtures use a 256-token vocabulary and exercise parsing and layout only. With the model RoPE base of 1,000,000, the maximum absolute error against double-precision sine and cosine was 2.97e-8 across all 64 frequencies at positions 4095, 8191, 16383 and 32767.

On RTX 3090 GPU 0, Qwen3-0.6B matched llama-tokenize on seven prompts including UTF-8, code, digits and ChatML. Its greedy answer to “What is the capital of France?” matched llama-cli with serial and batched prefill in both cache modes. All nine generated IDs were `785 6722 315 9625 374 3070 59604 334 13`. Three incremental turns matched full-transcript replay. New prompt counts were 29, 43 and 28. The resulting KV positions were 33, 80 and 114, and the third answer was `7349`.

Initial GPU 0 checks also produced “The capital of France is **Paris**.” from Qwen3-4B and “The capital of France is Paris.” from Qwen3-8B. Both outputs matched their corresponding serial-prefill result. These runs used the official 4B Q8_0 GGUF and an 8B Q8_0 GGUF generated from the rig's Qwen3-8B BF16 weights.

### Timing method

The engine reports total model initialization time, including metadata and tokenizer processing, device initialization, upload, RoPE tables and graph construction. Prefill-only tests skip the final vocabulary projection. Decode-only tests prefill a single seed token and time exactly N subsequent forward calls with output streaming and EOS stopping disabled. Reference throughput uses `CUDA_VISIBLE_DEVICES=0 llama-bench -ngl 99 -r 5 -p 128,512 -n 64,128`.

Serial prefill uses FP32 activations. Batched projections quantize the activations to Q8. Greedy ID parity is an empirical property of the tested prompts. Arbitrary prompts can diverge near tied logits.

### GPU 0 measurements before the rig outage

All throughput values are tokens per second. The small-model row is one complete fresh-process sample from the native GGUF FP32-cache sweep. The reference rows give llama-bench's five-repeat means.

| RTX 3090 | pp32 | pp128 | pp512 | tg64 | tg128 | tg512 |
|---|---:|---:|---:|---:|---:|---:|
| Native Qwen3-0.6B GGUF | 8,153.16 | 21,499.69 | 35,491.28 | 758.06 | 759.87 | 674.10 |
| llama.cpp Qwen3-4B GGUF | | 5,711.82 | 8,037.22 | 147.60 | 147.57 | |
| llama.cpp Qwen3-8B GGUF | | 3,664.50 | 4,697.43 | 91.13 | 91.18 | |

Observed native initialization times were 302.86 to 311.72 ms for the small-model sample, 999.37 ms for 4B and 1,984.91 ms for 8B. The 4B and 8B timings are individual observations. All three load the GGUF directly. Performance and GPU results above predate the final local codec and kernel changes. The consolidated five-repeat native sweeps and the 4K and 8K needle-recall results require access to the isolated rig worktree.
