# Qwen3.5 on SM86

This directory builds a static x86-64 Linux executable for single-file GGUF v3 text models using the Qwen3.5 dense and sparse MoE architectures. The host uses NASM and Linux syscalls. NVIDIA Ampere instructions are encoded in NASM data sections. Phase 07 supplies the read-only NVRM/UVM transport and instruction encodings.

```sh
make
make verify DISASM=/usr/local/cuda/bin/nvdisasm
build/qwen35 -m "$MODEL" --inspect
build/qwen35 -m "$MODEL" --gpu 2 --max-seq 4096 -p "Name the capital of France." --no-think -n 24
build/qwen35 -m "$MODEL" --gpu 2 --max-seq 32768 --chat --no-think
```

The GPU ordinal uses PCI bus order. The binary resolves it to the live RM ordinal before opening a device node. The rig requires ordinal 2 for this track. The Linux NVIDIA driver and matching SM86 hardware are required for inference. NASM and GNU ld build the executable. The verification target additionally uses binutils and nvdisasm.

## Inference

The loader reads tensor names, shapes, data types and offsets directly from the GGUF. It transfers the packed payload to VRAM once. GEMV and embedding kernels read F32, F16, Q8_0, Q4_K, Q5_K and Q6_K rows. The selected 35B Q4_K_M file uses Q5_K expert-down matrices. Each expert matrix starts at its own packed row stride multiplied by the output width and the selected expert ID.

Prompt processing uses chunks of up to 16 tokens. Each DeltaNet layer keeps three input samples per convolution channel and a transposed FP32 recurrent matrix per value head. Each full-attention layer keeps FP32 keys and values at absolute positions. The text RoPE path rotates the declared prefix of each head. The router projects all expert scores, selects and renormalizes top-k weights on the device. Fused expert kernels consume those IDs and weights in VRAM. The dense shared expert has its own sigmoid gate. Hardware-dependent QMDs link these operations within each chunk.

Chat accepts one user message per line. `/stats` prints the current token position, capacity, layer counts and allocated cache bytes. `/clear` resets the token position and convolution and recurrent states. Subsequent attention reads are bounded by the new position. `/quit` exits. History consists of the exact emitted token sequence, including any reasoning the model generated.

## Diagnostics

```sh
build/qwen35 -m "$MODEL" --tokenize --raw -p "Hello"
build/qwen35 -m "$MODEL" --gpu 2 --raw -p "Hello" --tokens -n 16
build/qwen35 -m "$MODEL" --gpu 2 --token 9707 --dump-logits > logits.f32
build/qwen35 -m "$MODEL" --gpu 2 --bench
python3 tests/test_model.py build/qwen35
python3 tests/test_model.py build/qwen35 --gpu 2
python3 tests/test_parity.py build/qwen35 "$MODEL" --gpu 2 --dense "$DENSE_MODEL"
python3 tests/test_chat.py build/qwen35 "$MODEL" --gpu 2 --long-tokens 4096
```

`--tokenize` emits decimal IDs without initializing a GPU. `--raw` accepts formatted text including Qwen control tokens. The default prompt format adds the user and assistant ChatML roles and opens a reasoning block. `--no-think` emits the closed reasoning prefix. `--dump-logits` writes the final prompt's FP32 logits in little-endian vocabulary order. `--prefill-chunk 1` selects token-by-token prefill for comparison. `--bench` reports elapsed nanoseconds and tokens per second for pp128, pp512, tg64 and tg128 after a warmup and a cache reset before each run.

An exact replay can supply little-endian 32-bit IDs with `--input-ids FILE`. The `--detokenize` option decodes that file without initializing a GPU.

The synthetic tests validate GGUF spans and tokenization. With a GPU argument they also compare full logits with a CPU calculation for four mixtures of expert formats, including tied router scores and nonadjacent selected experts. The parity test uses greedy IDs from the pinned llama.cpp build and the GGUF revisions listed in [the engineering report](REPORT.md).

The supported geometry uses 128-element DeltaNet states, four convolution taps, and 128- or 256-element full-attention heads. The loader checks shapes and workspace limits before uploading. It expects separate tensor entries for QKV and the recurrent gate, and separate routed gate and up tensors. This executable targets text inference. Vision, MTP and multi-file GGUF loading are outside its implemented interface.
