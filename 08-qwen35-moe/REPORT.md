# Track C engineering report

## Models and reference

The reference tree on the rig was `/mnt/nvme/engines/llama-cpp/llama.cpp-inkling2-b12590-mix-d0b2b99`. Its benchmark binary identified its build as `unknown (0)`. The source directory has no Git metadata. The graph comparison used `src/models/qwen35moe.cpp`, `src/models/qwen35.cpp`, `src/models/models.h` and `ggml/src/ggml-cuda/gated_delta_net.cu`.

Both models were downloaded with the rig's Hugging Face CLI into `/mnt/ssd2/models/asm-llm-bench/qwen35/`.

| File | Hugging Face repository | Download revision |
| --- | --- | --- |
| Qwen3.5-35B-A3B-Q4_K_M.gguf | unsloth/Qwen3.5-35B-A3B-GGUF | bc014a17be43adabd7066b7a86075ff935c6a4e2 |
| Qwen3.5-0.8B-Q8_0.gguf | unsloth/Qwen3.5-0.8B-GGUF | 6ab461498e2023f6e3c1baea90a8f0fe38ab64d0 |

The 35B file contains 733 tensors. The directory contains 301 F32 tensors, 311 Q8_0 tensors, 80 Q4_K tensors, 40 Q5_K tensors and one Q6_K tensor. The 0.8B file contains 320 tensors. The 35B embedding width is 2048, the expert count is 256, eight experts are active, and the shared and routed FFNs each have width 512. Both models use 64 rotary channels in a 256-element attention head.

## Implementation details

- The GGUF stores ordinary RMSNorm multipliers and the negative exponentiated state coefficient. The graph multiplies by both directly.
- The reference computes the DeltaNet correction from the decayed prediction. Each column updates as `delta = beta * (v - exp(g) * dot(old_state, k))`, followed by `new_state = exp(g) * old_state + k * delta`. Its output is `dot(new_state, q) / sqrt(head_width)`. Q and K use the reciprocal square root of their sum of squares plus epsilon.
- The full-attention projection interleaves Q and gate per head. The output applies the sigmoid gate after causal GQA. The model's text MRoPE position is identical on each positional axis.
- At a 32768-token capacity, the 35B model reserves 1,342,177,280 bytes for ten full-attention layers of FP32 KV and 65,863,680 bytes for thirty DeltaNet layers including convolution history. The recurrent allocation is independent of sequence capacity.
- The native CLI maps the NVML PCI ordering to the RM enumeration. On the measured boot, GPU 2 was PCI 0000:81:00.0 and device minor 1. The live native process had `/dev/nvidia1` as its sole card device node. Reference runs used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`.

## Same-device throughput

GPU 2 was a 24 GiB RTX 3090 running driver 610.43.02 at a 300 W power limit, with a PCIe 3.0 x16 link. The reference command was `llama-bench -ngl 99 -p 128,512 -n 64,128 -r 3 -o md`. The native command was `qwen35 --gpu 2 -m "$MODEL" --bench`. Both used the same 20.49 GiB, 34.66-billion-parameter GGUF. The timers exclude model loading.

| Workload | llama.cpp CUDA, tok/s (three runs) | Native NASM/SM86, tok/s (three runs) | Native mean elapsed, s |
| --- | ---: | ---: | ---: |
| pp128 | 2963.25 ± 111.21 | 44.66 ± 0.22 | 2.8662 |
| pp512 | 5185.09 ± 59.24 | 43.82 ± 0.08 | 11.6833 |
| tg64 | 154.96 ± 0.59 | 23.49 ± 0.01 | 2.7245 |
| tg128 | 155.57 ± 1.04 | 22.72 ± 0.01 | 5.6329 |

Native prefill uses 16-token chunks, parallel GEMV per token, and ordered per-layer recurrence. It uses one 32-thread block per output row. Routed projections dequantize weights while multiplying them with FP32 activations. The gap is largest for prefill. Each backend samples the vocabulary for its synthetic benchmark inputs with its own pseudorandom generator. The native values are the mean and sample standard deviation of three process runs. The native timings include greedy selection on device, once per prompt for prefill and once per token for generation.

## 35B greedy parity

The native 35B run and the pinned CUDA reference generated the same 16 greedy IDs for "Name the capital of France." The pinned tokenizer and native tokenizer produced the same 16 ChatML input IDs. A reference harness called `llama_decode` with `n_gpu_layers=99`, processed those exact inputs, then selected the maximum logit after each step. The pinned `llama-cli` produced the same text. This test followed the correction to the absolute-value operand in DeltaNet softplus.

```text
Input:  248045 846 198 657 279 6511 314 9338 13 248046 198 248045 74455 198 248068 198
Output: 90700 8340 25 271 16 13 220 2972 27382 1386 279 6007 3296 64700 561 1156
```

```text
Thinking Process:

1.  **Identify the core question:** The user
```

The dense 0.8B Q8_0 model also matched all 16 reference IDs from the same prompt. The first-step logit comparison used every FP32 element in each 248,320-entry vocabulary. The native path multiplies dequantized weights by FP32 activations.

| Model | Greedy IDs matched | Logit cosine similarity | Logit RMSE | Maximum absolute logit error |
| --- | ---: | ---: | ---: | ---: |
| 35B Q4_K_M | 16/16 | 0.998179 | 0.140755 | 0.880879 |
| 0.8B Q8_0 | 16/16 | 0.998686 | 0.134163 | 0.681121 |

With the closed reasoning prefix (`--no-think`), native and reference also matched all 16 generated tokens. Both began "The capital of France is **Paris**." Native token-at-a-time prefill and 16-token chunked prefill returned identical IDs on this case.

The versioned parity test contains the exact input and output IDs obtained from the reference for each model.

## Persistent hybrid state

On GPU 2, the three-turn test stored "cobalt orchid", asked an intervening arithmetic question, then requested the original phrase. The three positions were 27, 53 and 86 tokens. The model returned "cobalt orchid" in four tokens. Replaying the serialized prefix in one fresh process reproduced all four answer IDs. Clearing the session reset the position to zero, and repeating the first turn reproduced its original answer and position. The cache held thirty convolution and recurrent states and ten full-attention KV pairs.

With `--max-seq 32768`, the model recalled the same secret after a 2,091-token prompt and again after a 4,137-token prompt. The final build used a sampled peak of 22,416 MiB on GPU 2 during the 4,137-token test. The 32,768-token cache was allocated in full. The longest evaluated input was 4,137 tokens.

## Weight upload

Timing the 0.8B upload isolated 7.10 s of CPU copying into the previous host-memory staging buffer and 0.06 s in the copy engine. Mapping a 16 MiB VRAM staging buffer through the PCI BAR reduced those times to 0.10 s and 0.02 s. The copy engine moves each staged chunk to its final packed weight offset. QMD descriptors also use write-combined mapped VRAM. An end-to-end 35B process including model load, prompt, 16 generated tokens and shutdown took 6.12 s. The preceding build took 200.32 s for the same input and output.

## Build and kernel verification

The Linux build produced a 170,552-byte static ELF and a 96,832-byte instruction image. NVIDIA nvdisasm 12.8.90 decoded the entire image with zero errors. The ELF has no interpreter or NEEDED entries, and ldd reports "not a dynamic executable". Fixture tests cover GGUF bounds, tensor shapes, BPE merge order and raw ChatML markers.

Four complete synthetic MoE graphs ran on GPU 2, with nonadjacent active experts and tied scores. The largest absolute logit differences from the CPU calculation are listed below.

| Expert gate, up, down types | Maximum absolute logit error |
| --- | ---: |
| Q4_K, Q4_K, Q5_K | 2.38e-7 |
| Q6_K, Q8_0, Q6_K | 1.36e-6 |
| F32, F32, F16 | 6.27e-7 |
| F16, F16, Q8_0 | 4.60e-7 |

A CPU semantic check also exercised three DeltaNet steps with nonzero prior state, partial RoPE, grouped-query attention over a retained KV prefix, and vocabulary argmax. The tokenizer matched Hugging Face for 128 seeded mixed-script, NFC and ChatML examples. On a mixed decomposed and precomposed sample, native and pinned llama.cpp tokenization matched on all ten IDs. Hugging Face applies NFC and can return different IDs for decomposed text.

## Integration and reproduction

Track C builds inside `08-qwen35-moe/`. Its Makefile reads Phase 07 transport and encoding files and shared syscall and BPE sources. The rig copy lives in `/mnt/nvme/projects/asm-llm/wt-qwen35-moe/08-qwen35-moe/`. The verified default binary is `build/qwen35`. Raw comparison IDs, reference harness source, logits and benchmark logs are in `build/final/` there. The official executables for the comparison are in the pinned reference tree's `build/bin/`.

```sh
make verify DISASM=/usr/local/cuda/bin/nvdisasm
python3 tests/test_model.py build/qwen35 --gpu 2
python3 tests/test_parity.py build/qwen35 "$MODEL" --gpu 2 --dense "$DENSE_MODEL"
python3 tests/test_chat.py build/qwen35 "$MODEL" --gpu 2 --long-tokens 4096
build/qwen35 --gpu 2 -m "$MODEL" --bench
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2
"$LLAMA_BIN/llama-cli" -m "$MODEL" -ngl 99 --temp 0 --single-turn -n 16 -p 'Name the capital of France.'
"$LLAMA_BIN/llama-bench" -m "$MODEL" -ngl 99 -p 128,512 -n 64,128 -r 3 -o md
```

The measured ELF SHA-256 was `7434562c1662ec25056984ddf5a5e005c94e546193bc84bfec88d225e7794676`. The SM86 image SHA-256 was `7f734452e8ccc70680951c4c5b96e2e7b7488d5c9d7d616a41071fcf593a08fa`.
