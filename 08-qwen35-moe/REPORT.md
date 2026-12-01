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
- At a 32768-token capacity, the 35B model reserves 1,342,177,280 bytes for ten full-attention layers of FP32 KV and 65,863,680 bytes for thirty DeltaNet layers including convolution history. These are calculated capacities. Actual long-context execution requires a separate test.
- The native CLI maps the NVML PCI ordering to the RM enumeration. On the measured boot, GPU 2 was PCI 0000:81:00.0 and device minor 1. Reference runs used `CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=2`.

## Reference benchmark on GPU 2

The command used `llama-bench -ngl 99 -p 128,512 -n 64,128 -r 3 -o md` with the 35B file. The reference reported 20.49 GiB of weights and 34.66 billion parameters.

| Workload | llama.cpp CUDA, tok/s | Native NASM/SM86, tok/s |
| --- | ---: | ---: |
| pp128 | 2963.25 ± 111.21 | Pending |
| pp512 | 5185.09 ± 59.24 | Pending |
| tg64 | 154.96 ± 0.59 | Pending |
| tg128 | 155.57 ± 1.04 | Pending |

## Verification history

An earlier native build loaded the real dense model on GPU 2 and generated IDs 13, 198 and 48 from input ID 9707. The dense run completed after fixing the stall between a predicate-producing compare and its dependent branch. This was an execution smoke test. A reference comparison is required to establish dense token parity.

The first 35B run on GPU 2 loaded the real Q4_K_M model and generated 16 greedy tokens from the ChatML input "Name the capital of France." The job returned status 0 and took 188.225 seconds including model startup. GPU 2 reported 21,006 MiB for this process during loading. The NASM output began "Thinking Process" and continued "Analyze the Request". The reference began "Thinking Process" and continued "Identify the core question". The generated texts diverged. The CLI run did not record its exact prompt IDs, so attribution requires an identical-ID comparison. The run preceded the softplus correction and the fused expert kernels.

New SSH and ICMP connections failed during a period of concurrent work on the rig. The existing 35B job later returned its output. The cause of the connectivity failure has not been established.

The local Linux build produced a 170,504-byte static ELF and a 96,832-byte SASS image. NVIDIA nvdisasm 12.8.90 decoded the entire image with zero errors. The ELF has no interpreter or NEEDED entries, and ldd reports "not a dynamic executable". CPU-only fixture tests cover GGUF bounds, tensor shapes, BPE merge order and raw ChatML markers. A local semantic check of the disassembly found the absolute-value operand on the wrong source of the DeltaNet softplus calculation. After the fix, CPU calculations agreed with the modeled instructions for all six expert formats, tied top-k routing, three DeltaNet steps with nonzero prior state, partial RoPE, GQA over a retained KV prefix and vocabulary argmax. These checks exclude hardware scheduling and memory-order behavior.

The tokenizer matched the Hugging Face tokenizer for 128 seeded mixed-script, NFC and ChatML examples. Decomposed Unicode text can differ from the Hugging Face tokenizer, which applies NFC. Comparison with the pinned llama.cpp tokenizer on decomposed text is pending.

Hardware checks for the final QMD chain and fused kernels, real 35B token parity after the softplus correction, three-turn recall, long context and native throughput are pending.
