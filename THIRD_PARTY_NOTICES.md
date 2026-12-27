# Third-Party Notices

This project implements its own inference engine. Its model loaders, quantization formats, and algorithmic ideas draw on the work listed below. No third-party source code is vendored in this repository; these notices identify formats, papers, and reference implementations that informed the implementation.

## GGUF and GGML quantization formats

- **llama.cpp / GGML** — GGUF container format and the GGML quantization family (`Q2_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `UD-Q4_K_XL`, n-gram / PLE tensors). Format semantics follow the upstream `ggml` implementations; no GGML source files are included.
  - Project: https://github.com/ggml-org/llama.cpp
  - GGUF specification: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
  - License: MIT (GGML / llama.cpp)
- **Unsloth dynamic quants** — `UD-Q4_K_XL` quantization scheme and model cards (HuggingFace Unsloth).
  - Project: https://github.com/unslothai/unsloth
  - `Qwen4-35B-A3B-GGUF`: https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF
- **Qwen4-family model releases** — `Qwen4-35B-A3B` and `Qwen3.8-Flash-Next` weights and reference architecture definitions. Model weights are not distributed with this repository.
  - `Qwen4-35B-A3B`: https://huggingface.co/Qwen/Qwen4-35B-A3B
  - `IQ3_S` Qwen4-35B: https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF
  - Qwen3-Next / Gated DeltaNet hybrid architecture references: https://huggingface.co/Qwen/Qwen3-Next-80B-A3B-Instruct

## Reference engines

- **Carnelian** — RDNA3 inference engine used as a comparison point and source of design ideas for persistent decode kernels.
  - Project: https://github.com/android-imdad/Carnelian
- **Strata / Strata-rdna3** — inference engine used as a comparison point and reference for QFN/Qwen4 support.
  - `nicejunjie/Strata-rdna3`: https://github.com/nicejunjie/Strata-rdna3
  - Upstream Strata: https://github.com/Niko1221/Strata
- **Crimson (Maggus407/Crimson)** — Vulkan/GLSL single-card `Qwen4-35B-A3B` engine, listed for benchmark comparisons.
  - Project: https://github.com/Maggus407/Crimson
- **llama.cpp (ROCm and Vulkan backends)** — comparison baseline and source of quant-format compatibility.
- **basalt (`jesdga95/basalt`)** — bit-plane `Q8_0` `lm_head` pruning / partitioned top-k / `NVFP4` long-context reference. https://github.com/jesdga95/basalt
- **qwen4_fast (`chenwainuo/qwen4_fast`)** — `Qwen4-35B` `DFlash-2` + sustained edit verification and 1M INT4 KV reference. https://github.com/chenwainuo/qwen4_fast
- **ninfer (`Neroued/ninfer`)** — offline-calibrated `W4A4` activation smoothing reference. https://github.com/Neroued/ninfer
- **magnitude (`magnitudedev/magnitude`)** — `NVFP4` + `DFlash-2` consumer streaming reference. https://github.com/magnitudedev/magnitude
- **Valinor** — decode-side expert residency and VRAM reclamation reference ideas.
- **MFlashKV (`saladday1/Qwen4-35B-A3B-MFlashKV`)** — long-context NVMe KV I/O and prefetch-overlap design reference.
- **HKV (`ashhart/HKV`)** — coalesced sparse KV page-run reads and lazy cold-session open design reference.

## Drafters and speculative decoding

- **`DFlash-2`** — block-diffusion drafter architecture and checkpoints (Inco AI / RadixArk releases).
  - Blog: https://inco.ai/blog/dflash2/
  - `QFN` DFlash-2: https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2 · https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF
  - `Qwen4-35B-A3B` DFlash-2: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
- **MTP (Multi-Token Prediction)** — Qwen4-family baked-in and standalone MTP heads.
- **`DICE`** — distribution-exact stochastic rejection sampling; own implementation in `src/mtp/dice_prng.hpp` (Philox-based counter PRNG).
- **`SAM` / `PfBurst` / `EVICT` / `TreeWY` / `HybridSpec`** — own implementation; concepts follow the published literature cited below.

## Papers and technical references

- **Ostinato** — *Low-Latency CPU–GPU MoE Inference for Local Agents.* arXiv:2611.11533. https://arxiv.org/abs/2611.11533
- **HybridSpec** — *Throughput-Aware Speculative Decoding for Hybrid GDN–MoE Models.* arXiv:2611.04055. https://arxiv.org/abs/2611.04055
- **TreeWY** — *Speculative Verification for Gated DeltaNet Hybrids.* arXiv:2608.20961. https://arxiv.org/abs/2608.20961
- **DICE** — *Speculative Decoding Is Less Speculative Than You Think.* arXiv:2611.27891. https://arxiv.org/abs/2611.27891
- **Tail-Replay** — *Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs.* arXiv:2608.30310. https://arxiv.org/abs/2608.30310
- **FlashAttention** — Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré. *FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness.* NeurIPS 2022. https://arxiv.org/abs/2205.14135
- **Speculative decoding** — Yaniv Leviathan, Matan Kalman, Yossi Matias. *Fast Inference from Transformers via Speculative Decoding.* ICML 2023. https://arxiv.org/abs/2211.17192
- **Speculative sampling** — Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper. *Accelerating Large Language Model Decoding with Speculative Sampling.* 2023. https://arxiv.org/abs/2302.01318
- **Tree-based speculative verification** — Xupeng Miao, Gabriele Oliaro, Zhihao Zhang, et al. *SpecInfer: Accelerating Generative Large Language Model Serving with Tree-based Speculative Inference and Verification.* ASPLOS 2024. https://arxiv.org/abs/2305.09781
- **Medusa** — Tianle Cai, Yuhong Li, Zhengyang Geng, Hongwu Peng, Jason D. Lee, Deming Chen, Tri Dao. *Medusa: Simple LLM Inference Acceleration Framework with Multiple Decoding Heads.* 2024. https://arxiv.org/abs/2401.10774
- **Gated DeltaNet** — Songlin Yang, Jan Kautz, Ali Hatamizadeh. *Gated Delta Networks: Improving Mamba2 with Delta Rule.* ICLR 2025. https://arxiv.org/abs/2412.06464
- **DeltaNet** — Songlin Yang, Bailin Wang, Yu Zhang, Yikang Shen, Yoon Kim. *Parallelizing Linear Transformers with the Delta Rule over Sequence Length.* NeurIPS 2024. https://arxiv.org/abs/2406.06484
- **Hyper-Connections** — Defa Zhu, Hongzhi Huang, Zihao Huang, Yutao Zeng, Yunyao Mao, Banggu Wu, Qiyang Min, Xun Zhou. *Hyper-Connections.* 2024. https://arxiv.org/abs/2409.19606
- **NVFP4** — NVIDIA `E2M1 + UE4M3` block-scaled 4-bit format (group size 16), as used by training-native `Qwen4-35B` KV and Blackwell-era NVFP4 checkpoints.
- **Philox counter-based PRNG** — John K. Salmon, Mark A. Moraes, Ron O. Dror, David E. Shaw. *Parallel Random Numbers: As Easy as 1, 2, 3.* SC 2011.
- **PCIe peer-to-peer / all-reduce** — RCCL and `llama.cpp` HIP all-reduce implementations used as references for host-mapped ring buffers and PCIe P2P exchange.
- **ROCm / HIP documentation** — AMD ROCm runtime, HIP API, and RDNA3 (`gfx1100`) ISA / matrix-core guidance.

## Build and test dependencies

- **ROCm / HIP** — AMD ROCm runtime and compiler (`libamdhip64`, optional `hipFile` AIS P2P). Subject to the AMD ROCm license.
- **CUDA Toolkit (optional)** — used only when building the opt-in `libgx_cuda_moe.so` static expert sidecar (`dlopen`-loaded at runtime). Subject to the NVIDIA CUDA EULA.
- **Linux kernel** interfaces used: `io_uring`, `O_DIRECT`, `sysfs`, `statvfs`.

## Acknowledgements

Thanks to the maintainers of llama.cpp/GGML, Strata, Carnelian, Crimson, Unsloth, Inco AI, RadixArk, and the Qwen team for publishing formats, weights, and reference code that made a clean-room RDNA3 engine feasible.
