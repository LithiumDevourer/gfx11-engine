# Third-Party Notices

This project implements its own inference engine. Its model loaders, quantization formats, and algorithmic ideas draw on the work listed below. Aside from the single-header public-domain/MIT image decoder `src/vision/stb_image.h`, no third-party source code is vendored in this repository; these notices identify formats, papers, and reference implementations that informed the implementation.

## Vendored single-header libraries

- **`stb_image.h`** (`src/vision/stb_image.h`) — Sean Barrett et al. Single-file public domain / MIT image decoder used for vision (`--mmproj`) input decoding.
  - Project: https://github.com/nothings/stb
  - License: Public Domain / MIT

## GGUF and GGML quantization formats

- **llama.cpp / GGML** — GGUF container format and the GGML quantization family (`Q2_0`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ3_S`, `IQ4_XS`, `IQ4_NL`, `UD-Q4_K_XL`, n-gram / PLE tensors). Format semantics follow the upstream `ggml` implementations; no GGML source files are included.
  - Project: https://github.com/ggml-org/llama.cpp
  - GGUF specification: https://github.com/ggml-org/ggml/blob/master/docs/gguf.md
  - License: MIT (GGML / llama.cpp)
- **Unsloth dynamic quants** — `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL` (including Unsloth v3.5 `UD-Q4_K_XL`) quantization schemes and model cards (HuggingFace Unsloth).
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
- **Pyroclast (`AlienTekOrigin/Pyroclast`)** — Rust/HIP AMD RDNA3/RDNA4 inference engine used as a Host RAM / VRAM comparison point.
  - Project: https://github.com/AlienTekOrigin/Pyroclast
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
  - Paper: arXiv:2602.06036. https://arxiv.org/abs/2602.06036
  - Blog: https://inco.ai/blog/dflash2/
  - `QFN` DFlash-2: https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2 · https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF
  - `Qwen4-35B-A3B` DFlash-2: https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2
- **`DFly-2`** — zero-KV block-diffusion drafter architecture (`src/mtp/dfly2_loader.hpp`, `src/mtp/dfly2_runtime.cuh`).
  - Paper: arXiv:2611.34776. https://arxiv.org/abs/2611.34776
- **MTP (Multi-Token Prediction)** — Qwen4-family baked-in and standalone MTP heads.
- **`DICE`** — distribution-exact stochastic rejection sampling; own implementation in `src/mtp/dice_prng.hpp` (Philox-based counter PRNG).
- **`SAM` / `Splice` / `PfBurst` / `EVICT` / `TreeWY` / `DDTree`** — own implementation; concepts follow the published literature cited below.

## Papers and technical references

- **Ostinato** — *Low-Latency CPU–GPU MoE Inference for Local Agents.* arXiv:2611.11533. https://arxiv.org/abs/2611.11533
- **DDTree** — Liran Ringel, Yaniv Romano. *Accelerating Speculative Decoding with Block Diffusion Draft Trees.* arXiv:2604.12989. https://arxiv.org/abs/2604.12989 · https://github.com/liranringel/ddtree (MIT)
- **DForkTree** — Zheng et al. *Accelerating Speculative Decoding with Fork-Aware Block Diffusion Draft Trees.* arXiv:2611.12356. https://arxiv.org/abs/2611.12356 · https://github.com/Perseus037/DForkTree (Apache-2.0)
- **Routing the Speculation Footprint** — *Cold-tier MoE speculation footprint modeling (`src/mtp/tree_evict_v045.hpp`).* arXiv:2612.32635. https://arxiv.org/abs/2612.32635
- **Sarathi-Serve** — Amey Agrawal et al. *Taming Throughput-Latency Tradeoff in LLM Inference with Sarathi-Serve.* OSDI 2024. https://arxiv.org/abs/2403.02310
- **POD-Attention** — *Single-launch CTA-parallel decode and prefill attention co-scheduling (`src/kernels/hybrid_piggyback_v05.hip`).* arXiv:2410.18038. https://arxiv.org/abs/2410.18038
- **HeteroMoE & AdaOffload** — *Activation-count-aware heterogeneous MoE batch scheduling and adaptive offload (`src/serve/hetero_moe_batch_v05.hpp`).* arXiv:2611.40668 (https://arxiv.org/abs/2611.40668) · arXiv:2611.10219 (https://arxiv.org/abs/2611.10219)
- **Marconi & HiState** — *FLOP-aware sparse hybrid linear-attention checkpointing and 3-tier prefix cache hierarchy (`src/serve/hybrid_radix_cache_v05.hpp`).*
- **ReplaySSM** — *Zero-snapshot multi-slot lazy verification and single-launch commit for hybrid state-space models (`src/kernels/decode_v05_ms_rollback.hip`).* arXiv:2610.13778. https://arxiv.org/abs/2610.13778
- **Batched & Ragged Speculative Serving (`ForeSpark`, `DScale`, `TableTune`, `D-cut`, `CurveK`)** — *Work-conserving batched speculative decoding, zero-padding ragged packing, online step-time modeling, and confidence-based depth pruning (`src/mtp/ragged_spec_v05.hpp`).* arXiv:2611.13442 · arXiv:2609.37532 · arXiv:2610.38968 · arXiv:2607.14647 · arXiv:2612.05252
- **Splice** — *Source-cursor splice tracking for multi-hunk file-edit speculative decoding (`src/mtp/sam_splice_v04.hpp`).* arXiv:2612.09699. https://arxiv.org/abs/2612.09699
- **Self-Sampling Guess-Verify-Refine (`GVR`)** — Cheng et al. *Self-Sampling Guess-Verify-Refine: Fast and Exact Top-K Selection for Long-Context Sparse Attention.* arXiv:2612.38217. https://arxiv.org/abs/2612.38217
- **Early Reduction for Multi-GPU TP Hybrid Inference** — Samuel. *Hiding the MoE All-Reduce Behind the CPU Experts: Early Reduction for Multi-GPU Tensor-Parallel Hybrid Inference.* arXiv:2612.28329. https://arxiv.org/abs/2612.28329
- **DC-Box** — *Dual-Channel Exact Bounding-Box KV Indexing for Sparse Long-Context Attention.* arXiv:2612.17084. https://arxiv.org/abs/2612.17084
- **Tideway** — *Temporal Top-K Sparse KV Overlap & Delta-Page Fetching.* arXiv:2611.14848. https://arxiv.org/abs/2611.14848 · https://github.com/Afterglow231/Tideway
- **FlatCake** — *Flat Extent-Aligned SSD KV Layout & Coalesced P2P Gather.* arXiv:2610.38355. https://arxiv.org/abs/2610.38355
- **SSD-LLaMA** — *Layer-Wise Sequential SSD Weight Streaming.* arXiv:2609.18110. https://arxiv.org/abs/2609.18110
- **HybriMoE** — *Makespan-Equalized CPU–GPU–SSD MoE Scheduling.* arXiv:2504.05897. https://arxiv.org/abs/2504.05897
- **DualPath** — *Dual-Channel NVMe Ingress & I/O Pacing.* arXiv:2602.21548. https://arxiv.org/abs/2602.21548
- **FlashQLA** — Xi Lin, Chengruidong Zhang, Huiqiang Jiang, Xiao Li, Zekun Wang, Junda Feng, et al. *FlashQLA: Efficient Context Parallelism for Gated DeltaNet.* arXiv:2611.32039. https://arxiv.org/abs/2611.32039
- **StateQuant & BDR** — Minseok Shin. *Joint KV-Cache and Recurrent-State Quantization in Hybrid Linear-Attention LLMs* (arXiv:2611.38968, https://arxiv.org/abs/2611.38968) & BDR state quantization reference (arXiv:2610.15709, https://arxiv.org/abs/2610.15709).
- **EVICT** — Lehan Pan, Ziyang Tao, Xiao Wang, Zhimeng Zhao, Meng Wang, Yanyong Zhang. *Making Every Verified Token Count: Adaptive Verification for MoE Speculative Decoding.* arXiv:2605.00342. https://arxiv.org/abs/2605.00342
- **SAM Decoding** — *Suffix Automaton Lossless Speculative Decoding.* arXiv:2411.10666. https://arxiv.org/abs/2411.10666
- **SuffixDecoding** — *Extreme Speculative Decoding for Emerging AI Applications.* arXiv:2411.04975. https://arxiv.org/abs/2411.04975
- **TreeWY** — *Speculative Verification for Gated DeltaNet Hybrids.* arXiv:2608.20961. https://arxiv.org/abs/2608.20961
- **DICE** — *Speculative Decoding Is Less Speculative Than You Think.* arXiv:2611.27891. https://arxiv.org/abs/2611.27891
- **Tail-Replay** — *Escaping the Curse of Linear Attention in Prefix Caching for Hybrid LLMs.* arXiv:2608.30310. https://arxiv.org/abs/2608.30310
- **Fleet** — Chowdhary et al. *Fleet: Hierarchical Task-based Abstraction for Megakernels on Multi-Die GPUs.* arXiv:2604.15379. https://arxiv.org/abs/2604.15379
- **μSmith** — Yaoyao Ding, Qidong Su, Baorun Mu, Yang Hu, Zihao Ye, Caitlin Wang, et al. *μSmith: An Agentic Factory for the Fastest Specialized LLM Serving Engines.* arXiv:2612.02898. https://arxiv.org/abs/2612.02898
- **Moebius** — Shaoyu Wang, Yizhuo Liang, Jaeyong Song, Chong Li, Seo Jin Park. *Moebius: Serving Mixture-of-Expert Models with Seamless Runtime Parallelism Switch.* arXiv:2606.26607. https://arxiv.org/abs/2606.26607
- **SSD-backed sparse KV cache design references** — **Tutti** (*Making SSD-Backed KV Cache Practical for Long-Context LLM Serving*, arXiv:2605.03375), **HiSparse** (*Scaling Sparse-Attention Decoding with Hierarchical KV Cache Management*, arXiv:2608.07009), **Gandalf** (*Increasing Flash Storage Lifetime for KV Cache Offloading*, arXiv:2610.30791), and **FlashOffloading** (*Low-Latency KV Cache Offloading for Long-Context LLM Serving*, arXiv:2611.07542).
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

Thanks to the maintainers of llama.cpp/GGML, Strata, Carnelian, Pyroclast, Crimson, Unsloth, Inco AI, RadixArk, and the Qwen team for publishing formats, weights, and reference code that made a clean-room RDNA3 engine feasible.
