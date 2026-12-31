# Roadmap

> **Draft — not shipped in `v0.6.0`.** Everything under "Planned" is future work and subject to change. For what is shipped and verified today, see [README.md](../README.md), [CHANGELOG.md](../CHANGELOG.md), and [BENCHMARKS.md](BENCHMARKS.md).

## Planned for `v0.6.2`

1. **`Mistral 5 Nano` (`NemoChonk-95B-A7B`):** Full optimization and release benchmarking — grouped WMMA / `hipBLASLt` layer-major prefill, fused `MXFP4` `sdot4` persistent MoE + AR epilogue, HIP-graphed `MTP`, and `DFly-2` batched candidate head + graph capture.
2. **`Muse Glimmer 1.5 30B`:** Full optimization and release benchmarking — high-bandwidth LDS-staged dense GEMV tuning (`o_proj` + `ffn_down` toward `880–904 GB/s`) and native `Q4KSoA` `DFlash-2` + `DDTree` drafting.
3. **Fixed file edits (Wave32 `WMMA` `PfBurst`):** Finalize `0-ULP` Wave32 `WMMA` `SAM + PfBurst` lossless file-edit verification.

## Planned for `v0.7.0` — Attention Speedups & Misc Uplifts *(Speculative)*

> This is a research-driven, speculative track. Every candidate below must clear RDNA3 (`gfx1100`) silicon benchmarks, `0` new VGPR spills, and `0-ULP` / `DICE`-exact (or strictly opt-in `sym_KLD <= 1e-3`) gates — items that do not deliver real end-to-end gains on hardware will be dropped.

- **Attention & long-context speedups:**
  - Barrier-free 2-phase `LeanAttention` equal-KV `LeanTiles` across all 96 CUs for single-KV-head MQA layers.
  - `BitDecoding-FP4` key-major Wave32 `__shfl_xor` FP32 softmax for 4-bit KV decode (`128K–512K`).
  - `FlashAttention-4` conditional $\tau$-slack online-softmax rescale skipping for long-context dense/MQA prefill.
  - `FlashInfer`-style static HIPGraph `ContBatch` CTA work-planning to eliminate tail stragglers across mixed-length concurrent requests.
- **Optional sub-8-bit KV cache (`sym_KLD <= 1e-3` opt-in):**
  - `Sol-Attn2` absorbed key-centroid `INT4` residuals (`iu4` WMMA on NoPE global KV layers + `--kv-dc-box` value-centroid tail compensation).
  - Optional `K8V4` (`KIVI` / `KVQuant` / MSE-only `TurboQuant`) for RoPE KV layers.
- **Speculative tree & sampling uplifts (`0-ULP` / `DICE`-exact):**
  - `S2-MoE` marginal new-expert `DDTree` node pricing, `AdaptiveSpec` lossless pre-draft budget scaling, and `Gumbo` buffer-free `DICE`-seeded Gumbel tree reranking at `T > 0`.
  - `FlashSampling` dual-mode `bp4` `Q8_0` `lm_head` sampling epilogue (eliminating multi-node logit writeback).
- **Multi-GPU P2P & Tier-4 NVMe polish:**
  - Barrier-free `TP=2` PCIe 4.0 x8 overlap (`LLBuffer` ping-pong credit ring + remote-owner-first fused comp-collective at `M=8..32` verify and `W=4096` prefill).
  - `HIGGS`/`FLUTE` `v_perm_b32` LUT optimization for Tier-4 `IQ4` kernels and `MoE-Infinity` session-local `EAM` victim caching for `T35HotRing`.

## Planned model support (future)

1. **All future `Qwen4`-family models** as they release.
2. **`Kimi K3.2-Flash` *(to be released)*:** Top next model priority (behind `Qwen4`-family releases) once `v0.6.2` ships `NemoChonk` and `Glimmer 1.5`.
3. **`Hy4.1-Flash` & `DeepSeek-V4.1-Flash`:** Live GGUF staging, full silicon parity, and release benchmarking (preview targets already compile cleanly with `0` new spills).

## Later & backlog

- **400B-class Tier-4 NVMe MoE overhaul.** Multi-NVMe weight streaming, additive dual-source DDR5 + NVMe P2P load balancing, bounded cross-layer P2P overlap, and confidence-gated cold-tier pruning for oversized `250B–400B+` models.
- **Low-ROI / optional research backlog:** opt-in `--twig-gdn` wide-tree linear-attention verifier, `Apex` `M>=8` cold-MoE split, `HipKittens` prefill wave interleaving, `FP6-LLM` slice-by-slice `Q6_K` unpack, `Token Recycling` drafter-less fallback, `SageAttention` smoothed `iu8` $QK^\top$ (strictly dense/ViT prefill only), and offline pre-packed `W4A4` prefill.

## Recently shipped (`v0.6.0`)

- **Lossless Vision (`--mmproj`):** L2-swizzled WMMA ViT (`M27`, `5.19×` faster `10 × 1080p` ViT+PF), RAII `2×16 MiB` pinned-ring staging, and `auto`/`vram`/`dram` residency modes (`0 B` persistent ViT VRAM in `dram`, 50/50 CUA HTTP 200 zero leak)
- **Single-GPU `Qwen3.8-Flash-Next` (`gfx11-qfn-tp1`):** 125B `IQ3_S` on 1× RX 7900 XTX (`59–85 tok/s`, `3.84 GiB` net host RAM drop, `0` swap)
- **`B=32` CoW Paged Continuous Batching + Hybrid GDN/QSA Radix Prefix Cache:** `1,024.1 tok/s` kernel floor (`0/512` DICE diffs), `353.6 tok/s` live HTTP peak, `93.8%` radix prefix reuse, `100%` `json_schema` validity, Sarathi `tau=256` ITL bounding
- **Wave32 `iu8` WMMA Verification & `DFlash-2 + DDTree`:** `0-ULP` Wave32 WMMA verify, `Inco AI DFlash-2`, and opt-in fork-calibrated `DDTree` inside a single static `TreeWY` HIP graph
- **Multi-TU Split Build & `0-ULP` Polish:** `GX_BUILD_SPLIT=1` + `audit_tu_split.py`, exact 4-lane `QSA_QUAD` decode scorer, low-VRAM `--pf-loan`, and in-graph `GX_KACQ()` `k_t1_prep_s50` SDMA race fix

## Earlier (`v0.2.0` – `v0.3.0`)

- **`v0.3.0`:** Improved Tier-4 NVMe weight streaming (`RssAnon` budgeting, `MTYPE_UC` VRAM victim cache + `T35HotRing`, auto-gated streaming Tier-4 prefill), `NV-KV+` batched Tier-3 NVMe KV paging (`1.48×–1.69×`), Self-Sampling `GVR` (decode + prefill), Early FP32 P2P MoE AR, `DFlash-2` graph pre-warming, opt-in `--kv-dc-box`, and Unsloth Dynamic 3.5 + `TP=1` Ostinato polish
- **`v0.2.0` / `v0.2.1`:** Non-P2P AMD HIP static expert sidecar (`--hip-moe`), zero-copy `mmap` cold experts (`--cpu-moe-mmap`), CUDA static expert sidecar (`--cuda-moe`), AVX2 CPU-MoE fallback, unified `HipFile` P2P / `io_uring` NVMe transport, and auto-sized pure-VRAM `--kv-resident`
