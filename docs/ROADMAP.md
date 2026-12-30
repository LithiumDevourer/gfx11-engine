# Roadmap

> **Draft — not shipped in `v0.3.0`.** Everything under "Planned" is future work and subject to change. For what is shipped and verified today, see [README.md](../README.md), [CHANGELOG.md](../CHANGELOG.md), and [BENCHMARKS.md](BENCHMARKS.md).

## Planned — next major release

The work originally planned across `v0.3.5`–`v0.5.5` is being rolled into one major update (alongside planned new model families below):

- **Single-GPU `Qwen3.8-Flash-Next` (`TP=1`).** Add a `TP=1` build target (`gfx11-qfn-tp1`) for running `Qwen3.8-Flash-Next` (125B) on a single RDNA3 GPU alongside host DDR5 / optional sidecar / Tier-4 NVMe MoE tiers.
- **Vision support.** Multimodal vision encoder support (`mmproj` ViT with L2-swizzled WMMA and pinned-ring staging) in three residency modes:
  - **On-demand (planned default):** keep the vision encoder hot in host DRAM (or optionally NVMe), stage it into VRAM on demand when images arrive, and offload it back once all images are processed so zero VRAM is displaced during text-only decode.
  - **Static VRAM:** keep the vision encoder permanently resident in VRAM for minimum image-turn latency.
  - **Static DRAM:** keep and execute the vision encoder in host DRAM without touching VRAM.
- **Wave32 `WMMA` Verify + `SAM` + `PfBurst`.** Replace scalar/`sdot4` multi-token verification with RDNA3 Wave32 `WMMA` verify kernels (`T=8..64`), unlocking high-speed `SAM + PfBurst` lossless file-edit verification.
- **`DFlash-2 + DDTree` & Dynamic `TreeWY` Verification.** Construct optimal prefix-closed speculative draft trees from single-pass `DFlash-2` block-diffusion outputs using fork-calibrated tree scoring (`DDTree` / `DForkTree`), verified inside a single static HIP graph via dynamic-parent `TreeWY` with lossless draft-free `DICE` tree verification and cold-tier branch pruning.
- **Continuous Batching + Hybrid Radix Cache.** Expanded continuous batching paired with a hybrid radix prefix cache (sharing KV and linear-attention/GDN state prefixes across concurrent requests and turns).
- **`0-ULP` long-context & serving polish.** Exact 4-lane QSA decode scorer (`QSA_QUAD`), low-VRAM prefill slot loaning, and multi-tier `0-ULP` kernel polish.

## Planned model support

Targeted to land alongside the next major release where possible (best-effort):

- **All Qwen4-family models** as they release.
- **Tied in priority (order TBD):** `Muse Glimmer 1.5 30B` and `Mistral 5 Nano`.
- **Additional larger MoE families**, in planned order:
  1. `Hy4.1-Flash`
  2. `DeepSeek-V4.1-Flash`

## Later & backlog

- **Multi-NVMe weight streaming & dual-source P2P.** Additive dual-source DDR5 + NVMe P2P load balancing, bounded cross-layer P2P overlap, and optional read-only multi-NVMe weight striping.
- **Next-generation speculative drafting (`DFly-2` & tier-biased cold pruning).** Zero-KV sparse MoE drafting (`DFly-2`) reusing target sparse KV latents, plus confidence-gated cold-tier pruning so outer speculative tokens do not saturate NVMe queues.
- **Build & prefill backlog.** Multi-TU build split (`src/main.hip` + retiring superseded intermediate kernels to cut build time) and opt-in offline pre-packed `W4A4` prefill.

## Recently shipped (`v0.3.0`)

- Improved Tier-4 NVMe weight streaming & makespan-aware Ostinato allocation (`RssAnon`-anchored DDR5 budgeting, shadow-under-DDR5 Tier-4 eviction, retained/ephemeral `MTYPE_UC` VRAM cache + `T35HotRing`, and auto-gated scan-resistant layer-wise streaming Tier-4 prefill)
- High-throughput sparse Tier-3 NVMe KV paging (`NV-KV+`: batched window-union paging, zero-sync spilled prefill over zero-copy `HipFile` P2P, Tideway hot-tail delta protection, and MoE-first `3.0 GiB` auto KV-RAM partitioning)
- Long-context decode & prefill uplift (Self-Sampling `GVR` sparse top-k indexing in decode + prefill, early FP32 P2P MoE all-reduce overlap with automatic per-layer Tier-4 NVMe bypass, and `DFlash-2` drafter graph pre-warming + prompt n-gram pre-indexing)
- Opt-in `DC-Box` exact bounding-box KV indexer (`--qsa-indexer 0 --kv-dc-box`)
- Unsloth Dynamic 3.5 GGUF & single-XTX (`TP=1`) polish (fixed `TP=1` Ostinato calibration/placement, `"FP01"` `.cal` GGUF fingerprinting, 0-ULP streaming `Q8_0` `lm_head` + `(Q6_K, Q8_0)` persistent MoE pair, and Zen 4 AVX-512 `Q8_0` `2row` CPU MoE)

## Earlier (`v0.2.0` / `v0.2.1`)

- Non-P2P AMD HIP static expert sidecar (`--hip-moe`, `build/libgx_hip_moe.so`) in `v0.2.1`
- Zero-copy `mmap` cold experts (`--cpu-moe-mmap`) for lower host RAM on large models/quants
- Continuous batching (`--serve --max-batch N`)
- CUDA static expert sidecar (`--cuda-moe`)
- Vectorized AVX2+FMA+F16C CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`)
- Unified NVMe-to-GPU P2P transport (`HipFileP2pTransport` + `IoUringBounceTransport`) and live Tier-4 NVMe-to-GPU P2P MoE expert spilling in decode
- Auto-sized pure-VRAM `--kv-resident`, unpaged Tier-2 DRAM fast path (`--kv-dram-only`), configurable `SessionStore` auto-pruning, and zero-spill `QSA+idx` prefill
