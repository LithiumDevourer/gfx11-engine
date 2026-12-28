# Roadmap

> **Draft — not shipped in `v0.2.1`.** Everything under "Planned" is future work and subject to change. For what is shipped and verified today, see [README.md](../README.md), [CHANGELOG.md](../CHANGELOG.md), and [BENCHMARKS.md](BENCHMARKS.md).

## Planned for `v0.3.0`

- **Improved NVMe weight streaming & makespan-aware Ostinato allocation.** Rework Tier-4 NVMe MoE spilling with `RssAnon`-anchored DDR5 budgeting, straggler-aware VRAM/NVMe expert placement, non-blocking async `HipFile` P2P submission, and a persistent cross-window victim cache.
- **High-throughput sparse NVMe KV paging (`NV-KV+`).** Replace per-token KV pager doorbells with batched window-union paging, zero-copy `HipFile` P2P gather, temporal top-k delta-page fetching with coalesced extents, and MoE-first RAM partitioning so long-context KV overflow does not evict warm DDR5 MoE weights.
- **Significantly faster `SAM + PfBurst` file-edit verification.** Upgrade to a full `O(N)` suffix automaton with source-cursor splice tracking, lazy burst allocation, and single-pass `TP=2` burst verification for consistent end-to-end speedups on real file-edit workloads.
- **Long-context decode & prefill uplift.** Stateless single-pass Self-Sampling `GVR` sparse top-k indexing, early FP32 P2P MoE all-reduce overlap behind cold-tier execution, and `DFlash-2` drafter graph pre-warming to eliminate lazy capture spikes.
- **Opt-in `DC-Box` exact bounding-box KV indexer.** Calibration-free NVMe KV block indexer for future MLA / dense-GQA model families without a native `QSAIndexer` (strictly opt-in behind `sym_KLD <= 1e-3` and long-context needle gates).

## Planned for `v0.3.5`

- **Vision support.** Multimodal vision encoder support with three residency modes:
  - **On-demand (planned default):** keep the vision encoder hot in host DRAM (or optionally NVMe), stage it into VRAM on demand when images arrive, and offload it back once all images are processed so zero VRAM is displaced during text-only decode.
  - **Static VRAM:** keep the vision encoder permanently resident in VRAM for minimum image-turn latency.
  - **Static DRAM:** keep and execute the vision encoder in host DRAM without touching VRAM.

## Planned model support

Model-family additions are best-effort and may land incrementally across future releases:

- **All Qwen4-family models** as they release.
- **Tied in priority (order TBD):** `Muse Glimmer 1.5 30B` and `Mistral 5 Nano`.
- **Additional larger MoE families**, in planned order:
  1. `Hy4.1-Flash`
  2. `GLM-5.3-Flash`
  3. `DeepSeek-V4.1-Flash`

## Later & backlog

- **Multi-NVMe weight streaming & dual-source P2P.** Additive dual-source DDR5 + NVMe P2P load balancing, bounded cross-layer P2P overlap, optional read-only multi-NVMe weight striping, and scan-resistant layer-wise streaming prefill.
- **Next-generation speculative drafting (`DFly-2` & tier-biased WMMA verify).** Zero-KV sparse MoE drafting (`DFly-2`) reusing target sparse KV latents, RDNA3 `WMMA` `T=8..64` verification, and confidence-gated cold-tier pruning so outer speculative tokens do not saturate NVMe queues.
- **Build & prefill backlog.** Multi-TU build split (`src/main.hip` + retiring superseded intermediate kernels to cut build time) and opt-in offline pre-packed `W4A4` prefill.

## Recently shipped (`v0.2.0` / `v0.2.1`)

- Non-P2P AMD HIP static expert sidecar (`--hip-moe`, `build/libgx_hip_moe.so`) in `v0.2.1`
- Zero-copy `mmap` cold experts (`--cpu-moe-mmap`) for lower host RAM on large models/quants
- Continuous batching (`--serve --max-batch N`)
- CUDA static expert sidecar (`--cuda-moe`)
- Vectorized AVX2+FMA+F16C CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`)
- Unified NVMe-to-GPU P2P transport (`HipFileP2pTransport` + `IoUringBounceTransport`) and live Tier-4 NVMe-to-GPU P2P MoE expert spilling in decode
- Auto-sized pure-VRAM `--kv-resident`, unpaged Tier-2 DRAM fast path (`--kv-dram-only`), configurable `SessionStore` auto-pruning, and zero-spill `QSA+idx` prefill
