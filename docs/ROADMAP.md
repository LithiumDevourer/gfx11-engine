# Roadmap

> **Draft — not shipped in `v0.2.1`.** Everything under "Planned" is future work and subject to change. For what is shipped and verified today, see [README.md](../README.md), [CHANGELOG.md](../CHANGELOG.md), and [BENCHMARKS.md](BENCHMARKS.md).

## Planned for `v0.3.0`

- **Improved NVMe weight streaming & makespan-aware Ostinato allocation.** Rework Tier-4 NVMe MoE spilling with `RssAnon`-anchored DDR5 budgeting, shadow-under-DDR5 Tier-4 eviction, a retained/ephemeral `MTYPE_UC` VRAM cache paired with a bounded anonymous-RAM hot-promotion ring (`T35HotRing`), and auto-gated scan-resistant layer-wise streaming Tier-4 prefill.
- **High-throughput sparse NVMe KV paging (`NV-KV+`).** Replace per-token KV pager doorbells with batched window-union paging, zero-sync spilled prefill over zero-copy `HipFile` P2P, temporal hot-tail delta-page protection, and MoE-first `3.0 GiB` auto KV-RAM partitioning so long-context KV overflow does not evict warm DDR5 MoE weights.
- **Long-context decode & prefill uplift.** Stateless single-pass Self-Sampling `GVR` sparse top-k indexing (decode + prefill), early FP32 P2P MoE all-reduce overlap behind cold-tier execution (with automatic per-layer Tier-4 NVMe bypass), and `DFlash-2` drafter graph pre-warming + prompt n-gram pre-indexing.
- **Opt-in `DC-Box` exact bounding-box KV indexer.** Calibration-free NVMe KV block indexer for future MLA / dense-GQA model families without a native `QSAIndexer` (strictly opt-in via `--qsa-indexer 0 --kv-dc-box`, verified against sparse argmax fidelity, long-context passkey recall, and `DIFF=0`).
- **Unsloth Dynamic 3.5 GGUF & single-XTX (`TP=1`) polish.** Fixed `TP=1` Ostinato calibration and placement, automatic backwards-compatible `.cal` GGUF fingerprint verification and mismatch warnings, a 0-ULP streaming `Q8_0` `lm_head` fastpath + `(Q6_K, Q8_0)` persistent MoE pair, and Zen 4 AVX-512 `Q8_0` `2row` CPU MoE.

## Planned for `v0.3.5`

- **Vision support.** Multimodal vision encoder support with three residency modes:
  - **On-demand (planned default):** keep the vision encoder hot in host DRAM (or optionally NVMe), stage it into VRAM on demand when images arrive, and offload it back once all images are processed so zero VRAM is displaced during text-only decode.
  - **Static VRAM:** keep the vision encoder permanently resident in VRAM for minimum image-turn latency.
  - **Static DRAM:** keep and execute the vision encoder in host DRAM without touching VRAM.

## Planned for `v0.4.0`

- **Wave32 `WMMA` Verify + `SAM` + `PfBurst`.** Replace scalar/`sdot4` multi-token verification with RDNA3 Wave32 `WMMA` verify kernels (`T=8..64`), unlocking high-speed `SAM + PfBurst` lossless file-edit verification.

## Planned for `v0.5.0`

- **Continuous Batching + Hybrid Radix Cache.** Expanded continuous batching paired with a hybrid radix prefix cache (sharing KV and linear-attention/GDN state prefixes across concurrent requests and turns).

## Planned model support

Model-family additions are best-effort and may land incrementally across future releases:

- **All Qwen4-family models** as they release.
- **Tied in priority (order TBD):** `Muse Glimmer 1.5 30B` and `Mistral 5 Nano`.
- **Additional larger MoE families**, in planned order:
  1. `Hy4.1-Flash`
  2. `GLM-5.3-Flash`
  3. `DeepSeek-V4.1-Flash`

## Later & backlog

- **Multi-NVMe weight streaming & dual-source P2P.** Additive dual-source DDR5 + NVMe P2P load balancing, bounded cross-layer P2P overlap, and optional read-only multi-NVMe weight striping.
- **Next-generation speculative drafting (`DFly-2` & tier-biased cold pruning).** Zero-KV sparse MoE drafting (`DFly-2`) reusing target sparse KV latents, plus confidence-gated cold-tier pruning so outer speculative tokens do not saturate NVMe queues.
- **Build & prefill backlog.** Multi-TU build split (`src/main.hip` + retiring superseded intermediate kernels to cut build time) and opt-in offline pre-packed `W4A4` prefill.

## Recently shipped (`v0.2.0` / `v0.2.1`)

- Non-P2P AMD HIP static expert sidecar (`--hip-moe`, `build/libgx_hip_moe.so`) in `v0.2.1`
- Zero-copy `mmap` cold experts (`--cpu-moe-mmap`) for lower host RAM on large models/quants
- Continuous batching (`--serve --max-batch N`)
- CUDA static expert sidecar (`--cuda-moe`)
- Vectorized AVX2+FMA+F16C CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`)
- Unified NVMe-to-GPU P2P transport (`HipFileP2pTransport` + `IoUringBounceTransport`) and live Tier-4 NVMe-to-GPU P2P MoE expert spilling in decode
- Auto-sized pure-VRAM `--kv-resident`, unpaged Tier-2 DRAM fast path (`--kv-dram-only`), configurable `SessionStore` auto-pruning, and zero-spill `QSA+idx` prefill
