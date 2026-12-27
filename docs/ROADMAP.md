# Roadmap

> **Draft — not shipped in `v0.2.0`.** Everything under "Planned" is future work and subject to change. For what is shipped and verified today, see [README.md](../README.md), [CHANGELOG.md](../CHANGELOG.md), and [BENCHMARKS.md](BENCHMARKS.md).

## Shipped in `v0.2.0`

Moved off the roadmap and into the `v0.2.0` release:
- Zero-copy `mmap` cold experts (`--cpu-moe-mmap`) for lower host RAM on large models/quants
- Continuous batching (`--serve --max-batch N`)
- CUDA static expert sidecar (`--cuda-moe`)
- Vectorized AVX2+FMA+F16C CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`)
- Unified NVMe-to-GPU P2P transport (`HipFileP2pTransport` + `IoUringBounceTransport`) and live Tier-4 NVMe-to-GPU P2P MoE expert spilling in decode (e.g., `QFN UD-Q6_K_XL` without a CUDA sidecar)
- Auto-sized pure-VRAM `--kv-resident`, unpaged Tier-2 DRAM fast path (`--kv-dram-only`), configurable `SessionStore` auto-pruning, and zero-spill `QSA+idx` prefill

## Planned model support (`v0.2.0+`)

Model-family additions are best-effort and may land incrementally across releases:

- **All Qwen4-family models** as they release.
- **Additional model families**, in planned order:
  1. `Hy4.1-Flash`
  2. `GLM-5.3-Flash`
  3. `DeepSeek-V4.1-Flash`

## Planned engine & systems (`v0.3.0+`)

- **Significantly faster `SAM + PfBurst` file-edit verification.** Rework `PfBurst` to deliver consistent end-to-end speedups on real file-edit workloads beyond `v0.2.0`'s experimental opt-in path.
- **High-throughput NVMe KV at long context.** Rework Tier-3 NVMe KV paging so long-context NVMe KV overflow achieves strong prefill and decode throughput.
- **Static expert tiers for non-P2P multi-GPU AMD setups.** Allow a secondary RDNA3 card without PCIe P2P (e.g., on a PCIe x4 or chipset slot) to host a static tier of experts via the same `CpuMoeRing` sidecar interface.
- **Further decode uplift.** Additional per-token decode throughput gains across RDNA3 kernels and speculative verification.
- **Opt-in `DC-Box` exact bounding-box KV indexer.** Calibration-free NVMe KV block indexer for future MLA / dense-GQA model families without a native `QSAIndexer` (strictly opt-in behind `sym_KLD <= 1e-3` and long-context needle gates).
- **Parked backlog:** Multi-TU build split (`src/main.hip` + retiring superseded intermediate kernels to cut build time) and opt-in offline pre-packed `W4A4` prefill.
