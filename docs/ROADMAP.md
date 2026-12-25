# Roadmap

> **Draft — not shipped in `v0.1.2`.** Everything on this page is planned future work and subject to change. For what is shipped and verified today, see [README.md](../README.md) and [BENCHMARKS.md](BENCHMARKS.md).

## Target for `v0.2.0` (engine & systems)

Items below are planned for `v0.2.0` and are **not listed in priority order**:

- **Lower host RAM usage on larger models and quants.** Reduce host RAM footprint for checkpoints such as `QFN UD-Q4_K_XL` (where `v0.1.2` holds its `--ostinato` hot-expert pool in anonymous RAM).
- **Significantly faster `PfBurst` file edits.** Bring `T=64–128` WMMA edit-burst verification for unchanged-span rewrites, moving past `v0.1.2`'s `T<=16` (`35B`) / `T<=8` (`QFN`) SAM decode-verify window.
- **Further decode uplift.** Additional per-token decode throughput gains across RDNA3 kernels and speculative verification.
- **Faster long-context speeds and NVMe KV tiering.** Higher prefill and decode throughput at long context lengths along with major improvements to the NVMe KV paging path.
- **NVMe-to-GPU P2P for NVMe expert spills.** Direct NVMe-to-GPU transfers for spilled MoE experts.
- **Static expert tiers for non-P2P multi-GPU setups.** Allow secondary GPUs without PCIe P2P (for example, cards on PCIe x4 or narrower slots) to host a static tier of experts rather than requiring full `TP=2` peer-to-peer all-reduce.
- **CUDA sidecar support (static expert tier only).** For mixed AMD ROCm + NVIDIA setups, allow a CUDA GPU to serve strictly as a static expert tier alongside the primary RDNA3 GPU(s).
- **Continuous batching.** Multi-request concurrent decode scheduling in the OpenAI HTTP server.
- **AVX2 CPU-MoE fallback.** Vectorized cold-expert path for non-AVX-512 CPUs (currently scalar in `v0.1.2`).

## Planned model support (`v0.2.0+`)

Model-family additions are best-effort and may land incrementally across releases (not guaranteed to all land in `v0.2.0`):

- **All Qwen4-family models** as they release.
- **Additional model families**, in planned order:
  1. `Hy4.1 Flash`
  2. `GLM 5.3-Flash`
  3. `DeepSeek V4.1-Flash`
