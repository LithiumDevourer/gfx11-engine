# Roadmap

> **Draft — not shipped in `v0.6.0`.** Everything under "Planned" is future work and subject to change. For what is shipped and verified today, see [README.md](../README.md), [CHANGELOG.md](../CHANGELOG.md), and [BENCHMARKS.md](BENCHMARKS.md).

## Planned for `v0.6.5` — Multi-Family Bring-Up & Optimization

All four model families below are already compiled (`audit_tu_split.py PASS`, `0` new spills) and passing selftests / live-smoke parity on `v0.6.0`; `v0.6.5` focuses on dedicated RDNA3 kernel optimization and full release benchmarking:

- **`Mistral 5 Nano` (`NemoChonk-95B-A7B`):** Grouped WMMA / `hipBLASLt` layer-major prefill, fused `MXFP4` `sdot4` persistent MoE + AR epilogue, HIP-graphed `MTP`, and `DFly-2` batched candidate head + graph capture.
- **`Muse Glimmer 1.5 30B`:** High-bandwidth LDS-staged dense GEMV tuning (`o_proj` + `ffn_down` toward `880–904 GB/s`) and native `Q4KSoA` `DFlash-2` + `DDTree` drafting.
- **`Hy4.1-Flash` & `DeepSeek-V4.1-Flash`:** Live GGUF staging, full silicon parity, and release benchmarking.
- **All future `Qwen4`-family models** as they release.

## Later & backlog

- **400B-class Tier-4 NVMe MoE overhaul.** Multi-NVMe weight streaming, additive dual-source DDR5 + NVMe P2P load balancing, bounded cross-layer P2P overlap, and confidence-gated cold-tier pruning for oversized `250B–400B+` models.
- **Next-generation speculative drafting (`DFly-2`).** Zero-KV sparse MoE drafting (`DFly-2`) reusing target sparse KV latents across sparse-attention model families.
- **Offline pre-packed `W4A4` prefill.** Opt-in offline-smoothed `W4A4` prefill track.

## Recently shipped (`v0.6.0`)

- **Lossless Vision (`--mmproj`):** L2-swizzled WMMA ViT (`M27`, `5.19×` faster `10 × 1080p` ViT+PF), RAII `2×16 MiB` pinned-ring staging, and `auto`/`vram`/`dram` residency modes (`0 B` persistent ViT VRAM in `dram`, 50/50 CUA HTTP 200 zero leak)
- **Single-GPU `Qwen3.8-Flash-Next` (`gfx11-qfn-tp1`):** 125B `IQ3_S` on 1× RX 7900 XTX (`59–85 tok/s`, `3.84 GiB` net host RAM drop, `0` swap)
- **`B=32` CoW Paged Continuous Batching + Hybrid GDN/QSA Radix Prefix Cache:** `1,024.1 tok/s` kernel floor (`0/512` DICE diffs), `353.6 tok/s` live HTTP peak, `93.8%` radix prefix reuse, `100%` `json_schema` validity, Sarathi `tau=256` ITL bounding
- **Wave32 `iu8` WMMA Verification & `DFlash-2 + DDTree`:** `0-ULP` Wave32 WMMA verify (`SAM + PfBurst`), `Inco AI DFlash-2`, and opt-in fork-calibrated `DDTree` inside a single static `TreeWY` HIP graph
- **Multi-TU Split Build & `0-ULP` Polish:** `GX_BUILD_SPLIT=1` + `audit_tu_split.py`, exact 4-lane `QSA_QUAD` decode scorer, low-VRAM `--pf-loan`, and in-graph `GX_KACQ()` `k_t1_prep_s50` SDMA race fix

## Earlier (`v0.2.0` – `v0.3.0`)

- **`v0.3.0`:** Improved Tier-4 NVMe weight streaming (`RssAnon` budgeting, `MTYPE_UC` VRAM victim cache + `T35HotRing`, auto-gated streaming Tier-4 prefill), `NV-KV+` batched Tier-3 NVMe KV paging (`1.48×–1.69×`), Self-Sampling `GVR` (decode + prefill), Early FP32 P2P MoE AR, `DFlash-2` graph pre-warming, opt-in `--kv-dc-box`, and Unsloth Dynamic 3.5 + `TP=1` Ostinato polish
- **`v0.2.0` / `v0.2.1`:** Non-P2P AMD HIP static expert sidecar (`--hip-moe`), zero-copy `mmap` cold experts (`--cpu-moe-mmap`), CUDA static expert sidecar (`--cuda-moe`), AVX2 CPU-MoE fallback, unified `HipFile` P2P / `io_uring` NVMe transport, and auto-sized pure-VRAM `--kv-resident`
