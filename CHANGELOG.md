# Changelog

All notable changes to `gfx11-engine` are documented here.

## `v0.6.0` — 2026-12-30

Major consolidated release folding `v0.3.5` (Vision + `QFN TP=1`), `v0.4.0` (Wave32 `iu8` WMMA), `v0.4.5` (`DFlash-2 + DDTree` + dynamic `TreeWY`), `v0.5.0` (`B=32` CoW Continuous Batching + Hybrid Radix Cache + Multi-TU Split), `v0.5.1` (Kernel Rescue), and `v0.5.5` (`0-ULP` Polish) for `Qwen4-35B-A3B` (`TP=1`/`TP=2`) and `Qwen3.8-Flash-Next` (`TP=1`/`TP=2`).

### Added
- **Lossless Vision (`--mmproj`, `src/vision/`, `M27` batched ViT):**
  - Full multimodal vision encoder support with three residency modes (`auto` / `dram` on-demand DRAM→VRAM staging with `0 B` persistent ViT VRAM, `vram` static VRAM, and `dram` static DRAM) and L2-swizzled `BK=64 GM=8` WMMA + specialized `D=72` varlen attention + RAII `2×16 MiB` pinned ring (`--mmproj-selftest` `cos=0.99999903`, `0/13` exact match between `vram` and `dram`).
  - `10 × 1080p` PNG OCR (`20,452` prompt tok) on `35B Q8_0 TP=2`: **`17.97 s`** (`vram`) / **`17.99 s`** (`dram`) vs. `93.28 s` sequential baseline (**`5.19×`** ViT+PF speedup, `2.86×` end-to-end, `305.9 tok/s` decode); 50-turn CUA HTTP loop **50/50 HTTP 200** (`p50=221.6 ms`, `+0.004 GiB` VRAM delta).
- **Single-GPU `Qwen3.8-Flash-Next` (`gfx11-qfn-tp1`, 1× RX 7900 XTX):**
  - Runs 125B `IQ3_S` on a single 24 GB RDNA3 GPU + DDR5 `mmap` at **`59.0 / 78.9 / 60.7 tok/s`** Thinking ON and **`60.4 / 85.0 / 81.5 tok/s`** Thinking OFF with only **`3.84 GiB`** net host RAM drop (`0` swap, `DIFF=0/2048`) and full `--mmproj` vision parity.
- **`B=32` CoW Paged Continuous Batching + Hybrid GDN/QSA Radix Prefix Cache + Zero-D2H GPU Sampler (`src/serve/hybrid_radix_cache_v05.hpp`):**
  - Engine kernel floor (`--batch-selftest --max-batch 32`, `35B Q8_0 TP=2`): **`1,024.12 tok/s`** (`32.0 tok/s/stream`, `5.59×`, **`0/512` DICE diffs**).
  - Live HTTP `--serve --max-batch 32` with Sarathi `tau=256` chunked-prefill interleaving: **`353.6 tok/s`** peak at `B=16`, **`93.7%–93.8%`** radix prefix reuse on `14.5K` shared repo (`M1`), **`100.0%`** `json_schema` validity across `C=1..32` (`M2`), and p99 ITL bounded `<= 194 ms` (`M3`).
- **Wave32 `iu8` WMMA Verification (`src/kernels/decode_v04_wmma_*.hip`) & `DFlash-2 + DDTree` (`src/mtp/df2_ddtree_v045.hpp`, `src/kernels/decode_v045_treewy_dyn.hip`):**
  - `0-ULP` Wave32 `iu8` WMMA dense/head/burst kernels (`k_v04_head_wmma` `356 us` avg across `248K` `Q8_0` head), `Inco AI DFlash-2` support, and opt-in fork-calibrated `DDTree` (`--ddtree`) verified inside a single static HIP graph via dynamic-parent `TreeWY` with cold-tier branch pruning.
- **Multi-TU Split Build (`GX_BUILD_SPLIT=1`, `tools/audit_tu_split.py`) & `0-ULP` Long-Context Polish:**
  - `QSA_QUAD` 4-lane exact decode scorer (`--qsa-exact-selftest` `0-ULP`), `--pf-loan-selftest` (`512/512` FNV-1a exact), and in-graph `GX_KACQ()` `k_t1_prep_s50` node 0 eliminating pre-graph `OwnDispatch` vs. `hipMemcpyAsync` SDMA races across `TP=2`.
  - `35B Q8_0 TP=2` reaches **`246.8 / 319.5 / 326.8 tok/s`** ON (peak **`456.9 tok/s`** JSON OFF), **`251.0 tok/s`** at `512K` pure-VRAM (`8,493 tok/s` PF, `3.79 GiB` `VmHWM`), and **`146.9 tok/s`** (`1.69×`) at `128K` forced Tier-3 NVMe KV; `35B UD-Q4_K_XL TP=1` lifts **`+5.2%..+10.6%`** (`197.4 / 213.1 / 240.8` ON); `QFN UD-Q6_K_XL --nvme-moe` cuts `rocprofv3` exposed `cpu_moe` wait **`-19.5%`** vs. `v0.3.0`.
- **Preview multi-family bring-up (queued for `v0.6.5` optimization & release benchmarking):**
  - Preview build targets for `Muse-Glimmer-1.5`, `Mistral 5 Nano` (`NemoChonk-95B`), `Hy4.1-Flash`, and `DeepSeek-V4.1-Flash` pass `audit_tu_split.py` (`0` new spills) and selftests on `v0.6.0`.

### Changed
- Production HIP binaries (`gfx11-qfn-tp2`, `gfx11-qfn-tp1`, `gfx11-35b-tp2`, `gfx11-35b-tp1`) remain locked at `SPILL_SUM == 82` (`0` new spills), `STRAY_NON_AVX512_SYMS == 0`, `sizeof(gx::tp2::Args) == 1120`, 17/17 zero-env selftests PASS (`commit_gate.sh` 8/8), and `0` new `dmesg gcvm`.

## `v0.3.0` — 2026-12-28

### Added
- **Improved Tier-4 NVMe weight streaming & makespan-aware Ostinato allocation (`--nvme-moe`, default ON when `--nvme-moe` is enabled):**
  - `RssAnon`-anchored DDR5 budgeting (`src/loader/nv1_spill_planner.hpp`) + shadow-under-DDR5 Tier-4 eviction (`1A`/`1C`) cut `QFN UD-Q6_K_XL` NVMe spill nearly in half with `0` swap.
  - Retained/ephemeral `MTYPE_UC` VRAM cache + bounded anonymous-RAM hot-promotion ring (`T35HotRing`) cut NVMe reads by `-83.7%`, lifting `QFN UD-Q6_K_XL --nvme-moe` auto small-spill from `26.3/27.1/28.3` to **`32.2 / 35.9 / 35.9 tok/s`** (`+22%..+32%`, `DIFF=0/512`, `posix_rd=0`).
  - Auto-gated scan-resistant layer-wise streaming Tier-4 prefill (`src/prefill/prefill_t4_stream_v03.hpp`, auto-activates at `t4_frac >= 0.30`): lifts heavy 400B-class `4K` decode from `22.9 / 24.9` to **`36.5 / 34.5 tok/s`** (**`+59.4%` / `+38.6%`**) at `150–161 tok/s` prefill (`2.6×`), and hits **`778.9 tok/s`** prefill / **`18.9 tok/s`** decode at `16K` (`DIFF=0`, `posix_rd=0`).
- **High-throughput sparse Tier-3 NVMe KV paging (`NV-KV+`, `src/serve/kv_tier3_v03_batch.hpp`, default ON):**
  - Replaces per-token decode pager doorbells with batched window-union paging, adds zero-sync spilled prefill over zero-copy `HipFile` P2P, protects Tideway hot-tail delta pages, and enforces a MoE-first `3.0 GiB` auto KV-RAM cap when cold MoE experts live in DDR5.
  - Lifts `35B TP=2` `128K` forced Tier-3 NVMe KV spill from `96.0 →` **`141.7 tok/s`** (**`1.48×`**) on `int8` and `90.2 →` **`142.2 tok/s`** (**`1.58×`**) on `nvfp4` (`85.9%` reuse, `DIFF=0/256`, `n_posix_reads=0`); lifts `35B TP=1` `34K` 8 KiB spill from `99.1 →` **`128.7 tok/s`** (**`1.30×`**).
- **Long-context decode & prefill uplift (default ON):**
  - Stateless single-pass Self-Sampling `GVR` sparse top-k QSA indexer (`src/kernels/decode_v03_gvr_qsa.hip`) in decode and prefill: lifts `35B TP=2` pure-VRAM prefill to **`8,373 tok/s`** (`+5.4%`) at `512K` and **`7,236 tok/s`** (`+10.7%`) at `950K`, and `QFN IQ3_S` `128K` decode to **`162.2 / 159.3 tok/s`** (`+7.5%`).
  - Early FP32 P2P MoE all-reduce overlap (`src/kernels/moe_v03_lookahead_ar.hip`) behind cold-tier execution with automatic cross-rank-symmetric per-layer Tier-4 NVMe bypass (`QFN UD-Q6_K_XL` `--nvme-moe` OFF `39.2 → 42.7 tok/s` `+8.9%`, `+ --cuda-moe` `42.8 → 51.5 tok/s` `+20.3%`, `QFN UD-Q5_K_XL` `57.9 → 59.8–61.8 tok/s`).
  - `DFlash-2` drafter graph pre-warming + prompt n-gram pre-indexing eliminate lazy capture spikes (`35B 512K` unprofiled `draft 1.22 ms/win`, `232.2 tok/s` decode).
  - Remaining `GX_KACQ()` prologues across `--treewy` (7/7), `q8_s50` (4/4), and `k_quant_q8_1` (`0 keep acquire` in `OwnDispatch`).
- **Opt-in `DC-Box` exact bounding-box KV indexer (`--qsa-indexer 0 --kv-dc-box`, `src/kernels/kv_v03_dc_box.hip`, default OFF):**
  - Calibration-free sparse NVMe KV block indexer for models without a native `QSAIndexer`: achieves **`90.4 tok/s`** (`DIFF=0/256`, `PASSKEY=YES`, `n_posix_reads=0`) on `35B TP=2 int8` `128K` forced spill and **`115.1 tok/s`** on `QFN IQ3_S` `34K`, plus fixes a latent `DramLru` hot-tail eviction bug.
- **Unsloth Dynamic 3.5 GGUF & single-XTX (`TP=1`) polish:**
  - Verified support for Unsloth Dynamic 3.5 `Qwen4-35B-A3B UD-Q4_K_XL` (`TP=2` up to **`381.5 tok/s`** JSON ON, `310.8` code ON, `341.2` code OFF; `TP=1` with `--ostinato` `187.6 / 194.8 / 227.1` ON, `251.6` code OFF).
  - Fixed `kTP == 1` Ostinato identity mapping and `--cal-text` max-cut guard (`+11%` on `35B TP=1`), added backwards-compatible 32-byte `"FP01"` `.cal` GGUF fingerprint verification and mismatch warnings, added 0-ULP streaming `Q8_0` `lm_head` fastpath (`k_head_q8_f32_s50`) + `(Q6_K, Q8_0)` persistent MoE pair, and added Zen 4 AVX-512 `Q8_0` `2row` CPU MoE (`35B Q8_0 TP=1` `140.1 / 143.3 / 135.7` ON, `162.8` code OFF).
- **4-engine RAM shootout (`docs/BENCHMARKS.md` Suite G):** Added `Pyroclast 0.6.3` and `QFN UD-Q5_K_XL` across `gfx11-engine v0.3.0`, `Strata-rdna3`, `Carnelian`, and `Pyroclast` (`gfx11-engine` uses **84%–93%** less system RAM).

### Changed
- All 3 HIP binaries remain locked at `SPILL_SUM == 82` (`0` new spills), `STRAY_NON_AVX512_SYMS == 0`, `sizeof(gx::tp2::Args) == 1120`, 9/9 zero-env selftests PASS, and `0` new `dmesg gcvm`.

## `v0.2.1` — 2026-12-27

### Added
- **Non-P2P AMD HIP static expert sidecar (`--hip-moe`, `build/libgx_hip_moe.so`, `src/hip_sidecar/hip_moe_pool.hip`, `tools/build_hip_moe.sh`):** Pure-HIP, zero-P2P, multi-arch (`gfx1100,gfx1101,gfx1102`) secondary AMD GPU static expert tier using the same `dlopen`-loaded C ABI as `--cuda-moe` (zero mandatory link dependency, `0 B` GPU-pinned cold-expert RAM, 33/33 kernels `0` spills, 45/45 standalone parity `cos = 1.000000000` / `bit_diffs = 0`).
  - Enables non-P2P multi-GPU AMD setups (PCIe x16 + chipset x4 boards, heterogeneous AMD sidecars, or 3-GPU AMD rigs) to offload cold routed MoE experts onto a secondary AMD GPU via `--hip-moe` (`--hip-moe-device <N>`, `--hip-moe-gib <F>`, `--hip-moe-selftest`).
  - Certified live on `Qwen4-35B-A3B Q8_0` `TP=1` (primary XTX GPU 0 + sidecar XTX GPU 1, `3,880/3,880` cold experts / `12.08 GiB` `100%` on sidecar): `T=1` `63.4 → 84.2 tok/s` (**`+32.8%`**), `--dflash2 --spec 15` `88.7 → 138.9 tok/s` (**`1.57×` / `+56.6%`**, `DIFF=0`, `cpu_fallback=0`).
  - All `v0.2.0` primary benchmarks carry forward unchanged (`SPILL_SUM == 82`, `0` new spills, `commit_gate.sh` 8/8 PASS, zero CUDA regression).

## `v0.2.0` — 2026-12-26

### Added
- **Zero-copy `mmap` cold experts (`--cpu-moe-mmap`, default ON):** Static cold experts now read directly from read-only `mmap`ped GGUF shard slices instead of copying into anonymous host RAM (`0 B` anonymous `host_cpu`, `0 B` swap padding), cutting net host RAM drop by **-90.9%** on `QFN UD-Q4_K_XL` (`48.91 → 4.46 GiB`, `28.94 GiB` less than `Strata-rdna3` low-RAM and `35.09 GiB` less than `Carnelian`) and **-76.5%** on `QFN IQ3_S` (`17.40 → 4.09 GiB`).
- **New `QFN` heavy quants (`UD-Q5_K_XL` & `UD-Q6_K_XL`):** `UD-Q5_K_XL` (147.42 GiB, 6 shards) runs at **57.9 tok/s** Thinking ON (`4.96 GiB` 1-tok drop, `DIFF=0`) on pure dual RX 7900 XTX; `UD-Q6_K_XL` (157.55 GiB, 6 shards) runs at **39.2 tok/s** Thinking ON pure dual-XTX and **42.8 tok/s** Thinking ON (**65.6 tok/s** JSON OFF) with `--cuda-moe`.
- **CUDA static expert sidecar (`--cuda-moe`):** Opt-in mixed-vendor static expert tier (loaded via `dlopen` from `libgx_cuda_moe.so`, zero mandatory CUDA link dependency) that offloads cold MoE experts to a secondary NVIDIA GPU (e.g., RTX 4070 Ti `10.66 GiB`, `spills=0`) with unshadowed makespan `.cal` placement, router-rank-ordered `0-ULP` accumulation, and faithful IEEE-754 `SiLU`. Delivers **124.8 / 146.3 tok/s** (`+13.1%` ON / `+40.1%` OFF vs. `v0.1.2`, **`+56% / +43%`** at `128K`, **`-42.1%`** exposed CPU cold-MoE wait in `rocprofv3`) on `QFN UD-Q4_K_XL` (`DIFF=0`, 45/45 standalone parity tests).
- **Continuous batching (`--serve --max-batch N`):** Multi-request concurrent decode scheduling in the OpenAI HTTP server with per-slot `SlotState[B]` and chunked-prefill interleaving (`--batch-selftest` `0/156 + 0/72 DIFF=0`). Scales to **461.1 tok/s** aggregate (`3.76×`) at `B=8` on `35B TP=2`, **165.0 tok/s** (`2.31×`) on `35B TP=1`, and **155.6 tok/s** (`2.89×`) on `QFN IQ3_S TP=2` (`118.5 tok/s` / `3.29×` on `QFN UD-Q4_K_XL --cuda-moe`).
- **Vectorized AVX2 CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`):** 13-format AVX2+FMA+F16C cold-MoE kernels behind runtime CPUID (`AVX-512 -> AVX2 -> scalar`), delivering **55.6 tok/s** on `QFN UD-Q4_K_XL` `--spec 0` (**8.42×** faster than scalar `6.6 tok/s`, **95.4%** of AVX-512 `58.3 tok/s`, `t1_bdiff == 0`), keeping `-march=x86-64-v3` portability and `STRAY_NON_AVX512_SYMS == 0`.
- **Unified NVMe-to-GPU P2P transport & live Tier-4 MoE expert spilling (`--nvme-moe`, `src/kernels/moe_t4_p2p.hip`, `src/serve/nvme_transport.hpp`):**
  - Opt-in live Tier-4 NVMe-to-VRAM `HipFile` P2P execution (`--nvme-moe <dir>`, `--nvme-moe-ddr5-gib <G>`, `--nvme-moe-rebuild`; `0` overhead when OFF) using zero-spill Mode A direct `MTYPE_UC` compute, FNV-1a cached `.gxnvme` stores, 3-way overlapped cold dispatch, and automatic `io_uring` fallback (`DIFF=0`, `n_posix_reads == 0`). Reaches **22.9–24.9 tok/s** (`7.60–8.91 GB/s`, `DIFF=0`) on the 400B-class preview (`48.42 GiB` live NVMe P2P).
  - Dual-branch `INvmeTransport` (`--nvme-p2p-selftest` 12/12 PASS: Branch B strict `HipFile` P2P `12.06–12.07 GB/s`, `n_posix_rd=0` / Branch A `io_uring SQPOLL` `14.21 GB/s`, `crc_bad=0`).
  - Companion heavy-pack fixes: `128 MiB/slot` tiled `PfPinDmaPipe` (`RssShmem` reduced `3.15 → ~0.92 GiB`, eliminating manual `--expert-reserve` overrides on `QFN UD-Q5_K_XL` and `UD-Q6_K_XL`) and zero-spill QFN `Q6_K` 2D gate/up fast-path routing.
- **Long-context auto-sizing, unpaged Tier-2 DRAM & `QSA+idx`:**
  - `--max-batch`-aware pure-VRAM `--kv-resident` auto-sizing (with `384 MiB/card` expert-floor guard on cold-MoE packs) and KFD-safe unpaged Tier-2 DRAM fast path (`--kv-dram-only`).
  - Zero-spill `0-ULP` long-context `QSA+idx` prefill and 4-kernel HIP-graph-safe batched decode selector: `35B TP=2 nvfp4` reaches **7,948 tok/s PF / 206.2 tok/s Dec** (2-seed mean; seed-101 peak `7,961 / 213.2`, `3.49×` PF / `1.91×` Dec vs. `v0.1.2` Suite C) at `512K` and **6,535 tok/s PF / 201.9 tok/s Dec** at `950K` (`3.69×` PF / `2.27×` Dec vs. `v0.1.2` Suite C, flat `3.61 GiB` `VmHWM`); `QFN IQ3_S` `128K` reaches **5,267 tok/s PF (+76.2%) / 152.5 tok/s Dec (+61.0%)** at `8.94 GiB` `VmHWM` (`-55%`).
  - Configurable lazy `SessionStore` auto-pruning (`--kv-disk-budget-gib`, `--kv-ttl-days`).
  - *(Note: reworked `SAM + PfBurst` file-edit acceleration and high-throughput NVMe KV paging at long context are deferred to `v0.3.0`.)*

### Changed
- `Qwen4-35B-A3B` defaults to pure-VRAM KV via auto-sizing (`6,535 tok/s` PF / `201.9 tok/s` Dec at `950K` with flat `3.61 GiB` `VmHWM`).
- Updated `[preflight]` messages and OpenAI `/v1/models` `owned_by` metadata to `v0.2.0` / `gfx11-engine`.

## `v0.1.2` — 2026-12-25

- Initial public release for `Qwen4-35B-A3B` (`TP=1` / `TP=2`, `nvfp4` / `int8` KV) and `Qwen3.8-Flash-Next` 125B (`TP=2`, `int8` KV, Ostinato on RDNA3) on `gfx1100` / `gfx1101` / `gfx1102`.
- Strictly exclusive VRAM / DDR5 partitioning (`QFN IQ3_S` `17.40 GiB` net host RAM drop — `30.45 GiB` less than `Strata-rdna3` and `30.23 GiB` less than `Carnelian`).
- Write-back 3-tier KV pager (`--kv-auto`), multi-session `SessionStore` (`GXKV0003`), lossless `DICE` + `DFlash-2` + `SAM` + `EVICT`, bit-plane `Q8_0` `lm_head` pruning, and portable `-march=x86-64-v3` builds with isolated AVX-512 symbols.
