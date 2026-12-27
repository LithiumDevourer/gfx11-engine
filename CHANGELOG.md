# Changelog

All notable changes to `gfx11-engine` are documented here.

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
