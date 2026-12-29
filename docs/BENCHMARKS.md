# Benchmarks (`v0.3.0`)

**Status (`v0.3.0` release build, 228 new recorded rows + carried-forward `v0.2.0`/`v0.2.1` untouched-subsystem rows):** all `v0.3.0` uplifts, Unsloth Dynamic 3.5 `35B`, Tier-4 NVMe P2P MoE, `NV-KV+`, `--kv-dc-box`, 6-arm `rocprofv3` traces, and the 4-engine Host RAM shootout (`Strata-rdna3`, `Carnelian`, `Pyroclast 0.6.3`) were freshly measured on dual RX 7900 XTX (`gfx1100`). All primary suites run on **pure dual RX 7900 XTX (`--cuda-moe` OFF)**; optional RTX 4070 Ti CUDA sidecar rows are explicitly labeled.

Every table uses Qwen's recommended sampling presets. Greedy (`temp=0`) is used only for private parity checks (0-ULP greedy equality against the reference) and never for published throughput.

## Sampling presets

| Mode | Where used | `temp` | `top_p` | `top_k` | `min_p` | `presence_penalty` | Output cap |
|---|---|---:|---:|---:|---:|---:|---:|
| Thinking ON (primary) | Headline suites, context sweep, NVMe MoE/KV, sidecar | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 2,048 tok (4K); 512 tok (Q6, context sweep); 256 tok (NV-KV+); 64 tok (Suite K) |
| Thinking OFF (secondary) | Compact 4K domain table | 0.7 | 0.80 | 20 | 0.0 | 0.0\* | 1,024 tok (512 tok Q6) or EOS |

\* CLI has no `--presence-penalty` flag; `presence_penalty=0.0` is used.

Fixed seeds `101`, `202`, `303` are used per trial. Fixed-seed `DICE` parity (`--spec 0` vs. speculative, same prompt, seed, and sampling settings) passed `DIFF=0` on every tested model arm and new feature. Summary tables report Combined and Think tok/s (Answer tok/s is recorded in raw logs and omitted from summary tables because short `<50`-token answer spans produce timing noise). On `TP=1` rows, Card 1 is shown as `idle`.

## Environment manifest

- **CPU:** AMD Ryzen 7 7800X3D (8 cores / 16 threads, AVX-512 enabled).
- **Motherboard:** ASUS ProArt B850-CREATOR WIFI.
- **RAM:** 64 GB DDR5 (~60.6 GiB usable).
- **OS / kernel / driver:** Ubuntu 26.04 LTS, kernel `7.0.0-44-generic`, `amdgpu/7.2.3` DKMS, cmdline includes `iommu=pt`, `nohz_full=1-7 rcu_nocbs=1-7 irqaffinity=0`, `nvme_core.multipath=N`, `ais-check -v`: 4/4 `True` (`Kernel P2PDMA`, `HIP runtime`, `amdgpu`, `hipFile-capable volume`).
- **Storage:** OS drive Samsung 980 PRO 2TB (never used for KV/staging); scratch drive Crucial T710 2TB Gen5x4 TLC (`ext4`).
- **GPUs (primary):** two AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB each, PCIe 4.0 x8/x8); PCI `0000:07:00.0` = HIP Card 0 (`305 W`), `0000:03:00.0` = HIP Card 1 (`283 W`).
- **GPU (optional sidecar):** NVIDIA GeForce RTX 4070 Ti (`sm_89`, driver `620.73.04`, 12,282 MiB GDDR6X, chipset PCIe slot).
- **Software / binary MD5s:** ROCm `core-10.2`; `gfx11-qfn-tp2` `515538e32b025e7cbe6e31769360f845`, `gfx11-35b-tp2` `4f3fb779597d7ea2f4e669f2aeefc6b6`, `gfx11-35b-tp1` `9a3154c9df5d43eb6931bd2befb0b990`, `libgx_cuda_moe.so` `1082d8ca41a3c335966a3aa01334924f`, `libgx_hip_moe.so` `8abef0015fb41829dd12d4fef7fa0cdc` (`SPILL_SUM == 82` across all 3 HIP binaries, `0` spills on HIP/CUDA sidecars, `STRAY_NON_AVX512_SYMS == 0`).
- **Unsloth Dynamic 3.5 `35B UD-Q4_K_XL` Shard 1 SHA-256:** `a890a0e126b81d9718d67d35f848c6e92d63d25e34984d4d2d663cedb40fd9ce`.
- **Zero-Env Regression Gates (9/9 PASS, `0` new `dmesg gcvm`):** `tools/commit_gate.sh` (8/8), `--batch-selftest --max-batch 8` (`680.28 tok/s`, `5.11×`), `--cpu-moe-selftest` (AVX-512 & AVX2, `t1_bdiff=0`, `2row_bdiff=0`), `--cuda-moe-selftest` (`spills=0`), `--hip-moe-selftest` (`spills=0`), `--nvme-p2p-selftest` (`12/12`, `n_posix_rd=0`, `crc_bad=0`), `--kv-guard-selftest` (`16/16`), `--kv-nvme-selftest` (`0 bad`).

## Suite A/B/D — 4K domain breakdown (`v0.3.0`, median `prose / code / json` tok/s)

| Model / Quant / Topology | Mode | Thinking ON (`prose / code / json`) | Thinking OFF (`prose / code / json`) | `--spec 0` `DIFF` | Notes |
|---|---|---:|---:|---|---|
| `35B UD-Q4_K_XL` (UD3.5) `TP=2` `nvfp4` | Pure XTX | **246.4 / 310.8 / 298.0** | **315.5 / 341.2 / 256.3** | **0/2048** | Peak `381.5` json ON · `VmHWM 3.79 GiB` |
| `35B UD-Q4_K_XL` (UD3.5) `TP=1` `nvfp4` | Pure XTX (Ostinato) | **187.6 / 194.8 / 227.1** | **188.1 / 251.6 / 230.4** | **0/2048** | Card 1 `idle` · `[cal-fp]` OK · `VmHWM 4.96 GiB` |
| `35B Q8_0` `TP=1` `nvfp4` | Pure XTX (Ostinato) | **140.1 / 143.3 / 135.7** | **162.5 / 162.8 / 135.9** | **0/2048** | Card 1 `idle` · `[cal-fp]` OK · Zen 4 `Q8_0` `2row` |
| `QFN IQ3_S` `TP=2` `int8` | Pure XTX | **160.3 / 188.7 / 184.4** | **169.1 / 198.9 / 243.1** | **0/2048** | `VmHWM 3.01 GiB`\* |
| `QFN UD-Q4_K_XL` `TP=2` `int8` | Pure XTX | **80.4 / 120.3 / 94.2** | **98.6 / 131.4 / 117.4** | **0/2048** | `VmHWM 3.57 GiB`\* |
| `QFN UD-Q4_K_XL` `TP=2` `int8` | `+ --cuda-moe` (4070 Ti) | **101.5 / 128.9 / 109.8** | **110.1 / 140.8 / 153.3** | **0/2048** | Early FP32 P2P AR overlap |
| `QFN UD-Q5_K_XL` `TP=2` `int8` | Pure XTX | **61.8 / 59.8 / 58.2** | **57.8 / 60.8 / 55.2** | **0/2048** | 0-spill baseline for `Q6` isolation |

*\*Startup / `--cpu-moe-mmap` `VmHWM`; reclaimable OS page cache faults in cold shards on demand while unreclaimable `RssAnon` stays `2.83–3.48 GiB`.*

## Tier-4 NVMe-to-GPU P2P MoE & `Q5_K_XL -> Q6_K_XL` Spill Isolation (`v0.3.0`)

`QFN UD-Q6_K_XL` (157.55 GiB, 6 shards) spills ~5–10 GiB of cold weights past 64 GB DDR5 + 48 GiB VRAM. Testing `Q6_K_XL` across three arms (paired with `Q5_K_XL` 0-spill above and `rocprofv3` Arm 6 below) separates higher `bpw` + VRAM-cliff eviction from Tier-4 NVMe spill overhead (`512` cap, s101):

| Arm | Think ON (`prose / code / json`) | Think OFF (`prose / code / json`) | Prefill (`tok/s`) | `DIFF` | `VmHWM` (GiB) | P2P / Safety |
|---|---:|---:|---:|---|---:|---|
| `Q6` Arm A (`--nvme-moe` OFF, warm `mmap`) | **42.9 / 42.1 / 42.7** (`+8.9%`) | 38.9 / 40.4 / 57.9 | 58.9–63.6 | **0/512** | 37.3–49.4 | — |
| `Q6` Arm B (`--nvme-moe` auto small-spill) | **32.2 / 35.9 / 35.9** (`+32.5%`) | 35.2 / 34.9 / 44.1 | 59.8–71.6 | **0/512** | 33.3–45.2 | `nvfs_rd=1,921`, `8.87 GB/s`, `posix_rd=0`, `io_err=0` |
| `Q6` Arm C (`--cuda-moe`, 0 NVMe spill) | **51.5 / 50.5 / 51.6** (`+20.3%`) | 47.2 / 48.5 / 71.8 | 59.2–62.9 | **0/512** | 30.9–41.1 | 10.65 GiB on 4070 Ti |
| **400B-Class** (`--nvme-moe-ddr5-gib 16`, `4K`) | `prose`: **36.5** (`+59.4%`) · `code`: **34.5** (`+38.6%`) | — | **161.4 / 150.4** (`2.6×`) | **0/512** (×2) | 26.6–30.5 | `[nvw4-pf]` auto-ON, `posix_rd=0`, `io_err=0` |
| **400B-Class** (`--nvme-moe-ddr5-gib 16`, `16K`) | `128` cap: **18.9** | — | **778.9** | **0/128** | 30.4 | `[nvw4-pf]` auto-ON, `posix_rd=0`, `io_err=0` |

- **Spill isolation takeaway:** Moving from `Q5_K_XL` (`~60 tok/s`) to `Q6_K_XL` warm `mmap` (`42.7 tok/s`) accounts for **~72%** of the total drop (higher `bpw` + VRAM eviction into DDR5); adding `--nvme-moe` auto (`35.9 tok/s`) accounts for only **~28%** (`-6.8 tok/s`), confirmed by `rocprofv3` showing Tier-4 NVMe P2P kernels are only **1.6%** of trace vs. **51.7%** in DDR5 CPU cold-MoE.

## Suite C — Long-context scaling (`128K -> 950K`, Pure RX 7900 XTX)

Thinking ON, zero prefix cache, `512`-token cap. `v0.3.0` enables Self-Sampling `GVR` sparse top-k indexing in both prefill and decode plus `DFlash-2` drafter graph pre-warming.

| Model / Context | Seeds | Prefill (`tok/s`) | vs. `v0.2.0` | Decode (`tok/s`) | vs. `v0.2.0` | `VmHWM` (GiB) |
|---|---:|---:|---:|---:|---:|---:|
| `35B` `UD-Q4_K_XL` (UD3.5) `TP=2` `nvfp4` **`128K`** | 2 (`101,202`) | **10,511.0 / 10,489.9** | — | **244.3 / 212.8** | — | 3.788 |
| `35B` `UD-Q4_K_XL` (UD3.5) `TP=2` `nvfp4` **`512K`** | 2 (`101,202`) | **8,383.9 / 8,362.2** | **+5.3% / +5.4%** | **213.3 / 198.7** | parity | 3.788 |
| `35B` `UD-Q4_K_XL` (UD3.5) `TP=2` `nvfp4` **`950K`** | 1 (`101`) | **7,235.6** | **+10.7%** | **193.5** | -4.2% (UD3.5) | 3.788 |
| `QFN` `IQ3_S` `TP=2` `int8` **`128K`** | 2 (`101,202`) | **5,262.8 / 5,273.2** | parity | **162.2 / 159.3** | **+7.5% / +3.4%** | 8.93–9.05 |
| `QFN` `UD-Q4_K_XL` `TP=2` `int8` **`128K`** | 2 (`101,202`) | 2,248.1 / 2,238.4 | parity | 49.5 / 51.8 | parity | 28.07–29.47 |

## Suite E — Tier-3 NVMe KV Paging (`NV-KV+`) & Opt-In `--kv-dc-box` (`v0.3.0`)

Pure dual RX 7900 XTX, Thinking ON (`256` cap, seed `101`), forced Tier-3 NVMe KV spill (`--kv-resident 32768 --kv-dram-mib 64` at `128K`; `--kv-resident 16384 --kv-dram-mib 64` at `34K`):

| Arm | Default `NV-KV+` (`tok/s`) | `GX_V03_P1_NVME_KV=0` (`tok/s`) | Speedup | `DIFF` | `reuse%` | `posix_rd` / `io_err` / `dup` |
|---|---:|---:|---:|---:|---:|---|
| `35B TP=2 int8` `128K` forced spill | **141.7** | 96.0 | **1.48×** | **0/256** | 85.9% | `0 / 0 / 0` |
| `35B TP=2 nvfp4` `128K` forced spill | **142.2** | 90.2 | **1.58×** | **0/256** | 85.9% | `0 / 0 / 0` |
| `35B TP=1 int8` `34K` 8 KiB spill | **128.7** | 99.1 | **1.30×** | — | 96.3% | `0 / 0 / 0` |
| Opt-in `--qsa-indexer 0 --kv-dc-box` (`35B TP=2 int8` `128K`) | **90.4** | — | — | **0/256** | — | `0 / 0 / 0` |
| Opt-in `--qsa-indexer 0 --kv-dc-box` (`QFN IQ3_S TP=2 int8` `34K`) | **115.1** | — | — | — | — | `0 / 0 / 0` |
| `2B` MoE-first `3.0 GiB` cap (`QFN UD-Q4_K_XL` `34K`) | **49.6** | — | — | — | — | `0 / 0 / 0` |

## Suite G — Host RAM & VRAM footprint shootout (Pure RX 7900 XTX)

Matched `--max-context 32768`, `--kv int8`, minimal 1-token forward pass on 16-token prompt, 2 Hz `/proc` + sysfs sampler (`timeout -k 10 300`). `Pyroclast 0.6.3` (`4342abb`) is single-GPU only (`--gpu 0 --ctx 32768 --kv int8 --ssd auto --pp 16 --tg 1 --rounds 1`).

### `QFN UD-Q4_K_XL` (4 shards)

| Engine | Git SHA | Net Host RAM Drop (GiB) | Swap Delta (GiB) | `VmHWM` / `RssAnon` (GiB) | `RssFile` peak (GiB) | VRAM Card 0 + 1 (GiB) | Status |
|---|---|---:|---:|---|---:|---:|---|
| **`gfx11-engine v0.3.0` (`--cpu-moe-mmap`)** | `v0.3.0` | **5.337** | **0.000** | **6.752 / 3.478** | 2.986 | 23.702 + 23.730 = 47.432 | **PASS** (52.0 s) |
| `Strata-rdna3` default arena *(pinned v0.1.2)* | `ad11c0a` | 0.63 (partial) | 0.00 | 3.08 / 0.28 | 1.65 | 0.04 + 5.65 = 5.69 | **TIMEOUT** `rc=124` |
| `Strata-rdna3` `--resident-experts` *(pinned v0.1.2)* | `ad11c0a` | 33.39 | 0.00 | 42.13 / 0.79 | 40.75 | 23.70 + 23.74 = 47.44 | PASS (73.9 s) |
| `Carnelian` (`v2026.12.8`, *pinned v0.1.2*) | `a224139` | 39.54 | 0.00 | 42.54 / 4.85 | 5.25 | 23.70 + 23.01 = 46.71 | PASS (62.8 s) |
| `Pyroclast 0.6.3` (single-GPU `--gpu 0`) | `4342abb` | 55.219 | 0.000 | 54.961 / 53.559 | 0.052 | 0.124 + 20.554 = 20.678 | PASS (30.4 s) |

**Savings (`QFN UD-Q4_K_XL`):** **-28.05 GiB (-84.0%)** vs. `Strata-rdna3 --resident-experts` · **-34.20 GiB (-86.5%)** vs. `Carnelian` · **-49.88 GiB (-90.3%)** vs. `Pyroclast 0.6.3`.

### `QFN UD-Q5_K_XL` (6 shards, 147.42 GiB)

| Engine | Git SHA | Net Host RAM Drop (GiB) | Swap Delta (GiB) | `VmHWM` / `RssAnon` (GiB) | `RssFile` peak (GiB) | VRAM Card 0 + 1 (GiB) | Status |
|---|---|---:|---:|---|---:|---:|---|
| **`gfx11-engine v0.3.0` (`--cpu-moe-mmap`)** | `v0.3.0` | **3.782** | **0.004** | **6.753 / 3.480** | 3.276 | 23.819 + 23.844 = 47.663 | **PASS** (54.9 s) |
| `Strata-rdna3` default arena | `f37edc6` | 0.513 (partial) | 0.000 | 2.712 / 0.399 | 1.737 | 0.040 + 5.649 = 5.689 | **TIMEOUT** `rc=124` (300 s) |
| `Strata-rdna3` `--resident-experts` | `f37edc6` | 53.346 | **0.278** | 57.285 / 52.007 | 37.202 | 23.745 + 23.787 = 47.532 | PASS (115.0 s) |
| `Carnelian` | `efc077c` | 57.217 | **1.392** | 57.574 / 56.953 | 1.796 | 23.718 + 23.027 = 46.745 | PASS (77.9 s) |
| `Pyroclast 0.6.3` (single-GPU `--gpu 0`) | `4342abb` | 54.534 | 0.000 | 54.716 / 53.741 | 0.055 | 0.145 + 20.576 = 20.721 | PASS (34.9 s) |

**Savings (`QFN UD-Q5_K_XL`):** **-49.56 GiB (-92.9%)** vs. `Strata-rdna3 --resident-experts` (`0.278 GiB` swap) · **-53.44 GiB (-93.4%)** vs. `Carnelian` (`1.392 GiB` swap) · **-50.75 GiB (-93.1%)** vs. `Pyroclast 0.6.3`.

## Suite H — Continuous batching (`--serve --max-batch 8`, carried forward from `v0.2.0`)

`v0.3.0` `--batch-selftest --max-batch 8` PASS (`680.28 tok/s`, `5.11×` vs `B=1`); live HTTP batching matrix carried forward unchanged from `v0.2.0`:

| Model | Mode | `B=1` agg tok/s | `B=2` agg tok/s | `B=4` agg tok/s | `B=8` agg tok/s | `B=8` Scaling | `B=8` per-slot |
|---|---|---:|---:|---:|---:|---:|---:|
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | Pure XTX | 122.6 | **225.3** | **339.9** | **461.1** | **3.76×** | 57.6 tok/s |
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` | Pure XTX | 71.4 | **101.5** | **129.8** | **165.0** | **2.31×** | 20.6 tok/s |
| `QFN` `IQ3_S` `TP=2` `int8` (`--max-context 16384`) | Pure XTX | 53.8 | **81.1** | **116.7** | **155.6** | **2.89×** | 19.5 tok/s |
| `QFN` `UD-Q4_K_XL` `TP=2` `int8` (`--max-context 8192`) | `+ --cuda-moe` | 36.0 | **54.2** | **85.7** | **118.5** | **3.29×** | 14.8 tok/s |

## Suite I — Static expert sidecars (`--cuda-moe` & `--hip-moe`)

- **CUDA (`--cuda-moe`, RTX 4070 Ti `10.66 GiB`, `spills=0`, refreshed in `v0.3.0`):**
  - `QFN UD-Q4_K_XL` `4K`: Think ON **101.5 / 128.9 / 109.8 tok/s** · Think OFF **110.1 / 140.8 / 153.3 tok/s** (`DIFF=0/2048`).
  - `QFN UD-Q6_K_XL` `4K`: Think ON **51.5 / 50.5 / 51.6 tok/s** (`+20.3%` vs. `v0.2.0`) · Think OFF **47.2 / 48.5 / 71.8 tok/s** (`DIFF=0/512`).
- **Non-P2P AMD HIP (`--hip-moe`, `build/libgx_hip_moe.so`, carried forward from `v0.2.1`, `--hip-moe-selftest` PASS in `v0.3.0`):**
  - Certified live on `35B Q8_0 TP=1` + sidecar GPU 1 (`3,880/3,880` cold experts / `12.08 GiB` `100%` on sidecar): `T=1` `63.4 → 84.2 tok/s` (`+32.8%`), `--dflash2 --spec 15` `88.7 → 138.9 tok/s` (`1.57×` / `+56.6%`, `DIFF=0`, `cpu_fallback=0`).

## Suite J — AVX2 CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`, carried forward from `v0.2.0`)

`v0.3.0` `--cpu-moe-selftest` PASS across AVX-512 & AVX2 (`t1_bdiff=0`, `2row_bdiff=0`); `STRAY_NON_AVX512_SYMS == 0`. Live `QFN UD-Q4_K_XL` `--spec 0` (`v0.2.0`): AVX-512 `58.3 tok/s` · **AVX2 `55.6 tok/s` (`8.42×` over scalar, `95.4%` of AVX-512)** · scalar `6.6 tok/s` (`DIFF=0`).

## Suite K — Decode stage anatomy (`rocprofv3`, `v0.3.0`)

64-token, seed-`101`, Thinking ON, zero `GX_V03_*` env vars, paired unprofiled + `rocprofv3 --kernel-trace` capture across 6 arms:

![Decode stage anatomy (v0.3.0)](assets/stage_anatomy_v030.png)

### Unprofiled vs. `rocprofv3` Summary

| Arm | Unprof PF (`tok/s`) | Unprof Dec (`tok/s`) | `acc` % | `draft` (`ms/win`) | `verify` (`ms/win`) | Traced Kernels | Total Kernel (`ms`) | `cpu_moe` (`ms` / `%`) | `ar / p2p` (`ms`) | `qsa / idx` (`ms`) | `k_t4 / nvme` (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `35B` UD3.5 `TP=2 nvfp4` (`4K`) | 8,668.5 | **208.9** | 51.4 | 1.337 | 9.216 | 163,559 | 4,107.3 | 0.0 (0.0%) | 623.6 | 226.1 | 3.0 |
| `35B` UD3.5 `TP=2 nvfp4` (`512K`) | 8,372.1 | **232.2** | 81.0 | 1.221 | 15.502 | 1,295,275 | 118,603.3\* | 0.0 (0.0%) | 629.5 | 28,785.0 | 2.8 |
| `QFN IQ3_S TP=2 int8` (`4K`) | 1,456.2 | **134.4** | 57.9 | 1.612 | 21.444 | 166,979 | 6,440.9 | 93.6 (1.5%) | 2,387.9 | 191.9 | 76.1 |
| `QFN UD-Q4_K_XL` (`4K` Pure XTX) | 388.1 | **74.1** | 73.2 | 1.769 | 36.301 | 165,897 | 13,631.4 | 118.9 (0.9%) | **9,583.3** | 217.9 | 68.7 |
| `QFN UD-Q4_K_XL` (`4K` CUDA Sidecar) | 577.6 | **70.2**\* | 76.8 | 1.674 | 42.614 | 162,033 | 9,812.0 (`-28.0%`) | 116.3 (1.2%) | **5,798.4** (`-39.5%`) | 214.1 | 72.3 |
| `QFN UD-Q6_K_XL` (`4K` `--nvme-moe`) | 64.9 | **15.1**\* | 64.6 | 1.616 | 187.722 | 212,531 | 29,305.1 | **15,144.2 (51.7%)** | 6,158.5 | 318.6 | **466.1 (1.6%)** |

*\*Notes: `rocprofv3` tracing overhead heavily inflates `512K` traced verify (`98.9 ms/win` vs. `15.50 ms/win` unprofiled). `Q4_K_XL` and `Q6_K_XL` 64-tok anatomy captures reflect cold-`mmap` first-pass fault-in; steady-state 4K medians reach `101.5–128.9` (`Q4XL + 4070 Ti`) and `32.2–35.9 tok/s` (`Q6XL --nvme-moe`).*

## Competitor throughput comparison

Measured on identical hardware, identical GGUF files, and identical sampling settings:

| Engine | `35B` `UD-Q4_K_XL` `TP=2` | `QFN` `IQ3_S` `TP=2` | `QFN` `UD-Q4_K_XL` `TP=2` |
|---|---:|---:|---:|
| **`gfx11-engine` `v0.3.0`** | **246.4 / 310.8 / 298.0** ON · **315.5 / 341.2 / 256.3** OFF | **160.3 / 188.7 / 184.4** ON · **169.1 / 198.9 / 243.1** OFF | **80.4 / 120.3 / 94.2** ON · **98.6 / 131.4 / 117.4** OFF |
| `Carnelian` | `[TBD]` | `[TBD]` | `[TBD]` |
| `Strata-rdna3` | `[TBD]` | `[TBD]` | `[TBD]` |
| `Pyroclast` / `Crimson` / `llama.cpp` | `[TBD]` | `[TBD]` | `[TBD]` |

## Math fidelity & parity (`v0.3.0`)

Internal verification summary across all shipped `v0.3.0` execution paths (all default paths are `0-ULP` greedy / `DIFF=0` fixed-seed `DICE` distribution-exact; opt-in approximations are gated by `--kl-dump` `sym_KLD <= 1e-3` against the FP32 reference or sparse-indexer argmax + passkey recall):

| Path / Subsystem | Comparison | Measured Fidelity / Parity | Gate |
|---|---|---|---|
| **Batched `T=5` verify vs. `T=1` sequential** (`commit_gate.sh`) | Greedy logits | `worst cos = 1.00000000`, `argmax 5/5`, `top10 5/5` | `0-ULP` lossless (`PASS`) |
| **Speculative decode (`DFlash-2` + `SAM` + `EVICT`)** | `--spec 7/15` vs. `--spec 0` (`DICE`, fixed seed) | **`DIFF = 0/2048`** (`35B TP=2`, `35B TP=1`, `35B Q8_0`, `QFN IQ3_S`, `UD-Q4_K_XL`, `UD-Q5_K_XL`); **`0/512`** (`UD-Q6_K_XL` & 400B-class) | Distribution-exact (`PASS`) |
| **Multi-tier MoE (`--hip-moe` / `--cuda-moe` / `AVX-512` / `AVX2` / `--nvme-moe`)** | Sidecar, CPU, and NVMe P2P vs. GPU FP64 ref | `cos = 1.000000000` (`45/45` standalone), `t1_bdiff = 0`, `2row_bdiff = 0`, `bit_diffs = 0`, `crc_bad = 0` (`12/12` P2P) | `0-ULP` lossless (`PASS`) |
| **Tier-3 NVMe KV paging (`NV-KV+`)** | Forced `128K` spill (`--spec 15` vs. `--spec 0`, `int8` & `nvfp4`) | **`DIFF = 0/256`**, `PASSKEY = YES`, `n_posix_reads = 0`, `io_err = 0`, `dup_writes = 0` | `0-ULP` lossless (`PASS`) |
| **Continuous batching (`--serve --max-batch 8`)** | Staggered `B=4` mixed-`DICE` & chunked-prefill interleave | **`DIFF = 0/156 + 0/72`** (`--batch-selftest`) | Distribution-exact (`PASS`) |
| **Opt-in `--kv-dc-box`** (`--qsa-indexer 0 --kv-dc-box`, 0 trained weights) | Dense prefix (`0..2047`) & sparse window (`2048..2559`) vs. dense ref (`35B TP=2 int8`) | Dense prefix: **`sym_KLD = 0.000000e+00`** (`100.00%` top-1); Sparse window: **`84.57%` top-1** (`+3.12 pp` vs. model's native trained `QSAIndexer` `81.45%`); `128K` forced spill `DIFF = 0/256`, `PASSKEY = YES` | Opt-in sparse indexer (`PASS`) |
| **Chunked prefill determinism** (`commit_gate.sh` Check 7) | Repeat 4K real-prose runs (`C=512` × 2) | Bit-identical output hash (`Run1 == Run2 IDENTICAL`) | Deterministic (`PASS`) |
