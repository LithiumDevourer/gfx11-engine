# Benchmarks (`v0.6.0`)

**Status (`v0.6.0` release build, 162/162 new unique rows PASS + carried-forward `v0.3.0` baseline rows):** all `v0.6.0` uplifts, `35B Q8_0 TP=2`, `35B UD-Q4_K_XL TP=1`, `QFN IQ3_S TP=1`, Lossless Vision (`--mmproj` + `M27` batched ViT), `B=32` CoW Continuous Batching + Hybrid Radix Cache, `QFN UD-Q6_K_XL` 3-way spill isolation, `NV-KV+`, and fresh `rocprofv3` stage profiles were measured on dual/single RX 7900 XTX (`gfx1100`). All primary suites run on **pure AMD RX 7900 XTX (`--cuda-moe` OFF)**; note the full CUDA sidecar sweep was not re-run in `v0.6.0` due to host PSU/power constraints (unrelated to the engine), while `QFN UD-Q6_K_XL + --cuda-moe` and `--cuda-moe-selftest` passed on `v0.6.0` and `QFN UD-Q4_K_XL + --cuda-moe` carries forward from `v0.3.0`.

Every table uses Qwen's recommended sampling presets. Greedy (`temp=0`) is used only for private parity checks (`0-ULP` greedy equality) and never for published throughput.

## Sampling presets

| Mode | Where used | `temp` | `top_p` | `top_k` | `min_p` | `presence_penalty` | Output cap |
|---|---|---:|---:|---:|---:|---:|---:|
| Thinking ON (primary) | Headline suites, context sweep, NVMe MoE/KV, vision, sidecar | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 2,048 tok (4K); 512 tok (Q6, context sweep); 256 tok (NV-KV+); 64 tok (Suite K) |
| Thinking OFF (secondary) | Compact 4K domain table | 0.7 | 0.80 | 20 | 0.0 | 0.0\* | 1,024 tok (512 tok Q6) or EOS |

\* CLI has no `--presence-penalty` flag; `presence_penalty=0.0` is used. Fixed seeds `101`, `202`, `303` are used per trial. Fixed-seed `DICE` parity (`--spec 0` vs. speculative) passed `DIFF=0` on every tested model arm.

## Environment manifest

- **CPU / RAM / Board:** AMD Ryzen 7 7800X3D (8C/16T AVX-512), 64 GB DDR5 (~60.6 GiB usable), ASUS ProArt B850-CREATOR WIFI.
- **OS / Kernel / Driver:** Ubuntu 26.04 LTS, kernel `7.0.0-44-generic`, `amdgpu/7.2.3` DKMS, `iommu=pt`, `nohz_full=1-7 rcu_nocbs=1-7 irqaffinity=0`, `nvme_core.multipath=N`, `ais-check -v`: 4/4 `True`.
- **Storage:** OS drive Samsung 980 PRO 2TB (never used for KV/staging); scratch drive Crucial T710 2TB Gen5x4 TLC (`ext4`).
- **GPUs (primary):** two AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB each, PCIe 4.0 x8/x8).
- **GPU (optional sidecar):** NVIDIA GeForce RTX 4070 Ti (`sm_89`, 12,282 MiB GDDR6X, chipset PCIe slot — used strictly on the explicit `QFN UD-Q6_K_XL + --cuda-moe` arm).
- **Software / Verification (`audit_tu_split.py` 10/10 PASS, 17/17 zero-env selftests PASS, `0` new `dmesg gcvm`, `0` `io_err`, `0` `posix_rd`):** ROCm `core-10.2`, `SPILL_SUM == 82` on all four Qwen4/QFN production binaries (`gfx11-qfn-tp2`, `gfx11-qfn-tp1`, `gfx11-35b-tp2`, `gfx11-35b-tp1`), `0` spills on `libgx_cuda_moe.so` (`52/52`) & `libgx_hip_moe.so` (`54/54`), `STRAY_NON_AVX512_SYMS == 0`, `sizeof(gx::tp2::Args) == 1120`, `tools/commit_gate.sh` 8/8 PASS.

## Suite A/B/D — 4K domain breakdown (`v0.6.0`, median `prose / code / json` tok/s)

| Model / Quant / Topology | Mode | Prefill (`tok/s`) | Thinking ON (`prose / code / json`) | Thinking OFF (`prose / code / json`) | `--spec 0` `DIFF` | Notes |
|---|---|---:|---:|---:|---|---|
| `35B Q8_0` `TP=2` `nvfp4` | Pure XTX | 8,622–8,884 | **246.8 / 319.5 / 326.8** | **266.5 / 348.8 / 242.9** | **0/2048** | Peak `456.9` json OFF · `VmHWM 3.79 GiB` |
| `35B UD-Q4_K_XL` (UD3.5) `TP=2` `nvfp4` *(v0.3.0)* | Pure XTX | — | **246.4 / 310.8 / 298.0** | **315.5 / 341.2 / 256.3** | **0/2048** | Peak `381.5` json ON · `VmHWM 3.79 GiB` |
| `35B UD-Q4_K_XL` (UD3.5) `TP=1` `nvfp4` | Pure XTX (Ostinato) | 6,936–7,093 | **197.4 / 213.1 / 240.8** (`+5–9%`) | **208.0 / 254.2 / 243.8** (`+10.6%` prose) | **0/2048** | Card 1 `idle` · `[cal-fp]` OK · `VmHWM 4.97 GiB` |
| `QFN IQ3_S` `TP=2` `int8` *(v0.3.0)* | Pure XTX | — | **160.3 / 188.7 / 184.4** | **169.1 / 198.9 / 243.1** | **0/2048** | `VmHWM 3.01 GiB`\* |
| **`QFN IQ3_S` `TP=1` `int8`** **(NEW)** | Pure 1× XTX | 442–468 | **59.0 / 78.9 / 60.7** | **60.4 / 85.0 / 81.5** | **0/2048** | Single RX 7900 XTX (`3.84 GiB` RAM drop, `0` swap) |
| `QFN UD-Q4_K_XL` `TP=2` `int8` *(v0.3.0)* | Pure XTX | — | **80.4 / 120.3 / 94.2** | **98.6 / 131.4 / 117.4** | **0/2048** | `VmHWM 3.57 GiB`\* |
| `QFN UD-Q5_K_XL` `TP=2` `int8` | Pure XTX | 71.9–76.4 | **59.0 / 58.2 / 57.8** | **60.6 / 57.9 / 54.2** | **0/2048** | `prose` ON peak `65.6`, `json` OFF peak `73.8` |

## Lossless Vision (`--mmproj` + `M27` Batched ViT, `35B Q8_0 TP=2`, `1920×1080` PNG OCR)

`--mmproj-selftest` PASS on both `gfx11-35b-tp2` (`cos=0.99999903`, `max_abs=0.000987`) and `gfx11-qfn-tp1`:

| Benchmark | Residency | Total Prefill+ViT (`ms`) | LLM Prefill (`tok/s`) | Decode (`tok/s`) | `DIFF` | Notes |
|---|---|---:|---:|---:|---:|---|
| Single `1080p` (`2,065` prompt tok) | `vram` | **1,864.3** | 7,683.9 | **185.7** | **0/13** vs `dram` | `VmHWM 4.455 GiB` (`+0.82 GiB` ViT VRAM) |
| Single `1080p` (`2,065` prompt tok) | `dram` | **1,881.4** | 7,773.3 | **182.1** | **0/13** vs `vram` | **`0 B` persistent ViT VRAM** (`21.47` vs `22.30 GiB`) |
| `10 × 1080p` (`20,452` prompt tok) | `legacy` (seq ViT) | 93,284.5 | 8,644.9 | 312.3 | — | Sequential per-image baseline (`116.2 s` wall) |
| `10 × 1080p` (`20,452` prompt tok) | **`M27` `vram`** | **17,965.2** (**`5.19×`**) | 8,631.0 | **304.6** | — | `40.63 s` wall (`2.86×` end-to-end speedup) |
| `10 × 1080p` (`20,452` prompt tok) | **`M27` `dram`** | **17,990.6** (**`5.19×`**) | 8,630.3 | **305.9** | — | Matches `vram` within `0.1%`, saves `0.84 GiB` VRAM |
| 50-Turn CUA Loop (`1080p` HTTP `--serve`) | `vram` (`B=4`) | — | 9,088–9,160 | — | — | **50/50 HTTP 200**, `p50=221.6 ms`, `ΔVRAM = +0.004 GiB` |

## Suite H — `B=32` CoW Continuous Batching & Hybrid Radix Prefix Cache (`35B Q8_0 TP=2`)

Suite H tests two separate regimes on `Qwen4-35B-A3B` `Q8_0` (`TP=2`, pure dual RX 7900 XTX, `nvfp4` KV):

### 1. Engine kernel floor (`--batch-selftest --max-batch 32`, `--spec 0`, `ctx=64`)

Pure steady-state batched decode with **no speculative decoding** (`1 tok/step` per slot, no HTTP or prefill overhead). This measures raw multi-slot scaling (`DFlash-2` is what lifts single-stream `B=1` from `140.7–183.3 tok/s` to `247–327 tok/s` in Suite A):

| Batch (`B`) | Step (`ms`) | Per-stream (`tok/s`) | Total (`tok/s`) | Scaling vs `B=1` |
|---:|---:|---:|---:|---:|
| 1 | 5.456 | 183.3 | 183.3 | 1.00× |
| 2 | 6.805 | 147.0 | 293.9 | 1.60× |
| 4 | 8.603 | 116.2 | **464.9** | 2.54× |
| 8 | 10.931 | 91.5 | **731.9** | 3.99× |
| 16 | 16.310 | 61.3 | **981.0** | 5.35× |
| 32 | 31.246 | 32.0 | **1,024.1** | **5.59×** |

Parity checks: `B=4` staggered `DICE` **`0/156 diffs`**, chunked-prefill interleave **`0/72 diffs`**, `B=32` multislot `DICE` **`0/512 diffs`** (`891.2 tok/s`).

### 2. Live HTTP server (`--serve --max-batch 32 --dflash2 auto --spec 15`, Sarathi `tau=256`)

Measured end-to-end with `tools/bench_multi_agent_v05.py` over short **256-token** completions (`Agg tok/s = total_completion_tokens / total_wall_time`, so it includes prompt prefill, queuing/TTFT, and HTTP/SSE overhead). `DFlash-2` (`--spec 15`) accelerates `B=1`; once `B >= 2` slots are active simultaneously, the server switches to `1 tok/step` multi-slot batched decode.

**M4 — Throughput Sweep:** clean concurrent burst of short prompts (`256`-token replies). At `B=4..32`, all requests arrive simultaneously and chunk-prefill (`--prefill-batch-chunk 256`) before decoding, so TTFT dominates a 256-token reply.

| `B` | OK | Agg `tok/s` | Per-Slot `tok/s` | TTFT p50 | ITL p99 |
|---:|---:|---:|---:|---:|---:|
| 1 | 1/1 | 218.5 | **248.5** | 145 ms | 21.0 ms |
| 4 | 4/4 | 222.4 | 92.1 | 1,078 ms | 75.1 ms |
| 8 | 8/8 | 289.7 | 60.6 | 2,498 ms | 79.2 ms |
| 16 | 16/16 | **353.6** | 39.8 | 5,243 ms | 93.0 ms |
| 32 | 32/32 | 352.3 | 21.5 | 10,624 ms | 113.9 ms |

**M1 — Shared-Repo Coding Swarm:** `14.5K`-token prompts sharing a `13,632`-token codebase prefix cached in the hybrid GDN/QSA radix cache (`93.7%–93.8%` prefix hit rate) plus `~900` unique suffix tokens prefilled per request.

| `B` | OK | Agg `tok/s` | Per-Slot `tok/s` | TTFT p50 | ITL p50 / p99 | Prefix Reuse |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1/1 | 128.7 | 139.0 | 147 ms | 7.4 / 402 ms | 93.8% |
| 4 | 4/4 | 217.8 | 88.9 | 1,038 ms | 11.0 / 634 ms | 93.8% |
| 8 | 8/8 | 242.7 | 62.2 | 2,176 ms | 14.5 / 789 ms | 93.8% |
| 16 | 16/16 | 268.5 | 41.1 | 4,497 ms | 22.9 / 1,745 ms | 93.8% |
| 32 | 32/32 | **271.1** | 22.8 | 9,009 ms | 43.1 / 2,360 ms | 93.7% |

**M2 — Structured `json_schema` & Tool-Call Swarm:** grammar-constrained JSON and tool-call responses. CPU logit-masking runs every token and disables speculative decoding, trading `B=1` speed for **100% schema validity** at every concurrency level.

| `B` | OK | Agg `tok/s` | Per-Slot `tok/s` | TTFT p50 | ITL p50 / p99 | Schema Valid |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1/1 | 48.1 | 54.7 | 312 ms | 0.02 / 98 ms | 100% |
| 4 | 4/4 | 109.2 | 40.8 | 1,065 ms | 18.8 / 120 ms | 100% |
| 8 | 8/8 | 125.7 | 23.0 | 1,685 ms | 34.9 / 134 ms | 100% |
| 16 | 16/16 | **139.5** | 13.5 | 3,139 ms | 59.6 / 176 ms | 100% |
| 32 | 32/32 | 136.0 | 7.7 | 6,050 ms | 107.7 / 230 ms | 100% |

**M3 — Staggered Poisson ITL Stress:** requests arrive staggered over time while heavy `8K`-token prefill bursts arrive mid-decode. `Agg tok/s` includes arrival gaps and `8K` prefill stalls; the target metric is bounding decode `ITL p99 <= 194 ms` via Sarathi `tau=256`.

| Decode `C` | OK | Mixed Agg `tok/s` | Decode ITL p50 / p99 | Prefill TTFT p50 |
|---:|---:|---:|---:|---:|
| 1 | 4/4 | 26.3 | 76.6 / 114.3 ms | 11,970 ms |
| 4 | 7/7 | 73.4 | 80.3 / 154.7 ms | 12,875 ms |
| 8 | 11/11 | 113.6 | 84.3 / 158.8 ms | 14,859 ms |
| 16 | 19/19 | 177.9 | 92.6 / 194.4 ms | 17,822 ms |
| 32 | 35/35 | **279.6** | **44.4 / 115.8 ms** | 26,914 ms |

## Tier-4 NVMe-to-GPU P2P MoE & `QFN UD-Q6_K_XL` 3-Way Spill Isolation (`v0.6.0`, `512` cap, s101)

| Arm | Think ON (`prose / code / json`) | Prefill (`tok/s`) | `DIFF` | `VmHWM` (GiB) | P2P / Safety |
|---|---:|---:|---|---:|---|
| `Q6` Arm A (`--nvme-moe` OFF, warm `mmap`, Pure XTX) | **43.0 / 41.5 / 41.7** | 62.2–65.9 | — | 45.47 | Pure AMD XTX + zero-copy `mmap` |
| `Q6` Arm B (`--nvme-moe` auto small-spill, Pure XTX) | **33.3 / 32.3 / 33.6** | 61.9–65.3 | **0/512** | 43.47 | `1,923–5,468` P2P exps, `8.26–8.82 GB/s`, `posix_rd=0`, `io_err=0` |
| `Q6` Arm C (`--cuda-moe`, 0 NVMe spill, RTX 4070 Ti) | **52.9\* / 51.5 / 50.8** | 54.5–60.4 | **0/512** | 34.12 | `2,563` exps (`10.64 GiB`, `spills=0`; Think OFF `45.3 / 49.2 / 59.2`) |
| **400B-Class** (`--nvme-moe-ddr5-gib 16`, `4K`, Pure XTX) | `prose`: **32.7** · `code`: **29.2** | **161.9 / 150.5** | **0/512** (×2) | 26.79–30.48 | `[nvw4-pf]` auto-ON, `6.98–7.87 GB/s`, `posix_rd=0`, `io_err=0` |
| `Q6` Arm B + `S3a` Vision (`1080p`, `auto -> dram`) | `18.4` (`35` tok) | 48.8 | — | 3.62 | `307` P2P exps (`8.37 GB/s`), `posix_rd=0`, `io_err=0` |

*\*Warm page-cache `prose` (`s303=52.9`, Gate 4 3× `s101=52.1–53.5`).*

## Suite C & E — Long-Context Pure-VRAM & Tier-3 NVMe KV Paging (`NV-KV+`, Pure XTX)

| Model / Ctx / Mode | Seeds | Prefill (`tok/s`) | Decode (`tok/s`) | `DIFF` | `reuse%` | `VmHWM` (GiB) | Safety (`posix / io / dup`) |
|---|---:|---:|---:|---|---:|---:|---|
| `35B Q8_0 TP=2 nvfp4` `128K` Pure-VRAM | 2 (`101,202`) | **10,555.5** | **202.1** (`192.6 / 211.6`) | — | — | 3.791 | `0 / 0 / 0` |
| `35B Q8_0 TP=2 nvfp4` `512K` Pure-VRAM | 1 (`101`) | **8,493.3** | **251.0** | — | — | 3.792 | `0 / 0 / 0` |
| `35B Q8_0 TP=2 int8` `128K` `NV-KV+` (`256` cap) | 1 (`101`) | 2,839.0 | **129.4** (`spec0=89.2`, **`1.45×`**) | **0/256** | 81.7% | 3.947 | `0 / 0 / 0` |
| `35B Q8_0 TP=2 nvfp4` `128K` `NV-KV+` (`256` cap) | 1 (`101`) | 2,898.9 | **146.9** (`spec0=87.1`, **`1.69×`**) | **0/256** | 85.5% | 3.939 | `0 / 0 / 0` |
| `35B UD-Q4_K_XL TP=1 int8` `34K` `NV-KV+` (`256` cap) | 1 (`101`) | 3,462.1 | **129.1** | — | 96.3% | 3.388 | `0 / 0 / 0` |
| `35B UD-Q4_K_XL TP=2 nvfp4` `950K` Pure-VRAM *(v0.3.0)* | 1 (`101`) | **7,235.6** | **193.5** | — | — | 3.788 | `0 / 0 / 0` |
| `QFN IQ3_S TP=2 int8` `128K` Pure-VRAM *(v0.3.0)* | 2 (`101,202`) | **5,268.0** | **162.2 / 159.3** | — | — | 8.99 | `0 / 0 / 0` |
| Opt-in `--qsa-indexer 0 --kv-dc-box` `35B` `128K` *(v0.3.0)* | 1 (`101`) | — | **90.4** | **0/256** | — | — | `0 / 0 / 0` |

## Suite G — Host RAM & VRAM footprint shootout (Pure RX 7900 XTX)

### `v0.6.0` New 1-Token & Production Footprints (`0 B` GPU-pinned cold-expert RAM)

| Model / Config | Mode | Net Host RAM Drop (GiB) | Swap Delta (GiB) | `VmHWM` / `RssAnon` (GiB) | `RssFile` peak (GiB) | VRAM 0+1 peak (GiB) |
|---|---|---:|---:|---|---:|---:|
| **`35B Q8_0 TP=2` (`nvfp4`)** | 1-tok `32K` / `512K` | **2.544 / 2.501** | **0.000** | **3.791 / 2.364** | 1.472 | `42.58 / 45.80` |
| **`35B Q8_0 TP=2` + Vision (`dram` / `vram`)** | Single `1080p` | **2.376 / 2.592** | **0.000** | **4.511 / 2.127** | 1.795 | `42.54 / 43.37` |
| **`35B UD-Q4_K_XL` v3.5 `TP=1` (`nvfp4`)** | 1-tok `32K` | **2.646** | **0.000** | **4.971 / 2.620** | 1.892 | `23.998` (Card 1 idle) |
| **`QFN IQ3_S TP=1` (`int8`)** *(125B, 1× XTX)* | 1-tok `32K` | **3.842** | **0.000** | **8.973 / 3.793** | 5.100 | `23.308` (Card 1 idle) |
| **`QFN UD-Q6_K_XL TP=2` (`--nvme-moe`)** | `4K` `512`-tok | **3.945** | **0.000** | **43.472 / 3.519** | 39.072 | `47.719` |

### 4-Engine Host RAM Shootout (`QFN UD-Q4_K_XL` & `UD-Q5_K_XL`, `v0.3.0` carried forward — identical `RssAnon`)

| Model | Engine | Git SHA | Net Host RAM Drop (GiB) | Swap Delta (GiB) | `VmHWM` / `RssAnon` (GiB) | `RssFile` peak (GiB) | VRAM 0+1 peak (GiB) | Status |
|---|---|---|---:|---:|---|---:|---:|---|
| `QFN UD-Q4_K_XL` | **`gfx11-engine`** (`--cpu-moe-mmap`) | `v0.3.0` | **5.337** | **0.000** | **6.752 / 3.478** | 2.986 | 47.432 | **PASS** (52.0 s) |
| `QFN UD-Q4_K_XL` | `Strata-rdna3` default arena | `ad11c0a` | 0.63 (partial) | 0.00 | 3.08 / 0.28 | 1.65 | 5.69 | **TIMEOUT** `rc=124` |
| `QFN UD-Q4_K_XL` | `Strata-rdna3` `--resident-experts` | `ad11c0a` | 33.39 | 0.00 | 42.13 / 0.79 | 40.75 | 47.44 | PASS (73.9 s) |
| `QFN UD-Q4_K_XL` | `Carnelian` (`v2026.12.8`) | `a224139` | 39.54 | 0.00 | 42.54 / 4.85 | 5.25 | 46.71 | PASS (62.8 s) |
| `QFN UD-Q4_K_XL` | `Pyroclast 0.6.3` (`--gpu 0`) | `4342abb` | 55.219 | 0.000 | 54.961 / 53.559 | 0.052 | 20.678 | PASS (30.4 s) |
| `QFN UD-Q5_K_XL` | **`gfx11-engine`** (`--cpu-moe-mmap`) | `v0.3.0` | **3.782** | **0.004** | **6.753 / 3.480** | 3.276 | 47.663 | **PASS** (54.9 s) |
| `QFN UD-Q5_K_XL` | `Strata-rdna3` default arena | `f37edc6` | 0.513 (partial) | 0.000 | 2.712 / 0.399 | 1.737 | 5.689 | **TIMEOUT** `rc=124` |
| `QFN UD-Q5_K_XL` | `Strata-rdna3` `--resident-experts` | `f37edc6` | 53.346 | **0.278** | 57.285 / 52.007 | 37.202 | 47.532 | PASS (115.0 s) |
| `QFN UD-Q5_K_XL` | `Carnelian` | `efc077c` | 57.217 | **1.392** | 57.574 / 56.953 | 1.796 | 46.745 | PASS (77.9 s) |
| `QFN UD-Q5_K_XL` | `Pyroclast 0.6.3` (`--gpu 0`) | `4342abb` | 54.534 | 0.000 | 54.716 / 53.741 | 0.055 | 20.721 | PASS (34.9 s) |

## Suite I & J — Static Expert Sidecars & AVX2 CPU-MoE Fallback

- **CUDA (`--cuda-moe`, RTX 4070 Ti `10.64 GiB`, `spills=0`, `GX_CU_API_VERSION 3`):** `QFN UD-Q6_K_XL` `4K` Think ON **52.9 (warm) / 51.5 / 50.8 tok/s** · Think OFF **45.3 / 49.2 / 59.2 tok/s** (`DIFF=0/512`, measured on `v0.6.0`). Full CUDA sidecar sweep (including `QFN UD-Q4_K_XL`) was not re-run in `v0.6.0` due to host PSU/power limits; `v0.3.0` `QFN UD-Q4_K_XL + --cuda-moe` (**101.5 / 128.9 / 109.8** ON, **110.1 / 140.8 / 153.3** OFF) carries forward.
- **Non-P2P AMD HIP (`--hip-moe`, `build/libgx_hip_moe.so`, `54/54` `0`-spill kernels, `--hip-moe-selftest` PASS in `v0.6.0`):** `35B Q8_0 TP=1` + sidecar GPU 1 (`12.08 GiB` cold experts, `v0.2.1` carried forward): `T=1` `63.4 → 84.2 tok/s` (`+32.8%`), `--spec 15` `88.7 → 138.9 tok/s` (`1.57×`, `DIFF=0`).
- **AVX2 CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`):** `v0.6.0` `--cpu-moe-selftest` PASS across AVX-512 & AVX2 (`t1_bdiff=0`, `2row_bdiff=0`); `STRAY_NON_AVX512_SYMS == 0`. Live `QFN UD-Q4_K_XL` `--spec 0` (`v0.2.0` carried forward): AVX2 **55.6 tok/s** (`8.42×` over scalar, `95.4%` of AVX-512).

## Suite K — Decode Stage Anatomy (`rocprofv3`, `v0.6.0`)

64-token, seed-`101`, Thinking ON, zero tuning env vars, pure dual RX 7900 XTX (`--cuda-moe` OFF):

![Decode stage anatomy (v0.6.0)](assets/stage_anatomy_v060.png)

| Arm | Unprof PF / Dec (`tok/s`) | `draft` / `verify` (`ms/win`) | Traced Kernels | Total Kernel (`ms`) | `cpu_moe` (`ms` / `%`) | `ar / p2p` (`ms`) | `moe` (`ms`) | `gdn` (`ms`) | `qsa / idx` (`ms`) | `wmma` (`ms`) | `df2` (`ms`) | `k_t4 / nvme` (`ms`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `35B Q8_0 TP=2 nvfp4` (`4K`) | 8,634.9 / **194.2** (`0/64`) | 1.319 / 10.474 | 162,792 | **4,461.29** | 0.00 (0.0%) | 1,203.44 | 1,201.62 | 496.24 | 296.33 | 275.12 | 146.13 | 37.90 |
| `QFN UD-Q6_K_XL` (`4K` `--nvme-moe`) | 64.9 / **18.2** (`+20.5%`) | 1.720 / 124.200 | 212,154 | **25,974.76** (`-11.4%`) | **12,195.72 (47.0%, `-19.5%`)** | 7,220.01 | 2,465.61 | 554.75 | 369.14 | 1,308.30 | 171.69 | **486.73 (1.9%)** |

## Math fidelity & parity (`v0.6.0`)

Internal verification summary across all shipped `v0.6.0` execution paths:

| Path / Subsystem | Comparison | Measured Fidelity / Parity | Gate |
|---|---|---|---|
| **Batched `T=5` verify vs. `T=1` sequential** (`commit_gate.sh`) | Greedy logits | `worst cos = 1.00000000`, `argmax 5/5`, `top10 5/5`, `8/8 PASS` | `0-ULP` lossless (`PASS`) |
| **Speculative decode (`DFlash-2` + `SAM` + `EVICT` + `DDTree`)** | `--spec 7/15` vs. `--spec 0` (`DICE`, fixed seed) | **`DIFF = 0/2048`** (`35B Q8_0 TP=2`, `35B UD3.5 TP=1`, `QFN IQ3_S TP=1`, `QFN Q5_K_XL`); **`0/512`** (`Q6_K_XL` & 400B-class); **`0/64`** (`35B Q8_0` `4K`) | Distribution-exact (`PASS`) |
| **Vision (`--mmproj` + `M27` ViT)** | `vram` vs `dram` residency & `--mmproj-selftest` | `cos = 0.99999903`, `max_abs = 0.000987`, **`DIFF = 0/13`** (`vram` vs `dram`), 50/50 CUA HTTP 200 | Lossless (`PASS`) |
| **Continuous batching (`B=32`) + Hybrid Radix Cache** | `--batch-selftest --max-batch 32` & `--serve-selftest` | **`DIFF = 0/156` (`B=4`) + `0/72` (chunked) + `0/512` (`B=32` `DICE`)**, `100%` `json_schema` valid | Distribution-exact (`PASS`) |
| **Multi-tier MoE (`--hip-moe` / `--cuda-moe` / `AVX-512` / `AVX2` / `--nvme-moe`)** | Sidecar, CPU, and NVMe P2P vs. reference | `t1_bdiff = 0`, `2row_bdiff = 0`, `spills = 0`, `crc_bad = 0` (`12/12` P2P) | `0-ULP` lossless (`PASS`) |
| **Tier-3 NVMe KV (`NV-KV+`) & `QSA_QUAD` / `PfLoan`** | `128K` forced spill & selftests | **`DIFF = 0/256`**, `n_posix_reads = 0`, `io_err = 0`, `--qsa-exact-selftest` `0-ULP`, `--pf-loan-selftest` `512/512` FNV-1a exact | `0-ULP` lossless (`PASS`) |
| **Opt-in `--kv-dc-box`** *(v0.3.0)* | `--qsa-indexer 0 --kv-dc-box` vs dense ref | Dense prefix `sym_KLD = 0.000000e+00` (`100%` top-1); sparse `84.57%` top-1 (`+3.12 pp` vs native `QSAIndexer`); `128K` `DIFF = 0/256` | Opt-in sparse indexer (`PASS`) |
