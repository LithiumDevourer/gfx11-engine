# Benchmarks (`v0.2.0`)

**Status (`v0.2.0` release build, 92 new trials + 261 carried-forward `v0.1.2` baseline trials):** all `v0.2.0` systems and `> 5%` uplifts below were freshly measured on dual RX 7900 XTX (`gfx1100`); unchanged `< 5%` single-stream `v0.1.2` rows are carried forward verbatim (marked `v0.1.2`). All primary suites run on **pure dual RX 7900 XTX (`--cuda-moe` OFF)**; optional RTX 4070 Ti CUDA sidecar results are reported in [Suite I — CUDA Static Expert Sidecar](#suite-i--cuda-static-expert-sidecar---cuda-moe-rtx-4070-ti) and [Suite K — Decode Stage Anatomy](#suite-k--decode-stage-anatomy-rocprofv3).

Every table uses Qwen's recommended sampling presets. Greedy (`temp=0`) is used only for private parity checks (0-ULP greedy equality against the reference) and never for published throughput.

## Sampling presets

| Mode | Where used | `temp` | `top_p` | `top_k` | `min_p` | `presence_penalty` | Output cap |
|---|---|---:|---:|---:|---:|---:|---:|
| Thinking ON (primary) | Headline suites, context sweep, batching, sidecar | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 2,048 tok (4K); 512 tok (Q6, context sweep); 64 tok (Suite K) |
| Thinking OFF (secondary) | Compact 4K domain table | 0.7 | 0.80 | 20 | 0.0 | 0.0\* | 1,024 tok (512 tok Q6) or EOS |

\* CLI has no `--presence-penalty` flag; `presence_penalty=0.0` is used.

Fixed seeds `101`, `202`, `303` are used per trial. Fixed-seed `DICE` parity (`--spec 0` vs. speculative, same prompt, seed, and sampling settings) passed `DIFF=0` on every tested model arm and new feature. Summary tables report Combined and Think tok/s (Answer tok/s is recorded in raw logs and omitted from summary tables because short `<50`-token answer spans produce timing noise). On `TP=1` rows, Card 1 is shown as `idle`.

## Environment manifest

- **CPU:** AMD Ryzen 7 7800X3D (8 cores / 16 threads, AVX-512 enabled).
- **Motherboard:** ASUS ProArt B850-CREATOR WIFI.
- **RAM:** 64 GB DDR5 (~60.6 GiB usable).
- **OS / kernel / driver:** Ubuntu 26.04 LTS, kernel `7.0.0-44-generic`, `amdgpu/7.2.3` DKMS, cmdline includes `iommu=pt`, `nohz_full=1-7 rcu_nocbs=1-7 irqaffinity=0`, `nvme_core.multipath=N`, `ais-check -v`: 4/4 `True` (`Kernel P2PDMA`, `HIP runtime`, `amdgpu`, `hipFile-capable volume`).
- **Storage:** OS drive `nvme0n1` (Samsung 980 PRO 2TB, never used for KV/staging); scratch drive `nvme1n1` (Crucial T710 2TB Gen5x4 TLC, `ext4`).
- **GPUs (primary):** two AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB each, PCIe 4.0 x8/x8); PCI `0000:07:00.0` = HIP Card 0 (`305 W`), `0000:03:00.0` = HIP Card 1 (`283 W`).
- **GPU (optional sidecar, Suite I & K-sidecar only):** NVIDIA GeForce RTX 4070 Ti (`sm_89`, driver `620.73.04`, 12,282 MiB GDDR6X, chipset PCIe slot).
- **Software / binary MD5s:** ROCm `core-10.2` (`HIP 7.17.26434`); `gfx11-qfn-tp2` `e0e29e3534b9f71d16766c17443853be`, `gfx11-35b-tp2` `49225c4660d208d5c0cbb00a9b20df53`, `gfx11-35b-tp1` `241ef4769fc8774e3c30b09ca75b47d4`, `libgx_cuda_moe.so` `1082d8ca41a3c335966a3aa01334924f` (`SPILL_SUM == 82` across all 3 HIP binaries, `0 B` spills on CUDA). Frozen prompts & `.cal` files SHA-256-verified identical to `v0.1.2`.

## Suite A/B/D — 4K domain breakdown (Pure RX 7900 XTX, Thinking OFF / ON)

Existing `v0.1.2` rows (`< 5%` single-stream change) are carried forward verbatim alongside newly measured `v0.2.0` `QFN UD-Q5_K_XL` and `UD-Q6_K_XL` rows.

| Model / KV / topology | Mode | Combined tok/s (med; min–max or `prose/code/json`) | `--spec 0` | `VmHWM` / `MAXRSS` | Peak VRAM (Card 0 / Card 1) | `DIFF=0` |
|---|---|---|---:|---:|---|---|
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` *(v0.1.2)* | OFF / ON | **256.4** (156.3–293.6) / **185.7** (174.7–222.5) | — | 4.84 GB | 24.0 GiB / idle | PASS |
| `35B` `UD-Q4_K_XL` `TP=2` `int8` *(v0.1.2)* | OFF / ON | **330.6** (216.9–375.6) / **255.1** (226.8–317.9) | — | 3.68 GB | 15.3 / 14.9 GiB | PASS |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` *(v0.1.2)* | OFF / ON | **343.1** (215.3–365.4) / **268.0** (228.2–342.1) | — | 3.68 GB | 15.2 / 14.8 GiB | PASS |
| `35B` `Q8_0` `TP=2` `int8` *(v0.1.2)* | OFF / ON | **290.5** (221.3–343.9) / **263.7** (215.9–280.5) | — | 3.83 GB | 21.6 / 21.2 GiB | PASS |
| `35B` `Q8_0` `TP=2` `nvfp4` *(v0.1.2)* | OFF / ON | **304.1** (205.6–395.5) / **255.1** (209.6–309.1) | — | 3.83 GB | 21.5 / 21.1 GiB | PASS |
| `QFN` `IQ3_S` `TP=2` `int8` *(v0.1.2)* | OFF / ON | **175.7** (137.2–197.9) / **166.0** (138.6–177.2) | — | 5.87 GiB\* | 23.67 / 23.70 GiB | PASS |
| `QFN` `UD-Q4_K_XL` `TP=2` `int8` *(v0.1.2)* | OFF / ON | **104.4** (96.5–132.5) / **110.3** (104.0–120.9) | — | 6.75 GiB\* | 23.70 / 23.73 GiB | PASS |
| **`QFN` `UD-Q5_K_XL` `TP=2` `int8`** (`v0.2.0`) | OFF | **56.6** (`51.3–55.4` / `55.3–56.6` / `67.0–83.6`) | — | 38.1–51.6 GiB | 23.80 / 23.82 GiB | PASS |
| **`QFN` `UD-Q5_K_XL` `TP=2` `int8`** (`v0.2.0`) | ON | **57.9** (`58.7–63.9` / `55.8–57.9` / `55.2–58.8`) | 44.8 | 51.9–56.8 GiB | 23.80 / 23.82 GiB | **0/2048** |
| **`QFN` `UD-Q6_K_XL` `TP=2` `int8`** (`--nvme-moe` OFF) | OFF / ON | **41.9** (`41.9/39.7/48.2`) / **39.2** (`40.5/37.0/39.2`) | 31.3 | 38.4–50.9 GiB | 23.96 / 23.94 GiB | **0/512** |
| **`QFN` `UD-Q6_K_XL` `TP=2` `int8`** (`--nvme-moe` auto) | OFF / ON | **29.9** (`29.9/27.0/35.4`) / **27.1** (`26.3/27.1/28.3`) | 19.2 | 29.8–40.9 GiB | 23.97 / 23.94 GiB | **0/512** |

\*1-token `--cpu-moe-mmap` startup `VmHWM`; during multi-turn 4K runs, reclaimable page-cache `VmHWM` reflects faulted GGUF slices while unreclaimable `RssAnon` remains `2.83–3.48 GiB`. Carried-forward `v0.1.2` `35B` rows report `MAXRSS` in decimal `GB`; `v0.2.0` rows report `VmHWM` in `GiB`. `QFN UD-Q6_K_XL --nvme-moe` auto streams `15.4K–25.6K` experts at `8.11–9.33 GB/s` (`posix_rd=0`, `io_err=0`); on short 4K prompts where the active working set fits inside warm Linux page cache, `--nvme-moe` OFF is faster while `--nvme-moe` shines when cold weights exceed DDR5 (see 400B-class preview below).

## Suite C — Long-context `> 5%` uplifts (`128K -> 950K`, Pure RX 7900 XTX)

Thinking ON, zero prefix cache, `512`-token cap. `Qwen4-35B-A3B` runs auto-sized **pure-VRAM KV** (`mapped host 0.0 MiB`) with `v0.2.0` zero-spill `QSA+idx` prefill/decode; `QFN IQ3_S` `128K` auto-sizes to **pure-VRAM KV**. Unchanged `4K–256K` (`35B`) and `4K–64K` (`QFN`) rows from `v0.1.2` remain valid.

| Model / Context | Seeds | Prefill (`tok/s`) | vs. `v0.1.2` | Decode (`tok/s`) | vs. `v0.1.2` | `VmHWM` (GiB) | Peak VRAM 0/1 (GiB) |
|---|---:|---:|---:|---:|---:|---:|---|
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` **`512K`** | 2 (`101,202`) | **7,961.4 / 7,934.9** | **3.49×** (vs `2,279.4`) | **213.2 / 199.2** | **1.91× / 1.78×** (vs `111.8`) | **3.615** (`-40%`) | 16.34 / 16.78 |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` **`950K`** | 1 (`101`) | **6,534.7** | **3.69×** (vs `1,771.6`) | **201.9** | **2.27×** (vs `89.0`) | **3.612** (`-56%`) | 17.98 / 18.41 |
| `QFN` `IQ3_S` `TP=2` `int8` **`128K`** | 2 (`101,202`) | **5,264.9 / 5,269.9** | **+76.2%** (vs `2,988.7`) | **150.9 / 154.1** | **+61.0%** (vs `93.7`) | **8.935** (`-55%`) | 23.71 / 23.72 |
| `QFN` `UD-Q4_K_XL` `TP=2` `int8` **`128K`** | 2 (`101,202`) | 2,255.8 / 2,369.5 | mmap fault-in | 51.8 / 54.9 | mmap fault-in | **27.912** | 23.72 / 23.75 |

## Suite G — Host RAM & VRAM footprint shootout (Pure RX 7900 XTX)

Matched `--max-context 32768`, `--kv int8`, minimal 1-token forward pass on 16-token prompt, 2 Hz `/proc` + sysfs sampler. Competitor rows are pinned from `v0.1.2` (`Strata-rdna3 ad11c0a`, `Carnelian a224139`).

| Model | Engine | Net host RAM drop (GiB) | `VmHWM` / `RssAnon` / `RssFile` (GiB) | VRAM Card 0 + 1 (GiB) | Status |
|---|---|---:|---|---|---|
| `QFN IQ3_S` | **gfx11-engine v0.2.0** (`--cpu-moe-mmap`) | **4.092** | 5.865 / 2.830 / 2.821 | 23.671 + 23.695 = 47.366 | **PASS** (35.5 s) |
| `QFN IQ3_S` | gfx11-engine v0.1.2 | 17.40 | 17.95 / 15.11 / 2.94 | 23.67 + 23.70 = 47.37 | PASS |
| `QFN IQ3_S` | Strata-rdna3 `ad11c0a` | 47.85 | 48.31 / 47.47 / 3.20 | 23.66 + 23.73 = 47.39 | PASS |
| `QFN IQ3_S` | Carnelian `a224139` | 47.63 | 48.42 / 47.59 / 1.96 | 23.67 + 22.97 = 46.64 | PASS |
| `QFN UD-Q4_K_XL` | **gfx11-engine v0.2.0** (`--cpu-moe-mmap`) | **4.455** | 6.753 / 3.478 / 3.148 | 23.702 + 23.729 = 47.431 | **PASS** (47.6 s) |
| `QFN UD-Q4_K_XL` | gfx11-engine v0.1.2 | 48.91 | 49.75 / 44.88 / 2.93 | 23.71 + 23.73 = 47.44 | PASS (50.1 s) |
| `QFN UD-Q4_K_XL` | Strata-rdna3 default arena | 0.63 partial | 3.08 / 0.28 / 1.65 | 0.04 + 5.65 = 5.69 | TIMEOUT `rc=124` |
| `QFN UD-Q4_K_XL` | Strata-rdna3 `--resident-experts` | 33.39 | 42.13 / 0.79 / 40.75 | 23.70 + 23.74 = 47.44 | PASS (73.9 s) |
| `QFN UD-Q4_K_XL` | Carnelian `a224139` | 39.54 | 42.54 / 4.85 / 5.25 | 23.70 + 23.01 = 46.71 | PASS (62.8 s) |
| `QFN UD-Q5_K_XL` (147.42 GiB) | **gfx11-engine v0.2.0** (`--cpu-moe-mmap`) | **4.961** | 6.748 / 3.480 / 3.290 | 23.803 + 23.824 = 47.627 | **PASS** (58.6 s) |
| `QFN UD-Q6_K_XL` (157.55 GiB) | **gfx11-engine v0.2.0** (`--nvme-moe` OFF) | **5.098** | 6.753 / 3.480 / 3.167 | 23.961 + 23.936 = 47.897 | **PASS** (59.6 s) |
| `QFN UD-Q6_K_XL` (157.55 GiB) | **gfx11-engine v0.2.0** (`--nvme-moe` ON, cold pack) | **4.974** | 20.020 / 3.464 / 14.758 | 23.965 + 23.938 = 47.903 | **PASS** (88.1 s) |

- **`QFN IQ3_S` savings:** **-13.31 GiB (-76.5%)** vs. `v0.1.2` · **-43.76 GiB (-91.4%)** vs. `Strata-rdna3` · **-43.54 GiB (-91.4%)** vs. `Carnelian`.
- **`QFN UD-Q4_K_XL` savings:** **-44.46 GiB (-90.9%)** vs. `v0.1.2` · **-28.94 GiB (-86.7%)** vs. `Strata-rdna3 --resident-experts` · **-35.09 GiB (-88.7%)** vs. `Carnelian`.

## Unified NVMe-to-GPU P2P transport (`--nvme-p2p-selftest`) & 400B-Class Tier-4 Preview

- **`--nvme-p2p-selftest`:** **12/12 PASS** — Branch B strict `HipFile` P2P: GPU 0 **`12.06 GB/s`**, GPU 1 **`12.07 GB/s`** (`n_nvfs_rd=160, n_posix_rd=0`); Branch A `io_uring SQPOLL`: **`14.21 GB/s`** (`crc_bad=0`, 256 MiB IEEE CRC32 bit-exact).
- **400B-class Tier-4 NVMe P2P preview (`QFN UD-Q6_K_XL --nvme-moe --nvme-moe-ddr5-gib 16`, `48.42 GiB` live NVMe P2P, `512` cap s101):**
  - `prose_4k`: `19.5 tok/s` (`--spec 0`) → **`22.9 tok/s`** (`--spec 7`, **`DIFF=0/512`**)
  - `code_4k`: `17.5 tok/s` (`--spec 0`) → **`24.9 tok/s`** (`--spec 7`, **`DIFF=0/512`**)
  - Telemetry: `59.0K–59.5K` P2P experts streamed at **`7.60–8.91 GB/s`**, `n_posix_rd == 0`, `io_err == 0`, `VmHWM 18.2–34.8 GiB`.
- *(Note: reworked `SAM + PfBurst` file-edit verification and high-throughput NVMe KV paging at long context are planned for `v0.3.0` and are not re-benchmarked in `v0.2.0`.)*

## Suite H — Continuous batching (`--serve --max-batch 8`, diverse per-slot prompts)

`--batch-selftest`: **PASS** (`0/156` staggered `DICE` + `0/72` chunked-prefill interleave `DIFF=0`) on both `35B TP=2` and `QFN IQ3_S TP=2`. Concurrent SSE mid-stream disconnect leak check (`35B TP=2`): dropped after `151 B`, follow-up request returned `HTTP 200` (`32` tok in `0.294 s`, `status: "ok"`).

| Model | Mode | `B=1` agg tok/s | `B=2` agg tok/s | `B=4` agg tok/s | `B=8` agg tok/s | `B=8` Scaling | `B=8` per-slot |
|---|---|---:|---:|---:|---:|---:|---:|
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | Pure XTX | 122.6 | **225.3** | **339.9** | **461.1** | **3.76×** | 57.6 tok/s |
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` | Pure XTX | 71.4 | **101.5** | **129.8** | **165.0** | **2.31×** | 20.6 tok/s |
| `QFN` `IQ3_S` `TP=2` `int8` (`--max-context 16384`) | Pure XTX | 53.8 | **81.1** | **116.7** | **155.6** | **2.89×** | 19.5 tok/s |
| `QFN` `UD-Q4_K_XL` `TP=2` `int8` (`--max-context 8192`) | `+ --cuda-moe` | 36.0 | **54.2** | **85.7** | **118.5** | **3.29×** | 14.8 tok/s |

## Suite I — CUDA static expert sidecar (`--cuda-moe`, RTX 4070 Ti)

Focused on `QFN UD-Q4_K_XL` and `QFN UD-Q6_K_XL` where sidecar VRAM directly absorbs host-RAM / NVMe cold-expert traffic (`UD-Q5_K_XL` fits 100% in RAM without a sidecar and is not tested with `--cuda-moe`). `test_cu_moe_standalone`: **ALL PASS** (45/45, `4,839` experts / `10.50 GiB` in `2.30 s`, `0 B` spills). `--cuda-moe-selftest`: **PASS** (`10.66 GiB`, `spills=0`).

| Model | Workload | Pure Dual XTX tok/s | `2× XTX + RTX 4070 Ti` tok/s | 1-tok RAM drop (Pure → Sidecar) | `DIFF=0` |
|---|---|---:|---|---|---|
| `QFN` `UD-Q4_K_XL` (`3,629` exps / `10.66 GiB`) | 4K Thinking ON (`prose/code/json`) | 110.3 med | **124.8 / 124.2 / 131.9** (med **124.8**, `+13.1%`) | 4.46 → 5.07 GiB (`VmHWM 6.75`) | **0/512** (`73.5` s0) |
| `QFN` `UD-Q4_K_XL` (`3,629` exps / `10.66 GiB`) | 4K Thinking OFF (`prose/code/json`) | 104.4 med | **107.8 / 146.3 / 168.2** (med **146.3**, `+40.1%`) | 4.46 → 5.07 GiB | PASS |
| `QFN` `UD-Q4_K_XL` (`3,629` exps / `10.66 GiB`) | 128K Thinking ON (`s101 / s202`) | 51.8 / 54.9 | **80.9 / 78.4** (**`+56% / +43%`**) | `VmHWM 22.7 GiB` | PASS |
| `QFN` `UD-Q6_K_XL` (`2,565` exps / `10.65 GiB`) | 4K Thinking ON (`prose/code/json`) | 40.5 / 37.0 / 39.2 | **37.4 / 42.8 / 47.6** (med **42.8**, `+9.2%`) | 5.10 → 4.92 GiB (`VmHWM 6.75`) | **0/512** (`35.8` s0) |
| `QFN` `UD-Q6_K_XL` (`2,565` exps / `10.65 GiB`) | 4K Thinking OFF (`prose/code/json`) | 41.9 / 39.7 / 48.2 | **46.7 / 46.4 / 65.6** (**`+36%`** JSON) | 5.10 → 4.92 GiB | PASS |

### Non-P2P AMD HIP static expert sidecar (`--hip-moe`, `v0.2.1`)

`test_cu_moe_standalone ./build/libgx_hip_moe.so 1`: **45/45 PASS** (`36/36` FP64 `cos = 1.000000000` + `9/9` `0-ULP T1==BT` `bit_diffs = 0`, 33/33 kernels `0` spills, `336.9 GB/s` kernel BW, `10.50 GiB` upload in `1.04 s` = `10.82 GB/s`). Live same-process 2-GPU certification on `Qwen4-35B-A3B Q8_0` `TP=1` (primary XTX GPU 0 + auto-selected sidecar XTX GPU 1, `3,880/3,880` cold experts = `12.08 GiB` `100%` on sidecar, `code_4k_think.ids`, 64 tok):
- `T=1`: `63.4 tok/s` (CPU AVX-512) → **`84.2 tok/s`** (**`+32.8%`**, `cpu_fallback=0`, `92.2 us/call`).
- `--dflash2 --spec 15`: `88.7 tok/s` → **`138.9 tok/s`** (**`1.57×` / `+56.6%`**, **`DIFF=0`**, `533,441` sidecar hits, `cpu_fallback=0`, `0` new `gcvm`).
*(Note: x4/chipset AMD sidecar throughput is not separately benchmarked on this rig because both RX 7900 XTX cards sit in x8/x8 P2P slots.)*

## Suite J — AVX2 CPU-MoE fallback & portability

- `--cpu-moe-selftest` bit-parity (`AVX-512` / `GX_CPU_MOE_FORCE_AVX2=1` / scalar): **PASS (`0` failing cases, `t1_bdiff == 0`)** across all 13 GGML quant formats.
- Live 128-token `QFN UD-Q4_K_XL` `--spec 0` decode (`prose_4k_think.ids`):
  - **AVX-512:** `58.3 tok/s` (`17.158 ms/tok`)
  - **AVX2+FMA+F16C:** **`55.6 tok/s`** (`17.998 ms/tok`, **`8.42×`** faster than scalar, **`95.4%`** of AVX-512)
  - **Portable scalar:** `6.6 tok/s` (`150.710 ms/tok`)
- `objdump -d -C` `STRAY_NON_AVX512_SYMS`: **`0`** across all 3 HIP binaries.

## Suite K — Decode stage anatomy (`rocprofv3`)

64-token, seed-`101`, pure-VRAM KV capture (`prose_4k_think.ids`, Thinking ON) on `QFN UD-Q4_K_XL` (`--cuda-moe` OFF vs. ON), alongside the carried-forward `v0.1.2` `35B TP=2` per-stage kernel latency and effective VRAM bandwidth breakdown.

![Decode stage anatomy (v0.2.0)](assets/stage_anatomy_v020.png)

### `QFN UD-Q4_K_XL` CUDA sidecar tail delta (`--ostinato --spec 7`)

| Arm | Unprof `tok/s` (`ms/tok`) | Unprof `verify` / `draft` ms/win | Traced `draft` ms/win | Mean trace window (`ms`) | Exposed CPU cold-MoE wait (`ms/win`, `%` of trace) | Total CPU wait sum (`ms`) |
|---|---:|---:|---:|---:|---:|---:|
| Pure XTX (`--cuda-moe` OFF) | 70.5 (`14.189`) | 37.250 / 2.673 | 2.885 | 57.798 | **37.130** (`64.2%`) | 2,714.45 |
| CUDA Sidecar (`--cuda-moe` ON, `3,629` exps) | **87.6** (`11.420`, **`+24.3%`**) | **32.423** / 2.758 | 2.960 | 40.218 | **21.514** (`53.5%`, **`-42.1%`**) | **1,540.03** (**`-43.3%`**) |

*The chart above plots the `rocprofv3`-traced window breakdown (`2.89 / 2.96 ms` traced draft vs. `2.67 / 2.76 ms` unprofiled).*

## Thermal profile (GPU + NVMe)

- **GPUs (dual RX 7900 XTX, `305 W` Card 0 `0000:07:00.0` / `283 W` Card 1 `0000:03:00.0`, 1 Hz sustained `512K` prefill):** both cards held `~3.0–3.3 GHz` SCLK, `1249 MHz` MCLK, `65–82 °C` junction, `66–70 °C` VRAM, fan `29–44%`, and **zero thermal throttling**.
- **NVMe (`nvme1` Crucial T710 P2P target & `nvme0` Samsung 980 PRO OS drive, 1 Hz 604-sample combined 128K KV+MoE P2P stress):** T710 Composite `50.9 / 67.9 / 61.9 °C` (start/peak/end); 980 PRO Composite `46.9 / 48.9 / 41.9 °C` (`0 B` KV/MoE written to OS drive), zero throttling.

## Verification & hygiene summary

- Trials recorded: **92** new `v0.2.0` trials + **261** carried-forward `v0.1.2` baseline trials. Fixed-seed `DICE` `DIFF=0` checks: **ALL PASS**. Quality-gated approximations held to **`sym_KLD <= 1e-3`** (`0.001`) against FP32 reference.
- `io_err != 0`: `0`; `dup_writes != 0`: `0`; `n_posix_rd != 0` on strict Branch B P2P: `0`; new `dmesg gcvm`: `0`; `SPILL_SUM == 82`; `STRAY_NON_AVX512_SYMS == 0`; `0` KFD/CUDA PIDs at closeout.

## Competitor comparison status

| Competitor | Host RAM / VRAM measured? | Throughput on identical hardware |
|---|---|---|
| `Strata-rdna3` (`ad11c0a`) | Yes — Suite G (`QFN IQ3_S`, `QFN UD-Q4_K_XL`) | `[TBD]` |
| `Carnelian` (`a224139`, `v2026.12.8`) | Yes — Suite G (`QFN IQ3_S`, `QFN UD-Q4_K_XL`) | `[TBD]` |
| `Crimson` (`1x RX 7900 XTX`, Vulkan) | No | `[TBD]` |
| `llama.cpp` (`ROCm` and `Vulkan`) | No | `[TBD]` |
