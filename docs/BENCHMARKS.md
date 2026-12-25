# Benchmarks

**Status (`v0.1.2`, locked `HEAD 548ed39`, 261 trials):** the tables below are the complete `v0.1.2` publication dataset. They were measured on the hardware listed under [Environment manifest](#environment-manifest), with `gfx11-engine`'s own binaries. Competitor **throughput** on identical hardware is not measured for `v0.1.2` and is left as `[TBD]`; competitor **host RAM / VRAM** is measured and reported in [Host RAM & VRAM footprint shootout](#host-ram--vram-footprint-shootout).

Every table uses Qwen's recommended sampling presets. Greedy (`temp=0`) is used only for private parity checks (0-ULP greedy equality against the reference) and never for published throughput. The `v0.1.2` CLI has no `--presence-penalty` flag, so Thinking OFF rows ran with `presence_penalty=0.0` (the plan's `1.5` could not be applied; noted in the manifest).

## Sampling presets

| Mode | Where used | `temp` | `top_p` | `top_k` | `min_p` | `presence_penalty` | Output cap |
|---|---|---:|---:|---:|---:|---:|---:|
| Thinking ON (primary) | Headline suites, context sweep, `SAM + DFlash-2` | 1.0 | 0.95 | 20 | 0.0 | 0.0 | 2,048 tok or EOS (4K domain); 512 tok (context sweep, Suite E1); 6,144 tok (file edit) |
| Thinking OFF (secondary) | Compact 4K domain table | 0.7 | 0.80 | 20 | 0.0 | 0.0* | 1,024 tok or EOS |

\* CLI has no `--presence-penalty` flag; the planned `1.5` is not applied.

Fixed seeds `101`, `202`, `303` were used per trial. Fixed-seed `DICE` parity (`--spec 0` vs. speculative, same prompt, seed, and sampling settings) was checked on at least one trial per model arm: `11/11` checks reported `DIFF=0`.

## Measurement rules

- **Cold runs.** Prompt and session caches are cleared between cold trials. The context sweep uses zero prefix-cache reuse.
- **Prefill tok/s** = `prompt_tokens / wall_time_to_first_token_s` (includes host PLE/embed fill and final token forward).
- **Decode tok/s** = `generated_tokens / wall_time_decode_s` (includes draft, verify, sampling, and rollback overhead). Tables lead with **Combined** and **Think** tok/s. Answer tok/s is omitted: several Thinking ON arms finish with a short answer span (`< ~50` tokens, completing in tens of milliseconds) whose isolated rate is timing noise; one example is the `35b_q8_tp2_int8` Think row reporting `915.3 tok/s` for a ~20–47 ms answer. Ranking uses Combined and multi-seed medians.
- **Thinking / Combined.** Thinking spans are parsed from `<think>...</think>`. Summary tables report Combined and Think tok/s; Answer tok/s is recorded in raw logs and omitted from summary tables because short `<50`-token answer spans produce timing noise. `Acc %` is the speculative acceptance rate.
- **Memory.** `MAXRSS` is the process `VmHWM` in GB; peak VRAM is per-card sysfs VRAM in MiB. On `TP=1` rows, Card 1 is shown as `idle`; same-trial Card-1 delta was `1.3–1.4 MiB`.
- **Live KV mode.** All primary runs use `--kv-auto <scratch> --kv-resident 40960`. Suite E1 also includes a pure-VRAM OFF arm and a forced Tier-3 NVMe arm (`--kv-dram-mib 16`). At `4K–34K` the pager runs on the unspilled fast path (`doorbells == 0`, `t3_flushes == 0`); at `64K–950K` on this 64 GB rig write-back stays in Tier-2 host DRAM (`t3_flushes == 0`, `pwrite_calls == 0`), overflowing to Tier-3 `O_DIRECT` NVMe only when the DRAM budget fills (verified in Suite E1 with `--kv-dram-mib 16`).
- **Pager counters.** `doorbells` is the count of pager doorbell requests, `t2_dram_flushes` Tier-1 -> DRAM evictions, `t3_flushes` actual NVMe writes (alias `t3_flushes_nvme`), `t3_nvme_reads` NVMe page reads, `pwrite_calls`/`pwrite_bytes` raw disk writes, `dup_writes` duplicate persisted page writes, `io_err` latched I/O errors (0 = none).

## Environment manifest

### Host hardware

- **CPU:** AMD Ryzen 7 7800X3D (8 cores / 16 threads, AVX-512 enabled).
- **Motherboard:** ASUS ProArt B850-CREATOR WIFI.
- **RAM:** 64 GB DDR5 (63,588,188 kB total; ~60 GiB usable).
- **OS / kernel:** Ubuntu 26.04 LTS, kernel `7.0.0-44-generic`; kernel cmdline includes `iommu=pt`.
- **Storage:**
  - OS drive `nvme1n1` (Samsung 980 PRO 2TB): `/` and `/boot/efi`; **never used for KV or staging**.
  - KV scratch drive `nvme0n1` (Crucial T710 2TB Gen5x4 TLC, `ext4`): dedicated KV / session scratch.
  - `fio` was not installed on the rig; a 5-second Python `O_DIRECT` probe (4 threads, 4 KiB / 64 KiB random read/write, 1 GiB file) was used instead.
- **Software pins:** ROCm `core-10.2` (`/opt/rocm/core-10.2`), HIP `7.17.26434`, Python 3.14.4, Git.
- **GPUs:** two AMD Radeon RX 7900 XTX (`gfx1100`, 24 GiB each, PCIe 4.0 x8/x8); PCI `0000:07:00.0` = Card 0 and `0000:03:00.0` = Card 1. LACT power caps: `305 W` on Card 0, `283 W` on Card 1; voltage offsets `-50 mV` / `-100 mV`.
- **Thermal telemetry:** sysfs/hwmon 1 Hz and `rocm-smi` 1 Hz during a sustained `Qwen4-35B-A3B` `TP=2` `nvfp4` `512K` prefill; see [Thermal profile](#thermal-profile).

### Software / model pins

| Role | File (shard) | Bytes | SHA-256 |
|---|---|---:|---|
| `Qwen4-35B-A3B` `UD-Q4_K_XL` | shard 1 of 2 | 24,719,106,144 | `df7f699db92f4950ec820c89925eb40d912ea6a4c3f0388610b37ffe8a9421e6` |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` | shard 2 of 2 | 11,520,258,240 | `419b93856e79a6f2338160d98d3b6b75042c57786af92c3010405b7b808dc4b4` |
| `Qwen4-35B-A3B` `Q8_0` | shard 1 of 2 | 38,232,743,776 | `6c05843b3969dfe5cddd363859390cbd3c945442feee71928c03a15ac539ba04` |
| `Qwen4-35B-A3B` `Q8_0` | shard 2 of 2 | 21,760,487,616 | `537fac733dd303202d4d13e517fd27eb0726b4e6452a45ae6540fa5db067ba0e` |
| `Qwen3.8-Flash-Next` `IQ3_S` | shard 1 of 2 | 54,817,524,224 | `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` |
| `Qwen3.8-Flash-Next` `IQ3_S` | shard 2 of 2 | 28,800,138,432 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` | shard 1 of 4 | 10,946,618 | `acc44040f74d0e55fb89c3967056cce5dbda1bcc52e909c3ba6fc72b5e9c0858` |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` | shard 2 of 4 | 49,720,539,552 | `45792ae869072d8229384c51c7c73dd959e191505252b41dd71852d9746f5ce4` |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` | shard 3 of 4 | 32,803,030,176 | `8c76e79d444b16a663d9c8db54e585ed3b1da13eebd2619c37b0c355da803c82` |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` | shard 4 of 4 | 28,800,138,432 | `5de8b5dbf89409acc39468decafd4a4a95b13c29d88a14b0356107897829ec36` |
| `DFlash-2` drafter (`35B`) | `model.safetensors` | 790,326,352 | `50dd263ecee4e8e8ec26c1a7c3d3b9630450305483c35cad2f4b60cb7ad3dc9d` |
| `DFlash-2` drafter (`QFN`) | `Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf` | 362,124,704 | `2f174e593998c77df0eb7ca13961915a26f25f7944d784a1838e1856e857ff0d` |
| Ostinato profile `IQ3_S` | `iq3s_corpus.cal` | 50,528,280 | `7fc5721edb292887b95fda03a521dd506c56ebd01cac1984a3cfe706ee1f5e3f` |
| Ostinato profile `UD-Q4_K_XL` | `qfn_udq4kxl_corpus.cal` | 50,528,280 | `10ee4e0421bf8b209f1869fc75fd4912089f1bb0b3ca515177b8f5170a609720` |

Model files are stock Unsloth / GSQ-RCO GGUF checkpoints; no repack is used. Prompt files (`prose_4k.txt`, `code_4k.txt`, `json_4k.txt`, `edit_rewrite_600l.txt`, `haystack_*`) are frozen and SHA-256-pinned in the campaign manifest; the same files were used for `v0.1.0` and `v0.1.2`.

## Suite A/B/D — 4K domain breakdown (Thinking OFF / Thinking ON)

Prompt set: `prose_4k`, `code_4k`, `json_4k` (3 seeds per prompt). Table values are the median of the 9 trials per model/mode; Combined and Think show min–max across trials in parentheses. `UD-Q4_K_XL` is the weight quant; KV format and topology are in the model column. Topology: `TP=1` uses one RX 7900 XTX (Card 1 `idle`); `TP=2` uses both.

| Model / KV / topology | Mode | Combined tok/s (med, min–max) | Think tok/s (med, min–max) | Acc % | `MAXRSS` GB | Peak VRAM MiB (Card 0 / Card 1) | `DIFF=0` |
|---|---|---|---:|---:|---:|---|---|
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` | OFF | 256.4 (156.3–293.6) | — | 67.5 | 4.84 | 24530 / idle | PASS |
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` | ON | 185.7 (174.7–222.5) | 185.7 (174.7–222.5) | 52.1 | 4.84 | 24530 / idle | PASS |
| `35B` `UD-Q4_K_XL` `TP=2` `int8` | OFF | 330.6 (216.9–375.6) | — | 61.2 | 3.68 | 15670 / 15225 | PASS |
| `35B` `UD-Q4_K_XL` `TP=2` `int8` | ON | 255.1 (226.8–317.9) | 255.1 (226.8–317.9) | 49.2 | 3.68 | 15670 / 15225 | PASS |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | OFF | 343.1 (215.3–365.4) | — | 65.4 | 3.68 | 15582 / 15137 | PASS |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | ON | 268.0 (228.2–342.1) | 268.0 (226.7–342.1) | 51.1 | 3.68 | 15582 / 15137 | PASS |
| `35B` `Q8_0` `TP=2` `int8` | OFF | 290.5 (221.3–343.9) | — | 60.5 | 3.83 | 22110 / 21697 | PASS |
| `35B` `Q8_0` `TP=2` `int8` | ON | 263.7 (215.9–280.5) | 263.7 (215.9–280.5) | 51.1 | 3.83 | 22110 / 21697 | PASS |
| `35B` `Q8_0` `TP=2` `nvfp4` | OFF | 304.1 (205.6–395.5) | — | 65.4 | 3.83 | 22022 / 21609 | PASS |
| `35B` `Q8_0` `TP=2` `nvfp4` | ON | 255.1 (209.6–309.1) | 255.1 (209.4–309.1) | 54.7 | 3.83 | 22022 / 21609 | PASS |
| `QFN` `IQ3_S` `TP=2` `int8` | OFF | 175.7 (137.2–197.9) | — | 70.8 | 18.19 | 24295 / 24270 | PASS |
| `QFN` `IQ3_S` `TP=2` `int8` | ON | 166.0 (138.6–177.2) | 158.9 (150.9–180.0) | 67.8 | 18.19 | 24295 / 24270 | PASS |
| `QFN` `UD-Q4_K_XL` `TP=2` `int8` | OFF | 104.4 (96.5–132.5) | — | 76.1 | 50.16 | 24335 / 24305 | PASS |
| `QFN` `UD-Q4_K_XL` `TP=2` `int8` | ON | 110.3 (104.0–120.9) | 118.2 (113.3–124.0) | 71.4 | 50.17 | 24335 / 24305 | PASS |

Notes:

- Thinking OFF on `35B UD-Q4_K_XL TP=1` shows a wide Combined range (`156.3–293.6 tok/s`) because the 1,024-token cap produces different answer lengths per prompt; the median is reported.
- In the raw summary, `35B Q8_0 TP=2 int8` Thinking ON has an Answer median of `915.3 tok/s`; it is omitted here because the answer span was only ~20–47 ms long.
- `--kv-auto` was enabled on every row, but all 4K sessions fit inside `--kv-resident 40960`; every row reports `doorbells = 0`, `t2_dram_flushes = 0`, `t3_flushes = 0`.
- `35B` rows used `--kv-resident 40960 --max-context 49152`, DFlash-2 `--spec 15`; QFN rows used `--spec 7`, `--ostinato`, `--cpu-moe-cold`, `--qsa-indexer 1`, `--prefill-chunk 2048`.

## Suite C — cold context sweep (`4K -> 950K`)

Thinking ON, `--kv-auto --kv-resident 40960`, zero prefix cache. Suite C intentionally ran every model with `--kv-auto --kv-resident 40960` to test uniform paged-KV scaling, which forced `Qwen4-35B-A3B` into Tier-2 DRAM paging above `40K` even though its KV fits 100% in VRAM; see [Pure-VRAM Long-Context Scaling (`Qwen4-35B-A3B`, Unpaged, Seed 101)](#pure-vram-long-context-scaling-qwen4-35b-a3b-unpaged-seed-101) directly below for unpaged `35B` results. Each cell is the median over 3 seeds (`4K`, `16K`, `64K`, `128K`), 2 seeds (`34K`, `256K`, `512K`, `750K`), or 1 seed (`950K`). The `34K` row is the cold-OS arm (`GX_DROP_PLE=1`, prompt `haystack_34k`, 32,768 prompt tokens; Suite E2's `34K (A)` chat session caches 33,647 tokens including chat framing and turn output). `4K` / `16K` / `64K` / `128K` / `256K` use the matching `haystack_*` prompt. Passkey recall is `hits / trials`.

### `Qwen4-35B-A3B` `UD-Q4_K_XL` `TP=1` `nvfp4`

| Context | Seeds | Prefill tok/s | Think tok/s | Combined tok/s | Passkey | `MAXRSS` GB |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 3 | 5838.1 | 235.7 | 244.7 | 3/3 | 4.84 |
| 16K | 3 | 6866.4 | 201.0 | 203.3 | 3/3 | 4.84 |
| 34K (cold-OS) | 2 | 6916.4 | 189.8 | 186.2 | 2/2 | 4.84 |
| 64K | 3 | 5438.0 | 138.1 | 128.1 | 3/3 | 5.14 |
| 128K | 3 | 3590.2 | 110.4 | 110.4 | 3/3 | 5.58 |
| 256K | 2 | 2372.4 | 105.4 | 110.3 | 2/2 | 6.39 |

Peak VRAM stays at 24,530–24,549 MiB on Card 0; Card 1 is `idle`. `t3_flushes == 0`, `pwrite_calls == 0`, and `io_err == 0` for every row (`64K–256K` spill to Tier-2 host DRAM).

### `Qwen4-35B-A3B` `UD-Q4_K_XL` `TP=2` `int8`

| Context | Seeds | Prefill tok/s | Think tok/s | Combined tok/s | Passkey | `MAXRSS` GB |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 3 | 8164.2 | 318.1 | 311.7 | 3/3 | 3.68 |
| 16K | 3 | 10987.1 | 311.1 | 320.6 | 3/3 | 3.68 |
| 34K (cold-OS) | 2 | 10890.5 | 235.7 | 238.5 | 2/2 | 3.68 |
| 64K | 3 | 7330.6 | 169.8 | 170.5 | 3/3 | 4.03 |
| 128K | 3 | 4079.6 | 112.1 | 121.5 | 3/3 | 4.75 |
| 256K | 2 | 2512.2 | 115.6 | 121.0 | 2/2 | 6.04 |

Peak VRAM 15,669–15,855 MiB / 15,225–15,500 MiB. `t3_flushes == 0`, `pwrite_calls == 0`, and `io_err == 0` for every row (`64K–256K` spill to Tier-2 host DRAM).

### `Qwen4-35B-A3B` `UD-Q4_K_XL` `TP=2` `nvfp4`

| Context | Seeds | Prefill tok/s | Think tok/s | Combined tok/s | Passkey | `MAXRSS` GB |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 3 | 8063.0 | 282.6 | 286.9 | 3/3 | 3.68 |
| 16K | 3 | 10780.4 | 320.3 | 304.1 | 3/3 | 3.68 |
| 34K (cold-OS) | 2 | 10750.9 | 253.5 | 254.8 | 2/2 | 3.68 |
| 64K | 3 | 7554.3 | 151.9 | 153.7 | 3/3 | 3.81 |
| 128K | 3 | 4753.3 | 112.6 | 119.5 | 3/3 | 4.17 |
| 256K | 2 | 3247.2 | 110.3 | 119.5 | 2/2 | 4.81 |
| 512K | 2 | 2279.4 | 108.9 | 111.8 | 2/2 | 6.07 |
| 750K | 2 | 1908.5 | 109.2 | 109.6 | 2/2 | 7.26 |
| 950K | 1 | 1771.6 | 94.3 | 89.0 | 1/1 | 8.25 |

Peak VRAM 15,581–19,463 MiB (Card 0) / 15,137–23,800 MiB (Card 1). Recall is 100% (all `3/3`, `2/2`, `1/1`) across every tested length.

### `Qwen3.8-Flash-Next` `IQ3_S` `TP=2` `int8`

| Context | Seeds | Prefill tok/s | Think tok/s | Combined tok/s | Passkey | `MAXRSS` GB |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 3 | 2237.9 | 146.0 | 147.0 | 3/3 | 18.19 |
| 16K | 3 | 5900.3 | 170.7 | 170.3 | 3/3 | 18.19 |
| 34K (cold-OS) | 2 | 5994.4 | 140.3 | 143.6 | 2/2 | 18.20 |
| 64K | 3 | 4493.7 | 109.5 | 108.3 | 3/3 | 18.74 |
| 128K | 3 | 2988.7 | 92.3 | 93.7 | 3/3 | 19.73 |
| 256K | 2 | 2073.1 | 90.5 | 93.3 | 2/2 | 21.52 |
| 512K | 2 | 1557.8 | 83.3 | 87.3 | 1/2 | 25.09 |
| 750K | 2 | 1374.2 | 74.8 | 77.9 | 2/2 | 28.37 |
| 950K | 1 | 1268.7 | 67.4 | 69.4 | 1/1 | 31.10 |

The `512K` passkey `1/2` is identical to the pure-VRAM OFF arm at `512K` (`1/2`, see Suite E1); `750K` is `2/2` and `950K` is `1/1`. Peak VRAM 24,261–24,457 MiB / 24,235–24,460 MiB. All rows ran with `--spec 7`, `--ostinato`, `--cpu-moe-cold`, `--qsa-indexer 1`, `--prefill-chunk 2048`.

### `Qwen3.8-Flash-Next` `UD-Q4_K_XL` `TP=2` `int8`

| Context | Seeds | Prefill tok/s | Think tok/s | Combined tok/s | Passkey | `MAXRSS` GB |
|---|---:|---:|---:|---:|---:|---:|
| 4K | 3 | 844.6 | 96.4 | 102.3 | 3/3 | 50.21 |
| 16K | 3 | 5009.8 | 101.0 | 102.9 | 3/3 | 50.38 |
| 34K (cold-OS) | 2 | 5946.9 | 91.8 | 92.6 | 2/2 | 50.38 |
| 64K | 3 | 4495.6 | 73.9 | 75.7 | 3/3 | 50.94 |
| 128K | 3 | 3005.4 | 67.8 | 70.6 | 3/3 | 51.89 |
| 256K | 2 | 2086.6 | 58.9 | 64.1 | 2/2 | 53.67 |

The 4K prefill median includes a cold first-touch of the 4-shard host expert pool; throughput stabilizes from 16K on. Peak VRAM 24,301–24,335 MiB / 24,273–24,305 MiB. `t3_flushes == 0` while DRAM holds the working set; the 256K row reaches 53.67 GB `MAXRSS`, still inside 64 GB.

### Pure-VRAM Long-Context Scaling (`Qwen4-35B-A3B`, Unpaged, Seed 101)

Because `950K` of `nvfp4` KV (`2.78 GiB/card`) and `int8` KV (`4.95 GiB/card`) fit 100% in VRAM on `TP=2`, running `Qwen4-35B-A3B` without `--kv-auto` and with `--kv-resident == --max-context` eliminates Tier-2 DRAM paging (`mapped host 0.0 MiB`, `0` OOM/fallback, flat `3.615 GB` `MAXRSS`). Exact Suite C prompts (`haystack_*_think.ids`), Thinking ON preset, `--eval-gen 512`, `--spec 15`, seed `101`:

| Model / KV / Context | Pure-VRAM Prefill tok/s (Δ vs. Suite C s101) | Pure-VRAM Combined Dec tok/s (Δ vs. Suite C s101) | Acc % | Passkey | Peak VRAM MiB (Card 0 / Card 1) | `MAXRSS` GB |
|---|---:|---:|---:|---:|---|---:|
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` `64K` | **10,694.5** (+41.4%) | **251.4** (+57.2%) | 64.8 | 1/1 | 15,747 / 15,303 | 3.613 |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` `128K` | **10,366.7** (+118.1%) | **215.3** (+77.1%) | 47.5 | 1/1 | 16,041 / 15,597 | 3.615 |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` `256K` | **9,072.5** (+179.3%) | **211.2** (+66.6%) | 54.8 | 1/1 | 16,255 / 15,811 | 3.615 |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` `512K` | **7,770.6** (+241.1%) | **193.2** (+71.6%) | 51.1 | 1/1 | 17,223 / 16,779 | 3.615 |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` `950K` | **6,177.0** (+248.7%) | **186.0** (+94.8%) | 53.3 | 1/1 | 18,855 / 18,411 | 3.615 |
| `35B` `UD-Q4_K_XL` `TP=2` `int8` `128K` | **10,426.3** (+155.5%) | **203.8** (+55.9%) | 44.6 | 1/1 | 17,442 / 17,802 | 3.615 |
| `35B` `UD-Q4_K_XL` `TP=2` `int8` `512K` | **7,887.7**\* (no Suite C row) | **212.8** (no Suite C row) | 58.3 | 1/1 | 18,419 / 17,975 | 3.615 |
| `35B` `UD-Q4_K_XL` `TP=2` `int8` `950K` | **6,270.1**\* (no Suite C row) | **168.8** (no Suite C row) | 50.1 | 1/1 | 21,031 / 20,587 | 3.615 |
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` `128K` | **6,318.5** (+76.0%) | **151.1** (+27.8%) | 49.7 | 1/1 | 24,509 / idle | 5.270 |
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` `256K` | **6,023.3** (+153.7%) | **182.9** (+84.4%) | 59.9 | 1/1 | 24,540 / idle | 6.320 |

\* `int8` `512K` and `950K` prefill values are WMMA prefill throughput (`wmma_tok_s`).

- **Per-card pure-VRAM KV allocation:** `nvfp4` `231.2 MiB` (`64K`) · `416.2 MiB` (`128K`) · `786.2 MiB` (`256K`) · `1,526.2 MiB` (`512K`) · `2,775.0 MiB` (`950K`). `int8` `742.5 MiB` (`128K`) · `2,722.5 MiB` (`512K`) · `4,950.0 MiB` (`950K`). `TP=1` `nvfp4` `832.5 MiB` (`128K`) · `1,572.5 MiB` (`256K`). Every run logged `mapped host 0.0 MiB`.
- **Determinism check (`128K` `nvfp4`):** pure-VRAM `128K` generated the exact same 512 token IDs as Suite C `--kv-auto` `128K` (`diffs=0` over all 512 IDs, passkey `5179384` present in both).
- **DFlash-2 isolation at `512K` (`TP=2` `nvfp4`, pure VRAM):** `--spec 15` reached **193.2 tok/s** (`5.175 ms/tok`, `13.710 ms/win` verify, `1.426 ms/win` draft, `51.1%` acc) vs. `--spec 0` at **133.7 tok/s** (`7.479 ms/tok`, `7,753.5 tok/s` PF) — a **`1.45×`** decode speedup at `512K`, with both passing the passkey check at `3.615 GB` `MAXRSS`.

## Host RAM & VRAM footprint shootout

Fresh upstream clones were built on the same rig and measured with the same protocol as `gfx11-engine v0.1.2`:

- **`Strata-rdna3`** `main`, commit `ad11c0af627012d1550074e819804c2cfee56f3a` (https://github.com/nicejunjie/Strata-rdna3), built with HIP `gfx1100` and rocWMMA headers.
- **`Carnelian`** (`rx7900xtx` branch) commit `a2241395c091e21dc65d4d38ee7c38841ce31da9`, reporting `strata 0.1.92 (carnelian 2026.12.8)` (https://github.com/android-imdad/Carnelian), built with HIP `gfx1100`.

Protocol: matched `--max-context 32768`, `int8` KV on all engines, a **minimal 1-token forward pass** on a 16-token prompt (first 16 IDs of `haystack_4k`) to fault in `mmap` weight pages, KV arenas, and compute scratchpads; every run wrapped in `timeout -k 10 300`; a 2 Hz sampler recorded `/proc/meminfo` `MemAvailable`/`SwapFree`, `/proc/<pid>/status` `VmHWM`/`RssAnon`/`RssFile`, and `/sys/class/drm/card*/device/mem_info_{vram,gtt}_used`. All six PASS runs returned the same 1-token output. `Net host RAM drop` is `MemAvailable` immediately before launch minus its minimum during the run.

### `QFN IQ3_S`

| Engine | Net host RAM drop (GiB) | Swap delta (GiB) | `VmHWM` / `RssAnon` (GiB) | `RssFile` peak (GiB) | VRAM Card 0 + Card 1 (GiB) | GTT (GiB) | Status |
|---|---:|---:|---|---:|---:|---:|---|
| **gfx11-engine v0.1.2** (`--kv-auto`) | **17.40** | 0.00 | 17.95 / 15.11 | 2.94 | 23.67 + 23.70 = 47.37 | 0.07 | **PASS** |
| Strata-rdna3 `ad11c0a` | 47.85 | 0.00 | 48.31 / 47.47 | 3.20 | 23.66 + 23.73 = 47.39 | 0.03 | PASS |
| Carnelian `a224139` (v2026.12.8) | 47.63 | 0.00 | 48.42 / 47.59 | 1.96 | 23.67 + 22.97 = 46.64 | 0.03 | PASS |

- **`gfx11-engine` saves 30.45 GiB host RAM vs. `Strata-rdna3`** (`47.85 - 17.40`; `VmHWM` difference 30.36 GiB) and **30.23 GiB vs. `Carnelian`** (`47.63 - 17.40`; `VmHWM` difference 30.47 GiB).

### `QFN UD-Q4_K_XL`

| Engine | Net host RAM drop (GiB) | Swap delta (GiB) | `VmHWM` / `RssAnon` (GiB) | `RssFile` peak (GiB) | VRAM Card 0 + Card 1 (GiB) | GTT (GiB) | Status (wall) |
|---|---:|---:|---|---:|---:|---:|---|
| **gfx11-engine v0.1.2** (`--kv-auto`) | **48.91** | 0.00 | 49.75 / 44.88 | 2.93 | 23.71 + 23.73 = 47.44 | 0.07 | **PASS** (50.1 s) |
| Strata-rdna3 default arena | 0.63 (partial) | 0.00 | 3.08 / 0.28 | 1.65 | 0.04 + 5.65 = 5.69 | 0.03 | **TIMEOUT** `rc=124` (300 s) |
| Strata-rdna3 `--resident-experts` (documented low-RAM mode) | 33.39 | 0.00 | 42.13 / 0.79 | 40.75 | 23.70 + 23.74 = 47.44 | 0.03 | **PASS** (73.9 s) |
| Carnelian `a224139` (v2026.12.8) | 39.54 | 0.00 | 42.54 / 4.85 | 5.25 | 23.70 + 23.01 = 46.71 | 0.03 | **PASS** (62.8 s) |

Reading this table without overstating:

- `gfx11-engine v0.1.2` loads and passes out of the box in `50.1 s` at `48.91 GiB` net drop (`RssAnon 44.88 GiB`, `0` swap).
- `Strata-rdna3`'s default arena load timed out at `300 s` (`rc=124`) after a `71.73 GiB` arena reserve failed (falling back to a stalled `mmap` path with only 3.08 GiB `VmHWM` and 5.69 GiB VRAM).
- `Strata-rdna3`'s documented low-RAM `--resident-experts` mode passes in `73.9 s` at `33.39 GiB` net drop (`RssFile 40.75 GiB`, `RssAnon 0.79 GiB`); `Carnelian` passes in `62.8 s` at `39.54 GiB` net drop (`RssAnon 4.85 GiB`). Both rely on file-backed `mmap` for part of the expert store, so their `MemAvailable` drop is lower than an equivalent anonymous-RAM pool.
- On this checkpoint `gfx11-engine` uses **15.52 GiB more** host RAM than `Strata-rdna3` low-RAM mode and **9.37 GiB more** than `Carnelian`; it is not the low-RAM winner here. The architectural difference is that `gfx11-engine`'s `--ostinato` hot-expert pool is plain anonymous host RAM (`RssAnon 44.88 GiB`), which the OS cannot reclaim by dropping file cache. A saved-30-GB claim applies only to `IQ3_S`, not `UD-Q4_K_XL`.

## Suite E1 — live KV tiering A/B (`QFN IQ3_S`, `TP=2`, Thinking ON)

Matched seeds, 3 trials per arm, `--kv-resident 40960` wherever the pager is on. `128K` OFF uses `--kv-resident 135168` and no pager.

| Context / arm | Prefill tok/s | Think tok/s | Combined tok/s | Acc % | `MAXRSS` GB | Peak VRAM (0/1) | Passkey | doorbells | `t2_dram_flushes` | `t3_flushes` | `t3_nvme_reads` | `pwrite_calls` | `io_err` |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `34K` `--kv-auto` ON | 5999.9 | 142.1 | 160.5 | 72.9 | 18.20 | 24295 / 24270 | 3/3 | 0 | 0 | 0 | 0 | 0 | 0 |
| `34K` pure-VRAM OFF | 6021.2 | 143.2 | 165.6 | 75.5 | 18.11 | 24295 / 24269 | 3/3 | 0 | 0 | 0 | 0 | 0 | 0 |
| `128K` pure-VRAM OFF (`--kv-resident 135168`) | 5687.9 | 120.0 | 145.7 | 69.4 | 19.49 | 24297 / 24284 | 3/3 | 0 | 0 | 0 | 0 | 0 | 0 |
| `128K` write-back DRAM (`--kv-auto`) | 2991.0 | 84.4 | 99.1 | 60.3 | 19.73 | 24295 / 24283 | 3/3 | 43219 | 356921 | 0 | 0 | 0 | 0 |
| `128K` forced Tier-3 NVMe (`--kv-dram-mib 16`) | 1442.7 | 73.7 | 86.1 | 61.5 | 18.37 | 24295 / 24283 | 3/3 | 43130 | 356921 | 356921 | 30,988,135 | 292,845 | 0 |
| `512K` `--kv-auto` ON | 1563.7 | 83.1 | 89.9 | 66.8 | 25.09 | 24349 / 24332 | 1/2 | 241601 | 1549538 | 0 | 0 | 0 | 0 |
| `512K` pure-VRAM OFF | 4676.4 | 103.5 | 110.3 | 67.2 | 25.21 | 24448 / 24408 | 1/2 | 0 | 0 | 0 | 0 | 0 | 0 |

- `34K` ON vs. OFF: with fixed-seed `--spec 0` and matched Ostinato residency, the outputs are bit-identical (`checked=512`, `diffs=0`, PASS). The unmatched resident vs. non-pager pair differs at token 57 only because per-boot auto-residency varied by 2 experts from `MemAvailable` and the default adaptation then swapped different experts; with matched residency the outputs are identical. `doorbells` and `t3_flushes` stay 0 on both arms.
- `128K` write-back DRAM costs prefill (`2991` vs `5688` tok/s) and decode (`99.1` vs `145.7` tok/s) versus keeping 135K tokens in VRAM, while offloading 356,921 page evictions to host DRAM and writing 0 bytes to NVMe.
- Forcing NVMe overflow (`--kv-dram-mib 16`) keeps `86.1 tok/s` at `128K` with 30.99M NVMe page reads, 292,845 raw writes, `0` duplicate writes, and `0` I/O errors; passkey stays `3/3`.
- At `512K`, ON and OFF both passkey at `1/2`, with ON at `89.9 tok/s` vs OFF at `110.3 tok/s`; no NVMe flushes were needed because DRAM held the spilled pages.

## Suite E2 — multi-session switch (`SessionStore`: RAM-hot vs. NVMe-cold)

Both servers ran with `--kv-auto`, `--kv-cache-dir <sessions>`, `--kv-cache-slots 16`, `--kv-resident 40960`. Server 1 used `--kv-ram-cache-gib 4` (RAM-hot); Server 2 restarted fresh with `--kv-ram-cache-gib 0` (NVMe-cold). Restore latency is `last_load_ms`.

| Model | Session | RAM-hot restore ms | NVMe-cold restore ms | Cached tokens (RAM) | RAM disk reads | `DIFF` vs fresh |
|---|---|---:|---:|---:|---:|---|
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | 4K (B) | 15.9 | 35.4 | 4,173 | 0 | True / True |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | 4K (C) | 17.7 | 34.7 | 4,424 | 0 | True / True |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | 34K (A) | 67.3 | 97.3 | 33,647 | 0 | True / True |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | 128K (D) | 241.2 | 486.4 | 133,690 | 0 | True / True |
| `QFN IQ3_S` `TP=2` `int8` | 4K (B) | 28.7 | 62.8 | 4,173 | 0 | True / True |
| `QFN IQ3_S` `TP=2` `int8` | 4K (C) | 29.7 | 62.8 | 4,424 | 0 | True / True |
| `QFN IQ3_S` `TP=2` `int8` | 34K (A) | 164.1 | 193.1 | 33,647 | 0 | True / True |
| `QFN IQ3_S` `TP=2` `int8` | 128K (D) | 513.5 | 1,014.5 | 133,690 | 0 | True / True |

All RAM-hot switches read 0 bytes from disk; every restore matched a fresh uncached generation (`DIFF=0`).

## Suite F — lossless file-edit showcase (`edit_rewrite_600l.txt`, Thinking ON)

`SAM + DFlash-2`, Thinking ON preset, `--kv-auto`, output cap 6,144 tokens, fixed seeds. Combined is end-to-end effective throughput over the rewritten file; burst is the peak unchanged-span rate.

| Model | Think tok/s | Combined tok/s (end-to-end) | Peak unchanged-span burst tok/s | `DIFF=0` |
|---|---:|---:|---:|---|
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` | 198.8 | **227.6** | **327.5** | PASS |
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` | 279.4 | **307.0** | **475.6** | PASS |
| `QFN` `IQ3_S` `TP=2` `int8` | 158.9 | **133.6** | **166.4** | PASS |

`v0.1.2` caps SAM to the `T<=16` (35B) / `T<=8` (QFN) decode-verify window; `T=64–128` WMMA edit-burst verification (`PfBurst`) is deferred to a later release.

## Decode stage anatomy (`rocprofv3`)

64-token, seed-`101`, pure-VRAM KV (`--max-context 40960 --kv-resident 40960`, no `--kv-auto`, `0.0 MiB` mapped host) anatomy capture on `prose_4k_think.ids` (4,008 tokens, Thinking ON preset), profiled with `rocprofv3 1.4.1 --kernel-trace` on dual RX 7900 XTX (`gfx1100`, ROCm 10.2) alongside a matching unprofiled run per configuration.

![Decode stage anatomy (v0.1.2)](assets/stage_anatomy_v012.png)

### Unprofiled vs. `rocprofv3` window times (64 tokens)

| Config | Mode | Wins | ms/tok | tok/s | draft ms | verify ms | rollback ms | acc % | Window ms |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `35B` `UD-Q4_K_XL` `TP=2` `nvfp4` `--spec 15` | unprofiled | 27 | 4.821 | **207.4** | 1.529 | 9.455 | 0.228 | 52.9 | **11.428** |
| | `rocprofv3` | 27 | 5.532 | 180.8 | 1.718 | 10.905 | 0.247 | 52.9 | 13.113 |
| `35B` `UD-Q4_K_XL` `TP=1` `nvfp4` `--spec 15` | unprofiled | 31 | 7.124 | **140.4** | 1.567 | 12.588 | 0.291 | 41.8 | **14.708** |
| | `rocprofv3` | 28 | 7.009 | 142.7 | 1.733 | 13.695 | 0.313 | 52.2 | 16.021 |
| `QFN` `IQ3_S` `TP=2` `int8` `--ostinato --spec 7` | unprofiled | 19 | 8.616 | **116.1** | 1.778 | 26.365 | 0.272 | 45.9 | **29.022** |
| | `rocprofv3` | 19 | 9.528 | 104.9 | 1.990 | 29.187 | 0.283 | 45.9 | 32.094 |
| `QFN` `UD-Q4_K_XL` `TP=2` `int8` `--ostinato --spec 7` | unprofiled | 20 | 12.961 | **77.2** | 2.451 | 37.920 | 0.270 | 64.2 | **41.475** |
| | `rocprofv3` | 20 | 14.748 | 67.8 | 2.662 | 43.324 | 0.290 | 64.2 | 47.194 |

`rocprofv3` dispatch overhead inflates verify by `+8.8–15.0%` and trace wall by `+9–27%`; engine stage timers account for `98.4–99.2%` of the unprofiled window.

### `Qwen4-35B-A3B` `UD-Q4_K_XL` per-stage kernel latency & effective VRAM GB/s (Card 0)

`%W` = share of trace window (`14.562 ms` `TP=2` / `16.861 ms` `TP=1`). Effective GB/s counts statically fixed dense GGUF bytes per window against the `959.9 GB/s` per-card GDDR6 ceiling (`1,919.8 GB/s` dual-card); data-dependent stages (MoE routed, DFlash-2 draft, KV, activations) are marked `—`.

| Stage | `TP=2` ms/win (%W) | `TP=2` eff. GB/s (% of 960) | `TP=1` ms/win (%W) | `TP=1` eff. GB/s (% of 960) |
|---|---:|---:|---:|---:|
| QSA attention + indexer (10 L) | 2.526 (17.3%) | 67.7 (7.1%) | 2.859 (17.0%) | 110.5 (11.5%) |
| GDN mixers (30 L) | 2.020 (13.9%) | 266.8 (27.8%) | 2.719 (16.1%) | 395.6 (41.2%) |
| MoE routed (VRAM) | 1.871 (12.8%) | — | 3.375 (20.0%) | — |
| DFlash-2 draft | 1.494 (10.3%) | — | 1.624 (9.6%) | — |
| Hyper-Connections (40 L) | 1.433 (9.8%) | 252.6 (26.3%) | 1.385 (8.2%) | 261.3 (27.2%) |
| Shared expert + dense/norm/quant\* | 1.189 (8.2%) | 112.4 (11.7%)\* | 0.482 (2.9%) | 277.4 (28.9%)\* |
| Router (40 L) | 0.656 (4.5%) | 64.2 (6.7%) | 0.690 (4.1%) | 61.0 (6.4%) |
| `lm_head` (`Q6_K`, 124,160 rows/card) | 0.334 (2.3%) | **624.5 (65.1%)** | 0.609 (3.6%) | 342.5 (35.7%) |
| P2P AR + fused rollback | 0.207 (1.4%) | — | 0.400 (2.4%) | — |
| Other | 0.032 (0.2%) | — | 0.031 (0.2%) | — |
| **GPU kernel total** | **11.761 (80.8%)** | — | **14.174 (84.1%)** | — |

\* Shared expert + dense time includes the fused `k_gemv_comb_ar_2d_s50` combine+AR+HC-write epilogue and PLE kernels, making its GB/s a lower bound. `lm_head` (`Q6_K`) is the only stage near the memory bandwidth ceiling (`65.1%` on `TP=2`); QSA (`7.1%`) is latency/flops-bound.

### `Qwen3.8-Flash-Next` (125B) window anatomy (`TP=2`, `int8`, `--ostinato --spec 7`)

Normalized to the real unprofiled window (`%U`: `29.022 ms` `IQ3_S`, `41.475 ms` `UD-Q4_K_XL`):

| Window segment | `IQ3_S` ms/win (%U) | `UD-Q4_K_XL` ms/win (%U) |
|---|---:|---:|
| GPU verify compute (48 L) | 22.890 (**78.9%**) | 19.918 (**48.0%**) |
| ↳ P2P all-reduce (`k_ar`) | 0.049 (0.2%) | 0.103 (0.2%) |
| ↳ Exposed CPU AVX-512 cold-MoE tail wait | 3.765 (**13.0%**) | 17.691 (**42.7%**) |
| DFlash-2 draft | 1.658 (5.7%) | 1.792 (4.3%) |
| Fused rollback + sampling | 0.423 (1.5%) | 0.410 (1.0%) |
| Sync adapt wait (`--adapt-every 0`, static) | **0.000 (0.0%)** | **0.000 (0.0%)** |
| Host dispatch residual vs. unprofiled | 0.237 (0.8%) | 1.562 (3.8%) |

On `QFN`, the exposed CPU AVX-512 cold-MoE tail is the defining split between quants: `13.0%` (`3.77 ms`) on `IQ3_S` (Ostinato pool hit `96.1% / 96.4%`, `nres 8,952 / nhost 3,336`) vs. `42.7%` (`17.69 ms`) on `UD-Q4_K_XL` (pool hit `75.5% / 71.9%`, `nres 5,141 / nhost 7,147`). Fixed dense weights per window total `2,914.8 MB` on Card 0 (`127.3 GB/s` lower bound, `13.3%` of `959.9 GB/s`).

## Thermal profile

Configured LACT caps: `305 W` on PCI `0000:07:00.0` (Card 0) and `283 W` on `0000:03:00.0` (Card 1). Captured at 1 Hz during a sustained `Qwen4-35B-A3B` `TP=2` `nvfp4` `512K` prefill.

### Sysfs / hwmon 1 Hz (300 samples per card)

| PCI | Edge peak / med °C | Junction peak / med °C | VRAM peak °C | PPT peak / p95 W | SCLK peak MHz | MCLK peak MHz | Fan peak % | >280 W frac |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0000:03:00.0` (Card 1) | 53.0 / 48.0 | 82.0 / 65.0 | 70.0 | 445.0 / 331.0 | 3298 | 1249 | 41 | 0.14 |
| `0000:07:00.0` (Card 0) | 50.0 / 44.5 | 73.0 / 57.0 | 66.0 | 481.0 / 344.0 | 3316 | 1249 | 29 | 0.12 |

### `rocm-smi` 1 Hz (4,171 samples per card)

Note: `rocm-smi` enumerates in PCI bus order (`0000:03:00.0` as Card 0), whereas HIP/sysfs enumerates `0000:07:00.0` as Card 0.

| Card (PCI) | Edge peak / steady °C | Junction peak / steady °C | VRAM peak °C | PPT peak / steady W | SCLK peak MHz | MCLK peak MHz | Fan peak % | GPU busy peak % |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `0 (0000:03:00.0)` | 57.0 / 54.0 | 84.0 / 73.0 | 73.0 | 478.0 / 183.0 | 3298 | 1249 | 44 | 100 |
| `1 (0000:07:00.0)` | 52.0 / 50.0 | 70.0 / 64.0 | 68.0 | 473.0 / 166.0 | 3314 | 1249 | 42 | 100 |

Under sustained 512K prefill both cards held roughly `3.0–3.3 GHz` SCLK and `1249 MHz` MCLK with `65–82 °C` junction, `66–70 °C` VRAM, fan `29–41 %`, and **zero thermal throttling**. Instantaneous PPT (1 Hz `power1_average`) peaked at `481 W` / `445 W` (p95 `331–344 W`); readings above the configured caps are brief averaging artifacts at clock transitions, not a sustained over-cap state.

## Verification & hygiene summary

- Trials recorded: **261** (primary campaign) plus **11** pure-VRAM `35B` long-context diagnostic runs. Fixed-seed DICE `DIFF=0` parity checks: **11/11 PASS**. Quality-gated approximations (non-bit-exact kernels/KV modes) are held to the **`sym_KLD <= 1e-3`** (`0.001`) logit gate against the FP32 reference (for example, training-native `35B` `--kv nvfp4` passed at `3.77e-4` vs. `fp16`, and `h11p` native `IQ/K-quant` prefill MoE passed at `7.97e-5`).
- `io_err != 0` trials: **0**; `dup_writes != 0` trials: **0**; new `dmesg gcvm` lines: **0**.
- Two TP=1 trials showed a transient `kfd_pids_after=1` immediately post-exit; `ls /sys/class/kfd/kfd/proc` returned 0 at all subsequent checks and `rocm-smi --showpids` reported 0 at closeout. Final state: 0 KFD PIDs, 0 background telemetry PIDs, 0 new `dmesg gcvm`, KV scratch deleted, OS `/` unchanged.
- Engine repo was read-only for the campaign (0 edits, 0 rebuilds, 0 commits); binaries had exact MD5s (`e000b4aba9e36aa6490bca2a46274351` for `gfx11-qfn-tp2`, `00a0ec640d6e4663708852f5b04e1633` for `gfx11-35b-tp2`, `474af50e0f04d1731ec4e7dbacadbadb` for `gfx11-35b-tp1`).
- Sampling flags: Thinking ON `temp=1.0, top_p=0.95, top_k=20, min_p=0.0`, fixed seeds `101/202/303`; Thinking OFF `temp=0.7, top_p=0.80, top_k=20, min_p=0.0`, `presence_penalty=0.0` (CLI flag absent).

## Competitor comparison status

| Competitor | Host RAM / VRAM measured on this rig? | Throughput on identical hardware (`v0.1.2`) |
|---|---|---|
| `Strata-rdna3` (`ad11c0a`) | Yes — see Shootout above (`QFN IQ3_S`, `QFN UD-Q4_K_XL`) | `[TBD]` |
| `Carnelian` (`a224139`, `v2026.12.8`) | Yes — see Shootout above (`QFN IQ3_S`, `QFN UD-Q4_K_XL`) | `[TBD]` |
| `Crimson` (`1x RX 7900 XTX`, Vulkan) | No | `[TBD]` (1× XTX `35B` specialist) |
| `llama.cpp` (`ROCm` and `Vulkan`) | No | `[TBD]` |

When competitor throughput is added, it must use identical hardware, model files, sampling settings, and fixed seeds, with the same Thinking ON/OFF presets and the same Thinking / Answer / Combined split. Memory comparisons above used a single 1-token forward pass with matched `32K` context and `int8` KV, not throughput; do not read speed rankings into them.

## Reproducing a row

Every row corresponds to one engine invocation with the exact flags in the campaign manifest. For a representative 4K Thinking ON run:

```sh
./build/gfx11-35b-tp2 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dflash2 /path/to/models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --mode sdot4 --hc-quant q8 --kv nvfp4 \
  --max-context 49152 --kv-resident 40960 \
  --kv-auto /mnt/nvme_scratch/gfx11-kv \
  --eval-file /path/to/ids/prose_4k_think.ids \
  --eval-out /path/to/out.ids \
  --eval-gen 2048 --spec 15 --temp 1.0 --top-p 0.95 --top-k 20 --min-p 0.0 --seed 101 \
  --adapt-every 0 --cpu-moe-cold --qsa-indexer 1 --prefill-chunk 2048
```

`--eval-file` lines are `<tag>|<space-separated token ids>`; `--eval-gen` caps generated tokens. QFN rows add `--ostinato <profile.cal>` and use `--spec 7`. For the pure-VRAM OFF arms, omit `--kv-auto` and set `--kv-resident` to `--max-context`. For the forced-NVMe arm, add `--kv-dram-mib 16`.
