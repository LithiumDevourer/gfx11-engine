<h1 align="center">gfx11-engine</h1>

<p align="center">
  <strong>Run Qwen4-35B-A3B and Qwen3.8-Flash-Next (125B) on AMD RDNA3 GPUs with stock GGUFs.</strong><br>
  Up to 950K context · Vision (<code>mmproj</code>) · <code>B=32</code> Continuous Batching + Hybrid Radix Cache · Wave32 WMMA + DDTree · Single-GPU 125B (<code>TP=1</code>) · Linux · ROCm/HIP · <code>gfx1100</code> / <code>gfx1101</code> / <code>gfx1102</code> · <code>v0.6.0</code>
</p>

<p align="center">
  <a href="#performance">Performance</a> ·
  <a href="#memory">Memory</a> ·
  <a href="#requirements">Requirements</a> ·
  <a href="#quick-start">Quick start</a> ·
  <a href="docs/USAGE.md">Usage</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/ROADMAP.md">Roadmap</a>
</p>

`gfx11-engine` is a from-scratch ROCm/HIP Ostinato inference engine for AMD RDNA3 discrete GPUs. It loads stock GGUF shards (including Unsloth Dynamic 3.5) with no weight repacking, uses zero-copy `mmap` cold experts so 125B MoE checkpoints (`IQ3_S` through `UD-Q6_K_XL`) run with only **3.8–5.3 GiB** system RAM drop — including **single-GPU `TP=1` 125B** on one RX 7900 XTX — and adds lossless `mmproj` vision (`5.19×` batched ViT), Wave32 `WMMA` verification, `DFlash-2 + DDTree` speculative trees, `B=32` CoW continuous batching (`1,024 tok/s` kernel floor) with a hybrid GDN/QSA radix prefix cache (`93.8%` reuse), optional HIP/CUDA static expert sidecars, and Tier-3/4 NVMe P2P streaming.

> Personal project released as-is under MIT. No support SLA; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Performance

Measured on dual RX 7900 XTX (`gfx1100`, 24 GB each), Ryzen 7 7800X3D, and 64 GB DDR5 with DFlash-2 speculative decoding. All primary suites run on **pure dual/single RX 7900 XTX (`--cuda-moe` OFF)**; note the full CUDA sidecar sweep was not re-run in `v0.6.0` due to host PSU/power limits (unrelated to the engine), while `QFN UD-Q6_K_XL + --cuda-moe` and `--cuda-moe-selftest` passed on `v0.6.0` and `QFN UD-Q4_K_XL + --cuda-moe` carries forward from `v0.3.0`. All tables use Qwen's recommended sampling presets (never greedy-only) and pass fixed-seed lossless `DICE` parity checks (`DIFF=0`). Summary tables report Combined and Think tok/s.

<details open>
<summary><strong>4K everyday decode (pure RX 7900 XTX)</strong> · median across <code>prose_4k</code> / <code>code_4k</code> / <code>json_4k</code></summary>

| Model | Quant | Topology / KV | Thinking OFF (`prose/code/json`) | Thinking ON (`prose/code/json`) | Host RAM (`VmHWM`) |
|---|---|---|---:|---:|---:|
| `Qwen4-35B-A3B` | `Q8_0` | `TP=2` · `nvfp4` | **266.5 / 348.8 / 242.9** | **246.8 / 319.5 / 326.8** | 3.79 GiB |
| `Qwen4-35B-A3B` (UD3.5) *(v0.3.0)* | `UD-Q4_K_XL` | `TP=2` · `nvfp4` | **315.5 / 341.2 / 256.3** | **246.4 / 310.8 / 298.0** | 3.79 GiB |
| `Qwen4-35B-A3B` (UD3.5) | `UD-Q4_K_XL` | `TP=1` · `nvfp4` (Ostinato) | **208.0 / 254.2 / 243.8** | **197.4 / 213.1 / 240.8** | 4.97 GiB |
| `Qwen3.8-Flash-Next` (125B) *(v0.3.0)* | `IQ3_S` | `TP=2` · `int8` | **169.1 / 198.9 / 243.1** | **160.3 / 188.7 / 184.4** | 3.01 GiB\* |
| `Qwen3.8-Flash-Next` (125B) **NEW** | `IQ3_S` | **`TP=1` (1× XTX)** · `int8` | **60.4 / 85.0 / 81.5** | **59.0 / 78.9 / 60.7** | 8.97 GiB\* |
| `Qwen3.8-Flash-Next` (125B) *(v0.3.0)* | `UD-Q4_K_XL` | `TP=2` · `int8` | **98.6 / 131.4 / 117.4** | **80.4 / 120.3 / 94.2** | 3.57 GiB\* |
| `Qwen3.8-Flash-Next` (125B) | `UD-Q5_K_XL` | `TP=2` · `int8` | **60.6 / 57.9 / 54.2** | **59.0 / 58.2 / 57.8** | 6.75 GiB\* |
| `Qwen3.8-Flash-Next` (125B) | `UD-Q6_K_XL` | `TP=2` · `int8` (`mmap`) | **38.9 / 40.4 / 57.9** *(v0.3.0)* | **43.0 / 41.5 / 41.7** | 6.75 GiB\* |

*Thinking ON uses `temp=1.0, top_p=0.95, top_k=20`; Thinking OFF uses `temp=0.7, top_p=0.80, top_k=20` (`presence_penalty=0.0`). `35B Q8_0 TP=2` peaks at **456.9 tok/s** (`json` OFF). \*Startup / `--cpu-moe-mmap` `VmHWM` (`RssAnon` stays `2.8–3.8 GiB`; reclaimable OS page cache faults in cold shards on demand).*

</details>

<details open>
<summary><strong>Long context scaling (128K → 950K, pure RX 7900 XTX)</strong> · cold prompt, zero prefix cache, Thinking ON</summary>

| Model / KV / mode | Context | Prefill | Decode (Combined) | Passkey / `DIFF` | Host RAM (`VmHWM`) |
|---|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` `Q8_0` (`TP=2`, `nvfp4`, pure VRAM) | 128K | **10,556 tok/s** | **202.1 tok/s** | PASS | 3.79 GiB |
| `Qwen4-35B-A3B` `Q8_0` (`TP=2`, `nvfp4`, pure VRAM) | 512K | **8,493 tok/s** | **251.0 tok/s** | PASS | 3.79 GiB |
| `Qwen4-35B-A3B` `Q8_0` (`TP=2`, `nvfp4`, **forced Tier-3 NVMe KV**) | 128K | 2,899 tok/s | **146.9 tok/s** (`1.69×`) | `DIFF=0/256` | 3.94 GiB |
| `Qwen4-35B-A3B` `Q8_0` (`TP=2`, `int8`, **forced Tier-3 NVMe KV**) | 128K | 2,839 tok/s | **129.4 tok/s** (`1.45×`) | `DIFF=0/256` | 3.95 GiB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) *(v0.3.0)* | 950K | **7,236 tok/s** | **193.5 tok/s** | 1/1 | 3.79 GiB |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`, auto pure VRAM) *(v0.3.0)* | 128K | **5,268 tok/s** | **162.2 / 159.3 tok/s** | 2/2 | 8.99 GiB |

</details>

<details open>
<summary><strong>New in <code>v0.6.0</code>: Vision (<code>mmproj</code>), <code>B=32</code> Continuous Batching + Hybrid Radix Cache, Wave32 WMMA, DDTree &amp; Tier-4 NVMe</strong></summary>

- **Lossless Vision (`--mmproj`, `M27` L2-swizzled WMMA ViT, `35B Q8_0 TP=2`):**
  - Supports **on-demand DRAM→VRAM** (`auto`/`dram`, `0 B` persistent ViT VRAM, `0/13` bit-identical to `vram`) and **static VRAM** (`vram`) residency.
  - `10 × 1080p` PNG OCR (`20,452` prompt tok): **17.97 s** (`vram`) / **17.99 s** (`dram`) vs. `93.28 s` sequential baseline (**`5.19×`** ViT+PF speedup, `2.86×` end-to-end, `305.9 tok/s` decode).
  - 50-turn CUA HTTP loop (`1080p`, `B=4`): **50/50 HTTP 200**, `p50=221.6 ms`, `+0.004 GiB` VRAM delta (zero leak).
- **Continuous Batching (`B=32`) + Hybrid GDN/QSA Radix Prefix Cache (`35B Q8_0 TP=2`, Sarathi `tau=256`):**
  - Kernel floor (`--batch-selftest --max-batch 32`): **`1,024.12 tok/s`** (`32.0 tok/s/stream`, `5.59×`, **`0/512` DICE diffs**).
  - Live HTTP `--serve --max-batch 32`: **`353.6 tok/s`** peak at `B=16`, **`93.7%–93.8%`** radix prefix reuse on `14.5K` shared repo (`M1`), **`100.0%`** `json_schema` validity across `C=1..32` (`M2`), p99 ITL bounded `<= 194 ms` (`M3`).
- **Single-GPU `Qwen3.8-Flash-Next` (`gfx11-qfn-tp1`, 1× RX 7900 XTX):**
  - Runs 125B `IQ3_S` on a single 24 GB card at **59.0 / 78.9 / 60.7 tok/s** Thinking ON (**85.0 tok/s** code OFF) with only **`3.84 GiB`** net host RAM drop (`0` swap, `DIFF=0/2048`).
- **Wave32 `WMMA` Verify + `Inco AI DFlash-2` + Opt-In `DDTree` & Dynamic `TreeWY`:**
  - `0-ULP` Wave32 `iu8` WMMA verify (`k_v04_head_wmma` `356 us` avg across `248K` `Q8_0` head), `SAM + PfBurst` WMMA file-edit verification, and opt-in fork-calibrated `DDTree` (`--ddtree`) inside a single static HIP graph.
- **Tier-4 NVMe-to-VRAM P2P MoE (`--nvme-moe`, `DIFF=0`, `posix_rd=0`) & Sidecars (`--hip-moe` / `--cuda-moe`):**
  - `QFN UD-Q6_K_XL` (`--nvme-moe` auto): **33.3 / 32.3 / 33.6 tok/s** ON (`8.26–8.82 GB/s`, `0` swap), with 64-tok `rocprofv3` `cpu_moe` wait cut **`-19.5%`** vs. `v0.3.0`; **400B-class** (`16 GiB` DDR5 cap) **32.7 / 29.2 tok/s** at `150–162 tok/s` prefill (`DIFF=0/512`).
  - `QFN UD-Q6_K_XL + --cuda-moe` (RTX 4070 Ti `10.64 GiB`, `spills=0`): **52.9 (warm) / 51.5 / 50.8 tok/s** ON, **59.2 tok/s** JSON OFF (`DIFF=0/512`).

</details>

<details>
<summary><strong>Decode stage anatomy (<code>rocprofv3</code>, 64-token capture)</strong></summary>

![Decode stage anatomy (v0.6.0)](docs/assets/stage_anatomy_v060.png)

</details>

[Full benchmark tables, vision & batching suites, and stage profile](docs/BENCHMARKS.md)

## Memory

`gfx11-engine` keeps cold MoE experts in zero-copy read-only `mmap` (`--cpu-moe-mmap`, default ON) with `0 B` of GPU-pinned cold-expert RAM, cutting system RAM usage by **84%–93%** versus `Strata-rdna3`, `Carnelian`, and `Pyroclast`. Matched 32K-context, `int8` KV, 1-token forward-pass footprint on a 64 GB DDR5 + dual RX 7900 XTX host (`--cuda-moe` OFF):

| Model / engine | Combined RAM (VRAM + DRAM) | System RAM (DRAM) |
|---|---:|---:|
| **`QFN IQ3_S` (1× XTX, `TP=1`) — gfx11-engine v0.6.0** | **27.2 GiB** | **3.8 GiB** |
| **`QFN UD-Q4_K_XL` — gfx11-engine** *(v0.3.0 / v0.6.0)* | **52.8 GiB** | **5.3 GiB** |
| `QFN UD-Q4_K_XL` — Strata-rdna3 | Failed\* | Failed\* |
| `QFN UD-Q4_K_XL` — Carnelian | 86.3 GiB | 39.5 GiB |
| `QFN UD-Q4_K_XL` — Pyroclast 0.6.3 *(1× XTX)* | 75.9 GiB | 55.2 GiB |
| **`QFN UD-Q5_K_XL` — gfx11-engine** *(v0.3.0 / v0.6.0)* | **51.4 GiB** | **3.8 GiB** |
| `QFN UD-Q5_K_XL` — Strata-rdna3 | Failed\* | Failed\* |
| `QFN UD-Q5_K_XL` — Carnelian | 104.0 GiB | 57.2 GiB *(+1.4 GiB swap)* |
| `QFN UD-Q5_K_XL` — Pyroclast 0.6.3 *(1× XTX)* | 75.3 GiB | 54.5 GiB |

*\*`Failed` = timed out at 300 s under Strata-rdna3's default arena loader. Passing `--resident-experts` allows Strata-rdna3 to load at `80.8 GiB` combined / `33.4 GiB` system RAM on `UD-Q4_K_XL` and `100.9 GiB` combined / `53.3 GiB` system RAM (`+0.3 GiB` swap) on `UD-Q5_K_XL`. `Pyroclast 0.6.3` is single-GPU only (`--gpu 0`, ~20.7 GiB VRAM). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md#suite-g--host-ram--vram-footprint-shootout-pure-rx-7900-xtx) for the full `MemAvail` / `VmHWM` / `RssAnon` / `RssFile` / per-card VRAM table.*

> [!NOTE]
> **Startup vs. long-session RAM:** The `3.8–5.3 GiB` system RAM figures above are matched 1-token startup measurements (`~3.5 GiB` unreclaimable `RssAnon`). During long multi-turn sessions, Linux caches touched cold experts in reclaimable OS page cache (up to `~35 GiB` on `UD-Q4_K_XL` and `~55 GiB` on `UD-Q5_K_XL` on `TP=2`). Because those pages are read-only file cache rather than anonymous RAM, the engine won't swap or OOM under pressure, but **64 GB DDR5** is still required on `TP=2` for full-speed operation without NVMe re-faulting.

## Requirements

### Supported models (`v0.6.0`, stock GGUF, no repack)

| Model | Supported quants | Topology | Minimum VRAM / RAM |
|---|---|---|---|
| `Qwen4-35B-A3B` (incl. UD3.5 + Vision `--mmproj`) | `UD-Q4_K_XL`, `Q8_0`, `IQ3_S` | `TP=1` (1 card) or `TP=2` (2 cards) | 24 GB VRAM (`TP=1` Q4) or 2× 24 GB (`TP=2`) · 16 GB+ RAM |
| `Qwen3.8-Flash-Next` (125B, incl. Vision `--mmproj`) | `IQ3_S`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `Q2_0` | **`TP=1` (1 card)** or `TP=2` (2 cards; optional `--hip-moe` / `--cuda-moe`) | 1× or 2× 24 GB VRAM · 64 GB DDR5 |

*(Preview build targets for `Muse-Glimmer-1.5`, `Mistral 5 Nano` / `NemoChonk-95B`, `Hy4.1-Flash`, and `DeepSeek-V4.1-Flash` are included in the tree and queued for full optimization and release benchmarking in `v0.6.5`.)*

### Hardware & OS checklist

| Component | Requirement |
|---|---|
| OS & ROCm | Linux (tested on Ubuntu 26.04 + ROCm 10.2 / `HIP 7.17`). Other distros build via `ROCM_PATH`. |
| Primary GPU(s) | Discrete AMD RDNA3: `gfx1100`, `gfx1101`, or `gfx1102`. |
| Dual-GPU (`TP=2`) | Working PCIe P2P: `Above 4G Decoding`, `Resizable BAR`, `iommu=pt`, CPU-attached PCIe slots. (For non-P2P AMD multi-GPU, use `TP=1` + `--hip-moe` static sidecar.) |
| Optional static sidecar | Secondary AMD GPU via `--hip-moe` (`libgx_hip_moe.so`, no P2P required) **or** NVIDIA GPU via `--cuda-moe` (`libgx_cuda_moe.so`), both `dlopen`-loaded only when requested. |
| AM5 iGPU | Disable the `gfx1036` iGPU in BIOS, or hide it with `HIP_VISIBLE_DEVICES` / `--device`. |
| CPU | Runtime CPUID dispatch: **AVX-512** (Zen 4/5) → **AVX2+FMA+F16C** → portable scalar. |
| NVMe KV / P2P tier (optional) | Dedicated non-OS `ext4`/`xfs` directory with `O_DIRECT` (off by default). `HipFile` strict P2P optionally uses an AIS-capable `amdgpu-dkms` driver (e.g., `amdgpu/7.2.3` in `dkms status`, `ais-check -v` 4/4 `True`) + `nvme_core.multipath=N`, with automatic `io_uring` fallback. |

**Not supported in `v0.6.0`:** WSL2, RDNA3 APUs (`gfx1103`, `gfx115x`), RDNA2/RDNA4 as *primary* GPUs, standalone CUDA (NVIDIA GPUs are sidecar static-expert tier only), and non-P2P `TP=2` all-reduce (use `--hip-moe` static sidecar instead). Full BIOS/GRUB checklist in [docs/SETUP.md](docs/SETUP.md).

## Quick start

### 1. Clone and build

```sh
git clone https://github.com/LithiumDevourer/gfx11-engine.git && cd gfx11-engine
export ROCM_PATH=/opt/rocm
GX_BUILD_TARGET=gfx11-35b-tp2 ./tools/build_tp2_fast.sh   # Qwen4-35B-A3B (2 GPUs)
```

<details>
<summary>Other build targets (1 GPU 35B / QFN 125B, QFN 2 GPUs, multi-arch, optional HIP &amp; CUDA sidecars)</summary>

```sh
GX_BUILD_TARGET=gfx11-35b-tp1 ./tools/build_tp2_fast.sh   # Qwen4-35B-A3B (1 GPU)
GX_BUILD_TARGET=gfx11-qfn-tp1 ./tools/build_tp2_fast.sh   # Qwen3.8-Flash-Next 125B (1 GPU)
./tools/build_tp2_fast.sh                                 # Qwen3.8-Flash-Next 125B (default, 2 GPUs)
GX_BUILD_TARGET=all ./tools/build_tp2_fast.sh             # build all primary targets serially
GPU_ARCH=gfx1100,gfx1101,gfx1102 ./tools/build_tp2_fast.sh
```

See [docs/SETUP.md](docs/SETUP.md#optional-sidecar-builds-hip--cuda) for building the optional `build/libgx_hip_moe.so` (`--hip-moe`) or `build/libgx_cuda_moe.so` (`--cuda-moe`) sidecar libraries.

</details>

### 2. Start the server

`--model` accepts a single `.gguf`, shard 1 of a multi-shard checkpoint (`*-00001-of-0000N.gguf`, auto-discovering up to 8 shards), or a model directory. A unique sibling `*ngram*.gguf` PLE shard is auto-discovered when needed. Pass `--mmproj <path>` to enable vision.

```sh
./build/gfx11-35b-tp2 \
  --model /path/to/models/Qwen4-35B-A3B-Q8_0-00001-of-00002.gguf \
  --dflash2 /path/to/models/Qwen4-35B-A3B-DFlash2.gguf \
  --mmproj /path/to/models/mmproj-Qwen4-35B-A3B-F16.gguf \
  --mode sdot4 --hc-quant q8 --kv nvfp4 --prefill-chunk 2048 --spec 15 \
  --max-context 131072 --max-batch 16 \
  --serve 127.0.0.1:8090
```

`--kv-resident` auto-sizes to free VRAM first (`1M` of `nvfp4` KV fits 100% in VRAM on `35B TP=2` at `~2.8 GiB/card`). Only enable `--kv-auto` when your target context exceeds available VRAM + DRAM.

<details>
<summary>Single-GPU (35B TP=1 &amp; QFN 125B TP=1), Dual-GPU QFN, and sidecar / NVMe commands</summary>

```sh
# Qwen4-35B-A3B on a single 24 GB card (TP=1, pure VRAM up to 256K; optional --ostinato .cal)
./build/gfx11-35b-tp1 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --ostinato /path/to/cal/35b_udq4kxl.cal \
  --dflash2 /path/to/models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --device 0 --mode sdot4 --hc-quant q8 --kv nvfp4 --prefill-chunk 2048 --spec 15 \
  --max-context 131072 --serve 127.0.0.1:8090

# Qwen3.8-Flash-Next 125B IQ3_S on a SINGLE 24 GB card + 64 GB DDR5 (TP=1)
./build/gfx11-qfn-tp1 \
  --model /path/to/models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf \
  --ostinato /path/to/cal/iq3s.cal \
  --dflash2 /path/to/models/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf \
  --device 0 --mode sdot4 --hc-quant q8 --kv int8 --prefill-chunk 2048 --spec 7 \
  --cpu-moe-cold --qsa-indexer 1 --max-context 131072 \
  --serve 127.0.0.1:8090

# Add --hip-moe (with build/libgx_hip_moe.so) for a non-P2P secondary AMD GPU, or --cuda-moe (libgx_cuda_moe.so) for an NVIDIA sidecar
# Add --nvme-moe /mnt/nvme_scratch/gfx11-t4 for live Tier-4 NVMe-to-VRAM P2P MoE spilling on oversized models
# Add --ddtree for opt-in fork-calibrated DFlash-2 + DDTree speculative tree verification
```

More recipes (`QFN UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `--vision-residency`, `--kv-cache-dir`, `--kv-dc-box`, `--prefix-cache-nvme`, Ostinato `.cal` generation) are in [docs/USAGE.md](docs/USAGE.md).

</details>

> [!WARNING]
> Keep `--serve` bound to `127.0.0.1`: the HTTP server has no API-key authentication. Point `--kv-auto` / `--kv-cache-dir` / `--nvme-moe` / `--prefix-cache-nvme` only at a dedicated non-OS `ext4`/`xfs` drive (the engine refuses OS disks by design).

### 3. Send a request

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain what a ring buffer is."}],"max_tokens":256}'
```

<details>
<summary><strong>How it works under the hood</strong></summary>

- **4-way Ostinato MoE tiering (`Primary VRAM / HIP or CUDA Sidecar / CPU mmap DDR5 / Tier-4 NVMe-to-VRAM P2P`):** Per-rank sequential upload with `release_host()` + `drop_shard_pages()`, `0 B` of GPU-pinned cold-expert RAM, zero-copy read-only `--cpu-moe-mmap`, optional `dlopen` HIP/CUDA static sidecars (`0-ULP` router-rank accumulation), `RssAnon`-anchored Tier-4 `--nvme-moe` with retained/ephemeral `MTYPE_UC` VRAM cache, `T35HotRing`, and auto-gated scan-resistant streaming prefill, early FP32 P2P MoE all-reduce overlap, runtime `AVX-512 -> AVX2 -> scalar` CPU-MoE dispatch, and zero-dependency `io_uring` NVMe PLE streaming.
- **Vision (`mmproj`), Continuous Batching (`B=32`) & Hybrid Radix Cache:** L2-swizzled WMMA ViT with `2×16 MiB` pinned-ring staging and `auto`/`vram`/`dram` residency (`0 B` persistent ViT VRAM in `dram`), CoW paged continuous batching up to `B=32` with Sarathi `tau=256` chunked-prefill interleaving, zero-D2H GPU sampler (`100%` `json_schema` validity), and hybrid GDN/QSA radix prefix caching (`93.8%` reuse).
- **Wave32 WMMA, `DFlash-2 + DDTree`, `GVR` & `NV-KV+`:** Wave32 `iu8` WMMA verification, fork-calibrated `DDTree` inside a single static `TreeWY` HIP graph, single-pass stateless Self-Sampling `GVR` + 4-lane exact `QSA_QUAD` decode scorer, batched window-union Tier-3 `NV-KV+` paging, opt-in `--kv-dc-box`, 0-ULP greedy parity (`cos 1.00000000`), distribution-exact `DICE` rejection sampling, and multi-TU split builds (`audit_tu_split.py` zero-new-spill verification).

Full technical details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

</details>

## How this was built

I did not hand-write the HIP/C++ source code in this repository. My background is on the hardware and systems side, so my role was directing the architecture, scope, and hardware constraints, selecting and distilling research papers and upstream techniques, catching regressions across sessions, and enforcing strict verification gates.

All kernel/engine code, test harnesses, and benchmark runs were authored and executed using AI coding models (including Neon for kernel/systems architecture and DeepSeek V4.1 1017 & 1214 for rig execution, profiling, and tooling) under a strict verification loop: every change had to pass automated parity checks (`0-ULP` greedy / distribution-exact `DICE` sampling), `llvm-readelf` zero-new-spill checks, zero new `gcvm` kernel faults, and independent audit reviews before merging.

---

<p align="center">
  <a href="CHANGELOG.md">What's new</a> ·
  <a href="docs/SETUP.md">Setup &amp; troubleshooting</a> ·
  <a href="docs/USAGE.md">Usage &amp; API</a> ·
  <a href="docs/BENCHMARKS.md">Benchmarks</a> ·
  <a href="docs/ARCHITECTURE.md">Architecture</a> ·
  <a href="docs/ROADMAP.md">Roadmap</a> ·
  <a href="AGENTS.md">Agents</a> ·
  <a href="CONTRIBUTING.md">Contributing</a> ·
  <a href="LICENSE">MIT license</a> ·
  <a href="THIRD_PARTY_NOTICES.md">Credits</a>
</p>
