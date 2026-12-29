<h1 align="center">gfx11-engine</h1>

<p align="center">
  <strong>Run Qwen4-35B-A3B and Qwen3.8-Flash-Next (125B) on AMD RDNA3 GPUs with stock GGUFs.</strong><br>
  Up to 950K context · Continuous batching · Optional HIP &amp; CUDA sidecars · Tier-4 NVMe P2P MoE &amp; NV-KV+ · Linux · ROCm/HIP · <code>gfx1100</code> / <code>gfx1101</code> / <code>gfx1102</code> · <code>v0.3.0</code>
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

`gfx11-engine` is a from-scratch ROCm/HIP Ostinato inference engine for AMD RDNA3 discrete GPUs. It loads stock GGUF shards (including Unsloth Dynamic 3.5) with no weight repacking, uses zero-copy `mmap` cold experts so 125B MoE checkpoints (`IQ3_S` through `UD-Q6_K_XL`) run with only **3.8–5.3 GiB** system RAM drop, supports multi-request continuous batching, optional non-P2P AMD HIP and NVIDIA CUDA static expert sidecars, high-throughput Tier-3 NVMe KV paging (`NV-KV+`) and Tier-4 NVMe-to-VRAM P2P MoE streaming, and serves an OpenAI-compatible HTTP API.

> Personal project released as-is under MIT. No support SLA; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Performance

Measured on dual RX 7900 XTX (`gfx1100`, 24 GB each), Ryzen 7 7800X3D, and 64 GB DDR5 with DFlash-2 speculative decoding. All primary suites run on **pure dual RX 7900 XTX (`--cuda-moe` OFF)**; optional RTX 4070 Ti CUDA sidecar numbers are reported in their own section below. All tables use Qwen's recommended sampling presets (never greedy-only) and pass fixed-seed lossless `DICE` parity checks (`DIFF=0`); any opt-in quality-gated approximation must pass the `sym_KLD <= 1e-3` gate against the FP32 reference (or sparse argmax + passkey recall for `--kv-dc-box`). Summary tables report Combined and Think tok/s; Answer tok/s is recorded in raw logs and omitted here because short `<50`-token answer spans produce timing noise.

<details open>
<summary><strong>4K everyday decode (pure RX 7900 XTX)</strong> · median across <code>prose_4k</code> / <code>code_4k</code> / <code>json_4k</code></summary>

| Model | Quant | Topology / KV | Thinking OFF (`prose/code/json`) | Thinking ON (`prose/code/json`) | Host RAM (`VmHWM`) |
|---|---|---|---:|---:|---:|
| `Qwen4-35B-A3B` (UD3.5) | `UD-Q4_K_XL` | `TP=2` · `nvfp4` | **315.5 / 341.2 / 256.3** | **246.4 / 310.8 / 298.0** | 3.79 GiB |
| `Qwen4-35B-A3B` (UD3.5) | `UD-Q4_K_XL` | `TP=1` · `nvfp4` (Ostinato) | **188.1 / 251.6 / 230.4** | **187.6 / 194.8 / 227.1** | 4.96 GiB |
| `Qwen4-35B-A3B` | `Q8_0` | `TP=1` · `nvfp4` (Ostinato) | **162.5 / 162.8 / 135.9** | **140.1 / 143.3 / 135.7** | 4.96 GiB\* |
| `Qwen3.8-Flash-Next` (125B) | `IQ3_S` | `TP=2` · `int8` | **169.1 / 198.9 / 243.1** | **160.3 / 188.7 / 184.4** | 3.01 GiB\* |
| `Qwen3.8-Flash-Next` (125B) | `UD-Q4_K_XL` | `TP=2` · `int8` | **98.6 / 131.4 / 117.4** | **80.4 / 120.3 / 94.2** | 3.57 GiB\* |
| `Qwen3.8-Flash-Next` (125B) | `UD-Q5_K_XL` | `TP=2` · `int8` | **57.8 / 60.8 / 55.2** | **61.8 / 59.8 / 58.2** | 6.75 GiB\* |
| `Qwen3.8-Flash-Next` (125B) | `UD-Q6_K_XL` | `TP=2` · `int8` (`mmap`) | **38.9 / 40.4 / 57.9** | **42.9 / 42.1 / 42.7** | 6.75 GiB\* |

*Thinking ON uses `temp=1.0, top_p=0.95, top_k=20`; Thinking OFF uses `temp=0.7, top_p=0.80, top_k=20` (`presence_penalty=0.0`). `35B UD-Q4_K_XL TP=2` peaks at **381.5 tok/s** (`json` ON). \*Startup / `--cpu-moe-mmap` `VmHWM` (`RssAnon` stays `2.83–3.48 GiB`; reclaimable OS page cache faults in cold shards on demand).*

</details>

<details open>
<summary><strong>Long context scaling (128K → 950K, pure RX 7900 XTX)</strong> · cold prompt, zero prefix cache, Thinking ON</summary>

`v0.3.0` adds single-pass Self-Sampling `GVR` sparse QSA indexing (decode + prefill), `DFlash-2` drafter graph pre-warming, and `NV-KV+` batched Tier-3 NVMe KV paging (`1.48×–1.58×` faster spilled 128K decode).

| Model / KV / mode | Context | Prefill | Decode (Combined) | Passkey | Host RAM (`VmHWM`) |
|---|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) | 128K | **10,500 tok/s** | **244.3 / 212.8 tok/s** | 2/2 | 3.79 GiB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) | 512K | **8,373 tok/s** (`+5.4%`) | **213.3 / 198.7 tok/s** | 2/2 | 3.79 GiB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) | 950K | **7,236 tok/s** (`+10.7%`) | **193.5 tok/s** | 1/1 | 3.79 GiB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, **forced Tier-3 NVMe KV**) | 128K | — | **142.2 tok/s** (`1.58×`) | 1/1 | — |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `int8`, **forced Tier-3 NVMe KV**) | 128K | — | **141.7 tok/s** (`1.48×`) | 1/1 | — |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`, auto pure VRAM) | 128K | **5,268 tok/s** | **162.2 / 159.3 tok/s** (`+7.5%`) | 2/2 | 8.99 GiB |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`) *(v0.1.2)* | 950K | 1,269 tok/s | **69.4 tok/s** | 1/1 | 31.10 GB |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` (`TP=2`, `int8`, mmap) | 128K | 2,243 tok/s | **49.5 / 51.8 tok/s** | 2/2 | 28.8 GiB |

</details>

<details open>
<summary><strong>Tier-4 NVMe P2P MoE, NV-KV+, Sidecars, Batching &amp; AVX2</strong></summary>

- **Tier-4 NVMe-to-VRAM P2P MoE (`--nvme-moe <dir>`, `RssAnon` budgeting + `MTYPE_UC` VRAM victim cache + auto `NV-W4` streaming prefill, `DIFF=0`, `posix_rd=0`):**
  - `QFN UD-Q6_K_XL` (`--nvme-moe` auto small-spill): **32.2 / 35.9 / 35.9 tok/s** Thinking ON (**`+22%..+32%`** vs. `v0.2.0`), cutting NVMe reads by `-83.7%` (`8.87 GB/s`, `0` swap).
  - **400B-class preview (`--nvme-moe-ddr5-gib 16`, `48.42 GiB` live NVMe P2P, `NV-W4` auto-ON):** `4K` **36.5 tok/s** (`prose`, **`+59.4%`**) / **34.5 tok/s** (`code`, **`+38.6%`**) at **150–161 tok/s** prefill (`2.6×`); `16K` **778.9 tok/s** streaming prefill / **18.9 tok/s** decode (`DIFF=0`).
  - `--nvme-p2p-selftest` **12/12 PASS**: strict `HipFile` P2P (`n_posix_rd=0`, `crc_bad=0`).
- **Tier-3 NVMe KV Paging (`NV-KV+`) & opt-in `--kv-dc-box` (`DIFF=0`, `n_posix_reads=0`):**
  - `35B TP=2` `128K` forced spill (`--kv-resident 32768 --kv-dram-mib 64`): `int8` `96.0 →` **141.7 tok/s** (**`1.48×`**), `nvfp4` `90.2 →` **142.2 tok/s** (**`1.58×`**), `85.9%` delta reuse; `35B TP=1` `34K` spill `99.1 →` **128.7 tok/s** (**`1.30×`**).
  - Opt-in `--qsa-indexer 0 --kv-dc-box` (zero trained indexer weights): **90.4 tok/s** on `35B` `128K` forced spill (`DIFF=0/256`, `PASSKEY=YES`) and **115.1 tok/s** on `QFN IQ3_S` `34K`.
- **Optional static expert sidecars (`--hip-moe` &amp; `--cuda-moe`, `0` spills, `DIFF=0`):**
  - **CUDA (`--cuda-moe`, 2× XTX + RTX 4070 Ti `10.66 GiB`):** `QFN UD-Q4_K_XL` `4K` Think ON **101.5 / 128.9 / 109.8 tok/s** · Think OFF **110.1 / 140.8 / 153.3 tok/s** (`rocprofv3` `ar/p2p` wait cut **-39.5%**); `QFN UD-Q6_K_XL` `4K` Think ON **51.5 / 50.5 / 51.6 tok/s** (**`+20.3%`** vs. `v0.2.0`) · Think OFF **47.2 / 48.5 / 71.8 tok/s**.
  - **Non-P2P AMD HIP (`--hip-moe`, `build/libgx_hip_moe.so`):** Certified on `35B Q8_0 TP=1` + sidecar (`12.08 GiB` cold experts): `T=1` `63.4 → 84.2 tok/s` (`+32.8%`), `--spec 15` `88.7 → 138.9 tok/s` (`1.57×`).
- **Continuous batching (`--serve --max-batch 8`, diverse prompts, `v0.2.0` carried forward; `--batch-selftest` PASS in `v0.3.0`):**
  - `35B TP=2`: `B=1` `122.6` → `B=8` **461.1 tok/s** (`3.76×`); `35B TP=1`: `B=8` **165.0 tok/s** (`2.31×`); `QFN IQ3_S TP=2`: `B=8` **155.6 tok/s** (`2.89×`).
- **AVX2 CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`, 13 formats, `t1_bdiff=0`):** `QFN UD-Q4_K_XL` `--spec 0` AVX2 **55.6 tok/s** (`8.42×` over scalar, `95.4%` of AVX-512).

</details>

<details>
<summary><strong>Decode stage anatomy (<code>rocprofv3</code>, 64-token capture)</strong></summary>

![Decode stage anatomy (v0.3.0)](docs/assets/stage_anatomy_v030.png)

</details>

[Full benchmark tables, stage profile, and thermal telemetry](docs/BENCHMARKS.md)

## Memory

`gfx11-engine` keeps cold MoE experts in zero-copy read-only `mmap` (`--cpu-moe-mmap`, default ON) with `0 B` of GPU-pinned cold-expert RAM, cutting system RAM usage by **84%–93%** versus `Strata-rdna3`, `Carnelian`, and `Pyroclast`. Matched 32K-context, `int8` KV, 1-token forward-pass footprint on a 64 GB DDR5 + dual RX 7900 XTX host (`--cuda-moe` OFF):

| Model / engine | Combined RAM (VRAM + DRAM) | System RAM (DRAM) |
|---|---:|---:|
| **`QFN UD-Q4_K_XL` — gfx11-engine v0.3.0** | **52.8 GiB** | **5.3 GiB** |
| `QFN UD-Q4_K_XL` — Strata-rdna3 | Failed\* | Failed\* |
| `QFN UD-Q4_K_XL` — Carnelian | 86.3 GiB | 39.5 GiB |
| `QFN UD-Q4_K_XL` — Pyroclast 0.6.3 *(1× XTX)* | 75.9 GiB | 55.2 GiB |
| **`QFN UD-Q5_K_XL` — gfx11-engine v0.3.0** | **51.4 GiB** | **3.8 GiB** |
| `QFN UD-Q5_K_XL` — Strata-rdna3 | Failed\* | Failed\* |
| `QFN UD-Q5_K_XL` — Carnelian | 104.0 GiB | 57.2 GiB *(+1.4 GiB swap)* |
| `QFN UD-Q5_K_XL` — Pyroclast 0.6.3 *(1× XTX)* | 75.3 GiB | 54.5 GiB |

*\*`Failed` = timed out at 300 s under Strata-rdna3's default arena loader. Passing `--resident-experts` allows Strata-rdna3 to load at `80.8 GiB` combined / `33.4 GiB` system RAM on `UD-Q4_K_XL` and `100.9 GiB` combined / `53.3 GiB` system RAM (`+0.3 GiB` swap) on `UD-Q5_K_XL`. `Pyroclast 0.6.3` is single-GPU only (`--gpu 0`, ~20.7 GiB VRAM). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md#suite-g--host-ram--vram-footprint-shootout-pure-rx-7900-xtx) for the full `MemAvail` / `VmHWM` / `RssAnon` / `RssFile` / per-card VRAM table.*

> [!NOTE]
> **Startup vs. long-session RAM:** The `3.8–5.3 GiB` system RAM figures above are matched 1-token startup measurements (`~3.5 GiB` unreclaimable `RssAnon`). During long multi-turn sessions, Linux caches touched cold experts in reclaimable OS page cache (up to `~35 GiB` on `UD-Q4_K_XL` and `~55 GiB` on `UD-Q5_K_XL` on `TP=2`). Because those pages are read-only file cache rather than anonymous RAM, the engine won't swap or OOM under pressure, but **64 GB DDR5** is still required on `TP=2` for full-speed operation without NVMe re-faulting.

## Requirements

### Supported models (`v0.3.0`, stock GGUF, no repack)

| Model | Supported quants | Topology | Minimum VRAM / RAM |
|---|---|---|---|
| `Qwen4-35B-A3B` (incl. Unsloth Dynamic 3.5) | `UD-Q4_K_XL`, `Q8_0`, `IQ3_S` | `TP=1` (1 card) or `TP=2` (2 cards) | 24 GB VRAM (`TP=1` Q4) or 2× 24 GB (`TP=2`) · 16 GB+ RAM |
| `Qwen3.8-Flash-Next` (125B) | `IQ3_S`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `Q2_0` | `TP=2` (2 cards; optional `--hip-moe` / `--cuda-moe` sidecar) | 2× 24 GB VRAM · 64 GB DDR5 |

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

**Not supported in `v0.3.0`:** WSL2, RDNA3 APUs (`gfx1103`, `gfx115x`), RDNA2/RDNA4 as *primary* GPUs, standalone CUDA (NVIDIA GPUs are sidecar static-expert tier only), and non-P2P `TP=2` all-reduce (use `--hip-moe` static sidecar instead). Full BIOS/GRUB checklist in [docs/SETUP.md](docs/SETUP.md).

## Quick start

### 1. Clone and build

```sh
git clone https://github.com/LithiumDevourer/gfx11-engine.git && cd gfx11-engine
export ROCM_PATH=/opt/rocm
GX_BUILD_TARGET=gfx11-35b-tp2 ./tools/build_tp2_fast.sh   # Qwen4-35B-A3B (2 GPUs)
```

<details>
<summary>Other build targets (1 GPU, QFN 125B, multi-arch, optional HIP &amp; CUDA sidecars)</summary>

```sh
GX_BUILD_TARGET=gfx11-35b-tp1 ./tools/build_tp2_fast.sh   # Qwen4-35B-A3B (1 GPU)
./tools/build_tp2_fast.sh                                 # Qwen3.8-Flash-Next 125B (default, 2 GPUs)
GX_BUILD_TARGET=all ./tools/build_tp2_fast.sh             # build all three serially
GPU_ARCH=gfx1100,gfx1101,gfx1102 ./tools/build_tp2_fast.sh
```

See [docs/SETUP.md](docs/SETUP.md#optional-sidecar-builds-hip--cuda) for building the optional `build/libgx_hip_moe.so` (`--hip-moe`) or `build/libgx_cuda_moe.so` (`--cuda-moe`) sidecar libraries.

</details>

### 2. Start the server

`--model` accepts a single `.gguf`, shard 1 of a multi-shard checkpoint (`*-00001-of-0000N.gguf`, auto-discovering up to 8 shards), or a model directory. A unique sibling `*ngram*.gguf` PLE shard is auto-discovered when needed.

```sh
./build/gfx11-35b-tp2 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dflash2 /path/to/models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --mode sdot4 --hc-quant q8 --kv nvfp4 --prefill-chunk 2048 --spec 15 \
  --max-context 131072 --max-batch 4 \
  --serve 127.0.0.1:8090
```

`--kv-resident` auto-sizes to free VRAM first (`1M` of `nvfp4` KV fits 100% in VRAM on `35B TP=2` at `~2.8 GiB/card`). Only enable `--kv-auto` when your target context exceeds available VRAM + DRAM.

<details>
<summary>Single-GPU (35B TP=1), 125B (QFN IQ3_S), and sidecar / NVMe commands</summary>

```sh
# Qwen4-35B-A3B on a single 24 GB card (TP=1, pure VRAM up to 256K; optional --ostinato .cal)
./build/gfx11-35b-tp1 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --ostinato /path/to/cal/35b_udq4kxl.cal \
  --dflash2 /path/to/models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --device 0 --mode sdot4 --hc-quant q8 --kv nvfp4 --prefill-chunk 2048 --spec 15 \
  --max-context 131072 --serve 127.0.0.1:8090

# Qwen3.8-Flash-Next 125B IQ3_S on 2x 24 GB + 64 GB DDR5 (TP=2, auto VRAM / unpaged DRAM)
./build/gfx11-qfn-tp2 \
  --model /path/to/models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf \
  --ostinato /path/to/cal/iq3s.cal \
  --dflash2 /path/to/models/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf \
  --mode sdot4 --hc-quant q8 --kv int8 --prefill-chunk 2048 --spec 7 \
  --cpu-moe-cold --qsa-indexer 1 --max-context 983040 \
  --kv-dram-only --serve 127.0.0.1:8090

# Add --hip-moe (with build/libgx_hip_moe.so) for a non-P2P secondary AMD GPU, or --cuda-moe (libgx_cuda_moe.so) for an NVIDIA sidecar
# Add --nvme-moe /mnt/nvme_scratch/gfx11-t4 for live Tier-4 NVMe-to-VRAM P2P MoE spilling on oversized models
```

More recipes (`QFN UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `--kv-cache-dir`, `--kv-dc-box`, Ostinato `.cal` generation) are in [docs/USAGE.md](docs/USAGE.md).

</details>

> [!WARNING]
> Keep `--serve` bound to `127.0.0.1`: the HTTP server has no API-key authentication. Point `--kv-auto` / `--kv-cache-dir` / `--nvme-moe` only at a dedicated non-OS `ext4`/`xfs` drive (the engine refuses OS disks by design).

### 3. Send a request

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain what a ring buffer is."}],"max_tokens":256}'
```

<details>
<summary><strong>How it works under the hood</strong></summary>

- **4-way Ostinato MoE tiering (`Primary VRAM / HIP or CUDA Sidecar / CPU mmap DDR5 / Tier-4 NVMe-to-VRAM P2P`):** Per-rank sequential upload with `release_host()` + `drop_shard_pages()`, `0 B` of GPU-pinned cold-expert RAM, zero-copy read-only `--cpu-moe-mmap`, optional `dlopen` HIP/CUDA static sidecars (`0-ULP` router-rank accumulation), `v0.3.0` `RssAnon`-anchored Tier-4 `--nvme-moe` with retained/ephemeral `MTYPE_UC` VRAM cache, `T35HotRing`, and auto-gated scan-resistant streaming prefill, early FP32 P2P MoE all-reduce overlap, runtime `AVX-512 -> AVX2 -> scalar` CPU-MoE dispatch, and zero-dependency `io_uring` NVMe PLE streaming.
- **Long-context sparse indexing & `NV-KV+`:** Single-pass stateless Self-Sampling `GVR` sparse top-k indexing (decode + prefill), batched window-union Tier-3 NVMe KV paging with zero-sync spilled prefill, Tideway hot-tail delta protection, MoE-first `3.0 GiB` auto KV-RAM partitioning, and opt-in `--kv-dc-box` exact bounding-box KV indexing.
- **Continuous batching & lossless speculation:** `SlotState[B]` multi-request decode with chunked-prefill interleaving (`B == 1` stays on full `DFlash-2 + SAM` with `0%` regression), pre-warmed `DFlash-2` drafter graphs, 0-ULP greedy parity (`cos 1.00000000`), distribution-exact `DICE` rejection sampling, 0-ULP streaming `Q8_0` `lm_head` + bit-plane pruning, backwards-compatible `.cal` GGUF fingerprinting, and `llvm-readelf` zero-new-spill verification.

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
