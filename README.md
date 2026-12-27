<h1 align="center">gfx11-engine</h1>

<p align="center">
  <strong>Run Qwen4-35B-A3B and Qwen3.8-Flash-Next (125B) on AMD RDNA3 GPUs with stock GGUFs.</strong><br>
  Up to 950K context · Continuous batching · Optional HIP &amp; CUDA sidecars · Tier-4 NVMe P2P MoE · Linux · ROCm/HIP · <code>gfx1100</code> / <code>gfx1101</code> / <code>gfx1102</code> · <code>v0.2.1</code>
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

`gfx11-engine` is a from-scratch ROCm/HIP Ostinato inference engine for AMD RDNA3 discrete GPUs. It loads stock GGUF shards with no weight repacking, uses zero-copy `mmap` cold experts so 125B MoE checkpoints (`IQ3_S` through `UD-Q6_K_XL`) run with only **4.1–5.1 GiB** net host RAM drop, supports multi-request continuous batching, an optional CUDA static expert sidecar, and live Tier-4 NVMe-to-VRAM P2P MoE streaming, and serves an OpenAI-compatible HTTP API.

> Personal project released as-is under MIT. No support SLA; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Performance

Measured on dual RX 7900 XTX (`gfx1100`, 24 GB each), Ryzen 7 7800X3D, and 64 GB DDR5 with DFlash-2 speculative decoding. All primary suites below run on **pure dual RX 7900 XTX (`--cuda-moe` OFF)**; optional RTX 4070 Ti CUDA sidecar numbers are reported in their own section below. All tables use Qwen's recommended sampling presets (never greedy-only) and pass fixed-seed lossless `DICE` parity checks (`DIFF=0`); any opt-in or quality-gated approximation must pass the `sym_KLD <= 1e-3` logit gate against the FP32 reference. Unchanged `< 5%` `v0.1.2` baseline rows are carried forward verbatim (marked `v0.1.2`). Summary tables report Combined and Think tok/s; Answer tok/s is recorded in raw logs and omitted here because short `<50`-token answer spans produce timing noise.

<details open>
<summary><strong>4K everyday decode (pure RX 7900 XTX)</strong> · median across <code>prose_4k</code> + <code>code_4k</code> + <code>json_4k</code></summary>

| Model | Quant | Topology / KV | Thinking OFF | Thinking ON | Host RAM (`VmHWM`) |
|---|---|---|---:|---:|---:|
| `Qwen4-35B-A3B` *(v0.1.2)* | `UD-Q4_K_XL` | `TP=2` · `nvfp4` | **343.1 tok/s** | **268.0 tok/s** | 3.68 GB |
| `Qwen4-35B-A3B` *(v0.1.2)* | `UD-Q4_K_XL` | `TP=1` · `nvfp4` | **256.4 tok/s** | **185.7 tok/s** | 4.84 GB |
| `Qwen4-35B-A3B` *(v0.1.2)* | `Q8_0` | `TP=2` · `nvfp4` | **304.1 tok/s** | **255.1 tok/s** | 3.83 GB |
| `Qwen3.8-Flash-Next` (125B) *(v0.1.2)* | `IQ3_S` | `TP=2` · `int8` | **175.7 tok/s** | **166.0 tok/s** | 5.87 GiB\* |
| `Qwen3.8-Flash-Next` (125B) *(v0.1.2)* | `UD-Q4_K_XL` | `TP=2` · `int8` | **104.4 tok/s** | **110.3 tok/s** | 6.75 GiB\* |
| `Qwen3.8-Flash-Next` (125B) | `UD-Q5_K_XL` | `TP=2` · `int8` | **56.6 tok/s** | **57.9 tok/s** | 6.75 GiB\* |
| `Qwen3.8-Flash-Next` (125B) | `UD-Q6_K_XL` | `TP=2` · `int8` | **41.9 tok/s** | **39.2 tok/s** | 6.75 GiB\* |

*Thinking ON uses `temp=1.0, top_p=0.95, top_k=20`; Thinking OFF uses `temp=0.7, top_p=0.80, top_k=20` (`presence_penalty=0.0`). `v0.1.2` rows report `MAXRSS` in decimal `GB`; `v0.2.0` rows report `VmHWM` in `GiB`. \*1-token `--cpu-moe-mmap` startup `VmHWM` (`RssAnon` stays `2.83–3.48 GiB`; reclaimable page-cache `VmHWM` grows as cold shards are faulted in during long generations).*

</details>

<details open>
<summary><strong>Long context scaling (64K → 950K, pure RX 7900 XTX)</strong> · cold prompt, zero prefix cache, Thinking ON</summary>

`v0.2.0` auto-sizes `--kv-resident` to free VRAM first (`Qwen4-35B-A3B` runs 100% pure-VRAM KV up to `950K` on `TP=2` out of the box), adds zero-spill `QSA+idx` prefill/decode kernels, and uses an unpaged Tier-2 DRAM fast path when `QFN` spills to DDR5.

| Model / KV / mode | Context | Prefill | Decode (Combined) | Passkey | Host RAM (`VmHWM`) |
|---|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) *(v0.1.2)* | 64K | 10,695 tok/s | **251.4 tok/s** | 1/1 | 3.61 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) *(v0.1.2)* | 128K | 10,367 tok/s | **215.3 tok/s** | 1/1 | 3.62 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) *(v0.1.2)* | 256K | 9,073 tok/s | **211.2 tok/s** | 1/1 | 3.62 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM, **v0.2.0**) | 512K | **7,948 tok/s** | **206.2 tok/s** | 2/2 | **3.62 GiB** |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM, **v0.2.0**) | 950K | **6,535 tok/s** | **201.9 tok/s** | 1/1 | **3.61 GiB** |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=1`, `nvfp4`, pure VRAM) *(v0.1.2)* | 256K | 6,023 tok/s | **182.9 tok/s** | 1/1 | 6.32 GB |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`, auto pure VRAM, **v0.2.0**) | 128K | **5,267 tok/s** | **152.5 tok/s** | 2/2 | **8.94 GiB** |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`) *(v0.1.2)* | 950K | 1,269 tok/s | **69.4 tok/s** | 1/1 | 31.10 GB |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` (`TP=2`, `int8`, mmap, **v0.2.0**) | 128K | 2,313 tok/s | **53.4 tok/s** | 2/2 | **27.91 GiB** |

</details>

<details open>
<summary><strong>New in <code>v0.2.0</code>: continuous batching, CUDA static sidecar, Tier-4 NVMe P2P MoE &amp; AVX2</strong></summary>

- **Continuous batching (`--serve --max-batch 8`, diverse per-slot prompts, `--batch-selftest` `0/156 + 0/72 DIFF=0`):**
  - `Qwen4-35B-A3B` `UD-Q4_K_XL` `TP=2`: `B=1` `122.6` → `B=2` **225.3** → `B=4` **339.9** → `B=8` **461.1 tok/s** aggregate (**3.76×**, `57.6 tok/s/slot`)
  - `Qwen4-35B-A3B` `UD-Q4_K_XL` `TP=1`: `B=1` `71.4` → `B=8` **165.0 tok/s** aggregate (**2.31×**)
  - `Qwen3.8-Flash-Next` `IQ3_S` `TP=2`: `B=1` `53.8` → `B=8` **155.6 tok/s** aggregate (**2.89×**)
- **Optional non-P2P AMD HIP static expert sidecar (`--hip-moe`, `build/libgx_hip_moe.so`, `0` spills, 45/45 parity, `DIFF=0`):**
  - Lets non-P2P multi-GPU AMD rigs (PCIe x16 + chipset x4 or 3-GPU AMD setups) offload cold routed experts onto a secondary AMD GPU without PCIe P2P. Certified live on `35B Q8_0` `TP=1` + sidecar (`12.08 GiB`, `100%` cold experts): `T=1` `63.4 → 84.2 tok/s` (**`+32.8%`**), `--dflash2 --spec 15` `88.7 → 138.9 tok/s` (**`1.57×` / `+56.6%`**).
- **Optional CUDA static expert sidecar (`--cuda-moe`, 2× RX 7900 XTX + RTX 4070 Ti `10.66 GiB`, `spills=0`, `DIFF=0`):**
  - `QFN UD-Q4_K_XL`: `4K` Think ON **124.8 / 124.2 / 131.9 tok/s** (`prose/code/json`) · Think OFF **107.8 / 146.3 / 168.2 tok/s** · `128K` Think ON **80.9 / 78.4 tok/s** (**+56% / +43%** vs. pure XTX) · `B=1→8` serve **36.0 → 118.5 tok/s** (**3.29×**) · `rocprofv3` exposed CPU cold-MoE wait cut **-42.1%** (`37.13 → 21.51 ms/win`, `+24.3%` unprofiled)
  - `QFN UD-Q6_K_XL`: `4K` Think ON **37.4 / 42.8 / 47.6 tok/s** · Think OFF **46.7 / 46.4 / 65.6 tok/s** (`+36%` JSON), 1-tok RAM drop `4.92 GiB` (`VmHWM 6.75 GiB`)
- **Live Tier-4 NVMe-to-VRAM P2P MoE streaming (`--nvme-moe <dir>`, opt-in, `0` overhead when OFF, `DIFF=0`):**
  - `--nvme-p2p-selftest` **12/12 PASS**: Branch B strict `HipFile` P2P **12.06–12.07 GB/s** (`n_posix_rd=0`) · Branch A `io_uring SQPOLL` **14.21 GB/s** (`crc_bad=0`).
  - `QFN UD-Q6_K_XL` (`--nvme-moe` auto): `26.3 / 27.1 / 28.3 tok/s` ON (`8.11–9.33 GB/s`, `posix_rd=0`, `DIFF=0/512`).
  - **400B-class preview (`--nvme-moe-ddr5-gib 16`, `48.42 GiB` live NVMe P2P):** **22.9 tok/s** (`prose`) / **24.9 tok/s** (`code`), `7.60–8.91 GB/s`, `posix_rd=0`, `DIFF=0/512`.
- **AVX2 CPU-MoE fallback (`src/kernels/cpu_moe_avx2.hpp`, 13 formats, `t1_bdiff=0`):**
  - `QFN UD-Q4_K_XL` `--spec 0` live decode: AVX-512 `58.3 tok/s` · **AVX2 `55.6 tok/s` (`8.42×` over scalar, `95.4%` of AVX-512)** · scalar `6.6 tok/s`.

</details>

<details>
<summary><strong>Decode stage anatomy (<code>rocprofv3</code>, 64-token pure-VRAM capture)</strong></summary>

![Decode stage anatomy (v0.2.0)](docs/assets/stage_anatomy_v020.png)

</details>

[Full benchmark tables, stage profile, and thermal telemetry](docs/BENCHMARKS.md)

## Memory

`v0.2.0` adds zero-copy read-only `mmap` for static cold experts (`--cpu-moe-mmap`, default ON) and trims unused swap padding, dropping unreclaimable anonymous host RAM (`RssAnon`) by **81%–92%** vs. `v0.1.2`. Matched 32K-context, `--kv int8` 1-token forward-pass footprint on pure dual RX 7900 XTX (`--cuda-moe` OFF) vs. `v0.1.2` and pinned upstream clones of `Strata-rdna3` (`ad11c0a`) and `Carnelian` (`a224139` / `v2026.12.8`):

| Model / engine | Net host RAM drop | `VmHWM` / `RssAnon` / `RssFile` | VRAM (Card 0 + 1) | Status |
|---|---:|---|---|---|
| `QFN IQ3_S` — **gfx11-engine v0.2.0** (`--cpu-moe-mmap`) | **4.09 GiB** | 5.87 / 2.83 / 2.82 GiB | 23.67 + 23.70 GiB | **PASS** |
| `QFN IQ3_S` — gfx11-engine v0.1.2 | 17.40 GiB | 17.95 / 15.11 / 2.94 GiB | 23.67 + 23.70 GiB | PASS |
| `QFN IQ3_S` — Strata-rdna3 `ad11c0a` | 47.85 GiB | 48.31 / 47.47 / 3.20 GiB | 23.66 + 23.73 GiB | PASS |
| `QFN IQ3_S` — Carnelian `a224139` | 47.63 GiB | 48.42 / 47.59 / 1.96 GiB | 23.67 + 22.97 GiB | PASS |
| `QFN UD-Q4_K_XL` — **gfx11-engine v0.2.0** (`--cpu-moe-mmap`) | **4.46 GiB** | 6.75 / 3.48 / 3.15 GiB | 23.70 + 23.73 GiB | **PASS** (47.6 s) |
| `QFN UD-Q4_K_XL` — gfx11-engine v0.1.2 | 48.91 GiB | 49.75 / 44.88 / 2.93 GiB | 23.71 + 23.73 GiB | PASS (50.1 s) |
| `QFN UD-Q4_K_XL` — Strata-rdna3 default arena | 0.63 GiB partial | 3.08 / 0.28 / 1.65 GiB | 0.04 + 5.65 GiB | **TIMEOUT** `rc=124` (300 s) |
| `QFN UD-Q4_K_XL` — Strata-rdna3 `--resident-experts` | 33.39 GiB | 42.13 / 0.79 / 40.75 GiB | 23.70 + 23.74 GiB | PASS (73.9 s) |
| `QFN UD-Q4_K_XL` — Carnelian `a224139` | 39.54 GiB | 42.54 / 4.85 / 5.25 GiB | 23.70 + 23.01 GiB | PASS (62.8 s) |
| `QFN UD-Q5_K_XL` (147.4 GiB) — **gfx11-engine v0.2.0** | **4.96 GiB** | 6.75 / 3.48 / 3.29 GiB | 23.80 + 23.82 GiB | **PASS** (58.6 s) |
| `QFN UD-Q6_K_XL` (157.6 GiB) — **gfx11-engine v0.2.0** | **5.10 GiB** | 6.75 / 3.48 / 3.17 GiB | 23.96 + 23.94 GiB | **PASS** (59.6 s) |

- On **`QFN IQ3_S`**, `gfx11-engine v0.2.0` uses **43.76 GiB (-91.4%)** less net host RAM than `Strata-rdna3` and **43.54 GiB (-91.4%)** less than `Carnelian` (**-13.31 GiB / -76.5%** vs. `v0.1.2`).
- On **`QFN UD-Q4_K_XL`**, zero-copy `--cpu-moe-mmap` cuts net host RAM drop by **-44.46 GiB (-90.9%)** vs. `v0.1.2` — **28.94 GiB (-86.7%)** less than `Strata-rdna3 --resident-experts` and **35.09 GiB (-88.7%)** less than `Carnelian`.
- Competitor throughput (`tok/s`) on identical hardware has not been measured and is marked `[TBD]` in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Requirements

### Supported models (`v0.2.0`, stock GGUF, no repack)

| Model | Supported quants | Topology | Minimum VRAM / RAM |
|---|---|---|---|
| `Qwen4-35B-A3B` | `UD-Q4_K_XL`, `Q8_0`, `IQ3_S` | `TP=1` (1 card) or `TP=2` (2 cards) | 24 GB VRAM (`TP=1` Q4) or 2× 24 GB (`TP=2`) · 16 GB+ RAM |
| `Qwen3.8-Flash-Next` (125B) | `IQ3_S`, `UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `Q2_0` | `TP=2` (2 cards; optional `--cuda-moe` sidecar) | 2× 24 GB VRAM · 64 GB DDR5 |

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

**Not supported in `v0.2.1`:** WSL2, RDNA3 APUs (`gfx1103`, `gfx115x`), RDNA2/RDNA4 as *primary* GPUs, standalone CUDA (NVIDIA GPUs are sidecar static-expert tier only), and non-P2P `TP=2` all-reduce (use `--hip-moe` static sidecar instead). Full BIOS/GRUB checklist in [docs/SETUP.md](docs/SETUP.md).

## Quick start

### 1. Clone and build

```sh
git clone https://github.com/LithiumDevourer/gfx11-engine.git && cd gfx11-engine
export ROCM_PATH=/opt/rocm
GX_BUILD_TARGET=gfx11-35b-tp2 ./tools/build_tp2_fast.sh   # Qwen4-35B-A3B (2 GPUs)
```

<details>
<summary>Other build targets (1 GPU, QFN 125B, multi-arch, optional CUDA sidecar)</summary>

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

`v0.2.0` auto-sizes `--kv-resident` to free VRAM first (`1M` of `nvfp4` KV fits 100% in VRAM on `35B TP=2` at `~2.8 GiB/card`). Only enable `--kv-auto` when your target context exceeds available VRAM + DRAM.

<details>
<summary>Single-GPU (35B TP=1), 125B (QFN IQ3_S), and CUDA sidecar commands</summary>

```sh
# Qwen4-35B-A3B on a single 24 GB card (TP=1, pure VRAM up to 256K)
./build/gfx11-35b-tp1 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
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

More recipes (`QFN UD-Q4_K_XL`, `UD-Q5_K_XL`, `UD-Q6_K_XL`, `--kv-cache-dir`, `--kv-disk-budget-gib`, Ostinato `.cal` generation) are in [docs/USAGE.md](docs/USAGE.md).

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

- **4-way Ostinato MoE tiering (`Primary VRAM / CUDA Sidecar / CPU mmap DDR5 / Tier-4 NVMe-to-VRAM P2P`):** Per-rank sequential upload with `release_host()` + `drop_shard_pages()`, `0 B` of GPU-pinned cold-expert RAM, zero-copy read-only `--cpu-moe-mmap` for static cold experts, optional `dlopen` CUDA sidecar (`CuMoePool` with unshadowed makespan placement and `0-ULP` router-rank accumulation), opt-in live Tier-4 `--nvme-moe` NVMe-to-VRAM P2P execution (`0` overhead when OFF), runtime `AVX-512 -> AVX2 -> scalar` CPU-MoE dispatch, and zero-dependency `io_uring` NVMe PLE streaming.
- **Continuous batching & lossless speculation:** `SlotState[B]` multi-request decode with chunked-prefill interleaving (`B == 1` stays on full `DFlash-2 + SAM` with `0%` regression), 0-ULP greedy parity (`cos 1.00000000`), distribution-exact `DICE` rejection sampling, bit-plane `Q8_0` `lm_head` pruning, and `llvm-readelf` zero-new-spill verification.
- **Auto-sized KV, unpaged DRAM & unified NVMe P2P transport:** Auto-sized pure-VRAM `--kv-resident`, unpaged Tier-2 DRAM fast path (`--kv-dram-only`), `HipFileP2pTransport` with automatic `IoUringBounceTransport` fallback for Tier-4 NVMe-to-VRAM P2P MoE spilling, configurable `SessionStore` auto-pruning (`--kv-disk-budget-gib`, `--kv-ttl-days`), and zero-spill `QSA+idx` prefill. *(Reworked `SAM + PfBurst` and high-throughput NVMe KV at long context are planned for `v0.3.0`.)*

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
