<h1 align="center">gfx11-engine</h1>

<p align="center">
  <strong>Run Qwen4-35B-A3B and Qwen3.8-Flash-Next (125B) on AMD RDNA3 GPUs with stock GGUFs.</strong><br>
  Up to 950K context · Lossless speculative decoding · Linux · ROCm/HIP · <code>gfx1100</code> / <code>gfx1101</code> / <code>gfx1102</code> · <code>v0.1.2</code>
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

`gfx11-engine` is a from-scratch ROCm/HIP inference engine for AMD RDNA3 discrete GPUs. It loads stock GGUF shards with no weight repacking, keeps VRAM and system RAM strictly partitioned so 125B MoE models fit inside 64 GB DDR5, and serves an OpenAI-compatible HTTP API.

> Personal project released as-is under MIT. No support SLA; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Performance

Measured on dual RX 7900 XTX (`gfx1100`, 24 GB each), Ryzen 7 7800X3D, and 64 GB DDR5 with DFlash-2 speculative decoding. All tables use Qwen's recommended sampling presets (never greedy-only) and pass fixed-seed lossless `DICE` parity checks (`DIFF=0`); any opt-in or quality-gated approximation must pass the `sym_KLD <= 1e-3` logit gate against the FP32 reference. Summary tables report Combined and Think tok/s; Answer tok/s is recorded in raw logs and omitted here because short `<50`-token answer spans produce timing noise.

<details open>
<summary><strong>4K everyday decode</strong> · median of 9 trials (<code>prose_4k</code> + <code>code_4k</code> + <code>json_4k</code> × 3 seeds)</summary>

| Model | Quant | Topology / KV | Thinking OFF | Thinking ON | Host RAM (`MAXRSS`) |
|---|---|---|---:|---:|---:|
| `Qwen4-35B-A3B` | `UD-Q4_K_XL` | `TP=2` · `nvfp4` | **343.1 tok/s** | **268.0 tok/s** | 3.68 GB |
| `Qwen4-35B-A3B` | `UD-Q4_K_XL` | `TP=1` · `nvfp4` | **256.4 tok/s** | **185.7 tok/s** | 4.84 GB |
| `Qwen4-35B-A3B` | `Q8_0` | `TP=2` · `nvfp4` | **304.1 tok/s** | **255.1 tok/s** | 3.83 GB |
| `Qwen3.8-Flash-Next` (125B) | `IQ3_S` | `TP=2` · `int8` | **175.7 tok/s** | **166.0 tok/s** | 18.19 GB |
| `Qwen3.8-Flash-Next` (125B) | `UD-Q4_K_XL` | `TP=2` · `int8` | **104.4 tok/s** | **110.3 tok/s** | 50.16 GB |

*Thinking ON uses `temp=1.0, top_p=0.95, top_k=20`; Thinking OFF uses `temp=0.7, top_p=0.80, top_k=20` (`presence_penalty=0.0`, as `v0.1.2` CLI has no `--presence-penalty` flag).*

</details>

<details open>
<summary><strong>Long context scaling (16K → 950K)</strong> · cold prompt, zero prefix cache, Thinking ON</summary>

`Qwen4-35B-A3B` rows below use **pure-VRAM KV** (`--kv-resident == --max-context`, seed `101`): on `TP=2`, `950K` of `nvfp4` KV (`2.78 GiB/card`) and `int8` KV (`4.95 GiB/card`) fit 100% in VRAM with `0` host-KV mapping and flat `3.615 GB` `MAXRSS` (`+249%` prefill and `+95%` decode at `950K` vs. artificially capping at `--kv-resident 40960`). `QFN` rows use `--kv-auto --kv-resident 40960`. The full uniform `--kv-auto` Suite C sweep is also preserved in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Model / KV / mode | Context | Prefill | Decode (Combined) | Passkey | Host RAM (`MAXRSS`) |
|---|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) | 64K | 10,695 tok/s | **251.4 tok/s** | 1/1 | 3.61 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) | 128K | 10,367 tok/s | **215.3 tok/s** | 1/1 | 3.62 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) | 256K | 9,073 tok/s | **211.2 tok/s** | 1/1 | 3.62 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) | 512K | 7,771 tok/s | **193.2 tok/s** | 1/1 | 3.62 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=2`, `nvfp4`, pure VRAM) | 950K | 6,177 tok/s | **186.0 tok/s** | 1/1 | 3.62 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=1`, `nvfp4`, pure VRAM) | 128K | 6,319 tok/s | **151.1 tok/s** | 1/1 | 5.27 GB |
| `Qwen4-35B-A3B` `UD-Q4_K_XL` (`TP=1`, `nvfp4`, pure VRAM) | 256K | 6,023 tok/s | **182.9 tok/s** | 1/1 | 6.32 GB |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`, `--kv-auto --kv-resident 40960`) | 16K | 5,900 tok/s | **170.3 tok/s** | 3/3 | 18.19 GB |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`, `--kv-auto --kv-resident 40960`) | 128K | 2,989 tok/s | **93.7 tok/s** | 3/3 | 19.73 GB |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`, `--kv-auto --kv-resident 40960`) | 512K | 1,558 tok/s | **87.3 tok/s** | 1/2 | 25.09 GB |
| `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, `int8`, `--kv-auto --kv-resident 40960`) | 950K | 1,269 tok/s | **69.4 tok/s** | 1/1 | 31.10 GB |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` (`TP=2`, `int8`, `--kv-auto --kv-resident 40960`) | 16K | 5,010 tok/s | **102.9 tok/s** | 3/3 | 50.38 GB |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` (`TP=2`, `int8`, `--kv-auto --kv-resident 40960`) | 128K | 3,005 tok/s | **70.6 tok/s** | 3/3 | 51.89 GB |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL` (`TP=2`, `int8`, `--kv-auto --kv-resident 40960`) | 256K | 2,087 tok/s | **64.1 tok/s** | 2/2 | 53.67 GB |

</details>

<details>
<summary><strong>KV tiering, instant chat switching, and SAM suffix drafting</strong></summary>

- **SAM suffix drafting:** Enabled by default for lossless prompt-suffix matching (`DIFF=0`); file-edit benchmark rows are in [docs/BENCHMARKS.md](docs/BENCHMARKS.md#suite-f--lossless-file-edit-showcase-edit_rewrite_600ltxt-thinking-on).
- **Live NVMe KV overflow (`QFN IQ3_S`, `128K`, forced `--kv-dram-mib 16`):** **86.1 tok/s** combined, `3/3` passkey, `0` duplicate writes, `0` I/O errors. At `34K`, `--kv-auto` ON vs. pure-VRAM OFF is bit-identical (`DIFF=0`, `0` doorbells).
- **Multi-session `SessionStore` restore latency (`4K / 34K / 128K`, `DIFF=0`, `0` disk reads on RAM hits):**
  - `35B`: **15.9 / 67.3 / 241.2 ms** RAM-hot · **35.4 / 97.3 / 486.4 ms** NVMe-cold
  - `QFN IQ3_S`: **28.7 / 164.1 / 513.5 ms** RAM-hot · **62.8 / 193.1 / 1,014.5 ms** NVMe-cold

</details>

<details>
<summary><strong>Decode stage anatomy (<code>rocprofv3</code>, 64-token pure-VRAM capture)</strong></summary>

![Decode stage anatomy (v0.1.2)](docs/assets/stage_anatomy_v012.png)

</details>

[Full benchmark tables, stage profile, and thermal telemetry](docs/BENCHMARKS.md)

## Memory

A key goal of `gfx11-engine` is running 125B MoE models inside 64 GB of consumer DDR5 without shadowing weights in both VRAM and system RAM. Below is a matched 32K-context, `--kv int8` 1-token forward-pass footprint comparison against fresh upstream clones of `Strata-rdna3` (`ad11c0a`) and `Carnelian` (`a224139` / `v2026.12.8`) on the same dual-7900 XTX rig:

| Model / engine | Net host RAM drop | `VmHWM` / `RssAnon` / `RssFile` | VRAM (Card 0 + 1) | Status |
|---|---:|---|---|---|
| `QFN IQ3_S` — **gfx11-engine v0.1.2** (`--kv-auto`) | **17.40 GiB** | 17.95 / 15.11 / 2.94 GiB | 23.67 + 23.70 GiB | **PASS** |
| `QFN IQ3_S` — Strata-rdna3 `ad11c0a` | 47.85 GiB | 48.31 / 47.47 / 3.20 GiB | 23.66 + 23.73 GiB | PASS |
| `QFN IQ3_S` — Carnelian `a224139` | 47.63 GiB | 48.42 / 47.59 / 1.96 GiB | 23.67 + 22.97 GiB | PASS |
| `QFN UD-Q4_K_XL` — **gfx11-engine v0.1.2** (`--kv-auto`) | **48.91 GiB** | 49.75 / 44.88 / 2.93 GiB | 23.71 + 23.73 GiB | **PASS** (50.1 s) |
| `QFN UD-Q4_K_XL` — Strata-rdna3 default arena | 0.63 GiB partial | 3.08 / 0.28 / 1.65 GiB | 0.04 + 5.65 GiB | **TIMEOUT** `rc=124` (300 s) |
| `QFN UD-Q4_K_XL` — Strata-rdna3 `--resident-experts` | 33.39 GiB | 42.13 / 0.79 / 40.75 GiB | 23.70 + 23.74 GiB | PASS (73.9 s) |
| `QFN UD-Q4_K_XL` — Carnelian `a224139` | 39.54 GiB | 42.54 / 4.85 / 5.25 GiB | 23.70 + 23.01 GiB | PASS (62.8 s) |

- On **`QFN IQ3_S`**, `gfx11-engine v0.1.2` uses **30.45 GiB** less host RAM than `Strata-rdna3` and **30.23 GiB** less than `Carnelian`.
- On **`QFN UD-Q4_K_XL`**, `gfx11-engine` loads and passes out of the box in `50.1 s` (whereas `Strata-rdna3`'s default arena load timed out at `300 s` after a `71.73 GiB` reserve failure), but it uses **15.52 GiB more** host RAM than `Strata-rdna3 --resident-experts` and **9.37 GiB more** than `Carnelian` because its `--ostinato` hot-expert pool lives in anonymous RAM rather than file-backed `mmap`. Lowering host RAM usage on `UD-Q4_K_XL` is planned for a future release.
- Competitor throughput (`tok/s`) on identical hardware has not been measured for `v0.1.2` and is marked `[TBD]` in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## Requirements

### Supported models (`v0.1.2`, stock GGUF, no repack)

| Model | Supported quants | Topology | Minimum VRAM / RAM |
|---|---|---|---|
| `Qwen4-35B-A3B` | `UD-Q4_K_XL`, `Q8_0`, `IQ3_S` | `TP=1` (1 card) or `TP=2` (2 cards) | 24 GB VRAM (`TP=1` Q4) or 2× 24 GB (`TP=2`) · 16 GB+ RAM |
| `Qwen3.8-Flash-Next` (125B) | `IQ3_S`, `UD-Q4_K_XL`, `Q2_0` | `TP=2` (2 cards) | 2× 24 GB VRAM · 64 GB DDR5 |

### Hardware & OS checklist

| Component | Requirement |
|---|---|
| OS & ROCm | Linux (tested on Ubuntu 26.04 + ROCm 10.2 / `HIP 7.17`). Other distros build via `ROCM_PATH`. |
| GPU | Discrete AMD RDNA3: `gfx1100`, `gfx1101`, or `gfx1102`. |
| Dual-GPU (`TP=2`) | Working PCIe P2P: `Above 4G Decoding`, `Resizable BAR`, `iommu=pt`, CPU-attached PCIe slots. |
| AM5 iGPU | Disable the `gfx1036` iGPU in BIOS, or hide it with `HIP_VISIBLE_DEVICES` / `--device`. |
| CPU | AVX-512 (Zen 4/5) gives fastest cold-expert offload; non-AVX-512 CPUs run 100%-VRAM models at full speed and use a portable scalar fallback for CPU experts (AVX2 deferred to `v0.2.0+`). |
| NVMe KV tier (optional) | Dedicated non-OS `ext4`/`xfs` directory with `O_DIRECT`; off by default. |

**Not supported in `v0.1.2`:** WSL2, RDNA3 APUs (`gfx1103`, `gfx115x`), RDNA2, RDNA4, CUDA, and non-P2P multi-GPU fallback. Full BIOS/GRUB checklist in [docs/SETUP.md](docs/SETUP.md).

## Quick start

### 1. Clone and build

```sh
git clone https://github.com/LithiumDevourer/gfx11-engine.git && cd gfx11-engine
export ROCM_PATH=/opt/rocm
GX_BUILD_TARGET=gfx11-35b-tp2 ./tools/build_tp2_fast.sh   # Qwen4-35B-A3B (2 GPUs)
```

<details>
<summary>Other build targets (1 GPU, QFN 125B, multi-arch)</summary>

```sh
GX_BUILD_TARGET=gfx11-35b-tp1 ./tools/build_tp2_fast.sh   # Qwen4-35B-A3B (1 GPU)
./tools/build_tp2_fast.sh                                 # Qwen3.8-Flash-Next 125B (default, 2 GPUs)
GX_BUILD_TARGET=all ./tools/build_tp2_fast.sh             # build all three serially
GPU_ARCH=gfx1100,gfx1101,gfx1102 ./tools/build_tp2_fast.sh
```

</details>

### 2. Start the server

`--model` accepts a single `.gguf`, shard 1 of a multi-shard checkpoint (`*-00001-of-0000N.gguf`, auto-discovering up to 8 shards), or a model directory. A unique sibling `*ngram*.gguf` PLE shard is auto-discovered when needed.

```sh
./build/gfx11-35b-tp2 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dflash2 /path/to/models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --mode sdot4 --hc-quant q8 --kv nvfp4 --prefill-chunk 2048 --spec 15 \
  --max-context 131072 --kv-resident 131072 \
  --serve 127.0.0.1:8090
```

On `TP=2`, up to `1M` tokens of `nvfp4` KV fit 100% in VRAM (`~2.8 GiB/card`). Only enable `--kv-auto` when your target context exceeds available VRAM (for example `QFN` long context or `TP=1` ultra-long context).

<details>
<summary>Single-GPU (35B TP=1) and 125B (QFN IQ3_S) launch commands</summary>

```sh
# Qwen4-35B-A3B on a single 24 GB card (TP=1, pure VRAM up to 256K)
./build/gfx11-35b-tp1 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dflash2 /path/to/models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --device 0 --mode sdot4 --hc-quant q8 --kv nvfp4 --prefill-chunk 2048 --spec 15 \
  --max-context 131072 --kv-resident 131072 \
  --serve 127.0.0.1:8090

# Qwen3.8-Flash-Next 125B IQ3_S on 2x 24 GB + 64 GB DDR5 (TP=2, paged KV)
./build/gfx11-qfn-tp2 \
  --model /path/to/models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf \
  --ostinato /path/to/cal/iq3s.cal \
  --dflash2 /path/to/models/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf \
  --mode sdot4 --hc-quant q8 --kv int8 --prefill-chunk 2048 --spec 7 \
  --cpu-moe-cold --qsa-indexer 1 --max-context 983040 --kv-resident 40960 \
  --kv-auto /mnt/nvme_scratch/gfx11-kv \
  --serve 127.0.0.1:8090
```

More recipes (`QFN UD-Q4_K_XL`, `--kv-dram-only`, `--kv-cache-dir`, Ostinato `.cal` generation) are in [docs/USAGE.md](docs/USAGE.md).

</details>

> [!WARNING]
> Keep `--serve` bound to `127.0.0.1`: the HTTP server has no API-key authentication. Point `--kv-auto` / `--kv-cache-dir` only at a dedicated non-OS `ext4`/`xfs` drive (the engine refuses OS disks by design).

### 3. Send a request

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{"messages":[{"role":"user","content":"Explain what a ring buffer is."}],"max_tokens":256}'
```

<details>
<summary><strong>How it works under the hood</strong></summary>

- **Exclusive VRAM / DDR5 partitioning & Ostinato on RDNA3:** Per-rank sequential upload with `release_host()` + `drop_shard_pages()`, `0 B` of GPU-pinned cold-expert RAM, `.cal`-driven cross-layer VRAM/DRAM expert residency, zero-`hipFree` `PfRun` scratch borrowing, and zero-dependency Linux `io_uring` NVMe PLE streaming.
- **Write-back 3-tier KV pager & `SessionStore`:** `--kv-auto` runs zero-tax in VRAM while unspilled, spills to a write-back host DRAM LRU, and overflows to `O_DIRECT` NVMe only when DRAM fills (`--kv-dram-only` disables disk writes). `--kv-cache-dir` adds `GXKV0003` multi-session checkpoints with an optional in-RAM hot LRU.
- **Lossless speculation & RDNA3 kernels:** 0-ULP greedy parity (`cos 1.00000000`), distribution-exact `DICE` rejection sampling, `DFlash-2` + native MTP + `SAM` + `EVICT` + opt-in `TreeWY`, bit-plane `Q8_0` `lm_head` pruning, zero-grid-barrier persistent decode, FP16-codebook `h11p` WMMA prefill, `FlashQLA` GDN, `-march=x86-64-v3` portable builds with isolated AVX-512 symbols, and `llvm-readelf` zero-new-spill verification.

Full technical details: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)

</details>

## How this was built

I did not hand-write the HIP/C++ source code in this repository. My background is on the hardware and systems side, so my role was directing the architecture, scope, and hardware constraints, selecting and distilling research papers and upstream techniques, catching regressions across sessions, and enforcing strict verification gates.

All kernel/engine code, test harnesses, and benchmark runs were authored and executed using AI coding models (including Neon for kernel/systems architecture and DeepSeek V4.1 1017 & 1214 for rig execution, profiling, and tooling) under a strict verification loop: every change had to pass automated parity checks (`0-ULP` greedy / distribution-exact `DICE` sampling), `llvm-readelf` zero-new-spill checks, zero new `gcvm` kernel faults, and independent audit reviews before merging.

---

<p align="center">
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
