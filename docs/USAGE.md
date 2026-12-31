# Usage

Binaries are built per target: `build/gfx11-qfn-tp2` and `build/gfx11-qfn-tp1` for QFN (`TP=2` / `TP=1`), `build/gfx11-35b-tp2` and `build/gfx11-35b-tp1` for `Qwen4-35B-A3B`. Each has a `build/test_*` compatibility symlink. Examples below assume the matching binary. Run `--help` for the current list of flags.

## Model selection

Pass the checkpoint with `--model <path>`. Three forms are accepted:

- a single `.gguf` file;
- the first shard of a multi-shard GGUF (`*-00001-of-0000N.gguf`), in which case shards `1..N` are auto-discovered (up to 8 shards);
- a model directory containing exactly one main GGUF (or one `*-00001-of-*.gguf`).

```sh
./build/gfx11-35b-tp2 --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf ...
./build/gfx11-qfn-tp2 --model /path/to/models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf ...
```

If the per-layer embedding (PLE) table is not in the main shard, pass the PLE/n-gram GGUF with `--ngram <path>`. When `--ngram` is omitted and no PLE table was found, the engine looks for a unique sibling file whose name contains `ngram` and ends in `.gguf`. `--dflash2 <path>` attaches a DFlash-2 drafter (`.gguf`, or `.safetensors` with a sibling `config.json`); `--mtp <dir>` attaches an MTP draft pack (legacy local layout).

**Legacy flags.** `GX_MODEL_S1` / `GX_MODEL_S2` (explicit two-shard env override) still works, while `--pack <name>` is disabled in public builds (exits `2` and prompts for `--model <path-to-gguf>`). Always pass `--model` on new setups.

## Common CLI flags

### Model, device, and threads

| Flag | Meaning |
|---|---|
| `--model <path>` | GGUF file, shard-1 file, or model directory (see above). |
| `--ngram <path>` | Explicit PLE/n-gram GGUF shard. |
| `--mmproj <path>` | Vision projector / ViT GGUF checkpoint (`--mmproj-selftest` verifies parity). |
| `--vision-residency <auto|vram|dram>` | Vision encoder residency (`auto`/`dram`: on-demand DRAM→VRAM staging with `0 B` persistent ViT VRAM; `vram`: static VRAM). |
| `--dflash2 <path>` | DFlash-2 speculative drafter checkpoint (`.gguf` or `.safetensors`). |
| `--mtp <dir>` | MTP draft pack directory. |
| `--device <id[,id2]>` | HIP device index for `TP=1`, or a comma-separated pair for `TP=2` (honors `HIP_VISIBLE_DEVICES`). |
| `--threads <N>` | Host CPU thread count override (default: one per physical core). |
| `--ostinato <path>` | Ostinato `.cal` calibrated expert residency profile. |
| `--spec <K>` | Speculative draft depth, `0` disables. Maximum is `7` on QFN (`K <= 7`) and `15` on `35B` (`K <= 15`). |

### KV cache and memory

| Flag | Meaning |
|---|---|
| `--kv <fp16|int8|nvfp4>` | KV cache format. `int8` is required on QFN; `nvfp4` is training-native for `Qwen4-35B-A3B` and rejected on QFN. |
| `--max-context <N>` | Maximum context length (default: `tp2::kMaxPos` = `16896` cells for the non-paged decode layout; when a pager is enabled, `P.kv_max` is at least `max(N, --kv-resident)`). |
| `--kv-resident <N>` | VRAM-resident KV tokens. In `v0.6.0`, auto-sized to free VRAM first (respecting `--max-batch` and a `384 MiB/card` expert-floor guard on cold-MoE packs). Pass an explicit value to override. |
| `--kv-auto <dir>` | Unified KV v2 pager under `DIR`: VRAM hot ring → host DRAM → `HipFile` P2P / `io_uring` `O_DIRECT` NVMe (`DIR/r<rank>/kv_t3_r<rank>.bin`). Off by default. `--kv-nvme-tier` is an alias. |
| `--kv-dram-only` | Unpaged Tier-2 host DRAM KV spill; no directory, no disk writes. Mutually exclusive with `--kv-auto` / `--kv-nvme-tier`; requires `--kv int8` or `nvfp4`. Overflow aborts with `ENOMEM` rather than dropping pages. |
| `--kv-dram-mib <M>` | Per-card Tier-2 DRAM LRU capacity in MiB when using `--kv-auto`. When omitted, auto-sized from `MemAvailable`. Must be `> 0`. |
| `--kv-cache-dir <dir>` | Persistent multi-session `SessionStore` directory (coexists with `--kv-auto`). Off by default. |
| `--kv-cache-slots <N>` | Maximum sessions kept in the store (default `8`). |
| `--kv-cache-max-gib <N>` | Disk cap for the session store in GiB (default `32`; `GX_KV_CACHE_MAX_GIB` env fallback). |
| `--kv-disk-budget-gib <N>` | Lazy NVMe KV auto-pruning disk budget in GiB (default `128`). |
| `--kv-ttl-days <N>` | Lazy NVMe KV auto-pruning inactivity TTL in days (default `30`). |
| `--kv-ram-cache-gib <G>` | In-RAM hot session LRU budget in GiB (`0` = disk-only; fractional values accepted). |
| `--kv-ram-cache-mib <M>` | In-RAM hot session LRU budget in MiB (`0` = disk-only). |
| `--expert-reserve <MIB>` | MiB left free for dense layers and scratch (default `640` when not overridden). |
| `--cpu-moe-cold` | Offload cold/overflow experts to CPU (`AVX-512` → `AVX2` → scalar). |
| `--cpu-moe-mmap` / `--no-cpu-moe-mmap` | Zero-copy read-only `mmap` for static cold experts (default ON with `--cpu-moe-cold`; `GX_CPU_MOE_MMAP=0` disables). |
| `--cuda-moe` | Opt-in NVIDIA CUDA static expert sidecar (loads `build/libgx_cuda_moe.so` via `dlopen`; mutually exclusive with `--hip-moe`). |
| `--hip-moe` | Opt-in non-P2P AMD HIP static expert sidecar (loads `build/libgx_hip_moe.so` via `dlopen`; mutually exclusive with `--cuda-moe`). |
| `--hip-moe-device <N>` | HIP device index for `--hip-moe` (default `-1`: auto-selects first HIP GPU unused by primary ranks; rejects collisions with primary ranks). |
| `--hip-moe-gib <F>` | Optional VRAM budget cap in GiB for `--hip-moe`. |
| `--nvme-moe <dir>` | Opt-in live Tier-4 NVMe-to-VRAM `HipFile` P2P cold MoE expert streaming (FNV-1a cached `.gxnvme` store under `DIR`; automatic `io_uring` fallback; `0` overhead when OFF). |
| `--nvme-moe-ddr5-gib <G>` | Explicit DDR5 cold-expert budget cap in GiB when using `--nvme-moe` (forces overflow experts into Tier-4 NVMe). |
| `--nvme-moe-rebuild` | Force rebuild of the cached `.gxnvme` Tier-4 expert store. |
| `--cpu-moe-threads <N>` | CPU-MoE worker count override. |
| `--cpu-moe-skip-core0` | Reserve physical Core 0 for OS/HIP/session threads (`GX_CPU_MOE_SKIP_CORE0=1`). Opt-in, off by default. |
| `--prefill-chunk <N>` | Chunk width for the chunked WMMA prefill path (values `< 32` keep the T<=8 sequential prefill). |

### Execution and diagnostics

| Flag | Meaning |
|---|---|
| `--mode sdot4` | I8SoA dense/shared projection path (weight-lossless repack). Forced automatically when `--spec > 0`. |
| `--hc-quant q8` | Hyper-connection quantization (`q8` = Q8_0 SoA; `q4` exists but is rejected by the KLD gate). |
| `--adapt-every <N>` | Expert-residency adaptation interval; `0` disables dynamic swaps. When `--ostinato` is set and `--adapt-every` is not given, defaults to `0` (static residency). |
| `--adapt-swaps <N>` | Expert exchanges per adapt step, per GPU (default `16`). |
| `--qsa-indexer <0|1>` | Enable or disable the QSA block-indexer attention path. |
| `--kv-dc-box` | Opt-in calibration-free Dual-Channel Exact Bounding-Box KV indexer (`GX_KV_DC_BOX=1`, default OFF). Use with `--qsa-indexer 0 --kv-auto <dir>` for sparse Tier-3 NVMe KV paging on models without a native trained `QSAIndexer`. |
| `--mtp-selftest` | MTP parity self-test. |
| `--mtp-parity <N>` | Greedy vs. speculative parity over `--eval-file` (requires `--eval-file`). |
| `--temp F`, `--top-k N`, `--top-p F`, `--min-p F`, `--seed N` | Sampling controls. There is no `--presence-penalty` CLI flag in `v0.6.0`. |
| `--draft-vocab <path>` | Trimmed lossless draft-vocabulary file for speculative decoding. |
| `--treewy` | Enable the opt-in TreeWY comb-tree verifier. |
| `--ddtree` | Opt-in fork-calibrated `DFlash-2 + DDTree` speculative tree verification inside a single static `TreeWY` HIP graph (`--ddtree-selftest` verifies parity). |
| `--prefix-cache-nvme <path>` | Opt-in Tier-3 NVMe backing file for the hybrid GDN/QSA radix prefix cache (must reside on a non-OS disk). |
| `--burst`, `--burst-exact` | Enable opt-in `PfBurst` `T=64–128` lossless Wave32 WMMA file-edit verification (`GX_BURST_EXACT=1`; default OFF, `--no-burst` disables). |
| `--max-batch <N>` | Continuous batching slot count for `--serve` (up to `B=32` with CoW paged KV + hybrid GDN/QSA radix prefix cache and Sarathi `tau=256` chunked-prefill interleaving). |
| `--cal-text FILE --cal-tokens N --cal-experts OUT.cal` | Capture expert-hotness calibration from a text corpus and write an Ostinato `.cal` profile. `--cal-tokens` defaults to `4096`. |
| `--cal-load CAL` | Load a `.cal` profile for planning without changing residency. |
| `--ep-maxcut` | Solve the balanced 2-way EP2 partition from the loaded calibration. Requires `--ostinato` or `--cal-load`. |
| `--ep-balance-eval <text>` | Run the EP2 balance evaluation over a text file. |
| `--serve [HOST:]PORT` | Start the OpenAI-compatible HTTP server (default `127.0.0.1:8090` when the port is omitted). |
| `--kv-guard-selftest` | Standalone whole-disk OS-drive / filesystem guard tests; no weights needed. `--kv-guard-selftest-allow <dir>` supplies a live acceptance directory. |
| `--kv-nvme-selftest` | Multi-session RAM/NVMe checkpoint parity, switch-latency, and auto-pruning self-test. |
| `--nvme-p2p-selftest <dir>` | Unified `INvmeTransport` 12/12 self-test (`HipFile` P2P + `io_uring` + 256 MiB CRC32). |
| `--batch-selftest` | Continuous batching `B=4` mixed-`DICE` `DIFF=0` and slot-reuse self-test. |
| `--cuda-moe-selftest` | CUDA static expert sidecar parity self-test (requires `--cuda-moe` + `build/libgx_cuda_moe.so`). |
| `--hip-moe-selftest` | Non-P2P AMD HIP static expert sidecar parity self-test (requires `build/libgx_hip_moe.so`). |
| `--cpu-moe-selftest` | Cold-expert CPU dot unit gate (`AVX-512`, `AVX2` with `GX_CPU_MOE_FORCE_AVX2=1`, or scalar with `GX_CPU_MOE_NO_AVX512=1 GX_CPU_MOE_NO_AVX2=1`). |
| `--iq-kquant-selftest` | GPU native quant unit gate. |
| `--serve-selftest` | HTTP server and Tail-Replay prefix-reuse self-test. |
| `--tok-selftest` | Tokenizer self-test (needs only `--model` metadata). |
| `--eval-file FILE --eval-out FILE --eval-gen N` | Evaluation harness: `<tag>|<ids>` input lines, `<tag>|<generated ids>` output lines. |
| `--help`, `-h` | Print usage and the compile-time `TP` / layer / `kMaxT` values. |

Environment overrides useful for testing: `GX_CPU_MOE_FORCE_AVX2=1` forces the AVX2 CPU-MoE path; `GX_CPU_MOE_NO_AVX512=1 GX_CPU_MOE_NO_AVX2=1` forces the portable scalar path; `GX_CPU_MOE_MMAP=0` disables zero-copy cold-expert `mmap`; `GX_CUDA_MOE_OVF_AWARE=1` prioritizes DDR5-only experts ahead of CUDA-resident experts during overflow promotion; `GX_NVME_MOE_FORCE_URING=1` forces Branch A `io_uring` bounce instead of `HipFile` P2P for `--nvme-moe`; `GX_PF_PIN_TILE_MIB` tunes tiled `PfPinDmaPipe` pinned DMA slots (default `128 MiB/slot`); `GX_KV_LAZY_OPEN=1` (default ON) enables lazy cold-session open for spilled NVMe sessions; `GX_CPU_MOE_CORES` sets explicit CPU affinity; `GX_CPU_NO_PIN=1` disables pinning; `GX_KV_T3_TIMEOUT_US` changes the pager watchdog (default 10 s, minimum 10 ms); `GX_KV_ALLOW_SMALL_FS=1` lowers the 4 GiB KV free-space floor to 1 MiB for tests; `GX_BP4_LMHEAD=0` disables bit-plane `lm_head` pruning; `GX_SPEC_SAM=0` / `GX_DF2_SAM=0` disable SAM drafting; `GX_PREFLIGHT_SIM_*` simulate preflight failures.

### Speculative decoding flags

`--spec K` sets the draft window. On `35B` the DFlash-2 drafter supports `K=15` (`T=16`); on QFN the limit is `K=7` (`T=8`, `kMaxT=8`). `--spec-min-p P` sets the per-token probability floor for drafting (default `0.5`). SAM drafting is on by default; `EVICT` gates SAM matches and tree extensions through its cost model (`GX_SAM_EVICT`, `GX_EVICT_MED` toggles). TreeWY is opt-in via `--treewy`. Lossless verification uses fixed-seed `DICE`; compare `--spec K` against `--spec 0` with identical sampling flags for a parity check.

## Launch recipes

All `TP=2` examples assume a working PCIe P2P setup (see [SETUP.md](SETUP.md#bios-and-kernel-checklist-for-tp2)). Pick the KV directory carefully: `--kv-auto` and `--kv-cache-dir` require a dedicated non-OS `ext4`/`xfs` directory.

### `Qwen4-35B-A3B` `TP=2` (`UD-Q4_K_XL`, `--kv nvfp4`, pure VRAM)

```sh
./build/gfx11-35b-tp2 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dflash2 /path/to/models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --mode sdot4 --hc-quant q8 --kv nvfp4 --prefill-chunk 2048 --spec 15 \
  --adapt-every 0 --cpu-moe-cold --qsa-indexer 1 \
  --max-context 131072 --kv-resident 131072 \
  --serve 127.0.0.1:8090
```

On `TP=2`, `950K`–`1M` of `nvfp4` KV (`~2.8 GiB/card`) and `int8` KV (`~4.95 GiB/card`) fit 100% in VRAM, so leave `--kv-auto` off and set `--kv-resident` equal to `--max-context`. **Only enable `--kv-auto` when your target context exceeds available VRAM** (for example `QFN` long context or `TP=1` ultra-long context). For `--kv int8` use the same command with `--kv int8`. For `Q8_0`, point `--model` at the `Q8_0` shard-1 file (and use `--kv int8` or `--kv nvfp4`).

### `Qwen4-35B-A3B` `TP=1` (`UD-Q4_K_XL`, one card)

```sh
./build/gfx11-35b-tp1 \
  --model /path/to/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
  --dflash2 /path/to/models/Qwen4-35B-A3B-Dflash2/model.safetensors \
  --device 0 --threads 8 --mode sdot4 --hc-quant q8 --kv nvfp4 --prefill-chunk 2048 --spec 15 \
  --adapt-every 0 --cpu-moe-cold --qsa-indexer 1 \
  --max-context 131072 --kv-resident 131072 \
  --serve 127.0.0.1:8090
```

`--device 0` selects the card explicitly; `GX_TP1_DEV` is the legacy equivalent. Pure-VRAM `nvfp4` KV fits `128K` (`832.5 MiB`) and `256K` (`1,572.5 MiB`) on a single 24 GB card; only add `--kv-auto /mnt/nvme_scratch/gfx11-kv --kv-resident 40960` if your context exceeds single-card VRAM. Check that only one card shows GPU activity; the binary never allocates on the other device.

### `Qwen3.8-Flash-Next` `IQ3_S` (`TP=2`, int8 KV, Ostinato)

```sh
./build/gfx11-qfn-tp2 \
  --model /path/to/models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf \
  --ostinato /path/to/cal/iq3s.cal \
  --dflash2 /path/to/models/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf \
  --mode sdot4 --hc-quant q8 --kv int8 --prefill-chunk 2048 --spec 7 \
  --cpu-moe-cold --qsa-indexer 1 \
  --max-context 983040 --kv-resident 40960 \
  --kv-auto /mnt/nvme_scratch/gfx11-kv \
  --serve 127.0.0.1:8090
```

### `Qwen3.8-Flash-Next` `UD-Q4_K_XL` (`TP=2`, int8 KV, Ostinato, optional CUDA sidecar)

```sh
./build/gfx11-qfn-tp2 \
  --model /path/to/models/Qwen3.8-Flash-Next-UD-Q4_K_XL-00001-of-00004.gguf \
  --ostinato /path/to/cal/qfn_udq4kxl.cal \
  --dflash2 /path/to/models/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf \
  --mode sdot4 --hc-quant q8 --kv int8 --prefill-chunk 2048 --spec 7 \
  --cpu-moe-cold --qsa-indexer 1 --max-context 262144 \
  --kv-auto /mnt/nvme_scratch/gfx11-kv \
  --serve 127.0.0.1:8090
# Add --cuda-moe (with build/libgx_cuda_moe.so built) to offload cold experts to a secondary NVIDIA GPU
# For heavy quants exceeding DDR5 (e.g., UD-Q6_K_XL without a sidecar), add --nvme-moe /mnt/nvme_scratch/gfx11-t4
```

`UD-Q4_K_XL` is a 4-shard checkpoint (`UD-Q5_K_XL` and `UD-Q6_K_XL` are 6-shard checkpoints); `--model` with shard 1 auto-discovers all shards up to 8. `--kv nvfp4` is rejected on QFN. With `--cpu-moe-mmap` (default ON), static cold experts read directly from mapped GGUF shards without copying into anonymous RAM (`UD-Q5_K_XL` fits 100% in VRAM + 64 GB DDR5; `UD-Q6_K_XL` runs either via warm `mmap`, `--cuda-moe`, or `--nvme-moe /mnt/nvme_scratch/gfx11-t4` for live Tier-4 NVMe P2P spilling). For DRAM-only live KV (no SSD scratch), replace `--kv-auto DIR` with `--kv-dram-only`. For models or runs without a native `QSAIndexer`, add `--qsa-indexer 0 --kv-dc-box` alongside `--kv-auto DIR` to enable opt-in sparse bounding-box KV paging. For continuous batching (`--max-batch 8`), use a pure-VRAM / unpaged context budget (e.g., `--max-context 16384` on `IQ3_S` or `8192` on `UD-Q4_K_XL` without `--kv-auto`).

### Ostinato calibration

Calibrate on a corpus that is separate from the evaluation prompts, then reuse the profile:

```sh
./build/gfx11-qfn-tp2 --model /path/to/models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf \
  --cal-text /path/to/calibration.txt --cal-tokens 4096 \
  --cal-experts /path/to/cal/iq3s.cal

./build/gfx11-qfn-tp2 --model /path/to/models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf \
  --ostinato /path/to/cal/iq3s.cal --serve 127.0.0.1:8090
```

`--ep-maxcut` requires `--ostinato <cal>` or `--cal-load <cal>`. Do not reuse benchmark prompts as the calibration corpus.

## OpenAI-compatible HTTP server

`--serve [HOST:]PORT` exposes:

| Method | Path | Notes |
|---|---|---|
| GET | `/health`, `/v1/health` | Engine state and KV pager / session-store counters. |
| GET | `/v1/models` | One model entry (`id` = model/pack name, `owned_by: "gfx11-engine"`, `context_length`). |
| POST | `/v1/chat/completions` | Chat completions; supports `stream`, tool calls, and reasoning content. |
| POST | `/v1/completions` | Text completions; supports `stream`. |

The server binds `127.0.0.1:8090` by default and does not implement API-key authentication; the `authorization` header is not checked. Do not expose it to untrusted networks. CORS is open (`Access-Control-Allow-Origin: *`) and `OPTIONS` requests are answered.

Request fields: `messages` (chat) or `prompt` (completions, string or array of strings), `max_tokens` / `max_completion_tokens` (1..32768; default 128), `temperature`, `top_p`, `top_k`, `min_p`, `presence_penalty`, `frequency_penalty`, `repetition_penalty`, `seed`, `stop` (string or array), `stream`, `tools`, `tool_choice`, and `chat_template_kwargs.enable_thinking` (or top-level `enable_thinking`). The `model` field is echoed from the model/pack name. A request whose prompt plus `max_tokens` exceeds the KV capacity returns HTTP 400 with `prompt+max_tokens exceeds the KV capacity (raise --max-context)`.

Non-streaming chat:

```sh
curl http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "model": "Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf",
    "messages": [{"role": "user", "content": "Write a Python ring buffer."}],
    "max_tokens": 512,
    "temperature": 1.0,
    "top_p": 0.95,
    "top_k": 20,
    "stream": false
  }'
```

Streaming (SSE). Thinking tokens and answer tokens are emitted as separate fields (`reasoning_content` then `content`):

```sh
curl -N http://127.0.0.1:8090/v1/chat/completions \
  -H 'content-type: application/json' \
  -d '{
    "messages": [{"role": "user", "content": "Count to ten."}],
    "max_tokens": 128,
    "temperature": 0.7,
    "top_p": 0.80,
    "top_k": 20,
    "presence_penalty": 0.0,
    "stream": true
  }'
```

Responses include:

- `usage`: `prompt_tokens`, `completion_tokens`, `total_tokens`, `prompt_tokens_cached`;
- `timings`: `prefill_ms`, `decode_ms`, `tok_per_s`, and (when speculation ran) `spec_acc_per_win`;
- `choices[].finish_reason`: `stop`, `length`, or `tool_calls`;
- for chat: `message.content` (or `reasoning_content` when thinking is enabled), plus `message.tool_calls` when tools are used.

### `/health` fields

`GET /health` (or `/v1/health`) returns a JSON object with:

| Field | Meaning |
|---|---|
| `status`, `pack`, `kv_mode`, `max_context`, `qsa_indexer`, `mtp`, `spec` | Basic engine state. |
| `prefix_cache` | `live`, `reused` prompt-token counters. |
| `prefill` | `wmma chunked (C=...)` when chunked WMMA prefill is active, otherwise `batched T<=8 (bit-exact)`. |
| `tail_replay` | `slots`, `max_slots`, `stride`, `captures`, `hits`, `tokens_saved` for the Tail-Replay prefix cache. |
| `kv_cache` | Session store state: `enabled`, `dir`, `sessions`, `saves`, `loads`, `hits`, `switches`, `ram_cache_enabled`, `ram_budget_bytes`, `ram_used_bytes`, `ram_hits`, `disk_hits`, `disk_reads`, `ram_evictions`, `async_pending`, `async_flushed`, `io_err`, `direct_io`, `kvdat_bytes_written`, `meta_bytes_written`, `disk_bytes`, `pages_reused`, `pages_written`, `last_save_ms`, `last_load_ms`, `last_load_source` (`ram` or `disk`), plus lazy auto-pruning fields `disk_budget_bytes`, `ttl_days`, `pruned_sessions`, `pruned_bytes`. |
| `kv_tier3` | Live KV pager counters: `enabled`, `dram_only`, `t2_dram_hits`, `t3_nvme_reads`, `flushes` (alias of `t3_flushes`), `t3_flushes`, `t2_dram_flushes`, `t3_flushes_nvme`, `pwrite_calls`, `pwrite_bytes`, `dup_writes`, `io_err`. |
| `batch` | Continuous batching telemetry (when `--max-batch > 1`): `active_slots`, `total_t1_steps`, `total_batch_steps`, `total_prefill_chunks`, `total_cancelled`. |

All counters are summed across ranks for the pager; `io_err` is non-zero if any rank latched an error.

Quick check:

```sh
curl -s http://127.0.0.1:8090/health | python3 -m json.tool
```

## NVMe KV safety

The pager's NVMe tier (`--kv-auto` / `--kv-nvme-tier`) and the session store (`--kv-cache-dir`) are opt-in and off by default. Both support `--kv int8` and `--kv nvfp4` (`GXKV0003` v3), and they can be enabled together; the pager stores live KV pages and the store saves multi-session checkpoints. The `--kv-ram-cache-*` options only apply to the session store.

Guards applied before any directory or file is created:

- **Whole-disk OS-drive refusal.** The target path resolves to its block device via `/sys/dev/block/<maj>:<min>`; partitions are unwrapped to their whole disk, and a single-slave `dm-`/LUKS/LVM device is unwrapped to its backing disk. The engine refuses `/`, `/boot`, `/boot/efi`, any partition on those whole disks, and any path containing a `..` segment.
- **Filesystem policy.** `NTFS`, `NTFS3`, `VFAT`, `FUSE`, and `tmpfs`/`ramfs` are rejected. An `O_TMPFILE | O_DIRECT` probe verifies that a 4 KiB `O_DIRECT` write works; filesystems that reject it are refused.
- **Free-space floor.** At least 4 GiB free is required (`GX_KV_ALLOW_SMALL_FS=1` lowers this to 1 MiB for tests). The session store enforces `--kv-cache-slots` and its disk cap (`--kv-cache-max-gib`, default 32 GiB) with LRU eviction.
- **No bypasses.** The guards are the intended behavior. Do not point either tier at a network mount, another user's directory, or the OS disk.

Operational rules:

- Use a dedicated non-OS NVMe directory on `ext4`/`xfs`, e.g. `/mnt/nvme_scratch/gfx11-kv`. Create it ahead of time or let the engine create it after the guards pass.
- Never run two engine instances against the same KV directory.
- `--kv-auto` opens `DIR/r0/kv_t3_r0.bin` and `DIR/r1/kv_t3_r1.bin` with `O_TRUNC` once at startup and unlinks them on clean shutdown; the files are rewound on start. A crashed process can leave the scratch files behind; they are overwritten on the next start.
- The session store writes append-only `kvdat_<lineage_id>.kvdat` files and atomic `sess_<hash>_<ntok>_<seq>.gxkv` snapshots (`.tmp -> fsync -> rename`). On startup it removes orphaned `*.tmp` files and unreferenced `.kvdat` files left by a killed process.
- For a first soak, start with a small `--kv-dram-mib` (or `--kv-dram-only`) and watch `/health` `kv_tier3.io_err`, `kv_tier3.dup_writes`, and `kv_tier3.pwrite_calls` in addition to `kv_cache.io_err`.

Safe example:

```sh
# /mnt/nvme_scratch is a dedicated directory on a non-OS ext4/xfs NVMe
mkdir -p /mnt/nvme_scratch/gfx11-kv
./build/gfx11-qfn-tp2 --model /path/to/models/Qwen3.8-Flash-Next-IQ3_S-00001-of-00002.gguf \
  --mode sdot4 --hc-quant q8 --kv int8 --qsa-indexer 1 --cpu-moe-cold \
  --max-context 262144 --kv-resident 40960 \
  --kv-auto /mnt/nvme_scratch/gfx11-kv --kv-dram-mib 4096 \
  --kv-cache-dir /mnt/nvme_scratch/gfx11-kv/sessions --kv-cache-slots 16 --kv-ram-cache-gib 4 \
  --serve 127.0.0.1:8090
```

Verify the write volume while running:

```sh
cat /proc/$(pgrep -f 'gfx11-qfn-tp2' | head -n1)/io
ls -lh /mnt/nvme_scratch/gfx11-kv/r*
curl -s http://127.0.0.1:8090/health | python3 -m json.tool | grep -A20 kv_tier3
```

Run `./build/gfx11-qfn-tp2 --kv-guard-selftest` to exercise the guard policy on the local machine without loading weights.
