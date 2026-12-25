# Architecture

`gfx11-engine` is a from-scratch HIP inference engine for RDNA3 discrete GPUs. `v0.1.2` targets two Qwen4-family architectures — `Qwen3.8-Flash-Next` (QFN, 125B) and `Qwen4-35B-A3B` — through a single compile-time `ModelSpec` contract (`src/common/model_spec.hpp`) that parameterizes kernels, allocators, drafters, and buffers. The repository has one translation unit (`tests/test_tp2_fast.hip`); model and topology (`TP=1` / `TP=2`) are selected at build time.

## Execution model

- **RDNA3-first kernels.** Weight formats are decoded inside kernels rather than repacked on the fly. Decode uses wave32 tiles and persistent kernels with zero grid-arrival barriers; prefill uses FP16-codebook WMMA and `FlashQLA` GDN.
- **Dual-GPU tensor parallelism (`TP=2`).** Layers are split across the two GPUs; per-layer all-reduce exchanges use PCIe P2P with `hipHostMallocMapped` rings and system-scope fences. `TP=1` compiles out all peer paths (`if constexpr (Spec::kTP > 1)`).
- **Hybrid model stack.** Both models mix GDN (linear-attention) layers with QSA sparse-attention layers (every fourth layer, 12 of 48 on QFN / 10 of 40 on `35B`), hyper-connection residual streams, and MoE blocks (top-10 of 512 experts on QFN, top-8 of 256 on `35B`). GDN state, QSA KV, and indexer state are all part of a session checkpoint.
- **Fail-fast startup preflight.** `gx_startup_preflight()` runs before any shard is opened or weights are uploaded: HIP device enumeration, discrete RDNA3 ISA gate (`gfx1100`/`gfx1101`/`gfx1102` only; rejects `gfx1036` iGPUs and APUs), `TP=2` bidirectional `hipDeviceCanAccessPeer` / `hipDeviceEnablePeerAccess`, and a 64 KiB `hipHostMalloc` probe with an `ulimit -l` (`RLIMIT_MEMLOCK`) remediation message. Test hooks `GX_PREFLIGHT_SIM_ARCH`, `GX_PREFLIGHT_SIM_NO_P2P`, `GX_PREFLIGHT_SIM_MEMLOCK`, and `GX_PREFLIGHT_SIM_MEMAVAIL_MIB` exercise the failure paths without special hardware.

## Memory architecture

- **Strictly exclusive VRAM / DDR5 partitioning.** Weights are loaded and uploaded sequentially per rank: rank 0 is packed, its mapped shard pages are dropped (`drop_shard_pages()`), the layer host staging blobs are freed after upload (`release_host()`), and only then is rank 1 loaded. `drop_shard_pages()` also runs every two layers while the expert pool streams through a pinned bounce buffer, so model bytes are not held twice. Cold experts are never pinned in host RAM on the GPU's behalf: `0 B` of GPU-pinned cold-expert RAM is a design invariant. On the benchmark rig this puts `QFN IQ3_S` at `17.40 GiB` net host RAM drop (`18.19 GB` `MAXRSS`) and keeps the `77 GiB` backbone (`+ 27 GiB` NVMe-streamed PLE shard, `103.7 GiB` across 4 shards) `QFN UD-Q4_K_XL` checkpoint inside 64 GB DDR5 at `48.91 GiB` drop (`50.16 GB` `MAXRSS`).
- **Ostinato on RDNA3.** To my knowledge, the first publicly available ROCm / AMD RDNA3 implementation of Ostinato MoE inference. It extends Ostinato beyond its original 2-tier CUDA prototype to AMD ROCm (RDNA3) for standard Qwen4 GGUF models, without requiring custom trellis-quantized checkpoints. A `.cal` profile records per-layer expert hotness and co-activation counts (`CalStats`, magic `ECL1`); `solve_ostinato_pool()` assigns global cross-layer VRAM + host-DRAM residency (`--ostinato`), promotes warm experts after prefill, and supports a balanced 2-way EP2 partition (`--ep-maxcut`). With `--ostinato` and no explicit `--adapt-every`, residency adaptation defaults to static (`0`) so speculative and non-speculative runs share identical placement.
- **Zero-`hipFree` `PfRun` arena.** Prefill scratch allocations stay resident for the process lifetime; between prefills they are exposed to the decode pool through `PfBorrowSeg` segments (the `C=2048` arena, tiles, DMA buffers, Layer-Major windows, and GDN/QSA/PLE scratch; roughly `1.1 GiB+/card` depending on configuration) and reclaimed in `O(1)` time without freeing.
- **Zero-copy stock GGUF virtual row-slice loader.** Stock GGUF shards (llama.cpp/GGML layout) are mapped read-only and sliced virtually: merged layouts (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) are exposed as row-slices of the original tensor, without a repack or duplicate copy.
- **Zero-dependency NVMe PLE streaming.** The per-layer embedding table is filled asynchronously through Linux `io_uring` (`ple_iouring.hpp`, batched `IORING_OP_READ`) rather than blocking prefill.

### 3-tier write-back KV pager (`src/serve/kv_tier3_pager.hpp`)

`v0.1.2` makes the paged KV path write-back: Tier 1 is a VRAM hot ring (pages of 8 tokens, 4 KiB aligned), Tier 2 is a host DRAM LRU (`DramLru`), and Tier 3 is an `O_DIRECT` NVMe backing file per rank (`<dir>/r<rank>/kv_t3_r<rank>.bin`, created with `O_TRUNC` once at init and unlinked on clean shutdown). Three modes are selected on the command line:

| Mode | Flag | Behavior |
|---|---|---|
| Write-back 3-tier | `--kv-auto <dir>` (alias `--kv-nvme-tier <dir>`) | VRAM -> DRAM LRU -> NVMe on DRAM overflow. While DRAM fits, `t3_flushes` and `pwrite_calls` stay `0`. |
| DRAM-only | `--kv-dram-only` | VRAM -> DRAM LRU with `no_evict`; no directory or disk writes. Committed pages are never silently dropped: overflow latches `io_err = ENOMEM (12)` and aborts. |
| Unpaged | neither | Pure 2-tier int8/nvfp4 KV (VRAM + mapped host) or fp16 KV. |

Mechanics:

- **Zero-tax unspilled fast path.** When `pos + T <= --kv-resident` (the default is `min(max_context, 32768)`, recommended `40960` for long contexts) and no page has been spilled, decode binds the page identity directly (`can_use_identity()`), emits no doorbells, and matches the unpaged path. After any spill the identity is broken and the pager stays on the paged path for the rest of the session.
- **Write-back commit and batching.** Committed pages are written to DRAM first; only when `DramLru` or the auto-sized per-card DRAM cap overflows does the pager flush the sorted tail to NVMe in contiguous, deduplicated runs. `kFlushBatchMin = 16` pages (64 KiB) is the minimum NVMe write batch; `d_pad_dirty_batch()` piggybacks contiguous dirty committed pages to reach it. A per-page persisted bitmap guarantees each committed page is written at most once; draft pages are isolated from writeback; resident decode steps write nothing. A sticky error flag latches any disk I/O failure.
- **Chunk-batched deduplicated prefill paging.** `k_kv_pager_pf_batch_plan` + the matched fetch path work a whole prefill chunk at a time: missing pages are deduplicated with `atomicCAS(-1, -2)`, sorted (256-thread bitonic sort in LDS for large batches, Shell-sort in the token probe), and fetched in parallel by both ranks' pager I/O threads.
- **Deterministic victim selection.** `d_pick_victim_slot()` walks a clock ring in four passes — clean/stale pages untouched in the current or previous step, then clean pages, then dirty committed pages — and never evicts pages in the active `[protect_lo, protect_hi]` window. A dirty victim is persisted before its slot is reused.
- **RDNA3 coherence.** Because `__syncthreads()` does not drain per-wave store queues or invalidate per-CU caches, every wave writing evicted KV executes `d_sys_rel_fence()` (`__threadfence_system()` + `s_waitcnt vmcnt/lgkm/vscnt`) before the doorbell release, and every wave reading staged KV executes `d_sys_acq_fence()` (`buffer_gl1_inv`, `buffer_gl0_inv`, `s_gl1_inv`, `s_dcache_inv`) after the acknowledgment is observed.
- **Watchdog.** The device waits for the host pager's acknowledgment under a 10 s `ETIMEDOUT` watchdog (`dev_meta.timeout_us`, default `10,000,000` us, override `GX_KV_T3_TIMEOUT_US`, minimum 10 ms); a timeout latches `io_err = 110` and fails the step rather than reading stale pages.
- **KV formats.** `INT8` is the QFN format. `--kv nvfp4` (`E2M1` data plus `UE4M3` group-of-16 scales, 148 B per 256-dim vector padded to 160 B) is training-native for `Qwen4-35B-A3B` and fits `1M` tokens of KV in about `8 GiB` on two 24 GiB cards; `kAllowNvfp4Kv` compiles it only for `kEmbd <= 2048`, and QFN rejects it (`--kv int8` is the hard floor).
- **Safety guards.** Before creating any directory or file, the pager and the session store resolve the target path to its block device via `/sys/dev/block/<maj>:<min>`, unwrap partitions and single-slave `dm-`/LUKS/LVM devices, and refuse `/`, `/boot`, `/boot/efi`, any partition on those whole disks, and paths containing `..`. Forbidden filesystems are `NTFS`, `NTFS3`, `VFAT`, and `FUSE`; `tmpfs`/`ramfs` and any filesystem that rejects a 4 KiB `O_DIRECT` pwrite are rejected by an `O_TMPFILE | O_DIRECT` preflight. A 4 GiB free-space floor applies (`GX_KV_ALLOW_SMALL_FS=1` lowers it to 1 MiB for tests). Both disk tiers are off by default.

### Multi-session `SessionStore` (`src/serve/kv_nvme_store.hpp`)

- **Format v3 (`GXKV0003`).** Immutable 8-token logical frames sized dynamically by `FrameLayout::make(kv_mode)`, supporting both `--kv int8` and `--kv nvfp4`: QFN `TP=2` int8 `112 KiB/frame`, `35B TP=2` int8 `96 KiB` / nvfp4 `56 KiB`, `35B TP=1` int8 `92 KiB` / nvfp4 `52 KiB`. The header carries the format version, KV mode, frame layout, pack name (`pack_matches()` compares the 31-char NUL-terminated string), and FNV-1a hashes.
- **Storage.** Append-only `kvdat_<lineage_id>.kvdat` lineage files plus atomic `sess_<hash>_<ntok>_<seq>.gxkv` snapshots (`.tmp -> fsync -> rename`). Extending a session appends only new frames. Startup sweeps orphaned `*.tmp` files and unreferenced `.kvdat` files left by a killed process.
- **In-RAM hot LRU and async persistence.** `--kv-ram-cache-gib` / `--kv-ram-cache-mib` pin recent sessions in 4 KiB-aligned RAM frames (default `0` = disk-only; `--kv-cache-dir` may be omitted for an ephemeral RAM-only store). When both are enabled, a background writer thread drains snapshots and delta frames to the disk store, with `flush_sync()` before shutdown or eviction and a latched `disk_io_err` on failure.
- **Paged coexistence.** `--kv-cache-dir` coexists with `--kv-auto`; extracting a paged session resolves pages strictly in order Tier-1 VRAM -> Tier-2 `DramLru` -> Tier-3 NVMe. The store enforces `--kv-cache-slots` (default 8) and a disk cap (`--kv-cache-max-gib`, default 32 GiB, `GX_KV_CACHE_MAX_GIB` fallback) with ancestor-preferring LRU.

## CPU MoE, thread pinning, and portability

- **Portable host build.** Binaries compile with `-march=x86-64-v3`, not `-mavx512*`. AVX-512 kernels in `src/kernels/cpu_moe_avx512.hpp` are isolated in `noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")` functions (17 symbols); helpers are `always_inline` with the same target attribute. An `objdump -d` audit confirms `0` stray EVEX/`zmm` instructions outside those symbols. Dispatch is a runtime `__builtin_cpu_supports` check with a `GX_CPU_MOE_NO_AVX512=1` override that forces the portable scalar path.
- **Physical-core pinning.** `gx::host_phys_core_cpus()` parses `/sys/devices/system/cpu/cpuN/topology/thread_siblings_list` and returns one CPU per physical core, so workers do not land on SMT siblings. `--threads N` overrides the count, `--cpu-moe-threads N` (or `GX_CPU_MOE_THREADS`) overrides CPU-MoE workers, and `GX_CPU_NO_PIN=1` disables affinity.
- **Core-0 isolation is opt-in.** `--cpu-moe-skip-core0` (`GX_CPU_MOE_SKIP_CORE0=1`) reserves physical Core 0 for OS/HIP/session threads. In the `v0.1.2` A/B (108 runs) it regressed median decode by `3.73%` with worse p99, so it is off by default.
- **Dynamic CU counts.** Grid sizes use `gx::rdna3_cu_count()` (queried per device from HIP properties), so `gfx1100`, `gfx1101`, and `gfx1102` do not rely on hardcoded 96-CU assumptions.
- **Cold experts live in plain host RAM.** The cold/overflow expert pool is anonymous CPU RAM (`0 B` GPU-pinned), read only by the CPU-MoE workers; experts move between VRAM and this pool through a pinned bounce buffer and a coherent doorbell ring.

## Kernel discipline

- **Strict register budget.** New kernels must add zero register spills; `tools/readelf_desc.py` reads the AMDHSA descriptors (`vgpr`, `sgpr`, `lds`, `spill`, `priv`, `maxwg`, `agpr`) from the built binary. The release baseline is `SPILL_SUM == 82` per binary.
- **Zero grid-arrival barriers in live decode.** Decode kernels are persistent and barrier-free.
- **Prefill.** `h11p` quant-specialized `128×128×64` FP16-codebook WMMA MoE; grouped dense WMMA; paired QSA WMMA; `FlashQLA` GDN; RAII `PfPinDmaPipe` for double-buffered prefill DMA.
- **Decode.** Wave32 tiles; `T=1` non-temporal hints; parallel dual-GPU HIP graphs; fused hyper-connection, GDN, router, and MoE steps; `0.11 ms` fused 2–3-launch rollback.
- **No broken `gfx1100` PMCs.** `SQ_WAIT_INST_*` and `GL2C_HIT` performance counters are not trusted on RDNA3; profiling uses `rocprofv3 --kernel-trace`, HIP events, and `rocm-smi` clocks/PPT.

## Lossless decoding and sampling stack

- **Greedy:** 0-ULP parity against the FP32 reference (`cos 1.00000000`).
- **DICE:** 23-bit synchronized-PRNG rejection sampling, mathematically distribution-exact for non-greedy decoding.
- **Drafters:** `DFlash-2` block-diffusion drafts (up to `K=15` / `T=16` on `35B`) and fused native MTP, with a trimmed lossless draft vocabulary.
- **Verification:** `SAM` suffix automaton drafts prompt suffixes and is enabled by default (`GX_SPEC_SAM=0` / `GX_DF2_SAM=0` disable); `EVICT` bounds the verification budget by token probability mass using a sunk `draft_ms` renewal-reward (`GX_SAM_EVICT`, `GX_EVICT_MED` toggles); rollback takes `0.11 ms` over 2–3 launches (`GX_D3_RB=0` restores the legacy path); opt-in `TreeWY` (`--treewy`) verifies a comb tree.
- **Output head:** 2-stage bit-plane `Q8_0` `lm_head` pruning uses exact `[lower, upper]` logit bounds, so it is provably lossless (enabled for Q8_0 heads when no serve/selftest path disables it; `GX_BP4_LMHEAD=0` disables it).
- **Correctness gates:** compile-time `static_assert` geometry guards, per-kernel parity checks, and self-tests: `--tok-selftest`, `--serve-selftest`, `--kv-nvme-selftest`, `--kv-guard-selftest`, `--cpu-moe-selftest`, `--iq-kquant-selftest`.

## Serving

The OpenAI-compatible HTTP server (`src/serve/http_server.hpp`) exposes `/health` (and `/v1/health`), `/v1/models`, `/v1/chat/completions`, and `/v1/completions`, with SSE streaming (`reasoning_content` and `content` as separate deltas), tool-call parsing, and CORS `OPTIONS`. It binds `127.0.0.1:8090` by default and implements no API-key authentication; the `authorization` header is not checked. **`Tail-Replay`** keeps exact FP32 GDN prefix checkpoints in RAM (default stride 8192, `GX_SERVE_TAIL_STRIDE`, up to 8 slots) so prefix reuse restores the recurrent state and replays only the unmatched tail. `/health` reports `kv_cache` and `kv_tier3` counters (see [USAGE.md](USAGE.md#openai-compatible-http-server)).

## Source layout

```text
src/common/     model specs (ModelSpec), quant blocks, topology, host-pinning helpers
src/core/       owned dispatch helpers (GX_KACQ_ENABLE builds)
src/kernels/    decode, GEMV/WMMA, MoE, GDN/QSA state, rollback, TreeWY, CPU AVX-512 MoE
src/prefill/    chunked WMMA prefill, h11p MoE, FlashQLA GDN, PLE io_uring reader
src/mtp/        MTP / DFlash-2 drafters, DICE PRNG, SAM drafting
src/serve/      OpenAI HTTP server, tokenizer, sampler, KV pager, session store
src/loader/     zero-copy GGUF loader, Ostinato planner
tests/          engine binary source (tests/test_tp2_fast.hip), unit gates, probes
tools/          build, commit gate, descriptor reader, tokenizer helper
docs/           setup, usage, architecture, benchmarks
```

## Known dead ends (do not reintroduce without new evidence)

- `GX_PF_AR_HOST=1` host-mapped prefill all-reduce: `+1,348 ms` regression on QFN 34K (code removed in `731a48f`).
- Wall-clock prefill Window-0 heuristics (`probe_ms < 28.0`): caused 1-ULP AR/HC shifts and non-deterministic flips; Window 0 is now the deterministic `min(n, lm_W)`.
- Dynamic on-the-fly `W4A4` repacking of stock GGUFs, symmetric BF16 prefill all-reduce (`GX_PF_AR_SYM`), `--hc-quant q4`, `p2pUncached` all-reduce, own-VRAM peer-BAR reads, GDN `qkv+conv` fusion, `PfBurst v1`/`v2` (archived, not committed), and SMT sibling oversubscription on CPU-MoE.
- `--cpu-moe-skip-core0` as a default: measured `-3.73%` median decode in the `v0.1.2` A/B.
