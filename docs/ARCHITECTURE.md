# Architecture

`gfx11-engine` is a from-scratch HIP inference engine for RDNA3 discrete GPUs. `v0.6.0` targets `Qwen3.8-Flash-Next` (`QFN`, 125B, `TP=1` & `TP=2`) and `Qwen4-35B-A3B` (including Unsloth Dynamic 3.5, `TP=1` & `TP=2`) through a compile-time `ModelSpec` contract (`src/common/model_spec.hpp`), with multi-TU split compilation (`GX_BUILD_SPLIT=1`, `tools/audit_tu_split.py`), lossless `mmproj` vision (`src/vision/`), Wave32 `iu8` WMMA verification, `DFlash-2 + DDTree`, `B=32` CoW paged continuous batching + hybrid GDN/QSA radix prefix cache, and optional `dlopen`-loaded static expert sidecars (`build/libgx_hip_moe.so` for non-P2P AMD GPUs and `build/libgx_cuda_moe.so` for NVIDIA GPUs). Preview build targets for `Muse-Glimmer-1.5`, `Mistral 5 Nano` (`NemoChonk-95B`), `Hy4.1-Flash`, and `DeepSeek-V4.1-Flash` are also compiled cleanly for `v0.6.5`.

## Execution model

- **RDNA3-first kernels.** Weight formats are decoded inside kernels rather than repacked on the fly. Decode uses wave32 tiles and persistent kernels with zero grid-arrival barriers; prefill uses FP16-codebook WMMA and `FlashQLA` GDN.
- **Dual-GPU tensor parallelism (`TP=2`).** Layers are split across the two GPUs; per-layer all-reduce exchanges use PCIe P2P with `hipHostMallocMapped` rings and system-scope fences. `TP=1` compiles out all peer paths (`if constexpr (Spec::kTP > 1)`).
- **Hybrid model stack.** Both models mix GDN (linear-attention) layers with QSA sparse-attention layers (every fourth layer, 12 of 48 on QFN / 10 of 40 on `35B`), hyper-connection residual streams, and MoE blocks (top-10 of 512 experts on QFN, top-8 of 256 on `35B`). GDN state, QSA KV, and indexer state are all part of a session checkpoint.
- **Fail-fast startup preflight.** `gx_startup_preflight()` runs before any shard is opened or weights are uploaded: HIP device enumeration, discrete RDNA3 ISA gate (`gfx1100`/`gfx1101`/`gfx1102` only; rejects `gfx1036` iGPUs and APUs), `TP=2` bidirectional `hipDeviceCanAccessPeer` / `hipDeviceEnablePeerAccess`, and a 64 KiB `hipHostMalloc` probe with an `ulimit -l` (`RLIMIT_MEMLOCK`) remediation message. Test hooks `GX_PREFLIGHT_SIM_ARCH`, `GX_PREFLIGHT_SIM_NO_P2P`, `GX_PREFLIGHT_SIM_MEMLOCK`, and `GX_PREFLIGHT_SIM_MEMAVAIL_MIB` exercise the failure paths without special hardware.

## Memory architecture

- **Strictly exclusive VRAM / DDR5 partitioning & zero-copy `mmap` cold experts.** Weights are loaded and uploaded sequentially per rank: rank 0 is packed, its mapped shard pages are dropped (`drop_shard_pages()`), the layer host staging blobs are freed after upload (`release_host()`), and only then is rank 1 loaded. Cold experts are never pinned in host RAM on the GPU's behalf (`0 B` GPU-pinned cold-expert RAM). In `v0.3.0`, `--cpu-moe-mmap` (default ON for `--cpu-moe-cold`) points static cold experts directly at read-only `mmap`ped GGUF shard slices (`0 B` anonymous `host_cpu`, `0 B` `host_pad_l[L]`), putting `QFN IQ3_S` at `4.09 GiB` net drop (`5.87 GiB` 1-tok `VmHWM`), `QFN UD-Q4_K_XL` (`77 GiB` backbone + `27 GiB` NVMe-streamed PLE shard, `103.7 GiB` across 4 shards) at `5.34 GiB` net drop (`6.75 GiB` 1-tok `VmHWM`), and `QFN UD-Q5_K_XL` at `3.78 GiB` net drop (`6.75 GiB` 1-tok `VmHWM`).
- **4-way Ostinato on RDNA3 (+ optional HIP/CUDA sidecar & Tier-4 NVMe-to-VRAM P2P).** `ex_loc` partitions routed experts across `Primary RDNA3 VRAM` / optional `Static GPU Sidecar (HIP --hip-moe or CUDA --cuda-moe)` / `CPU mmap DDR5` / optional `Tier-4 NVMe-to-VRAM P2P (--nvme-moe)`. Both sidecars share the same `dlopen`-loaded C ABI (`src/cuda/cu_moe_api.h` + `src/kernels/cu_moe_bridge.hpp`), unshadowed makespan `.cal` placement with `ENOMEM` slack-fill, overlapped hybrid dispatch with AVX-512 workers, and `0-ULP` ascending router-rank accumulation (`build/libgx_hip_moe.so` uses `src/hip_sidecar/hip_moe_pool.hip` with RAII `HipDevGuard`, 33/33 zero-spill kernels, and `<= 320 KB` bounce buffers so non-P2P AMD multi-GPU rigs need zero P2P and `0 B` GPU-pinned cold-expert RAM). When `--nvme-moe <dir>` is enabled (`0` extra HIP graph nodes / `0 B` VRAM overhead when OFF), `src/kernels/moe_t4_p2p.hip` overlaps Tier-3 AVX-512, Tier-2 sidecar, and Tier-4 `HipFileSharedDriver::batch_read_runs` whole-expert P2P into a `hipDeviceMallocUncached` (`MTYPE_UC`) ring behind the single `k_cpu_moe_wait_only` doorbell, executing zero-spill Mode A direct `MTYPE_UC` compute (`k_t4_gu` + `k_t4_down_add`, `0-ULP` ascending router-rank accumulation) from an FNV-1a cached per-rank `.gxnvme` store with automatic `IoUringBounceTransport` fallback.
- **Zero-`hipFree` `PfRun` arena & `128 MiB` tiled `PfPinDmaPipe`.** Prefill scratch allocations stay resident for the process lifetime and are loaned to the decode pool via `PfBorrowSeg` segments without freeing. `PfPinDmaPipe` tiles pinned host DMA staging to `128 MiB/slot` (`GX_PF_PIN_TILE_MIB`), cutting `RssShmem` from `3.15 GiB` to `~0.92 GiB` on heavy checkpoints (`UD-Q5_K_XL` / `UD-Q6_K_XL`) and auto-reserving DMA headroom so default `--expert-reserve` works out of the box.
- **Zero-copy stock GGUF virtual row-slice loader.** Stock GGUF shards (llama.cpp/GGML layout) are mapped read-only and sliced virtually: merged layouts (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`) are exposed as row-slices of the original tensor, without a repack or duplicate copy.
- **Zero-dependency NVMe PLE streaming.** The per-layer embedding table is filled asynchronously through Linux `io_uring` (`ple_iouring.hpp`, batched `IORING_OP_READ`) rather than blocking prefill.

- **Unified NVMe P2P transport, `NV-KV+` & `DC-Box` (`src/serve/nvme_transport.hpp`, `kv_tier3_pager.hpp`, `kv_tier3_v03_batch.hpp`, `kv_nvme_store.hpp`, `src/kernels/kv_v03_dc_box.hip`):**
  - `v0.3.0` adds **`NV-KV+`** (batched window-union decode paging replacing per-token doorbells, zero-sync spilled prefill over zero-copy `HipFile` P2P, Tideway hot-tail delta-page protection, and a MoE-first `3.0 GiB` auto KV-RAM cap when cold MoE experts live in DDR5) and opt-in **`--kv-dc-box`** (`--qsa-indexer 0 --kv-dc-box`, calibration-free exact bounding-box sparse KV indexing).
  - Tier-4 `--nvme-moe` upgrades to `RssAnon`-anchored DDR5 budgeting (`src/loader/nv1_spill_planner.hpp`), shadow-under-DDR5 eviction, retained/ephemeral `MTYPE_UC` VRAM victim cache + bounded anonymous-RAM `T35HotRing`, and auto-gated scan-resistant layer-wise streaming prefill (`src/prefill/prefill_t4_stream_v03.hpp`, activates at `t4_frac >= 0.30`).
- **Self-Sampling `GVR`, Early FP32 P2P AR & `DFlash-2` Graph Pre-Warm (`src/kernels/decode_v03_gvr_qsa.hip`, `moe_v03_lookahead_ar.hip`, `src/mtp/dflash2_forward.hip`):**
  - Single-pass stateless Self-Sampling `GVR` replaces 4-kernel long-context QSA top-k selection in both decode and prefill; Early FP32 P2P MoE all-reduce overlaps Tier-1 XTX exchange behind cold-tier execution (with automatic cross-rank-symmetric per-layer Tier-4 NVMe bypass); `DFlash-2` drafter graph pre-warming eliminates lazy capture spikes.
  - `v0.3.0` also adds `kTP == 1` Ostinato calibration/placement, backwards-compatible 32-byte `"FP01"` `.cal` GGUF fingerprinting, 0-ULP streaming `Q8_0` `lm_head` (`k_head_q8_f32_s50`) + `(Q6_K, Q8_0)` persistent MoE pair, and Zen 4 AVX-512 `Q8_0` `2row` CPU MoE.

- **Auto-sized pure-VRAM `--kv-resident` + unpaged Tier-2 DRAM fast path.** `--kv-resident` auto-sizes to free VRAM first (respecting `--max-batch` and a `384 MiB/card` expert-floor guard on cold-MoE packs). When KV spills to host DDR5 without NVMe paging, `--kv-dram-only` uses a KFD-safe unpaged Tier-2 DRAM fast path off the synchronous doorbell loop.
- **Dual-branch `INvmeTransport` (`src/serve/nvme_transport.hpp`).** Branch B (`HipFileP2pTransport`) performs strict NVMe-to-GPU P2P DMA (`n_posix_rd=0 / n_posix_wr=0`) into a `hipDeviceMallocUncached` (`MTYPE_UC`) 4 MiB/card gather scratchpad (required because `hipFile` AIS P2P bypasses RDNA3 GL2/MALL coherence); Branch A (`IoUringBounceTransport` / `IoUringBulkDirect`) provides an automatic zero-dependency fallback on systems without `hipFile` AIS. Sparse 8-token miss reads are sorted and coalesced via `coalesce_page_runs()`, while dirty evictions drain in 2 MiB sequential `write_uring` batches.
- **Multi-session `SessionStore` v3 (`GXKV0003`), lazy cold open & auto-pruning.** Dual-GPU single-sync `.kvdat` save/load, optional in-RAM hot LRU (`--kv-ram-cache-gib`), lazy on-demand cold-session open for spilled NVMe sessions (`GX_KV_LAZY_OPEN=1`, default ON, `0 B` Tier-3 rewrites), and configurable host-C++ auto-pruning (`--kv-disk-budget-gib` default `128`, `--kv-ttl-days` default `30`, `SessionStore::prune_inactive()`).
- **Zero-spill long-context `QSA+idx`.** `k_pfc_idx_q_to_f16` + `k_pfc_idx_score_wmma_v2_64x128` accelerate long-context prefill, paired with a HIP-graph-safe 4-kernel batched float4 decode selector (`k_dec_idx_sel2_{hist,bin,collect,finish}`).
- **Safety guards.** Whole-disk OS-drive refusal (`/sys/dev/block/<maj>:<min>`, `dm-`/LUKS/LVM unwrapping), forbidden FS refusal (`NTFS`/`NTFS3`/`VFAT`/`FUSE`/`tmpfs`), `O_TMPFILE | O_DIRECT` preflight, and a 4 GiB free-space floor remain enforced on all disk paths.

## CPU MoE, thread pinning, and portability

- **Portable host build (`AVX-512 -> AVX2 -> scalar`).** Binaries compile with `-march=x86-64-v3`, not `-mavx512*`. AVX-512 kernels in `src/kernels/cpu_moe_avx512.hpp` and 13-format AVX2+FMA+F16C kernels in `src/kernels/cpu_moe_avx2.hpp` are isolated in `noinline, target(...)` functions with `0` stray EVEX/`zmm` instructions (`STRAY_NON_AVX512_SYMS == 0`). Runtime CPUID selects `AVX-512 -> AVX2 -> scalar`, with `GX_CPU_MOE_FORCE_AVX2=1`, `GX_CPU_MOE_NO_AVX2=1`, and `GX_CPU_MOE_NO_AVX512=1` overrides.
- **Physical-core pinning.** `gx::host_phys_core_cpus()` parses `/sys/devices/system/cpu/cpuN/topology/thread_siblings_list` and returns one CPU per physical core, so workers do not land on SMT siblings. `--threads N` overrides the count, `--cpu-moe-threads N` (or `GX_CPU_MOE_THREADS`) overrides CPU-MoE workers, and `GX_CPU_NO_PIN=1` disables affinity.
- **Core-0 isolation is opt-in.** `--cpu-moe-skip-core0` (`GX_CPU_MOE_SKIP_CORE0=1`) reserves physical Core 0 for OS/HIP/session threads. In the `v0.1.2` A/B (108 runs) it regressed median decode by `3.73%` with worse p99, so it is off by default.
- **Dynamic CU counts.** Grid sizes use `gx::rdna3_cu_count()` (queried per device from HIP properties), so `gfx1100`, `gfx1101`, and `gfx1102` do not rely on hardcoded 96-CU assumptions.
- **Zero-copy `mmap` cold experts (`0 B` GPU-pinned).** Static cold experts read directly from read-only `mmap`ped GGUF shards by default (`--cpu-moe-mmap`); anonymous CPU RAM is used only for overflow or when `--no-cpu-moe-mmap` is set (`0 B` GPU-pinned cold-expert RAM in either case). Experts move between VRAM and host tiers through a pinned bounce buffer and a coherent doorbell ring.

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
- **Verification & `PfBurst`:** `SAM` suffix automaton drafts prompt suffixes by default; `EVICT` bounds verification by token probability mass; rollback takes `0.11 ms`; opt-in `TreeWY` (`--treewy`) verifies a comb tree; opt-in **`PfBurst`** (`--burst` / `--burst-exact`) verifies `T=64–128` contiguous `SAM` suffix matches in a single deterministic WMMA pass with exact `DICE` rejection and GDN checkpoint rollback (`0-ULP` `DIFF=0`).
- **Output head:** 2-stage bit-plane `Q8_0` `lm_head` pruning uses exact `[lower, upper]` logit bounds, so it is provably lossless (enabled for Q8_0 heads when no serve/selftest path disables it; `GX_BP4_LMHEAD=0` disables it).
- **Correctness gates:** compile-time `static_assert` geometry guards, per-kernel parity checks, and self-tests: `--tok-selftest`, `--serve-selftest`, `--kv-nvme-selftest`, `--kv-guard-selftest`, `--cpu-moe-selftest`, `--iq-kquant-selftest`.

## Serving

The OpenAI-compatible HTTP server (`src/serve/http_server.hpp`) exposes `/health` (and `/v1/health`), `/v1/models`, `/v1/chat/completions`, and `/v1/completions`, with SSE streaming (`reasoning_content` and `content` as separate deltas), tool-call parsing, CORS `OPTIONS`, and **continuous batching (`--max-batch N`)**: `B == 1` runs full `DFlash-2 + SAM` with `0%` regression, while `B >= 2` runs concurrent `T = B` non-speculative batched decode with per-slot `SlotState[B]` and chunked-prefill interleaving. It binds `127.0.0.1:8090` by default with no API-key authentication. **`Tail-Replay`** keeps exact FP32 GDN prefix checkpoints in RAM. `/health` reports `kv_cache`, `kv_tier3`, auto-pruning, and batching counters.

## Source layout

```text
src/common/     model specs (ModelSpec), quant blocks, topology, host-pinning helpers
src/core/       owned dispatch helpers (GX_KACQ_ENABLE builds)
src/cuda/       optional dlopen CUDA static expert sidecar (CuMoePool, PTX kernels)
src/hip_sidecar/ optional dlopen non-P2P AMD HIP static expert sidecar (hip_moe_pool.hip)
src/kernels/    decode, GEMV/WMMA, MoE, GDN/QSA state, rollback, TreeWY, PfBurst, CPU AVX-512 & AVX2 MoE
src/prefill/    chunked WMMA prefill, h11p MoE, FlashQLA GDN, QSA+idx WMMA, PLE io_uring reader
src/mtp/        MTP / DFlash-2 drafters, DICE PRNG, SAM drafting
src/serve/      OpenAI HTTP server (continuous batching), tokenizer, sampler, NVMe P2P transport, KV pager, session store
src/loader/     zero-copy GGUF loader, Ostinato planner
tests/          engine binary source (tests/test_tp2_fast.hip), unit gates, standalone CUDA parity suite
tools/          build scripts, commit gate, descriptor reader, tokenizer helper
docs/           setup, usage, architecture, benchmarks, roadmap
```

## Known dead ends (do not reintroduce without new evidence)

- `GX_PF_AR_HOST=1` host-mapped prefill all-reduce: `+1,348 ms` regression on QFN 34K (dead code removed).
- Wall-clock prefill Window-0 heuristics (`probe_ms < 28.0`): caused 1-ULP AR/HC shifts and non-deterministic flips; Window 0 is now the deterministic `min(n, lm_W)`.
- Dynamic on-the-fly `W4A4` repacking of stock GGUFs, symmetric BF16 prefill all-reduce (`GX_PF_AR_SYM`), `--hc-quant q4`, `p2pUncached` all-reduce, own-VRAM peer-BAR reads, GDN `qkv+conv` fusion, and SMT sibling oversubscription on CPU-MoE.
- `--cpu-moe-skip-core0` as a default: measured `-3.73%` median decode; keep strictly opt-in.
