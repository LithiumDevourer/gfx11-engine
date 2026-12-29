# AGENTS.md

Public-facing guide for coding agents working on `gfx11-engine`: build targets, preflight checks, verification gates, invariants, and known dead ends. All facts below describe `v0.3.0` as released under MIT.

## 1. Repo map and build targets

```text
src/common/     model specs (ModelSpec), quant blocks, topology, host CPU pinning helpers
src/core/       owned dispatch helpers (GX_KACQ_ENABLE builds)
src/cuda/       optional dlopen CUDA static expert sidecar (CuMoePool, PTX kernels)
src/hip_sidecar/ optional dlopen non-P2P AMD HIP static expert sidecar (HipMoePool, RDNA3 kernels)
src/kernels/    decode, GEMV/WMMA, MoE, GDN/QSA state, rollback, TreeWY, PfBurst, CPU AVX-512 & AVX2 MoE
src/prefill/    chunked WMMA prefill, h11p MoE, FlashQLA GDN, QSA+idx WMMA, PLE io_uring reader
src/mtp/        MTP / DFlash-2 drafters, DICE PRNG, SAM drafting
src/serve/      OpenAI HTTP server (continuous batching), tokenizer, sampler, NVMe P2P transport, KV pager, session store
src/loader/     zero-copy GGUF loader, Ostinato planner
tests/          engine binary source (tests/test_tp2_fast.hip), unit gates, standalone sidecar parity tests
tools/          build_tp2_fast.sh, build_cuda_moe.sh, build_hip_moe.sh, commit_gate.sh, readelf_desc.py, tok.py
docs/           SETUP, USAGE, BENCHMARKS, ARCHITECTURE, ROADMAP
```

The engine is one translation unit per model/topology target. Build with `./tools/build_tp2_fast.sh` using `ROCM_PATH` (default `/opt/rocm`) and `GPU_ARCH` (default `gfx1100`; comma-separated `gfx1100,gfx1101,gfx1102` for multi-arch).

| `GX_BUILD_TARGET` | Compile-time spec | Public binary (compat symlink) |
|---|---|---|
| unset / `qfn` / `gfx11-qfn-tp2` | `QfnSpec` (QFN, `TP=2`) | `build/gfx11-qfn-tp2` (`build/test_tp2_fast`) |
| `q4_35b_tp2` / `gfx11-35b-tp2` | `Qwen4_35B_TP2_Spec` | `build/gfx11-35b-tp2` (`build/test_q4_35b_tp2`) |
| `q4_35b_tp1` / `gfx11-35b-tp1` | `Qwen4_35B_TP1_Spec` | `build/gfx11-35b-tp1` (`build/test_q4_35b_tp1`) |

```sh
export ROCM_PATH=/opt/rocm
./tools/build_tp2_fast.sh                              # QFN TP=2
GX_BUILD_TARGET=gfx11-35b-tp2 ./tools/build_tp2_fast.sh
GX_BUILD_TARGET=gfx11-35b-tp1 ./tools/build_tp2_fast.sh
GX_BUILD_TARGET=all ./tools/build_tp2_fast.sh          # serially builds all 3
GPU_ARCH=gfx1100,gfx1101,gfx1102 ./tools/build_tp2_fast.sh
```

The build compiles the host translation unit with `-march=x86-64-v3`; AVX-512 (`cpu_moe_avx512.hpp`) and AVX2+FMA+F16C (`cpu_moe_avx2.hpp`) kernels are isolated in `noinline, target(...)` functions behind runtime CPUID (`AVX-512 -> AVX2 -> scalar`). Do not add `-mavx512*` to the global compile flags. Do not edit generated build output. There is no runtime `--tp` flag: topology and model are compile-time specs.

## 2. Safe setup and preflight

Run these before any GPU work. Stop and report if a check fails instead of working around it.

1. **ROCm and GPU visibility**
   ```sh
   rocminfo | grep -E 'Name:|gfx' | head -20
   rocm-smi --showproductname
   ```
   Both target cards must be RDNA3 discrete (`gfx1100`/`gfx1101`/`gfx1102`). WSL2, RDNA3 APUs (`gfx1103`/`gfx115x`), RDNA2, and RDNA4 are unsupported.

2. **AM5 iGPU (`gfx1036`)**
   Prefer disabling the iGPU in firmware. If it stays enabled, hide it from HIP:
   ```sh
   HIP_VISIBLE_DEVICES=0,1 ./build/gfx11-qfn-tp2 --model ...
   ```
   The preflight rejects a `gfx1036` device or APU with a remediation line; `--device 0,1` can also select the two dGPUs when both are visible.

3. **P2P prerequisites (`TP=2`)**
   BIOS: Above 4G Decoding enabled, Resizable BAR enabled, CSM disabled, both GPUs in CPU-attached PCIe slots. Kernel cmdline must include `iommu=pt` (and `amdgpu.runpm=0`):
   ```sh
   cat /proc/cmdline | tr ' ' '\n' | grep -E 'iommu=pt|amdgpu.runpm=0'
   rocm-smi --showtopo
   ```
   Both cards must report peer access for `TP=2`. There is no non-P2P `TP=2` all-reduce fallback (for a secondary non-P2P AMD GPU on a chipset/x4 slot, use `TP=1` with `--hip-moe` as a static expert sidecar). `gx_startup_preflight()` checks bidirectional `hipDeviceCanAccessPeer` + `hipDeviceEnablePeerAccess` and aborts before any shard is opened.

4. **Model path**
   Pass `--model <path>` (single `.gguf`, shard-1 `*-00001-of-0000N.gguf` with auto-discovery up to 8 shards, or a model dir). A unique sibling `*ngram*.gguf` PLE shard is auto-discovered when the main shard lacks `per_layer_token_embd.weight`; otherwise pass `--ngram <path>`. `GX_MODEL_S1`/`GX_MODEL_S2` remains an explicit two-shard env override, while `--pack` is disabled in public builds (exits `2` and prompts for `--model`). Confirm the files and their hashes match the intended checkpoint before benchmarking.

5. **NVMe KV tier path**
   `--kv-auto <dir>` (alias `--kv-nvme-tier`) and `--kv-cache-dir <dir>` are opt-in and off by default, and they coexist in `v0.3.0`. Before enabling, confirm a dedicated non-OS directory on an `ext4`/`xfs` data NVMe with at least 4 GiB free and a sensible `--kv-cache-max-gib`:
   ```sh
   df -h /mnt/nvme_scratch/gfx11-kv
   findmnt -T /mnt/nvme_scratch/gfx11-kv -o SOURCE,FSTYPE
   ```
   Never point the tier at `/`, `/boot`, `/boot/efi`, a partition of the OS whole disk, a network mount, or another user's directory. The whole-disk guard (`/sys/dev/block` resolution, `dm-`/LUKS slave unwrapping, forbidden FS types, `O_DIRECT` preflight) rejects these by design; do not bypass it. Do not run two instances against one KV directory. `--kv-dram-only` is mutually exclusive with `--kv-auto`/`--kv-nvme-tier` and requires `--kv int8` or `nvfp4`.

6. **Ostinato `.cal` profile (optional)**
   Calibrate on a corpus separate from evaluation prompts, then apply:
   ```sh
   ./build/gfx11-qfn-tp2 --model <model> --cal-text /path/to/calibration.txt --cal-tokens 4096 \
     --cal-experts /path/to/ostinato.cal
   ./build/gfx11-qfn-tp2 --model <model> --ostinato /path/to/ostinato.cal ...
   ```
   `--ep-maxcut` requires `--ostinato <cal>` or `--cal-load <cal>`. Never reuse benchmark prompts as the calibration corpus. With `--ostinato` and no explicit `--adapt-every`, adaptation defaults to `0` (static residency) so `--spec K` and `--spec 0` share placement.

7. **OpenAI server**
   `--serve [HOST:]PORT` binds `127.0.0.1:8090` by default. It has no API-key authentication; keep it on loopback. Check readiness with `curl -s http://127.0.0.1:8090/health` and stop the process cleanly (no stray GPU processes) before the next run.

## 3. Mandatory PR and commit verification gates

Every change must pass all of the following on the target hardware before it is considered done. Paste the commands and their raw output into the PR.

1. **Build all affected targets** cleanly with `ROCM_PATH`, `GPU_ARCH`, and the right `GX_BUILD_TARGET` (use `GX_BUILD_TARGET=all` for a full-tree change).

2. **`tools/commit_gate.sh` — 8/8 PASS**
   ```sh
   export GX_GATE_GGUF=/path/to/Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf
   env -u GX_MODEL_S1 -u GX_MODEL_S2 ./tools/commit_gate.sh
   ```
   The gate covers link hygiene (`ldd`), greedy Gate A/B parity, batched `T=5` parity, the native quant unit gate, the CPU-MoE unit gate, serve selftest, both NVMe KV selftest arms, chunked-prefill determinism on real prose, and the `dmesg` GCVM line diff. It must exit 0 with `ALL 8 CHECKS PASS`.

3. **Register-spill audit — zero new spills**
   ```sh
   python3 tools/readelf_desc.py build/gfx11-qfn-tp2  > /tmp/readelf_qfn.txt
   python3 tools/readelf_desc.py build/gfx11-35b-tp2  > /tmp/readelf_35b_tp2.txt
   python3 tools/readelf_desc.py build/gfx11-35b-tp1  > /tmp/readelf_35b_tp1.txt
   ```
   Compare the `spill` column per kernel against the pre-change build. The recorded `v0.1.2` baseline is **`SPILL_SUM == 82`** on each of the three binaries, with `0` new spills and `0` spills on newly added kernels. Do not raise the baseline.

4. **Non-AVX-512 host audit — zero stray AVX-512 instructions**
   Run an `objdump -d -C` scan over each binary and require every `%zmm`/mask-register/EVEX instruction outside the `gx::cpumoe::*avx512*` symbols to be absent:
   ```sh
   python3 - <<'PY'
   import re, subprocess, sys
   bins = ["build/gfx11-qfn-tp2", "build/gfx11-35b-tp2", "build/gfx11-35b-tp1"]
   pat_sym = re.compile(r"^[0-9a-f]+ <(.+)>:$")
   pat_avx512 = re.compile(r"(%zmm\d+|%k[0-7]\b|\{k[1-7]\}|\b(kmov|knot|kand|kor|kxor|kshift|kortest|vpternlog|vpermt2|vcompress|vexpand|vscatter|vgather))")
   for b in bins:
       out = subprocess.check_output(["objdump", "-d", "-C", b], text=True, errors="replace")
       cur_sym, ok_syms, bad_syms = "<none>", {}, {}
       for line in out.splitlines():
           m = pat_sym.match(line)
           if m:
               cur_sym = m.group(1); continue
           if pat_avx512.search(line):
               if "avx512" in cur_sym.lower(): ok_syms[cur_sym] = ok_syms.get(cur_sym, 0) + 1
               else: bad_syms.setdefault(cur_sym, []).append(line.strip())
       print(f"{b}: avx512_syms={len(ok_syms)} STRAY_NON_AVX512_SYMS={len(bad_syms)}")
       if bad_syms: sys.exit(1)
   PY
   ```
   The `v0.1.2` baseline is `STRAY_NON_AVX512_SYMS == 0` on all three binaries (17 AVX-512 symbols).

5. **GCVM delta — zero new lines**
   Capture `dmesg | grep -i gcvm` before and after each test session and diff the exact lines (counts alone are not enough; the ring buffer can evict old lines). Any new `GCVM` / `amdgpu` fault means stop, revert, and report.

6. **Lossless parity**
   - Greedy: 0-ULP parity against the reference (`worst cos 1.00000000`, zero token-id diffs on the parity gates).
   - Non-greedy speculative: fixed-seed `DICE` output must be `0` diff against `--spec 0` on the same prompt, drafter, and sampling settings.
   - Exactness runs use `--adapt-every 0` so expert-residency swaps cannot perturb parity, or `--ostinato` (which defaults `--adapt-every` to `0`).
   - Quality-gated approximations (non-bit-exact kernels or KV formats) must stay within **`sym_KLD <= 1e-3`** (`0.001`) against the FP32 reference and pass long-context needle recall.

7. **Portability, transport, batching & sidecar selftests**
   ```sh
   ./build/gfx11-qfn-tp2 --kv-guard-selftest
   ./build/gfx11-qfn-tp2 --cpu-moe-selftest
   GX_CPU_MOE_FORCE_AVX2=1 ./build/gfx11-qfn-tp2 --cpu-moe-selftest
   GX_CPU_MOE_NO_AVX512=1 GX_CPU_MOE_NO_AVX2=1 ./build/gfx11-qfn-tp2 --cpu-moe-selftest
   ./build/gfx11-qfn-tp2 --nvme-p2p-selftest /mnt/nvme_scratch/gfx11-kv
   ./build/gfx11-qfn-tp2 --model <shard1.gguf> --batch-selftest
   # When build/libgx_cuda_moe.so is built:
   ./build/gfx11-qfn-tp2 --model <shard1.gguf> --cuda-moe --cuda-moe-selftest
   # When build/libgx_hip_moe.so is built (with a free secondary AMD RDNA3 GPU):
   ./build/gfx11-35b-tp1 --model <shard1.gguf> --hip-moe --hip-moe-selftest
   ```

## 4. Core invariants

- **`ModelSpec` everywhere.** New kernels, allocators, drafters, and buffers must be parameterized through `gx::ActiveSpec` / `Spec::*` from `src/common/model_spec.hpp`. Do not hardcode `2560`, `10240`, `640`, `320`, `48`, `10`, or `gqa12` literals.
- **Topology guards.** Wrap every P2P / all-reduce path in `if constexpr (Spec::kTP > 1)`. `TP=1` must compile and run with zero peer traffic.
- **Zero grid-arrival barriers in live decode.** Decode kernels are persistent and barrier-free; do not introduce grid-wide `atomicAdd` arrival counters or cooperative launches on the decode path.
- **Register discipline.** Prefer smaller wave32 tiles and explicit `__launch_bounds__` over register-heavy fusions. Zero new spills is a hard gate, not a target.
- **RDNA3 pager & `hipFile` P2P coherence.** Every wave writing evicted KV must execute `d_sys_rel_fence()` before the doorbell release; every wave reading staged KV must execute `d_sys_acq_fence()` after observing the acknowledgment. On `gfx1100`, `hipFile` AIS P2P DMA bypasses GL2/MALL cache coherence, so `CardPager::d_gather_vram` MUST be allocated with `hipExtMallocWithFlags(..., hipDeviceMallocUncached)` (`MTYPE_UC`).
- **`has_spilled()` / index resolution.** `CardPager::has_spilled()` must check `identity_broken || spilled_after_rewind || session_t2_evicts > 0 || session_t3_flushes > 0` — never only `t3_flushes > 0` (write-back evictions enter DRAM with `t3_flushes == 0`). `SessionStore` extraction must resolve pages strictly Tier-1 VRAM -> Tier-2 `DramLru` -> Tier-3 NVMe. `--kv-dram-only` must latch `ENOMEM` rather than drop a committed page.
- **No broken `gfx1100` PMCs.** Do not use `SQ_WAIT_INST_*` or `GL2C_HIT` performance counters as proof of anything on RDNA3; use `rocprofv3 --kernel-trace`, HIP events, and `rocm-smi` clocks/PPT instead.
- **No greedy-only public benchmarks.** Published tables use Qwen's recommended Thinking ON/OFF sampling presets, report Combined and Think tok/s (Answer tok/s is recorded in raw logs and omitted from summary tables because short `<50`-token answer spans produce timing noise), and report `MAXRSS` and peak VRAM. Greedy is for private parity checks only.
- **No approximate defaults.** `--kv nvfp4` is for training-native `Qwen4-35B-A3B` only; QFN stays on `--kv int8` or `fp16`. Any quality-gated option must be opt-in and pass parity, long-context needle, and the **`sym_KLD <= 1e-3`** (`0.001`) gate before it can be enabled by default.
- **Memory exclusivity.** Do not add paths that shadow model shards in both VRAM and host RAM, and do not pin cold experts in host RAM on the GPU's behalf (`0 B` GPU-pinned cold-expert RAM is a design invariant). `release_host` + `drop_shard_pages` are load-bearing.
- **No silent core-0 pinning.** `--cpu-moe-skip-core0` must stay opt-in OFF by default (see dead ends).
- **Lossless claims need evidence.** "0-ULP" and "distribution-exact" mean measured parity against a fixed reference; include the raw outputs.
- **Strict separation of lossless and quality-gated features.** Never silently mix an approximation into a table labeled lossless.

## 5. Settled dead ends — do not re-try

These were measured and rejected on RDNA3; re-testing them without new evidence is wasted time.

- **`GX_PF_AR_HOST=1` host-mapped prefill all-reduce.** Measured `+1,348 ms` regression on QFN 34K; the dead code was removed. Do not reintroduce it.
- **Wall-clock prefill heuristics.** Branching prefill Window-0 size or kernel fusion on timing (`probe_ms < 28.0`) flipped Window 0 between `lm_W` and `Ccap`, introduced a 1-ULP AR/HC shift on tokens `0..2047`, and caused intermittent 34K QFN divergence. Window 0 is now the deterministic `min(n, lm_W)` + async `kQ=4096`.
- **Dynamic on-the-fly `W4A4` repacking on stock GGUFs.** Repacking stock quantized weights to `iu4` per call fails both accuracy (`11–55×` over the `sym_KLD <= 1e-3` gate, breaks 34K needle recall) and wall clock (no gain, often slower than the direct path) on RDNA3. Offline pre-packed `W4A4` is an opt-in post-`v0.1.2` side track and not part of the stock-GGUF path.
- **Symmetric BF16-truncating prefill all-reduce (`GX_PF_AR_SYM`).** Summing truncated BF16 terms degrades 4K `sym_KLD` by `2.84×` (`1.278e-2` vs. `4.507e-3`, well over the `1e-3` gate) and drops 34K needle recall; it also shows no gain over full-precision exchange.
- **`--hc-quant q4`.** About `32×` over the `sym_KLD <= 1e-3` gate; rejected. `--hc-quant q8` is the supported mode.
- **`p2pUncached` all-reduce.** Micro-tuning the `T=1` AR path showed under 2.5 µs of headroom; uncached peer stores are not faster and complicate ordering.
- **Own-VRAM peer-BAR reads.** Reading the peer card's VRAM through BAR on ROCm 10.2 is pathologically slow (`1.0/65.0` measured); posted P2P writes are the supported exchange path.
- **GDN `qkv+conv` fusion.** Fusing the QKV projection with the conv step in decode increases VGPR pressure and slows the kernel (`+1.09 ms/tok` measured on the target shape). Keep them separate.
- **SMT sibling oversubscription on CPU-MoE.** Spawning `logical_cpus` workers (14 on the 8-core 7800X3D) thrashes shared threads; `host_phys_core_cpus()` pins one worker per physical core.
- **`--cpu-moe-skip-core0` as a default.** In the `v0.1.2` 108-run A/B it regressed median decode by `3.73%` across 12/12 cells and worsened `tok_p99` by `2.47%`; keep it strictly opt-in.
- **`GX_DF2_Q4_REPACK=0` on Arm B, `IQ3_S` 2-row AVX-512 CPU dot, `bp4` `lm_head` on VRAM-starved QFN packs, and `kRPW=4` on `k_moe_gu_iqn_2d_w7a`.** All measured slower or KLD-regressing during `v0.1.2` development and were rejected.

## 6. Benchmarks and claims

Follow [docs/BENCHMARKS.md](docs/BENCHMARKS.md). The `v0.3.0` dataset (228 new recorded rows + carried-forward `v0.2.0`/`v0.2.1` untouched-subsystem rows) passed fixed-seed DICE parity, `0` `io_err`, `0` `dup_writes`, `0` new `dmesg gcvm`, `SPILL_SUM == 82`, and `STRAY_NON_AVX512_SYMS == 0`. Do not invent numbers. Competitor throughput on identical hardware is not yet measured; those cells remain `[TBD]`, while competitor host RAM / VRAM is measured in Suite G (`Strata-rdna3`, `Carnelian`, `Pyroclast 0.6.3`). Any change that intends to alter a published number needs pre/post raw logs, `MAXRSS`, peak VRAM, and the exact CLI command. Comparisons must run on identical hardware, identical model files, and identical sampling settings against the same competitor builds (`Carnelian`, `Strata-rdna3`, `Pyroclast`, `Crimson`, `llama.cpp` ROCm/Vulkan).
