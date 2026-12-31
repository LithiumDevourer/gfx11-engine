# Setup

## Requirements

### Operating system and toolchain

- Linux. Tested on Ubuntu 26.04 with ROCm 10.2 (`core-10.2`, HIP `7.17.26434`).
- ROCm with HIP. Other distributions build through `ROCM_PATH` (default `/opt/rocm`); the build scripts auto-detect `clang++` under `$ROCM_PATH/lib/llvm/bin` or `$ROCM_PATH/llvm/bin`.
- One or two RDNA3 discrete GPUs: `gfx1100`, `gfx1101`, or `gfx1102`.
- Optional static expert sidecar: secondary AMD GPU (`build/libgx_hip_moe.so`, `--hip-moe`, no PCIe P2P required) **or** NVIDIA GPU (`build/libgx_cuda_moe.so`, `--cuda-moe`), both loaded via `dlopen()` only when requested (zero mandatory link dependency).
- Host RAM for the `QFN` 125B models: 64 GB DDR5. `v0.6.0` uses zero-copy read-only `mmap` for static cold experts (`--cpu-moe-mmap`, default ON): `QFN IQ3_S` uses `4.09 GiB` (`TP=2`) or `3.84 GiB` (`TP=1`, 1× XTX) net host RAM drop, `QFN UD-Q4_K_XL` (`77 GiB` backbone + `27 GiB` NVMe-streamed PLE shard, `103.7 GiB` across 4 shards) uses `5.34 GiB` net drop (`6.75 GiB` 1-tok `VmHWM`), and `QFN UD-Q5_K_XL` (147.4 GiB) uses `3.78 GiB` net drop (`6.75 GiB` 1-tok `VmHWM`), fitting comfortably inside 64 GB.
- CPU: runtime CPUID dispatch selects **AVX-512** (Zen 4/5) → **AVX2+FMA+F16C** → portable scalar for CPU-offloaded experts (`-march=x86-64-v3` base build).

### Memory and storage

Measured `v0.6.0` `VmHWM` and peak per-card VRAM (pure AMD RX 7900 XTX; see [BENCHMARKS.md](BENCHMARKS.md)):

| Workload | Peak VRAM | Host RAM (`VmHWM` / 1-tok drop) | Notes |
|---|---|---|---|
| `Qwen4-35B-A3B` `UD-Q4_K_XL`, `TP=1`, `--kv nvfp4` | ~24.0 GiB (24,530 MiB peak) | 4.84 GB | One card; Card 1 idle. |
| `Qwen4-35B-A3B` `UD-Q4_K_XL`, `TP=2` (`int8` or `nvfp4` KV) | ~15.3–18.4 GiB / card | 3.61–3.68 GiB | 100% VRAM weights + pure-VRAM KV up to `950K`. |
| `Qwen4-35B-A3B` `Q8_0`, `TP=2` | ~21.6 GiB / card | 3.83 GB | 100% VRAM weights. |
| `Qwen3.8-Flash-Next` `IQ3_S`, `TP=2` | ~23.7 GiB / card | 5.87 GiB (`4.09 GiB` drop) | Ostinato hot experts + zero-copy `--cpu-moe-mmap`; `8.94 GiB` at `128K`. |
| `Qwen3.8-Flash-Next` `UD-Q4_K_XL`, `TP=2` | ~23.7 GiB / card | 6.75 GiB (`5.34 GiB` drop) | Zero-copy `--cpu-moe-mmap` (`-84%` to `-90%` vs. competitors), 0 swap, inside 64 GB DDR5. |
| `Qwen3.8-Flash-Next` `UD-Q5_K_XL`, `TP=2` | ~23.8 GiB / card | 6.75 GiB (`3.78 GiB` drop) | Pure dual-XTX; fits 100% in VRAM + 64 GB DDR5 via `--cpu-moe-mmap` (`-93%` vs. competitors). |
| `Qwen3.8-Flash-Next` `UD-Q6_K_XL`, `TP=2` | ~23.95 GiB / card | 6.75 GiB (`5.10 GiB` drop) | Opt-in `--nvme-moe` live Tier-4 NVMe P2P or `--cuda-moe` sidecar. |

`VmHWM` grows with context when KV pages spill to host DRAM (`35B` `UD-Q4_K_XL` stays flat at `3.61 GiB` even at `950K` in pure VRAM; `QFN IQ3_S` uses `8.94 GiB` at `128K`). Keep 4 GiB or more free host RAM for the OS and page cache; the pager auto-sizes its DRAM budget from `/proc/meminfo` `MemAvailable` and the launcher checks host RAM before opening model shards.

For the NVMe KV / session tiers (`--kv-auto <dir>`, `--kv-cache-dir <dir>`), use a dedicated `ext4` or `xfs` directory on a non-OS NVMe drive with at least 4 GiB free and working `O_DIRECT`. Both tiers are opt-in and off by default. `v0.3.0` includes `NV-KV+` batched window-union paging, MoE-first `3.0 GiB` auto KV-RAM partitioning, and configurable lazy auto-pruning (`--kv-disk-budget-gib`, default `128`; `--kv-ttl-days`, default `30`). For strict `HipFile` NVMe-to-GPU P2P DMA (optional; automatic `io_uring` fallback otherwise), install an AIS-capable `amdgpu-dkms` driver (e.g., `amdgpu/7.2.3` in `dkms status`, KFD AIS capability `0x40`, verified via `ais-check -v`) and set `options nvme_core multipath=N`.

### Not supported in `v0.6.0`

- WSL2.
- RDNA3 APUs (`gfx1103`, `gfx115x`).
- RDNA2 (`gfx103x`) and RDNA4 (`gfx120x`) as primary GPUs.
- Non-P2P `TP=2` all-reduce. `TP=2` requires working PCIe P2P `hipDeviceCanAccessPeer` + `hipDeviceEnablePeerAccess`; for non-P2P multi-GPU AMD rigs, use `gfx11-35b-tp1` + `--hip-moe` static expert sidecar instead.
- `--kv nvfp4` on QFN. QFN stays on `--kv int8` (or `fp16`); the engine rejects `--kv nvfp4` on QFN at startup.
- Standalone CUDA / NVIDIA-only execution (NVIDIA GPUs are supported only as an optional `--cuda-moe` static expert sidecar alongside primary RDNA3 GPU(s)).

## BIOS and kernel checklist for `TP=2`

`TP=2` requires PCIe peer-to-peer between the two cards. Check every item before building:

- **Above 4G Decoding:** Enabled.
- **Resizable BAR / Large BAR:** Enabled on both cards.
- **CSM:** Disabled.
- **PCIe slots:** Both GPUs in CPU-attached slots, not behind a chipset switch. On AM5 boards, attach both GPUs so their root ports allow P2P.
- **AM5 iGPU (`gfx1036`):** Disabled in firmware, or keep it invisible to HIP with `HIP_VISIBLE_DEVICES=0,1` (and/or pass `--device 0,1`).
- **Kernel command line:** include `iommu=pt` and `amdgpu.runpm=0`. Example GRUB line:

```sh
amdgpu.runpm=0 iommu=pt
```

Apply with your distro's GRUB mechanism, for example:

```sh
sudo sed -i 's/^GRUB_CMDLINE_LINUX_DEFAULT="/&amdgpu.runpm=0 iommu=pt /' /etc/default/grub
sudo update-grub
```

Then reboot and verify:

```sh
cat /proc/cmdline | tr ' ' '\n' | grep -E 'iommu=pt|amdgpu.runpm=0'
```

Verify peer access from both cards before running the engine:

```sh
rocm-smi --showtopo
```

Both cards should report `canAccessPeer` plus a non-zero P2P bandwidth. The engine's startup preflight tests `hipDeviceCanAccessPeer`/`hipDeviceEnablePeerAccess` in both directions and aborts before loading weights if P2P is unavailable.

## Build

Set `ROCM_PATH` to your ROCm installation, then run the build helper:

```sh
export ROCM_PATH=/opt/rocm
./tools/build_tp2_fast.sh                                  # default: QFN TP=2 -> build/gfx11-qfn-tp2
GX_BUILD_TARGET=gfx11-qfn-tp1 ./tools/build_tp2_fast.sh    # QFN TP=1 (single GPU) -> build/gfx11-qfn-tp1
GX_BUILD_TARGET=gfx11-35b-tp2 ./tools/build_tp2_fast.sh    # Qwen4-35B-A3B TP=2 -> build/gfx11-35b-tp2
GX_BUILD_TARGET=gfx11-35b-tp1 ./tools/build_tp2_fast.sh    # Qwen4-35B-A3B TP=1 -> build/gfx11-35b-tp1
GX_BUILD_TARGET=all ./tools/build_tp2_fast.sh              # serially build all primary targets
GPU_ARCH=gfx1100,gfx1101,gfx1102 ./tools/build_tp2_fast.sh # multi-arch offload
```

`GPU_ARCH` defaults to `gfx1100` and accepts a comma-separated list of `gfx1100`, `gfx1101`, `gfx1102`; any other arch is rejected.

Outputs (each with a `build/test_*` compatibility symlink used by `tools/commit_gate.sh`):

| `GX_BUILD_TARGET` | Compile-time spec | Binary (symlink) |
|---|---|---|
| unset / `qfn` / `gfx11-qfn-tp2` | `QfnSpec` | `build/gfx11-qfn-tp2` (`build/test_tp2_fast`) |
| `qfn_tp1` / `gfx11-qfn-tp1` | `Qfn_TP1_Spec` | `build/gfx11-qfn-tp1` (`build/test_qfn_tp1`) |
| `q4_35b_tp2` / `gfx11-35b-tp2` | `Qwen4_35B_TP2_Spec` | `build/gfx11-35b-tp2` (`build/test_q4_35b_tp2`) |
| `q4_35b_tp1` / `gfx11-35b-tp1` | `Qwen4_35B_TP1_Spec` | `build/gfx11-35b-tp1` (`build/test_q4_35b_tp1`) |

The equivalent direct compile for `35B` `TP=2` is:

```sh
R="${ROCM_PATH:-/opt/rocm}"
"$R/lib/llvm/bin/clang++" -O3 -std=c++20 -fno-omit-frame-pointer \
  -Wno-unused-parameter -Wno-unused-function -Wno-unused-result \
  --offload-arch=gfx1100 -march=x86-64-v3 \
  -DGX_MODEL_SPEC=Qwen4_35B_TP2_Spec -DGX_KACQ_ENABLE -I"$R/include" -I src \
  tests/test_tp2_fast.hip -o build/gfx11-35b-tp2 \
  -L"$R/lib" -lamdhip64 -lrocblas -lhipblaslt -Wl,-rpath,"$R/lib"
```

Use `-march=x86-64-v3`, **not** `-mavx512f ...`: the AVX-512 and AVX2 cold-MoE functions carry their own `target(...)` attributes, and compiling the whole binary with AVX-512 would emit instructions that fault (`SIGILL`) on non-AVX-512 CPUs. Replace `gfx1100` with `gfx1101` or `gfx1102` (or repeat `--offload-arch` for multiple targets) for other RDNA3 parts.

### Optional sidecar builds (HIP & CUDA)

Primary HIP binaries carry zero link-time dependency on either sidecar library and load them via `dlopen()` only when requested:

```sh
./tools/build_hip_moe.sh    # outputs build/libgx_hip_moe.so  (--hip-moe, non-P2P AMD sidecar)
./tools/build_cuda_moe.sh   # outputs build/libgx_cuda_moe.so (--cuda-moe, NVIDIA sidecar)
```

### Optional kernel tuning (NVMe P2P & low-jitter CPU-MoE)

- **Strict `HipFile` NVMe-to-GPU P2P:** Requires an AIS-capable `amdgpu-dkms` driver (e.g., `amdgpu/7.2.3` in `dkms status`, KFD AIS capability `0x40`, `ais-check -v` 4/4 `True`) and `options nvme_core multipath=N` in `/etc/modprobe.d/` + `update-initramfs`. Without this, `v0.3.0` falls back automatically to `IoUringBounceTransport`.
- **Low-jitter CPU-MoE (`nohz_full`):** On dedicated inference hosts, adding `nohz_full=1-7 rcu_nocbs=1-7 irqaffinity=0` (keeping CPU `C6` states enabled) reduces OS timer jitter on pinned CPU-MoE worker cores.

## Model selection and runtime flags

Model paths are passed with `--model <path>` at runtime. `--model` accepts a single `.gguf`, a shard-1 file (`*-00001-of-0000N.gguf`, auto-discovering shards `1..N`, up to 8 shards), or a model directory containing a unique main GGUF. If the PLE table (`per_layer_token_embd.weight`) is not in the main shard, a unique sibling `*ngram*.gguf` is auto-discovered; pass `--ngram <path>` to be explicit.

There is no runtime `--tp` flag: topology is a compile-time spec. Use `--device <id>` (`TP=1`) or `--device <id0,id1>` (`TP=2`) to choose GPUs, and `--threads <N>` to set the host thread count (default: one per physical core). `GX_TP1_DEV` remains a legacy fallback for `TP=1`. `GX_MODEL_S1`/`GX_MODEL_S2` remains an explicit two-shard env override, while `--pack` is disabled in public builds (exits `2` and prompts for `--model`).

## Verification

Run the built-in self-tests before benchmarking. Most selftests need no model weights:

```sh
./build/gfx11-qfn-tp2 --kv-guard-selftest                              # OS-drive / FS / O_DIRECT guard unit tests
./build/gfx11-qfn-tp2 --cpu-moe-selftest                               # AVX-512 vs GPU dot gate
GX_CPU_MOE_FORCE_AVX2=1 ./build/gfx11-qfn-tp2 --cpu-moe-selftest       # AVX2+FMA+F16C fallback gate
GX_CPU_MOE_NO_AVX512=1 GX_CPU_MOE_NO_AVX2=1 ./build/gfx11-qfn-tp2 --cpu-moe-selftest  # scalar fallback
./build/gfx11-qfn-tp2 --iq-kquant-selftest                             # native quant unit gate
./build/gfx11-qfn-tp2 --nvme-p2p-selftest /mnt/nvme_scratch/gfx11-kv   # 12/12 NVMe P2P & io_uring transport gate
./build/gfx11-qfn-tp2 --tok-selftest --model <shard1.gguf>
./build/gfx11-qfn-tp2 --model <shard1.gguf> --serve-selftest
./build/gfx11-qfn-tp2 --model <shard1.gguf> --batch-selftest           # B=4 mixed-DICE continuous batching gate
./build/gfx11-qfn-tp2 --model <shard1.gguf> --kv int8 --kv-nvme-selftest \
  --kv-cache-dir /mnt/nvme_scratch/gfx11-kv/selftest
# If build/libgx_hip_moe.so or build/libgx_cuda_moe.so is built:
./build/gfx11-35b-tp1 --hip-moe-selftest --hip-moe-device 1
./build/gfx11-qfn-tp2 --model <shard1.gguf> --cuda-moe --cuda-moe-selftest
```

Each prints `RESULT: PASS` / `RESULT: FAIL` (or `selftest rc=0`) and exits non-zero on failure. For `Qwen4-35B-A3B` builds, use the same flags on `./build/gfx11-35b-tp2` or `./build/gfx11-35b-tp1`. `tools/commit_gate.sh` runs the full 8-check pre-commit gate against `build/test_tp2_fast`.

To inspect the environment before loading weights, run the binary with `--help`, or start any command and read the `[preflight]` lines: each rank prints the HIP device, ISA, CUs/WGPs, free/total VRAM, and `LargeBAR` flag.

### Startup preflight (`gx_startup_preflight()`)

The engine checks, and aborts with a remediation message on any failure, before opening shards or uploading weights:

1. HIP device enumeration and visibility of at least `TP` devices; `--device` indices are in range and distinct for `TP=2`.
2. Device ISA is discrete `gfx1100`, `gfx1101`, or `gfx1102`. Integrated `gfx1036` iGPUs, APUs (`gfx1103`/`gfx115x`), and other ISAs are rejected.
3. For `TP=2`, bidirectional `hipDeviceCanAccessPeer` + `hipDeviceEnablePeerAccess`. The remediation lists Above 4G Decoding, ReBAR, `iommu=pt`, and CPU-attached slots.
4. A 64 KiB `hipHostMalloc` pinned-host probe; on failure it prints the current `ulimit -l` (`RLIMIT_MEMLOCK`) and how to raise it.

Separately, `--kv-auto`, `--kv-dram-only`, and `--kv-cache-dir` run the whole-disk OS-drive, filesystem, free-space, and `O_DIRECT` guards before any directory is created. `--kv-dram-only` and an explicit `--kv-dram-mib` also check `MemAvailable` against the requested DRAM budget plus a 2 GiB reserve.

## Troubleshooting

| Symptom | Likely cause | Check |
|---|---|---|
| `[preflight] this binary requires 2 RDNA3 dGPU(s)`, `found N` | Second card not visible, or iGPU is device 0 | `HIP_VISIBLE_DEVICES=0,1`, disable the iGPU in firmware, or pass `--device 0,1` |
| `[preflight] HIP device N is an integrated Radeon iGPU (gfx1036...)` | iGPU not hidden | Disable it in BIOS or `HIP_VISIBLE_DEVICES=0,1` |
| `[preflight] TP=2 PCIe peer-to-peer access unavailable` | P2P not enabled or GPUs behind a switch | Above 4G Decoding, ReBAR, `iommu=pt`, CPU-attached slots; verify `rocm-smi --showtopo` |
| `[preflight] hipHostMalloc pinned-host allocation failed` | `ulimit -l` too low | `ulimit -l unlimited` or set `memlock unlimited` in `/etc/security/limits.conf` |
| `error: missing required --model <path-to-gguf>` | No model argument | Pass `--model <shard1.gguf>`, a `.gguf`, or a model directory |
| `too many shards (N, max 8)` | GGUF has more than 8 shards | Supported checkpoints have 2–6 shards; verify the directory holds one model |
| `no PLE table ... pass --ngram <path-to-ngram.gguf>` | PLE shard separate and not sibling-named `*ngram*.gguf` | Pass `--ngram` explicitly |
| `--kv nvfp4 is only supported on Qwen4-35B` | `--kv nvfp4` on a QFN build | Use `--kv int8` on QFN |
| `--kv-dram-only requires --kv int8 or --kv nvfp4` | `--kv fp16` (or no `--kv`) with pager flags | Pass `--kv int8` or `--kv nvfp4` |
| `--kv-dram-only and --kv-auto/--kv-nvme-tier are mutually exclusive` | Both pager modes selected | Pick one |
| `insufficient host RAM: requested ... + 2048.0 MiB reserve` | `--kv-dram-mib` / `--kv-dram-only` budget too large | Lower `--max-context` or `--kv-dram-mib`, close other processes, or use `--kv-auto` |
| `[kv-t3] unsafe dir` / `[kv-nvme] unsafe dir` | Path resolves to `/`, `/boot`, `/boot/efi`, a partition of the OS whole disk, a forbidden filesystem, or contains `..` | Use a dedicated directory on a non-OS `ext4`/`xfs` NVMe; see [USAGE.md](USAGE.md#nvme-kv-safety) |
| `O_DIRECT preflight failed` | Filesystem rejects 4 KiB `O_DIRECT` writes (e.g. `tmpfs`, `FUSE`, overlay) | Stage the KV directory on a dedicated `ext4`/`xfs` block filesystem |
| `[kv-nvme] disabled: ...` or `serve: kv cache disabled` | KV store refused its directory or ran out of RAM for its buffers | Read the preceding `[kv-nvme]` line; check filesystem, permissions, and free RAM |
| `--gdn-i8 is not yet wired for --serve / --kv-cache-dir` | Unsupported flag combination | Drop `--gdn-i8` with `--serve` or `--kv-cache-dir` |
| `--spec must be 0..7` (QFN) / `0..15` (35B) | Speculation depth out of range | QFN `K <= 7` (`kMaxT=8`), `35B` `K <= 15` (`kMaxT=16`) |
| `max_tokens too large` | Request exceeds `32768` | Lower `max_tokens` |
| `prompt+max_tokens exceeds the KV capacity` | `--max-context` too small for the request | Raise `--max-context` or lower `max_tokens` |
| `[kv-t3] ... I/O error errno=110` | Pager watchdog timed out waiting for the NVMe backing file | Check disk health and load; raise `GX_KV_T3_TIMEOUT_US` only if the disk is known slow |
| Decode slower than expected | CPU offload on a non-AVX-512 CPU, PCIe x4 slots, or DRAM spill to a slow drive | Check `lscpu` flags, `lspci -vv` link width, and `/health` `kv_tier3` counters |
| `SIGILL` on a non-AVX-512 CPU | Binary built with `-mavx512*` instead of `-march=x86-64-v3` | Rebuild with `./tools/build_tp2_fast.sh`; run `GX_CPU_MOE_NO_AVX512=1 ... --cpu-moe-selftest` |
