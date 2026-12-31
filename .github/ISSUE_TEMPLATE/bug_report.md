---
name: Bug report
about: Report a reproducible defect in gfx11-engine v0.6.0
title: ""
labels: ""
assignees: ""
---

## Environment

- **gfx11-engine commit / tag:** (output of `git rev-parse --short HEAD` or release tag, e.g. `v0.6.0`)
- **Build target:** `gfx11-qfn-tp2` / `gfx11-qfn-tp1` / `gfx11-35b-tp2` / `gfx11-35b-tp1`
- **Build command and variables:** `ROCM_PATH`, `GPU_ARCH`, `GX_BUILD_TARGET`
- **GPU(s):** model and `gfx` target (`gfx1100` / `gfx1101` / `gfx1102`), VRAM size, PCIe link, ReBAR state
- **CPU:** model, AVX-512 yes/no, physical core count
- **RAM:** total; free at launch
- **OS / kernel:**
- **ROCm version:**
- **Kernel cmdline:** output of `cat /proc/cmdline`

## Model and configuration

- **`--model` path:**
- **Quant:** `UD-Q4_K_XL` / `UD-Q5_K_XL` / `UD-Q6_K_XL` / `Q8_0` / `IQ3_S` / `Q2_0`
- **KV mode:** `fp16` / `int8` / `nvfp4`
- **KV pager:** off / `--kv-auto <dir>` / `--kv-nvme-tier <dir>` / `--kv-dram-only`; `--kv-resident`, `--kv-dram-mib` if set
- **Session store:** off / `--kv-cache-dir <dir>`; `--kv-ram-cache-*`, `--kv-cache-slots` if set
- **Speculative / Vision / Batching / v0.6.0 flags:** `--spec N`, `--dflash2`, `--ddtree`, `--mmproj`, `--vision-residency`, `--ostinato`, `--max-batch N`, `--prefix-cache-nvme`, `--cuda-moe`, `--hip-moe`, `--nvme-moe`, `--kv-dc-box`, `--cpu-moe-mmap`, sampling flags
- **Full command line (with any personal paths redacted):**

```sh
```

## What happened

A clear description of the failure. Include exact error text (copy all `!! [preflight]`, `[kv-t3]`, `[kv-nvme]`, or `[model]` lines) and the exit code.

## What you expected

## Reproduction steps

1.
2.
3.

## Evidence

- [ ] Startup log from the process (include the `[preflight]` and pager/session-store init lines)
- [ ] Output of `dmesg | tail -n 50` (look for `GCVM` / `amdgpu` lines)
- [ ] `/health` JSON if the HTTP server was running (especially `kv_cache` and `kv_tier3`)
- [ ] Self-test results (`--kv-guard-selftest`, `--cpu-moe-selftest`, `--iq-kquant-selftest`, `--nvme-p2p-selftest`, `--serve-selftest`, `--batch-selftest`, `--kv-nvme-selftest`, `--cuda-moe-selftest`, `--hip-moe-selftest`)
- [ ] `rocm-smi --showtopo` output for `TP=2` peer-access issues
- [ ] `cat /proc/self/status | grep -E 'VmHWM|RssAnon|RssFile'` (if memory related)

## Additional notes

Architecture, distro, or configuration details that differ from the documented `v0.6.0` assumptions.
