# Contributing

This repository is a personal project released as-is under MIT. There is no support SLA, and issues or pull requests are not guaranteed to be triaged or merged. If you open a bug report, use the template in `.github/ISSUE_TEMPLATE/bug_report.md` and include the environment block, exact command line, and raw error output.

## Scope

`v0.6.0` supports Linux + ROCm on RDNA3 discrete GPUs (`gfx1100`, `gfx1101`, `gfx1102`) plus optional static expert sidecars (`--cuda-moe` for NVIDIA GPUs and `--hip-moe` for secondary non-P2P AMD RDNA3 GPUs), running `Qwen4-35B-A3B` (`TP=1`/`TP=2`, incl. UD3.5 & `--mmproj` vision) and `Qwen3.8-Flash-Next` (`TP=1`/`TP=2`) as listed in the README. Out of scope for `v0.6.0`: WSL2, RDNA3 APUs (`gfx1103`, `gfx115x`), RDNA2/RDNA4, non-P2P `TP=2` all-reduce, standalone CUDA, and `--kv nvfp4` on QFN.

## Building and testing

Follow [docs/SETUP.md](docs/SETUP.md). Build all three targets with `GX_BUILD_TARGET=all ./tools/build_tp2_fast.sh` (or the single target you are touching), then run the self-tests that cover your area:

```sh
./build/gfx11-qfn-tp2 --kv-guard-selftest
./build/gfx11-qfn-tp2 --cpu-moe-selftest
GX_CPU_MOE_FORCE_AVX2=1 ./build/gfx11-qfn-tp2 --cpu-moe-selftest
GX_CPU_MOE_NO_AVX512=1 GX_CPU_MOE_NO_AVX2=1 ./build/gfx11-qfn-tp2 --cpu-moe-selftest
./build/gfx11-qfn-tp2 --iq-kquant-selftest
./build/gfx11-qfn-tp2 --nvme-p2p-selftest /path/to/kv/selftest
./build/gfx11-qfn-tp2 --model <shard1.gguf> --tok-selftest
./build/gfx11-qfn-tp2 --model <shard1.gguf> --serve-selftest
./build/gfx11-qfn-tp2 --model <shard1.gguf> --batch-selftest
./build/gfx11-qfn-tp2 --model <shard1.gguf> --kv int8 --kv-nvme-selftest \
  --kv-cache-dir /path/to/kv/selftest
# Optional sidecars (when built):
./build/gfx11-qfn-tp2 --model <shard1.gguf> --cuda-moe --cuda-moe-selftest
./build/gfx11-35b-tp1 --model <shard1.gguf> --hip-moe --hip-moe-selftest
```

For the full pre-commit gate, follow [AGENTS.md §3](AGENTS.md#3-mandatory-pr-and-commit-verification-gates): `env -u GX_MODEL_S1 -u GX_MODEL_S2 ./tools/commit_gate.sh` must report `ALL 8 CHECKS PASS`, the register-spill baseline must stay at `SPILL_SUM == 82` per binary with zero new spills, and the `objdump -d` audit must report `STRAY_NON_AVX512_SYMS == 0`.

If your change affects kernels or sampling, include the exact before/after outputs demonstrating 0-ULP greedy parity and fixed-seed `DICE` lossless checks (`DIFF=0` against `--spec 0`), plus any `dmesg` GCVM delta (must be zero new lines).

## Code style

- C++20, header-first like the existing `src/` tree.
- Keep changes small and local. Do not reformat unrelated code.
- No new runtime dependencies beyond ROCm/HIP and the C++ standard library. The Linux `io_uring` path is zero-dependency by design.
- Respect the invariants and settled dead ends in [AGENTS.md](AGENTS.md); re-proposing a measured dead end without new evidence will be ignored.
- Never commit personal machine paths, model files, or benchmark logs.

## Licensing

By contributing, you agree that your contribution is licensed under the MIT License in [LICENSE](LICENSE). Quantization formats and reference material are credited in [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
