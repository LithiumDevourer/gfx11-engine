#!/usr/bin/env bash
# Build gfx11-engine binaries with auto-detected ROCm clang++ (portable RDNA3 dGPU release build).
#
# Usage:
#   ./tools/build_tp2_fast.sh                             # default: gfx11-qfn-tp2 (+ test_tp2_fast symlink)
#   GX_BUILD_TARGET=gfx11-35b-tp2 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=gfx11-35b-tp1 ./tools/build_tp2_fast.sh
#   GX_BUILD_TARGET=all ./tools/build_tp2_fast.sh         # serially builds all 3 binaries
#   GPU_ARCH=gfx1100,gfx1101,gfx1102 ./tools/build_tp2_fast.sh
#   ROCM_PATH=/opt/rocm ./tools/build_tp2_fast.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

ROCM="${ROCM_PATH:-/opt/rocm}"
CLANG=""
for cand in "$ROCM/lib/llvm/bin/clang++" "$ROCM/llvm/bin/clang++"; do
  if [ -x "$cand" ]; then
    CLANG="$cand"
    break
  fi
done
if [ -z "$CLANG" ]; then
  echo "error: ROCm clang++ not found under ROCM_PATH='$ROCM'" >&2
  echo "  checked: $ROCM/lib/llvm/bin/clang++ and $ROCM/llvm/bin/clang++" >&2
  echo "  fix: install ROCm or export ROCM_PATH=/path/to/rocm" >&2
  exit 2
fi

GPU_ARCH_CSV="${GPU_ARCH:-gfx1100}"
OFFLOAD_FLAGS=()
IFS=',' read -r -a _arches <<< "$GPU_ARCH_CSV"
for arch in "${_arches[@]}"; do
  arch="${arch//[[:space:]]/}"
  [ -z "$arch" ] && continue
  case "$arch" in
    gfx1100|gfx1101|gfx1102)
      OFFLOAD_FLAGS+=("--offload-arch=$arch")
      ;;
    *)
      echo "error: unsupported GPU_ARCH '$arch' (supported RDNA3 dGPUs: gfx1100, gfx1101, gfx1102)" >&2
      exit 2
      ;;
  esac
done
if [ "${#OFFLOAD_FLAGS[@]}" -eq 0 ]; then
  echo "error: GPU_ARCH is empty (default: gfx1100)" >&2
  exit 2
fi

mkdir -p build

build_one() {
  local target="$1"
  local out=""
  local compat=""
  local spec_flags=()
  case "$target" in
    qfn|gfx11-qfn-tp2)
      out="build/gfx11-qfn-tp2"
      compat="build/test_tp2_fast"
      spec_flags=(-DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    q4_35b_tp2|gfx11-35b-tp2)
      out="build/gfx11-35b-tp2"
      compat="build/test_q4_35b_tp2"
      spec_flags=(-DGX_MODEL_SPEC=Qwen4_35B_TP2_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    q4_35b_tp1|gfx11-35b-tp1)
      out="build/gfx11-35b-tp1"
      compat="build/test_q4_35b_tp1"
      spec_flags=(-DGX_MODEL_SPEC=Qwen4_35B_TP1_Spec -DGX_KACQ_ENABLE -I"$ROCM/include")
      ;;
    *)
      echo "unknown GX_BUILD_TARGET: $target (expected: qfn|gfx11-qfn-tp2, q4_35b_tp2|gfx11-35b-tp2, q4_35b_tp1|gfx11-35b-tp1, or all)" >&2
      exit 2
      ;;
  esac

  echo "building $out (arch=$GPU_ARCH_CSV, rocm=$ROCM, host=-march=x86-64-v3)..."
  "$CLANG" -O3 -std=c++20 -fno-omit-frame-pointer \
    -Wno-unused-parameter -Wno-unused-function -Wno-unused-result \
    "${OFFLOAD_FLAGS[@]}" -march=x86-64-v3 -I src \
    "${spec_flags[@]}" \
    tests/test_tp2_fast.hip -o "$out" \
    -L"$ROCM/lib" -lamdhip64 -lrocblas -lhipblaslt -Wl,-rpath,"$ROCM/lib"
  ln -sfn "$(basename "$out")" "$compat"
  echo "built: $out (symlink: $compat) $(stat -c %y "$out")"
}

TARGET="${GX_BUILD_TARGET:-qfn}"
if [ "$TARGET" = "all" ]; then
  build_one gfx11-qfn-tp2
  build_one gfx11-35b-tp2
  build_one gfx11-35b-tp1
else
  build_one "$TARGET"
fi
