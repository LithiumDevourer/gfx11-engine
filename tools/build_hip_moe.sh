#!/usr/bin/env bash
# tools/build_hip_moe.sh — Build build/libgx_hip_moe.so (AMD HIP non-P2P static expert sidecar)
# and build/test_cu_moe_standalone (shared 45/45 0-ULP standalone parity & BW test).
#
# Multi-arch by default (gfx1100,gfx1101,gfx1102); override with e.g.
#   GX_HIP_MOE_ARCHS="gfx1100,gfx1030,gfx1201" ./tools/build_hip_moe.sh
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p build

# Discover ROCm toolchain (matching tools/build_tp2_fast.sh; prefer ROCm 10.2 clang++)
ROCM="${ROCM_PATH:-}"
if [ -z "$ROCM" ]; then
    if [ -x /opt/rocm/core-10.2/lib/llvm/bin/clang++ ]; then
        ROCM="/opt/rocm/core-10.2"
    elif [ -x /opt/rocm/lib/llvm/bin/clang++ ]; then
        ROCM="/opt/rocm"
    else
        echo "ERROR: ROCm clang++ not found (set ROCM_PATH)" >&2
        exit 2
    fi
fi
CLANG="$ROCM/lib/llvm/bin/clang++"
if [ ! -x "$CLANG" ]; then
    echo "ERROR: missing $CLANG" >&2
    exit 2
fi

ARCHS="${GX_HIP_MOE_ARCHS:-${GPU_ARCH:-gfx1100,gfx1101,gfx1102}}"
OFFLOAD_FLAGS=()
IFS=',' read -ra ARCH_LIST <<< "$ARCHS"
for a in "${ARCH_LIST[@]}"; do
    a="${a// /}"
    [ -n "$a" ] && OFFLOAD_FLAGS+=("--offload-arch=$a")
done

echo "[hip-moe] building build/libgx_hip_moe.so (${OFFLOAD_FLAGS[*]}) via $CLANG..."
"$CLANG" -x hip -O3 -std=c++20 -shared -fPIC -fvisibility=hidden \
    -march=x86-64-v3 -fno-omit-frame-pointer \
    -Wall -Wextra -Wno-unused-parameter -Wno-unused-function -Wno-unused-result \
    "${OFFLOAD_FLAGS[@]}" -Isrc -Isrc/cuda -I"$ROCM/include" \
    src/hip_sidecar/hip_moe_pool.hip -o build/libgx_hip_moe.so \
    -L"$ROCM/lib" -lamdhip64 -Wl,-rpath,"$ROCM/lib"

if [ -f tests/test_cu_moe_standalone.cpp ]; then
    echo "[hip-moe] building build/test_cu_moe_standalone..."
    g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Isrc -Isrc/cuda \
        tests/test_cu_moe_standalone.cpp -ldl -lpthread -lm -o build/test_cu_moe_standalone
fi

echo "[hip-moe] checking ldd (zero cuda/cudart/core-10.0/core-10.1 deps):"
ldd build/libgx_hip_moe.so | grep -E "cuda|cudart|core-10\.0|core-10\.1" && {
    echo "ERROR: unexpected link dep in libgx_hip_moe.so!" >&2
    exit 1
} || echo "  ldd clean"

ls -lh build/libgx_hip_moe.so build/test_cu_moe_standalone 2>/dev/null || true
