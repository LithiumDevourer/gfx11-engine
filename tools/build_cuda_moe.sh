#!/usr/bin/env bash
# tools/build_cuda_moe.sh — Fast ~3-second builder for build/libgx_cuda_moe.so + build/test_cu_moe_standalone
# Supports:
#   1) Pre-compiled src/cuda/cu_moe_kernels_ptx.h (zero nvcc / zero CUDA toolkit needed on rig!)
#   2) Recompiling src/cuda/cu_moe_kernels.cu -> PTX if nvcc or nvptx-capable clang++ is present
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p build

PTX_H="src/cuda/cu_moe_kernels_ptx.h"
if [ "${GX_CU_REBUILD_PTX:-0}" = "1" ] || [ ! -f "$PTX_H" ]; then
    if command -v nvcc >/dev/null 2>&1; then
        echo "[cuda-moe] compiling sm_89 PTX via nvcc..."
        nvcc -O3 -arch=sm_89 -ptx --ptxas-options=-v src/cuda/cu_moe_kernels.cu -o build/cu_moe_kernels.ptx
    elif command -v clang++ >/dev/null 2>&1; then
        echo "[cuda-moe] compiling sm_89 PTX via clang++..."
        clang++ -x cuda --cuda-device-only -S -O3 -std=c++20 --cuda-gpu-arch=sm_89 -nocudainc -nocudalib \
            src/cuda/cu_moe_kernels.cu -o build/cu_moe_kernels.ptx
    else
        echo "ERROR: neither $PTX_H nor nvcc/clang++ found" >&2
        exit 2
    fi
    python3 -c '
import sys
ptx = open("build/cu_moe_kernels.ptx", "r", encoding="utf-8").read()
with open("src/cuda/cu_moe_kernels_ptx.h", "w", encoding="utf-8") as f:
    f.write("#pragma once\nstatic const char kCuMoeKernelsPtx[] = R\"PTX(\n")
    f.write(ptx)
    f.write("\n)PTX\";\n")
'
fi

echo "[cuda-moe] building build/libgx_cuda_moe.so..."
g++ -O3 -std=c++20 -shared -fPIC -Wall -Wextra -Isrc -Isrc/cuda \
    src/cuda/cu_moe_pool.cpp -ldl -lpthread -o build/libgx_cuda_moe.so

if [ -f tests/test_cu_moe_standalone.cpp ]; then
    echo "[cuda-moe] building build/test_cu_moe_standalone..."
    g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Isrc -Isrc/cuda \
        tests/test_cu_moe_standalone.cpp -ldl -lpthread -lm -o build/test_cu_moe_standalone
fi

echo "[cuda-moe] checking ldd (zero libcudart/libcuda link deps):"
ldd build/libgx_cuda_moe.so | grep -E "cuda|cudart" && { echo "ERROR: unexpected cuda link dep!"; exit 1; } || echo "  ldd clean (dlopen-only)"
ls -lh build/libgx_cuda_moe.so build/test_cu_moe_standalone 2>/dev/null || true
