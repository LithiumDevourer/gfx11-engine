// src/kernels/gemv_ref.hip — reference (correctness-first) dequant-row and quant GEMV kernels.
//
// Header-only on purpose: the §44.1 tree keeps its kernels as headers the tests include (see
// src/kernels/megakernel_decode.hpp), so a test .hip can pick exactly the kernels it needs.
//
// This is the ORACLE reference path: exact FP32 accumulation, no int8 activation images, no
// fused shortcuts. §44.5 replaces the GEMV with the TP2/Peer-Read fast path; nothing here is
// meant to be fast, only to be right — tests/test_quant_all.hip proves bit-exactness of the
// dequantiser against Strata's own dequant.cpp and <1e-6 relative agreement of the GEMV.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdint>

#include "common/quant_all.hpp"
#include "kernels/kacq_s50.cuh"

namespace gx {

#define GX_HIP_CHECK(call)                                                                       \
    do {                                                                                         \
        hipError_t gx_e_ = (call);                                                               \
        if (gx_e_ != hipSuccess) {                                                               \
            std::fprintf(stderr, "HIP error %s at %s:%d -> %s\n", #call, __FILE__, __LINE__,      \
                         hipGetErrorString(gx_e_));                                              \
            return false;                                                                        \
        }                                                                                        \
    } while (0)

// ---- one row, dequantised ---------------------------------------------------------------
template <uint32_t T>
__global__ void dequant_row_kernel(const uint8_t* __restrict__ src, float* __restrict__ dst,
                                  int64_t n) {
    GX_KACQ();
    constexpr int BE = QT<T>::kBE, BB = QT<T>::kBB;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < n;
         i += (int64_t)gridDim.x * blockDim.x) {
        dst[i] = QT<T>::elem(src + (i / BE) * BB, (int)(i % BE));
    }
}

inline bool dequant_row_gpu(uint32_t type, const void* d_src_row, float* d_dst, int64_t n,
                            hipStream_t stream = nullptr) {
    const int64_t want = (n + 255) / 256;
    const int blocks = (int)(want > 1024 ? 1024 : (want < 1 ? 1 : want));
    const uint8_t* s = (const uint8_t*)d_src_row;
    switch (type) {
        case kT_F32: dequant_row_kernel<kT_F32><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_F16: dequant_row_kernel<kT_F16><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_BF16: dequant_row_kernel<kT_BF16><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q4_0: dequant_row_kernel<kT_Q4_0><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q4_1: dequant_row_kernel<kT_Q4_1><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q5_0: dequant_row_kernel<kT_Q5_0><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q8_0: dequant_row_kernel<kT_Q8_0><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_IQ4_NL:
            dequant_row_kernel<kT_IQ4_NL><<<blocks, 256, 0, stream>>>(s, d_dst, n);
            break;
        case kT_Q2_0: dequant_row_kernel<kT_Q2_0><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q2_K: dequant_row_kernel<kT_Q2_K><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q3_K: dequant_row_kernel<kT_Q3_K><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q4_K: dequant_row_kernel<kT_Q4_K><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q5_K: dequant_row_kernel<kT_Q5_K><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_Q6_K: dequant_row_kernel<kT_Q6_K><<<blocks, 256, 0, stream>>>(s, d_dst, n); break;
        case kT_IQ2_XXS:
            dequant_row_kernel<kT_IQ2_XXS><<<blocks, 256, 0, stream>>>(s, d_dst, n);
            break;
        case kT_IQ2_XS:
            dequant_row_kernel<kT_IQ2_XS><<<blocks, 256, 0, stream>>>(s, d_dst, n);
            break;
        case kT_IQ1_S:
            dequant_row_kernel<kT_IQ1_S><<<blocks, 256, 0, stream>>>(s, d_dst, n);
            break;
        case kT_IQ4_XS:
            dequant_row_kernel<kT_IQ4_XS><<<blocks, 256, 0, stream>>>(s, d_dst, n);
            break;
        case kT_MXFP4:
            dequant_row_kernel<kT_MXFP4><<<blocks, 256, 0, stream>>>(s, d_dst, n);
            break;
        case kT_NVFP4:
            dequant_row_kernel<kT_NVFP4><<<blocks, 256, 0, stream>>>(s, d_dst, n);
            break;
        default: {
            std::fprintf(stderr, "dequant_row_gpu: unsupported type %u\n", type);
            return false;
        }
    }
    return hipSuccess == hipGetLastError();
}

// ---- GEMV: y[m] (+)= dot( dequant(row m), x ) ---------------------------------------------
// One warp per row, 8 warps per block. Per-lane FP32 accumulation then a warp reduction: the
// sum order differs from the host reference, so the test uses a relative tolerance, not bit
// equality (bit equality is asserted for the dequantiser, which has an exact order).
template <uint32_t T>
__device__ __forceinline__ float dot_row_dev(const uint8_t* __restrict__ row,
                                            const float* __restrict__ x, int64_t K) {
    constexpr int BE = QT<T>::kBE, BB = QT<T>::kBB;
    const int lane = (int)(threadIdx.x & 31u);
    float acc = 0.0f;
    const int64_t nb = K / BE;
    if (BE == 1) {
        // bf16 / f16 / f32 rows (one scalar per "block"). All 32 lanes stripe the row instead of
        // only lane 0: consecutive lanes read consecutive scalars, so each step is one coalesced
        // 64 B (bf16) segment. §44.6 Step 1 - this alone was a 32x lane-starvation bug.
        for (int64_t b = (int64_t)lane; b < nb; b += 32) acc += QT<T>::elem(row + b * BB, 0) * x[b];
    } else {
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* blk = row + b * BB;
            const int64_t o = b * BE;
            for (int j = lane; j < BE; j += 32) acc += QT<T>::elem(blk, j) * x[o + j];
        }
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_down(acc, off);
    return acc;
}

template <uint32_t T>
__global__ void gemv_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                            float* __restrict__ y, int64_t M, int64_t K, int64_t rb, int accum) {
    GX_KACQ();
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int64_t m = (int64_t)warp;
    if (m >= M) return;
    const float d = dot_row_dev<T>(W + m * rb, x, K);
    if ((threadIdx.x & 31u) == 0u) {
        if (accum) y[m] += d;
        else y[m] = d;
    }
}

inline bool gemv_quant(uint32_t type, const void* d_W, const float* d_x, float* d_y, int64_t M,
                       int64_t K, int accum = 0, hipStream_t stream = nullptr) {
    const int64_t rb = row_bytes(type, K);
    if (rb <= 0) {
        std::fprintf(stderr, "gemv_quant: type %u cannot tile K=%lld\n", type, (long long)K);
        return false;
    }
    const int64_t warps = M;
    const int64_t threads = warps * 32;
    const int64_t blocks64 = (threads + 255) / 256;
    if (blocks64 > 2147483000LL) {
        std::fprintf(stderr, "gemv_quant: grid too large (%lld blocks)\n", (long long)blocks64);
        return false;
    }
    const int blocks = (int)blocks64;
    const uint8_t* W = (const uint8_t*)d_W;
    switch (type) {
        case kT_F32:
            gemv_kernel<kT_F32><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_F16:
            gemv_kernel<kT_F16><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_BF16:
            gemv_kernel<kT_BF16><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q4_0:
            gemv_kernel<kT_Q4_0><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q4_1:
            gemv_kernel<kT_Q4_1><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q5_0:
            gemv_kernel<kT_Q5_0><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q8_0:
            gemv_kernel<kT_Q8_0><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_IQ4_NL:
            gemv_kernel<kT_IQ4_NL><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q2_0:
            gemv_kernel<kT_Q2_0><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q2_K:
            gemv_kernel<kT_Q2_K><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q3_K:
            gemv_kernel<kT_Q3_K><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q4_K:
            gemv_kernel<kT_Q4_K><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q5_K:
            gemv_kernel<kT_Q5_K><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_Q6_K:
            gemv_kernel<kT_Q6_K><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_IQ2_XXS:
            gemv_kernel<kT_IQ2_XXS><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_IQ2_XS:
            gemv_kernel<kT_IQ2_XS><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_IQ1_S:
            gemv_kernel<kT_IQ1_S><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_IQ4_XS:
            gemv_kernel<kT_IQ4_XS><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_MXFP4:
            gemv_kernel<kT_MXFP4><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        case kT_NVFP4:
            gemv_kernel<kT_NVFP4><<<blocks, 256, 0, stream>>>(W, d_x, d_y, M, K, rb, accum);
            break;
        default: {
            std::fprintf(stderr, "gemv_quant: unsupported type %u\n", type);
            return false;
        }
    }
    return hipSuccess == hipGetLastError();
}

}  // namespace gx
