// src/vision/qwen4_vit_hip.hip — RDNA3 (gfx1100/1101/1102) Zero-Spill Vision Encoder Kernels
//
// Implements the complete Qwen4-35B-A3B / Qwen3.8-Flash-Next (Qwen3-VL ViT) GPU pipeline:
//   - On-GPU weight unpackers into F16 (__half): BF16, F32, Q8_0 (34 B/32), MXFP4 (17 B/32)
//   - Activation F32 -> F16 converter
//   - K-tail-safe RDNA3 16x16x16 Wave32 WMMA GEMM (handles K=4304 = 16*269, k_u4=538 % 4 == 2!)
//     with fused epilogues: plain+bias (0), bias+residual (1), bias+gelu_pytorch_tanh (2),
//     bias+cancellation-safe erff/erfcf GELU (3), emitting FP32 or directly FP16
//   - Exact FP32 two-pass LayerNorm (eps=1e-6) with shared-memory binary-tree reduction
//   - 48x48 endpoint-aligned bilinear pos_embed addition (linspace(0, 47, grid))
//   - 2D ViT rotate_half RoPE on fused [Q, K, V] (head_dim=72, rot_dim=36, theta=10000)
//   - Unmasked bidirectional multi-image cu_seqlens FlashAttention-2 (head_dim=72, pure FP32
//     registers, 1 wave32 per query row, 0 dynamic register indexing, 0 spills, 18 KB LDS)
//
// Hard ISA invariants (verified via tools/readelf_desc.py):
//   - 0 VGPR spills and 0 private segment bytes across ALL k_vit_* kernels
//   - max_lds <= 55,296 B (WMMA: 24,576 B; FlashAttention: 18,464 B)
//   - 0 AMDGPUPromoteAlloca (zero runtime-indexed local register arrays)
//   - 0 grid arrival barriers (GUARDRAILS §1.3)
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>

#include "kernels/kacq_s50.cuh"
#include "vision/vis_types.hpp"

namespace gx {
namespace vis {

using v16f16_vit = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_vit  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v16f16_vit vit_u4x2_to_v16f16(uint4 lo, uint4 hi) {
    v16f16_vit out;
    uint4 pair[2] = {lo, hi};
    __builtin_memcpy(&out, pair, 32);
    return out;
}

// Pure-arithmetic OCP MXFP4 E2M1 nibble decode scaled by 2x (exact GGML kvalues_mxfp4[16]).
// Zero array indexing -> zero AMDGPUPromoteAlloca risk (GUARDRAILS §1.13).
__device__ __forceinline__ float vit_mxfp4_nibble_2x(uint32_t q) {
    const uint32_t sign = (q >> 3) & 1u;
    const uint32_t mag  = q & 7u;
    const uint32_t e    = mag >> 1;
    const uint32_t m    = mag & 1u;
    const uint32_t v    = (e == 0u) ? m : ((2u + m) << (e - 1u));
    const float fv      = static_cast<float>(v);
    return sign ? -fv : fv;
}

// Exact GGML ggml_e8m0_to_fp32_half(uint8_t x) = 0.5f * 2^(x - 127).
__device__ __forceinline__ float vit_e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    float f;
    __builtin_memcpy(&f, &bits, 4);
    return f;
}

// ============================================================================
// 1. On-GPU Weight Unpackers -> F16 (__half) & Activation F32 -> F16
// ============================================================================

// Safe both out-of-place and in-place (dst == reinterpret_cast<__half*>(src); no __restrict__ UB).
__global__ void __launch_bounds__(256, 4)
k_vit_unpack_bf16_to_f16(const uint16_t* src,
                         __half* dst,
                         int64_t n) {
    GX_KACQ();
    const int64_t base = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int64_t i = base + u;
        if (i < n) {
            const uint32_t bits = static_cast<uint32_t>(src[i]) << 16;
            float f;
            __builtin_memcpy(&f, &bits, 4);
            dst[i] = __float2half_rn(f);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_vit_unpack_f32_to_f16(const float* __restrict__ src,
                        __half* __restrict__ dst,
                        int64_t n) {
    GX_KACQ();
    const int64_t base = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int64_t i = base + u;
        if (i < n) {
            dst[i] = __float2half_rn(src[i]);
        }
    }
}

__global__ void __launch_bounds__(256, 4)
k_vit_f32_to_f16(const float* __restrict__ src,
                 __half* __restrict__ dst,
                 int64_t n) {
    GX_KACQ();
    const int64_t base = (static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x) * 4;
#pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int64_t i = base + u;
        if (i < n) {
            dst[i] = __float2half_rn(src[i]);
        }
    }
}

// Q8_0: 34 B per 32 elements ([0..1] f16 scale d, [2..33] int8_t qs[32]).
// Byte-level unaligned-safe scale load (34 % 4 == 2; GUARDRAILS §1.10 & §1.15).
// 1 Wave32 per block (8 blocks per 256-thread WG).
__global__ void __launch_bounds__(256, 4)
k_vit_dequant_q8_0_to_f16(const uint8_t* __restrict__ src,
                          __half* __restrict__ dst,
                          int64_t n_blocks) {
    GX_KACQ();
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    if (b >= n_blocks) return;

    const uint8_t* bp = src + b * 34;
    int d_bits = 0;
    if (lane == 0) {
        d_bits = static_cast<int>(static_cast<uint16_t>(bp[0]) |
                                  (static_cast<uint16_t>(bp[1]) << 8));
    }
    d_bits = __shfl(d_bits, 0);
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(d_bits)));
    const int8_t q = static_cast<int8_t>(bp[2 + lane]);
    dst[b * 32 + lane] = __float2half_rn(d * static_cast<float>(q));
}

// MXFP4 (GGML type 39): 17 B per 32 elements ([0] uint8_t e, [1..16] uint8_t qs[16]).
// Low nibbles -> elems [0..15], high nibbles -> elems [16..31].
// 1 Wave32 per block (8 blocks per 256-thread WG).
__global__ void __launch_bounds__(256, 4)
k_vit_dequant_mxfp4_to_f16(const uint8_t* __restrict__ src,
                           __half* __restrict__ dst,
                           int64_t n_blocks) {
    GX_KACQ();
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 8 + wid;
    if (b >= n_blocks) return;

    const uint8_t* bp = src + b * 17;
    int e_byte = 0;
    if (lane == 0) {
        e_byte = static_cast<int>(bp[0]);
    }
    e_byte = __shfl(e_byte, 0);
    const float d = vit_e8m0_to_fp32_half(static_cast<uint8_t>(e_byte));

    const uint8_t packed = bp[1 + (lane & 15)];
    const uint32_t nib = (lane < 16) ? static_cast<uint32_t>(packed & 0x0Fu)
                                     : static_cast<uint32_t>(packed >> 4);
    dst[b * 32 + lane] = __float2half_rn(vit_mxfp4_nibble_2x(nib) * d);
}

// ============================================================================
// 2. K-Tail-Safe RDNA3 16x16x16 Wave32 WMMA GEMM with Fused Epilogues
// ============================================================================
// Computes: Y[N, M] = epilogue(X[N, K] @ W[M, K]^T + bias[M], residual[N, M])
//   EPILOGUE == 0: plain + bias
//   EPILOGUE == 1: bias + residual_add (safe in-place when Y_f32 == residual)
//   EPILOGUE == 2: bias + gelu_pytorch_tanh (27 ViT MLP blocks)
//   EPILOGUE == 3: bias + cancellation-safe exact erff/erfcf GELU (PatchMerger mm.0)
//   OUT_F16 == false -> stores float* Y_f32; OUT_F16 == true -> stores __half* Y_f16.
//
// CRITICAL TRAP #4: K = 4304 = 16 * 269 (k_u4 = 538, 538 % 8 == 2, 538 % 4 == 2) is NOT
// divisible by 32 or 64! Every tile load guards the tail tile (`k0 + BK > K`) with
// `const bool ok_k = (kc < k_u4);` and zero-pads tail uint4s cleanly.
// Requires K % 8 == 0 (all Vision K are multiples of 16: 768, 1152, 3456, 4304, 4352, 4608)
// and 16-byte aligned base pointers W, X (arena enforces 256-byte alignment).
//
// v0.5.5 S3b (M27) Multi-Image ViT Batching Upgrade:
//   - Replaces low-AI BM=128,BN=64,BK=32 (129 VGPR, no L2 swizzle) with BK=64, GM=8 L2-swizzled
//     padded-LDS (LDK=72) WMMA kernels matching prefill_dense_w7a.hip's exact linear K=0,16,32,...
//     FP32 accumulation order (0-ULP identical WMMA math, 0 spills, max_lds <= 55,296 B):
//       1) k_vit_wmma_256x128x64 (55,296 B LDS, 64 WMMAs/tile, 4x AI): M>=1024, N>=512 (epilogue 0/1)
//       2) k_vit_wmma_128x128x64 (36,864 B LDS, 32 WMMAs/tile, 3x AI): M>=512,  N>=256 (all epilogues)
//       3) k_vit_wmma_128x64x64  (27,648 B LDS, 2 WG/CU,       2x AI): general small-M/N fallback

__device__ __forceinline__ void vit_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ v16f16_vit vit_ld_frag_pad(const _Float16* p) {
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    return vit_u4x2_to_v16f16(lo, hi);
}

template <int EPILOGUE, bool OUT_F16>
__device__ __forceinline__ void vit_wmma_epilogue_store(
    float val, float bval, int64_t idx,
    const float* __restrict__ residual,
    float* __restrict__ Y_f32,
    __half* __restrict__ Y_f16) {
    val += bval;
    if constexpr (EPILOGUE == 1) {
        val += residual[idx];
    } else if constexpr (EPILOGUE == 2) {
        // Exact gelu_pytorch_tanh (27 ViT MLP blocks)
        const float u = 0.7978845608028654f * val * (1.0f + 0.044715f * val * val);
        val = 0.5f * val * (1.0f + tanhf(u));
    } else if constexpr (EPILOGUE == 3) {
        // Exact cancellation-safe erff/erfcf GELU (PatchMerger mm.0)
        constexpr float kSqrt2Inv = 0.70710678118654752440f;
        val = (val < -5.5f)
            ? (0.5f * val * erfcf(-val * kSqrt2Inv))
            : (0.5f * val * (1.0f + erff(val * kSqrt2Inv)));
    }
    if constexpr (OUT_F16) {
        Y_f16[idx] = __float2half_rn(val);
    } else {
        Y_f32[idx] = val;
    }
}

// 2A. BM=256 x BN=128 x BK=64, GM=8 L2-swizzled WMMA (55,296 B LDS, 64 WMMAs/tile, 0 spills)
template <int EPILOGUE, bool OUT_F16 = false>
__global__ void __launch_bounds__(256, 1)
k_vit_wmma_256x128x64(const __half* __restrict__ W,
                      const __half* __restrict__ X,
                      const float* __restrict__ bias,
                      const float* __restrict__ residual,
                      float* __restrict__ Y_f32,
                      __half* __restrict__ Y_f16,
                      int M, int N, int K) {
    GX_KACQ();
    constexpr int BM = 256, BN = 128, BK = 64, LDK = 72, GM = 8;
    __shared__ __align__(16) _Float16 smW[BM][LDK];
    __shared__ __align__(16) _Float16 smX[BN][LDK];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 3;
    const int w_n  = wid >> 2;

    const int num_m   = (M + BM - 1) / BM;
    const int num_n   = (N + BN - 1) / BN;
    const int bid     = static_cast<int>(blockIdx.x);
    const int grp     = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize   = min(GM, num_m - first_m);
    const int rem     = bid - grp * (GM * num_n);
    const int mt      = first_m + (rem % gsize);
    const int nt      = rem / gsize;
    const int m0      = mt * BM;
    const int n0      = nt * BN;

    const int sr   = tid >> 3;  // 0..31
    const int sq   = tid & 7;   // 0..7
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    // Precompute clamped row base pointers (zero 64-bit muls inside K-loop; epilogue masks m<M, t<N)
    const uint4* w_p0 = W_u4 + static_cast<int64_t>(min(m0 + sr,       M - 1)) * k_u4;
    const uint4* w_p1 = W_u4 + static_cast<int64_t>(min(m0 + sr + 32,  M - 1)) * k_u4;
    const uint4* w_p2 = W_u4 + static_cast<int64_t>(min(m0 + sr + 64,  M - 1)) * k_u4;
    const uint4* w_p3 = W_u4 + static_cast<int64_t>(min(m0 + sr + 96,  M - 1)) * k_u4;
    const uint4* w_p4 = W_u4 + static_cast<int64_t>(min(m0 + sr + 128, M - 1)) * k_u4;
    const uint4* w_p5 = W_u4 + static_cast<int64_t>(min(m0 + sr + 160, M - 1)) * k_u4;
    const uint4* w_p6 = W_u4 + static_cast<int64_t>(min(m0 + sr + 192, M - 1)) * k_u4;
    const uint4* w_p7 = W_u4 + static_cast<int64_t>(min(m0 + sr + 224, M - 1)) * k_u4;
    const uint4* x_p0 = X_u4 + static_cast<int64_t>(min(n0 + sr,       N - 1)) * k_u4;
    const uint4* x_p1 = X_u4 + static_cast<int64_t>(min(n0 + sr + 32,  N - 1)) * k_u4;
    const uint4* x_p2 = X_u4 + static_cast<int64_t>(min(n0 + sr + 64,  N - 1)) * k_u4;
    const uint4* x_p3 = X_u4 + static_cast<int64_t>(min(n0 + sr + 96,  N - 1)) * k_u4;

    uint4 rw0, rw1, rw2, rw3, rw4, rw5, rw6, rw7;
    uint4 rx0, rx1, rx2, rx3;
    auto load_stage = [&](int k0) {
        const int kc = (k0 >> 3) + sq;
        if (k0 + BK <= K) {
            rw0 = w_p0[kc]; rw1 = w_p1[kc]; rw2 = w_p2[kc]; rw3 = w_p3[kc];
            rw4 = w_p4[kc]; rw5 = w_p5[kc]; rw6 = w_p6[kc]; rw7 = w_p7[kc];
            rx0 = x_p0[kc]; rx1 = x_p1[kc]; rx2 = x_p2[kc]; rx3 = x_p3[kc];
        } else if (kc < k_u4) {
            rw0 = w_p0[kc]; rw1 = w_p1[kc]; rw2 = w_p2[kc]; rw3 = w_p3[kc];
            rw4 = w_p4[kc]; rw5 = w_p5[kc]; rw6 = w_p6[kc]; rw7 = w_p7[kc];
            rx0 = x_p0[kc]; rx1 = x_p1[kc]; rx2 = x_p2[kc]; rx3 = x_p3[kc];
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            rw0 = z4; rw1 = z4; rw2 = z4; rw3 = z4;
            rw4 = z4; rw5 = z4; rw6 = z4; rw7 = z4;
            rx0 = z4; rx1 = z4; rx2 = z4; rx3 = z4;
        }
    };
    auto store_stage = [&]() {
        *reinterpret_cast<uint4*>(&smW[sr][8 * sq])       = rw0;
        *reinterpret_cast<uint4*>(&smW[sr + 32][8 * sq])  = rw1;
        *reinterpret_cast<uint4*>(&smW[sr + 64][8 * sq])  = rw2;
        *reinterpret_cast<uint4*>(&smW[sr + 96][8 * sq])  = rw3;
        *reinterpret_cast<uint4*>(&smW[sr + 128][8 * sq]) = rw4;
        *reinterpret_cast<uint4*>(&smW[sr + 160][8 * sq]) = rw5;
        *reinterpret_cast<uint4*>(&smW[sr + 192][8 * sq]) = rw6;
        *reinterpret_cast<uint4*>(&smW[sr + 224][8 * sq]) = rw7;
        *reinterpret_cast<uint4*>(&smX[sr][8 * sq])       = rx0;
        *reinterpret_cast<uint4*>(&smX[sr + 32][8 * sq])  = rx1;
        *reinterpret_cast<uint4*>(&smX[sr + 64][8 * sq])  = rx2;
        *reinterpret_cast<uint4*>(&smX[sr + 96][8 * sq])  = rx3;
    };

    v8f32_vit acc[4][4];
#pragma unroll
    for (int wn = 0; wn < 4; ++wn)
#pragma unroll
        for (int wm = 0; wm < 4; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    vit_lds_barrier();

    const int wr = w_m * 64 + l16;
    const int xr = w_n * 64 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16_vit b0 = vit_ld_frag_pad(&smW[wr][ks]);
            const v16f16_vit b1 = vit_ld_frag_pad(&smW[wr + 16][ks]);
            const v16f16_vit b2 = vit_ld_frag_pad(&smW[wr + 32][ks]);
            const v16f16_vit b3 = vit_ld_frag_pad(&smW[wr + 48][ks]);
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const v16f16_vit a = vit_ld_frag_pad(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
                acc[wn][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[wn][2]);
                acc[wn][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[wn][3]);
            }
        }

        if (more) {
            vit_lds_barrier();
            store_stage();
            vit_lds_barrier();
        }
    }

#pragma unroll
    for (int wm = 0; wm < 4; ++wm) {
        const int m = m0 + w_m * 64 + wm * 16 + l16;
        if (m < M) {
            const float bval = bias ? bias[m] : 0.0f;
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 64 + wn * 16 + e * 2 + hi;
                    if (t < N) {
                        const int64_t idx = static_cast<int64_t>(t) * M + m;
                        vit_wmma_epilogue_store<EPILOGUE, OUT_F16>(
                            acc[wn][wm][e], bval, idx, residual, Y_f32, Y_f16);
                    }
                }
            }
        }
    }
}

// 2B. BM=128 x BN=128 x BK=64, GM=8 L2-swizzled WMMA (36,864 B LDS, 32 WMMAs/tile, <=128 VGPR, 0 spills)
template <int EPILOGUE, bool OUT_F16 = false>
__global__ void __launch_bounds__(256, 1)
k_vit_wmma_128x128x64(const __half* __restrict__ W,
                      const __half* __restrict__ X,
                      const float* __restrict__ bias,
                      const float* __restrict__ residual,
                      float* __restrict__ Y_f32,
                      __half* __restrict__ Y_f16,
                      int M, int N, int K) {
    GX_KACQ();
    constexpr int BM = 128, BN = 128, BK = 64, LDK = 72, GM = 8;
    __shared__ __align__(16) _Float16 smW[BM][LDK];
    __shared__ __align__(16) _Float16 smX[BN][LDK];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 3;
    const int w_n  = wid >> 2;

    const int num_m   = (M + BM - 1) / BM;
    const int num_n   = (N + BN - 1) / BN;
    const int bid     = static_cast<int>(blockIdx.x);
    const int grp     = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize   = min(GM, num_m - first_m);
    const int rem     = bid - grp * (GM * num_n);
    const int mt      = first_m + (rem % gsize);
    const int nt      = rem / gsize;
    const int m0      = mt * BM;
    const int n0      = nt * BN;

    const int sr   = tid >> 3;
    const int sq   = tid & 7;
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    const uint4* w_p0 = W_u4 + static_cast<int64_t>(min(m0 + sr,      M - 1)) * k_u4;
    const uint4* w_p1 = W_u4 + static_cast<int64_t>(min(m0 + sr + 32, M - 1)) * k_u4;
    const uint4* w_p2 = W_u4 + static_cast<int64_t>(min(m0 + sr + 64, M - 1)) * k_u4;
    const uint4* w_p3 = W_u4 + static_cast<int64_t>(min(m0 + sr + 96, M - 1)) * k_u4;
    const uint4* x_p0 = X_u4 + static_cast<int64_t>(min(n0 + sr,      N - 1)) * k_u4;
    const uint4* x_p1 = X_u4 + static_cast<int64_t>(min(n0 + sr + 32, N - 1)) * k_u4;
    const uint4* x_p2 = X_u4 + static_cast<int64_t>(min(n0 + sr + 64, N - 1)) * k_u4;
    const uint4* x_p3 = X_u4 + static_cast<int64_t>(min(n0 + sr + 96, N - 1)) * k_u4;

    uint4 rw0, rw1, rw2, rw3;
    uint4 rx0, rx1, rx2, rx3;
    auto load_stage = [&](int k0) {
        const int kc = (k0 >> 3) + sq;
        if (k0 + BK <= K) {
            rw0 = w_p0[kc]; rw1 = w_p1[kc]; rw2 = w_p2[kc]; rw3 = w_p3[kc];
            rx0 = x_p0[kc]; rx1 = x_p1[kc]; rx2 = x_p2[kc]; rx3 = x_p3[kc];
        } else if (kc < k_u4) {
            rw0 = w_p0[kc]; rw1 = w_p1[kc]; rw2 = w_p2[kc]; rw3 = w_p3[kc];
            rx0 = x_p0[kc]; rx1 = x_p1[kc]; rx2 = x_p2[kc]; rx3 = x_p3[kc];
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            rw0 = z4; rw1 = z4; rw2 = z4; rw3 = z4;
            rx0 = z4; rx1 = z4; rx2 = z4; rx3 = z4;
        }
    };
    auto store_stage = [&]() {
        *reinterpret_cast<uint4*>(&smW[sr][8 * sq])      = rw0;
        *reinterpret_cast<uint4*>(&smW[sr + 32][8 * sq]) = rw1;
        *reinterpret_cast<uint4*>(&smW[sr + 64][8 * sq]) = rw2;
        *reinterpret_cast<uint4*>(&smW[sr + 96][8 * sq]) = rw3;
        *reinterpret_cast<uint4*>(&smX[sr][8 * sq])      = rx0;
        *reinterpret_cast<uint4*>(&smX[sr + 32][8 * sq]) = rx1;
        *reinterpret_cast<uint4*>(&smX[sr + 64][8 * sq]) = rx2;
        *reinterpret_cast<uint4*>(&smX[sr + 96][8 * sq]) = rx3;
    };

    v8f32_vit acc[4][2];
#pragma unroll
    for (int wn = 0; wn < 4; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    vit_lds_barrier();

    const int wr = w_m * 32 + l16;
    const int xr = w_n * 64 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16_vit b0 = vit_ld_frag_pad(&smW[wr][ks]);
            const v16f16_vit b1 = vit_ld_frag_pad(&smW[wr + 16][ks]);
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const v16f16_vit a = vit_ld_frag_pad(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
            }
        }

        if (more) {
            vit_lds_barrier();
            store_stage();
            vit_lds_barrier();
        }
    }

#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int m = m0 + w_m * 32 + wm * 16 + l16;
        if (m < M) {
            const float bval = bias ? bias[m] : 0.0f;
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 64 + wn * 16 + e * 2 + hi;
                    if (t < N) {
                        const int64_t idx = static_cast<int64_t>(t) * M + m;
                        vit_wmma_epilogue_store<EPILOGUE, OUT_F16>(
                            acc[wn][wm][e], bval, idx, residual, Y_f32, Y_f16);
                    }
                }
            }
        }
    }
}

// 2C. BM=128 x BN=64 x BK=64, GM=8 L2-swizzled WMMA (27,648 B LDS, 2 WG/CU, 0 spills)
template <int EPILOGUE, bool OUT_F16 = false>
__global__ void __launch_bounds__(256, 2)
k_vit_wmma_gemm(const __half* __restrict__ W,        // [M, K] row-major f16
                const __half* __restrict__ X,        // [N, K] row-major f16
                const float* __restrict__ bias,      // [M] f32 (optional)
                const float* __restrict__ residual,  // [N, M] f32 (used iff EPILOGUE == 1)
                float* __restrict__ Y_f32,           // [N, M] f32 (used iff !OUT_F16)
                __half* __restrict__ Y_f16,          // [N, M] f16 (used iff OUT_F16)
                int M, int N, int K) {
    GX_KACQ();
    constexpr int BM = 128, BN = 64, BK = 64, LDK = 72, GM = 8;
    __shared__ __align__(16) _Float16 smW[BM][LDK];
    __shared__ __align__(16) _Float16 smX[BN][LDK];

    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 3;
    const int w_n  = wid >> 2;

    const int num_m   = (M + BM - 1) / BM;
    const int num_n   = (N + BN - 1) / BN;
    const int bid     = static_cast<int>(blockIdx.x);
    const int grp     = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize   = min(GM, num_m - first_m);
    const int rem     = bid - grp * (GM * num_n);
    const int mt      = first_m + (rem % gsize);
    const int nt      = rem / gsize;
    const int m0      = mt * BM;
    const int n0      = nt * BN;

    const int sr   = tid >> 3;
    const int sq   = tid & 7;
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    const uint4* w_p0 = W_u4 + static_cast<int64_t>(min(m0 + sr,      M - 1)) * k_u4;
    const uint4* w_p1 = W_u4 + static_cast<int64_t>(min(m0 + sr + 32, M - 1)) * k_u4;
    const uint4* w_p2 = W_u4 + static_cast<int64_t>(min(m0 + sr + 64, M - 1)) * k_u4;
    const uint4* w_p3 = W_u4 + static_cast<int64_t>(min(m0 + sr + 96, M - 1)) * k_u4;
    const uint4* x_p0 = X_u4 + static_cast<int64_t>(min(n0 + sr,      N - 1)) * k_u4;
    const uint4* x_p1 = X_u4 + static_cast<int64_t>(min(n0 + sr + 32, N - 1)) * k_u4;

    uint4 rw0, rw1, rw2, rw3;
    uint4 rx0, rx1;
    auto load_stage = [&](int k0) {
        const int kc = (k0 >> 3) + sq;
        if (k0 + BK <= K) {
            rw0 = w_p0[kc]; rw1 = w_p1[kc]; rw2 = w_p2[kc]; rw3 = w_p3[kc];
            rx0 = x_p0[kc]; rx1 = x_p1[kc];
        } else if (kc < k_u4) {
            rw0 = w_p0[kc]; rw1 = w_p1[kc]; rw2 = w_p2[kc]; rw3 = w_p3[kc];
            rx0 = x_p0[kc]; rx1 = x_p1[kc];
        } else {
            const uint4 z4 = make_uint4(0u, 0u, 0u, 0u);
            rw0 = z4; rw1 = z4; rw2 = z4; rw3 = z4;
            rx0 = z4; rx1 = z4;
        }
    };
    auto store_stage = [&]() {
        *reinterpret_cast<uint4*>(&smW[sr][8 * sq])      = rw0;
        *reinterpret_cast<uint4*>(&smW[sr + 32][8 * sq]) = rw1;
        *reinterpret_cast<uint4*>(&smW[sr + 64][8 * sq]) = rw2;
        *reinterpret_cast<uint4*>(&smW[sr + 96][8 * sq]) = rw3;
        *reinterpret_cast<uint4*>(&smX[sr][8 * sq])      = rx0;
        *reinterpret_cast<uint4*>(&smX[sr + 32][8 * sq]) = rx1;
    };

    v8f32_vit acc[2][2];
#pragma unroll
    for (int wn = 0; wn < 2; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    vit_lds_barrier();

    const int wr = w_m * 32 + l16;
    const int xr = w_n * 32 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16_vit b0 = vit_ld_frag_pad(&smW[wr][ks]);
            const v16f16_vit b1 = vit_ld_frag_pad(&smW[wr + 16][ks]);
#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const v16f16_vit a = vit_ld_frag_pad(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
            }
        }

        if (more) {
            vit_lds_barrier();
            store_stage();
            vit_lds_barrier();
        }
    }

#pragma unroll
    for (int wm = 0; wm < 2; ++wm) {
        const int m = m0 + w_m * 32 + wm * 16 + l16;
        if (m < M) {
            const float bval = bias ? bias[m] : 0.0f;
#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 32 + wn * 16 + e * 2 + hi;
                    if (t < N) {
                        const int64_t idx = static_cast<int64_t>(t) * M + m;
                        vit_wmma_epilogue_store<EPILOGUE, OUT_F16>(
                            acc[wn][wm][e], bval, idx, residual, Y_f32, Y_f16);
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. Exact FP32 Two-Pass LayerNorm (eps = 1e-6) with Register Cache & Wave Reduce
// ============================================================================
// 1 block per token (grid = N), 256 threads, 32 B LDS (2 barriers vs 16, 1x DRAM read of x).
// Writes out_f16 (if non-null) and/or out_f32 (if non-null).
__global__ void __launch_bounds__(256, 4)
k_vit_layernorm_f16_out(const float* __restrict__ x,
                        const float* __restrict__ gamma,
                        const float* __restrict__ beta,
                        __half* __restrict__ out_f16,
                        float* __restrict__ out_f32,
                        int N, int D, float eps) {
    GX_KACQ();
    const int tok = static_cast<int>(blockIdx.x);
    if (tok >= N) return;
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float* xr = x + static_cast<int64_t>(tok) * D;

    __shared__ float sm_w[8];

    auto reduce256 = [&](float v) -> float {
        v += __shfl_xor(v, 16);
        v += __shfl_xor(v, 8);
        v += __shfl_xor(v, 4);
        v += __shfl_xor(v, 2);
        v += __shfl_xor(v, 1);
        if (lane == 0) sm_w[wid] = v;
        __syncthreads();
        float t = (tid < 8) ? sm_w[tid] : 0.0f;
        if (wid == 0) {
            t += __shfl_xor(t, 4);
            t += __shfl_xor(t, 2);
            t += __shfl_xor(t, 1);
            if (lane == 0) sm_w[0] = t;
        }
        __syncthreads();
        return sm_w[0];
    };

    const float inv_d = 1.0f / static_cast<float>(D);
    __half* dst16 = out_f16 ? (out_f16 + static_cast<int64_t>(tok) * D) : nullptr;
    float*  dst32 = out_f32 ? (out_f32 + static_cast<int64_t>(tok) * D) : nullptr;

    if (D <= 2048) {
        // Fast register-cached path (covers D=1152 = 4.5 elems/thread): 1 global read of x!
        float v0 = 0.f, v1 = 0.f, v2 = 0.f, v3 = 0.f;
        float v4 = 0.f, v5 = 0.f, v6 = 0.f, v7 = 0.f;
        float sum = 0.0f;
        const int d0 = tid, d1 = tid + 256, d2 = tid + 512, d3 = tid + 768;
        const int d4 = tid + 1024, d5 = tid + 1280, d6 = tid + 1536, d7 = tid + 1792;
        if (d0 < D) { v0 = xr[d0]; sum += v0; }
        if (d1 < D) { v1 = xr[d1]; sum += v1; }
        if (d2 < D) { v2 = xr[d2]; sum += v2; }
        if (d3 < D) { v3 = xr[d3]; sum += v3; }
        if (d4 < D) { v4 = xr[d4]; sum += v4; }
        if (d5 < D) { v5 = xr[d5]; sum += v5; }
        if (d6 < D) { v6 = xr[d6]; sum += v6; }
        if (d7 < D) { v7 = xr[d7]; sum += v7; }

        const float mean = reduce256(sum) * inv_d;

        float vs = 0.0f;
        if (d0 < D) { const float df = v0 - mean; vs = fmaf(df, df, vs); }
        if (d1 < D) { const float df = v1 - mean; vs = fmaf(df, df, vs); }
        if (d2 < D) { const float df = v2 - mean; vs = fmaf(df, df, vs); }
        if (d3 < D) { const float df = v3 - mean; vs = fmaf(df, df, vs); }
        if (d4 < D) { const float df = v4 - mean; vs = fmaf(df, df, vs); }
        if (d5 < D) { const float df = v5 - mean; vs = fmaf(df, df, vs); }
        if (d6 < D) { const float df = v6 - mean; vs = fmaf(df, df, vs); }
        if (d7 < D) { const float df = v7 - mean; vs = fmaf(df, df, vs); }

        const float inv_std = rsqrtf(reduce256(vs) * inv_d + eps);

        auto emit = [&](int d, float v) {
            if (d < D) {
                const float y = (v - mean) * inv_std * gamma[d] + beta[d];
                if (dst16) dst16[d] = __float2half_rn(y);
                if (dst32) dst32[d] = y;
            }
        };
        emit(d0, v0); emit(d1, v1); emit(d2, v2); emit(d3, v3);
        emit(d4, v4); emit(d5, v5); emit(d6, v6); emit(d7, v7);
        return;
    }

    // General fallback for D > 2048
    float sum = 0.0f;
    for (int d = tid; d < D; d += 256) sum += xr[d];
    const float mean = reduce256(sum) * inv_d;

    float vs = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float df = xr[d] - mean;
        vs = fmaf(df, df, vs);
    }
    const float inv_std = rsqrtf(reduce256(vs) * inv_d + eps);

    for (int d = tid; d < D; d += 256) {
        const float y = (xr[d] - mean) * inv_std * gamma[d] + beta[d];
        if (dst16) dst16[d] = __float2half_rn(y);
        if (dst32) dst32[d] = y;
    }
}

// ============================================================================
// 4. 48x48 Endpoint-Aligned Bilinear pos_embed Addition
// ============================================================================
// Matches vllm/main/vision.py:804-846 & fastembed/qwen3_vl.rs:527-596:
//   fy = gh * (pos_grid - 1) / (H_grid - 1), fx = gw * (pos_grid - 1) / (W_grid - 1).
__global__ void __launch_bounds__(256, 4)
k_vit_add_pos_embed(float* __restrict__ x,
                    const float* __restrict__ pos_embd,
                    const int32_t* __restrict__ grid_h,
                    const int32_t* __restrict__ grid_w,
                    const int32_t* __restrict__ img_id,
                    const int32_t* __restrict__ img_h_grid,
                    const int32_t* __restrict__ img_w_grid,
                    int total_raw, int hidden, int pos_grid) {
    GX_KACQ();
    const int s = static_cast<int>(blockIdx.x);
    if (s >= total_raw) return;
    const int tid = static_cast<int>(threadIdx.x);

    const int m      = img_id[s];
    const int h_grid = img_h_grid[m];
    const int w_grid = img_w_grid[m];
    const int gh     = grid_h[s];
    const int gw     = grid_w[s];
    const int pg_max = pos_grid - 1;

    const float fy = (h_grid > 1)
        ? (static_cast<float>(gh) * static_cast<float>(pg_max) / static_cast<float>(h_grid - 1))
        : 0.0f;
    const float fx = (w_grid > 1)
        ? (static_cast<float>(gw) * static_cast<float>(pg_max) / static_cast<float>(w_grid - 1))
        : 0.0f;

    int y0 = static_cast<int>(floorf(fy));
    int x0 = static_cast<int>(floorf(fx));
    if (y0 < 0) y0 = 0;
    if (y0 > pg_max) y0 = pg_max;
    if (x0 < 0) x0 = 0;
    if (x0 > pg_max) x0 = pg_max;
    const int y1 = (y0 < pg_max) ? (y0 + 1) : pg_max;
    const int x1 = (x0 < pg_max) ? (x0 + 1) : pg_max;

    const float dy = fminf(1.0f, fmaxf(0.0f, fy - static_cast<float>(y0)));
    const float dx = fminf(1.0f, fmaxf(0.0f, fx - static_cast<float>(x0)));
    const float w00 = (1.0f - dy) * (1.0f - dx);
    const float w01 = (1.0f - dy) * dx;
    const float w10 = dy * (1.0f - dx);
    const float w11 = dy * dx;

    const float* p00 = pos_embd + static_cast<int64_t>(y0 * pos_grid + x0) * hidden;
    const float* p01 = pos_embd + static_cast<int64_t>(y0 * pos_grid + x1) * hidden;
    const float* p10 = pos_embd + static_cast<int64_t>(y1 * pos_grid + x0) * hidden;
    const float* p11 = pos_embd + static_cast<int64_t>(y1 * pos_grid + x1) * hidden;
    float* xr = x + static_cast<int64_t>(s) * hidden;

    for (int d = tid; d < hidden; d += 256) {
        float acc = w00 * p00[d];
        acc = fmaf(w01, p01[d], acc);
        acc = fmaf(w10, p10[d], acc);
        acc = fmaf(w11, p11[d], acc);
        xr[d] += acc;
    }
}

// ============================================================================
// 5. 2D ViT rotate_half RoPE on Fused [Q, K, V]
// ============================================================================
// Fused QKV layout: [total_raw, 3 * hidden] where Q=[0..hidden-1], K=[hidden..2*hidden-1],
// V=[2*hidden..3*hidden-1], hidden = n_heads * head_dim (16 * 72 = 1152).
// rot_dim = head_dim / 2 = 36: ang[0..17] = gh * inv_f[0..17], ang[18..35] = gw * inv_f[0..17].
// Pairs (j, j + 36) for j in 0..35 across all 16 heads of Q and K.
__global__ void __launch_bounds__(256, 4)
k_vit_rope_2d_qkv(float* __restrict__ qkv,
                  const int32_t* __restrict__ grid_h,
                  const int32_t* __restrict__ grid_w,
                  int total_raw, int n_heads, int head_dim, float theta) {
    GX_KACQ();
    const int s = static_cast<int>(blockIdx.x);
    if (s >= total_raw) return;
    const int tid      = static_cast<int>(threadIdx.x);
    const int rot_dim  = head_dim >> 1;  // 36
    const int half_rot = rot_dim >> 1;   // 18

    __shared__ float sm_cos[64];
    __shared__ float sm_sin[64];

    if (tid < rot_dim) {
        const int k = (tid < half_rot) ? tid : (tid - half_rot);
        const float coord = (tid < half_rot) ? static_cast<float>(grid_h[s])
                                             : static_cast<float>(grid_w[s]);
        const float inv_f = powf(theta, -2.0f * static_cast<float>(k) / static_cast<float>(rot_dim));
        const float ang   = coord * inv_f;
        float sv, cv;
        sincosf(ang, &sv, &cv);
        sm_cos[tid] = cv;
        sm_sin[tid] = sv;
    }
    __syncthreads();

    const int hidden = n_heads * head_dim;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    float* row = qkv + static_cast<int64_t>(s) * (3 * hidden);

    // Division-free head-parallel Q & K 2D RoPE (rot_dim <= 64, 8 waves stride heads).
    for (int h = wid; h < n_heads; h += 8) {
        float* q_base = row + h * head_dim;
        float* k_base = row + hidden + h * head_dim;
        if (lane < rot_dim) {
            const float c  = sm_cos[lane];
            const float sn = sm_sin[lane];
            const float q0 = q_base[lane];
            const float q1 = q_base[lane + rot_dim];
            q_base[lane]           = q0 * c - q1 * sn;
            q_base[lane + rot_dim] = q1 * c + q0 * sn;
            const float k0 = k_base[lane];
            const float k1 = k_base[lane + rot_dim];
            k_base[lane]           = k0 * c - k1 * sn;
            k_base[lane + rot_dim] = k1 * c + k0 * sn;
        }
        const int j2 = lane + 32;
        if (j2 < rot_dim) {
            const float c  = sm_cos[j2];
            const float sn = sm_sin[j2];
            const float q0 = q_base[j2];
            const float q1 = q_base[j2 + rot_dim];
            q_base[j2]           = q0 * c - q1 * sn;
            q_base[j2 + rot_dim] = q1 * c + q0 * sn;
            const float k0 = k_base[j2];
            const float k1 = k_base[j2 + rot_dim];
            k_base[j2]           = k0 * c - k1 * sn;
            k_base[j2 + rot_dim] = k1 * c + k0 * sn;
        }
    }
}

// ============================================================================
// 6. Unmasked Bidirectional Multi-Image cu_seqlens ViT FlashAttention-2
// ============================================================================
// head_dim = 72, scale = 1 / sqrt(72), NO causal mask.
// 4 Wave32s (128 threads) per block handle 4 consecutive query tokens for head `blockIdx.y`.
// Each lane holds 3 static FP32 scalar registers (d = lane, lane+32, lane+64 with lane<8):
//   - 0 thread-local arrays -> 0 AMDGPUPromoteAlloca (GUARDRAILS §1.13)
//   - 0 VGPR spills, 0 priv
//   - 18,464 B LDS (BC=32, smK[32][72] + smV[32][72] in FP32, zero bank conflicts!)
//   - Handles arbitrary cu_seqlens (even non-multiple-of-4) cleanly via per-wave [my_beg, my_end).
__global__ void __launch_bounds__(128, 3)
k_vit_flash_attn_f32(const float* __restrict__ qkv,       // [total_raw, 3 * n_heads * 72]
                     const int32_t* __restrict__ cu_seqlens,
                     const int32_t* __restrict__ img_id,  // [total_raw]
                     __half* __restrict__ out_f16,        // [total_raw, n_heads * 72] (optional)
                     float* __restrict__ out_f32,         // [total_raw, n_heads * 72] (optional)
                     int total_raw, int n_heads) {
    GX_KACQ();
    constexpr int kHD = 72;
    constexpr int kNW = 4;
    constexpr int kBC = 32;
    constexpr float kScale = 0.11785113019775793f;  // 1.0f / sqrtf(72.0f)

    const int tid  = static_cast<int>(threadIdx.x);  // 0..127
    const int wid  = tid >> 5;                       // 0..3
    const int lane = tid & 31;                       // 0..31
    const int h    = static_cast<int>(blockIdx.y);
    if (h >= n_heads) return;

    const int q_s  = static_cast<int>(blockIdx.x) * kNW + wid;
    const bool q_ok = (q_s < total_raw);

    const int hidden     = n_heads * kHD;
    const int stride_qkv = 3 * hidden;

    __shared__ float smK[kBC][kHD];
    __shared__ float smV[kBC][kHD];
    __shared__ int   sm_beg[kNW];
    __shared__ int   sm_end[kNW];

    int my_beg = total_raw;
    int my_end = 0;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f;
    if (q_ok) {
        const int m = img_id[q_s];
        my_beg = cu_seqlens[m];
        my_end = cu_seqlens[m + 1];
        const float* qp = qkv + static_cast<int64_t>(q_s) * stride_qkv + h * kHD;
        q0 = qp[lane] * kScale;
        q1 = qp[lane + 32] * kScale;
        if (lane < 8) q2 = qp[lane + 64] * kScale;
    }

    if (lane == 0) {
        sm_beg[wid] = my_beg;
        sm_end[wid] = my_end;
    }
    __syncthreads();

    int blk_beg = sm_beg[0];
    int blk_end = sm_end[0];
#pragma unroll
    for (int w = 1; w < kNW; ++w) {
        if (sm_beg[w] < blk_beg) blk_beg = sm_beg[w];
        if (sm_end[w] > blk_end) blk_end = sm_end[w];
    }

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f;
    float m_i = -3.402823466e+38f;
    float l_i = 0.0f;

    const int k_off_base = hidden + h * kHD;
    const int v_off_base = 2 * hidden + h * kHD;

    for (int tile_beg = blk_beg; tile_beg < blk_end; tile_beg += kBC) {
        // 128 threads load 32 * 72 = 2304 floats = exact 18 iterations, zero tail branch.
#pragma unroll 2
        for (int idx = tid; idx < kBC * kHD; idx += 128) {
            const int j = idx / kHD;
            const int d = idx - j * kHD;
            const int kv_pos = tile_beg + j;
            if (kv_pos < blk_end) {
                const int64_t row_off = static_cast<int64_t>(kv_pos) * stride_qkv;
                smK[j][d] = qkv[row_off + k_off_base + d];
                smV[j][d] = qkv[row_off + v_off_base + d];
            } else {
                smK[j][d] = 0.0f;
                smV[j][d] = 0.0f;
            }
        }
        __syncthreads();

        if (q_ok && tile_beg < my_end && (tile_beg + kBC) > my_beg) {
            for (int j = 0; j < kBC; ++j) {
                const int kv_pos = tile_beg + j;
                if (kv_pos < my_beg || kv_pos >= my_end) continue;

                float dot = q0 * smK[j][lane] + q1 * smK[j][lane + 32];
                if (lane < 8) dot = fmaf(q2, smK[j][lane + 64], dot);
                dot += __shfl_xor(dot, 16);
                dot += __shfl_xor(dot, 8);
                dot += __shfl_xor(dot, 4);
                dot += __shfl_xor(dot, 2);
                dot += __shfl_xor(dot, 1);

                const float m_new = (l_i == 0.0f) ? dot : fmaxf(m_i, dot);
                const float alpha = (l_i == 0.0f) ? 0.0f : __expf(m_i - m_new);
                const float p     = __expf(dot - m_new);
                l_i = fmaf(l_i, alpha, p);
                o0  = fmaf(o0, alpha, p * smV[j][lane]);
                o1  = fmaf(o1, alpha, p * smV[j][lane + 32]);
                if (lane < 8) o2 = fmaf(o2, alpha, p * smV[j][lane + 64]);
                m_i = m_new;
            }
        }
        __syncthreads();
    }

    if (q_ok) {
        const float inv_l = (l_i > 0.0f) ? (1.0f / l_i) : 0.0f;
        const float y0 = o0 * inv_l;
        const float y1 = o1 * inv_l;
        const float y2 = o2 * inv_l;
        if (out_f16) {
            __half* dst16 = out_f16 + static_cast<int64_t>(q_s) * hidden + h * kHD;
            dst16[lane]      = __float2half_rn(y0);
            dst16[lane + 32] = __float2half_rn(y1);
            if (lane < 8) dst16[lane + 64] = __float2half_rn(y2);
        }
        if (out_f32) {
            float* dst32 = out_f32 + static_cast<int64_t>(q_s) * hidden + h * kHD;
            dst32[lane]      = y0;
            dst32[lane + 32] = y1;
            if (lane < 8) dst32[lane + 64] = y2;
        }
    }
}

// ============================================================================
// 6b. v0.5.5 M27 General D <= 128 TILE_K=16 LDS-Tiled 0-ULP FP32 ViT Attention
// ============================================================================
// Clean-room MIT adaptation of Carnelian glimmer_vision_hip.cu (attn_heads_kernel)
// extended with varlen cu_seqlens / img_id and fused [total_raw, 3 * n_heads * head_dim] QKV:
//   - 256 threads/CTA = 32 queries/CTA, LQ=8 lanes/query, E=16 elems/lane -> D <= 128
//   - TILE_K = 16 -> exact 16,384 B (16 KiB) LDS via union overlay for varlen [blk_beg, blk_end)
//   - Strictly compile-time unrolled constant indexing on q[E], o[E] -> 0 AMDGPUPromoteAlloca (§1.13)
//   - <= 64 VGPR, 0 spills, 0 priv, 0 IEEE-754 bit diffs vs untiled LQ=8 FP32 attention
__global__ void __launch_bounds__(256, 2)
k_vit_attn_tile16_v055(const float* __restrict__ qkv,       // [total_raw, 3 * n_heads * head_dim]
                       const int32_t* __restrict__ cu_seqlens,
                       const int32_t* __restrict__ img_id,  // [total_raw]
                       __half* __restrict__ out_f16,        // [total_raw, n_heads * head_dim] (optional)
                       float* __restrict__ out_f32,         // [total_raw, n_heads * head_dim] (optional)
                       int total_raw, int n_heads, int head_dim, float scale) {
    GX_KACQ();
    constexpr int kLQ    = 8;
    constexpr int kE     = 16;
    constexpr int kTileK = 16;
    constexpr int kQPerBlk = 256 / kLQ;  // 32

    union TileLds {
        struct {
            float sk[kTileK][128];
            float sv[kTileK][128];
        } kv;
        struct {
            int beg[kQPerBlk];
            int end[kQPerBlk];
            int blk_beg;
            int blk_end;
        } rng;
    };
    __shared__ TileLds sm;

    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & (kLQ - 1);
    const int q_loc  = tid >> 3;  // 0..31
    const int h      = static_cast<int>(blockIdx.y);
    if (h >= n_heads) return;

    const int q_s    = static_cast<int>(blockIdx.x) * kQPerBlk + q_loc;
    const bool active = (q_s < total_raw);
    const int hidden = n_heads * head_dim;
    const int stride_qkv = 3 * hidden;
    const int d0     = h * head_dim;

    int my_beg = total_raw;
    int my_end = 0;
    float q[kE];
    float o[kE];
    if (active) {
        const int m = img_id[q_s];
        my_beg = cu_seqlens[m];
        my_end = cu_seqlens[m + 1];
        const float* qp = qkv + static_cast<int64_t>(q_s) * stride_qkv + d0;
#pragma unroll
        for (int i = 0; i < kE; ++i) {
            const int idx = lane + kLQ * i;
            q[i] = (idx < head_dim) ? qp[idx] : 0.0f;
            o[i] = 0.0f;
        }
    } else {
#pragma unroll
        for (int i = 0; i < kE; ++i) {
            q[i] = 0.0f;
            o[i] = 0.0f;
        }
    }

    if (lane == 0) {
        sm.rng.beg[q_loc] = my_beg;
        sm.rng.end[q_loc] = my_end;
    }
    __syncthreads();

    if (tid < 32) {
        int b = sm.rng.beg[tid];
        int e = sm.rng.end[tid];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int b2 = __shfl_xor(b, off, 32);
            const int e2 = __shfl_xor(e, off, 32);
            if (b2 < b) b = b2;
            if (e2 > e) e = e2;
        }
        if (tid == 0) {
            sm.rng.blk_beg = b;
            sm.rng.blk_end = e;
        }
    }
    __syncthreads();

    const int blk_beg = sm.rng.blk_beg;
    const int blk_end = sm.rng.blk_end;
    __syncthreads();

    const int c_lane = tid & 31;
    const int r_base = tid >> 5;  // 0..7
    const int k_off_base = hidden + d0;
    const int v_off_base = 2 * hidden + d0;

    float mx  = -3.402823466e+38f;
    float sum = 0.0f;

    for (int s0 = blk_beg; s0 < blk_end; s0 += kTileK) {
        const int cnt = (s0 + kTileK <= blk_end) ? kTileK : (blk_end - s0);
#pragma unroll 1
        for (int r = r_base; r < cnt; r += 8) {
            const int64_t row_off = static_cast<int64_t>(s0 + r) * stride_qkv;
            const float* kr = qkv + row_off + k_off_base;
            const float* vr = qkv + row_off + v_off_base;
#pragma unroll 1
            for (int c = c_lane; c < head_dim; c += 32) {
                sm.kv.sk[r][c] = kr[c];
                sm.kv.sv[r][c] = vr[c];
            }
        }
        __syncthreads();

        if (active && s0 < my_end && (s0 + cnt) > my_beg) {
            for (int ks = 0; ks < cnt; ++ks) {
                const int kv_pos = s0 + ks;
                if (kv_pos < my_beg || kv_pos >= my_end) continue;
                float s = 0.0f;
#pragma unroll
                for (int i = 0; i < kE; ++i) {
                    const int idx = lane + kLQ * i;
                    if (idx < head_dim) s = fmaf(q[i], sm.kv.sk[ks][idx], s);
                }
#pragma unroll
                for (int off = kLQ / 2; off > 0; off >>= 1) {
                    s += __shfl_xor(s, off, kLQ);
                }
                const float d      = s * scale;
                const float mx_new = fmaxf(mx, d);
                const float alpha  = (mx > -1e30f) ? __expf(mx - mx_new) : 0.0f;
                const float w      = __expf(d - mx_new);
                sum = fmaf(sum, alpha, w);
#pragma unroll
                for (int i = 0; i < kE; ++i) {
                    const int idx = lane + kLQ * i;
                    if (idx < head_dim) {
                        o[i] = fmaf(w, sm.kv.sv[ks][idx], o[i] * alpha);
                    }
                }
                mx = mx_new;
            }
        }
        __syncthreads();
    }

    if (active) {
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        if (out_f16) {
            __half* dst16 = out_f16 + static_cast<int64_t>(q_s) * hidden + d0;
#pragma unroll
            for (int i = 0; i < kE; ++i) {
                const int idx = lane + kLQ * i;
                if (idx < head_dim) dst16[idx] = __float2half_rn(o[i] * inv);
            }
        }
        if (out_f32) {
            float* dst32 = out_f32 + static_cast<int64_t>(q_s) * hidden + d0;
#pragma unroll
            for (int i = 0; i < kE; ++i) {
                const int idx = lane + kLQ * i;
                if (idx < head_dim) dst32[idx] = o[i] * inv;
            }
        }
    }
}

// ============================================================================
// 6c. v0.5.5 S3b (M27) Specialized D=72 32-Query/CTA Vectorized float4 ViT Attention
// ============================================================================
// 8x less global K/V traffic than 4-query k_vit_flash_attn_f32 (459 GB -> 57 GB on batch12),
// 2x fewer barriers (TILE_K=32), 128-bit float4 coalesced K/V loads (72 = 18 float4s),
// head-inner / qblk-outer grid for L2 row spatial locality across all 16 heads of each image,
// 18,432 B LDS (3 WG/CU), 0 spills, 0 AMDGPUPromoteAlloca, exact 0-ULP FP32 parity with
// k_vit_attn_tile16_v055 (identical LQ=8 shfl_xor & sequential online-softmax order).
__global__ void __launch_bounds__(256, 3)
k_vit_attn_d72_q32_v055(const float* __restrict__ qkv,       // [total_raw, 3 * n_heads * 72]
                        const int32_t* __restrict__ cu_seqlens,
                        const int32_t* __restrict__ img_id,  // [total_raw]
                        __half* __restrict__ out_f16,        // [total_raw, n_heads * 72] (optional)
                        float* __restrict__ out_f32,         // [total_raw, n_heads * 72] (optional)
                        int total_raw, int n_heads) {
    GX_KACQ();
    constexpr int kHD      = 72;
    constexpr int kHD4     = kHD >> 2;  // 18 float4s per row (strictly 16B-aligned!)
    constexpr int kLQ      = 8;
    constexpr int kE       = 9;         // exact 8 * 9 == 72 (zero tail branch!)
    constexpr int kTileK   = 32;
    constexpr int kQPerBlk = 32;        // 256 / 8
    constexpr float kScale = 0.11785113019775793f;  // 1.0f / sqrtf(72.0f)

    union TileLds72 {
        struct {
            float sk[kTileK][kHD];
            float sv[kTileK][kHD];
        } kv;
        struct {
            int beg[kQPerBlk];
            int end[kQPerBlk];
            int blk_beg;
            int blk_end;
        } rng;
    };
    __shared__ __align__(16) TileLds72 sm;

    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & (kLQ - 1);
    const int q_loc = tid >> 3;  // 0..31
    // Grid: blockIdx.x = head (0..n_heads-1), blockIdx.y = q_blk -> all 16 heads of one image
    // share the same qkv rows in L2 simultaneously!
    const int h     = static_cast<int>(blockIdx.x);
    if (h >= n_heads) return;

    const int q_s     = static_cast<int>(blockIdx.y) * kQPerBlk + q_loc;
    const bool active = (q_s < total_raw);
    const int hidden     = n_heads * kHD;
    const int stride_qkv = 3 * hidden;
    const int d0         = h * kHD;

    int my_beg = total_raw;
    int my_end = 0;
    float q0 = 0.f, q1 = 0.f, q2 = 0.f, q3 = 0.f, q4 = 0.f, q5 = 0.f, q6 = 0.f, q7 = 0.f, q8 = 0.f;
    float o0 = 0.f, o1 = 0.f, o2 = 0.f, o3 = 0.f, o4 = 0.f, o5 = 0.f, o6 = 0.f, o7 = 0.f, o8 = 0.f;
    if (active) {
        const int m = img_id[q_s];
        my_beg = cu_seqlens[m];
        my_end = cu_seqlens[m + 1];
        const float* qp = qkv + static_cast<int64_t>(q_s) * stride_qkv + d0;
        q0 = qp[lane + 0];  q1 = qp[lane + 8];  q2 = qp[lane + 16];
        q3 = qp[lane + 24]; q4 = qp[lane + 32]; q5 = qp[lane + 40];
        q6 = qp[lane + 48]; q7 = qp[lane + 56]; q8 = qp[lane + 64];
    }

    if (lane == 0) {
        sm.rng.beg[q_loc] = my_beg;
        sm.rng.end[q_loc] = my_end;
    }
    __syncthreads();

    if (tid < 32) {
        int b = sm.rng.beg[tid];
        int e = sm.rng.end[tid];
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const int b2 = __shfl_xor(b, off, 32);
            const int e2 = __shfl_xor(e, off, 32);
            if (b2 < b) b = b2;
            if (e2 > e) e = e2;
        }
        if (tid == 0) {
            sm.rng.blk_beg = b;
            sm.rng.blk_end = e;
        }
    }
    __syncthreads();

    const int blk_beg = sm.rng.blk_beg;
    const int blk_end = sm.rng.blk_end;
    __syncthreads();

    const int k_off_base = hidden + d0;
    const int v_off_base = 2 * hidden + d0;

    float mx  = -3.402823466e+38f;
    float sum = 0.0f;

    for (int s0 = blk_beg; s0 < blk_end; s0 += kTileK) {
        const int cnt = (s0 + kTileK <= blk_end) ? kTileK : (blk_end - s0);
        const int n_f4 = cnt * kHD4;
        for (int idx = tid; idx < n_f4; idx += 256) {
            const int r  = idx / kHD4;
            const int c4 = idx - r * kHD4;
            const int64_t row_off = static_cast<int64_t>(s0 + r) * stride_qkv;
            *reinterpret_cast<float4*>(&sm.kv.sk[r][c4 << 2]) =
                *reinterpret_cast<const float4*>(qkv + row_off + k_off_base + (c4 << 2));
            *reinterpret_cast<float4*>(&sm.kv.sv[r][c4 << 2]) =
                *reinterpret_cast<const float4*>(qkv + row_off + v_off_base + (c4 << 2));
        }
        __syncthreads();

        if (active && s0 < my_end && (s0 + cnt) > my_beg) {
            for (int ks = 0; ks < cnt; ++ks) {
                const int kv_pos = s0 + ks;
                if (kv_pos < my_beg || kv_pos >= my_end) continue;
                const float* kr = sm.kv.sk[ks];
                float s = 0.0f;
                s = fmaf(q0, kr[lane + 0],  s);
                s = fmaf(q1, kr[lane + 8],  s);
                s = fmaf(q2, kr[lane + 16], s);
                s = fmaf(q3, kr[lane + 24], s);
                s = fmaf(q4, kr[lane + 32], s);
                s = fmaf(q5, kr[lane + 40], s);
                s = fmaf(q6, kr[lane + 48], s);
                s = fmaf(q7, kr[lane + 56], s);
                s = fmaf(q8, kr[lane + 64], s);
                s += __shfl_xor(s, 4, kLQ);
                s += __shfl_xor(s, 2, kLQ);
                s += __shfl_xor(s, 1, kLQ);

                const float d      = s * kScale;
                const float mx_new = fmaxf(mx, d);
                const float alpha  = (mx > -1e30f) ? __expf(mx - mx_new) : 0.0f;
                const float w      = __expf(d - mx_new);
                sum = fmaf(sum, alpha, w);

                const float* vr = sm.kv.sv[ks];
                o0 = fmaf(w, vr[lane + 0],  o0 * alpha);
                o1 = fmaf(w, vr[lane + 8],  o1 * alpha);
                o2 = fmaf(w, vr[lane + 16], o2 * alpha);
                o3 = fmaf(w, vr[lane + 24], o3 * alpha);
                o4 = fmaf(w, vr[lane + 32], o4 * alpha);
                o5 = fmaf(w, vr[lane + 40], o5 * alpha);
                o6 = fmaf(w, vr[lane + 48], o6 * alpha);
                o7 = fmaf(w, vr[lane + 56], o7 * alpha);
                o8 = fmaf(w, vr[lane + 64], o8 * alpha);
                mx = mx_new;
            }
        }
        __syncthreads();
    }

    if (active) {
        const float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
        if (out_f16) {
            __half* dst16 = out_f16 + static_cast<int64_t>(q_s) * hidden + d0;
            dst16[lane + 0]  = __float2half_rn(o0 * inv);
            dst16[lane + 8]  = __float2half_rn(o1 * inv);
            dst16[lane + 16] = __float2half_rn(o2 * inv);
            dst16[lane + 24] = __float2half_rn(o3 * inv);
            dst16[lane + 32] = __float2half_rn(o4 * inv);
            dst16[lane + 40] = __float2half_rn(o5 * inv);
            dst16[lane + 48] = __float2half_rn(o6 * inv);
            dst16[lane + 56] = __float2half_rn(o7 * inv);
            dst16[lane + 64] = __float2half_rn(o8 * inv);
        }
        if (out_f32) {
            float* dst32 = out_f32 + static_cast<int64_t>(q_s) * hidden + d0;
            dst32[lane + 0]  = o0 * inv;
            dst32[lane + 8]  = o1 * inv;
            dst32[lane + 16] = o2 * inv;
            dst32[lane + 24] = o3 * inv;
            dst32[lane + 32] = o4 * inv;
            dst32[lane + 40] = o5 * inv;
            dst32[lane + 48] = o6 * inv;
            dst32[lane + 56] = o7 * inv;
            dst32[lane + 64] = o8 * inv;
        }
    }
}

// ============================================================================
// 7. Inline Host Launch Wrappers
// ============================================================================

static inline bool launch_vit_unpack_to_f16(uint32_t ggml_type,
                                            const void* d_raw,
                                            __half* d_f16,
                                            int64_t n_elems,
                                            hipStream_t st) {
    if (n_elems <= 0) return true;
    if (ggml_type == kGgmlTypeF16) {
        if (d_raw != static_cast<const void*>(d_f16)) {
            return hipMemcpyAsync(d_f16, d_raw, static_cast<size_t>(n_elems) * sizeof(__half),
                                  hipMemcpyDeviceToDevice, st) == hipSuccess;
        }
        return true;
    }
    if (ggml_type == kGgmlTypeBF16) {
        const unsigned grid = static_cast<unsigned>((n_elems + 1023) / 1024);
        k_vit_unpack_bf16_to_f16<<<grid, 256, 0, st>>>(
            static_cast<const uint16_t*>(d_raw), d_f16, n_elems);
        return hipGetLastError() == hipSuccess;
    }
    if (ggml_type == kGgmlTypeF32) {
        const unsigned grid = static_cast<unsigned>((n_elems + 1023) / 1024);
        k_vit_unpack_f32_to_f16<<<grid, 256, 0, st>>>(
            static_cast<const float*>(d_raw), d_f16, n_elems);
        return hipGetLastError() == hipSuccess;
    }
    if (ggml_type == kGgmlTypeQ8_0) {
        if ((n_elems & 31) != 0) return false;
        const int64_t nb = n_elems >> 5;
        const unsigned grid = static_cast<unsigned>((nb + 7) / 8);
        k_vit_dequant_q8_0_to_f16<<<grid, 256, 0, st>>>(
            static_cast<const uint8_t*>(d_raw), d_f16, nb);
        return hipGetLastError() == hipSuccess;
    }
    if (ggml_type == kGgmlTypeMXFP4) {
        if ((n_elems & 31) != 0) return false;
        const int64_t nb = n_elems >> 5;
        const unsigned grid = static_cast<unsigned>((nb + 7) / 8);
        k_vit_dequant_mxfp4_to_f16<<<grid, 256, 0, st>>>(
            static_cast<const uint8_t*>(d_raw), d_f16, nb);
        return hipGetLastError() == hipSuccess;
    }
    return false;
}

static inline bool launch_vit_f32_to_f16(const float* src, __half* dst,
                                         int64_t n_elems, hipStream_t st) {
    if (n_elems <= 0) return true;
    const unsigned grid = static_cast<unsigned>((n_elems + 1023) / 1024);
    k_vit_f32_to_f16<<<grid, 256, 0, st>>>(src, dst, n_elems);
    return hipGetLastError() == hipSuccess;
}

template <int EPILOGUE, bool OUT_F16 = false>
static inline bool launch_vit_wmma_gemm(const __half* W, const __half* X,
                                        const float* bias, const float* residual,
                                        float* Y_f32, __half* Y_f16,
                                        int M, int N, int K, hipStream_t st) {
    if ((K & 7) != 0 || M <= 0 || N <= 0 || K <= 0) return false;
    const int n_blks_256 = ((M + 255) / 256) * ((N + 127) / 128);
    if (M >= 1024 && N >= 512 && n_blks_256 >= 144) {
        k_vit_wmma_256x128x64<EPILOGUE, OUT_F16><<<static_cast<unsigned>(n_blks_256), 256, 0, st>>>(
            W, X, bias, residual, Y_f32, Y_f16, M, N, K);
        return hipGetLastError() == hipSuccess;
    }
    const int n_blks_128 = ((M + 127) / 128) * ((N + 127) / 128);
    if (M >= 512 && N >= 256 && n_blks_128 >= 96) {
        k_vit_wmma_128x128x64<EPILOGUE, OUT_F16><<<static_cast<unsigned>(n_blks_128), 256, 0, st>>>(
            W, X, bias, residual, Y_f32, Y_f16, M, N, K);
        return hipGetLastError() == hipSuccess;
    }
    const unsigned n_blks_64 = static_cast<unsigned>(((M + 127) / 128) * ((N + 63) / 64));
    k_vit_wmma_gemm<EPILOGUE, OUT_F16><<<n_blks_64, 256, 0, st>>>(
        W, X, bias, residual, Y_f32, Y_f16, M, N, K);
    return hipGetLastError() == hipSuccess;
}

static inline bool launch_vit_layernorm(const float* x, const float* gamma, const float* beta,
                                        __half* out_f16, float* out_f32,
                                        int N, int D, float eps, hipStream_t st) {
    if (N <= 0 || D <= 0) return false;
    k_vit_layernorm_f16_out<<<static_cast<unsigned>(N), 256, 0, st>>>(
        x, gamma, beta, out_f16, out_f32, N, D, eps);
    return hipGetLastError() == hipSuccess;
}

static inline bool launch_vit_add_pos_embed(float* x, const float* pos_embd,
                                            const int32_t* grid_h, const int32_t* grid_w,
                                            const int32_t* img_id, const int32_t* img_h_grid,
                                            const int32_t* img_w_grid,
                                            int total_raw, int hidden, int pos_grid,
                                            hipStream_t st) {
    if (total_raw <= 0) return true;
    k_vit_add_pos_embed<<<static_cast<unsigned>(total_raw), 256, 0, st>>>(
        x, pos_embd, grid_h, grid_w, img_id, img_h_grid, img_w_grid,
        total_raw, hidden, pos_grid);
    return hipGetLastError() == hipSuccess;
}

static inline bool launch_vit_rope_2d_qkv(float* qkv, const int32_t* grid_h, const int32_t* grid_w,
                                          int total_raw, int n_heads, int head_dim, float theta,
                                          hipStream_t st) {
    if (total_raw <= 0) return true;
    k_vit_rope_2d_qkv<<<static_cast<unsigned>(total_raw), 256, 0, st>>>(
        qkv, grid_h, grid_w, total_raw, n_heads, head_dim, theta);
    return hipGetLastError() == hipSuccess;
}

static inline bool vit_tile16_env_enabled() noexcept {
    const char* v = std::getenv("GX_V055_VIT_TILE16");
    return (v != nullptr && *v != '\0' && std::atoi(v) != 0);
}

static inline bool vit_attn_legacy_env_enabled() noexcept {
    const char* v = std::getenv("GX_V055_VIT_ATTN_LEGACY");
    return (v != nullptr && *v != '\0' && std::atoi(v) != 0);
}

static inline bool launch_vit_flash_attn_v055(const float* qkv, const int32_t* cu_seqlens,
                                              const int32_t* img_id, __half* out_f16, float* out_f32,
                                              int total_raw, int n_heads, int head_dim, hipStream_t st) {
    if (total_raw <= 0) return true;
    if (head_dim <= 0 || head_dim > 128) return false;
    if (head_dim == 72) {
        if (vit_tile16_env_enabled()) {
            const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
            const dim3 grid(static_cast<unsigned>((total_raw + 31) / 32),
                            static_cast<unsigned>(n_heads));
            k_vit_attn_tile16_v055<<<grid, 256, 0, st>>>(
                qkv, cu_seqlens, img_id, out_f16, out_f32, total_raw, n_heads, head_dim, scale);
            return hipGetLastError() == hipSuccess;
        }
        if (vit_attn_legacy_env_enabled()) {
            const dim3 grid(static_cast<unsigned>((total_raw + 3) / 4),
                            static_cast<unsigned>(n_heads));
            k_vit_flash_attn_f32<<<grid, 128, 0, st>>>(
                qkv, cu_seqlens, img_id, out_f16, out_f32, total_raw, n_heads);
            return hipGetLastError() == hipSuccess;
        }
        const dim3 grid(static_cast<unsigned>(n_heads),
                        static_cast<unsigned>((total_raw + 31) / 32));
        k_vit_attn_d72_q32_v055<<<grid, 256, 0, st>>>(
            qkv, cu_seqlens, img_id, out_f16, out_f32, total_raw, n_heads);
        return hipGetLastError() == hipSuccess;
    }
    const float scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const dim3 grid(static_cast<unsigned>((total_raw + 31) / 32),
                    static_cast<unsigned>(n_heads));
    k_vit_attn_tile16_v055<<<grid, 256, 0, st>>>(
        qkv, cu_seqlens, img_id, out_f16, out_f32, total_raw, n_heads, head_dim, scale);
    return hipGetLastError() == hipSuccess;
}

static inline bool launch_vit_flash_attn(const float* qkv, const int32_t* cu_seqlens,
                                         const int32_t* img_id, __half* out_f16, float* out_f32,
                                         int total_raw, int n_heads, hipStream_t st) {
    return launch_vit_flash_attn_v055(qkv, cu_seqlens, img_id, out_f16, out_f32,
                                      total_raw, n_heads, 72, st);
}

}  // namespace vis
}  // namespace gx
