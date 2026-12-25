// src/prefill/prefill_dense_w7a.hip — Wave 7A.2 Per-Card Dense Prefill WMMA Upgrade (`BK=64, GM=8`)
//
// Computes: Y[N][M] (f32) = (ADD ? Y[N][M] : 0) + X[N][K] (f16) @ W[M][K]^T (f16)
//   - W: [M, K] row-major __half (weight rows)
//   - X: [N, K] row-major __half (token activations)
//   - Y: [N, M] row-major float
//
// Design (distilled from Strata-rdna3 `wmma_gemm.cu` `pfg::kernel_bk64`, adapted to gfx11-engine layout):
//   - 0-ULP bit-identical K-reduction order to `k_f16_f32_wmma_fast` and `k_w6d3_wmma_swz`
//     (exact linear K = 0, 16, 32, 48, ... FP32 WMMA accumulation).
//   - 0 B extra VRAM (works on tight-VRAM IQ3_S, Q2_0, and Qwen4-35B without hipBLASLt workspace).
//   - Single-buffered padded LDS (`LDK = 64 + 8 = 72` halves = 144 B/row -> bank-conflict-free
//     `ds_store_b128` & `ds_load_b128`), next BK=64 tile prefetched into explicit named `uint4`
//     registers (no runtime-indexed local arrays -> GUARDRAILS §1.13 compliant, 0 spills).
//   - Streaming `a_frag` inside `k_w7a_wmma_256x128x64` cuts peak VGPRs by 24 vs holding all
//     `a0..a3` + `b0..b3` simultaneously, keeping VGPRs safely below the 256-VGPR spill cliff.
//   - Three shapes sharing identical exact math:
//       1) `k_w7a_wmma_256x128x64<ADD>` (BM=256, BN=128, BK=64, GM=8, 54 KB LDS): large M>=1024, N>=1024
//       2) `k_w7a_wmma_128x128x64<ADD>` (BM=128, BN=128, BK=64, GM=8, 36 KB LDS): mid M>=512, N>=512
//       3) `k_w7a_wmma_128x64x64<ADD>`  (BM=128, BN=64,  BK=64, GM=8, 27 KB LDS, 2 WG/CU): small M=256..640
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

namespace gx_w7a {

using v16f16_d7 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_d7  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ void d7_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ v16f16_d7 d7_ld_frag(const _Float16* p) {
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(v16f16_d7, w);
}

// ============================================================================
// 1. BM=256 (weight rows M) x BN=128 (tokens N) x BK=64, GM=8 grouped L2 order
//    8 waves = 4 M-waves (64 rows/wave) x 2 N-waves (64 tokens/wave)
//    LDS: (256 + 128) * 72 * 2 = 55,296 B (1 WG/WGP, 4x arithmetic intensity)
// ============================================================================
template <bool ADD>
__global__ void __launch_bounds__(256, 1)
k_w7a_wmma_256x128x64(const __half* __restrict__ W,
                      const __half* __restrict__ X,
                      float* __restrict__ Y,
                      int M, int N, int K) {
    constexpr int BM = 256, BN = 128, BK = 64, LDK = 72, GM = 8;
    __shared__ __align__(16) _Float16 smW[BM][LDK];
    __shared__ __align__(16) _Float16 smX[BN][LDK];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 3;   // 0..3 -> +0, 64, 128, 192 weight rows
    const int w_n  = wid >> 2;  // 0..1 -> +0, 64 tokens

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int bid   = (int)blockIdx.x;
    const int grp   = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem   = bid - grp * (GM * num_n);
    const int mt    = first_m + (rem % gsize);
    const int nt    = rem / gsize;
    const int m0    = mt * BM;
    const int n0    = nt * BN;

    const int sr = tid >> 3;   // 0..31 rows per pass
    const int sq = tid & 7;    // 0..7 -> 8 halves (16 B) per thread
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    auto ldW = [&](int k0, int r) -> uint4 {
        const int gm = min(m0 + r, M - 1);
        return W_u4[(int64_t)gm * k_u4 + (k0 >> 3) + sq];
    };
    auto ldX = [&](int k0, int r) -> uint4 {
        const int gn = min(n0 + r, N - 1);
        return X_u4[(int64_t)gn * k_u4 + (k0 >> 3) + sq];
    };

    uint4 rw0, rw1, rw2, rw3, rw4, rw5, rw6, rw7;
    uint4 rx0, rx1, rx2, rx3;
    auto load_stage = [&](int k0) {
        rw0 = ldW(k0, sr);       rw1 = ldW(k0, sr + 32);
        rw2 = ldW(k0, sr + 64);  rw3 = ldW(k0, sr + 96);
        rw4 = ldW(k0, sr + 128); rw5 = ldW(k0, sr + 160);
        rw6 = ldW(k0, sr + 192); rw7 = ldW(k0, sr + 224);
        rx0 = ldX(k0, sr);       rx1 = ldX(k0, sr + 32);
        rx2 = ldX(k0, sr + 64);  rx3 = ldX(k0, sr + 96);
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

    v8f32_d7 acc[4][4];
#pragma unroll
    for (int wn = 0; wn < 4; ++wn)
#pragma unroll
        for (int wm = 0; wm < 4; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    d7_lds_barrier();

    const int wr = w_m * 64 + l16;
    const int xr = w_n * 64 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16_d7 b0 = d7_ld_frag(&smW[wr][ks]);
            const v16f16_d7 b1 = d7_ld_frag(&smW[wr + 16][ks]);
            const v16f16_d7 b2 = d7_ld_frag(&smW[wr + 32][ks]);
            const v16f16_d7 b3 = d7_ld_frag(&smW[wr + 48][ks]);
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const v16f16_d7 a = d7_ld_frag(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
                acc[wn][2] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b2, acc[wn][2]);
                acc[wn][3] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b3, acc[wn][3]);
            }
        }

        if (more) {
            d7_lds_barrier();
            store_stage();
            d7_lds_barrier();
        }
    }

#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
#pragma unroll
        for (int wm = 0; wm < 4; ++wm) {
            const int m = m0 + w_m * 64 + wm * 16 + l16;
            if (m < M) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 64 + wn * 16 + e * 2 + hi;
                    if (t < N) {
                        const int64_t idx = (int64_t)t * M + m;
                        if constexpr (ADD) Y[idx] += acc[wn][wm][e];
                        else               Y[idx]  = acc[wn][wm][e];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 2. BM=128 x BN=128 x BK=64, GM=8 grouped L2 order
//    8 waves = 4 M-waves (32 rows/wave) x 2 N-waves (64 tokens/wave)
//    LDS: (128 + 128) * 72 * 2 = 36,864 B (<= 128 VGPR, 0 spills)
// ============================================================================
template <bool ADD>
__global__ void __launch_bounds__(256, 1)
k_w7a_wmma_128x128x64(const __half* __restrict__ W,
                      const __half* __restrict__ X,
                      float* __restrict__ Y,
                      int M, int N, int K) {
    constexpr int BM = 128, BN = 128, BK = 64, LDK = 72, GM = 8;
    __shared__ __align__(16) _Float16 smW[BM][LDK];
    __shared__ __align__(16) _Float16 smX[BN][LDK];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 3;   // 0..3 -> +0, 32, 64, 96 weight rows
    const int w_n  = wid >> 2;  // 0..1 -> +0, 64 tokens

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int bid   = (int)blockIdx.x;
    const int grp   = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem   = bid - grp * (GM * num_n);
    const int mt    = first_m + (rem % gsize);
    const int nt    = rem / gsize;
    const int m0    = mt * BM;
    const int n0    = nt * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    auto ldW = [&](int k0, int r) -> uint4 {
        return W_u4[(int64_t)min(m0 + r, M - 1) * k_u4 + (k0 >> 3) + sq];
    };
    auto ldX = [&](int k0, int r) -> uint4 {
        return X_u4[(int64_t)min(n0 + r, N - 1) * k_u4 + (k0 >> 3) + sq];
    };

    uint4 rw0, rw1, rw2, rw3, rx0, rx1, rx2, rx3;
    auto load_stage = [&](int k0) {
        rw0 = ldW(k0, sr);      rw1 = ldW(k0, sr + 32);
        rw2 = ldW(k0, sr + 64); rw3 = ldW(k0, sr + 96);
        rx0 = ldX(k0, sr);      rx1 = ldX(k0, sr + 32);
        rx2 = ldX(k0, sr + 64); rx3 = ldX(k0, sr + 96);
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

    v8f32_d7 acc[4][2];
#pragma unroll
    for (int wn = 0; wn < 4; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    d7_lds_barrier();

    const int wr = w_m * 32 + l16;
    const int xr = w_n * 64 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16_d7 b0 = d7_ld_frag(&smW[wr][ks]);
            const v16f16_d7 b1 = d7_ld_frag(&smW[wr + 16][ks]);
#pragma unroll
            for (int wn = 0; wn < 4; ++wn) {
                const v16f16_d7 a = d7_ld_frag(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
            }
        }

        if (more) {
            d7_lds_barrier();
            store_stage();
            d7_lds_barrier();
        }
    }

#pragma unroll
    for (int wn = 0; wn < 4; ++wn) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int m = m0 + w_m * 32 + wm * 16 + l16;
            if (m < M) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 64 + wn * 16 + e * 2 + hi;
                    if (t < N) {
                        const int64_t idx = (int64_t)t * M + m;
                        if constexpr (ADD) Y[idx] += acc[wn][wm][e];
                        else               Y[idx]  = acc[wn][wm][e];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 3. BM=128 x BN=64 x BK=64, GM=8 grouped L2 order (high occupancy: 27.6 KB LDS, 2 WG/CU)
//    8 waves = 4 M-waves (32 rows/wave) x 2 N-waves (32 tokens/wave)
// ============================================================================
template <bool ADD>
__global__ void __launch_bounds__(256, 2)
k_w7a_wmma_128x64x64(const __half* __restrict__ W,
                     const __half* __restrict__ X,
                     float* __restrict__ Y,
                     int M, int N, int K) {
    constexpr int BM = 128, BN = 64, BK = 64, LDK = 72, GM = 8;
    __shared__ __align__(16) _Float16 smW[BM][LDK];
    __shared__ __align__(16) _Float16 smX[BN][LDK];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 3;   // 0..3 -> +0, 32, 64, 96 weight rows
    const int w_n  = wid >> 2;  // 0..1 -> +0, 32 tokens

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int bid   = (int)blockIdx.x;
    const int grp   = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem   = bid - grp * (GM * num_n);
    const int mt    = first_m + (rem % gsize);
    const int nt    = rem / gsize;
    const int m0    = mt * BM;
    const int n0    = nt * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    auto ldW = [&](int k0, int r) -> uint4 {
        return W_u4[(int64_t)min(m0 + r, M - 1) * k_u4 + (k0 >> 3) + sq];
    };
    auto ldX = [&](int k0, int r) -> uint4 {
        return X_u4[(int64_t)min(n0 + r, N - 1) * k_u4 + (k0 >> 3) + sq];
    };

    uint4 rw0, rw1, rw2, rw3, rx0, rx1;
    auto load_stage = [&](int k0) {
        rw0 = ldW(k0, sr);      rw1 = ldW(k0, sr + 32);
        rw2 = ldW(k0, sr + 64); rw3 = ldW(k0, sr + 96);
        rx0 = ldX(k0, sr);      rx1 = ldX(k0, sr + 32);
    };
    auto store_stage = [&]() {
        *reinterpret_cast<uint4*>(&smW[sr][8 * sq])      = rw0;
        *reinterpret_cast<uint4*>(&smW[sr + 32][8 * sq]) = rw1;
        *reinterpret_cast<uint4*>(&smW[sr + 64][8 * sq]) = rw2;
        *reinterpret_cast<uint4*>(&smW[sr + 96][8 * sq]) = rw3;
        *reinterpret_cast<uint4*>(&smX[sr][8 * sq])      = rx0;
        *reinterpret_cast<uint4*>(&smX[sr + 32][8 * sq]) = rx1;
    };

    v8f32_d7 acc[2][2];
#pragma unroll
    for (int wn = 0; wn < 2; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    d7_lds_barrier();

    const int wr = w_m * 32 + l16;
    const int xr = w_n * 32 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16_d7 b0 = d7_ld_frag(&smW[wr][ks]);
            const v16f16_d7 b1 = d7_ld_frag(&smW[wr + 16][ks]);
#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const v16f16_d7 a = d7_ld_frag(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
            }
        }

        if (more) {
            d7_lds_barrier();
            store_stage();
            d7_lds_barrier();
        }
    }

#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int m = m0 + w_m * 32 + wm * 16 + l16;
            if (m < M) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 32 + wn * 16 + e * 2 + hi;
                    if (t < N) {
                        const int64_t idx = (int64_t)t * M + m;
                        if constexpr (ADD) Y[idx] += acc[wn][wm][e];
                        else               Y[idx]  = acc[wn][wm][e];
                    }
                }
            }
        }
    }
}

// ============================================================================
// 4. §50.5 Probe #1 0-ULP QFN Small-M Dense WMMA Tiles (`64x64x64` & `64x128x64`)
//    Exact same BK=64 linear K-reduction order (0 bit diffs, 0 spills):
//      - `64x128x64`: hc_down_320 (`1.59x`), router_512 (`1.19x`)
//      - `64x64x64`:  sh_gu_640   (`1.06x`)
// ============================================================================
template <bool ADD>
__global__ void __launch_bounds__(128, 3)
k_s505_wmma_64x64x64(const __half* __restrict__ W,
                     const __half* __restrict__ X,
                     float* __restrict__ Y,
                     int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 64, LDK = 72, GM = 8;
    __shared__ __align__(16) _Float16 smW[BM][LDK];
    __shared__ __align__(16) _Float16 smX[BN][LDK];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 1;
    const int w_n  = wid >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int bid   = (int)blockIdx.x;
    const int grp   = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem   = bid - grp * (GM * num_n);
    const int mt    = first_m + (rem % gsize);
    const int nt    = rem / gsize;
    const int m0    = mt * BM;
    const int n0    = nt * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    auto ldW = [&](int k0, int r) -> uint4 {
        return W_u4[(int64_t)min(m0 + r, M - 1) * k_u4 + (k0 >> 3) + sq];
    };
    auto ldX = [&](int k0, int r) -> uint4 {
        return X_u4[(int64_t)min(n0 + r, N - 1) * k_u4 + (k0 >> 3) + sq];
    };

    uint4 rw0, rw1, rw2, rw3, rx0, rx1, rx2, rx3;
    auto load_stage = [&](int k0) {
        rw0 = ldW(k0, sr);      rw1 = ldW(k0, sr + 16);
        rw2 = ldW(k0, sr + 32); rw3 = ldW(k0, sr + 48);
        rx0 = ldX(k0, sr);      rx1 = ldX(k0, sr + 16);
        rx2 = ldX(k0, sr + 32); rx3 = ldX(k0, sr + 48);
    };
    auto store_stage = [&]() {
        *reinterpret_cast<uint4*>(&smW[sr][8 * sq])      = rw0;
        *reinterpret_cast<uint4*>(&smW[sr + 16][8 * sq]) = rw1;
        *reinterpret_cast<uint4*>(&smW[sr + 32][8 * sq]) = rw2;
        *reinterpret_cast<uint4*>(&smW[sr + 48][8 * sq]) = rw3;
        *reinterpret_cast<uint4*>(&smX[sr][8 * sq])      = rx0;
        *reinterpret_cast<uint4*>(&smX[sr + 16][8 * sq]) = rx1;
        *reinterpret_cast<uint4*>(&smX[sr + 32][8 * sq]) = rx2;
        *reinterpret_cast<uint4*>(&smX[sr + 48][8 * sq]) = rx3;
    };

    v8f32_d7 acc[2][2];
#pragma unroll
    for (int wn = 0; wn < 2; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    d7_lds_barrier();

    const int wr = w_m * 32 + l16;
    const int xr = w_n * 32 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16_d7 b0 = d7_ld_frag(&smW[wr][ks]);
            const v16f16_d7 b1 = d7_ld_frag(&smW[wr + 16][ks]);
#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const v16f16_d7 a = d7_ld_frag(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
            }
        }
        if (more) {
            d7_lds_barrier();
            store_stage();
            d7_lds_barrier();
        }
    }

#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int m = m0 + w_m * 32 + wm * 16 + l16;
            if (m < M) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 32 + wn * 16 + e * 2 + hi;
                    if (t < N) {
                        const int64_t idx = (int64_t)t * M + m;
                        if constexpr (ADD) Y[idx] += acc[wn][wm][e];
                        else               Y[idx]  = acc[wn][wm][e];
                    }
                }
            }
        }
    }
}

template <bool ADD>
__global__ void __launch_bounds__(256, 2)
k_s505_wmma_64x128x64(const __half* __restrict__ W,
                      const __half* __restrict__ X,
                      float* __restrict__ Y,
                      int M, int N, int K) {
    constexpr int BM = 64, BN = 128, BK = 64, LDK = 72, GM = 8;
    __shared__ __align__(16) _Float16 smW[BM][LDK];
    __shared__ __align__(16) _Float16 smX[BN][LDK];

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 1;
    const int w_n  = wid >> 1;

    const int num_m = (M + BM - 1) / BM;
    const int num_n = (N + BN - 1) / BN;
    const int bid   = (int)blockIdx.x;
    const int grp   = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize = min(GM, num_m - first_m);
    const int rem   = bid - grp * (GM * num_n);
    const int mt    = first_m + (rem % gsize);
    const int nt    = rem / gsize;
    const int m0    = mt * BM;
    const int n0    = nt * BN;

    const int sr = tid >> 3;
    const int sq = tid & 7;
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    auto ldW = [&](int k0, int r) -> uint4 {
        return W_u4[(int64_t)min(m0 + r, M - 1) * k_u4 + (k0 >> 3) + sq];
    };
    auto ldX = [&](int k0, int r) -> uint4 {
        return X_u4[(int64_t)min(n0 + r, N - 1) * k_u4 + (k0 >> 3) + sq];
    };

    uint4 rw0, rw1, rx0, rx1, rx2, rx3;
    auto load_stage = [&](int k0) {
        rw0 = ldW(k0, sr);      rw1 = ldW(k0, sr + 32);
        rx0 = ldX(k0, sr);      rx1 = ldX(k0, sr + 32);
        rx2 = ldX(k0, sr + 64); rx3 = ldX(k0, sr + 96);
    };
    auto store_stage = [&]() {
        *reinterpret_cast<uint4*>(&smW[sr][8 * sq])      = rw0;
        *reinterpret_cast<uint4*>(&smW[sr + 32][8 * sq]) = rw1;
        *reinterpret_cast<uint4*>(&smX[sr][8 * sq])      = rx0;
        *reinterpret_cast<uint4*>(&smX[sr + 32][8 * sq]) = rx1;
        *reinterpret_cast<uint4*>(&smX[sr + 64][8 * sq]) = rx2;
        *reinterpret_cast<uint4*>(&smX[sr + 96][8 * sq]) = rx3;
    };

    v8f32_d7 acc[2][2];
#pragma unroll
    for (int wn = 0; wn < 2; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    d7_lds_barrier();

    const int wr = w_m * 32 + l16;
    const int xr = w_n * 32 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16_d7 b0 = d7_ld_frag(&smW[wr][ks]);
            const v16f16_d7 b1 = d7_ld_frag(&smW[wr + 16][ks]);
#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const v16f16_d7 a = d7_ld_frag(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
            }
        }
        if (more) {
            d7_lds_barrier();
            store_stage();
            d7_lds_barrier();
        }
    }

#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int m = m0 + w_m * 32 + wm * 16 + l16;
            if (m < M) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 32 + wn * 16 + e * 2 + hi;
                    if (t < N) {
                        const int64_t idx = (int64_t)t * M + m;
                        if constexpr (ADD) Y[idx] += acc[wn][wm][e];
                        else               Y[idx]  = acc[wn][wm][e];
                    }
                }
            }
        }
    }
}

static inline bool launch_w7a_wmma_bk64(const __half* W, const __half* X, float* Y,
                                        int M, int N, int K, float beta, hipStream_t s,
                                        int force_mode = 0) {
    if (M <= 0 || N <= 0 || K <= 0 || (K & 63) != 0) return false;
    if (beta != 0.0f && beta != 1.0f) return false;
    int mode = force_mode;  // 1=256x128, 2=128x128, 3=128x64, 4=64x128, 5=64x64
    if (mode == 0) {
        if (K <= 320 && N < 4096) return false;
        const int blocks256 = ((M + 255) / 256) * ((N + 127) / 128);
        const int blocks128 = ((M + 127) / 128) * ((N + 127) / 128);
        if (M >= 1024 && N >= 1024 && K >= 512 && (M & 255) == 0 && blocks256 >= 160) mode = 1;
        else if ((M == 320 || (M == 512 && N <= 2048)) && N >= 512) mode = 4;
        else if (M == 640 && N >= 512 && N <= 2048) mode = 5;
        else if (M >= 512 && N >= 512 && blocks128 >= 96) mode = 2;
        else if (M >= 256 && N >= 512) mode = (M >= 320 && N <= 2048) ? 2 : 3;
        else return false;
    }
    const bool add = (beta != 0.0f);
    if (mode == 1) {
        const int blocks = ((M + 255) / 256) * ((N + 127) / 128);
        if (add) k_w7a_wmma_256x128x64<true> <<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
        else     k_w7a_wmma_256x128x64<false><<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
    } else if (mode == 2) {
        const int blocks = ((M + 127) / 128) * ((N + 127) / 128);
        if (add) k_w7a_wmma_128x128x64<true> <<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
        else     k_w7a_wmma_128x128x64<false><<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
    } else if (mode == 4) {
        const int blocks = ((M + 63) / 64) * ((N + 127) / 128);
        if (add) k_s505_wmma_64x128x64<true> <<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
        else     k_s505_wmma_64x128x64<false><<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
    } else if (mode == 5) {
        const int blocks = ((M + 63) / 64) * ((N + 63) / 64);
        if (add) k_s505_wmma_64x64x64<true>  <<<blocks, 128, 0, s>>>(W, X, Y, M, N, K);
        else     k_s505_wmma_64x64x64<false> <<<blocks, 128, 0, s>>>(W, X, Y, M, N, K);
    } else {
        const int blocks = ((M + 127) / 128) * ((N + 63) / 64);
        if (add) k_w7a_wmma_128x64x64<true> <<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
        else     k_w7a_wmma_128x64x64<false><<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
    }
    return hipGetLastError() == hipSuccess;
}

}  // namespace gx_w7a
