// plans/w4a4_wmma_fast.hip — Double-Buffered BK=64 High-TOPS RDNA3 iu4 WMMA W4A4 & W4A8 GEMM
//
// Upgrades the BK=32 single-buffered kernel in probe_w4a4_wmma.hip (42-100 TOPS) to:
//   - BM=128 (weight rows), BN=64 (tokens), BK=64 (2 x G=32 groups per iteration)
//   - 256 threads (8 warps = 4x2 warp grid; each warp computes 32 rows x 32 tokens = 2x2 WMMA tiles)
//   - 128-bit coalesced uint4 global loads (1 uint4/thread for W, 1 uint4/thread for tid<128 on X)
//   - Software-pipelined register prefetch overlapped with 16 WMMAs/warp (128 WMMAs/block)
//   - Single __syncthreads() per BK=64 iteration (2x fewer barriers, 100% hidden global latency)
//   - Padded LDS stride=9 uint32s (gcd(9,32)=1 -> 100% bank-conflict-free)
//
// Note: requires K % 64 == 0 (all QFN dense/HC/shexp K in {320, 640, 2560, 3072, 6144, 10240}
// are exact multiples of 64!). For G=16, keep k_w4a4_wmma<16> / k_w4a8_wmma<16> from probe.
#pragma once

namespace gx {
namespace tp2 {

using v2i32_w4 = int __attribute__((ext_vector_type(2)));
using v8i32_w4 = int __attribute__((ext_vector_type(8)));
using v8f32_w4 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float w4_h2f_fast(uint16_t u) {
    __half h;
    __builtin_memcpy(&h, &u, 2);
    return __half2float(h);
}

// ============================================================================
// High-TOPS Double-Buffered W4A4 GEMM (G = 32, K % 64 == 0)
// Grid: dim3((M + 127) / 128, (N + 63) / 64), Block: 256 threads (8 warps)
// ============================================================================
__global__ void __launch_bounds__(256, 3)
k_w4a4_wmma_fast_g32(const uint8_t* __restrict__ W_q4,   // [M, K/2]
                     const uint16_t* __restrict__ W_sc,  // [M, K/32] f16
                     const uint8_t* __restrict__ X_q4,   // [N, K/2]
                     const float* __restrict__ X_sc,     // [N, K/32] f32
                     float* __restrict__ Y,              // [N, M] f32
                     int M, int N, int K) {
    constexpr int BM = 128, BN = 64, BK = 64;
    const int m0 = (int)blockIdx.x * BM;
    const int n0 = (int)blockIdx.y * BN;
    const int tid = (int)threadIdx.x;  // 0..255
    const int wid = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const int w_m = wid & 3;           // 0..3 -> +0, 32, 64, 96 rows
    const int w_n = wid >> 2;          // 0..1 -> +0, 32 tokens

    __shared__ uint32_t smW[2][BM][9];
    __shared__ uint32_t smX[2][BN][9];
    __shared__ float    smWs[2][BM][2];
    __shared__ float    smXs[2][BN][2];

    v8f32_w4 acc[2][2];
#pragma unroll
    for (int wn = 0; wn < 2; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int k_bytes = K >> 1;
    const int k_groups = K >> 5;

    // Co-op load mapping: 256 threads load 128 rows x 2 uint4s of W; tid<128 load 64 rows x 2 uint4s of X
    const int w_row = tid >> 1;   // 0..127
    const int w_h   = tid & 1;    // 0 or 1 (which 16-byte half of the 32B BK=64 slice)
    const int gm = m0 + w_row;
    const bool w_ok = (gm < M);

    const int x_row = tid >> 1;   // 0..63 (for tid < 128)
    const int x_h   = tid & 1;
    const int gn = n0 + x_row;
    const bool x_ok = (tid < 128) && (gn < N);

    auto fetch_tile = [&](int k0, uint4& pw, uint4& px, float& ws0, float& ws1, float& xs0, float& xs1) {
        const int kb = k0 >> 1;
        const int kg = k0 >> 5;
        if (w_ok) {
            pw = *(const uint4*)(W_q4 + (int64_t)gm * k_bytes + kb + w_h * 16);
            if (w_h == 0) {
                const uint32_t pair = *(const uint32_t*)(W_sc + (int64_t)gm * k_groups + kg);
                ws0 = w4_h2f_fast((uint16_t)(pair & 0xFFFFu));
                ws1 = w4_h2f_fast((uint16_t)(pair >> 16));
            }
        } else {
            pw = {0, 0, 0, 0};
            ws0 = 0.0f; ws1 = 0.0f;
        }
        if (tid < 128) {
            if (x_ok) {
                px = *(const uint4*)(X_q4 + (int64_t)gn * k_bytes + kb + x_h * 16);
                if (x_h == 0) {
                    const float2 pair = *(const float2*)(X_sc + (int64_t)gn * k_groups + kg);
                    xs0 = pair.x;
                    xs1 = pair.y;
                }
            } else {
                px = {0, 0, 0, 0};
                xs0 = 0.0f; xs1 = 0.0f;
            }
        }
    };

    auto store_tile = [&](int stg, const uint4& pw, const uint4& px, float ws0, float ws1, float xs0, float xs1) {
        smW[stg][w_row][w_h * 4 + 0] = pw.x;
        smW[stg][w_row][w_h * 4 + 1] = pw.y;
        smW[stg][w_row][w_h * 4 + 2] = pw.z;
        smW[stg][w_row][w_h * 4 + 3] = pw.w;
        if (w_h == 0) {
            smWs[stg][w_row][0] = ws0;
            smWs[stg][w_row][1] = ws1;
        }
        if (tid < 128) {
            smX[stg][x_row][x_h * 4 + 0] = px.x;
            smX[stg][x_row][x_h * 4 + 1] = px.y;
            smX[stg][x_row][x_h * 4 + 2] = px.z;
            smX[stg][x_row][x_h * 4 + 3] = px.w;
            if (x_h == 0) {
                smXs[stg][x_row][0] = xs0;
                smXs[stg][x_row][1] = xs1;
            }
        }
    };

    uint4 pw, px;
    float ws0 = 0.f, ws1 = 0.f, xs0 = 0.f, xs1 = 0.f;
    fetch_tile(0, pw, px, ws0, ws1, xs0, xs1);
    store_tile(0, pw, px, ws0, ws1, xs0, xs1);
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int nxt = cur ^ 1;
        const bool has_next = (k0 + BK < K);
        if (has_next) fetch_tile(k0 + BK, pw, px, ws0, ws1, xs0, xs1);

        // Two G=32 groups inside this BK=64 slice
#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
            v8i32_w4 iacc[2][2];
#pragma unroll
            for (int wn = 0; wn < 2; ++wn)
#pragma unroll
                for (int wm = 0; wm < 2; ++wm)
                    iacc[wn][wm] = {0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int wc = grp * 4 + ks * 2;
                v2i32_w4 a_frag[2], b_frag[2];
#pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const int r = w_n * 32 + wn * 16 + l16;
                    a_frag[wn][0] = (int)smX[cur][r][wc + 0];
                    a_frag[wn][1] = (int)smX[cur][r][wc + 1];
                }
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r = w_m * 32 + wm * 16 + l16;
                    b_frag[wm][0] = (int)smW[cur][r][wc + 0];
                    b_frag[wm][1] = (int)smW[cur][r][wc + 1];
                }
#pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        iacc[wn][wm] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                            true, a_frag[wn], true, b_frag[wm], iacc[wn][wm], false);
                    }
                }
            }

            float wsc[2];
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) wsc[wm] = smWs[cur][w_m * 32 + wm * 16 + l16][grp];
#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float xs = smXs[cur][w_n * 32 + wn * 16 + i * 2 + half][grp];
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm) {
                        acc[wn][wm][i] = fmaf((float)iacc[wn][wm][i], wsc[wm] * xs, acc[wn][wm][i]);
                    }
                }
            }
        }

        if (has_next) {
            store_tile(nxt, pw, px, ws0, ws1, xs0, xs1);
            __syncthreads();
            cur = nxt;
        }
    }

#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int m = m0 + w_m * 32 + wm * 16 + l16;
            if (m < M) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = n0 + w_n * 32 + wn * 16 + i * 2 + half;
                    if (t < N) Y[(int64_t)t * M + m] = acc[wn][wm][i];
                }
            }
        }
    }
}

// ============================================================================
// G = K epilogue-only iu4 GEMM (pure v8i32 accumulation, ONE rescale at the end)
//
// Derived from k_w4a4_wmma_fast_g32 (§45.6a). The i32 accumulator now spans the WHOLE K loop:
// zero v8f32 accumulation, zero LDS scale arrays, zero v_cvt/v_fma exits inside the loop, so
// the per-group data-dependent chain is gone and the wave can run at its i32-WMMA issue rate.
// Overflow: |dot| <= K * 7 * 7 = 2560 * 49 = 125,440 for the QFN expert shapes, far inside i32.
// Grid: dim3((M + 127) / 128, (N + 63) / 64), Block: 256 threads (8 warps)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_w4a4_wmma_fast_gk(const uint8_t* __restrict__ W_q4,   // [M, K/2]
                    const float* __restrict__ W_sc,     // [M]   one scale per weight row
                    const uint8_t* __restrict__ X_q4,   // [N, K/2]
                    const float* __restrict__ X_sc,     // [N]   one scale per token
                    float* __restrict__ Y,              // [N, M] f32
                    int M, int N, int K) {
    constexpr int BM = 128, BN = 64, BK = 64;
    const int m0 = (int)blockIdx.x * BM;
    const int n0 = (int)blockIdx.y * BN;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int half = lane >> 4;
    const int w_m = wid & 3;
    const int w_n = wid >> 2;

    __shared__ uint32_t smW[2][BM][9];
    __shared__ uint32_t smX[2][BN][9];

    v8i32_w4 iacc[2][2];
#pragma unroll
    for (int wn = 0; wn < 2; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) iacc[wn][wm] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int k_bytes = K >> 1;
    const int w_row = tid >> 1;
    const int w_h = tid & 1;
    const int gm = m0 + w_row;
    const bool w_ok = (gm < M);
    const int x_row = tid >> 1;
    const int x_h = tid & 1;
    const int gn = n0 + x_row;
    const bool x_ok = (tid < 128) && (gn < N);

    auto fetch_tile = [&](int k0, uint4& pw, uint4& px) {
        const int kb = k0 >> 1;
        pw = w_ok ? *(const uint4*)(W_q4 + (int64_t)gm * k_bytes + kb + w_h * 16)
                  : uint4{0, 0, 0, 0};
        if (tid < 128) {
            px = x_ok ? *(const uint4*)(X_q4 + (int64_t)gn * k_bytes + kb + x_h * 16)
                      : uint4{0, 0, 0, 0};
        }
    };
    auto store_tile = [&](int stg, const uint4& pw, const uint4& px) {
        smW[stg][w_row][w_h * 4 + 0] = pw.x;
        smW[stg][w_row][w_h * 4 + 1] = pw.y;
        smW[stg][w_row][w_h * 4 + 2] = pw.z;
        smW[stg][w_row][w_h * 4 + 3] = pw.w;
        if (tid < 128) {
            smX[stg][x_row][x_h * 4 + 0] = px.x;
            smX[stg][x_row][x_h * 4 + 1] = px.y;
            smX[stg][x_row][x_h * 4 + 2] = px.z;
            smX[stg][x_row][x_h * 4 + 3] = px.w;
        }
    };

    uint4 pw, px;
    fetch_tile(0, pw, px);
    store_tile(0, pw, px);
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BK) {
        const int nxt = cur ^ 1;
        const bool has_next = (k0 + BK < K);
        if (has_next) fetch_tile(k0 + BK, pw, px);

#pragma unroll
        for (int grp = 0; grp < 2; ++grp) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int wc = grp * 4 + ks * 2;
                v2i32_w4 a_frag[2], b_frag[2];
#pragma unroll
                for (int wn = 0; wn < 2; ++wn) {
                    const int r = w_n * 32 + wn * 16 + l16;
                    a_frag[wn][0] = (int)smX[cur][r][wc + 0];
                    a_frag[wn][1] = (int)smX[cur][r][wc + 1];
                }
#pragma unroll
                for (int wm = 0; wm < 2; ++wm) {
                    const int r = w_m * 32 + wm * 16 + l16;
                    b_frag[wm][0] = (int)smW[cur][r][wc + 0];
                    b_frag[wm][1] = (int)smW[cur][r][wc + 1];
                }
#pragma unroll
                for (int wn = 0; wn < 2; ++wn)
#pragma unroll
                    for (int wm = 0; wm < 2; ++wm)
                        iacc[wn][wm] = __builtin_amdgcn_wmma_i32_16x16x16_iu4_w32(
                            true, a_frag[wn], true, b_frag[wm], iacc[wn][wm], false);
            }
        }

        if (has_next) {
            store_tile(nxt, pw, px);
            __syncthreads();
            cur = nxt;
        }
    }

#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int m = m0 + w_m * 32 + wm * 16 + l16;
            if (m < M) {
                const float sw = W_sc[m];
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = n0 + w_n * 32 + wn * 16 + i * 2 + half;
                    if (t < N) Y[(int64_t)t * M + m] = (float)iacc[wn][wm][i] * (sw * X_sc[t]);
                }
            }
        }
    }
}

}  // namespace tp2
}  // namespace gx
