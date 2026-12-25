// src/prefill/prefill_w6d3_fast.hip — Roadmap v4 Wave 6D.3 (§48.4c):
// Per-Card Prefill Compute Breakthrough (Tier-2 probed on gfx1100, Neon reviewed):
//   - Bit 0 (1): 0-ULP Grouped L2-Swizzled FP16->FP32 WMMA (`k_w6d3_wmma_swz<ADD_Y, BNT, 32, 8>`,
//                GM=8, 0 spills, 0 B extra VRAM -> works on tight-VRAM IQ3_S + Q2_0 + 35B,
//                91-99 TF/card, 1.3-4.4x faster than shipped BM=64 WMMA, maxabs=0.00e+00).
//   - Bit 1 (2): Fast GDN `ab` WMMA (`k_w6d3_gdn_ab_wmma`, reads cached C.xh + BF16 alpha/beta
//                directly -> 0 B extra VRAM, 0 weight repack, ~16x faster than 49K-block k_pfc_gdn_ab,
//                cos=1.000000); falls back to 0-ULP `k_w6d3_gdn_ab_exact` when Bit 1 is off.
//   - Bit 2 (4): 0-ULP Higher-Occupancy GDN `conv32` (`k_w6d3_gdn_conv32<KQKV, 4>`, 64 thr/blk ->
//                80 blocks across 96 CUs, 1.30-1.57x faster, maxabs=0.00e+00).
//   - Bit 3 (8): 0-ULP Double-Buffered Native IQ3_S/IQ/K-quant MoE v4 (`k_pfc_moe_*_wmma_v4_iq`
//                in prefill_moe_wmma_v4.hip, 1.26-1.44x gu speedup, 0 spills, hb_diff=0).
//
// Guardrails: zero pageable D2H (§1.9), zero runtime-indexed register arrays (§1.13), 0 spills.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "kernels/f16_f32_wmma_fast.hip"
#include "prefill/prefill_w6d4_fast.hip"

namespace gx_w6d3 {

using v16f16_t = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_t  = float    __attribute__((ext_vector_type(8)));

static inline int w6d3_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_PF_W6D3_MASK");
        return e ? std::atoi(e) : 15;
    }();
    return v;
}

__device__ __forceinline__ float w6d3_bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
__device__ __forceinline__ float w6d3_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float w6d3_silu(float x) { return x * (1.0f / (1.0f + __expf(-x))); }

// ============================================================================
// Bit 0: 0-ULP Grouped L2-Swizzled FP16->FP32 WMMA GEMM (BM=128, BNT=64/128, BK=32, GM=8)
// ============================================================================
template <bool ADD_Y, int BNT, int BKT, int GM>
__global__ void __launch_bounds__(256, 2)
k_w6d3_wmma_swz(const __half* __restrict__ W, const __half* __restrict__ X,
                float* __restrict__ Y, int M, int N, int K) {
    static_assert(BKT == 32, "k_w6d3_wmma_swz expects BKT == 32");
    static_assert(BNT == 64 || BNT == 128, "k_w6d3_wmma_swz expects BNT in {64, 128}");
    constexpr int BM = 128;
    constexpr int NWX = BKT / 8;  // 4 uint4s per row per K tile
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;
    const int w_m = wid & 3, w_n = wid >> 2;
    constexpr int WTN = BNT / 2;   // 32 or 64 tokens per warp
    constexpr int WNN = WTN / 16;  // 2 or 4 n-tiles per warp

    const int m_tiles = (M + BM - 1) / BM;
    const int n_tiles = (N + BNT - 1) / BNT;
    const int bid = (int)blockIdx.x;
    const int grp = bid / (GM * n_tiles);
    const int rem = bid - grp * (GM * n_tiles);
    const int nt  = rem / GM;
    const int mt  = grp * GM + (rem - nt * GM);
    if (mt >= m_tiles) return;
    const int m0 = mt * BM;
    const int n0 = nt * BNT;

    __shared__ uint4 smW[2][BM][NWX];
    __shared__ uint4 smX[2][BNT][NWX];

    v8f32_t acc[WNN][2];
#pragma unroll
    for (int wn = 0; wn < WNN; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) acc[wn][wm] = {0, 0, 0, 0, 0, 0, 0, 0};

    const int k_u4 = K >> 3;
    const int r_ld = tid >> 2;  // 0..63
    const int c_ld = tid & 3;   // 0..3
    const uint4* W_u4 = (const uint4*)W;
    const uint4* X_u4 = (const uint4*)X;

    constexpr int WPASS = 2;
    constexpr int RSTEP = BM / WPASS;   // 64
    constexpr int XPASS = BNT / 64;     // 1 or 2
    constexpr int XSTEP = BNT / XPASS;  // 64

    auto fetch_tile = [&](int k0, uint4* pw, uint4* px) {
        const int kc = (k0 >> 3) + c_ld;
#pragma unroll
        for (int p = 0; p < WPASS; ++p) {
            const int r = r_ld + p * RSTEP;
            const int gm = m0 + r;
            pw[p] = (gm < M && kc < k_u4) ? W_u4[(int64_t)gm * k_u4 + kc] : make_uint4(0, 0, 0, 0);
        }
#pragma unroll
        for (int p = 0; p < XPASS; ++p) {
            const int r = r_ld + p * XSTEP;
            const int gn = n0 + r;
            px[p] = (gn < N && kc < k_u4) ? X_u4[(int64_t)gn * k_u4 + kc] : make_uint4(0, 0, 0, 0);
        }
    };
    auto store_tile = [&](int stg, const uint4* pw, const uint4* px) {
#pragma unroll
        for (int p = 0; p < WPASS; ++p) {
            const int r = r_ld + p * RSTEP;
            smW[stg][r][c_ld ^ ((r >> 1) & 3)] = pw[p];
        }
#pragma unroll
        for (int p = 0; p < XPASS; ++p) {
            const int r = r_ld + p * XSTEP;
            smX[stg][r][c_ld ^ ((r >> 1) & 3)] = px[p];
        }
    };

    uint4 pw[WPASS], px[XPASS];
    fetch_tile(0, pw, px);
    store_tile(0, pw, px);
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < K; k0 += BKT) {
        const int nxt = cur ^ 1;
        const bool has_next = (k0 + BKT < K);
        if (has_next) fetch_tile(k0 + BKT, pw, px);
#pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            const int c0 = ks * 2, c1 = ks * 2 + 1;
            v16f16_t b_frag[2];
#pragma unroll
            for (int wm = 0; wm < 2; ++wm) {
                const int r = w_m * 32 + wm * 16 + l16;
                const int s = (r >> 1) & 3;
                b_frag[wm] = gx::tp2::wf_u4x2_to_v16f16(smW[cur][r][c0 ^ s], smW[cur][r][c1 ^ s]);
            }
#pragma unroll
            for (int wn = 0; wn < WNN; ++wn) {
                const int r = w_n * WTN + wn * 16 + l16;
                const int s = (r >> 1) & 3;
                const v16f16_t a_frag = gx::tp2::wf_u4x2_to_v16f16(smX[cur][r][c0 ^ s], smX[cur][r][c1 ^ s]);
#pragma unroll
                for (int wm = 0; wm < 2; ++wm)
                    acc[wn][wm] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag[wm], acc[wn][wm]);
            }
        }
        if (has_next) {
            store_tile(nxt, pw, px);
            __syncthreads();
            cur = nxt;
        }
    }

#pragma unroll
    for (int wn = 0; wn < WNN; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int m = m0 + w_m * 32 + wm * 16 + l16;
            if (m < M) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int t = n0 + w_n * WTN + wn * 16 + i * 2 + half;
                    if (t < N) {
                        const int64_t idx = (int64_t)t * M + m;
                        if constexpr (ADD_Y) Y[idx] += acc[wn][wm][i];
                        else                 Y[idx]  = acc[wn][wm][i];
                    }
                }
            }
        }
}

static inline bool launch_f16_f32_wmma_swz(const __half* W, const __half* X, float* Y,
                                           int M, int N, int K, float beta, hipStream_t s) {
    const int min_m = ((gx_w6d4::w6d4_mask() & 8) != 0) ? 256 : 1280;
    if (((w6d3_mask() & 1) == 0) || (K & 31) != 0 || (beta != 0.0f && beta != 1.0f) ||
        N < 512 || M < min_m || (M == 1280 && N >= 4096)) {
        return gx::tp2::launch_f16_f32_wmma_fast(W, X, Y, M, N, K, beta, s);
    }
    const bool use_bn64 =
        (M < 1280) ||
        (M == 10240 && K == 320 && N >= 6144) ||
        (M == 6144 && K == 2560 && N <= 2048) ||
        (M == 2560 && K == 640 && N <= 2048);
    constexpr int GM = 8;
    const int m_tiles = (M + 127) / 128;
    const int groups = (m_tiles + GM - 1) / GM;
    if (use_bn64) {
        const int n_tiles = (N + 63) / 64;
        const int blocks = groups * GM * n_tiles;
        if (beta == 0.0f) k_w6d3_wmma_swz<false, 64, 32, GM><<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
        else              k_w6d3_wmma_swz<true,  64, 32, GM><<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
    } else {
        const int n_tiles = (N + 127) / 128;
        const int blocks = groups * GM * n_tiles;
        if (beta == 0.0f) k_w6d3_wmma_swz<false, 128, 32, GM><<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
        else              k_w6d3_wmma_swz<true,  128, 32, GM><<<blocks, 256, 0, s>>>(W, X, Y, M, N, K);
    }
    return hipGetLastError() == hipSuccess;
}

// ============================================================================
// Bit 1: Fast GDN `ab` Projection (0-B VRAM WMMA reading C.xh + BF16 alpha/beta,
//        plus 0-ULP single-read exact FP32 fallback)
// ============================================================================
template <int KE, int KVH>
__global__ void __launch_bounds__(256, 2)
k_w6d3_gdn_ab_exact(const float* __restrict__ mixed, const uint16_t* __restrict__ alphab,
                    const uint16_t* __restrict__ betab, const float* __restrict__ ssm_a,
                    const float* __restrict__ dtv, float* __restrict__ ab, int C) {
    const int t = (int)blockIdx.x;
    if (t >= C) return;
    const float* xt = mixed + (int64_t)t * KE;
    __shared__ float sm[256];
    float sa[KVH], sb[KVH];
#pragma unroll
    for (int lv = 0; lv < KVH; ++lv) { sa[lv] = 0.0f; sb[lv] = 0.0f; }
    for (int i = (int)threadIdx.x; i < KE; i += 256) {
        const float x = xt[i];
#pragma unroll
        for (int lv = 0; lv < KVH; ++lv) {
            sa[lv] = fmaf(w6d3_bf2f(alphab[(size_t)lv * KE + i]), x, sa[lv]);
            sb[lv] = fmaf(w6d3_bf2f(betab[(size_t)lv * KE + i]), x, sb[lv]);
        }
    }
    const int tid = (int)threadIdx.x;
#pragma unroll
    for (int lv = 0; lv < KVH; ++lv) {
        sm[tid] = sa[lv]; __syncthreads();
        for (int st = 128; st > 0; st >>= 1) { if (tid < st) sm[tid] += sm[tid + st]; __syncthreads(); }
        const float va = sm[0];
        __syncthreads();
        sm[tid] = sb[lv]; __syncthreads();
        for (int st = 128; st > 0; st >>= 1) { if (tid < st) sm[tid] += sm[tid + st]; __syncthreads(); }
        const float vb = sm[0];
        __syncthreads();
        if (tid == 0) {
            const float v = va + dtv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            ab[(int64_t)t * 2 * KVH + lv] = w6d3_sigm(vb);
            ab[(int64_t)t * 2 * KVH + KVH + lv] = sp * ssm_a[lv];
        }
    }
}

// Reads already-cached __half xh[C, KE] directly as uint4 and converts BF16 alphab/betab
// on-the-fly during LDS tile load -> 0 B extra VRAM, 0 weight repack, ~16x faster than k_pfc_gdn_ab!
template <int KE, int KVH>
__global__ void __launch_bounds__(256, 2)
k_w6d3_gdn_ab_wmma(const __half* __restrict__ xh,
                   const uint16_t* __restrict__ alphab, const uint16_t* __restrict__ betab,
                   const float* __restrict__ ssm_a, const float* __restrict__ dtv,
                   float* __restrict__ ab, int C) {
    static_assert((KE & 31) == 0, "k_w6d3_gdn_ab_wmma expects KE multiple of 32");
    constexpr int M = 2 * KVH;
    const int m0 = (int)blockIdx.x * 16;
    const int n0 = (int)blockIdx.y * 64;
    const int tid = (int)threadIdx.x, wid = tid >> 5, lane = tid & 31, l16 = lane & 15, half = lane >> 4;

    __shared__ uint4 smW[2][16][4];
    __shared__ uint4 smX[2][64][4];
    v8f32_t acc = {0, 0, 0, 0, 0, 0, 0, 0};

    const int k_u4 = KE >> 3;
    const uint4* X_u4 = (const uint4*)xh;
    const uint4* A_u4 = (const uint4*)alphab;
    const uint4* B_u4 = (const uint4*)betab;
    const int r64 = tid >> 2, c4 = tid & 3;
    const int sw = c4 ^ ((r64 >> 1) & 3);

    auto fetch = [&](int k0, uint4& pw, uint4& px) {
        const int kc = (k0 >> 3) + c4;
        const int gm = m0 + r64;
        if (r64 < 16 && gm < M && kc < k_u4) {
            const uint4 raw = (gm < KVH) ? A_u4[(int64_t)gm * k_u4 + kc]
                                         : B_u4[(int64_t)(gm - KVH) * k_u4 + kc];
            uint16_t bf[8];
            __builtin_memcpy(bf, &raw, 16);
            _Float16 h[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) h[j] = (_Float16)w6d3_bf2f(bf[j]);
            __builtin_memcpy(&pw, h, 16);
        } else {
            pw = make_uint4(0, 0, 0, 0);
        }
        const int gn = n0 + r64;
        px = (gn < C && kc < k_u4) ? X_u4[(int64_t)gn * k_u4 + kc] : make_uint4(0, 0, 0, 0);
    };

    uint4 pw, px;
    fetch(0, pw, px);
    if (r64 < 16) smW[0][r64][sw] = pw;
    smX[0][r64][sw] = px;
    __syncthreads();

    int cur = 0;
    for (int k0 = 0; k0 < KE; k0 += 32) {
        const int nxt = cur ^ 1;
        const bool has_next = (k0 + 32 < KE);
        if (has_next) fetch(k0 + 32, pw, px);
        if (wid < 4) {
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int c0 = ks * 2, c1 = ks * 2 + 1;
                const int xr = wid * 16 + l16;
                const int xs = (xr >> 1) & 3;
                const v16f16_t ax = gx::tp2::wf_u4x2_to_v16f16(smX[cur][xr][c0 ^ xs], smX[cur][xr][c1 ^ xs]);
                const v16f16_t bw = gx::tp2::wf_u4x2_to_v16f16(smW[cur][l16][c0 ^ ((l16 >> 1) & 3)],
                                                               smW[cur][l16][c1 ^ ((l16 >> 1) & 3)]);
                acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax, bw, acc);
            }
        }
        if (has_next) {
            if (r64 < 16) smW[nxt][r64][sw] = pw;
            smX[nxt][r64][sw] = px;
            __syncthreads();
            cur = nxt;
        }
    }

    if (wid < 4) {
        const int row = m0 + l16;
        if (row < M) {
            const int lv = (row >= KVH) ? (row - KVH) : row;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = n0 + wid * 16 + i * 2 + half;
                if (t < C) {
                    const float val = acc[i];
                    if (row >= KVH) {
                        ab[(int64_t)t * 2 * KVH + lv] = w6d3_sigm(val);
                    } else {
                        const float v = val + dtv[lv];
                        const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
                        ab[(int64_t)t * 2 * KVH + KVH + lv] = sp * ssm_a[lv];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Bit 2: 0-ULP Higher-Occupancy GDN `conv32` (64 thr/blk -> 80 blks on 96 CUs)
// ============================================================================
template <int KQKV, int UNROLL>
__global__ void __launch_bounds__(64, 8)
k_w6d3_gdn_conv32(const float* __restrict__ qkv, const float* __restrict__ w,
                  float* __restrict__ st, float* __restrict__ y, int C) {
    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= KQKV) return;
    float* h = st + (size_t)c * 4;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const float* wc = w + (size_t)c * 4;
    const float w0 = wc[0], w1 = wc[1], w2 = wc[2], w3 = wc[3];
#pragma unroll 4
    for (int t = 0; t < C; ++t) {
        const float x = qkv[(int64_t)t * KQKV + c];
        const float sum = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        h0 = h1; h1 = h2; h2 = x;
        y[(int64_t)t * KQKV + c] = w6d3_silu(sum);
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}

}  // namespace gx_w6d3
