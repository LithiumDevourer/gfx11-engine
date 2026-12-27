// plans/prefill_idx_wmma.hip — RDNA3 FP16->FP32 WMMA QSA Indexer Scorer
//
// Replaces scalar k_pfc_idx_score_fast (which read idx_pool once per token with scalar FMAs,
// causing 128K prefill to drop to 815 tok/s) with a tiled 16-token x 64-block RDNA3 WMMA kernel:
//   - 16x fewer global reads of idx_pool (reads 64 pooled blocks once for 16 tokens x 4 heads)
//   - RDNA3 v_wmma_f32_16x16x16_f16_w32 across all 8 K-steps of head_dim=128
//   - Zero-bank-conflict XOR-swizzled uint4 LDS: col_swiz = col ^ (r & 7), 32.0 KB total (2 blk/CU)
//   - Exact tail handling for partial block (b == nb - 1 && (n_kv & 3) != 0) using dead[128] + 1e9f
//
// Drop-in signature match for k_pfc_idx_score_fast:
//   Grid: dim3((nt + 15) / 16, (nbmax + 63) / 64), Block: 128 threads (4 warps)
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>

namespace gx {
namespace pf_idx {

using v16f16_idx = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_idx  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ v16f16_idx idx_u4x2_to_v16f16(uint4 lo, uint4 hi) {
    v16f16_idx out;
    uint4 pair[2] = {lo, hi};
    __builtin_memcpy(&out, pair, 32);
    return out;
}

__global__ void __launch_bounds__(128, 2)
k_pfc_idx_score_wmma(const __half* __restrict__ pool,
                     const float* __restrict__ dead,
                     const float* __restrict__ q,
                     int nbmax, int pos0, int nt,
                     float* __restrict__ score) {
    const int t0   = (int)blockIdx.x * 16;
    const int b0   = (int)blockIdx.y * 64;
    if (t0 >= nt) return;

    const int t_last   = (t0 + 15 < nt) ? (t0 + 15) : (nt - 1);
    const int max_nkv  = pos0 + t_last + 1;
    const int max_nb   = (max_nkv + 3) >> 2;
    const int bend_max = (max_nb < nbmax) ? max_nb : nbmax;
    if (b0 >= bend_max) return;

    const int tid  = (int)threadIdx.x;  // 0..127
    const int wid  = tid >> 5;          // 0..3 (each warp handles 16 pooled blocks)
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;

    // Exact 32,768 B (32.0 KB) total LDS -> 2 workgroups/CU (4/WGP) on RDNA3 64 KB CU LDS!
    // 16-byte aligned uint4 with bank-conflict-free XOR swizzle: col ^ (row & 7)
    __shared__ uint4 smQ[4][16][16];
    __shared__ uint4 smK[64][16];

    // 1. Cooperative load of 16 tokens x 4 heads x 128 floats -> f16 uint4s into swizzled smQ
    //    128 threads = 16 threads/row x 8 rows at a time (each thread converts 8 floats -> 1 uint4)
    const int q_c16 = tid & 15;   // 0..15 (which 8-element uint4 along K=128)
    const int q_r8  = tid >> 4;   // 0..7
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int idx64 = pass * 8 + q_r8;   // 0..63 = h * 16 + tk_loc
        const int h      = idx64 >> 4;       // 0..3
        const int tk_loc = idx64 & 15;       // 0..15
        const int tk     = t0 + tk_loc;
        uint4 v = make_uint4(0, 0, 0, 0);
        if (tk < nt) {
            const float* qp = q + (int64_t)tk * 512 + h * 128 + q_c16 * 8;
            __half h8[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) h8[i] = __float2half_rn(qp[i]);
            __builtin_memcpy(&v, h8, 16);
        }
        smQ[h][tk_loc][q_c16 ^ (tk_loc & 7)] = v;
    }

    // 2. Cooperative coalesced uint4 load of up to 64 pooled blocks (64 x 16 = 1024 uint4s = 8/thr)
    const int nblk = (bend_max - b0 < 64) ? (bend_max - b0) : 64;
    const uint4* pool_u4 = (const uint4*)(pool + (size_t)b0 * 128);
#pragma unroll
    for (int pass = 0; pass < 8; ++pass) {
        const int r = pass * 8 + q_r8;  // 0..63
        const uint4 v = (r < nblk) ? pool_u4[(size_t)r * 16 + q_c16] : make_uint4(0, 0, 0, 0);
        smK[r][q_c16 ^ (r & 7)] = v;
    }
    __syncthreads();

    // 3. RDNA3 FP16->FP32 WMMA across all 4 heads (8 K-steps of 16 per head, ReLU + sum in regs)
    const int b_base = wid * 16;
    const int k_swz  = (b_base + l16) & 7;
    const int q_swz  = l16 & 7;

    float total[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll
    for (int h = 0; h < 4; ++h) {
        v8f32_idx acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 2 + 0;
            const int c1 = ks * 2 + 1;
            const v16f16_idx a_frag = idx_u4x2_to_v16f16(
                smQ[h][l16][c0 ^ q_swz], smQ[h][l16][c1 ^ q_swz]);
            const v16f16_idx b_frag = idx_u4x2_to_v16f16(
                smK[b_base + l16][c0 ^ k_swz], smK[b_base + l16][c1 ^ k_swz]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, acc);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) total[i] += fmaxf(acc[i], 0.0f);
    }

    // 4. Write output score[tk * nbmax + b] (exact f32 dead[128] + 1e9f on rare partial tail block)
    const int b = b0 + b_base + l16;
    if (b < bend_max) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int tk_loc = i * 2 + half;
            const int tk = t0 + tk_loc;
            if (tk < nt) {
                const int n_kv = pos0 + tk + 1;
                const int nb   = (n_kv + 3) >> 2;
                const int bend = (nb < nbmax) ? nb : nbmax;
                if (b < bend) {
                    if (b == nb - 1 && ((n_kv & 3) != 0)) {
                        const float* qa = q + (int64_t)tk * 512;
                        float s_dead = 0.0f;
#pragma unroll
                        for (int h = 0; h < 4; ++h) {
                            float d = 0.0f;
                            const float* qh = qa + h * 128;
                            for (int k = 0; k < 128; ++k) d = fmaf(qh[k], dead[k], d);
                            s_dead += fmaxf(d, 0.0f);
                        }
                        score[(int64_t)tk * nbmax + b] = s_dead + 1e9f;
                    } else {
                        score[(int64_t)tk * nbmax + b] = total[i];
                    }
                }
            }
        }
    }
}

// ============================================================================
// Stage 6 Wave 6.4: Zero-Spill 0-ULP Long-Context WMMA Scorer v2c (64x128)
//   - Pre-converts Q [nt, 4, 128] FP32 -> head-major contiguous Q16 [4, nt_stride, 128] FP16 ONCE
//   - 64-token x 128-block tile, 256 threads (2x4 warps, 2x2 WMMA/warp), 48 KB LDS, 0 spills!
//   - 4x fewer idx_pool DRAM/MALL reads vs M=16, 100% 0-ULP bit-identical to k_pfc_idx_score_wmma
//   - Certified in probe_idx_w64: 254 VGPR / 0 spills / 1.15x @128K, 1.38x @512K, 1.44x @950K
// ============================================================================
__global__ void k_pfc_idx_q_to_f16(const float* __restrict__ q, __half* __restrict__ q16,
                                   int nt, int nt_stride) {
    const int tk = (int)blockIdx.x;
    const int h  = (int)blockIdx.y;
    const int k  = (int)threadIdx.x;  // 0..127
    if (tk >= nt_stride || h >= 4) return;
    const __half v = (tk < nt) ? __float2half_rn(q[(int64_t)tk * 512 + h * 128 + k])
                               : __float2half_rn(0.0f);
    q16[((size_t)h * nt_stride + tk) * 128 + k] = v;
}

__global__ void __launch_bounds__(256, 1)
k_pfc_idx_score_wmma_v2_64x128(const __half* __restrict__ pool,
                               const float* __restrict__ dead,
                               const float* __restrict__ q,
                               const __half* __restrict__ q16,
                               int nt_stride, int nbmax, int pos0, int nt,
                               float* __restrict__ score) {
    static constexpr int BM = 64;
    static constexpr int BN = 128;
    static constexpr int WM = 2;
    static constexpr int WN = 4;
    static constexpr int TM = 2;
    static constexpr int TN = 2;
    static_assert(WM * WN == 8 && WM * TM * 16 == BM && WN * TN * 16 == BN, "v2c tile geometry");

    const int t0 = (int)blockIdx.x * BM;
    const int b0 = (int)blockIdx.y * BN;
    if (t0 >= nt) return;

    const int t_last   = (t0 + BM - 1 < nt) ? (t0 + BM - 1) : (nt - 1);
    const int max_nkv  = pos0 + t_last + 1;
    const int max_nb   = (max_nkv + 3) >> 2;
    const int bend_max = (max_nb < nbmax) ? max_nb : nbmax;
    if (b0 >= bend_max) return;

    const int tid  = (int)threadIdx.x;  // 0..255
    const int wid  = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int wm   = wid / WN;          // 0..1
    const int wn   = wid - wm * WN;     // 0..3

    __shared__ uint4 smK[BN][16];       // 32 KB (loaded ONCE for all 4 heads)
    __shared__ uint4 smQ[BM][16];       // 16 KB (streamed per head from GL2-hot Q16)

    const int c16 = tid & 15;
    const int r0  = tid >> 4;           // 0..15

    const int nblk = (bend_max - b0 < BN) ? (bend_max - b0) : BN;
    const uint4* pool_u4 = (const uint4*)(pool + (size_t)b0 * 128);
#pragma unroll
    for (int r = r0; r < BN; r += 16) {
        const uint4 v = (r < nblk) ? pool_u4[(size_t)r * 16 + c16] : make_uint4(0, 0, 0, 0);
        smK[r][c16 ^ (r & 7)] = v;
    }

    float total[TM][TN][8];
#pragma unroll
    for (int mt = 0; mt < TM; ++mt)
#pragma unroll
        for (int nt_ = 0; nt_ < TN; ++nt_)
#pragma unroll
            for (int i = 0; i < 8; ++i) total[mt][nt_][i] = 0.0f;

    const int ntok_blk = (nt - t0 < BM) ? (nt - t0) : BM;

#pragma unroll 1
    for (int h = 0; h < 4; ++h) {
        const uint4* q16_u4 = (const uint4*)(q16 + ((size_t)h * nt_stride + t0) * 128);
#pragma unroll
        for (int r = r0; r < BM; r += 16) {
            const uint4 v = (r < ntok_blk) ? q16_u4[(size_t)r * 16 + c16] : make_uint4(0, 0, 0, 0);
            smQ[r][c16 ^ (r & 7)] = v;
        }
        __syncthreads();

        v8f32_idx acc[TM][TN];
#pragma unroll
        for (int mt = 0; mt < TM; ++mt)
#pragma unroll
            for (int nt_ = 0; nt_ < TN; ++nt_)
                acc[mt][nt_] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

#pragma unroll 1
        for (int ks = 0; ks < 8; ++ks) {
            const int c0 = ks * 2 + 0;
            const int c1 = ks * 2 + 1;
            v16f16_idx a_f[TM];
            v16f16_idx b_f[TN];
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
                const int qr = (wm * TM + mt) * 16 + l16;
                const int qs = qr & 7;
                a_f[mt] = idx_u4x2_to_v16f16(smQ[qr][c0 ^ qs], smQ[qr][c1 ^ qs]);
            }
#pragma unroll
            for (int nt_ = 0; nt_ < TN; ++nt_) {
                const int kr = (wn * TN + nt_) * 16 + l16;
                const int ks_w = kr & 7;
                b_f[nt_] = idx_u4x2_to_v16f16(smK[kr][c0 ^ ks_w], smK[kr][c1 ^ ks_w]);
            }
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
#pragma unroll
                for (int nt_ = 0; nt_ < TN; ++nt_) {
                    acc[mt][nt_] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
                        a_f[mt], b_f[nt_], acc[mt][nt_]);
                }
            }
        }
#pragma unroll
        for (int mt = 0; mt < TM; ++mt)
#pragma unroll
            for (int nt_ = 0; nt_ < TN; ++nt_)
#pragma unroll
                for (int i = 0; i < 8; ++i)
                    total[mt][nt_][i] += fmaxf(acc[mt][nt_][i], 0.0f);

        if (h < 3) __syncthreads();
    }

#pragma unroll
    for (int nt_ = 0; nt_ < TN; ++nt_) {
        const int b = b0 + (wn * TN + nt_) * 16 + l16;
        if (b < bend_max) {
#pragma unroll
            for (int mt = 0; mt < TM; ++mt) {
                const int tb = t0 + (wm * TM + mt) * 16;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int tk = tb + i * 2 + half;
                    if (tk < nt) {
                        const int n_kv = pos0 + tk + 1;
                        const int nb   = (n_kv + 3) >> 2;
                        const int bend = (nb < nbmax) ? nb : nbmax;
                        if (b < bend) {
                            if (__builtin_expect(b == nb - 1 && ((n_kv & 3) != 0), 0)) {
                                const float* qa = q + (int64_t)tk * 512;
                                float s_dead = 0.0f;
#pragma unroll
                                for (int h = 0; h < 4; ++h) {
                                    float d = 0.0f;
                                    const float* qh = qa + h * 128;
                                    for (int k = 0; k < 128; ++k) d = fmaf(qh[k], dead[k], d);
                                    s_dead += fmaxf(d, 0.0f);
                                }
                                score[(int64_t)tk * nbmax + b] = s_dead + 1e9f;
                            } else {
                                score[(int64_t)tk * nbmax + b] = total[mt][nt_][i];
                            }
                        }
                    }
                }
            }
        }
    }
}

}  // namespace pf_idx
}  // namespace gx
