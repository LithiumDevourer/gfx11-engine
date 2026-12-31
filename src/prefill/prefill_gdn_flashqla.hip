// plans/prefill_gdn_flashqla.hip — FlashQLA Hybrid Head-Split BT=32 WY WMMA GDN Prefill (RDNA3 gfx1100)
//
// Reference: FlashQLA (arXiv:2605.xxxx, reference/upstream/FlashQLA/flash_qla/ops/gated_delta_rule/chunk/
//   blackwell_sm120/{cp_fwd.py,prepare_h.py,fused_fwd.py}).
//
// Upgrades over prefill_gdn_wy.hip (176 VGPR, 1 block/CU, 6 barriers/chunk, scalar smA/P dots,
// 16-way bank-conflicted Kd transpose, serial across all chunks):
//   1. Stage 1 (k_gdn_fql_prep): WMMA FP16->FP32 K@K^T and Q@K^T (8 WMMAs/warp each vs 1024
//      scalar warp-reduced dots), stores chunk-transposed KdT[lv][c][128][32] for zero-bank-conflict
//      vector loads, and records per-chunk log-decay gsum[lv][c] <= 0 alongside gend[lv][c].
//   2. Stage 2a (k_gdn_fql_warmup_plan): 1-wave32 backward decay scan (threshold = -10.0 default,
//      e^-10 = 4.54e-5) per (partition p, head lv). Fast-decay partitions need ONLY w << L_p halo
//      chunks from S=0 (no 128x128 transition matrix M). Slow-decay partitions (fallback=1) compute
//      exact linear transition M_p (for p > 0; p == 0 starts directly from incoming ssm_st!).
//   3. Stage 2b (k_gdn_fql_prepare_h): (P-1) x 24 x 4 H blocks + M blocks run concurrently at
//      ~80 VGPR / 11 KB LDS / 0 spills (2-3 blocks/CU), M blocks exit in 1 cycle when p==0 or !fb.
//   4. Stage 2c (k_gdn_fql_correct_h0): 96 blocks fold S_entry[p+1] = H_exit[p] (+ M[p] @ S_entry[p]
//      only when p > 0 && fallback[p, lv]).
//   5. Stage 2d (k_gdn_fql_main): P x 96 blocks ALL IN PARALLEL (384 blocks at P=4, 768 at P=8),
//      ~80 VGPR / 11 KB LDS / 3 barriers per chunk (down from 176 VGPR / 22.5 KB / 6 barriers).
//
// Handles ANY C >= 1 (including odd non-multiple tails C % 32 != 0) and ANY P >= 1.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include <cmath>
#include <cstdlib>
#include "common/model_spec.hpp"

namespace gx {
namespace gdn_fql {

static constexpr int kVH     = gx::ActiveSpec::kLocVHeads;    // 24 (QFN), 16 (35B TP2), 32 (35B TP1)
static constexpr int kQKH    = gx::ActiveSpec::kLocQkHeads;   // 8  (QFN/35B-TP2), 16 (35B-TP1)
static constexpr int kKOff   = kQKH * 128;
static constexpr int kVOff   = 2 * kQKH * 128;
static constexpr int kQkvW   = gx::ActiveSpec::kGdnQkvLoc;    // 5120 (QFN), 4096 (35B TP2), 8192 (35B TP1)
static constexpr int kGateW  = gx::ActiveSpec::kGdnGateLoc;   // 3072 (QFN), 2048 (35B TP2), 4096 (35B TP1)
static constexpr int kWarmupThr = (kVH <= 32) ? 32 : 64;
static_assert(kVH <= 64, "k_gdn_fql_warmup_plan assumes kVH <= 64");
static constexpr float kEps  = 1e-6f;
static constexpr int kMaxP   = 8;

using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32  = float    __attribute__((ext_vector_type(8)));

struct PfGdnFql {
    _Float16* W          = nullptr;  // [kVH][Ccap][128]
    float*    U          = nullptr;  // [kVH][Ccap][128] (kept in f32 for accuracy)
    _Float16* Qs         = nullptr;  // [kVH][Ccap][128]
    _Float16* KdT        = nullptr;  // [kVH][nch_max][128][32] chunk-transposed!
    _Float16* P          = nullptr;  // [kVH][nch_max][32][32]
    float*    gend       = nullptr;  // [kVH][nch_max]
    float*    gsum       = nullptr;  // [kVH][nch_max] (log-space <= 0)
    // Multi-partition FlashQLA buffers (only needed when P_max > 1)
    float*    H_exit     = nullptr;  // [P_max-1][kVH][128][128]
    float*    S_entry    = nullptr;  // [P_max][kVH][128][128]
    _Float16* M_buf      = nullptr;  // [P_max-1][kVH][128][128] (spectral norm <= 1!)
    int*      warmup_cnt = nullptr;  // [P_max][kVH]
    int*      fallback   = nullptr;  // [P_max][kVH]
    int Ccap    = 0;
    int nch_max = 0;
    int P_max   = 0;
};

static inline void pf_gdn_fql_free(PfGdnFql& G) {
    auto f = [](void** p) { if (*p) { (void)hipFree(*p); *p = nullptr; } };
    f((void**)&G.W);
    f((void**)&G.U);
    f((void**)&G.Qs);
    f((void**)&G.KdT);
    f((void**)&G.P);
    f((void**)&G.gend);
    f((void**)&G.gsum);
    f((void**)&G.H_exit);
    f((void**)&G.S_entry);
    f((void**)&G.M_buf);
    f((void**)&G.warmup_cnt);
    f((void**)&G.fallback);
    G.Ccap = 0;
    G.nch_max = 0;
    G.P_max = 0;
}

static inline bool pf_gdn_fql_alloc(PfGdnFql& G, int Ccap, int P_max = 4) {
    pf_gdn_fql_free(G);
    if (P_max < 1) P_max = 1;
    if (P_max > kMaxP) P_max = kMaxP;
    const int nch = (Ccap + 31) / 32;
    const size_t n_hcd = (size_t)kVH * (size_t)Ccap * 128u;
    const size_t n_kdt = (size_t)kVH * (size_t)nch * 128u * 32u;
    const size_t n_p   = (size_t)kVH * (size_t)nch * 32u * 32u;
    const size_t n_g   = (size_t)kVH * (size_t)nch;
    const size_t st1   = (size_t)kVH * 128u * 128u;
    auto al = [](void** p, size_t b) -> bool { return hipMalloc(p, b) == hipSuccess; };
    if (!al((void**)&G.W,    n_hcd * sizeof(_Float16)) ||
        !al((void**)&G.U,    n_hcd * sizeof(float))    ||
        !al((void**)&G.Qs,   n_hcd * sizeof(_Float16)) ||
        !al((void**)&G.KdT,  n_kdt * sizeof(_Float16)) ||
        !al((void**)&G.P,    n_p   * sizeof(_Float16)) ||
        !al((void**)&G.gend, n_g   * sizeof(float))    ||
        !al((void**)&G.gsum, n_g   * sizeof(float))) {
        pf_gdn_fql_free(G);
        return false;
    }
    if (P_max > 1) {
        if (!al((void**)&G.H_exit,     (size_t)(P_max - 1) * st1 * sizeof(float))    ||
            !al((void**)&G.S_entry,    (size_t)P_max * st1 * sizeof(float))          ||
            !al((void**)&G.M_buf,      (size_t)(P_max - 1) * st1 * sizeof(_Float16)) ||
            !al((void**)&G.warmup_cnt, (size_t)P_max * kVH * sizeof(int))            ||
            !al((void**)&G.fallback,   (size_t)P_max * kVH * sizeof(int))) {
            pf_gdn_fql_free(G);
            return false;
        }
    }
    G.Ccap = Ccap;
    G.nch_max = nch;
    G.P_max = P_max;
    return true;
}

__device__ __forceinline__ float fql_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor(v, o, 32);
    return v;
}

__device__ __forceinline__ v16f16 fql_load_v16(const _Float16* p) {
    v16f16 out;
    __builtin_memcpy(&out, p, 32);
    return out;
}

__device__ __forceinline__ void fql_part_bounds(int p, int P, int nchunks, int& c0, int& c1) {
    c0 = (p * nchunks) / P;
    c1 = ((p + 1) * nchunks) / P;
}

// ============================================================================
// Stage 1: Parallel BT=32 WY Chunk Prep with WMMA K@K^T & Q@K^T + KdT output
// Grid: dim3(nchunks, kVH), Block: 128 threads (4 warps = 2x2 WMMA grid)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_gdn_fql_prep(const float* __restrict__ y,
               const float* __restrict__ ab,
               PfGdnFql G, int C, int nchunks) {
    const int c    = (int)blockIdx.x;
    const int lv   = (int)blockIdx.y;  // 0..23
    const int lqh  = lv % kQKH;
    const int tid  = (int)threadIdx.x; // 0..127
    const int wid  = tid >> 5;         // 0..3
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid & 1;          // 0..1
    const int w_n  = wid >> 1;         // 0..1

    const int t0 = c * 32;
    const int L  = (C - t0 < 32) ? (C - t0) : 32;

    // 25.0 KB total LDS -> 2 blocks/CU
    __shared__ _Float16 smKh[32][136]; //  8,704 B: L2-normalized k (f16, 16B aligned rows)
    __shared__ _Float16 smQh[32][136]; //  8,704 B: L2-normalized q (f16, 16B aligned rows)
    __shared__ float    smA[32][33];   //  4,224 B: strictly lower-triangular A
    __shared__ float    smT[32][33];   //  4,224 B: T = (I + A)^{-1}
    __shared__ float    smG[32];       //    128 B: cumulative log_g
    __shared__ float    smB[32];       //    128 B: beta

    // 1. Load & L2-normalize k[0..L-1] -> smKh and q[0..L-1] -> smQh; zero padding rows >= L;
    //    compute prefix sum smG and store gend/gsum.
    for (int t = wid; t < 32; t += 4) {
        if (t < L) {
            const float* yt = y + (int64_t)(t0 + t) * kQkvW;
            const float* kt = yt + kKOff + (size_t)lqh * 128;
            float k0 = kt[lane + 0], k1 = kt[lane + 32], k2 = kt[lane + 64], k3 = kt[lane + 96];
            float ks = fql_warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float kinv = rsqrtf(ks + kEps);
            smKh[t][lane + 0]  = (_Float16)(k0 * kinv);
            smKh[t][lane + 32] = (_Float16)(k1 * kinv);
            smKh[t][lane + 64] = (_Float16)(k2 * kinv);
            smKh[t][lane + 96] = (_Float16)(k3 * kinv);

            const float* qt = yt + (size_t)lqh * 128;
            float q0 = qt[lane + 0], q1 = qt[lane + 32], q2 = qt[lane + 64], q3 = qt[lane + 96];
            float qs = fql_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            const float qinv = rsqrtf(qs + kEps);
            smQh[t][lane + 0]  = (_Float16)(q0 * qinv);
            smQh[t][lane + 32] = (_Float16)(q1 * qinv);
            smQh[t][lane + 64] = (_Float16)(q2 * qinv);
            smQh[t][lane + 96] = (_Float16)(q3 * qinv);
        } else {
            smKh[t][lane + 0] = smKh[t][lane + 32] = smKh[t][lane + 64] = smKh[t][lane + 96] = (_Float16)0.0f;
            smQh[t][lane + 0] = smQh[t][lane + 32] = smQh[t][lane + 64] = smQh[t][lane + 96] = (_Float16)0.0f;
        }
    }
    if (wid == 0) {
        float lg = (lane < L) ? ab[(int64_t)(t0 + lane) * 2 * kVH + kVH + lv] : 0.0f;
        smB[lane] = (lane < L) ? ab[(int64_t)(t0 + lane) * 2 * kVH + lv] : 0.0f;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up(lg, off, 32);
            if (lane >= off) lg += prev;
        }
        smG[lane] = lg;
        if (lane == L - 1) {
            G.gsum[(size_t)lv * (size_t)nchunks + (size_t)c] = lg;
            G.gend[(size_t)lv * (size_t)nchunks + (size_t)c] = __expf(lg);
        }
    }
    __syncthreads();

    // 2. WMMA K @ K^T -> smA (strictly lower-triangular), and WMMA Q @ K^T -> G.P (lower-triangular)
    {
        v8f32 kk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f32 qk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int r_base = w_m * 16 + l16;
        const int c_col  = w_n * 16 + l16;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const v16f16 b = fql_load_v16(&smKh[c_col][ks * 16]);
            const v16f16 ak = fql_load_v16(&smKh[r_base][ks * 16]);
            const v16f16 aq = fql_load_v16(&smQh[r_base][ks * 16]);
            kk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak, b, kk);
            qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, b, qk);
        }
        _Float16* P_c = G.P + ((size_t)lv * (size_t)nchunks + (size_t)c) * 1024u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = w_m * 16 + i * 2 + half;
            const int j = c_col;
            if (t < L && j < t) {
                smA[t][j] = smB[t] * __expf(smG[t] - smG[j]) * kk[i];
            } else {
                smA[t][j] = 0.0f;
            }
            smT[t][j] = 0.0f;
            if (t < L && j <= t) {
                P_c[t * 32 + j] = (_Float16)(__expf(smG[t] - smG[j]) * qk[i]);
            } else {
                P_c[t * 32 + j] = (_Float16)0.0f;
            }
        }
    }
    __syncthreads();

    // 3. Exact unit lower-triangular inverse T = (I + A)^{-1}: 1 thread per column j in 0..L-1
    if (tid < L) {
        const int j = tid;
        smT[j][j] = 1.0f;
        for (int t = j + 1; t < L; ++t) {
            float s = -smA[t][j];
            for (int m = j + 1; m < t; ++m) {
                s = fmaf(-smA[t][m], smT[m][j], s);
            }
            smT[t][j] = s;
        }
    }
    __syncthreads();

    // 4. Write W, U, Qs, and chunk-transposed KdT[lv][c][d][t] (1 thread per dim d = tid)
    {
        const int d = tid;
        const float g_last = smG[L - 1];
        const size_t base_hc = (size_t)lv * (size_t)G.Ccap;
        _Float16* W_lv   = G.W  + base_hc * 128u;
        float*    U_lv   = G.U  + base_hc * 128u;
        _Float16* Qs_lv  = G.Qs + base_hc * 128u;
        _Float16* KdT_cd = G.KdT + (((size_t)lv * (size_t)nchunks + (size_t)c) * 128u + (size_t)d) * 32u;

        float wr[32], ur[32];
        for (int i = 0; i < L; ++i) {
            const float bi = smB[i];
            const float gi = smG[i];
            const float eg = __expf(gi);
            const float ki = (float)smKh[i][d];
            const float qi = (float)smQh[i][d];
            const float vi = y[(int64_t)(t0 + i) * kQkvW + kVOff + (size_t)lv * 128 + d];
            wr[i] = bi * eg * ki;
            ur[i] = bi * vi;
            Qs_lv[(size_t)(t0 + i) * 128u + (size_t)d] = (_Float16)(eg * qi);
            KdT_cd[i] = (_Float16)(__expf(g_last - gi) * ki);
        }
        for (int i = L; i < 32; ++i) {
            KdT_cd[i] = (_Float16)0.0f;
        }
        for (int t = 0; t < L; ++t) {
            float wt = wr[t];
            float ut = ur[t];
            for (int i = 0; i < t; ++i) {
                const float ti = smT[t][i];
                wt = fmaf(ti, wr[i], wt);
                ut = fmaf(ti, ur[i], ut);
            }
            W_lv[(size_t)(t0 + t) * 128u + (size_t)d] = (_Float16)fmaxf(-65000.f, fminf(65000.f, wt));
            U_lv[(size_t)(t0 + t) * 128u + (size_t)d] = ut;
        }
    }
}

// ============================================================================
// Stage 2a: Backward Decay Scan (FlashQLA get_warmup_chunks, threshold = -10.0)
// Grid: P - 1 blocks, Block: 32 threads (1 wave32, lane < kVH = 24)
// ============================================================================
__global__ void __launch_bounds__(kWarmupThr)
k_gdn_fql_warmup_plan(PfGdnFql G, int nchunks, int P, float threshold) {
    const int p  = (int)blockIdx.x;    // 0 .. P-2
    const int lv = (int)threadIdx.x;   // 0 .. kWarmupThr-1
    if (lv >= kVH) return;

    int c0, c1;
    fql_part_bounds(p, P, nchunks, c0, c1);
    const int len = c1 - c0;
    if (len <= 0) {
        G.warmup_cnt[p * kVH + lv] = 0;
        G.fallback[p * kVH + lv]   = 0;
        return;
    }

    float g_cum = 0.0f;
    int w = len;
    int fb = 1;
    for (int k = 0; k < len; ++k) {
        const int c = c1 - 1 - k;
        g_cum += G.gsum[(size_t)lv * (size_t)nchunks + (size_t)c];
        if (g_cum < threshold && fb != 0) {
            w = k + 1;
            fb = 0;
            break;
        }
    }
    G.warmup_cnt[p * kVH + lv] = w;
    G.fallback[p * kVH + lv]   = fb;
}

// ============================================================================
// Stage 2b: Parallel Partition State Warmup (H_exit) & Exact Transition (M_buf)
// Grid: dim3(kVH, 4, 2 * (P - 1)), Block: 128 threads (4 warps)
//   blockIdx.z in [0, P-1):        computes H_exit[p, lv] (warmup-only if !fb,
//                                  full from ssm_st if p==0&&fb, full from 0 if p>0&&fb)
//   blockIdx.z in [P-1, 2*(P-1)):  computes M_buf[p, lv] ONLY if p > 0 && fb (else 1-cycle exit!)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_gdn_fql_prepare_h(PfGdnFql G, const float* __restrict__ ssm_st, int C, int nchunks, int P) {
    const int lv    = (int)blockIdx.x;  // 0..23
    const int c_blk = (int)blockIdx.y;  // 0..3
    const int bz    = (int)blockIdx.z;  // 0..2*(P-1)-1
    const int pm1   = P - 1;
    const bool is_m = (bz >= pm1);
    const int p     = is_m ? (bz - pm1) : bz;

    const int fb = G.fallback[p * kVH + lv];
    if (is_m && (p == 0 || fb == 0)) return;  // 1-cycle exit for fast-decay & p==0!

    int c0, c1;
    fql_part_bounds(p, P, nchunks, c0, c1);
    if (c0 >= c1) return;
    const int w = G.warmup_cnt[p * kVH + lv];
    const int c_start = (fb == 0) ? (c1 - w) : c0;

    const int c0_col = c_blk * 32;
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int half   = lane >> 4;
    const int w_m    = wid & 1;
    const int w_n    = wid >> 1;
    const int my_col = w_n * 16 + l16;

    const size_t base_hc = (size_t)lv * (size_t)G.Ccap;
    const _Float16* W_lv = G.W + base_hc * 128u;
    const float*    U_lv = G.U + base_hc * 128u;
    const _Float16* KdT_lv = G.KdT + (size_t)lv * (size_t)nchunks * 128u * 32u;

    v8f32 acc[4];
    if (is_m) {
        // Initialize M = I_128
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                acc[tm][i] = (row == (c0_col + my_col)) ? 1.0f : 0.0f;
            }
        }
    } else if (p == 0 && fb != 0) {
        // p==0 slow-decay starts directly from known incoming ssm_st[lv]!
        const float* S0 = ssm_st + (size_t)lv * 128u * 128u;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                acc[tm][i] = S0[(size_t)row * 128u + (size_t)(c0_col + my_col)];
            }
        }
    } else {
        // Fast-decay halo warmup OR p>0 slow-decay H_p: starts from 0
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
            acc[tm] = (v8f32){0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        }
    }

    // Only 11.0 KB LDS!
    __shared__ _Float16 smS[32][136];   // 8,704 B
    __shared__ _Float16 smUtT[32][40];  // 2,560 B

    for (int c = c_start; c < c1; ++c) {
        const int t0 = c * 32;
        const int L  = (C - t0 < 32) ? (C - t0) : 32;
        const float g_end = G.gend[(size_t)lv * (size_t)nchunks + (size_t)c];

        // 1. Store acc -> smS (f16)
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                smS[my_col][row] = (_Float16)fmaxf(-65000.f, fminf(65000.f, acc[tm][i]));
            }
        }
        __syncthreads();

        // 2. WS = W @ smS -> smUtT = (is_m ? -WS : U - WS)
        v8f32 ws = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int wt = w_m * 16 + l16;
        const _Float16* w_row = (wt < L) ? (W_lv + (size_t)(t0 + wt) * 128u) : nullptr;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const v16f16 a = w_row ? fql_load_v16(w_row + ks * 16)
                                   : (v16f16){0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
            const v16f16 b = fql_load_v16(&smS[my_col][ks * 16]);
            ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, ws);
        }
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = w_m * 16 + i * 2 + half;
            float ut = 0.0f;
            if (t < L) {
                ut = is_m ? (-ws[i]) : (U_lv[(size_t)(t0 + t) * 128u + (size_t)(c0_col + my_col)] - ws[i]);
            }
            smUtT[my_col][t] = (_Float16)fmaxf(-65000.f, fminf(65000.f, ut));
        }
        __syncthreads();

        // 3. acc = g_end * acc + KdT @ smUtT (#pragma unroll 1 keeps VGPR ~80!)
        const _Float16* KdT_c = KdT_lv + (size_t)c * 128u * 32u;
#pragma unroll 1
        for (int tm = 0; tm < 4; ++tm) {
            v8f32 dS = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const int k_row = tm * 32 + w_m * 16 + l16;
            const _Float16* kd_row = KdT_c + (size_t)k_row * 32u;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const v16f16 a = fql_load_v16(kd_row + ks * 16);
                const v16f16 b = fql_load_v16(&smUtT[my_col][ks * 16]);
                dS = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, dS);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[tm][i] = fmaf(g_end, acc[tm][i], dS[i]);
            }
        }
        __syncthreads();
    }

    // Store H_exit[p, lv] (fp32) or M_buf[p, lv] (fp16)
    const size_t st_off = ((size_t)p * (size_t)kVH + (size_t)lv) * 128u * 128u;
    if (is_m) {
        _Float16* dst = G.M_buf + st_off;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                dst[(size_t)row * 128u + (size_t)(c0_col + my_col)] =
                    (_Float16)fmaxf(-65000.f, fminf(65000.f, acc[tm][i]));
            }
        }
    } else {
        float* dst = G.H_exit + st_off;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                dst[(size_t)row * 128u + (size_t)(c0_col + my_col)] = acc[tm][i];
            }
        }
    }
}

// ============================================================================
// Stage 2c: Sequential Partition Prefix Fold -> S_entry[0..P-1, lv]
// Grid: dim3(kVH, 4) = 96 blocks, Block: 128 threads
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_gdn_fql_correct_h0(PfGdnFql G, const float* __restrict__ ssm_st, int P) {
    const int lv     = (int)blockIdx.x;
    const int c_blk  = (int)blockIdx.y;
    const int c0_col = c_blk * 32;
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int half   = lane >> 4;
    const int w_m    = wid & 1;
    const int w_n    = wid >> 1;
    const int my_col = w_n * 16 + l16;

    const float* S0 = ssm_st + (size_t)lv * 128u * 128u;
    v8f32 cur[4];
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = tm * 32 + w_m * 16 + i * 2 + half;
            cur[tm][i] = S0[(size_t)row * 128u + (size_t)(c0_col + my_col)];
        }
    }
    // Store S_entry[0]
    {
        float* dst = G.S_entry + (size_t)lv * 128u * 128u;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                dst[(size_t)row * 128u + (size_t)(c0_col + my_col)] = cur[tm][i];
            }
        }
    }

    __shared__ _Float16 smS[32][136];  // 8,704 B

    for (int p = 0; p < P - 1; ++p) {
        const size_t st_off = ((size_t)p * (size_t)kVH + (size_t)lv) * 128u * 128u;
        const float* Hp = G.H_exit + st_off;
        const int fb = G.fallback[p * kVH + lv];
        if (p == 0 || fb == 0) {
            // Exact copy (no GEMM): p==0 already incorporated ssm_st; !fb decayed prior state < e^-10
#pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = tm * 32 + w_m * 16 + i * 2 + half;
                    cur[tm][i] = Hp[(size_t)row * 128u + (size_t)(c0_col + my_col)];
                }
            }
        } else {
            // cur_new = H_exit[p] + M_buf[p] @ cur
#pragma unroll
            for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = tm * 32 + w_m * 16 + i * 2 + half;
                    smS[my_col][row] = (_Float16)fmaxf(-65000.f, fminf(65000.f, cur[tm][i]));
                }
            }
            __syncthreads();
            const _Float16* Mp = G.M_buf + st_off;
#pragma unroll 1
            for (int tm = 0; tm < 4; ++tm) {
                v8f32 acc;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int row = tm * 32 + w_m * 16 + i * 2 + half;
                    acc[i] = Hp[(size_t)row * 128u + (size_t)(c0_col + my_col)];
                }
                const int m_row = tm * 32 + w_m * 16 + l16;
                const _Float16* mp_row = Mp + (size_t)m_row * 128u;
#pragma unroll
                for (int ks = 0; ks < 8; ++ks) {
                    const v16f16 a = fql_load_v16(mp_row + ks * 16);
                    const v16f16 b = fql_load_v16(&smS[my_col][ks * 16]);
                    acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
                }
                cur[tm] = acc;
            }
            __syncthreads();
        }
        // Write S_entry[p + 1]
        float* dst = G.S_entry + ((size_t)(p + 1) * (size_t)kVH + (size_t)lv) * 128u * 128u;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                dst[(size_t)row * 128u + (size_t)(c0_col + my_col)] = cur[tm][i];
            }
        }
    }
}

// ============================================================================
// Stage 2d: Parallel Main WY Recurrence (all P partitions concurrently!)
// Grid: dim3(kVH, 4, P) = 96*P blocks, Block: 128 threads (~80 VGPR, 11 KB LDS, 3 barriers/chunk)
// ============================================================================
__global__ void __launch_bounds__(128, 2)
k_gdn_fql_main(PfGdnFql G, float* __restrict__ ssm_st, float* __restrict__ out,
               int C, int nchunks, int P) {
    const int lv     = (int)blockIdx.x;  // 0..23
    const int c_blk  = (int)blockIdx.y;  // 0..3
    const int p      = (int)blockIdx.z;  // 0..P-1
    const int c0_col = c_blk * 32;
    const int tid    = (int)threadIdx.x;
    const int wid    = tid >> 5;
    const int lane   = tid & 31;
    const int l16    = lane & 15;
    const int half   = lane >> 4;
    const int w_m    = wid & 1;
    const int w_n    = wid >> 1;
    const int my_col = w_n * 16 + l16;

    int c_start, c_end;
    fql_part_bounds(p, P, nchunks, c_start, c_end);
    if (c_start >= c_end) return;

    const float* S_in = (P == 1)
                            ? (ssm_st + (size_t)lv * 128u * 128u)
                            : (G.S_entry + ((size_t)p * (size_t)kVH + (size_t)lv) * 128u * 128u);
    const size_t base_hc = (size_t)lv * (size_t)G.Ccap;
    const _Float16* W_lv   = G.W   + base_hc * 128u;
    const float*    U_lv   = G.U   + base_hc * 128u;
    const _Float16* Qs_lv  = G.Qs  + base_hc * 128u;
    const _Float16* KdT_lv = G.KdT + (size_t)lv * (size_t)nchunks * 128u * 32u;
    const _Float16* P_lv   = G.P   + (size_t)lv * (size_t)nchunks * 1024u;
    const float inv_sqrt128 = rsqrtf(128.0f);

    v8f32 s_acc[4];
#pragma unroll
    for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = tm * 32 + w_m * 16 + i * 2 + half;
            s_acc[tm][i] = S_in[(size_t)row * 128u + (size_t)(c0_col + my_col)];
        }
    }

    // 11.0 KB total LDS (down from 22.5 KB -> 2-3 blocks/CU!)
    __shared__ _Float16 smS[32][136];   // 8,704 B
    __shared__ _Float16 smUtT[32][40];  // 2,560 B

    for (int c = c_start; c < c_end; ++c) {
        const int t0 = c * 32;
        const int L  = (C - t0 < 32) ? (C - t0) : 32;
        const float g_end = G.gend[(size_t)lv * (size_t)nchunks + (size_t)c];

        // ---- Barrier 1: store S -> smS (f16)
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                smS[my_col][row] = (_Float16)fmaxf(-65000.f, fminf(65000.f, s_acc[tm][i]));
            }
        }
        __syncthreads();

        // ---- Barrier 2: WS = W @ smS -> U_tilde = U - WS -> smUtT
        const int wt = w_m * 16 + l16;
        {
            v8f32 ws = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const _Float16* w_row = (wt < L) ? (W_lv + (size_t)(t0 + wt) * 128u) : nullptr;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const v16f16 a = w_row ? fql_load_v16(w_row + ks * 16)
                                       : (v16f16){0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                const v16f16 b = fql_load_v16(&smS[my_col][ks * 16]);
                ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, ws);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = w_m * 16 + i * 2 + half;
                float ut = 0.0f;
                if (t < L) ut = U_lv[(size_t)(t0 + t) * 128u + (size_t)(c0_col + my_col)] - ws[i];
                smUtT[my_col][t] = (_Float16)fmaxf(-65000.f, fminf(65000.f, ut));
            }
        }
        __syncthreads();

        // ---- Barrier 3: compute O = (Qs @ smS + P @ smUtT) * inv_sqrt128 AND update S in parallel!
        {
            v8f32 o_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            const _Float16* q_row = (wt < L) ? (Qs_lv + (size_t)(t0 + wt) * 128u) : nullptr;
#pragma unroll
            for (int ks = 0; ks < 8; ++ks) {
                const v16f16 a = q_row ? fql_load_v16(q_row + ks * 16)
                                       : (v16f16){0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
                const v16f16 b = fql_load_v16(&smS[my_col][ks * 16]);
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o_acc);
            }
            const _Float16* p_row = P_lv + (size_t)c * 1024u + (size_t)wt * 32u;
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const v16f16 a = fql_load_v16(p_row + ks * 16);
                const v16f16 b = fql_load_v16(&smUtT[my_col][ks * 16]);
                o_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o_acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = w_m * 16 + i * 2 + half;
                if (t < L) {
                    out[(int64_t)(t0 + t) * kGateW + lv * 128 + c0_col + my_col] =
                        o_acc[i] * inv_sqrt128;
                }
            }
        }
        {
            const _Float16* KdT_c = KdT_lv + (size_t)c * 128u * 32u;
#pragma unroll 1
            for (int tm = 0; tm < 4; ++tm) {
                v8f32 dS = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const int k_row = tm * 32 + w_m * 16 + l16;
                const _Float16* kd_row = KdT_c + (size_t)k_row * 32u;
#pragma unroll
                for (int ks = 0; ks < 2; ++ks) {
                    const v16f16 a = fql_load_v16(kd_row + ks * 16);
                    const v16f16 b = fql_load_v16(&smUtT[my_col][ks * 16]);
                    dS = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, dS);
                }
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    s_acc[tm][i] = fmaf(g_end, s_acc[tm][i], dS[i]);
                }
            }
        }
        __syncthreads();
    }

    // Only the last partition writes the final updated state back to ssm_st!
    if (p == P - 1) {
        float* S_out = ssm_st + (size_t)lv * 128u * 128u;
#pragma unroll
        for (int tm = 0; tm < 4; ++tm) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int row = tm * 32 + w_m * 16 + i * 2 + half;
                S_out[(size_t)row * 128u + (size_t)(c0_col + my_col)] = s_acc[tm][i];
            }
        }
    }
}

// Host launch wrapper choosing optimal partition count P for length C.
static inline int pf_gdn_fql_choose_P(int nchunks, int P_max, int P_override = 0) {
    if (P_override > 0) {
        int P = P_override;
        if (P > P_max) P = P_max;
        if (P > nchunks) P = nchunks;
        return P < 1 ? 1 : P;
    }
    static const int w7a_m = []() {
        const char* e = std::getenv("GX_PF_W7A_MASK");
        return e ? std::atoi(e) : 7;
    }();
    int P = 1;
    if ((w7a_m & 4) && kVH <= 16 && nchunks >= 64 && P_max >= 8) P = 8;
    else if (nchunks >= 16) P = 4;  // Probe 1 proved P=4 wins at every C>=512 (fast/mixed/slow)
    else if (nchunks >= 4)  P = 2;
    if (P > P_max) P = P_max;
    if (P > nchunks) P = nchunks;
    return P < 1 ? 1 : P;
}

static inline void pf_gdn_fql_launch(const PfGdnFql& G,
                                     const float* y, const float* ab,
                                     float* ssm_st, float* out,
                                     int C, hipStream_t s,
                                     int P_override = 0,
                                     float threshold = -10.0f) {
    const int nchunks = (C + 31) / 32;
    const int P = pf_gdn_fql_choose_P(nchunks, G.P_max, P_override);
    k_gdn_fql_prep<<<dim3((unsigned)nchunks, kVH), 128, 0, s>>>(y, ab, G, C, nchunks);
    if (P > 1) {
        k_gdn_fql_warmup_plan<<<(unsigned)(P - 1), kWarmupThr, 0, s>>>(G, nchunks, P, threshold);
        k_gdn_fql_prepare_h<<<dim3(kVH, 4, (unsigned)(2 * (P - 1))), 128, 0, s>>>(
            G, ssm_st, C, nchunks, P);
        k_gdn_fql_correct_h0<<<dim3(kVH, 4), 128, 0, s>>>(G, ssm_st, P);
    }
    k_gdn_fql_main<<<dim3(kVH, 4, (unsigned)P), 128, 0, s>>>(G, ssm_st, out, C, nchunks, P);
}

}  // namespace gdn_fql
}  // namespace gx
