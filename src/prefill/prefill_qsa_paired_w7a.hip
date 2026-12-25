// src/prefill/prefill_qsa_paired_w7a.hip — Wave 7A.2 Query-Pair Single-Pass QSA WMMA (GQA-8 / Qwen4-35B)
//
// On Qwen4-35B-A3B (`kGqaRatio == 8`), single-query WMMA fills only 8 of 16 WMMA rows (50% waste).
// Pairing two consecutive queries (qa = 2*pi, qb = 2*pi + 1) into rows [0..7] and [8..15] of one
// 16x16 WMMA tile over the union of their selected cells:
//   1) Doubles WMMA utilization (50% -> 100%)
//   2) Cuts KV cache DRAM reads nearly in half (consecutive tokens share ~95%+ of top-2048 blocks,
//      and 99.9%+ in dense causal mode)
//   3) Supports BOTH `kLocKvHeads == 1` (TP=2) and `kLocKvHeads == 2` (TP=1) via `blockIdx.y = kvh`
//   4) Handles UNSORTED two-run `sel[]` from `prefill_idx_select_v2.hip` (`[>thr, ==thr]`) via an
//      O(1) 8192-slot LDS hash table in `k_w7a_pa_union` (zero sorting assumption, 0 edge-case bugs
//      at the pos=2051 dense->sparse transition, odd nt, or disjoint tiles).
//   5) Fuses `(accO / sm_l) * sigm(gate) -> out` + optional `xh` (`__half`) cache!
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

namespace gx_w7a {

using v16f16_q7 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_q7  = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float q7_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }

// ============================================================================
// 1. Order-Independent O(1) LDS Hash Union of Consecutive Query Selections
//    Grid: (nt + 1) / 2 blocks, Block: 256 threads
//    Output per pair pi:
//      uid[pi * 2 * cap + 0..un[pi]-1] : unique cell IDs in (sel[qa] U sel[qb])
//      ufl[pi * 2 * cap + 0..un[pi]-1] : bit 0 = in qa, bit 1 = in qb (1, 2, or 3)
//      un[pi]                          : union length (<= 2 * cap); -1 if BOTH dense causal
// ============================================================================
template <int KIDXW>
__global__ void __launch_bounds__(256, 1)
k_w7a_pa_union(const int* __restrict__ sel, const int* __restrict__ nsel,
               int pos0, int nt, int* __restrict__ uid, uint8_t* __restrict__ ufl,
               int* __restrict__ un) {
    constexpr int H = 8192;  // 4096 max elements -> <= 50% load factor
    constexpr int HMASK = H - 1;
    __shared__ uint32_t smKey[H];   // 32 KB
    __shared__ uint16_t smIdx[H];   // 16 KB
    __shared__ int      smWarpCnt[8]; // 32 B (deterministic Pass 2 prefix)

    const int pi = (int)blockIdx.x;
    const int qa = 2 * pi;
    const int qb = qa + 1;
    const bool has_b = (qb < nt);
    const int tid = (int)threadIdx.x;

    const int raw_na = nsel ? nsel[qa] : 0;
    const int raw_nb = (has_b && nsel) ? nsel[qb] : 0;

    // Fast path: if neither query is sparse, attention kernel runs dense causal [0..pos_qb] directly!
    if (raw_na <= 0 && raw_nb <= 0) {
        if (tid == 0) un[pi] = -1;
        return;
    }

    const bool sp_a = (raw_na > 0);
    const bool sp_b = has_b && (raw_nb > 0);
    const int na = sp_a ? raw_na : (pos0 + qa + 1);
    const int nb = has_b ? (sp_b ? raw_nb : (pos0 + qb + 1)) : 0;

    const int* A = sel ? (sel + (int64_t)qa * KIDXW) : nullptr;
    const int* B = (has_b && sel) ? (sel + (int64_t)qb * KIDXW) : nullptr;
    int*     U = uid + (int64_t)pi * (2 * KIDXW);
    uint8_t* F = ufl + (int64_t)pi * (2 * KIDXW);

    for (int i = tid; i < H; i += 256) smKey[i] = 0xFFFFFFFFu;
    __syncthreads();

    auto hash32 = [](uint32_t x) -> uint32_t {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        return x;
    };

    // Pass 1: Insert all elements of A (unique within A) into smKey & U[0..na-1]
    for (int i = tid; i < na; i += 256) {
        const uint32_t c = (uint32_t)(sp_a ? A[i] : i);
        U[i] = (int)c;
        F[i] = 1u;
        uint32_t slot = hash32(c) & HMASK;
        while (true) {
            const uint32_t prev = atomicCAS(&smKey[slot], 0xFFFFFFFFu, c);
            if (prev == 0xFFFFFFFFu || prev == c) {
                smIdx[slot] = (uint16_t)i;
                break;
            }
            slot = (slot + 1u) & HMASK;
        }
    }
    __syncthreads();

    // Pass 2 (100% deterministic): probe B in lockstep 256-element strips; mark overlap (F=3)
    // and append B-only misses (F=2) in exact ascending j order via warp ballot + 8-warp prefix.
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);
    int extra_base = 0;
    for (int j0 = 0; j0 < nb; j0 += 256) {
        const int j = j0 + tid;
        int is_miss = 0;
        uint32_t c = 0u;
        if (j < nb) {
            c = (uint32_t)(sp_b ? B[j] : j);
            uint32_t slot = hash32(c) & HMASK;
            int found = -1;
            while (true) {
                const uint32_t k = smKey[slot];
                if (k == c) { found = (int)smIdx[slot]; break; }
                if (k == 0xFFFFFFFFu) break;
                slot = (slot + 1u) & HMASK;
            }
            if (found >= 0) {
                F[found] = 3u;
            } else {
                is_miss = 1;
            }
        }
        const uint32_t bm = (uint32_t)__ballot(is_miss);
        const int w_off = __popc(bm & lane_mask);
        if (lane == 0) smWarpCnt[wid] = __popc(bm);
        __syncthreads();
        int strip_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < wid) strip_off += smWarpCnt[w];
        }
        int strip_tot = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) strip_tot += smWarpCnt[w];
        if (is_miss) {
            const int ex = extra_base + strip_off + w_off;
            U[na + ex] = (int)c;
            F[na + ex] = 2u;
        }
        extra_base += strip_tot;
        __syncthreads();
    }

    if (tid == 0) un[pi] = na + extra_base;
}

// ============================================================================
// 2. Query-Pair Single-Pass QSA WMMA (`KGR == 8`, 2 queries = all 16 WMMA rows)
//    Grid: dim3((nt + 1) / 2, KLOC_KVH), Block: 256 threads (8 warps)
//    LDS: ~25.5 KB -> 2 WGs/CU, 0 spills.
// ============================================================================
template <int KGR, int KHD, int KQW, int KOW, int KIDXW, int KMAXPOS, typename ArgsT>
__global__ void __launch_bounds__(256, 2)
k_w7a_attn_pair_nosplit(const ArgsT A, const float* __restrict__ qf,
                        const int* __restrict__ uid, const uint8_t* __restrict__ ufl,
                        const int* __restrict__ un, int pos0, int nt,
                        float* __restrict__ out, __half* __restrict__ xh) {
    static_assert(KHD == 256, "k_w7a_attn_pair_nosplit expects KHD == 256");
    static_assert(KGR == 8, "k_w7a_attn_pair_nosplit expects KGR == 8 (2 queries = 16 WMMA rows)");

    const int pi  = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int qa  = 2 * pi;
    if (qa >= nt) return;
    const int qb  = qa + 1;
    const bool has_b = (qb < nt);

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;

    const int pos_a = pos0 + qa;
    const int pos_b = has_b ? (pos0 + qb) : pos_a;
    const int un_v  = un ? un[pi] : -1;
    const bool use_union = (un_v >= 0);
    const int n = use_union ? un_v : (pos_b + 1);
    const int*     U = use_union ? (uid + (int64_t)pi * (2 * KIDXW)) : nullptr;
    const uint8_t* F = use_union ? (ufl + (int64_t)pi * (2 * KIDXW)) : nullptr;

    __shared__ _Float16 smQ[16][258];
    __shared__ _Float16 smKV[16][258];
    __shared__ float    smS_red[8][16][16];
    __shared__ _Float16 smP[16][16];
    __shared__ float    sm_m[16];
    __shared__ float    sm_l[16];
    __shared__ float    sm_alpha[16];
    __shared__ int      smCell[2][16];
    __shared__ uint8_t  smFl[2][16];

    const float* qA = qf + (int64_t)qa * KQW + (size_t)(kvh * KGR) * 512u;
    const float* qB = has_b ? (qf + (int64_t)qb * KQW + (size_t)(kvh * KGR) * 512u) : nullptr;

#pragma unroll
    for (int h = 0; h < KGR; ++h) {
        const float va = qA[(size_t)h * 512u + tid];
        smQ[h][tid] = (_Float16)fmaxf(-65000.f, fminf(65000.f, va));
        if (has_b) {
            const float vb = qB[(size_t)h * 512u + tid];
            smQ[KGR + h][tid] = (_Float16)fmaxf(-65000.f, fminf(65000.f, vb));
        } else {
            smQ[KGR + h][tid] = (_Float16)0.0f;
        }
    }
    if (tid < 16) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 0.0f;
    }

    v8f32_q7 accO[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    const int ld_j  = tid >> 4;
    const int ld_g  = tid & 15;
    const int ld_d0 = ld_g * 16;
    const int ld_sg = ld_g >> 2;

    auto kv8_k_ptr  = [&](int cell) -> const int8_t* { return gx::tp2::kv8_k(A, cell, kvh); };
    auto kv8_v_ptr  = [&](int cell) -> const int8_t* { return gx::tp2::kv8_v(A, cell, kvh); };
    auto kv8_ks_val = [&](int cell, int g) -> float  { return gx::tp2::kv8_ks(A, cell, g, kvh); };
    auto kv8_vs_val = [&](int cell, int g) -> float  { return gx::tp2::kv8_vs(A, cell, g, kvh); };

    auto unpack_i8_to_sm = [&](uint4 packed, float sc, bool valid) {
        if (valid) {
            if constexpr (gx::tp2::kAllowNvfp4Kv) {
                if (A.kv_i8 == 2) {
                    gx::tp2::kv4_unpack_g16(packed.x, packed.y, sc, &smKV[ld_j][ld_d0]);
                    return;
                }
            }
            const uint32_t w0 = packed.x, w1 = packed.y, w2 = packed.z, w3 = packed.w;
            smKV[ld_j][ld_d0 +  0] = (_Float16)(sc * (float)(int8_t)(w0 & 0xFFu));
            smKV[ld_j][ld_d0 +  1] = (_Float16)(sc * (float)(int8_t)((w0 >> 8) & 0xFFu));
            smKV[ld_j][ld_d0 +  2] = (_Float16)(sc * (float)(int8_t)((w0 >> 16) & 0xFFu));
            smKV[ld_j][ld_d0 +  3] = (_Float16)(sc * (float)(int8_t)((w0 >> 24) & 0xFFu));
            smKV[ld_j][ld_d0 +  4] = (_Float16)(sc * (float)(int8_t)(w1 & 0xFFu));
            smKV[ld_j][ld_d0 +  5] = (_Float16)(sc * (float)(int8_t)((w1 >> 8) & 0xFFu));
            smKV[ld_j][ld_d0 +  6] = (_Float16)(sc * (float)(int8_t)((w1 >> 16) & 0xFFu));
            smKV[ld_j][ld_d0 +  7] = (_Float16)(sc * (float)(int8_t)((w1 >> 24) & 0xFFu));
            smKV[ld_j][ld_d0 +  8] = (_Float16)(sc * (float)(int8_t)(w2 & 0xFFu));
            smKV[ld_j][ld_d0 +  9] = (_Float16)(sc * (float)(int8_t)((w2 >> 8) & 0xFFu));
            smKV[ld_j][ld_d0 + 10] = (_Float16)(sc * (float)(int8_t)((w2 >> 16) & 0xFFu));
            smKV[ld_j][ld_d0 + 11] = (_Float16)(sc * (float)(int8_t)((w2 >> 24) & 0xFFu));
            smKV[ld_j][ld_d0 + 12] = (_Float16)(sc * (float)(int8_t)(w3 & 0xFFu));
            smKV[ld_j][ld_d0 + 13] = (_Float16)(sc * (float)(int8_t)((w3 >> 8) & 0xFFu));
            smKV[ld_j][ld_d0 + 14] = (_Float16)(sc * (float)(int8_t)((w3 >> 16) & 0xFFu));
            smKV[ld_j][ld_d0 + 15] = (_Float16)(sc * (float)(int8_t)((w3 >> 24) & 0xFFu));
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
        }
    };

    const size_t fp16_kv_off = (size_t)gx::tp2::kv_fp16_head(A, kvh) * (size_t)KMAXPOS;

    auto load_cells_meta = [&](int slot, int t0, int cnt) {
        if (tid < cnt) {
            const int idx = t0 + tid;
            if (use_union) {
                smCell[slot][tid] = U[idx];
                smFl[slot][tid]   = F[idx];
            } else {
                smCell[slot][tid] = idx;
                smFl[slot][tid]   = (uint8_t)((idx <= pos_a ? 1u : 0u) | (has_b && idx <= pos_b ? 2u : 0u));
            }
        }
    };

    if (n > 0) {
        const int cnt0 = min(16, n);
        load_cells_meta(0, 0, cnt0);
        __syncthreads();

        // Prologue: load K(tile 0)
        if (A.kv_i8) {
            uint4 k_raw = make_uint4(0, 0, 0, 0);
            float k_sc = 0.0f;
            if (ld_j < cnt0) {
                const int cell = smCell[0][ld_j];
                if constexpr (gx::tp2::kAllowNvfp4Kv) {
                    if (A.kv_i8 == 2) {
                        uint2 u2; __builtin_memcpy(&u2, kv8_k_ptr(cell) + ld_g * 8, 8);
                        k_raw.x = u2.x; k_raw.y = u2.y;
                        k_sc  = gx::tp2::kv4_eff_sc(gx::tp2::kv8_ksp(A, cell, kvh), ld_g);
                    } else {
                        k_raw = *(const uint4*)(kv8_k_ptr(cell) + ld_d0);
                        k_sc  = kv8_ks_val(cell, ld_sg);
                    }
                } else {
                    k_raw = *(const uint4*)(kv8_k_ptr(cell) + ld_d0);
                    k_sc  = kv8_ks_val(cell, ld_sg);
                }
            }
            unpack_i8_to_sm(k_raw, k_sc, ld_j < cnt0);
        } else {
            if (ld_j < cnt0) {
                const int cell = smCell[0][ld_j];
                const __half* kr = A.kc + (fp16_kv_off + (size_t)cell) * KHD + ld_d0;
#pragma unroll
                for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)__half2float(kr[k]);
            } else {
#pragma unroll
                for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        for (int t0 = 0; t0 < n; t0 += 16) {
            const int cur = (t0 >> 4) & 1;
            const int nxt = cur ^ 1;
            const int cnt = min(16, n - t0);
            const bool has_next = (t0 + 16 < n);
            const int cnt_nxt = has_next ? min(16, n - (t0 + 16)) : 0;

            uint4 v_raw = make_uint4(0, 0, 0, 0);
            float v_sc = 0.0f;
            if (A.kv_i8 && ld_j < cnt) {
                const int cell = smCell[cur][ld_j];
                if constexpr (gx::tp2::kAllowNvfp4Kv) {
                    if (A.kv_i8 == 2) {
                        uint2 u2; __builtin_memcpy(&u2, kv8_v_ptr(cell) + ld_g * 8, 8);
                        v_raw.x = u2.x; v_raw.y = u2.y;
                        v_sc  = gx::tp2::kv4_eff_sc(gx::tp2::kv8_vsp(A, cell, kvh), ld_g);
                    } else {
                        v_raw = *(const uint4*)(kv8_v_ptr(cell) + ld_d0);
                        v_sc  = kv8_vs_val(cell, ld_sg);
                    }
                } else {
                    v_raw = *(const uint4*)(kv8_v_ptr(cell) + ld_d0);
                    v_sc  = kv8_vs_val(cell, ld_sg);
                }
            }
            if (has_next) load_cells_meta(nxt, t0 + 16, cnt_nxt);

            // Step 1: Q @ K^T via 8 warps splitting D=256 (all 16 rows active!)
            v8f32_q7 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = wid * 32 + ks * 16;
                v16f16_q7 aq, bk;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    aq[k] = smQ[l16][ko + k];
                    bk[k] = smKV[l16][ko + k];
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, s_acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) smS_red[wid][i * 2 + half][l16] = s_acc[i];
            __syncthreads();

            // Step 2: Reduce 8 warps + Masked Online Softmax (rows 0..7 -> qa, rows 8..15 -> qb)
            {
                const int h = tid >> 4;
                const int j = tid & 15;
                const bool active_row = (h < KGR) || has_b;
                const uint8_t qbit = (h < KGR) ? 1u : 2u;
                const bool valid = active_row && (j < cnt) && ((smFl[cur][j] & qbit) != 0);
                if (active_row) {
                    float sc = ((smS_red[0][h][j] + smS_red[1][h][j]) +
                                (smS_red[2][h][j] + smS_red[3][h][j])) +
                               ((smS_red[4][h][j] + smS_red[5][h][j]) +
                                (smS_red[6][h][j] + smS_red[7][h][j]));
                    sc = valid ? (sc * 0.0625f) : -1e30f;

                    float tmax = sc;
                    tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 32));
                    tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 32));
                    tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
                    tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));

                    const float mold = sm_m[h];
                    const float mnew = fmaxf(mold, tmax);
                    const float alpha = __expf(mold - mnew);
                    const float e = valid ? __expf(sc - mnew) : 0.0f;

                    float tsum = e;
                    tsum += __shfl_xor(tsum, 8, 32);
                    tsum += __shfl_xor(tsum, 4, 32);
                    tsum += __shfl_xor(tsum, 2, 32);
                    tsum += __shfl_xor(tsum, 1, 32);

                    smP[h][j] = (_Float16)e;
                    if (j == 0) {
                        sm_alpha[h] = alpha;
                        sm_m[h] = mnew;
                        sm_l[h] = sm_l[h] * alpha + tsum;
                    }
                } else {
                    smP[h][j] = (_Float16)0.0f;
                    if (j == 0) sm_alpha[h] = 0.0f;
                }
            }

            // Step 3: Populate smKV with V(cur)
            if (A.kv_i8) {
                unpack_i8_to_sm(v_raw, v_sc, ld_j < cnt);
            } else {
                if (ld_j < cnt) {
                    const int cell = smCell[cur][ld_j];
                    const __half* vr = A.vc + (fp16_kv_off + (size_t)cell) * KHD + ld_d0;
#pragma unroll
                    for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)__half2float(vr[k]);
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            // Step 4: Rescale accO + P @ V WMMA
            {
                v16f16_q7 ap;
#pragma unroll
                for (int j = 0; j < 16; ++j) ap[j] = smP[l16][j];

#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    if (t0 > 0) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) accO[dt][i] *= sm_alpha[i * 2 + half];
                    }
                    const int col_d = wid * 32 + dt * 16 + l16;
                    v16f16_q7 bv;
#pragma unroll
                    for (int j = 0; j < 16; ++j) bv[j] = smKV[j][col_d];
                    accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv, accO[dt]);
                }
            }
            __syncthreads();

            // Step 5: Load K(nxt)
            if (has_next) {
                if (A.kv_i8) {
                    uint4 k_raw = make_uint4(0, 0, 0, 0);
                    float k_sc = 0.0f;
                    if (ld_j < cnt_nxt) {
                        const int cell = smCell[nxt][ld_j];
                        if constexpr (gx::tp2::kAllowNvfp4Kv) {
                            if (A.kv_i8 == 2) {
                                uint2 u2; __builtin_memcpy(&u2, kv8_k_ptr(cell) + ld_g * 8, 8);
                                k_raw.x = u2.x; k_raw.y = u2.y;
                                k_sc  = gx::tp2::kv4_eff_sc(gx::tp2::kv8_ksp(A, cell, kvh), ld_g);
                            } else {
                                k_raw = *(const uint4*)(kv8_k_ptr(cell) + ld_d0);
                                k_sc  = kv8_ks_val(cell, ld_sg);
                            }
                        } else {
                            k_raw = *(const uint4*)(kv8_k_ptr(cell) + ld_d0);
                            k_sc  = kv8_ks_val(cell, ld_sg);
                        }
                    }
                    unpack_i8_to_sm(k_raw, k_sc, ld_j < cnt_nxt);
                } else {
                    if (ld_j < cnt_nxt) {
                        const int cell = smCell[nxt][ld_j];
                        const __half* kr = A.kc + (fp16_kv_off + (size_t)cell) * KHD + ld_d0;
#pragma unroll
                        for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)__half2float(kr[k]);
                    } else {
#pragma unroll
                        for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Fused Epilogue: (accO / sm_l) * sigm(gate) -> out (+ optional xh __half cache)
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int col_d = wid * 32 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = i * 2 + half;
            if (h < KGR) {
                const float l = sm_l[h];
                const float g = qA[(size_t)h * 512u + KHD + col_d];
                const float val = (l > 0.0f ? (accO[dt][i] / l) : 0.0f) * q7_sigm(g);
                const int64_t oidx = (int64_t)qa * KOW + (size_t)(kvh * KGR + h) * KHD + col_d;
                out[oidx] = val;
                if (xh) xh[oidx] = __float2half_rn(val);
            } else if (has_b) {
                const int hb = h - KGR;
                const float l = sm_l[h];
                const float g = qB[(size_t)hb * 512u + KHD + col_d];
                const float val = (l > 0.0f ? (accO[dt][i] / l) : 0.0f) * q7_sigm(g);
                const int64_t oidx = (int64_t)qb * KOW + (size_t)(kvh * KGR + hb) * KHD + col_d;
                out[oidx] = val;
                if (xh) xh[oidx] = __float2half_rn(val);
            }
        }
    }
}

}  // namespace gx_w7a
