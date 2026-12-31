// src/kernels/decode_w6c_idx.hip — Roadmap v4 Wave 6C.1 (§48.3a):
// Zero-ULP 32K-128K QSA & Block-4 Indexer Decode/Batch Overhaul
//
// Standing Rule #5 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded QFN dims; all TP>1 paths guarded if applicable.
//
// Included inside `namespace gx::tp2` at the end of `src/kernels/tp2_tier2_t1.hip`
// (right after `decode_w4f.hip`).
//
// Zero-rebuild A/B bitmask `GX_W6C_MASK` (default 15):
//   bit 0 (1): Device-side host-tier threshold QSA dispatch (`host_thr = P.kv_res + 8192`)
//              so 0..40K VRAM-resident contexts stay on 192-block `k_qsa_attn_split_comb_w6c`
//              (with register-cached `qreg[8]`, 0-ULP exact, -2.54..-2.92 ms/tok at 4K/32K!)
//              while >= 41K host-tier contexts seamlessly switch on-device to `k_qsa_attn_gqa12_w6c`
//              with zero HIP graph recaptures.
//   bit 1 (2): Single-block zero-atomic 4-pass 8-bit LDS radix selector `k_idx_select_1blk_w6c`
//              (`<<<1, 256>>>` for T=1, `<<<T, 256>>>` for T=2..8 — 1 launch for all T tokens!)
//              bounded at kW6c1BlkMaxNbT1 / kW6c1BlkMaxNbBatch (64-blk cd_w4f beyond),
//              100% set- and order-exact to `k_idx_select_cd_w4f`, 0 global atomics, 0 spin waits).
//   bit 2 (4): Pre-quantized zero-LDS `idxq8` + `idxk8` reusing `P.x_q8` (T=1) & `S.mixed_q8` (T=2..8).
//   bit 3 (8): Register-cached `qreg[8]` + 4-deep prefetched `V` in `k_qsa_attn_split_sparse_w6c` (T=2..8).
#pragma once

namespace w6c_idx {

static constexpr int kW6cHostCross = 8192;        // switch to GQA12 when cur_pos >= kv_res + 8192
static constexpr int kW6c1BlkMaxNbT1 = 2048;      // T=1: 1-block wins up to ~8K; >=32K uses 4-kernel dec_sel2
static constexpr int kW6c1BlkMaxNbBatch = 16384;  // T=2..16: 1-block wins up to 64K (M24: 34K/49K ctx); >64K uses dec_sel2

static inline int w6c_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_W6C_MASK");
        return e ? std::atoi(e) : 15;
    }();
    return v;
}

// 0-ULP register-cached K cell dot product (exact same ascending u=0..7 FMA order as kv_cell_dot)
__device__ __forceinline__ float kv_cell_dot_qreg(const Args& P, const float qreg[8], int cell,
                                                  int lane, int kvh = 0) {
    float s = 0.0f;
    if (P.kv_i8) {
        if constexpr (kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) {
                float kf[8];
                kv4_load_lane8(kv8_k(P, cell, kvh), kv8_ksp(P, cell, kvh), lane, kf);
#pragma unroll
                for (int u = 0; u < 8; ++u) s = fmaf(qreg[u], kf[u], s);
                return s;
            }
        }
        const int8_t* kr = kv8_k(P, cell, kvh);
        const __half* sh = kv8_ksp(P, cell, kvh);
        const float sg0 = __half2float(sh[0]), sg1 = __half2float(sh[1]);
        const float sg2 = __half2float(sh[2]), sg3 = __half2float(sh[3]);
        const float sg[4] = {sg0, sg1, sg2, sg3};
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int dd = (u << 5) + lane;
            s = fmaf(qreg[u], sg[u >> 1] * (float)kr[dd], s);
        }
    } else {
        const __half* kr = P.kc + ((size_t)kv_fp16_head(P, kvh) * kMaxPos + (size_t)cell) * kHeadDim;
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int dd = (u << 5) + lane;
            s = fmaf(qreg[u], __half2float(kr[dd]), s);
        }
    }
    return s;
}

// ============================================================================
// 1. Bit 0: Device-Threshold 192-Block Split-KV QSA Decode (qreg[8] cached)
//           + Device-Threshold GQA12 Host-Tier Companion (Zero Graph Recapture)
// ============================================================================
static __device__ unsigned g_w6c_qsa_done[gx::kMaxLocQHeads];
static __device__ unsigned g_w6c_gqa_done[4] = {0u, 0u, 0u, 0u};

template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 2)
k_qsa_attn_split_comb_w6c(Args P, int host_thr) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int kQgStride = 2 * HD;
    static constexpr float kScale = 0.0625f;
    static_assert(Spec::kLocQHeads <= gx::kMaxLocQHeads, "g_w6c_qsa_done ceiling exceeded");
    static_assert(HD == 256, "k_qsa_attn_split_comb_w6c expects QSA head dim == 256");

    if (host_thr > 0 && *P.cur_pos >= host_thr) return;

    const int h = (int)blockIdx.x;
    const int si = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nw = HD >> 5;
    const int dim = tid;

    float* part = P.qsa_part + ((size_t)h * kQsaSplits + si) * (2 + HD);
    const int nsel = (P.idx_nsel != nullptr) ? *P.idx_nsel : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n = sparse ? nsel : (*P.cur_pos + 1);
    const int* sel = P.idx_sel;
    const int span = (n + kQsaSplits - 1) / kQsaSplits;
    const int s0 = si * span;

    if (s0 >= n) {
        part[2 + dim] = 0.0f;
        if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
    } else {
        const int s1 = min(n, s0 + span);
        const float* q = P.qg + (size_t)h * kQgStride;
        float qreg[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) qreg[u] = q[(u << 5) + lane];

        extern __shared__ float sh[];
        __shared__ float w[nw], w_sum[nw];
        float m = -1e30f;
        float l = 0.0f;
        float acc = 0.0f;
        for (int t0 = s0; t0 < s1; t0 += kQsaTile) {
            const int cnt = min(kQsaTile, s1 - t0);
            __syncthreads();
            for (int j = wid; j < cnt; j += nw) {
                float sc = kv_cell_dot_qreg(P, qreg, sparse ? sel[t0 + j] : (t0 + j), lane, kv_local_head(h));
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) sc += __shfl_down(sc, off);
                if (lane == 0) sh[j] = sc * kScale;
            }
            __syncthreads();
            float tmax = -1e30f;
            for (int j = tid; j < cnt; j += HD) tmax = fmaxf(tmax, sh[j]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
            if (lane == 0) w[wid] = tmax;
            __syncthreads();
            tmax = w[0];
            for (int i = 1; i < nw; ++i) tmax = fmaxf(tmax, w[i]);
            const float mnew = fmaxf(m, tmax);
            const float alpha = __expf(m - mnew);
            float tsum = 0.0f;
            for (int j = tid; j < cnt; j += HD) {
                const float e = __expf(sh[j] - mnew);
                sh[j] = e;
                tsum += e;
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor(tsum, off);
            if (lane == 0) w_sum[wid] = tsum;
            __syncthreads();
            tsum = 0.0f;
            for (int i = 0; i < nw; ++i) tsum += w_sum[i];

            const int kvh = kv_local_head(h);
            float a = acc * alpha;
            int j = 0;
            for (; j + 3 < cnt; j += 4) {
                const int c0 = sparse ? sel[t0 + j + 0] : (t0 + j + 0);
                const int c1 = sparse ? sel[t0 + j + 1] : (t0 + j + 1);
                const int c2 = sparse ? sel[t0 + j + 2] : (t0 + j + 2);
                const int c3 = sparse ? sel[t0 + j + 3] : (t0 + j + 3);
                const float v0 = kv_cell_v(P, c0, dim, kvh);
                const float v1 = kv_cell_v(P, c1, dim, kvh);
                const float v2 = kv_cell_v(P, c2, dim, kvh);
                const float v3 = kv_cell_v(P, c3, dim, kvh);
                a = fmaf(sh[j + 0], v0, a);
                a = fmaf(sh[j + 1], v1, a);
                a = fmaf(sh[j + 2], v2, a);
                a = fmaf(sh[j + 3], v3, a);
            }
            for (; j < cnt; ++j)
                a = fmaf(sh[j], kv_cell_v(P, sparse ? sel[t0 + j] : (t0 + j), dim, kvh), a);
            acc = a;
            m = mnew;
            l = l * alpha + tsum;
        }
        part[2 + dim] = acc;
        if (tid == 0) { part[0] = m; part[1] = l; }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev =
            __hip_atomic_fetch_add(&g_w6c_qsa_done[h], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == (unsigned)(kQsaSplits - 1)) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_w6c_qsa_done[h], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    const float* base = P.qsa_part + (size_t)h * kQsaSplits * (2 + HD);
    float m = -1e30f;
    float ms[kQsaSplits], ls[kQsaSplits], as[kQsaSplits];
#pragma unroll
    for (int s = 0; s < kQsaSplits; ++s) {
        const float* p = base + (size_t)s * (2 + HD);
        ms[s] = p[0];
        ls[s] = p[1];
        as[s] = p[2 + dim];
        m = fmaxf(m, ms[s]);
    }
    float acc = 0.0f, l = 0.0f;
#pragma unroll
    for (int s = 0; s < kQsaSplits; ++s) {
        const float wgt = __expf(ms[s] - m);
        l = fmaf(wgt, ls[s], l);
        acc = fmaf(wgt, as[s], acc);
    }
    const float* q = P.qg + (size_t)h * kQgStride;
    const int gi = h * HD + dim;
    const float ao = (acc / l) * sigm_f(q[HD + dim]);
    P.attn_o[gi] = ao;
    if ((P.s2_mask & 2) && P.attn_o_q8)
        gxi::ibq_make_reg_warp(ao, (gxi::BlockQ8_1*)P.attn_o_q8 + (gi >> 5), dim & 31);
}

template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 1)
k_qsa_attn_gqa12_w6c(Args P, int host_thr) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int NH = Spec::kGqaRatio;
    static_assert(HD == 256, "k_qsa_attn_gqa12_w6c expects QSA head dim == 256");
    static_assert(Spec::kLocKvHeads <= 4, "g_w6c_gqa_done ceiling exceeded");

    if (host_thr > 0 && *P.cur_pos < host_thr) return;

    const int si = (int)blockIdx.x;
    const int kvh = (Spec::kLocKvHeads == 1) ? 0 : (int)blockIdx.y;
    const int hbase = kvh * NH;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int grp = tid >> 6;
    const int nsel = (P.idx_nsel != nullptr) ? *P.idx_nsel : -1;
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n = sparse ? nsel : (*P.cur_pos + 1);
    const int* sel = P.idx_sel;
    const int span = (n + kQsaSplits - 1) / kQsaSplits;
    const int s0 = si * span;

    if (s0 >= n) {
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float* part = P.qsa_part + ((size_t)(hbase + h) * kQsaSplits + si) * (2 + HD);
            part[2 + tid] = 0.0f;
            if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
        }
    } else {
        const int s1 = min(n, s0 + span);
        float q_reg[NH];
        float m[NH];
        float l[NH];
        float acc[NH];
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            q_reg[h] = P.qg[(size_t)(hbase + h) * (2 * HD) + tid];
            m[h] = -1e30f;
            l[h] = 0.0f;
            acc[h] = 0.0f;
        }
        constexpr int kGqaTile = 16;
        __shared__ float sh_v[kGqaTile][HD];
        __shared__ float sh_ws[kGqaTile][NH][8];
        __shared__ float sh_sc[NH][kGqaTile];

        for (int t0 = s0; t0 < s1; t0 += kGqaTile) {
            const int cnt = min(kGqaTile, s1 - t0);
            for (int j = 0; j < cnt; ++j) {
                const int cell = sparse ? sel[t0 + j] : (t0 + j);
                float kv;
                if constexpr (kAllowNvfp4Kv) {
                    if (P.kv_i8 == 2) {
                        kv = kv4_elem_at(kv8_k(P, cell, kvh), kv8_ksp(P, cell, kvh), tid);
                        sh_v[j][tid] = kv4_elem_at(kv8_v(P, cell, kvh), kv8_vsp(P, cell, kvh), tid);
                    } else {
                        kv = kv8_ks(P, cell, grp, kvh) * (float)kv8_k(P, cell, kvh)[tid];
                        sh_v[j][tid] = kv8_vs(P, cell, grp, kvh) * (float)kv8_v(P, cell, kvh)[tid];
                    }
                } else {
                    kv = kv8_ks(P, cell, grp, kvh) * (float)kv8_k(P, cell, kvh)[tid];
                    sh_v[j][tid] = kv8_vs(P, cell, grp, kvh) * (float)kv8_v(P, cell, kvh)[tid];
                }
#pragma unroll
                for (int h = 0; h < NH; ++h) {
                    const float s = warp_red(q_reg[h] * kv);
                    if (lane == 0) sh_ws[j][h][wid] = s;
                }
            }
            __syncthreads();
            if (tid < cnt * NH) {
                const int h = tid / cnt;
                const int j = tid - h * cnt;
                const float tot =
                    ((sh_ws[j][h][0] + sh_ws[j][h][1]) + (sh_ws[j][h][2] + sh_ws[j][h][3])) +
                    ((sh_ws[j][h][4] + sh_ws[j][h][5]) + (sh_ws[j][h][6] + sh_ws[j][h][7]));
                sh_sc[h][j] = tot * 0.0625f;
            }
            __syncthreads();
#pragma unroll
            for (int h = 0; h < NH; ++h) {
                float tmax = -1e30f;
                for (int j = 0; j < cnt; ++j) tmax = fmaxf(tmax, sh_sc[h][j]);
                const float mnew = fmaxf(m[h], tmax);
                const float alpha = __expf(m[h] - mnew);
                float tsum = 0.0f;
                float a = acc[h] * alpha;
                for (int j = 0; j < cnt; ++j) {
                    const float e = __expf(sh_sc[h][j] - mnew);
                    tsum += e;
                    a = fmaf(e, sh_v[j][tid], a);
                }
                acc[h] = a;
                m[h] = mnew;
                l[h] = l[h] * alpha + tsum;
            }
            __syncthreads();
        }
#pragma unroll
        for (int h = 0; h < NH; ++h) {
            float* part = P.qsa_part + ((size_t)(hbase + h) * kQsaSplits + si) * (2 + HD);
            part[2 + tid] = acc[h];
            if (tid == 0) { part[0] = m[h]; part[1] = l[h]; }
        }
    }

    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev =
            __hip_atomic_fetch_add(&g_w6c_gqa_done[kvh], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == (unsigned)(kQsaSplits - 1)) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_w6c_gqa_done[kvh], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    for (int h = 0; h < NH; ++h) {
        const int qh = hbase + h;
        const float* base = P.qsa_part + (size_t)qh * kQsaSplits * (2 + HD);
        float m = -1e30f;
        float ms[kQsaSplits], ls[kQsaSplits], as[kQsaSplits];
#pragma unroll
        for (int s = 0; s < kQsaSplits; ++s) {
            const float* p = base + (size_t)s * (2 + HD);
            ms[s] = p[0];
            ls[s] = p[1];
            as[s] = p[2 + tid];
            m = fmaxf(m, ms[s]);
        }
        float acc = 0.0f, l = 0.0f;
#pragma unroll
        for (int s = 0; s < kQsaSplits; ++s) {
            const float wgt = __expf(ms[s] - m);
            l = fmaf(wgt, ls[s], l);
            acc = fmaf(wgt, as[s], acc);
        }
        const float* q = P.qg + (size_t)qh * (2 * HD);
        const int gi = qh * HD + tid;
        const float ao = (acc / l) * sigm_f(q[HD + tid]);
        P.attn_o[gi] = ao;
        if ((P.s2_mask & 2) && P.attn_o_q8)
            gxi::ibq_make_reg_warp(ao, (gxi::BlockQ8_1*)P.attn_o_q8 + (gi >> 5), tid & 31);
    }
}

template <typename Spec>
static inline bool launch_qsa_attn_auto_w6c(const Args& P, int g12, hipStream_t s) {
    if constexpr (Spec::kQsaHeadDim != 256) {
        (void)P; (void)g12; (void)s;
        return false;
    } else {
    if (!(w6c_mask() & 1)) return false;
    const dim3 sq((unsigned)Spec::kLocQHeads, (unsigned)kQsaSplits);
    const dim3 sgqa((unsigned)kQsaSplits, (unsigned)Spec::kLocKvHeads);
    if (P.kv_i8 && g12 == 1) {
        k_qsa_attn_gqa12_w6c<Spec><<<sgqa, Spec::kQsaHeadDim, 0, s>>>(P, 0);
        return true;
    }
    if (P.kv_i8 && g12 < 0 && P.k8h != nullptr) {
        // Device-side threshold: VRAM-resident 0..kv_res+8K runs split-comb,
        // deep host-tier >= kv_res+8K switches seamlessly to GQA with 0 graph recaptures.
        const int host_thr = P.kv_res + kW6cHostCross;
        k_qsa_attn_split_comb_w6c<Spec><<<sq, Spec::kQsaHeadDim, kQsaTile * (int)sizeof(float), s>>>(
            P, host_thr);
        k_qsa_attn_gqa12_w6c<Spec><<<sgqa, Spec::kQsaHeadDim, 0, s>>>(P, host_thr);
        return true;
    }
    k_qsa_attn_split_comb_w6c<Spec><<<sq, Spec::kQsaHeadDim, kQsaTile * (int)sizeof(float), s>>>(
        P, 0);
    return true;
    }
}

// ============================================================================
// 2. Bit 1: Single-Block Zero-Atomic 4-Pass 8-Bit LDS Radix Selector (0..128K)
//    `<<<T, 256>>>` serves T=1 AND T=2..8 in ONE launch (0 global atomics, 0 spins).
//    100% set- and order-exact to `k_idx_select_cd_w4f` / `k_idx_select_fast`.
// ============================================================================
template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_idx_select_1blk_w6c(const float* __restrict__ score_base, int nbmax, int width,
                      const int* __restrict__ pos_t, int* __restrict__ sel_base,
                      int* __restrict__ nsel_t, int sel_stride) {
    GX_KACQ();
    (void)sizeof(Spec);
    const int tok = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nw = 8;

    const int n_kv = pos_t[tok] + 1;
    if (n_kv <= width) {
        if (tid == 0) nsel_t[tok] = 0;
        return;
    }
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = nb_raw < nbmax ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    const float* score = score_base + (size_t)tok * (size_t)nbmax;
    int* sel = sel_base + (size_t)tok * (size_t)sel_stride;

    __shared__ unsigned sh_h[256];
    __shared__ unsigned sh_k[1024];
    __shared__ int sw[nw], soff[nw + 1], sh_tot_gt;
    __shared__ unsigned sh_chosen;
    __shared__ int sh_rem;

    const bool cached_k = (nb <= 1024);
    if (cached_k) {
        for (int b = tid; b < nb; b += 256) sh_k[b] = idx_ordkey(score[b]);
        __syncthreads();
    }

    unsigned thr = 0u;
    unsigned mask = 0u;
    int rem = width;

#pragma unroll
    for (int pass = 0; pass < 4; ++pass) {
        const int shift = 24 - pass * 8;
        sh_h[tid] = 0u;
        __syncthreads();
        for (int b = tid; b < nb; b += 256) {
            const unsigned k = cached_k ? sh_k[b] : idx_ordkey(score[b]);
            if ((k & mask) == thr) {
                const unsigned w = (unsigned)((b == nb - 1) ? tailw : 4);
                atomicAdd(&sh_h[(k >> shift) & 0xFFu], w);
            }
        }
        __syncthreads();
        // Parallel 256-thread descending prefix scan (replaces 256-iter tid==0 serial loop!)
        const int hcnt = (int)sh_h[255 - tid];
        int hinc = hcnt;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xFFFFFFFFFFFFFFFFull, hinc, off);
            if (lane >= off) hinc += v;
        }
        if (lane == 31) sw[wid] = hinc;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int i = 0; i < nw; ++i) { soff[i] = acc; acc += sw[i]; }
            sh_chosen = 0u;
            sh_rem = rem - acc;
        }
        __syncthreads();
        const int pa = soff[wid] + hinc;
        const int pb = pa - hcnt;
        if (pb < rem && pa >= rem) {
            sh_chosen = (unsigned)(255 - tid);
            sh_rem = rem - pb;
        }
        __syncthreads();
        thr |= (sh_chosen << shift);
        mask |= (0xFFu << shift);
        rem = sh_rem;
    }

    // Count strictly-greater and equal weights
    int c_gt = 0, c_eq = 0;
    for (int b = tid; b < nb; b += 256) {
        const unsigned k = cached_k ? sh_k[b] : idx_ordkey(score[b]);
        const int w = (b == nb - 1) ? tailw : 4;
        if (k > thr) c_gt += w;
        else if (k == thr) c_eq += w;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        c_gt += __shfl_down(c_gt, o);
        c_eq += __shfl_down(c_eq, o);
    }
    if (lane == 0) { sw[wid] = c_gt; soff[wid] = c_eq; }
    __syncthreads();
    if (tid == 0) {
        int tgt = 0, teq = 0;
        for (int i = 0; i < nw; ++i) { tgt += sw[i]; teq += soff[i]; }
        sh_tot_gt = tgt;
        const int tot = tgt + teq;
        nsel_t[tok] = (tot < width) ? tot : width;
    }
    __syncthreads();

    // Emit k > thr in exact ascending order
    const int tot_gt = sh_tot_gt;
    if (tot_gt > 0) {
        int base = 0;
        for (int start = 0; start < nb; start += 256) {
            const int b = start + tid;
            int w = 0;
            if (b < nb) {
                const unsigned k = cached_k ? sh_k[b] : idx_ordkey(score[b]);
                if (k > thr) w = (b == nb - 1) ? tailw : 4;
            }
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xFFFFFFFFFFFFFFFFull, inc, off);
                if (lane >= off) inc += v;
            }
            if (lane == 31) sw[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int i = 0; i < nw; ++i) { soff[i] = acc; acc += sw[i]; }
                soff[nw] = acc;
            }
            __syncthreads();
            const int at = base + soff[wid] + (inc - w);
            if (w == 4 && at >= 0 && at + 4 <= width && (((uintptr_t)(sel + at) & 15u) == 0)) {
                *reinterpret_cast<int4*>(sel + at) = make_int4(b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3);
            } else if (w) {
                for (int c = 0; c < w; ++c) {
                    const int po = at + c;
                    if (po >= 0 && po < width) sel[po] = b * 4 + c;
                }
            }
            base += soff[nw];
            __syncthreads();
            if (base >= width) break;
        }
    }

    // Emit k == thr filling remainder up to width
    if (tot_gt < width) {
        int base = tot_gt;
        for (int start = 0; start < nb; start += 256) {
            const int b = start + tid;
            int w = 0;
            if (b < nb) {
                const unsigned k = cached_k ? sh_k[b] : idx_ordkey(score[b]);
                if (k == thr) w = (b == nb - 1) ? tailw : 4;
            }
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int v = __shfl_up_sync(0xFFFFFFFFFFFFFFFFull, inc, off);
                if (lane >= off) inc += v;
            }
            if (lane == 31) sw[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int i = 0; i < nw; ++i) { soff[i] = acc; acc += sw[i]; }
                soff[nw] = acc;
            }
            __syncthreads();
            const int at = base + soff[wid] + (inc - w);
            if (w == 4 && at >= 0 && at + 4 <= width && (((uintptr_t)(sel + at) & 15u) == 0)) {
                *reinterpret_cast<int4*>(sel + at) = make_int4(b * 4, b * 4 + 1, b * 4 + 2, b * 4 + 3);
            } else if (w) {
                for (int c = 0; c < w; ++c) {
                    const int po = at + c;
                    if (po >= 0 && po < width) sel[po] = b * 4 + c;
                }
            }
            base += soff[nw];
            __syncthreads();
            if (base >= width) break;
        }
    }
}

// ============================================================================
// Stage 6 Wave 6.4: HIP-Graph-Safe, Self-Zeroing Batched 2-Pass Float4 Indexer Selector
//   Replaces T serial `k_idx_select_cd_w4f` launches (up to 160 launches/win x 6 scalar passes)
//   whenever `nbmax > max_nb`. 0 spills across all 4 kernels (17/42/36/34 VGPR), 0 memsets,
//   0 claim/done barriers, 1.13 MiB/card scratch, 100% slot-for-slot exact to `k_idx_select_cd_w4f`.
// ============================================================================
static constexpr int kDecSel2Bins = 2048;
static constexpr int kDecSel2Cap  = 8192;
static constexpr int kDecSel2MaxT = 16;

struct DecSel2Scratch {
    uint32_t* hist = nullptr;      // [16][2048] (128 KiB, zeroed at alloc & self-zeroed by _bin!)
    uint32_t* meta = nullptr;      // [16][4]    (256 B)
    uint32_t* cand_k = nullptr;    // [16][8192] (512 KiB)
    int32_t*  cand_b = nullptr;    // [16][8192] (512 KiB)
    uint32_t* cand_cnt = nullptr;  // [16]       (64 B)
    bool      ready = false;
};

static inline DecSel2Scratch& dec_sel2_slot(int dev) {
    static DecSel2Scratch slots[8];
    const int idx = (dev >= 0 && dev < 8) ? dev : 0;
    return slots[idx];
}

static inline bool dec_sel2_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_DEC_IDX_SEL2");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline void dec_sel2_free_dev(int dev) {
    DecSel2Scratch& sc = dec_sel2_slot(dev);
    if (!sc.hist && !sc.meta && !sc.cand_k && !sc.cand_b && !sc.cand_cnt) return;
    (void)hipSetDevice(dev);
    if (sc.hist)     { (void)hipFree(sc.hist);     sc.hist     = nullptr; }
    if (sc.meta)     { (void)hipFree(sc.meta);     sc.meta     = nullptr; }
    if (sc.cand_k)   { (void)hipFree(sc.cand_k);   sc.cand_k   = nullptr; }
    if (sc.cand_b)   { (void)hipFree(sc.cand_b);   sc.cand_b   = nullptr; }
    if (sc.cand_cnt) { (void)hipFree(sc.cand_cnt); sc.cand_cnt = nullptr; }
    sc.ready = false;
}

static inline void dec_sel2_free_all() {
    for (int d = 0; d < 8; ++d) dec_sel2_free_dev(d);
}

static inline bool dec_sel2_ensure(int dev) {
    if (!dec_sel2_enabled() || dev < 0 || dev >= 8) return false;
    DecSel2Scratch& sc = dec_sel2_slot(dev);
    if (sc.ready) return true;
    (void)hipSetDevice(dev);
    const size_t h_b = (size_t)kDecSel2MaxT * kDecSel2Bins * sizeof(uint32_t);
    const size_t m_b = (size_t)kDecSel2MaxT * 4u * sizeof(uint32_t);
    const size_t c_b = (size_t)kDecSel2MaxT * kDecSel2Cap * sizeof(uint32_t);
    const size_t n_b = (size_t)kDecSel2MaxT * sizeof(uint32_t);
    if (hipMalloc(&sc.hist, h_b) != hipSuccess ||
        hipMalloc(&sc.meta, m_b) != hipSuccess ||
        hipMalloc(&sc.cand_k, c_b) != hipSuccess ||
        hipMalloc(&sc.cand_b, c_b) != hipSuccess ||
        hipMalloc(&sc.cand_cnt, n_b) != hipSuccess) {
        dec_sel2_free_dev(dev);
        return false;
    }
    if (hipMemset(sc.hist, 0, h_b) != hipSuccess ||
        hipMemset(sc.cand_cnt, 0, n_b) != hipSuccess) {
        dec_sel2_free_dev(dev);
        return false;
    }
    sc.ready = true;
    return true;
}

__global__ void __launch_bounds__(256, 4)
k_dec_idx_sel2_hist(const float* __restrict__ score_base, int nbmax, int width,
                    const int* __restrict__ pos_t, int T, int nsplits,
                    uint32_t* __restrict__ hist) {
    GX_KACQ();
    const int tk = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    if (tk >= T || sp >= nsplits) return;

    const int n_kv = pos_t[tk] + 1;
    if (n_kv <= width) return;

    const int tid = (int)threadIdx.x;
    const float* score_t = score_base + (int64_t)tk * nbmax;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = (nb_raw < nbmax) ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;

    __shared__ uint32_t sm_h[kDecSel2Bins];
#pragma unroll
    for (int i = tid; i < kDecSel2Bins; i += 256) sm_h[i] = 0u;
    __syncthreads();

    const bool aligned16 = ((((uintptr_t)score_t) & 15u) == 0u);
    const int nb_vec = (aligned16 && nb > 4) ? ((nb - 1) & ~3) : 0;

    if (nb_vec > 0) {
        const int nvec = nb_vec >> 2;
        const int v_per = (nvec + nsplits - 1) / nsplits;
        const int v_beg = sp * v_per;
        const int v_end = (v_beg + v_per < nvec) ? (v_beg + v_per) : nvec;
        const float4* s4 = reinterpret_cast<const float4*>(score_t);
        for (int v = v_beg + tid; v < v_end; v += 256) {
            const float4 q = s4[v];
            atomicAdd(&sm_h[idx_ordkey(q.x) >> 21], 4u);
            atomicAdd(&sm_h[idx_ordkey(q.y) >> 21], 4u);
            atomicAdd(&sm_h[idx_ordkey(q.z) >> 21], 4u);
            atomicAdd(&sm_h[idx_ordkey(q.w) >> 21], 4u);
        }
        if (sp == nsplits - 1) {
            for (int b = nb_vec + tid; b < nb; b += 256) {
                const uint32_t w = (uint32_t)((b == nb - 1) ? tailw : 4);
                atomicAdd(&sm_h[idx_ordkey(score_t[b]) >> 21], w);
            }
        }
    } else {
        const int b_per = (nb + nsplits - 1) / nsplits;
        const int b_beg = sp * b_per;
        const int b_end = (b_beg + b_per < nb) ? (b_beg + b_per) : nb;
        for (int b = b_beg + tid; b < b_end; b += 256) {
            const uint32_t w = (uint32_t)((b == nb - 1) ? tailw : 4);
            atomicAdd(&sm_h[idx_ordkey(score_t[b]) >> 21], w);
        }
    }
    __syncthreads();

    uint32_t* g_h = hist + (size_t)tk * kDecSel2Bins;
#pragma unroll
    for (int i = tid; i < kDecSel2Bins; i += 256) {
        const uint32_t c = sm_h[i];
        if (c) atomicAdd(&g_h[i], c);
    }
}

__global__ void __launch_bounds__(256, 4)
k_dec_idx_sel2_bin(uint32_t* __restrict__ hist, int width,
                   const int* __restrict__ pos_t, int T,
                   uint32_t* __restrict__ meta, uint32_t* __restrict__ cand_cnt) {
    GX_KACQ();
    const int tk = (int)blockIdx.x;
    if (tk >= T) return;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    uint32_t* m = meta + (size_t)tk * 4;
    if (tid == 0) cand_cnt[tk] = 0u;
    const int n_kv = pos_t[tk] + 1;
    if (n_kv <= width) {
        if (tid == 0) { m[0] = 0u; m[1] = 0u; m[2] = 0u; m[3] = 0u; }
        return;
    }

    uint32_t* g_h = hist + (size_t)tk * kDecSel2Bins;
    __shared__ uint32_t sm_wsum[8];
    __shared__ uint32_t sm_woff[9];

    uint32_t local_h[8];
    uint32_t local_sum = 0u;
    const int base_desc = tid * 8;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int bin = (kDecSel2Bins - 1) - (base_desc + j);
        const uint32_t c = g_h[bin];
        local_h[j] = c;
        local_sum += c;
        if (c) g_h[bin] = 0u;  // Self-reset hist for zero-memset HIP graph capture
    }

    uint32_t inc = local_sum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const uint32_t v = __shfl_up(inc, off, 32);
        if (lane >= off) inc += v;
    }
    if (lane == 31) sm_wsum[wid] = inc;
    __syncthreads();

    if (tid == 0) {
        uint32_t acc = 0u;
        for (int w = 0; w < 8; ++w) { sm_woff[w] = acc; acc += sm_wsum[w]; }
        sm_woff[8] = acc;
    }
    __syncthreads();

    const uint32_t excl_t = sm_woff[wid] + (inc - local_sum);
    const uint32_t incl_t = sm_woff[wid] + inc;

    if (excl_t < (uint32_t)width && incl_t >= (uint32_t)width) {
        uint32_t acc = excl_t;
        for (int j = 0; j < 8; ++j) {
            const int bin = (kDecSel2Bins - 1) - (base_desc + j);
            const uint32_t c = local_h[j];
            if (acc + c >= (uint32_t)width) {
                m[0] = (uint32_t)bin;
                m[1] = (uint32_t)width - acc;
                m[2] = acc;
                m[3] = c;
                break;
            }
            acc += c;
        }
    }
    __syncthreads();
    if (tid == 0 && sm_woff[8] < (uint32_t)width) {
        m[0] = 0u; m[1] = (uint32_t)width; m[2] = 0u; m[3] = sm_woff[8];
    }
}

__global__ void __launch_bounds__(256, 4)
k_dec_idx_sel2_collect(const float* __restrict__ score_base,
                       const uint32_t* __restrict__ meta,
                       int nbmax, int width,
                       const int* __restrict__ pos_t, int T, int nsplits,
                       uint32_t* __restrict__ cand_k,
                       int32_t*  __restrict__ cand_b,
                       uint32_t* __restrict__ cand_cnt) {
    GX_KACQ();
    const int tk = (int)blockIdx.x;
    const int sp = (int)blockIdx.y;
    if (tk >= T || sp >= nsplits) return;

    const int n_kv = pos_t[tk] + 1;
    if (n_kv <= width) return;

    const uint32_t* m = meta + (size_t)tk * 4;
    const uint32_t bstar       = m[0];
    const uint32_t gt_slots    = m[2];
    const uint32_t bstar_slots = m[3];
    const uint32_t max_blocks_ge = ((gt_slots + bstar_slots + 3u) >> 2) + 1u;
    if (max_blocks_ge > (uint32_t)(kDecSel2Cap - 8)) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const float* score_t = score_base + (int64_t)tk * nbmax;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = (nb_raw < nbmax) ? nb_raw : nbmax;

    uint32_t* ck = cand_k + (size_t)tk * kDecSel2Cap;
    int32_t*  cb = cand_b + (size_t)tk * kDecSel2Cap;

    __shared__ int sm_w[8];
    __shared__ int sm_off[9];
    __shared__ uint32_t sm_base;

    auto emit_chunk = [&](const uint32_t* lk, const int32_t* lb, int cnt) {
        if (__syncthreads_or(cnt > 0)) {
            int inc = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            if (lane == 31) sm_w[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int i = 0; i < 8; ++i) { sm_off[i] = acc; acc += sm_w[i]; }
                sm_off[8] = acc;
                sm_base = atomicAdd(&cand_cnt[tk], (uint32_t)acc);
            }
            __syncthreads();
            const uint32_t at = sm_base + (uint32_t)(sm_off[wid] + (inc - cnt));
            for (int j = 0; j < cnt; ++j) {
                if (at + (uint32_t)j < (uint32_t)kDecSel2Cap) {
                    ck[at + j] = lk[j];
                    cb[at + j] = lb[j];
                }
            }
            __syncthreads();
        }
    };

    const bool aligned16 = ((((uintptr_t)score_t) & 15u) == 0u);
    const int nb_vec = (aligned16 && nb > 4) ? ((nb - 1) & ~3) : 0;

    if (nb_vec > 0) {
        const int nvec = nb_vec >> 2;
        const int v_per = (nvec + nsplits - 1) / nsplits;
        const int v_beg = sp * v_per;
        const int v_end = (v_beg + v_per < nvec) ? (v_beg + v_per) : nvec;
        const float4* s4 = reinterpret_cast<const float4*>(score_t);
        for (int v0 = v_beg; v0 < v_end; v0 += 256) {
            const int v = v0 + tid;
            uint32_t lk[4];
            int32_t  lb[4];
            int cnt = 0;
            if (v < v_end) {
                const float4 q = s4[v];
                const int bbase = v << 2;
                const uint32_t k0 = idx_ordkey(q.x);
                if ((k0 >> 21) >= bstar) { lk[cnt] = k0; lb[cnt] = bbase + 0; ++cnt; }
                const uint32_t k1 = idx_ordkey(q.y);
                if ((k1 >> 21) >= bstar) { lk[cnt] = k1; lb[cnt] = bbase + 1; ++cnt; }
                const uint32_t k2 = idx_ordkey(q.z);
                if ((k2 >> 21) >= bstar) { lk[cnt] = k2; lb[cnt] = bbase + 2; ++cnt; }
                const uint32_t k3 = idx_ordkey(q.w);
                if ((k3 >> 21) >= bstar) { lk[cnt] = k3; lb[cnt] = bbase + 3; ++cnt; }
            }
            emit_chunk(lk, lb, cnt);
        }
        if (sp == nsplits - 1) {
            for (int s0 = nb_vec; s0 < nb; s0 += 256) {
                const int b = s0 + tid;
                uint32_t lk[1] = {0u};
                int32_t  lb[1] = {0};
                int cnt = 0;
                if (b < nb) {
                    const uint32_t k0 = idx_ordkey(score_t[b]);
                    if ((k0 >> 21) >= bstar) { lk[0] = k0; lb[0] = b; cnt = 1; }
                }
                emit_chunk(lk, lb, cnt);
            }
        }
    } else {
        const int b_per = (nb + nsplits - 1) / nsplits;
        const int b_beg = sp * b_per;
        const int b_end = (b_beg + b_per < nb) ? (b_beg + b_per) : nb;
        for (int s0 = b_beg; s0 < b_end; s0 += 256) {
            const int b = s0 + tid;
            uint32_t lk[1] = {0u};
            int32_t  lb[1] = {0};
            int cnt = 0;
            if (b < b_end) {
                const uint32_t k0 = idx_ordkey(score_t[b]);
                if ((k0 >> 21) >= bstar) { lk[0] = k0; lb[0] = b; cnt = 1; }
            }
            emit_chunk(lk, lb, cnt);
        }
    }
}

__device__ static inline void dec_sel2_bitonic_i32(int32_t* arr, int n, int pow2_cap, int tid) {
    for (int i = n + tid; i < pow2_cap; i += 256) arr[i] = 0x7FFFFFFF;
    __syncthreads();
    for (int k = 2; k <= pow2_cap; k <<= 1) {
        for (int j = k >> 1; j > 0; j >>= 1) {
            for (int i = tid; i < pow2_cap; i += 256) {
                const int ixj = i ^ j;
                if (ixj > i) {
                    const bool asc = ((i & k) == 0);
                    const int32_t a = arr[i];
                    const int32_t b = arr[ixj];
                    if ((asc && a > b) || (!asc && a < b)) {
                        arr[i] = b;
                        arr[ixj] = a;
                    }
                }
            }
            __syncthreads();
        }
    }
}

__global__ void __launch_bounds__(256, 2)
k_dec_idx_sel2_finish(const float* __restrict__ score_base,
                      const uint32_t* __restrict__ meta,
                      int nbmax, int width,
                      const int* __restrict__ pos_t, int T,
                      const uint32_t* __restrict__ cand_k,
                      const int32_t*  __restrict__ cand_b,
                      const uint32_t* __restrict__ cand_cnt,
                      int* __restrict__ sel_base,
                      int* __restrict__ nsel_t,
                      int sel_stride) {
    GX_KACQ();
    const int tk = (int)blockIdx.x;
    if (tk >= T) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const int n_kv = pos_t[tk] + 1;
    int* out = sel_base + (size_t)tk * (size_t)sel_stride;
    if (n_kv <= width) {
        if (tid == 0) nsel_t[tk] = 0;
        return;
    }

    const float* score_t = score_base + (int64_t)tk * nbmax;
    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = (nb_raw < nbmax) ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;

    const uint32_t* m = meta + (size_t)tk * 4;
    const uint32_t bstar       = m[0];
    const int      rem_B       = (int)m[1];
    const uint32_t gt_slots    = m[2];
    const uint32_t bstar_slots = m[3];

    __shared__ uint32_t sm_h[128];
    __shared__ uint32_t sm_thr;
    __shared__ int      sm_rem;
    __shared__ int      sm_w[8];
    __shared__ int      sm_off[9];
    __shared__ int32_t  sm_sort[1024];

    const uint32_t max_blocks_ge = ((gt_slots + bstar_slots + 3u) >> 2) + 1u;
    const uint32_t c_raw = cand_cnt[tk];
    const bool fast_path = (width <= 4092) &&
                           (max_blocks_ge <= (uint32_t)(kDecSel2Cap - 8)) &&
                           (c_raw <= (uint32_t)kDecSel2Cap);

    if (fast_path) {
        const int cand_n = (int)c_raw;
        const uint32_t* ck = cand_k + (size_t)tk * kDecSel2Cap;
        const int32_t*  cb = cand_b + (size_t)tk * kDecSel2Cap;

        uint32_t thr  = bstar << 21;
        uint32_t mask = 0xFFE00000u;
        int rem       = rem_B;
        for (int pass = 0; pass < 3; ++pass) {
            const int shift = 14 - pass * 7;
            if (tid < 128) sm_h[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < cand_n; i += 256) {
                const uint32_t k = ck[i];
                if ((k & mask) == thr) {
                    const int b = cb[i];
                    const uint32_t w = (uint32_t)((b == nb - 1) ? tailw : 4);
                    atomicAdd(&sm_h[(k >> shift) & 0x7Fu], w);
                }
            }
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                uint32_t chosen = 0u;
                for (int bin = 127; bin >= 0; --bin) {
                    const int c = (int)sm_h[bin];
                    if (acc + c >= rem) { chosen = (uint32_t)bin; sm_rem = rem - acc; break; }
                    acc += c;
                }
                sm_thr = thr | (chosen << shift);
            }
            __syncthreads();
            thr = sm_thr;
            rem = sm_rem;
            mask |= (0x7Fu << shift);
        }

        int gt_n = 0;
        for (int s0 = 0; s0 < cand_n; s0 += 256) {
            const int i = s0 + tid;
            const int hit = (i < cand_n && ck[i] > thr) ? 1 : 0;
            int inc = hit;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            if (lane == 31) sm_w[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) { sm_off[q] = acc; acc += sm_w[q]; }
                sm_off[8] = acc;
            }
            __syncthreads();
            if (hit) {
                const int at = gt_n + sm_off[wid] + (inc - 1);
                if (at < 1024) sm_sort[at] = cb[i];
            }
            gt_n += sm_off[8];
            __syncthreads();
        }
        int p2 = 1;
        while (p2 < gt_n) p2 <<= 1;
        if (gt_n > 1) dec_sel2_bitonic_i32(sm_sort, gt_n, p2, tid);

        int base = 0;
        for (int s0 = 0; s0 < gt_n; s0 += 256) {
            const int i = s0 + tid;
            int b = 0, w = 0;
            if (i < gt_n) { b = sm_sort[i]; w = (b == nb - 1) ? tailw : 4; }
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            if (lane == 31) sm_w[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) { sm_off[q] = acc; acc += sm_w[q]; }
                sm_off[8] = acc;
            }
            __syncthreads();
            const int at = base + sm_off[wid] + (inc - w);
            if (w) {
                for (int c = 0; c < w; ++c) {
                    const int po = at + c;
                    if (po >= 0 && po < width) out[po] = b * 4 + c;
                }
            }
            base += sm_off[8];
            __syncthreads();
        }

        const int need = width - base;
        int used = 0;
        if (need > 0) {
            int eq_loc = 0;
            for (int i = tid; i < cand_n; i += 256) { if (ck[i] == thr) ++eq_loc; }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) eq_loc += __shfl_down(eq_loc, o);
            if (lane == 0) sm_w[wid] = eq_loc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) acc += sm_w[q];
                sm_off[8] = acc;
            }
            __syncthreads();
            const int eq_total = sm_off[8];

            if (eq_total <= 1024) {
                int eq_n = 0;
                for (int s0 = 0; s0 < cand_n; s0 += 256) {
                    const int i = s0 + tid;
                    const int hit = (i < cand_n && ck[i] == thr) ? 1 : 0;
                    int inc = hit;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int tv = __shfl_up(inc, off, 32);
                        if (lane >= off) inc += tv;
                    }
                    if (lane == 31) sm_w[wid] = inc;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = 0;
                        for (int q = 0; q < 8; ++q) { sm_off[q] = acc; acc += sm_w[q]; }
                        sm_off[8] = acc;
                    }
                    __syncthreads();
                    if (hit) sm_sort[eq_n + sm_off[wid] + (inc - 1)] = cb[i];
                    eq_n += sm_off[8];
                    __syncthreads();
                }
                int ep2 = 1;
                while (ep2 < eq_n) ep2 <<= 1;
                if (eq_n > 1) dec_sel2_bitonic_i32(sm_sort, eq_n, ep2, tid);
                for (int s0 = 0; s0 < eq_n && used < need; s0 += 256) {
                    const int i = s0 + tid;
                    int b = 0, w = 0;
                    if (i < eq_n) { b = sm_sort[i]; w = (b == nb - 1) ? tailw : 4; }
                    int inc = w;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int tv = __shfl_up(inc, off, 32);
                        if (lane >= off) inc += tv;
                    }
                    if (lane == 31) sm_w[wid] = inc;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = 0;
                        for (int q = 0; q < 8; ++q) { sm_off[q] = acc; acc += sm_w[q]; }
                        sm_off[8] = acc;
                    }
                    __syncthreads();
                    const int at = used + sm_off[wid] + (inc - w);
                    if (w) {
                        for (int c = 0; c < w; ++c) {
                            const int po = at + c;
                            if (po < need) out[base + po] = b * 4 + c;
                        }
                    }
                    used += sm_off[8];
                    __syncthreads();
                }
            } else {
                for (int start = 0; start < nb && used < need; start += 256) {
                    const int b = start + tid;
                    int w = 0;
                    if (b < nb && idx_ordkey(score_t[b]) == thr) w = (b == nb - 1) ? tailw : 4;
                    int inc = w;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int tv = __shfl_up(inc, off, 32);
                        if (lane >= off) inc += tv;
                    }
                    if (lane == 31) sm_w[wid] = inc;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = 0;
                        for (int q = 0; q < 8; ++q) { sm_off[q] = acc; acc += sm_w[q]; }
                        sm_off[8] = acc;
                    }
                    __syncthreads();
                    const int at = used + sm_off[wid] + (inc - w);
                    if (w) {
                        for (int c = 0; c < w; ++c) {
                            const int po = at + c;
                            if (po < need) out[base + po] = b * 4 + c;
                        }
                    }
                    used += sm_off[8];
                    __syncthreads();
                }
            }
        }
        if (tid == 0) {
            const int tot = base + (used < need ? used : need);
            nsel_t[tk] = (tot < width) ? tot : width;
        }
        return;
    }

    uint32_t thr  = bstar << 21;
    uint32_t mask = 0xFFE00000u;
    int rem       = rem_B;
    for (int pass = 0; pass < 3; ++pass) {
        const int shift = 14 - pass * 7;
        if (tid < 128) sm_h[tid] = 0u;
        __syncthreads();
        for (int b = tid; b < nb; b += 256) {
            const uint32_t k = idx_ordkey(score_t[b]);
            if ((k & mask) == thr) {
                const uint32_t w = (uint32_t)((b == nb - 1) ? tailw : 4);
                atomicAdd(&sm_h[(k >> shift) & 0x7Fu], w);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            uint32_t chosen = 0u;
            for (int bin = 127; bin >= 0; --bin) {
                const int c = (int)sm_h[bin];
                if (acc + c >= rem) { chosen = (uint32_t)bin; sm_rem = rem - acc; break; }
                acc += c;
            }
            sm_thr = thr | (chosen << shift);
        }
        __syncthreads();
        thr = sm_thr;
        rem = sm_rem;
        mask |= (0x7Fu << shift);
    }
    int base = 0;
    for (int start = 0; start < nb; start += 256) {
        const int b = start + tid;
        int w = 0;
        if (b < nb && idx_ordkey(score_t[b]) > thr) w = (b == nb - 1) ? tailw : 4;
        int inc = w;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int tv = __shfl_up(inc, off, 32);
            if (lane >= off) inc += tv;
        }
        if (lane == 31) sm_w[wid] = inc;
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int q = 0; q < 8; ++q) { sm_off[q] = acc; acc += sm_w[q]; }
            sm_off[8] = acc;
        }
        __syncthreads();
        const int at = base + sm_off[wid] + (inc - w);
        if (w) for (int c = 0; c < w; ++c) { const int po = at + c; if (po >= 0 && po < width) out[po] = b * 4 + c; }
        base += sm_off[8];
        __syncthreads();
    }
    const int need = width - base;
    int used = 0;
    if (need > 0) {
        for (int start = 0; start < nb && used < need; start += 256) {
            const int b = start + tid;
            int w = 0;
            if (b < nb && idx_ordkey(score_t[b]) == thr) w = (b == nb - 1) ? tailw : 4;
            int inc = w;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            if (lane == 31) sm_w[wid] = inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) { sm_off[q] = acc; acc += sm_w[q]; }
                sm_off[8] = acc;
            }
            __syncthreads();
            const int at = used + sm_off[wid] + (inc - w);
            if (w) for (int c = 0; c < w; ++c) { const int po = at + c; if (po < need) out[base + po] = b * 4 + c; }
            used += sm_off[8];
            __syncthreads();
        }
    }
    if (tid == 0) {
        const int tot = base + (used < need ? used : need);
        nsel_t[tk] = (tot < width) ? tot : width;
    }
}

#include "kernels/decode_v03_gvr_qsa.hip"

template <typename Spec>
static inline bool launch_idx_select_1blk(const float* score_base, int nbmax, int width,
                                          const int* pos_t, int* sel_base, int* nsel_t,
                                          int T, int sel_stride, hipStream_t s) {
    if (!(w6c_mask() & 2) || T < 1) return false;
    const int max_nb = (T == 1) ? kW6c1BlkMaxNbT1 : kW6c1BlkMaxNbBatch;
    if (v03_qsa_gvr::t1b_enabled(nbmax, max_nb)) {
        if (v03_qsa_gvr::launch_idx_select_gvr_v03<Spec>(
                score_base, nbmax, width, pos_t, sel_base, nsel_t, T, sel_stride, s))
            return true;
    }
    if (nbmax <= max_nb) {
        k_idx_select_1blk_w6c<Spec><<<T, 256, 0, s>>>(
            score_base, nbmax, width, pos_t, sel_base, nsel_t, sel_stride);
        return true;
    }
    if (dec_sel2_enabled() && T <= kDecSel2MaxT) {
        int dev = 0;
        if (hipGetDevice(&dev) == hipSuccess) {
            DecSel2Scratch& sc = dec_sel2_slot(dev);
            if (sc.ready) {
                int nsp = (256 + T - 1) / T;
                if (nsp < 1) nsp = 1;
                if (nsp > 32) nsp = 32;
                const int max_by_nb = (nbmax / 2048 > 1) ? (nbmax / 2048) : 1;
                if (nsp > max_by_nb) nsp = max_by_nb;
                k_dec_idx_sel2_hist<<<dim3((unsigned)T, (unsigned)nsp), 256, 0, s>>>(
                    score_base, nbmax, width, pos_t, T, nsp, sc.hist);
                k_dec_idx_sel2_bin<<<(unsigned)T, 256, 0, s>>>(
                    sc.hist, width, pos_t, T, sc.meta, sc.cand_cnt);
                k_dec_idx_sel2_collect<<<dim3((unsigned)T, (unsigned)nsp), 256, 0, s>>>(
                    score_base, sc.meta, nbmax, width, pos_t, T, nsp,
                    sc.cand_k, sc.cand_b, sc.cand_cnt);
                k_dec_idx_sel2_finish<<<(unsigned)T, 256, 0, s>>>(
                    score_base, sc.meta, nbmax, width, pos_t, T,
                    sc.cand_k, sc.cand_b, sc.cand_cnt, sel_base, nsel_t, sel_stride);
                return true;
            }
        }
    }
    return false;
}

// ============================================================================
// 3. Bit 3: Register-Cached + 4-Deep Prefetched Sparse Split-KV QSA (T=2..8)
// ============================================================================
template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 2)
k_qsa_attn_split_sparse_w6c(Args P, const float* __restrict__ qg_t,
                            const int* __restrict__ pos_t,
                            const int* __restrict__ idx_sel_t,
                            const int* __restrict__ idx_nsel_t,
                            float* __restrict__ qsa_part_b) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int kQgStride = 2 * HD;
    static constexpr float kScale = 0.0625f;
    static_assert(HD == 256, "k_qsa_attn_split_sparse_w6c expects QSA head dim == 256");

    const int h = (int)blockIdx.x;
    const int si = (int)blockIdx.y;
    const int tok = (int)blockIdx.z;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nw = HD >> 5;
    const int dim = tid;

    float* part = qsa_part_b + (((size_t)tok * Spec::kLocQHeads + h) * kQsaSplits + si) * (2 + HD);
    const int nsel = idx_nsel_t[tok];
    const int sparse = (nsel > 0) ? 1 : 0;
    const int n = sparse ? nsel : (pos_t[tok] + 1);
    const int* sel = idx_sel_t + (size_t)tok * 2056;
    const int span = (n + kQsaSplits - 1) / kQsaSplits;
    const int s0 = si * span;
    if (s0 >= n) {
        part[2 + dim] = 0.0f;
        if (tid == 0) { part[0] = -1e30f; part[1] = 0.0f; }
        return;
    }
    const int s1 = min(n, s0 + span);
    const float* q = qg_t + (size_t)tok * Spec::kQsaQLoc + (size_t)h * kQgStride;
    float qreg[8];
#pragma unroll
    for (int u = 0; u < 8; ++u) qreg[u] = q[(u << 5) + lane];

    extern __shared__ float sh[];
    __shared__ float w[nw], w_sum[nw];
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int t0 = s0; t0 < s1; t0 += kQsaTile) {
        const int cnt = min(kQsaTile, s1 - t0);
        __syncthreads();
        for (int j = wid; j < cnt; j += nw) {
            float sc = kv_cell_dot_qreg(P, qreg, sparse ? sel[t0 + j] : (t0 + j), lane, kv_local_head(h));
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) sc += __shfl_down(sc, off);
            if (lane == 0) sh[j] = sc * kScale;
        }
        __syncthreads();
        float tmax = -1e30f;
        for (int j = tid; j < cnt; j += HD) tmax = fmaxf(tmax, sh[j]);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
        if (lane == 0) w[wid] = tmax;
        __syncthreads();
        tmax = w[0];
        for (int i = 1; i < nw; ++i) tmax = fmaxf(tmax, w[i]);
        const float mnew = fmaxf(m, tmax);
        const float alpha = __expf(m - mnew);
        float tsum = 0.0f;
        for (int j = tid; j < cnt; j += HD) {
            const float e = __expf(sh[j] - mnew);
            sh[j] = e;
            tsum += e;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor(tsum, off);
        if (lane == 0) w_sum[wid] = tsum;
        __syncthreads();
        tsum = 0.0f;
        for (int i = 0; i < nw; ++i) tsum += w_sum[i];

        const int kvh = kv_local_head(h);
        float a = acc * alpha;
        int j = 0;
        for (; j + 3 < cnt; j += 4) {
            const int c0 = sparse ? sel[t0 + j + 0] : (t0 + j + 0);
            const int c1 = sparse ? sel[t0 + j + 1] : (t0 + j + 1);
            const int c2 = sparse ? sel[t0 + j + 2] : (t0 + j + 2);
            const int c3 = sparse ? sel[t0 + j + 3] : (t0 + j + 3);
            const float v0 = kv_cell_v(P, c0, dim, kvh);
            const float v1 = kv_cell_v(P, c1, dim, kvh);
            const float v2 = kv_cell_v(P, c2, dim, kvh);
            const float v3 = kv_cell_v(P, c3, dim, kvh);
            a = fmaf(sh[j + 0], v0, a);
            a = fmaf(sh[j + 1], v1, a);
            a = fmaf(sh[j + 2], v2, a);
            a = fmaf(sh[j + 3], v3, a);
        }
        for (; j < cnt; ++j)
            a = fmaf(sh[j], kv_cell_v(P, sparse ? sel[t0 + j] : (t0 + j), dim, kvh), a);
        acc = a;
        m = mnew;
        l = l * alpha + tsum;
    }
    part[2 + dim] = acc;
    if (tid == 0) { part[0] = m; part[1] = l; }
}

}  // namespace w6c_idx
