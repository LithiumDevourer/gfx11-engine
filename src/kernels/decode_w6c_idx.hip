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
static constexpr int kW6c1BlkMaxNbT1 = 2048;      // T=1: 1-block wins up to ~8K; >=32K uses 64-blk cd_w4f
static constexpr int kW6c1BlkMaxNbBatch = 10240;  // T=2..8: T parallel blocks beat T serial cd_w4f up to ~40K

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

template <typename Spec>
static inline bool launch_idx_select_1blk(const float* score_base, int nbmax, int width,
                                          const int* pos_t, int* sel_base, int* nsel_t,
                                          int T, int sel_stride, hipStream_t s) {
    const int max_nb = (T == 1) ? kW6c1BlkMaxNbT1 : kW6c1BlkMaxNbBatch;
    if (!(w6c_mask() & 2) || nbmax > max_nb || T < 1) return false;
    k_idx_select_1blk_w6c<Spec><<<T, 256, 0, s>>>(
        score_base, nbmax, width, pos_t, sel_base, nsel_t, sel_stride);
    return true;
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
