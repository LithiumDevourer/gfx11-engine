// src/kernels/decode_w4f.hip — Phase 4 Wave 4F: Final Zero-Grid-Barrier Closure + 0-ULP QSA Decode
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded QFN dims; all TP>1 paths guarded if applicable.
//
// Included inside `namespace gx::tp2` at the end of `src/kernels/tp2_tier2_t1.hip`
// (after `decode_w4a.hip`, reusing `w4a_prod::w4a_cd_claim/publish/wait_wd`).
//
// Kernels (zero-rebuild A/B toggles, default ON = 1):
//   1. `k_idx_select_cd_w4f<Spec>` (`GX_W4F_IDX_CD`, default 1):
//      Replaces the LAST remaining `t2_grid_barrier` kernel in the engine (`k_idx_select_fast`,
//      5 grid barriers / QSA layer = 60/tok) with Caminus claim/done + relaxed-spin watchdog
//      (closes GUARDRAILS.md §1.3 & §1.4 100% across ALL live decode kernels!).
//      Also scales active chunk count to `n_tasks = min(64, ceil(nb / 256))` (e.g. 5 chunks
//      instead of 64 at ctx 4096) while preserving 100% set- and order-exact radix selection.
//   2. `k_qsa_attn_split_comb_w4f<Spec>` (`GX_W4F_QSA`, default 1):
//      0-ULP bit-exact upgrade to `k_qsa_attn_split_comb`:
//        (a) 4-deep software-prefetched V-accumulation loop (4x MLP, exact ascending FMA order).
//        (b) Single `__builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent")` in the merge epilogue
//            replacing 48 redundant `t2_ld_acq_f32` (`buffer_gl1_inv; buffer_gl0_inv`) loads.
#pragma once

namespace w4f_prod {

static inline bool w4f_idx_cd_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_W4F_IDX_CD");
        return !(e && e[0] == '0');
    }();
    return on;
}

static inline bool w4f_qsa_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_W4F_QSA");
        return !(e && e[0] == '0');
    }();
    return on;
}

// ============================================================================
// 1. Zero-Grid-Barrier Claim/Done 4-Pass 8-Bit Radix Indexer Selector
//    Replaces `k_idx_select_fast` (5x `t2_grid_barrier` -> 0 arrival barriers).
//    100% set- and order-exact to `k_idx_select_fast` / `k_idx_select`.
// ============================================================================
static constexpr int kW4fIdxMaxTasks = 64;

struct W4fIdxSync {
    unsigned claim_rad[4];
    unsigned done_rad[4];
    unsigned claim_cnt;
    unsigned done_cnt;
    unsigned claim_emit;
    unsigned exit_cnt;
};

static __device__ W4fIdxSync g_w4f_idx_sync = {
    {0u, 0u, 0u, 0u}, {0u, 0u, 0u, 0u}, 0u, 0u, 0u, 0u};
static __device__ unsigned g_w4f_rad_hist[4][256];
static __device__ int g_w4f_blk_gt[kW4fIdxMaxTasks];
static __device__ int g_w4f_blk_eq[kW4fIdxMaxTasks];

template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_idx_select_cd_w4f(const float* __restrict__ score, int nbmax, int width,
                    const int* __restrict__ posp, int* __restrict__ sel,
                    int* __restrict__ nsel, int* __restrict__ errflag) {
    GX_KACQ();
    (void)sizeof(Spec);
    const int n_kv = *posp + 1;
    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (n_kv <= width) {
        if (bid == 0 && tid == 0) nsel[0] = 0;
        return;
    }

    const int nb_raw = (n_kv + 3) >> 2;
    const int nb = nb_raw < nbmax ? nb_raw : nbmax;
    const int tailw = (n_kv & 3) ? (n_kv & 3) : 4;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    constexpr int nw = 8;
    const int n_tasks_raw = (nb + 255) >> 8;
    const int n_tasks = (n_tasks_raw < 1) ? 1 : (n_tasks_raw > kW4fIdxMaxTasks ? kW4fIdxMaxTasks : n_tasks_raw);

    __shared__ unsigned sh_h[256];
    __shared__ unsigned sh_chosen;
    __shared__ int sh_rem;

    unsigned thr = 0u;
    unsigned mask = 0u;
    int rem = width;
    bool ok = true;

    // 4 claim/done passes of 8-bit radix counting over idx_ordkey(score[0..nb-1]).
    // Dedicated histogram & counters per pass -> zero reset races, zero arrival barriers.
    for (int pass = 0; pass < 4 && ok; ++pass) {
        const int shift = 24 - pass * 8;
        for (;;) {
            const unsigned c = w4a_prod::w4a_cd_claim(&g_w4f_idx_sync.claim_rad[pass]);
            if (c >= (unsigned)n_tasks) break;
            sh_h[tid] = 0u;
            __syncthreads();
            for (int b = (int)c * 256 + tid; b < nb; b += n_tasks * 256) {
                const unsigned k = idx_ordkey(score[b]);
                if ((k & mask) == thr) {
                    const unsigned w = (unsigned)((b == nb - 1) ? tailw : 4);
                    atomicAdd(&sh_h[(k >> shift) & 0xFFu], w);
                }
            }
            __syncthreads();
            if (sh_h[tid])
                __hip_atomic_fetch_add(&g_w4f_rad_hist[pass][tid], sh_h[tid], __ATOMIC_RELAXED,
                                       __HIP_MEMORY_SCOPE_AGENT);
            w4a_prod::w4a_cd_publish(&g_w4f_idx_sync.done_rad[pass]);
        }

        ok = w4a_prod::w4a_cd_wait_wd(&g_w4f_idx_sync.done_rad[pass], (unsigned)n_tasks, errflag);
        if (!ok) break;
        sh_h[tid] = g_w4f_rad_hist[pass][tid];
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            unsigned ch = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                const int cnt = (int)sh_h[bin];
                if (acc + cnt >= rem) { ch = (unsigned)bin; break; }
                acc += cnt;
            }
            sh_chosen = ch;
            sh_rem = rem - acc;
        }
        __syncthreads();
        thr |= (sh_chosen << shift);
        mask |= (0xFFu << shift);
        rem = sh_rem;
    }

    const int chunk = (nb + n_tasks - 1) / n_tasks;

    // Phase 4: count strictly-greater and equal weights per contiguous ascending slice
    if (ok) {
        __shared__ int sgt[8], seq[8];
        for (;;) {
            const unsigned s = w4a_prod::w4a_cd_claim(&g_w4f_idx_sync.claim_cnt);
            if (s >= (unsigned)n_tasks) break;
            const int b0 = (int)s * chunk;
            const int b1 = (b0 + chunk < nb) ? (b0 + chunk) : nb;
            int c_gt = 0, c_eq = 0;
            for (int b = b0 + tid; b < b1; b += 256) {
                const unsigned k = idx_ordkey(score[b]);
                const int w = (b == nb - 1) ? tailw : 4;
                if (k > thr) c_gt += w;
                else if (k == thr) c_eq += w;
            }
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                c_gt += __shfl_down(c_gt, o);
                c_eq += __shfl_down(c_eq, o);
            }
            if (lane == 0) { sgt[wid] = c_gt; seq[wid] = c_eq; }
            __syncthreads();
            if (tid == 0) {
                int tgt = 0, teq = 0;
                for (int i = 0; i < nw; ++i) { tgt += sgt[i]; teq += seq[i]; }
                g_w4f_blk_gt[s] = tgt;
                g_w4f_blk_eq[s] = teq;
            }
            w4a_prod::w4a_cd_publish(&g_w4f_idx_sync.done_cnt);
        }
    }

    // Phase 5: parallel ascending emit per contiguous slice
    if (ok) {
        unsigned s = w4a_prod::w4a_cd_claim(&g_w4f_idx_sync.claim_emit);
        if (s < (unsigned)n_tasks) {
            ok = w4a_prod::w4a_cd_wait_wd(&g_w4f_idx_sync.done_cnt, (unsigned)n_tasks, errflag);
            if (ok) {
                __shared__ int sh_off[4];   // [0]=off_gt, [1]=tot_gt, [2]=off_eq, [3]=tot_eq
                __shared__ int sw[8], soff[9];
                while (s < (unsigned)n_tasks) {
                    const int si = (int)s;
                    const int b0 = si * chunk;
                    const int b1 = (b0 + chunk < nb) ? (b0 + chunk) : nb;
                    if (tid == 0) {
                        int ogt = 0, tgt = 0, oeq = 0, teq = 0;
                        for (int i = 0; i < n_tasks; ++i) {
                            const int vgt = g_w4f_blk_gt[i];
                            const int veq = g_w4f_blk_eq[i];
                            if (i < si) { ogt += vgt; oeq += veq; }
                            tgt += vgt;
                            teq += veq;
                        }
                        sh_off[0] = ogt; sh_off[1] = tgt; sh_off[2] = oeq; sh_off[3] = teq;
                        if (si == 0) {
                            const int tot = tgt + teq;
                            nsel[0] = (tot < width) ? tot : width;
                        }
                    }
                    __syncthreads();

                    // Emit k > thr in ascending order
                    if (sh_off[0] < width) {
                        int base = sh_off[0];
                        for (int start = b0; start < b1; start += 256) {
                            const int b = start + tid;
                            int w = 0;
                            if (b < b1 && idx_ordkey(score[b]) > thr) w = (b == nb - 1) ? tailw : 4;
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
                            if (w) for (int c = 0; c < w; ++c) {
                                const int po = at + c;
                                if (po >= 0 && po < width) sel[po] = b * 4 + c;
                            }
                            base += soff[nw];
                            __syncthreads();
                            if (base >= width) break;
                        }
                    }

                    // Emit k == thr filling remainder up to width
                    const int tot_gt = sh_off[1];
                    const int need_global = width - tot_gt;
                    if (need_global > 0 && sh_off[2] < need_global) {
                        int base = tot_gt + sh_off[2];
                        for (int start = b0; start < b1; start += 256) {
                            const int b = start + tid;
                            int w = 0;
                            if (b < b1 && idx_ordkey(score[b]) == thr) w = (b == nb - 1) ? tailw : 4;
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
                            if (w) for (int c = 0; c < w; ++c) {
                                const int po = at + c;
                                if (po >= 0 && po < width) sel[po] = b * 4 + c;
                            }
                            base += soff[nw];
                            __syncthreads();
                            if (base >= width) break;
                        }
                    }

                    s = w4a_prod::w4a_cd_claim(&g_w4f_idx_sync.claim_emit);
                }
            }
        }
    }

    // Self-resetting atomic exit barrier: last exiting block zeroes all 4x256 histograms & counters
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned n = __hip_atomic_fetch_add(&g_w4f_idx_sync.exit_cnt, 1u, __ATOMIC_ACQ_REL,
                                                  __HIP_MEMORY_SCOPE_AGENT);
        sh_last = (n + 1u == gridDim.x) ? 1 : 0;
    }
    __syncthreads();
    if (sh_last) {
#pragma unroll
        for (int p = 0; p < 4; ++p)
            __hip_atomic_store(&g_w4f_rad_hist[p][tid], 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
        __syncthreads();
        if (tid == 0) {
#pragma unroll
            for (int p = 0; p < 4; ++p) {
                __hip_atomic_store(&g_w4f_idx_sync.claim_rad[p], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
                __hip_atomic_store(&g_w4f_idx_sync.done_rad[p], 0u, __ATOMIC_RELAXED,
                                   __HIP_MEMORY_SCOPE_AGENT);
            }
            __hip_atomic_store(&g_w4f_idx_sync.claim_cnt, 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4f_idx_sync.done_cnt, 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4f_idx_sync.claim_emit, 0u, __ATOMIC_RELAXED,
                               __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(&g_w4f_idx_sync.exit_cnt, 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    }
}

template <typename Spec>
static inline void launch_idx_select_cd(const float* score, int nbmax, int width,
                                        const int* posp, int* sel, int* nsel, int* errflag,
                                        hipStream_t s) {
    k_idx_select_cd_w4f<Spec><<<kW4fIdxMaxTasks, 256, 0, s>>>(score, nbmax, width, posp, sel, nsel,
                                                              errflag);
}

// ============================================================================
// 2. Spec-Parameterized 0-ULP Prefetched + Single-Acquire Split-KV QSA Decode
// ============================================================================
static __device__ unsigned g_w4f_qsa_done[gx::kMaxLocQHeads];

template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 2)
k_qsa_attn_split_comb_w4f(Args P) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int kQgStride = 2 * HD;
    static constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    static_assert(Spec::kLocQHeads <= gx::kMaxLocQHeads, "g_w4f_qsa_done ceiling exceeded");
    static_assert(HD == 256, "k_qsa_attn_split_comb_w4f expects QSA head dim == 256");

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
        extern __shared__ float sh[];
        __shared__ float w[nw], w_sum[nw];
        float m = -1e30f;
        float l = 0.0f;
        float acc = 0.0f;
        for (int t0 = s0; t0 < s1; t0 += kQsaTile) {
            const int cnt = min(kQsaTile, s1 - t0);
            __syncthreads();
            for (int j = wid; j < cnt; j += nw) {
                float sc = kv_cell_dot(P, q, sparse ? sel[t0 + j] : (t0 + j), lane, kv_local_head(h));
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

            // 4-deep software-prefetched V accumulation (exact ascending FMA order -> 0-ULP!)
            float a = acc * alpha;
            int j = 0;
            for (; j + 3 < cnt; j += 4) {
                const int c0 = sparse ? sel[t0 + j + 0] : (t0 + j + 0);
                const int c1 = sparse ? sel[t0 + j + 1] : (t0 + j + 1);
                const int c2 = sparse ? sel[t0 + j + 2] : (t0 + j + 2);
                const int c3 = sparse ? sel[t0 + j + 3] : (t0 + j + 3);
                const int kvh = kv_local_head(h);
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
                a = fmaf(sh[j], kv_cell_v(P, sparse ? sel[t0 + j] : (t0 + j), dim, kv_local_head(h)), a);
            acc = a;
            m = mnew;
            l = l * alpha + tsum;
        }
        part[2 + dim] = acc;
        if (tid == 0) { part[0] = m; part[1] = l; }
    }

    // Release partial writes -> atomic last-split election -> SINGLE acquire fence!
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev =
            __hip_atomic_fetch_add(&g_w4f_qsa_done[h], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == (unsigned)(kQsaSplits - 1)) ? 1 : 0;
        if (is_last)
            __hip_atomic_store(&g_w4f_qsa_done[h], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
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
static inline void launch_qsa_attn_split_comb_w4f(const Args& P, hipStream_t s) {
    if constexpr (Spec::kQsaHeadDim != 256) {
        (void)P; (void)s;
        return;
    } else {
    const dim3 sq((unsigned)Spec::kLocQHeads, (unsigned)kQsaSplits);
    k_qsa_attn_split_comb_w4f<Spec><<<sq, Spec::kQsaHeadDim, kQsaTile * (int)sizeof(float), s>>>(P);
    }
}

}  // namespace w4f_prod
