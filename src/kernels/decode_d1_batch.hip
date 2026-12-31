// src/kernels/decode_d1_batch.hip — Roadmap v3 Wave D1: Batched Verify Overhaul
//
// Standing Rule #6 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded QFN dimension literals; all TP>1 paths guarded
// with `if constexpr (Spec::kTP > 1)`.
//
// Included inside `namespace gx::tp2` in `src/kernels/tp2_batch.hip` right after
// `decode_w4j_batch.hip`.
//
// Every optimization is 100% 0-ULP greedy bit-exact (`cos 1.00000000`) and gated by
// `GX_D1_MASK` (default 63 = 0x3F) for zero-rebuild per-bit attribution:
//   bit 0 (1):  Parallel TB-warp router tail + O(1) LDS unique-expert dedup
//               (`k_router_tail_uniq_d1<Spec, TB>` — replaces serial 1-block 50-barrier tail)
//   bit 1 (2):  Bank-conflict-free, zero-barrier batched `hc_up`
//               (`k_hc_up_d1<Spec, BITS, TB>` — 36-float padded LDS + ascending `__shfl` sum)
//   bit 2 (4):  Compile-time-DM16 fused QSA `qg + k + v` / `k + v` (`63-68 VGPRs`, 0 spills)
//               (`k_qsa_qkv_fused_dm_b<Spec, DM16, TB, ALL_QKV>`)
//   bit 3 (8):  4-group producer-epilogue batched AR + `hc_write`
//               (`k_gemv_out_ar_b<Spec, DM16, TB>` for Phase 0 aout8/ssmout8,
//                `k_gemv_comb_ar_b<Spec, DM16, TB>` for Phase 1 shd8 when !cpu_moe_on)
//   bit 4 (16): Batched PLE (`L == Spec::kPleLayer`: 45 launches + T D2D -> 5 launches + 0 D2D)
//   bit 5 (32): Batched `--qsa-indexer 1` + single-launch sparse split-KV QSA attention
//               (1x idxq8/idxk8/idx_pool read, 0 D2D copies, `dim3(kLocQHeads, kQsaSplits, T)`)
#pragma once
#define GX_DECODE_D1_BATCH_INCLUDED 1

namespace d1_batch {

static inline int d1_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_D1_MASK");
        return e ? std::atoi(e) : 63;
    }();
    return v;
}

static inline int d1_hc_grid() {
    static const int env_g = []() {
        if (const char* e = std::getenv("GX_D1_HC_GRID")) return std::atoi(e);
        return -1;
    }();
    if (env_g >= 0) return env_g;
    return gx::rdna3_cu_count() * 4;  // 4 WGs/CU (384 on 96-CU gfx1100; 0 = full kGroups grid)
}

// ============================================================================
// Bit 0: Parallel TB-Warp Router Tail + O(1) LDS Unique-Expert Dedup
// ============================================================================
// Replaces the serial 1-block `k_router_tail_uniq_b` (~50 cross-warp barriers + O(u^2)
// global dedup) with TB parallel warps (1 warp/token, 0 intra-token barriers, register-only
// 1-warp top-K) + 1 single block barrier + O(1) LDS `sh_map[kLocExp]` dedup.
// 0-ULP bit-identical on shg[t], ids[t], rw[t], local_e[t], lw[t], nl[t], uniq_li, umask, uslot.
template <typename Spec, int TB>
__global__ void k_router_tail_uniq_d1(
    const float* __restrict__ mixed_t, const float* __restrict__ rlogits_t,
    float* __restrict__ shg, int* __restrict__ ids_t, float* __restrict__ rw_t,
    int* __restrict__ local_e_t, float* __restrict__ lw_t, int* __restrict__ nl_t,
    const uint16_t* __restrict__ gi, int rank, int* __restrict__ uniq_li,
    int* __restrict__ uslot, unsigned* __restrict__ umask, int* __restrict__ ucount,
    const uint16_t* __restrict__ ex_map) {
    GX_KACQ();
    static constexpr int kE = Spec::kNExperts;
    static constexpr int kK = Spec::kTopK;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kLocE = Spec::kLocExp;
    static constexpr int kPerLane = kE / 32;
    static_assert((kE % 32) == 0 && kPerLane <= 16, "k_router_tail_uniq_d1 expects kNExperts % 32 == 0");
    static_assert((kEmbd % 256) == 0, "k_router_tail_uniq_d1 expects kEmbd % 256 == 0");
    static_assert(TB >= 2 && TB <= kMaxT, "k_router_tail_uniq_d1 TB out of range");

    const int tid = (int)threadIdx.x;
    const int t = tid >> 5;
    const int lane = tid & 31;

    __shared__ int sh_nl[TB];
    __shared__ int sh_le[TB][kK];
    __shared__ int sh_map[kLocE > 0 ? kLocE : 1];

    for (int i = tid; i < kLocE; i += TB * 32) sh_map[i] = -1;

    // 1. Exact 0-ULP shared-expert gate scalar `shg[t]` (matches 8-warp block_red order)
    {
        const float* mixed = mixed_t + (size_t)t * kEmbd;
        float p[8];
#pragma unroll
        for (int w = 0; w < 8; ++w) p[w] = 0.0f;
        for (int blk = 0; blk < kEmbd; blk += 256) {
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int i = blk + w * 32 + lane;
                p[w] = fmaf(bf2f(gi[i]), mixed[i], p[w]);
            }
        }
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            const float vr = warp_red(p[w]);
            if (lane == 0) s += vr;
        }
        if (lane == 0) shg[t] = sigm_f(s);
    }

    // 2. Register-only 1-warp Top-K selection per token (all TB tokens in parallel, 0 barriers)
    {
        const float* rl = rlogits_t + (size_t)t * kE;
        float lv[kPerLane];
#pragma unroll
        for (int m = 0; m < kPerLane; ++m) lv[m] = rl[m * 32 + lane];

        int ids_r[kK];
        float pw[kK];
        const float kNegInf = -3.402823466e+38f;
#pragma unroll
        for (int k = 0; k < kK; ++k) {
            float bv = kNegInf;
            int bi = 0;
#pragma unroll
            for (int m = 0; m < kPerLane; ++m) {
                const int idx = m * 32 + lane;
                const float v = lv[m];
                if (v > bv || (v == bv && idx < bi)) { bv = v; bi = idx; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bv, s);
                const int oi = __shfl_xor_sync(0xFFFFFFFFFFFFFFFFull, bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) { ids_r[k] = bi; pw[k] = bv; }
#pragma unroll
            for (int m = 0; m < kPerLane; ++m) {
                if (m * 32 + lane == bi) lv[m] = kNegInf;
            }
        }
        if (lane == 0) {
            int* ids = ids_t + (size_t)t * kK;
            float* rw = rw_t + (size_t)t * kK;
            int* local_e = local_e_t + (size_t)t * kK;
            float* lw = lw_t + (size_t)t * kK;
            const float mx = pw[0];
            float w[kK];
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < kK; ++k) { w[k] = expf(pw[k] - mx); s += w[k]; }
            const float den = s > (1.0f / 16384.0f) ? s : (1.0f / 16384.0f);
            int nl = 0;
#pragma unroll
            for (int k = 0; k < kK; ++k) {
                const float ww = w[k] / den;
                ids[k] = ids_r[k];
                rw[k] = ww;
                const int m = ex_map ? (int)ex_map[ids_r[k]] : ids_r[k];
                if constexpr (Spec::kTP > 1) {
                    if ((m & 1) == rank) {
                        local_e[nl] = m;
                        lw[nl] = ww;
                        sh_le[t][nl] = m >> 1;
                        ++nl;
                    }
                } else {
                    local_e[nl] = m;
                    lw[nl] = ww;
                    sh_le[t][nl] = m;
                    ++nl;
                }
            }
            nl_t[t] = nl;
            sh_nl[t] = nl;
        }
    }

    __syncthreads();

    // 3. Exact-order O(1) LDS dedup across tokens 0..TB-1
    if (tid == 0) {
        int u = 0;
        for (int tt = 0; tt < TB; ++tt) {
            const int n = sh_nl[tt];
            for (int j = 0; j < n; ++j) {
                const int li = sh_le[tt][j];
                int f = sh_map[li];
                if (f < 0) {
                    f = u++;
                    sh_map[li] = f;
                    uniq_li[f] = li;
                    umask[f] = 0u;
                }
                umask[f] |= (1u << tt);
                uslot[f * TB + tt] = j;
            }
        }
        *ucount = u;
    }
}

template <typename Spec>
static inline bool launch_router_tail_uniq_d1(int T, const LayerAddr& A, const BatchSpace& S,
                                              int rank, hipStream_t s) {
    if (!(d1_mask() & 1)) return false;
    if (T < 2 || T > kMaxT) return false;
#define GX_D1_RTR_CASE(N)                                                                        \
    case N:                                                                                      \
        if constexpr (kMaxT >= (N)) {                                                            \
            k_router_tail_uniq_d1<Spec, N><<<1, N * 32, 0, s>>>(                                 \
                S.mixed, S.rlogits, S.shg, S.ids, S.rw, S.local_e, S.lw, S.nl,                   \
                (const uint16_t*)A.sh_inp, rank, S.uniq_li, S.uslot, S.umask, S.ucount, A.ex_map);\
            return true;                                                                         \
        }                                                                                        \
        return false
    switch (T) {
        GX_D1_RTR_CASE(2);
        GX_D1_RTR_CASE(3);
        GX_D1_RTR_CASE(4);
        GX_D1_RTR_CASE(5);
        GX_D1_RTR_CASE(6);
        GX_D1_RTR_CASE(7);
        GX_D1_RTR_CASE(8);
        GX_D1_RTR_CASE(9);
        GX_D1_RTR_CASE(10);
        GX_D1_RTR_CASE(11);
        GX_D1_RTR_CASE(12);
        GX_D1_RTR_CASE(13);
        GX_D1_RTR_CASE(14);
        GX_D1_RTR_CASE(15);
        GX_D1_RTR_CASE(16);
    }
#undef GX_D1_RTR_CASE
    return false;
}

// ============================================================================
// Bit 1: Bank-Conflict-Free, Zero-Barrier Batched `hc_up` (`k_hc_up_d1`)
// ============================================================================
// Fixes the 10-way LDS bank conflict in `k_hc_up_pers_b` (`lo_s` stride 32 -> 36 floats,
// 16 B aligned, `36 % 32 == 4`), removes `red[TB*8*32]` (-5.1 KB LDS at TB=5) and removes
// BOTH per-group `__syncthreads()` via exact ascending `__shfl` warp reduction.
template <typename Spec, int BITS, int TB>
__global__ void k_hc_up_d1(const float* __restrict__ lo_t,
                           const void* __restrict__ mat,
                           float* __restrict__ gate_t) {
    GX_KACQ();
    static constexpr int kLrB = Spec::kLrSubBlocks;               // 10 (QFN) / 8 (35B)
    static constexpr int kRpw = 32 / kLrB;                        // 3 (QFN) / 4 (35B)
    static constexpr int kActLanes = kRpw * kLrB;                 // 30 (QFN) / 32 (35B)
    static constexpr int kRpb = 8 * kRpw;                         // 24 (QFN) / 32 (35B)
    static constexpr int kGroups = (Spec::kD + kRpb - 1) / kRpb;  // 427 (QFN) / 256 (35B)
    static constexpr int kBlkPad = 36;                            // 36 floats = 144 B (16 B aligned, 36 % 32 == 4)
    static_assert(BITS == 8 || BITS == 4, "k_hc_up_d1 supports Q8_0 / Q4_0 HC");
    static_assert(TB >= 2 && TB <= kMaxT, "k_hc_up_d1 TB out of range");

    __shared__ __align__(16) float lo_s[TB * kLrB * kBlkPad];

    const int tid = (int)threadIdx.x;
    const int total_f4 = (TB * Spec::kLR) >> 2;
    for (int idx = tid; idx < total_f4; idx += 256) {
        const int elem = idx << 2;
        const int tb = elem / Spec::kLR;
        const int col = elem - tb * Spec::kLR;
        const int b_ld = col >> 5;
        const int off = col & 31;
        *(float4*)(lo_s + (tb * kLrB + b_ld) * kBlkPad + off) = *(const float4*)(lo_t + elem);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rr = lane / kLrB;
    const int b = lane - rr * kLrB;
    const int base_lane = (lane < kActLanes) ? (rr * kLrB) : 0;
    const uint8_t* codes = (const uint8_t*)mat;
    const size_t cpr = (BITS == 8) ? (size_t)Spec::kLR : (size_t)(Spec::kLR / 2);
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)Spec::kD * cpr);

    for (int grp = (int)blockIdx.x; grp < kGroups; grp += (int)gridDim.x) {
        const int64_t r = (int64_t)(grp * 8 + warp) * kRpw + rr;
        float s[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) s[tb] = 0.0f;
        if (lane < kActLanes && r < Spec::kD) {
            const float d = h2f(scales[(size_t)r * (size_t)kLrB + (size_t)b]);
            if constexpr (BITS == 8) {
                const uint8_t* cp = codes + (size_t)r * cpr + (size_t)b * 32u;
                const uint4 c0 = *(const uint4*)(cp + 0);
                const uint4 c1 = *(const uint4*)(cp + 16);
                const uint32_t cw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const uint32_t w = cw[k];
                    const float w0 = d * (float)(int8_t)(w & 0xFFu);
                    const float w1 = d * (float)(int8_t)((w >> 8) & 0xFFu);
                    const float w2 = d * (float)(int8_t)((w >> 16) & 0xFFu);
                    const float w3 = d * (float)(int8_t)((w >> 24) & 0xFFu);
#pragma unroll
                    for (int tb = 0; tb < TB; ++tb) {
                        const float4 xv =
                            *(const float4*)(lo_s + (tb * kLrB + b) * kBlkPad + (k << 2));
                        float st = s[tb];
                        st = fmaf(w0, xv.x, st);
                        st = fmaf(w1, xv.y, st);
                        st = fmaf(w2, xv.z, st);
                        st = fmaf(w3, xv.w, st);
                        s[tb] = st;
                    }
                }
            } else {
                const uint4 w = *(const uint4*)(codes + (size_t)r * cpr + (size_t)b * 16u);
                const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float w0 = d * (float)((int)((wv[k] >> (8 * j)) & 0xFu) - 8);
                        const float w1 = d * (float)((int)((wv[k] >> (8 * j + 4)) & 0xFu) - 8);
#pragma unroll
                        for (int tb = 0; tb < TB; ++tb) {
                            const float* xp = lo_s + (tb * kLrB + b) * kBlkPad;
                            s[tb] = fmaf(w0, xp[k * 4 + j], s[tb]);
                            s[tb] = fmaf(w1, xp[16 + k * 4 + j], s[tb]);
                        }
                    }
                }
            }
        }
        // Exact ascending reduction across lanes base_lane..base_lane+kLrB-1 (0-ULP, 0 barriers!)
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < kLrB; ++i) acc += __shfl(s[tb], base_lane + i, 32);
            if (b == 0 && lane < kActLanes && r < Spec::kD)
                gate_t[(size_t)tb * Spec::kD + r] = acc;
        }
    }
}

template <typename Spec, int BITS>
static inline void launch_hc_read_d1_bits(int T, const LayerAddr& A, int site,
                                          const BatchSpace& S, float* mdst, hipStream_t s) {
    static constexpr int kRpb = 8 * (32 / Spec::kLrSubBlocks);
    static constexpr int kGroups = (Spec::kD + kRpb - 1) / kRpb;
    const float* gamma = (const float*)A.hc_norm[site];
    const uint16_t* injw = (const uint16_t*)A.hc_inj[site];
    const void* wdown = A.hc_down[site];
    const void* wup = A.hc_up[site];
    const int ug = d1_hc_grid();
    const int up_blks = (ug > 0 && ug < kGroups) ? ug : kGroups;
    k_hc_rms_b<<<dim3(Spec::kHc, T), 256, 0, s>>>(S.R, gamma, S.hc_xn, S.rs_t, nullptr);
#define GX_D1_BHC_CASE(N)                                                                        \
    case N:                                                                                      \
        w4j_batch::k_hc_down_inj_b<Spec, BITS, N><<<Spec::kHc * N + Spec::kLR, 256, 0, s>>>(     \
            S.hc_xn, injw, wdown, S.lo_t, S.inject);                                             \
        k_hc_up_d1<Spec, BITS, N><<<up_blks, 256, 0, s>>>(S.lo_t, wup, S.gate_t);                \
        break
    switch (T) {
        GX_D1_BHC_CASE(2);
        GX_D1_BHC_CASE(3);
        GX_D1_BHC_CASE(4);
        GX_D1_BHC_CASE(5);
        GX_D1_BHC_CASE(6);
        GX_D1_BHC_CASE(7);
        GX_D1_BHC_CASE(8);
    }
#undef GX_D1_BHC_CASE
    w4j_batch::k_hc_mix_only_b<Spec><<<dim3(Spec::kEmbd / 128, T), 128, 0, s>>>(S.hc_xn, S.gate_t,
                                                                                 mdst);
}

template <typename Spec>
static inline bool launch_hc_read_d1_b(const Args* Pt, int T, const LayerAddr& A, int site,
                                       const BatchSpace& S, float* mdst, hipStream_t s) {
    if (!(d1_mask() & 2)) return false;
    if (!w4j_batch::w4j_bhc_enabled()) return false;
    if (T < 2 || T > kMaxT || T > 8) return false;
    const int hcq = Pt[0].hc_quant;
    if (hcq != 8 && hcq != 4) return false;
    if (hcq == 8 && (gx::s4_mask() & 4) && S.hc_xn_q8) return false;
    if (!A.hc_down[site] || !A.hc_up[site]) return false;
    if (A.hcd8[site].dm16 == 12 || A.hcu8[site].dm16 == 12) return false;
    if (hcq == 8)
        launch_hc_read_d1_bits<Spec, 8>(T, A, site, S, mdst, s);
    else
        launch_hc_read_d1_bits<Spec, 4>(T, A, site, S, mdst, s);
    return true;
}

// ============================================================================
// Shared Batched Tile Dot Helpers (0-ULP bit-identical to tq8_b across dm16=0..9)
// ============================================================================
template <int TB>
GXK void d1_load_bq_tile(const float* __restrict__ x, gxi::BlockQ8_1* __restrict__ bq,
                         int bstride, int64_t b0, int nbw, int64_t xstride, int coop,
                         int wid, int lane) {
    if (coop) {
        const int nw = (int)(blockDim.x >> 5);
        for (int i = wid; i < TB * nbw; i += nw) {
            const int t = i / nbw, bl = i - t * nbw;
            gxi::ibq_make_warp(x + (int64_t)t * xstride + ((b0 + bl) << 5),
                               bq + t * bstride + bl, lane);
        }
    } else {
        for (int i = (int)threadIdx.x; i < TB * nbw; i += (int)blockDim.x) {
            const int t = i / nbw, bl = i - t * nbw;
            gxi::ibq_make(x + (int64_t)t * xstride + ((b0 + bl) << 5),
                          bq + t * bstride + bl);
        }
    }
}

// Compile-time DM16 tile dot for BlockQ8_1-based formats (DM16 in {0,1,2,4,5,6,7,8,9})
template <int DM16, int TB>
GXK void d1_dot_tile_q8(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                        const gxi::BlockQ8_1* __restrict__ bq, int bstride,
                        int64_t row, int64_t b0, int nbw, int64_t nb, int64_t M, int64_t K,
                        int lane, float* acc) {
    if constexpr (DM16 == 0 || DM16 == 1) {
        const int64_t nd = DM16 ? (K >> 4) : (K >> 5);
        const int8_t* wrow = (const int8_t*)Wq + row * K;
        const float2* drow = (const float2*)Wdm + row * nd;
        const int64_t g0 = b0 << 1;
        const int ngw = nbw << 1;
        for (int go = lane; go < ngw; go += 32) {
            const int64_t g = g0 + go;
            const int bl = go >> 1;
            const int half = (go & 1) << 4;
            const uint4 w = *(const uint4*)(wrow + (g << 4));
            const float2 dm = drow[DM16 ? g : (g >> 1)];
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk = bq[t * bstride + bl];
                const uint4 qx = *(const uint4*)(bk.qs + half);
                int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                a = gxi::sdot4((int)w.y, (int)qx.y, a);
                a = gxi::sdot4((int)w.z, (int)qx.z, a);
                a = gxi::sdot4((int)w.w, (int)qx.w, a);
                const float sy = half ? bk.sy1 : bk.sy0;
                acc[t] = fmaf(dm.x * bk.d, (float)a, acc[t]) - dm.y * (bk.d * sy);
            }
        }
    } else if constexpr (DM16 == 10) {
        const int8_t* wrow = (const int8_t*)Wq + row * K;
        const uint16_t* drow = (const uint16_t*)Wdm + row * nb;
        const int64_t g0 = b0 << 1;
        const int ngw = nbw << 1;
        for (int go = lane; go < ngw; go += 32) {
            const int64_t g = g0 + go;
            const int bl = go >> 1;
            const int half = (go & 1) << 4;
            const uint4 w = gx::gx_ld_nt_u4<true>(wrow + (g << 4));
            const float d = gxi::cmp_h2f(gx::gx_ld_nt_u16<true>(drow + (g >> 1)));
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk = bq[t * bstride + bl];
                const uint4 qx = *(const uint4*)(bk.qs + half);
                int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                a = gxi::sdot4((int)w.y, (int)qx.y, a);
                a = gxi::sdot4((int)w.z, (int)qx.z, a);
                a = gxi::sdot4((int)w.w, (int)qx.w, a);
                acc[t] = fmaf(d * bk.d, (float)a, acc[t]);
            }
        }
    } else if constexpr (DM16 == 2) {
        const uint8_t* wrow = (const uint8_t*)Wq + row * (K >> 1);
        const float2* drow = (const float2*)Wdm + row * nb;
        for (int bl = lane; bl < nbw; bl += 32) {
            const int64_t b = b0 + bl;
            const uint4 w = *(const uint4*)(wrow + (b << 4));
            const float2 dm = drow[b];
            const int wl0 = (int)(w.x & 0x0F0F0F0Fu), wl1 = (int)(w.y & 0x0F0F0F0Fu);
            const int wl2 = (int)(w.z & 0x0F0F0F0Fu), wl3 = (int)(w.w & 0x0F0F0F0Fu);
            const int wh0 = (int)((w.x >> 4) & 0x0F0F0F0Fu), wh1 = (int)((w.y >> 4) & 0x0F0F0F0Fu);
            const int wh2 = (int)((w.z >> 4) & 0x0F0F0F0Fu), wh3 = (int)((w.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk = bq[t * bstride + bl];
                const uint4 qx = *(const uint4*)(bk.qs);
                const uint4 qy = *(const uint4*)(bk.qs + 16);
                int a = gxi::sdot4(wl0, (int)qx.x, 0);
                a = gxi::sdot4(wl1, (int)qx.y, a);
                a = gxi::sdot4(wl2, (int)qx.z, a);
                a = gxi::sdot4(wl3, (int)qx.w, a);
                a = gxi::sdot4(wh0, (int)qy.x, a);
                a = gxi::sdot4(wh1, (int)qy.y, a);
                a = gxi::sdot4(wh2, (int)qy.z, a);
                a = gxi::sdot4(wh3, (int)qy.w, a);
                acc[t] = fmaf(dm.x * bk.d, (float)a, acc[t]) - dm.y * (bk.d * (bk.sy0 + bk.sy1));
            }
        }
    } else {
        for (int bl = lane; bl < nbw; bl += 32) {
            const int64_t b = b0 + bl;
            compact_b_dot1<DM16, TB>(Wq, Wdm, bq + bl, bstride, row, b, nb, M, K, acc);
        }
    }
}

// Compile-time DM16 full-K block row dot (0-ULP bit-identical to tq8_b across DM16=0..9, ~60 VGPRs)
template <int DM16, int TB>
GXK void d1_block_row_dot_dm(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                             const float* __restrict__ x, int64_t xstride,
                             int64_t row, int64_t M, int64_t K, bool valid, int coop,
                             int wid, int lane, char* smem_raw, float* acc) {
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    if constexpr (DM16 == 3) {
        float* xs = (float*)smem_raw;  // TB * 512 floats
        const int64_t nb = K >> 6;
        const int64_t cpr = K >> 2;
        const uint8_t* W = (const uint8_t*)Wq;
        const uint8_t* wrow = W + row * cpr;
        const uint16_t* srow = (const uint16_t*)(W + M * cpr) + row * nb;
        const int sub = lane >> 2;
        const int part = lane & 3;
        const int64_t xo = 16 * (int64_t)part;
        for (int64_t b0 = 0; b0 < nb; b0 += 8) {
            const int nbw = (int)((nb - b0) < 8 ? (nb - b0) : 8);
            __syncthreads();
            for (int i = (int)threadIdx.x; i < TB * 512; i += (int)blockDim.x) {
                const int t = i >> 9, kk = i & 511;
                const int64_t col = (b0 << 6) + kk;
                xs[i] = (col < K) ? x[(int64_t)t * xstride + col] : 0.0f;
            }
            __syncthreads();
            if (valid) {
                for (int64_t b = b0 + sub; b < b0 + nbw; b += 8) {
                    const int bl = (int)(b - b0);
                    const uint32_t w = *(const uint32_t*)(wrow + b * 16 + 4 * part);
                    const float sc = gxf::h2f_ld(srow[b]);
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        const float* xb = xs + (int64_t)t * 512 + (bl << 6) + xo;
                        float sq = 0.0f, sx = 0.0f;
                        float xv[8];
                        gxf::ld_x8(xb, xv);
#pragma unroll
                        for (int k2 = 0; k2 < 8; ++k2) {
                            sq += (float)((w >> (2 * k2)) & 3u) * xv[k2];
                            sx += xv[k2];
                        }
                        gxf::ld_x8(xb + 8, xv);
#pragma unroll
                        for (int k2 = 0; k2 < 8; ++k2) {
                            sq += (float)((w >> (2 * (k2 + 8))) & 3u) * xv[k2];
                            sx += xv[k2];
                        }
                        acc[t] += sc * (sq - sx);
                    }
                }
            }
        }
    } else {
        gxi::BlockQ8_1* bq = (gxi::BlockQ8_1*)smem_raw;  // TB * 32 blocks
        const int64_t nb = K >> 5;
        for (int64_t b0 = 0; b0 < nb; b0 += 32) {
            const int nbw = (int)((nb - b0) < 32 ? (nb - b0) : 32);
            __syncthreads();
            d1_load_bq_tile<TB>(x, bq, 32, b0, nbw, xstride, coop, wid, lane);
            __syncthreads();
            if (valid)
                d1_dot_tile_q8<DM16, TB>(Wq, Wdm, bq, 32, row, b0, nbw, nb, M, K, lane, acc);
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
    }
}

// ============================================================================
// Bit 2 (4): Compile-Time-DM16 Fused QSA `qg + k + v` / `k + v` (63-68 VGPRs)
// ============================================================================
// ALL_QKV == true:  1 launch (832 blks) fuses `qg8 + k8 + v8` (-24 launches/win).
// ALL_QKV == false: 1 launch (64 blks) fuses `k8 + v8` (-12 tiny launches/win, mixed dm16).
// (Note: GDN `qkv + conv` fusion stays intentionally excluded — standalone `k_gdn_conv_b` is
//  only 0.099 ms across 36L, whereas fusing into `Q2SoA` `qkv8` raised VGPRs 53 -> 97 and
//  regressed latency by +1.09 ms.)
template <typename Spec, int DM16, int TB, bool ALL_QKV>
__global__ void k_qsa_qkv_fused_dm_b(const void* __restrict__ qg_q,
                                     const void* __restrict__ qg_dm,
                                     const void* __restrict__ k_q,
                                     const void* __restrict__ k_dm,
                                     const void* __restrict__ v_q,
                                     const void* __restrict__ v_dm,
                                     const float* __restrict__ x_t,
                                     float* __restrict__ qg_t,
                                     float* __restrict__ kv_t, int coop) {
    GX_KACQ();
    static constexpr int kKvW = Spec::kLocKvHeads * Spec::kQsaHeadDim;
    static constexpr int kBqEnd = ALL_QKV ? (Spec::kQsaQLoc >> 3) : 0;
    static constexpr int kBkEnd = kBqEnd + (kKvW >> 3);
    static_assert((Spec::kQsaQLoc & 7) == 0 && (kKvW & 7) == 0, "k_qsa_qkv_fused_dm_b alignment");
    extern __shared__ __align__(16) char smem_raw[];
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int bx = (int)blockIdx.x;
    const bool is_q = ALL_QKV && (bx < kBqEnd);
    const bool is_k = (!is_q) && (bx < kBkEnd);
    const void* Wq = is_q ? qg_q : (is_k ? k_q : v_q);
    const void* Wdm = is_q ? qg_dm : (is_k ? k_dm : v_dm);
    const int64_t M = is_q ? (int64_t)Spec::kQsaQLoc : (int64_t)kKvW;
    const int64_t row = (int64_t)(is_q ? bx : (is_k ? (bx - kBqEnd) : (bx - kBkEnd))) * 8 + wid;
    const bool valid = (row < M);

    float acc[TB];
    d1_block_row_dot_dm<DM16, TB>(Wq, Wdm, x_t, Spec::kEmbd, row, M, Spec::kEmbd, valid, coop, wid,
                                  lane, smem_raw, acc);
    if (valid && lane == 0) {
        if (is_q) {
#pragma unroll
            for (int t = 0; t < TB; ++t) qg_t[(size_t)t * Spec::kQsaQLoc + row] = acc[t];
        } else if (is_k) {
#pragma unroll
            for (int t = 0; t < TB; ++t) kv_t[(size_t)t * (2 * kKvW) + row] = acc[t];
        } else {
#pragma unroll
            for (int t = 0; t < TB; ++t) kv_t[(size_t)t * (2 * kKvW) + kKvW + row] = acc[t];
        }
    }
}

template <typename Spec, int TB, bool ALL_QKV>
static inline int launch_qsa_qkv_fused_tb(const LayerAddr& A, const float* x_t,
                                          float* qg_t, float* kv_t, hipStream_t s) {
    static constexpr int kKvW = Spec::kLocKvHeads * Spec::kQsaHeadDim;
    const int blocks = ALL_QKV ? ((Spec::kQsaQLoc + 2 * kKvW) >> 3) : ((2 * kKvW) >> 3);
    const int dm16 = A.k8.dm16;
    const size_t smem = (dm16 == 3) ? ((size_t)TB * 512u * sizeof(float))
                                    : ((size_t)TB * 32u * sizeof(gxi::BlockQ8_1));
    const int coop = (gx::s1_mask() & 2) ? 1 : 0;
#define GX_D1_QSA_DM(D)                                                                          \
    case D:                                                                                      \
        if constexpr (TB <= 8 || (D) == 0 || (D) == 10) {                                        \
            k_qsa_qkv_fused_dm_b<Spec, D, TB, ALL_QKV><<<blocks, 256, smem, s>>>(                \
                A.qg8.q, A.qg8.dm, A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, x_t, qg_t, kv_t, coop);     \
            GXH(hipGetLastError());                                                              \
            return ALL_QKV ? 2 : 1;                                                              \
        }                                                                                        \
        return 0
    switch (dm16) {
        GX_D1_QSA_DM(0);
        GX_D1_QSA_DM(1);
        GX_D1_QSA_DM(2);
        GX_D1_QSA_DM(3);
        GX_D1_QSA_DM(4);
        GX_D1_QSA_DM(5);
        GX_D1_QSA_DM(6);
        GX_D1_QSA_DM(7);
        GX_D1_QSA_DM(8);
        GX_D1_QSA_DM(9);
        GX_D1_QSA_DM(10);
        default: return 0;
    }
#undef GX_D1_QSA_DM
}

// Returns 2 = qg+k+v fused, 1 = k+v fused (caller runs qg8), 0 = fallback.
template <typename Spec>
static inline int launch_qsa_qkv_fused_b(const Args& P0, const LayerAddr& A, int T,
                                         const float* x_t, float* qg_t, float* kv_t,
                                         hipStream_t s) {
    (void)P0;
    if (!(d1_mask() & 4) || bt_seq_mode() || T < 2 || T > kMaxT) return 0;
    if (!A.k8.q || !A.k8.dm || !A.v8.q || !A.v8.dm) return 0;
    if (A.k8.dm16 != A.v8.dm16 || A.k8.dm16 == 12) return 0;
    if ((Spec::kEmbd & 63) != 0) return 0;
    const bool all =
        (A.qg8.q && A.qg8.dm && A.qg8.dm16 == A.k8.dm16 && A.qg8.dm16 != 12);
    if (all) {
        switch (T) {
            case 2: return launch_qsa_qkv_fused_tb<Spec, 2, true>(A, x_t, qg_t, kv_t, s);
            case 3: return launch_qsa_qkv_fused_tb<Spec, 3, true>(A, x_t, qg_t, kv_t, s);
            case 4: return launch_qsa_qkv_fused_tb<Spec, 4, true>(A, x_t, qg_t, kv_t, s);
            case 5: return launch_qsa_qkv_fused_tb<Spec, 5, true>(A, x_t, qg_t, kv_t, s);
            case 6: return launch_qsa_qkv_fused_tb<Spec, 6, true>(A, x_t, qg_t, kv_t, s);
            case 7: return launch_qsa_qkv_fused_tb<Spec, 7, true>(A, x_t, qg_t, kv_t, s);
            case 8: return launch_qsa_qkv_fused_tb<Spec, 8, true>(A, x_t, qg_t, kv_t, s);
            case 9: if constexpr (kMaxT >= 9) { return launch_qsa_qkv_fused_tb<Spec, 9, true>(A, x_t, qg_t, kv_t, s); } break;
            case 10: if constexpr (kMaxT >= 10) { return launch_qsa_qkv_fused_tb<Spec, 10, true>(A, x_t, qg_t, kv_t, s); } break;
            case 11: if constexpr (kMaxT >= 11) { return launch_qsa_qkv_fused_tb<Spec, 11, true>(A, x_t, qg_t, kv_t, s); } break;
            case 12: if constexpr (kMaxT >= 12) { return launch_qsa_qkv_fused_tb<Spec, 12, true>(A, x_t, qg_t, kv_t, s); } break;
            case 13: if constexpr (kMaxT >= 13) { return launch_qsa_qkv_fused_tb<Spec, 13, true>(A, x_t, qg_t, kv_t, s); } break;
            case 14: if constexpr (kMaxT >= 14) { return launch_qsa_qkv_fused_tb<Spec, 14, true>(A, x_t, qg_t, kv_t, s); } break;
            case 15: if constexpr (kMaxT >= 15) { return launch_qsa_qkv_fused_tb<Spec, 15, true>(A, x_t, qg_t, kv_t, s); } break;
            case 16: if constexpr (kMaxT >= 16) { return launch_qsa_qkv_fused_tb<Spec, 16, true>(A, x_t, qg_t, kv_t, s); } break;
            default: return 0;
        }
    }
    switch (T) {
        case 2: return launch_qsa_qkv_fused_tb<Spec, 2, false>(A, x_t, qg_t, kv_t, s);
        case 3: return launch_qsa_qkv_fused_tb<Spec, 3, false>(A, x_t, qg_t, kv_t, s);
        case 4: return launch_qsa_qkv_fused_tb<Spec, 4, false>(A, x_t, qg_t, kv_t, s);
        case 5: return launch_qsa_qkv_fused_tb<Spec, 5, false>(A, x_t, qg_t, kv_t, s);
        case 6: return launch_qsa_qkv_fused_tb<Spec, 6, false>(A, x_t, qg_t, kv_t, s);
        case 7: return launch_qsa_qkv_fused_tb<Spec, 7, false>(A, x_t, qg_t, kv_t, s);
        case 8: return launch_qsa_qkv_fused_tb<Spec, 8, false>(A, x_t, qg_t, kv_t, s);
        default: return 0;
    }
}

// ============================================================================
// Bit 3: Producer-Epilogue 4-Group Batched AR + `hc_write`
// ============================================================================
// Folds `k_ar_b(hcw=1)` directly into the 320-block (`Spec::kArBlocks`) output producer:
//   - Phase 0: `aout8` (QSA) and `ssmout8` (GDN) — all 48 layers on EVERY pack (Q2_0 & IQ3_S)
//   - Phase 1: `shd8` combine (`routed + 0.5*shg*dot`) — all 48 layers when `!cpu_moe_on`
// Uses Cleanup 4G audited memory ordering: agent-scope release/acquire fences + plain float4
// loads + relaxed PCIe peer poll with s_sleep(1) + post-barrier system acquire across all waves.
template <typename Spec, int TB>
GXK void t2_ar_b_epilogue_4grp(const Args& P, int bid, int wid, int lane, int ng,
                               const float* my_val, float* __restrict__ block_out_t,
                               float* __restrict__ R_t, const float* __restrict__ inj_t) {
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kD = Spec::kD;
    static constexpr int kHc = Spec::kHc;
    static constexpr float kInvHc = 1.0f / (float)kHc;
    static constexpr int kRowF4 = kEmbd >> 2;
    static_assert(Spec::kArBlocks * 8 == kEmbd, "t2_ar_b_epilogue_4grp geometry");
    static_assert((Spec::kArBlocks % 16) == 0 && (kRowF4 % 16) == 0, "AR N=16 alignment");
    static_assert(TB >= 2 && TB <= kMaxT, "t2_ar_b_epilogue_4grp TB out of range");
    const int kGrpBlks = (ng == 16) ? (Spec::kArBlocks >> 4) : (Spec::kArBlocks >> 2);
    const int kGrpF4 = (ng == 16) ? (kRowF4 >> 4) : (kRowF4 >> 2);

    if constexpr (Spec::kTP == 1) {
        const int tid = (wid << 5) | lane;
        __shared__ float sh_w[TB][8];
        __shared__ float sh_sc[TB][kHc];
        if (lane == 0) {
#pragma unroll
            for (int t = 0; t < TB; ++t) sh_w[t][wid] = my_val[t];
        }
        if (tid < TB * kHc) {
            const int t = tid / kHc, c = tid - t * kHc;
            sh_sc[t][c] = sigm_f(inj_t[(size_t)t * kHc + c] * kInvHc);
        }
        __syncthreads();
        if (tid < 2 * TB) {
            const int t = tid >> 1, half = tid & 1;
            float4 fv;
            fv.x = sh_w[t][half * 4 + 0]; fv.y = sh_w[t][half * 4 + 1];
            fv.z = sh_w[t][half * 4 + 2]; fv.w = sh_w[t][half * 4 + 3];
            const int u = bid * 2 + half;
            const int d = u << 2;
            ((float4*)(block_out_t + (size_t)t * kEmbd))[u] = fv;
            const float r2x = fv.x * 2.0f, r2y = fv.y * 2.0f, r2z = fv.z * 2.0f, r2w = fv.w * 2.0f;
#pragma unroll
            for (int c = 0; c < kHc; ++c) {
                const float sc = sh_sc[t][c];
                float4* rp = (float4*)(R_t + (size_t)t * kD + (size_t)c * kEmbd + d);
                float4 rv = *rp;
                rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
                *rp = rv;
            }
        }
        return;
    }

    const int tid = (wid << 5) | lane;
    const int grp = bid / kGrpBlks;  // 0..3
    __shared__ float sh_w[TB][8];
    __shared__ unsigned sh_cur;
    __shared__ int sh_last;
    __shared__ int sh_abort;
    __shared__ float sh_sc[TB][kHc];

    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) sh_w[t][wid] = my_val[t];
    }
    __syncthreads();

    // All 2*TB <= 16 threads are in wave 0 (wid == 0): coalesced float4 store to device L2
    if (tid < 2 * TB) {
        const int t = tid >> 1;
        const int half = tid & 1;
        float4 fv;
        fv.x = sh_w[t][half * 4 + 0];
        fv.y = sh_w[t][half * 4 + 1];
        fv.z = sh_w[t][half * 4 + 2];
        fv.w = sh_w[t][half * 4 + 3];
        ((float4*)(block_out_t + (size_t)t * kEmbd))[bid * 2 + half] = fv;
    }
    if (wid == 0) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();

    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(
            &P.ar_grp_done[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == (unsigned)(kGrpBlks - 1)) {
            __hip_atomic_store(&P.ar_grp_done[grp], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
            sh_cur = P.bar_seq[grp];
            sh_abort = 0;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;

    // Winning block (4 blocks total across GPU): single agent-scope acquire for ALL waves!
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    if (tid < TB * kHc) {
        const int t = tid / kHc;
        const int c = tid - t * kHc;
        sh_sc[t][c] = sigm_f(inj_t[(size_t)t * kHc + c] * kInvHc);
    }

    const unsigned cur = sh_cur;
    const int slot = (int)(cur & (unsigned)(kArSlotsB - 1));
    const unsigned seq = cur + 1u;
    const int fidx = slot * kArFlagPerSlot + grp * kArFlagLine;
    const int grp_u0 = grp * kGrpF4;
    const int total_f4 = TB * kGrpF4;

    float4* sb4 = (float4*)(P.binbox_self + (size_t)slot * kArBatchStride);
    float4 my_m{};
    const bool reg_m = (total_f4 <= 256);
    if (reg_m) {
        if (tid < total_f4) {
            const int t = tid / kGrpF4;
            const int j = tid - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            my_m = ((const float4*)block_out_t)[u];
            sb4[u] = my_m;
        }
    } else {
        for (int idx = tid; idx < total_f4; idx += 256) {
            const int t = idx / kGrpF4;
            const int j = idx - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            sb4[u] = ((const float4*)block_out_t)[u];
        }
    }
    if ((wid << 5) < total_f4) __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        __hip_atomic_store((unsigned*)&P.bflag_self[fidx], seq, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        const long long t0 = wall_clock64();
        while (__hip_atomic_load((unsigned*)&P.bflag_peer[fidx], __ATOMIC_RELAXED,
                                 __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
            if (spin_expired(t0, kSpinLimit)) { *P.errflag = 1; sh_abort = 1; break; }
        }
    }
    __syncthreads();
    if (sh_abort) return;
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    const float4* pb4 = (const float4*)(P.binbox_peer + (size_t)slot * kArBatchStride);
    if (reg_m) {
        if (tid < total_f4) {
            const int t = tid / kGrpF4;
            const int j = tid - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            const int d = (grp_u0 + j) << 2;
            const float4 v = pb4[u];
            const float4 r = make_float4(my_m.x + v.x, my_m.y + v.y, my_m.z + v.z, my_m.w + v.w);
            ((float4*)block_out_t)[u] = r;
            const float r2x = r.x * 2.0f, r2y = r.y * 2.0f, r2z = r.z * 2.0f, r2w = r.w * 2.0f;
#pragma unroll
            for (int c = 0; c < kHc; ++c) {
                const float sc = sh_sc[t][c];
                float4* rp = (float4*)(R_t + (size_t)t * kD + (size_t)c * kEmbd + d);
                float4 rv = *rp;
                rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
                *rp = rv;
            }
        }
    } else {
        for (int idx = tid; idx < total_f4; idx += 256) {
            const int t = idx / kGrpF4;
            const int j = idx - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            const int d = (grp_u0 + j) << 2;
            const float4 m = ((const float4*)block_out_t)[u];
            const float4 v = pb4[u];
            const float4 r = make_float4(m.x + v.x, m.y + v.y, m.z + v.z, m.w + v.w);
            ((float4*)block_out_t)[u] = r;
            const float r2x = r.x * 2.0f, r2y = r.y * 2.0f, r2z = r.z * 2.0f, r2w = r.w * 2.0f;
#pragma unroll
            for (int c = 0; c < kHc; ++c) {
                const float sc = sh_sc[t][c];
                float4* rp = (float4*)(R_t + (size_t)t * kD + (size_t)c * kEmbd + d);
                float4 rv = *rp;
                rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
                *rp = rv;
            }
        }
    }
    __syncthreads();
    if (tid == 0) P.bar_seq[grp] = seq;
}

// Phase 0 producer (`aout8` / `ssmout8`) + fused 4-group AR + `hc_write` (compile-time DM16)
template <typename Spec, int DM16, int TB>
__global__ void k_gemv_out_ar_b(Args P, const void* __restrict__ Wq, const void* __restrict__ Wdm,
                                const float* __restrict__ x, float* __restrict__ block_out_t,
                                float* __restrict__ R_t, const float* __restrict__ inj_t,
                                int64_t K, int64_t xstride, int coop, int ng) {
    GX_KACQ();
    extern __shared__ __align__(16) char smem_raw[];
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    float acc[TB];
    d1_block_row_dot_dm<DM16, TB>(Wq, Wdm, x, xstride, row, Spec::kEmbd, K, true, coop, wid, lane,
                                  smem_raw, acc);
    t2_ar_b_epilogue_4grp<Spec, TB>(P, (int)blockIdx.x, wid, lane, ng, acc, block_out_t, R_t, inj_t);
}

// Phase 1 producer (`shd8` combine) + fused N-group AR + `hc_write` (compile-time DM16)
template <typename Spec, int DM16, int TB>
__global__ void k_gemv_comb_ar_b(Args P, const void* __restrict__ Wq, const void* __restrict__ Wdm,
                                 const float* __restrict__ x, const float* __restrict__ routed,
                                 const float* __restrict__ shg, float* __restrict__ block_out_t,
                                 float* __restrict__ R_t, const float* __restrict__ inj_t,
                                 int64_t K, int64_t xstride, int coop, int ng) {
    GX_KACQ();
    static constexpr float kShScale = (Spec::kTP > 1) ? 0.5f : 1.0f;
    extern __shared__ __align__(16) char smem_raw[];
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    float acc[TB];
    d1_block_row_dot_dm<DM16, TB>(Wq, Wdm, x, xstride, row, Spec::kEmbd, K, true, coop, wid, lane,
                                  smem_raw, acc);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t)
            acc[t] = routed[(size_t)t * Spec::kEmbd + row] + (kShScale * shg[t]) * acc[t];
    }
    t2_ar_b_epilogue_4grp<Spec, TB>(P, (int)blockIdx.x, wid, lane, ng, acc, block_out_t, R_t, inj_t);
}

template <typename Spec>
static inline bool d1_fused_ar_allowed() {
    if (!(d1_mask() & 8)) return false;
    if (bt_seq_mode()) return false;
    if (!bt_hcw_on()) return false;
    const int ng = ar_launch_blk(true);
    if (ng != 4 && ng != 16) return false;
    return true;
}

template <typename Spec, int TB>
static inline bool launch_out_ar_tb(const Args& P0, const I8Mat& m, const float* x,
                                    const BatchSpace& S, int64_t K, int64_t xstride,
                                    hipStream_t s) {
    if (!m.q || !m.dm || m.dm16 == 12 || (K & 63) != 0) return false;
    const size_t smem = (m.dm16 == 3) ? ((size_t)TB * 512u * sizeof(float))
                                      : ((size_t)TB * 32u * sizeof(gxi::BlockQ8_1));
    const int coop = (gx::s1_mask() & 2) ? 1 : 0;
    const int ng = ar_launch_blk(true);
#define GX_D1_OUTAR_DM(D)                                                                        \
    case D:                                                                                      \
        if constexpr (TB <= 8 || (D) == 0 || (D) == 10) {                                        \
            k_gemv_out_ar_b<Spec, D, TB><<<Spec::kArBlocks, 256, smem, s>>>(                     \
                P0, m.q, m.dm, x, S.block_out, S.R, S.inject, K, xstride, coop, ng);             \
            GXH(hipGetLastError());                                                              \
            return true;                                                                         \
        }                                                                                        \
        return false
    switch (m.dm16) {
        GX_D1_OUTAR_DM(0);
        GX_D1_OUTAR_DM(1);
        GX_D1_OUTAR_DM(2);
        GX_D1_OUTAR_DM(3);
        GX_D1_OUTAR_DM(4);
        GX_D1_OUTAR_DM(5);
        GX_D1_OUTAR_DM(6);
        GX_D1_OUTAR_DM(7);
        GX_D1_OUTAR_DM(8);
        GX_D1_OUTAR_DM(9);
        GX_D1_OUTAR_DM(10);
        default: return false;
    }
#undef GX_D1_OUTAR_DM
}

template <typename Spec>
static inline bool launch_out_ar_b(const Args& P0, const I8Mat& m, const float* x,
                                   const BatchSpace& S, int64_t K, int T, int64_t xstride,
                                   hipStream_t s) {
    if (!d1_fused_ar_allowed<Spec>() || T < 2 || T > kMaxT) return false;
    switch (T) {
        case 2: return launch_out_ar_tb<Spec, 2>(P0, m, x, S, K, xstride, s);
        case 3: return launch_out_ar_tb<Spec, 3>(P0, m, x, S, K, xstride, s);
        case 4: return launch_out_ar_tb<Spec, 4>(P0, m, x, S, K, xstride, s);
        case 5: return launch_out_ar_tb<Spec, 5>(P0, m, x, S, K, xstride, s);
        case 6: return launch_out_ar_tb<Spec, 6>(P0, m, x, S, K, xstride, s);
        case 7: return launch_out_ar_tb<Spec, 7>(P0, m, x, S, K, xstride, s);
        case 8: return launch_out_ar_tb<Spec, 8>(P0, m, x, S, K, xstride, s);
        case 9: if constexpr (kMaxT >= 9) { return launch_out_ar_tb<Spec, 9>(P0, m, x, S, K, xstride, s); } break;
        case 10: if constexpr (kMaxT >= 10) { return launch_out_ar_tb<Spec, 10>(P0, m, x, S, K, xstride, s); } break;
        case 11: if constexpr (kMaxT >= 11) { return launch_out_ar_tb<Spec, 11>(P0, m, x, S, K, xstride, s); } break;
        case 12: if constexpr (kMaxT >= 12) { return launch_out_ar_tb<Spec, 12>(P0, m, x, S, K, xstride, s); } break;
        case 13: if constexpr (kMaxT >= 13) { return launch_out_ar_tb<Spec, 13>(P0, m, x, S, K, xstride, s); } break;
        case 14: if constexpr (kMaxT >= 14) { return launch_out_ar_tb<Spec, 14>(P0, m, x, S, K, xstride, s); } break;
        case 15: if constexpr (kMaxT >= 15) { return launch_out_ar_tb<Spec, 15>(P0, m, x, S, K, xstride, s); } break;
        case 16: if constexpr (kMaxT >= 16) { return launch_out_ar_tb<Spec, 16>(P0, m, x, S, K, xstride, s); } break;
        default: return false;
    }
}

template <typename Spec, int TB>
static inline bool launch_comb_ar_tb(const Args& P0, const I8Mat& m, const float* x,
                                     const BatchSpace& S, int64_t K, int64_t xstride,
                                     hipStream_t s) {
    if (!m.q || !m.dm || m.dm16 == 12 || (K & 63) != 0) return false;
    if (std::getenv("GX_NOFUSESHEXP")) return false;
    const size_t smem = (m.dm16 == 3) ? ((size_t)TB * 512u * sizeof(float))
                                      : ((size_t)TB * 32u * sizeof(gxi::BlockQ8_1));
    const int coop = (gx::s1_mask() & 2) ? 1 : 0;
    const int ng = ar_launch_blk(true);
#define GX_D1_CMBAR_DM(D)                                                                        \
    case D:                                                                                      \
        if constexpr (TB <= 8 || (D) == 0 || (D) == 10) {                                        \
            k_gemv_comb_ar_b<Spec, D, TB><<<Spec::kArBlocks, 256, smem, s>>>(                    \
                P0, m.q, m.dm, x, S.routed, S.shg, S.block_out, S.R, S.inject, K, xstride, coop, ng);\
            GXH(hipGetLastError());                                                              \
            return true;                                                                         \
        }                                                                                        \
        return false
    switch (m.dm16) {
        GX_D1_CMBAR_DM(0);
        GX_D1_CMBAR_DM(1);
        GX_D1_CMBAR_DM(2);
        GX_D1_CMBAR_DM(3);
        GX_D1_CMBAR_DM(4);
        GX_D1_CMBAR_DM(5);
        GX_D1_CMBAR_DM(6);
        GX_D1_CMBAR_DM(7);
        GX_D1_CMBAR_DM(8);
        GX_D1_CMBAR_DM(9);
        GX_D1_CMBAR_DM(10);
        default: return false;
    }
#undef GX_D1_CMBAR_DM
}

template <typename Spec>
static inline bool launch_comb_ar_b(const Args& P0, const I8Mat& m, const float* x,
                                    const BatchSpace& S, int64_t K, int T, int64_t xstride,
                                    hipStream_t s) {
    if (!d1_fused_ar_allowed<Spec>() || T < 2 || T > kMaxT) return false;
    switch (T) {
        case 2: return launch_comb_ar_tb<Spec, 2>(P0, m, x, S, K, xstride, s);
        case 3: return launch_comb_ar_tb<Spec, 3>(P0, m, x, S, K, xstride, s);
        case 4: return launch_comb_ar_tb<Spec, 4>(P0, m, x, S, K, xstride, s);
        case 5: return launch_comb_ar_tb<Spec, 5>(P0, m, x, S, K, xstride, s);
        case 6: return launch_comb_ar_tb<Spec, 6>(P0, m, x, S, K, xstride, s);
        case 7: return launch_comb_ar_tb<Spec, 7>(P0, m, x, S, K, xstride, s);
        case 8: return launch_comb_ar_tb<Spec, 8>(P0, m, x, S, K, xstride, s);
        case 9: if constexpr (kMaxT >= 9) { return launch_comb_ar_tb<Spec, 9>(P0, m, x, S, K, xstride, s); } break;
        case 10: if constexpr (kMaxT >= 10) { return launch_comb_ar_tb<Spec, 10>(P0, m, x, S, K, xstride, s); } break;
        case 11: if constexpr (kMaxT >= 11) { return launch_comb_ar_tb<Spec, 11>(P0, m, x, S, K, xstride, s); } break;
        case 12: if constexpr (kMaxT >= 12) { return launch_comb_ar_tb<Spec, 12>(P0, m, x, S, K, xstride, s); } break;
        case 13: if constexpr (kMaxT >= 13) { return launch_comb_ar_tb<Spec, 13>(P0, m, x, S, K, xstride, s); } break;
        case 14: if constexpr (kMaxT >= 14) { return launch_comb_ar_tb<Spec, 14>(P0, m, x, S, K, xstride, s); } break;
        case 15: if constexpr (kMaxT >= 15) { return launch_comb_ar_tb<Spec, 15>(P0, m, x, S, K, xstride, s); } break;
        case 16: if constexpr (kMaxT >= 16) { return launch_comb_ar_tb<Spec, 16>(P0, m, x, S, K, xstride, s); } break;
        default: return false;
    }
}

// ============================================================================
// Bit 4: Batched PLE (`L == Spec::kPleLayer`: 45 launches + T D2D -> 5 launches + 0 D2D)
// ============================================================================
// Reuses existing free BatchSpace buffers before site-0 HC read (0 extra VRAM):
//   ple_key_out -> S.hc_xn [T][kD], ple_value_out -> S.mixed [T][kEmbd],
//   ple_gate -> S.rs_t [T][kHc], ple_gated -> S.gate_t [T][kD], ple_xn -> S.xn_t [T][kD].
template <typename Spec, int TB>
__global__ void k_ple_key_q2_b(const uint8_t* __restrict__ mat, const float* __restrict__ emb_t,
                               float* __restrict__ out_t) {
    GX_KACQ();
    static constexpr int64_t kRows = Spec::kD;
    static constexpr int64_t kCols = Spec::kEmbd;
    static constexpr int64_t nb = kCols >> 6;
    static constexpr int64_t cb = kCols >> 2;
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const uint16_t* scales_base = (const uint16_t*)(mat + (size_t)kRows * (size_t)cb);

#pragma unroll 1
    for (int64_t r = wid; r < kRows; r += nw) {
        const uint8_t* crow = mat + (size_t)r * (size_t)cb;
        const uint16_t* srow = scales_base + (size_t)r * (size_t)nb;
        float acc[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 v = *(const uint4*)(crow + (size_t)b * 16u);
            const float sc = h2f(srow[b]);
            if constexpr (Spec::kEmbd == 2560) {
                const uint32_t w[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float* xb = emb_t + (size_t)t * kCols + (size_t)b * 64u;
                    float s = 0.0f;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
#pragma unroll
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t q = (w[j] >> (8 * k)) & 0xFFu;
                            const float* xx = xb + 16 * j + 4 * k;
                            s = fmaf((float)((int)((q >> 0) & 3u) - 1), xx[0], s);
                            s = fmaf((float)((int)((q >> 2) & 3u) - 1), xx[1], s);
                            s = fmaf((float)((int)((q >> 4) & 3u) - 1), xx[2], s);
                            s = fmaf((float)((int)((q >> 6) & 3u) - 1), xx[3], s);
                        }
                    }
                    acc[t] = fmaf(sc, s, acc[t]);
                }
            } else {
                // Non-2560 specs (e.g. Qwen4-35B kEmbd=2048 -> nb=32, 1-trip b loop): keep j/k
                // un-unrolled with scalar select (no runtime array index, GUARDRAILS §1.13) so
                // LLVM never hoists 512 loads simultaneously and stays at 0 spills.
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    const float* xb = emb_t + (size_t)t * kCols + (size_t)b * 64u;
                    float s = 0.0f;
#pragma unroll 1
                    for (int j = 0; j < 4; ++j) {
                        const uint32_t wj = (j == 0) ? v.x : ((j == 1) ? v.y : ((j == 2) ? v.z : v.w));
#pragma unroll 1
                        for (int k = 0; k < 4; ++k) {
                            const uint32_t q = (wj >> (8 * k)) & 0xFFu;
                            const float* xx = xb + 16 * j + 4 * k;
                            s = fmaf((float)((int)((q >> 0) & 3u) - 1), xx[0], s);
                            s = fmaf((float)((int)((q >> 2) & 3u) - 1), xx[1], s);
                            s = fmaf((float)((int)((q >> 4) & 3u) - 1), xx[2], s);
                            s = fmaf((float)((int)((q >> 6) & 3u) - 1), xx[3], s);
                        }
                    }
                    acc[t] = fmaf(sc, s, acc[t]);
                }
            }
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float vr = warp_red(acc[t]);
            if (lane == 0) out_t[(size_t)t * kRows + r] = vr;
        }
    }
}

template <typename Spec, int TB>
__global__ void k_ple_value_b(const uint16_t* __restrict__ W, const float* __restrict__ emb_t,
                              float* __restrict__ out_t) {
    GX_KACQ();
    static constexpr int64_t kE = Spec::kEmbd;
    const int nw = (int)((blockDim.x * gridDim.x) >> 5);
    const int wid = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    for (int64_t r = wid; r < kE; r += nw) {
        const uint16_t* row = W + (size_t)r * kE;
        float acc[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
        for (int64_t i = lane; i < kE; i += 32) {
            const float wv = bf2f(row[i]);
#pragma unroll
            for (int t = 0; t < TB; ++t) acc[t] = fmaf(wv, emb_t[(size_t)t * kE + i], acc[t]);
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float vr = warp_red(acc[t]);
            if (lane == 0) out_t[(size_t)t * kE + r] = vr;
        }
    }
}

// Fuses k_ple_norm_to(R->q) + k_ple_norm(key) + k_ple_score + k_ple_gate -> ple_gate_t[T][kHc]
template <typename Spec>
__global__ void k_ple_norm_score_gate_b(const float* __restrict__ R_t,
                                        const float* __restrict__ key_t,
                                        const float* __restrict__ gq,
                                        const float* __restrict__ gk,
                                        float* __restrict__ gate_t) {
    GX_KACQ();
    static constexpr int kE = Spec::kEmbd;
    static constexpr int kIters = Spec::kHcRmsIters;
    const int c = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const float* xr = R_t + (size_t)t * Spec::kD + (size_t)c * kE;
    const float* xk = key_t + (size_t)t * Spec::kD + (size_t)c * kE;
    const float* gqc = gq + (size_t)c * kE;
    const float* gkc = gk + (size_t)c * kE;

    float qr[kIters], kr[kIters];
    float sq = 0.0f, sk = 0.0f;
#pragma unroll
    for (int u = 0; u < kIters; ++u) {
        const int i = u * 256 + tid;
        qr[u] = xr[i];
        kr[u] = xk[i];
        sq = fmaf(qr[u], qr[u], sq);
        sk = fmaf(kr[u], kr[u], sk);
    }
    sq = block_red(sq);
    __shared__ float rq_s, rk_s;
    if (tid == 0) rq_s = rsqrtf(sq / (float)kE + kRmsEps);
    __syncthreads();
    sk = block_red(sk);
    if (tid == 0) rk_s = rsqrtf(sk / (float)kE + kRmsEps);
    __syncthreads();
    const float rq = rq_s;
    const float rk = rk_s;
    float s = 0.0f;
#pragma unroll
    for (int u = 0; u < kIters; ++u) {
        const int i = u * 256 + tid;
        const float qv = qr[u] * rq * gqc[i];
        const float kv = kr[u] * rk * gkc[i];
        s = fmaf(kv, qv, s);
    }
    s = block_red(s);
    if (tid == 0) {
        const float sc = s * rsqrtf((float)kE);
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float sg = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
        gate_t[(size_t)t * Spec::kHc + c] = sigm_f(sg * mag);
    }
}

// Fuses k_ple_broadcast + k_ple_norm_to -> writes S.gate_t (gated) and S.xn_t (normalized, 0 D2D!)
template <typename Spec>
__global__ void k_ple_bcast_norm_b(const float* __restrict__ val_t,
                                   const float* __restrict__ pgate_t,
                                   const float* __restrict__ gc,
                                   float* __restrict__ gated_t,
                                   float* __restrict__ xn_t) {
    GX_KACQ();
    static constexpr int kE = Spec::kEmbd;
    static constexpr int kIters = Spec::kHcRmsIters;
    const int c = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const float g = pgate_t[(size_t)t * Spec::kHc + c];
    const float* xv = val_t + (size_t)t * kE;
    const float* gcc = gc + (size_t)c * kE;
    float* gd = gated_t + (size_t)t * Spec::kD + (size_t)c * kE;
    float* xd = xn_t + (size_t)t * Spec::kD + (size_t)c * kE;

    float gv[kIters];
    float ss = 0.0f;
#pragma unroll
    for (int u = 0; u < kIters; ++u) {
        const int i = u * 256 + tid;
        const float v = xv[i] * g;
        gv[u] = v;
        gd[i] = v;
        ss = fmaf(v, v, ss);
    }
    ss = block_red(ss);
    __shared__ float r_s;
    if (tid == 0) r_s = rsqrtf(ss / (float)kE + kRmsEps);
    __syncthreads();
    const float r = r_s;
#pragma unroll
    for (int u = 0; u < kIters; ++u) {
        const int i = u * 256 + tid;
        xd[i] = gv[u] * r * gcc[i];
    }
}

template <typename Spec, int TB>
__global__ void k_ple_conv_b(const __half* __restrict__ w, float* __restrict__ ple_hist,
                             const float* __restrict__ xn_t, const float* __restrict__ gated_t,
                             float* __restrict__ R_t) {
    GX_KACQ();
    static constexpr int kD = Spec::kD;
    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < kD;
         c += (int)(blockDim.x * gridDim.x)) {
        const float w0 = __half2float(w[c * 4 + 0]);
        const float w1 = __half2float(w[c * 4 + 1]);
        const float w2 = __half2float(w[c * 4 + 2]);
        const float w3 = __half2float(w[c * 4 + 3]);
        float* h = ple_hist + (size_t)c * kPleHist;
        float hr[kPleHist];
#pragma unroll
        for (int r = 0; r < kPleHist; ++r) hr[r] = h[r];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float cur = xn_t[(size_t)t * kD + c];
            float s = fmaf(w0, hr[0], 0.0f);
            s = fmaf(w1, hr[3], s);
            s = fmaf(w2, hr[6], s);
            s = fmaf(w3, cur, s);
#pragma unroll
            for (int r = 0; r < kPleHist - 1; ++r) hr[r] = hr[r + 1];
            hr[kPleHist - 1] = cur;
            R_t[(size_t)t * kD + c] += gated_t[(size_t)t * kD + c] + silu_f(s);
        }
#pragma unroll
        for (int r = 0; r < kPleHist; ++r) h[r] = hr[r];
    }
}

template <typename Spec, int TB>
static inline void launch_ple_tb(const Args& P0, BatchSpace& S, hipStream_t s) {
    if (P0.ple_key_dm >= 0) {
        const int8_t* Wq = (const int8_t*)P0.ple_key;
        const float2* Wdm = (const float2*)(Wq + gxi::i8soa_codes_bytes(Spec::kD, Spec::kEmbd));
        const size_t smem = (size_t)TB * 16u * sizeof(gxi::BlockQ8_1);
        const int coop = (gx::s1_mask() & 2) ? 1 : 0;
        if (P0.ple_key_dm)
            k_gemv_i8soa_b<1, TB><<<grd(Spec::kD, 8), 256, smem, s>>>(
                Wq, Wdm, S.ple_emb, S.hc_xn, Spec::kD, Spec::kEmbd, Spec::kEmbd, Spec::kD, coop);
        else
            k_gemv_i8soa_b<0, TB><<<grd(Spec::kD, 8), 256, smem, s>>>(
                Wq, Wdm, S.ple_emb, S.hc_xn, Spec::kD, Spec::kEmbd, Spec::kEmbd, Spec::kD, coop);
    } else {
        k_ple_key_q2_b<Spec, TB><<<grd(Spec::kD, 8), 256, 0, s>>>(
            (const uint8_t*)P0.ple_key, S.ple_emb, S.hc_xn);
    }
    k_ple_value_b<Spec, TB><<<grd(Spec::kEmbd, 8), 256, 0, s>>>(
        (const uint16_t*)P0.ple_value, S.ple_emb, S.mixed);
    k_ple_norm_score_gate_b<Spec><<<dim3(Spec::kHc, TB), 256, 0, s>>>(
        S.R, S.hc_xn, (const float*)P0.ple_nq, (const float*)P0.ple_nk, S.rs_t);
    k_ple_bcast_norm_b<Spec><<<dim3(Spec::kHc, TB), 256, 0, s>>>(
        S.mixed, S.rs_t, (const float*)P0.ple_nc, S.gate_t, S.xn_t);
    k_ple_conv_b<Spec, TB><<<grd(Spec::kD, 64), 64, 0, s>>>(
        (const __half*)P0.ple_conv, P0.ple_hist, S.xn_t, S.gate_t, S.R);
    GXH(hipGetLastError());
}

template <typename Spec>
static inline bool launch_ple_b(const Args& P0, int T, BatchSpace& S, hipStream_t s) {
    if (!(d1_mask() & 16) || bt_seq_mode() || T < 2 || T > kMaxT) return false;
    switch (T) {
        case 2: launch_ple_tb<Spec, 2>(P0, S, s); return true;
        case 3: launch_ple_tb<Spec, 3>(P0, S, s); return true;
        case 4: launch_ple_tb<Spec, 4>(P0, S, s); return true;
        case 5: launch_ple_tb<Spec, 5>(P0, S, s); return true;
        case 6: launch_ple_tb<Spec, 6>(P0, S, s); return true;
        case 7: launch_ple_tb<Spec, 7>(P0, S, s); return true;
        case 8: launch_ple_tb<Spec, 8>(P0, S, s); return true;
        case 9: if constexpr (kMaxT >= 9) { launch_ple_tb<Spec, 9>(P0, S, s); return true; } break;
        case 10: if constexpr (kMaxT >= 10) { launch_ple_tb<Spec, 10>(P0, S, s); return true; } break;
        case 11: if constexpr (kMaxT >= 11) { launch_ple_tb<Spec, 11>(P0, S, s); return true; } break;
        case 12: if constexpr (kMaxT >= 12) { launch_ple_tb<Spec, 12>(P0, S, s); return true; } break;
        case 13: if constexpr (kMaxT >= 13) { launch_ple_tb<Spec, 13>(P0, S, s); return true; } break;
        case 14: if constexpr (kMaxT >= 14) { launch_ple_tb<Spec, 14>(P0, S, s); return true; } break;
        case 15: if constexpr (kMaxT >= 15) { launch_ple_tb<Spec, 15>(P0, S, s); return true; } break;
        case 16: if constexpr (kMaxT >= 16) { launch_ple_tb<Spec, 16>(P0, S, s); return true; } break;
        default: return false;
    }
}

// Roadmap v6 Phase 4 (§54, v0.2.1): Multi-slot PLE conv (`dim3(grd(kD, 64), T)`, 64 thr, 0 spills).
// Each `t = blockIdx.y` updates its own `ms.slots[ms.slot_t[t]].ple_hist` with 0-ULP T=1 FMA order.
template <typename Spec>
__global__ void __launch_bounds__(64, 8)
k_ple_conv_ms(const __half* __restrict__ w, MultiSlotDesc ms,
              const float* __restrict__ xn_t, const float* __restrict__ gated_t,
              float* __restrict__ R_t) {
    GX_KACQ();
    static constexpr int kD = Spec::kD;
    const int t = (int)blockIdx.y;
    const int sid = ms.slot_t[t];
    float* ple_hist = ms.slots[sid].ple_hist;
    for (int c = (int)(threadIdx.x + blockIdx.x * blockDim.x); c < kD;
         c += (int)(blockDim.x * gridDim.x)) {
        const float w0 = __half2float(w[c * 4 + 0]);
        const float w1 = __half2float(w[c * 4 + 1]);
        const float w2 = __half2float(w[c * 4 + 2]);
        const float w3 = __half2float(w[c * 4 + 3]);
        float* h = ple_hist + (size_t)c * kPleHist;
        const float h0 = h[0], h1 = h[1], h2 = h[2], h3 = h[3], h4 = h[4];
        const float h5 = h[5], h6 = h[6], h7 = h[7], h8 = h[8];
        const float cur = xn_t[(size_t)t * kD + c];
        float s = fmaf(w0, h0, 0.0f);
        s = fmaf(w1, h3, s);
        s = fmaf(w2, h6, s);
        s = fmaf(w3, cur, s);
        h[0] = h1; h[1] = h2; h[2] = h3; h[3] = h4;
        h[4] = h5; h[5] = h6; h[6] = h7; h[7] = h8; h[8] = cur;
        R_t[(size_t)t * kD + c] += gated_t[(size_t)t * kD + c] + silu_f(s);
    }
}

template <typename Spec, int TB>
static inline void launch_ple_ms_tb(const Args& P0, BatchSpace& S, const MultiSlotDesc& ms,
                                    hipStream_t s) {
    if (P0.ple_key_dm >= 0) {
        const int8_t* Wq = (const int8_t*)P0.ple_key;
        const float2* Wdm = (const float2*)(Wq + gxi::i8soa_codes_bytes(Spec::kD, Spec::kEmbd));
        const size_t smem = (size_t)TB * 16u * sizeof(gxi::BlockQ8_1);
        const int coop = (gx::s1_mask() & 2) ? 1 : 0;
        if (P0.ple_key_dm)
            k_gemv_i8soa_b<1, TB><<<grd(Spec::kD, 8), 256, smem, s>>>(
                Wq, Wdm, S.ple_emb, S.hc_xn, Spec::kD, Spec::kEmbd, Spec::kEmbd, Spec::kD, coop);
        else
            k_gemv_i8soa_b<0, TB><<<grd(Spec::kD, 8), 256, smem, s>>>(
                Wq, Wdm, S.ple_emb, S.hc_xn, Spec::kD, Spec::kEmbd, Spec::kEmbd, Spec::kD, coop);
    } else {
        k_ple_key_q2_b<Spec, TB><<<grd(Spec::kD, 8), 256, 0, s>>>(
            (const uint8_t*)P0.ple_key, S.ple_emb, S.hc_xn);
    }
    k_ple_value_b<Spec, TB><<<grd(Spec::kEmbd, 8), 256, 0, s>>>(
        (const uint16_t*)P0.ple_value, S.ple_emb, S.mixed);
    k_ple_norm_score_gate_b<Spec><<<dim3(Spec::kHc, TB), 256, 0, s>>>(
        S.R, S.hc_xn, (const float*)P0.ple_nq, (const float*)P0.ple_nk, S.rs_t);
    k_ple_bcast_norm_b<Spec><<<dim3(Spec::kHc, TB), 256, 0, s>>>(
        S.mixed, S.rs_t, (const float*)P0.ple_nc, S.gate_t, S.xn_t);
    k_ple_conv_ms<Spec><<<dim3(grd(Spec::kD, 64), TB), 64, 0, s>>>(
        (const __half*)P0.ple_conv, ms, S.xn_t, S.gate_t, S.R);
    GXH(hipGetLastError());
}

template <typename Spec>
static inline bool launch_ple_ms_b(const Args& P0, int T, BatchSpace& S, const MultiSlotDesc& ms,
                                   hipStream_t s) {
    if (T < 2 || T > S.maxt || T > kMaxBatchSlots) return false;
    if (T > kMaxT) {
        int off = 0;
        while (off < T) {
            const int rem = T - off;
            const int c = (rem == kMaxT + 1) ? 9 : (rem > kMaxT ? kMaxT : rem);
            BatchSpace S_sub = S;
            S_sub.maxt    = c;
            S_sub.ple_emb = S.ple_emb + (size_t)off * (size_t)Spec::kEmbd;
            S_sub.hc_xn   = S.hc_xn   + (size_t)off * (size_t)Spec::kD;
            S_sub.mixed   = S.mixed   + (size_t)off * (size_t)Spec::kEmbd;
            S_sub.R       = S.R       + (size_t)off * (size_t)Spec::kD;
            S_sub.rs_t    = S.rs_t    + (size_t)off * (size_t)Spec::kHc;
            S_sub.gate_t  = S.gate_t  + (size_t)off * (size_t)Spec::kD;
            S_sub.xn_t    = S.xn_t    + (size_t)off * (size_t)Spec::kD;
            MultiSlotDesc ms_sub = ms;
            ms_sub.slot_t = ms.slot_t + off;
            if (!launch_ple_ms_b<Spec>(P0, c, S_sub, ms_sub, s)) return false;
            off += c;
        }
        return true;
    }
    switch (T) {
        case 2: launch_ple_ms_tb<Spec, 2>(P0, S, ms, s); return true;
        case 3: launch_ple_ms_tb<Spec, 3>(P0, S, ms, s); return true;
        case 4: launch_ple_ms_tb<Spec, 4>(P0, S, ms, s); return true;
        case 5: launch_ple_ms_tb<Spec, 5>(P0, S, ms, s); return true;
        case 6: launch_ple_ms_tb<Spec, 6>(P0, S, ms, s); return true;
        case 7: launch_ple_ms_tb<Spec, 7>(P0, S, ms, s); return true;
        case 8: launch_ple_ms_tb<Spec, 8>(P0, S, ms, s); return true;
        case 9: if constexpr (kMaxT >= 9) { launch_ple_ms_tb<Spec, 9>(P0, S, ms, s); return true; } break;
        case 10: if constexpr (kMaxT >= 10) { launch_ple_ms_tb<Spec, 10>(P0, S, ms, s); return true; } break;
        case 11: if constexpr (kMaxT >= 11) { launch_ple_ms_tb<Spec, 11>(P0, S, ms, s); return true; } break;
        case 12: if constexpr (kMaxT >= 12) { launch_ple_ms_tb<Spec, 12>(P0, S, ms, s); return true; } break;
        case 13: if constexpr (kMaxT >= 13) { launch_ple_ms_tb<Spec, 13>(P0, S, ms, s); return true; } break;
        case 14: if constexpr (kMaxT >= 14) { launch_ple_ms_tb<Spec, 14>(P0, S, ms, s); return true; } break;
        case 15: if constexpr (kMaxT >= 15) { launch_ple_ms_tb<Spec, 15>(P0, S, ms, s); return true; } break;
        case 16: if constexpr (kMaxT >= 16) { launch_ple_ms_tb<Spec, 16>(P0, S, ms, s); return true; } break;
        default: return false;
    }
    return false;
}

// ============================================================================
// Bit 5: Batched `--qsa-indexer 1` + Single-Launch Sparse Split-KV QSA Attention
// ============================================================================
template <typename Spec>
__global__ void k_idx_q_b(float* __restrict__ q_t, const float* __restrict__ gamma,
                          const int* __restrict__ pos_t) {
    GX_KACQ();
    static constexpr int kH = Spec::kIdxHeads;
    static constexpr int kD = Spec::kIdxDim;
    const int h = (int)blockIdx.x;
    const int tok = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    const int pos = pos_t[tok];
    float* row = q_t + ((size_t)tok * kH + h) * kD;
    __shared__ float sm[kD];
    const float x = row[t];
    sm[t] = x * x;
    __syncthreads();
    for (int s = kD >> 1; s > 0; s >>= 1) { if (t < s) sm[t] += sm[t + s]; __syncthreads(); }
    const float r = rsqrtf(sm[0] * (1.0f / (float)kD) + kRmsEps);
    sm[t] = x * r * gamma[t];
    __syncthreads();
    if (t < (kNrot >> 1)) {
        const int i = t, j = t + (kNrot >> 1);
        const int rpos = pos + g_mrope_dev.delta;
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = sm[i], b = sm[j];
        sm[i] = a * cs - b * sn;
        sm[j] = a * sn + b * cs;
    }
    __syncthreads();
    row[t] = sm[t];
}

template <typename Spec>
__global__ void k_idx_k_append_b(int T, const float* __restrict__ ktmp_t,
                                 const float* __restrict__ gamma, __half* __restrict__ pool,
                                 float* __restrict__ dead, float* __restrict__ tail,
                                 const int* __restrict__ pos_t) {
    GX_KACQ();
    static constexpr int kD = Spec::kIdxDim;
    const int t = (int)threadIdx.x;
    __shared__ float sm[kD];
    for (int tt = 0; tt < T; ++tt) {
        const int pos = pos_t[tt];
        const float* kraw = ktmp_t + (size_t)tt * kD;
        const float v = __half2float(__float2half_rn(kraw[t]));
        const int pb = pos & 3;
        if (pos > 0 && pb < 3) {
            tail[pb * kD + t] = v;
            __syncthreads();
            continue;
        }
        const float s = (pos == 0)
                            ? (4.0f * v)
                            : (((tail[0 * kD + t] + tail[1 * kD + t]) + tail[2 * kD + t]) + v);
        const float mean = s * 0.25f;
        sm[t] = mean * mean;
        __syncthreads();
        for (int q = kD >> 1; q > 0; q >>= 1) { if (t < q) sm[t] += sm[t + q]; __syncthreads(); }
        const float r = rsqrtf(sm[0] * (1.0f / (float)kD) + kRmsEps);
        sm[t] = r * mean * gamma[t];
        __syncthreads();
        if (t < (kNrot >> 1)) {
            const int i = t, j = t + (kNrot >> 1);
            const int rp = (pos == 0)
                               ? 0
                               : gx::vis::mrope_idx_grp_pos(pos >> 2, i, g_mrope_dev.delta,
                                                            g_mrope_dev.open_grp);
            const float th = (float)rp * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a = sm[i], b = sm[j];
            sm[i] = a * cs - b * sn;
            sm[j] = a * sn + b * cs;
        }
        __syncthreads();
        const int b = pos >> 2;
        pool[(size_t)b * kD + t] = __float2half(sm[t]);
        if (pos == 0) dead[t] = sm[t];
        __syncthreads();
    }
}

// Single-read batched block scorer: reads `idx_pool` ONCE across all TB tokens (0-ULP exact!)
template <typename Spec, int TB>
__global__ void k_idx_score_fast_b(const __half* __restrict__ pool, const float* __restrict__ dead,
                                   const float* __restrict__ q_t, int nbmax,
                                   const int* __restrict__ pos_t, float* __restrict__ score_t) {
    GX_KACQ();
    static constexpr int kH = Spec::kIdxHeads;
    static constexpr int kD = Spec::kIdxDim;
    static_assert(kH == 4 && kD == 128, "k_idx_score_fast_b expects 4 heads x 128 dim");
    // §50.1: upload_card allocates P.idx_score for max(kQsaSlots, kMaxT) * nb blocks.
    static_assert(kMaxT <= 16, "k_idx_score_fast_b LDS supports TB <= 16");

    int n_kv[TB], nb[TB], bend[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        n_kv[t] = pos_t[t] + 1;
        nb[t] = (n_kv[t] + 3) >> 2;
        bend[t] = (nb[t] < nbmax) ? nb[t] : nbmax;
    }
    if (n_kv[TB - 1] <= Spec::kIdxWidth) return;
    const int bend_max = bend[TB - 1];

    __shared__ float sq[TB][4][129];
    __shared__ __align__(16) __half sk[32][136];
    const int tid = (int)threadIdx.x;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float* qt = q_t + (size_t)t * (kH * kD);
        sq[t][0][tid] = qt[tid];
        sq[t][1][tid] = qt[128 + tid];
        sq[t][2][tid] = qt[256 + tid];
        sq[t][3][tid] = qt[384 + tid];
    }
    __syncthreads();

    const int j = tid >> 2;
    const int h = tid & 3;
    const int stride_blk = (int)gridDim.x * 32;
    for (int b0 = (int)blockIdx.x * 32; b0 < bend_max; b0 += stride_blk) {
        const int nblk = (bend_max - b0 < 32) ? (bend_max - b0) : 32;
        const uint4* src = (const uint4*)(pool + (size_t)b0 * 128);
        const int nu4 = nblk * 16;
        for (int u = tid; u < nu4; u += 128) ((uint4*)sk[u >> 4])[u & 15] = src[u];
        __syncthreads();

        const int b = b0 + j;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (n_kv[t] <= Spec::kIdxWidth) continue;
            float r = 0.0f;
            bool part = false;
            const bool act = (j < nblk && b < bend[t]);
            if (act) {
                part = (b == nb[t] - 1) && ((n_kv[t] & 3) != 0);
                float d = 0.0f;
                if (part) {
                    for (int i = 0; i < 128; ++i) d = fmaf(sq[t][h][i], dead[i], d);
                } else {
                    const __half* kk = sk[j];
                    for (int i = 0; i < 128; ++i) d = fmaf(sq[t][h][i], __half2float(kk[i]), d);
                }
                r = fmaxf(d, 0.0f);
            }
            const float r1 = __shfl_down(r, 1);
            const float r2 = __shfl_down(r, 2);
            const float r3 = __shfl_down(r, 3);
            if (act && h == 0) {
                const float s = ((r + r1) + r2) + r3;
                score_t[(size_t)t * nbmax + b] = part ? (s + 1e9f) : s;
            }
        }
        __syncthreads();
    }
}

template <typename Spec>
__global__ void k_qsa_attn_split_sparse_b(Args P, const float* __restrict__ qg_t,
                                          const int* __restrict__ pos_t,
                                          const int* __restrict__ idx_sel_t,
                                          const int* __restrict__ idx_nsel_t,
                                          float* __restrict__ qsa_part_b) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int kQgStride = 2 * HD;
    static constexpr float kScale = 0.0625f;
    static_assert(HD == 256, "k_qsa_attn_split_sparse_b expects QSA head dim == 256");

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
    extern __shared__ float sh[];
    __shared__ float w[nw], w_sum[nw];
    float m = -1e30f;
    float l = 0.0f;
    float acc = 0.0f;
    for (int t0 = s0; t0 < s1; t0 += kQsaTile) {
        const int cnt = min(kQsaTile, s1 - t0);
        __syncthreads();
        for (int j = wid; j < cnt; j += nw) {
            float sc = kv_cell_dot(P, q, sparse ? sel[t0 + j] : (t0 + j), lane);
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
        float a = acc * alpha;
        for (int j = 0; j < cnt; ++j)
            a = fmaf(sh[j], kv_cell_v(P, sparse ? sel[t0 + j] : (t0 + j), dim), a);
        acc = a;
        m = mnew;
        l = l * alpha + tsum;
    }
    part[2 + dim] = acc;
    if (tid == 0) { part[0] = m; part[1] = l; }
}

template <typename Spec>
__global__ void k_qsa_attn_merge_d1(const float* __restrict__ qsa_part_b,
                                    const float* __restrict__ qg_t,
                                    float* __restrict__ attn_o_t,
                                    gxi::BlockQ8_1* __restrict__ attn_o_q8 = nullptr) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int dim = (int)threadIdx.x;
    const float* base = qsa_part_b + ((size_t)t * Spec::kLocQHeads + h) * kQsaSplits * (2 + HD);
    float m = -1e30f;
    for (int s = 0; s < kQsaSplits; ++s) m = fmaxf(m, base[(size_t)s * (2 + HD)]);
    float acc = 0.0f;
    float l = 0.0f;
    for (int s = 0; s < kQsaSplits; ++s) {
        const float* p = base + (size_t)s * (2 + HD);
        const float wgt = (p[1] > 0.0f) ? __expf(p[0] - m) : 0.0f;
        l = fmaf(wgt, p[1], l);
        acc = fmaf(wgt, p[2 + dim], acc);
    }
    const float* q = qg_t + (size_t)t * Spec::kQsaQLoc + (size_t)h * (2 * HD);
    const float val = (acc / l) * sigm_f(q[HD + dim]);
    const size_t out_idx = (size_t)t * Spec::kQsaOutKLoc + (size_t)h * HD + dim;
    attn_o_t[out_idx] = val;
    if (attn_o_q8) gxi::ibq_make_reg_warp(val, attn_o_q8 + (out_idx >> 5), dim & 31);
}

template <typename Spec>
static inline bool launch_qsa_idx_b(Args* Pt, int T, const LayerAddr& A, BatchSpace& S, int L,
                                    hipStream_t s, gxi::BlockQ8_1* attn_o_q8 = nullptr,
                                    bool skip_qk_gemv = false) {
    if constexpr (Spec::kQsaHeadDim != 256 || Spec::kIdxHeads != 4 || Spec::kIdxDim != 128) {
        (void)Pt; (void)T; (void)A; (void)S; (void)L; (void)s; (void)attn_o_q8; (void)skip_qk_gemv;
        return false;
    } else {
    if (!(d1_mask() & 32) || bt_seq_mode() || T < 2 || T > kMaxT) return false;
    if (!A.idxq8.q || !A.idxk8.q) return false;
    if (Pt[0].idx_qsave != nullptr) return false;
    if (!S.idx_q_t || !S.idx_ktmp_t || !S.idx_sel_t || !S.idx_nsel_t || !S.aux_isc) return false;
    if (Pt[0].idx_blocks <= 0) return false;
    if (!(t2_mask() & 32) || !w4f_prod::w4f_idx_cd_enabled()) return false;

    const int qdim = Spec::kIdxHeads * Spec::kIdxDim;
    const int kdim = Spec::kIdxDim;
    const int isl = Spec::global_kv_slot(L);
    float* ktmp_L = S.idx_ktmp_t + (size_t)isl * (size_t)S.maxt * (size_t)kdim;

    if (!skip_qk_gemv) {
        if (!tq8_b(A.idxq8, S.mixed, S.idx_q_t, qdim, Spec::kEmbd, T, Spec::kEmbd, qdim, s))
            return false;
        if (!tq8_b(A.idxk8, S.mixed, ktmp_L, kdim, Spec::kEmbd, T, Spec::kEmbd, kdim, s))
            return false;
    }

    k_idx_q_b<Spec><<<dim3(Spec::kIdxHeads, T), Spec::kIdxDim, 0, s>>>(
        S.idx_q_t, (const float*)A.idx_qn, S.pos);
    k_idx_k_append_b<Spec><<<1, Spec::kIdxDim, 0, s>>>(
        T, ktmp_L, (const float*)A.idx_kn, Pt[0].idx_pool, Pt[0].idx_dead, Pt[0].idx_tail, S.pos);

    const int nbmax = Pt[0].idx_blocks > 0 ? Pt[0].idx_blocks : 1;
    const int sblk = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
    const int g_sc = sblk > 0 ? sblk : 1;
#define GX_D1_IDXSC_CASE(N)                                                                      \
    case N:                                                                                      \
        if constexpr (kMaxT >= (N) && Spec::kIdxHeads == 4 && Spec::kIdxDim == 128) {            \
            k_idx_score_fast_b<Spec, N><<<g_sc, 128, 0, s>>>(                                    \
                Pt[0].idx_pool, Pt[0].idx_dead, S.idx_q_t, nbmax, S.pos, S.aux_isc);             \
        }                                                                                        \
        break
    switch (T) {
        GX_D1_IDXSC_CASE(2);
        GX_D1_IDXSC_CASE(3);
        GX_D1_IDXSC_CASE(4);
        GX_D1_IDXSC_CASE(5);
        GX_D1_IDXSC_CASE(6);
        GX_D1_IDXSC_CASE(7);
        GX_D1_IDXSC_CASE(8);
        GX_D1_IDXSC_CASE(9);
        GX_D1_IDXSC_CASE(10);
        GX_D1_IDXSC_CASE(11);
        GX_D1_IDXSC_CASE(12);
        GX_D1_IDXSC_CASE(13);
        GX_D1_IDXSC_CASE(14);
        GX_D1_IDXSC_CASE(15);
        GX_D1_IDXSC_CASE(16);
    }
#undef GX_D1_IDXSC_CASE

    int* sel_base = (int*)S.idx_sel_t;
    if (!w6c_idx::launch_idx_select_1blk<Spec>(
            S.aux_isc, nbmax, Spec::kIdxWidth, S.pos, sel_base, S.idx_nsel_t, T, 2056, s)) {
        for (int t = 0; t < T; ++t) {
            w4f_prod::launch_idx_select_cd<Spec>(
                S.aux_isc + (size_t)t * nbmax, nbmax, Spec::kIdxWidth, S.pos + t,
                sel_base + (size_t)t * 2056, S.idx_nsel_t + t, Pt[0].errflag, s);
        }
    }

    if (gx::v04::w2::v04_w2_sub(gx::v04::w2::kW2BitQsaAttn) &&
        gx::v04::w2::launch_v04_qsa_wmma<Spec>(
            Pt[0], T, S.qg, S.pos, sel_base, S.idx_nsel_t, 2056, S.qsa_part_b, S.attn_o,
            attn_o_q8, s)) {
        GXH(hipGetLastError());
        return true;
    }
    if (s50_fast::launch_qsa_attn_gqa8_s50<Spec>(
            Pt[0], T, S.qg, S.pos, sel_base, S.idx_nsel_t, 2056, S.qsa_part_b, S.attn_o,
            attn_o_q8, s)) {
        GXH(hipGetLastError());
        return true;
    }
    dim3 sq(Spec::kLocQHeads, kQsaSplits, T);
    if (w6c_idx::w6c_mask() & 8)
        w6c_idx::k_qsa_attn_split_sparse_w6c<Spec><<<sq, Spec::kQsaHeadDim, kQsaTile * (int)sizeof(float), s>>>(
            Pt[0], S.qg, S.pos, sel_base, S.idx_nsel_t, S.qsa_part_b);
    else
        k_qsa_attn_split_sparse_b<Spec><<<sq, Spec::kQsaHeadDim, kQsaTile * (int)sizeof(float), s>>>(
            Pt[0], S.qg, S.pos, sel_base, S.idx_nsel_t, S.qsa_part_b);
    k_qsa_attn_merge_d1<Spec><<<dim3(Spec::kLocQHeads, T), Spec::kQsaHeadDim, 0, s>>>(
        S.qsa_part_b, S.qg, S.attn_o, attn_o_q8);
    GXH(hipGetLastError());
    return true;
    }
}

// Roadmap v6 Phase 4 (§54, v0.2.1) + v0.3.5 M-RoPE: Multi-slot QSA block-4 ReLU indexer kernels (0 spills).
template <typename Spec>
__global__ void __launch_bounds__(128, 4)
k_idx_q_ms(MultiSlotDesc ms, float* __restrict__ q_t, const float* __restrict__ gamma,
           const int* __restrict__ pos_t) {
    GX_KACQ();
    static constexpr int kH = Spec::kIdxHeads;
    static constexpr int kD = Spec::kIdxDim;
    const int h = (int)blockIdx.x;
    const int tok = (int)blockIdx.y;
    const int t = (int)threadIdx.x;
    const int pos = pos_t[tok];
    const int sid = ms.slot_t[tok];
    const int rpos = pos + g_mrope_dev.slot_delta[sid];
    float* row = q_t + ((size_t)tok * kH + h) * kD;
    __shared__ float sm[kD];
    const float x = row[t];
    sm[t] = x * x;
    __syncthreads();
    for (int s = kD >> 1; s > 0; s >>= 1) { if (t < s) sm[t] += sm[t + s]; __syncthreads(); }
    const float r = rsqrtf(sm[0] * (1.0f / (float)kD) + kRmsEps);
    sm[t] = x * r * gamma[t];
    __syncthreads();
    if (t < (kNrot >> 1)) {
        const int i = t, j = t + (kNrot >> 1);
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = sm[i], b = sm[j];
        sm[i] = a * cs - b * sn;
        sm[j] = a * sn + b * cs;
    }
    __syncthreads();
    row[t] = sm[t];
}

template <typename Spec>
__global__ void __launch_bounds__(128, 4)
k_idx_k_append_ms(MultiSlotDesc ms, int isl, int idx_blocks, const float* __restrict__ ktmp_t,
                  const float* __restrict__ gamma, const int* __restrict__ pos_t) {
    GX_KACQ();
    static constexpr int kD = Spec::kIdxDim;
    const int tt = (int)blockIdx.x;
    const int t = (int)threadIdx.x;
    const int pos = pos_t[tt];
    const int sid = ms.slot_t[tt];
    const SlotDevState& st = ms.slots[sid];
    __half* pool = st.idx_pool + (size_t)isl * (size_t)(idx_blocks + 1) * kD;
    float* dead = st.idx_dead + (size_t)isl * kD;
    float* tail = st.idx_tail + (size_t)isl * 3 * kD;

    const float* kraw = ktmp_t + (size_t)tt * kD;
    const float v = __half2float(__float2half_rn(kraw[t]));
    const int pb = pos & 3;
    if (pos > 0 && pb < 3) {
        tail[pb * kD + t] = v;
        return;
    }
    const float s = (pos == 0)
                        ? (4.0f * v)
                        : (((tail[0 * kD + t] + tail[1 * kD + t]) + tail[2 * kD + t]) + v);
    const float mean = s * 0.25f;
    __shared__ float sm[kD];
    sm[t] = mean * mean;
    __syncthreads();
    for (int q = kD >> 1; q > 0; q >>= 1) { if (t < q) sm[t] += sm[t + q]; __syncthreads(); }
    const float r = rsqrtf(sm[0] * (1.0f / (float)kD) + kRmsEps);
    sm[t] = r * mean * gamma[t];
    __syncthreads();
    if (t < (kNrot >> 1)) {
        const int i = t, j = t + (kNrot >> 1);
        const int rp = (pos == 0)
                           ? 0
                           : gx::vis::mrope_idx_grp_pos(pos >> 2, i, g_mrope_dev.slot_delta[sid],
                                                        g_mrope_dev.slot_open[sid]);
        const float th = (float)rp * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = sm[i], b = sm[j];
        sm[i] = a * cs - b * sn;
        sm[j] = a * sn + b * cs;
    }
    __syncthreads();
    const int b = pos >> 2;
    pool[(size_t)b * kD + t] = __float2half(sm[t]);
    if (pos == 0) dead[t] = sm[t];
}

template <typename Spec>
__global__ void __launch_bounds__(128, 4)
k_idx_score_fast_ms(MultiSlotDesc ms, int isl, const float* __restrict__ q_t, int nbmax,
                    const int* __restrict__ pos_t, float* __restrict__ score_t) {
    GX_KACQ();
    static constexpr int kH = Spec::kIdxHeads;
    static constexpr int kD = Spec::kIdxDim;
    static_assert(kH == 4 && kD == 128, "k_idx_score_fast_ms expects 4 heads x 128 dim");

    const int tt = (int)blockIdx.y;
    const int n_kv = pos_t[tt] + 1;
    if (n_kv <= Spec::kIdxWidth) return;
    const int nb = (n_kv + 3) >> 2;
    const int bend = (nb < nbmax) ? nb : nbmax;

    const int sid = ms.slot_t[tt];
    const SlotDevState& st = ms.slots[sid];
    const __half* pool = st.idx_pool + (size_t)isl * (size_t)(nbmax + 1) * 128;
    const float* dead = st.idx_dead + (size_t)isl * 128;

    __shared__ float sq[4][129];
    __shared__ __align__(16) __half sk[32][136];
    const int tid = (int)threadIdx.x;
    const float* qt = q_t + (size_t)tt * (kH * kD);
    sq[0][tid] = qt[tid];
    sq[1][tid] = qt[128 + tid];
    sq[2][tid] = qt[256 + tid];
    sq[3][tid] = qt[384 + tid];
    __syncthreads();

    const int j = tid >> 2;
    const int h = tid & 3;
    const int stride_blk = (int)gridDim.x * 32;
    for (int b0 = (int)blockIdx.x * 32; b0 < bend; b0 += stride_blk) {
        const int nblk = (bend - b0 < 32) ? (bend - b0) : 32;
        const uint4* src = (const uint4*)(pool + (size_t)b0 * 128);
        const int nu4 = nblk * 16;
        for (int u = tid; u < nu4; u += 128) ((uint4*)sk[u >> 4])[u & 15] = src[u];
        __syncthreads();

        const int b = b0 + j;
        float r = 0.0f;
        bool part = false;
        const bool act = (j < nblk && b < bend);
        if (act) {
            part = (b == nb - 1) && ((n_kv & 3) != 0);
            float d = 0.0f;
            if (part) {
                for (int i = 0; i < 128; ++i) d = fmaf(sq[h][i], dead[i], d);
            } else {
                const __half* kk = sk[j];
                for (int i = 0; i < 128; ++i) d = fmaf(sq[h][i], __half2float(kk[i]), d);
            }
            r = fmaxf(d, 0.0f);
        }
        const float r1 = __shfl_down(r, 1);
        const float r2 = __shfl_down(r, 2);
        const float r3 = __shfl_down(r, 3);
        if (act && h == 0) {
            const float s = ((r + r1) + r2) + r3;
            score_t[(size_t)tt * nbmax + b] = part ? (s + 1e9f) : s;
        }
        __syncthreads();
    }
}

template <typename Spec>
static inline bool launch_qsa_idx_ms_b(Args* Pt, int T, const LayerAddr& A, BatchSpace& S,
                                       const MultiSlotDesc& ms, int L, hipStream_t s,
                                       gxi::BlockQ8_1* attn_o_q8 = nullptr,
                                       bool skip_qk_gemv = false) {
    if constexpr (Spec::kQsaHeadDim != 256 || Spec::kIdxHeads != 4 || Spec::kIdxDim != 128) {
        (void)Pt; (void)T; (void)A; (void)S; (void)ms; (void)L; (void)s; (void)attn_o_q8; (void)skip_qk_gemv;
        return false;
    } else {
    if (T < 2 || T > S.maxt || T > kMaxBatchSlots) return false;
    if (!A.idxq8.q || !A.idxk8.q) return false;
    if (!S.idx_q_t || !S.idx_ktmp_t || !S.idx_sel_t || !S.idx_nsel_t || !S.aux_isc) return false;
    if (Pt[0].idx_blocks <= 0) return false;

    const int qdim = Spec::kIdxHeads * Spec::kIdxDim;
    const int kdim = Spec::kIdxDim;
    const int isl = Spec::global_kv_slot(L);
    float* ktmp_L = S.idx_ktmp_t + (size_t)isl * (size_t)S.maxt * (size_t)kdim;

    if (!skip_qk_gemv) {
        if (!tq8_b(A.idxq8, S.mixed, S.idx_q_t, qdim, Spec::kEmbd, T, Spec::kEmbd, qdim, s))
            return false;
        if (!tq8_b(A.idxk8, S.mixed, ktmp_L, kdim, Spec::kEmbd, T, Spec::kEmbd, kdim, s))
            return false;
    }

    k_idx_q_ms<Spec><<<dim3(Spec::kIdxHeads, T), Spec::kIdxDim, 0, s>>>(
        ms, S.idx_q_t, (const float*)A.idx_qn, S.pos);
    k_idx_k_append_ms<Spec><<<T, Spec::kIdxDim, 0, s>>>(
        ms, isl, Pt[0].idx_blocks, ktmp_L, (const float*)A.idx_kn, S.pos);

    const int nbmax = Pt[0].idx_blocks > 0 ? Pt[0].idx_blocks : 1;
    const int sblk = ((nbmax + 31) / 32 < 768) ? ((nbmax + 31) / 32) : 768;
    const int g_sc = sblk > 0 ? sblk : 1;
    k_idx_score_fast_ms<Spec><<<dim3(g_sc, T), 128, 0, s>>>(
        ms, isl, S.idx_q_t, nbmax, S.pos, S.aux_isc);

    int* sel_base = (int*)S.idx_sel_t;
    if (!w6c_idx::launch_idx_select_1blk<Spec>(
            S.aux_isc, nbmax, Spec::kIdxWidth, S.pos, sel_base, S.idx_nsel_t, T, 2056, s)) {
        for (int t = 0; t < T; ++t) {
            w4f_prod::launch_idx_select_cd<Spec>(
                S.aux_isc + (size_t)t * nbmax, nbmax, Spec::kIdxWidth, S.pos + t,
                sel_base + (size_t)t * 2056, S.idx_nsel_t + t, Pt[0].errflag, s);
        }
    }

    if (s50_fast::launch_qsa_attn_gqa8_ms<Spec>(
            Pt[0], ms, isl, T, S.qg, S.pos, sel_base, S.idx_nsel_t, 2056, S.qsa_part_b, S.attn_o,
            attn_o_q8, s)) {
        GXH(hipGetLastError());
        return true;
    }
    return false;
    }
}

}  // namespace d1_batch
