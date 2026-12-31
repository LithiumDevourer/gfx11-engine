// src/kernels/decode_w6b_batch.hip — Roadmap v4 Phase 6 Wave 6B (rev6): Zero-ULP Verify-Cliff Overhaul
//
// Standing Rule #5 (`src/common/model_spec.hpp`): 100% parameterized on `Spec::*`
// (`gx::ActiveSpec`); zero hardcoded QFN literals; all TP>1 paths guarded with
// `if constexpr (Spec::kTP > 1)`.
//
// Included inside `namespace gx::tp2` in `src/kernels/tp2_batch.hip` right after
// `decode_d1_batch.hip`.
//
// Every optimization is 100% 0-ULP greedy bit-exact (`cos 1.00000000`), `0` spills,
// `0` dynamically-indexed local register arrays (preventing `AMDGPUPromoteAlloca` LDS
// explosion on `gfx1100`), and gated by `GX_W6B_MASK` (default 15 = 0x0F):
//   bit 0 (1):  Single-pass 32-col `k_hc_up_mix_q8_w6b<Spec, BITS, TB>` (`Spec::kEmbdSubBlocks`
//               blocks, 128-bit `gx_ld_nt_u4<true>`, 94% lane util, bank-free `sh_g[TB][4][32]`)
//               — eliminates `96x k_hc_mix_only_b` + `gate_t` traffic AND emits exact `S.mixed_q8`
//               in registers via `ibq_make_reg_warp` (0 extra launches!).
//   bit 1 (2):  Zero-LDS pre-quantized `BlockQ8_1` dense batched GEMVs (`S.mixed_q8`, `S.ssmo_q8`,
//               `S.attn_o_q8`) across `qkv8/agate8` (fused when same-DM16), `qg8/k8/v8` (fused),
//               `aout8/ssmout8 + AR`, and `shg8+shu8` SwiGLU (same & mixed DM16) — eliminates
//               per-block `ibq_make_warp`, dynamic LDS, and 6+ barriers per dense GEMV!
//   bit 2 (4):  Zero-dynamic-LDS 8-warp pre-quantized fused router (`k_router_fused_q8_w6b`,
//               `Spec::kNExperts >> 3` blocks x 256 threads: 1-pass parallel Top-K across ALL
//               `T=2..8`, exact 8-warp ascending `shg[t]`, O(1) LDS dedup, `-48` launches).
//   bit 3 (8):  Zero-LDS 2D expert-parallel `Q2_0` Routed MoE:
//                 - `k_moe_gu_q2_w6b` (2 rows/warp on `na==1`, `40 x maxu`, 2x less `mixed` L2)
//                 - `k_moe_down_q2_2d_w6b` (4 rows/warp on `na==1`, `80 x maxu`, 4x fewer WGs &
//                   4x less `hbuf` L2 traffic, `0 B` LDS, `0` barriers)
//                 - `k_gemv_comb_ar_2d_w6b` (fuses exact `down_part` combine into `shd8 + AR`!)
// (Note: rev5 claim/done `k_hc_rms_down_inj_w6b` was proven 2.5x slower in GPU time [20.2 vs 8.0 ms]
//  by `rocprofv3` due to grid-wide barrier serialization and permanently retired.)
#pragma once
#define GX_DECODE_W6B_BATCH_INCLUDED 1

namespace w6b_batch {

static inline int w6b_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_W6B_MASK");
        return e ? std::atoi(e) : 15;
    }();
    return v;
}

// Standalone helper: quantize `x[T][K]` -> `bq_t[T][K>>5]` (only used if Bit 1/2
// is enabled without Bit 0, e.g. isolated bisection or hook-mode `need_gate`).
__global__ void k_quant_q8_b(const float* __restrict__ x, gxi::BlockQ8_1* __restrict__ bq,
                             int64_t K, int64_t xstride) {
    GX_KACQ();
    const int64_t b = (int64_t)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t nb = K >> 5;
    if (b >= nb) return;
    gxi::ibq_make_warp(x + (int64_t)t * xstride + (b << 5), bq + (int64_t)t * nb + b, lane);
}

// ============================================================================
// Bit 0 (1): Fused `hc_up + hc_mix + mixed_q8` (`k_hc_up_mix_q8_w6b`)
// ============================================================================
template <typename Spec, int BITS, int TB>
__global__ void k_hc_up_mix_q8_w6b(const float* __restrict__ lo_t,
                                   const void* __restrict__ mat,
                                   const float* __restrict__ xn_t,
                                   float* __restrict__ mdst,
                                   gxi::BlockQ8_1* __restrict__ mixed_q8,
                                   float* __restrict__ host_mixed = nullptr) {
    GX_KACQ();
    static constexpr int kHc = Spec::kHc;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kD = Spec::kD;
    static constexpr int kLR = Spec::kLR;
    static constexpr int kLrB = Spec::kLrSubBlocks;               // 10 (QFN) / 8 (35B)
    static constexpr int kRpw = 32 / kLrB;                        // 3 (QFN) / 4 (35B)
    static constexpr int kActLanes = kRpw * kLrB;                 // 30 (QFN) / 32 (35B)
    static constexpr int kBlkPad = 36;                            // 16 B aligned, bank-free
    static constexpr float kInvHc = 1.0f / (float)kHc;
    static_assert(kHc == 4, "k_hc_up_mix_q8_w6b assumes kHc == 4");
    static_assert((kEmbd % 32) == 0, "k_hc_up_mix_q8_w6b assumes kEmbd % 32 == 0");
    static_assert(BITS == 8 || BITS == 4, "k_hc_up_mix_q8_w6b supports Q8_0 / Q4_0 HC");
    static_assert(TB >= 2 && TB <= kMaxT, "k_hc_up_mix_q8_w6b TB out of range");

    __shared__ __align__(16) float lo_s[TB * kLrB * kBlkPad];
    __shared__ float sh_g[TB][kHc][32];

    const int tid = (int)threadIdx.x;
    const int total_f4 = (TB * kLR) >> 2;
    for (int idx = tid; idx < total_f4; idx += 256) {
        const int elem = idx << 2;
        const int tb = elem / kLR;
        const int col = elem - tb * kLR;
        const int b_ld = col >> 5;
        const int off = col & 31;
        *(float4*)(lo_s + (tb * kLrB + b_ld) * kBlkPad + off) = *(const float4*)(lo_t + elem);
    }
    __syncthreads();

    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int rr = lane / kLrB;        // 0..kRpw-1
    const int b = lane - rr * kLrB;    // 0..kLrB-1
    const int base_lane = (lane < kActLanes) ? (rr * kLrB) : 0;
    const int d0 = (int)blockIdx.x * 32;

    const uint8_t* codes = (const uint8_t*)mat;
    const size_t cpr = (BITS == 8) ? (size_t)kLR : (size_t)(kLR / 2);
    const uint16_t* scales = (const uint16_t*)(codes + (size_t)kD * cpr);

#pragma unroll 1
    for (int base_row = warp * kRpw; base_row < 128; base_row += 8 * kRpw) {
        const int r_idx = base_row + rr;
        const bool active = (lane < kActLanes && r_idx < 128);
        const int c = r_idx >> 5;
        const int d_loc = r_idx & 31;
        const int64_t r = (int64_t)c * (int64_t)kEmbd + (int64_t)(d0 + d_loc);

        float s[TB];
#pragma unroll
        for (int tb = 0; tb < TB; ++tb) s[tb] = 0.0f;

        if (active) {
            const float sc = h2f(gx::gx_ld_nt_u16<true>(scales + (size_t)r * (size_t)kLrB + (size_t)b));
            if constexpr (kActLanes == 32) {
                // Qwen4-35B (kLrB=8, kRpw=4 -> active folds to true): roll the inner k loop with
                // scalar select (no runtime array indexing, GUARDRAILS §1.13) so AMDGPU's scheduler
                // never clusters all 8*TB ds_load_b128s simultaneously -> <= 80 VGPRs, 0 spills.
                int lo_b = b * kBlkPad;
                asm volatile("" : "+v"(lo_b));
                if constexpr (BITS == 8) {
                    const uint8_t* cp = codes + (size_t)r * cpr + (size_t)b * 32u;
                    const uint4 c0 = gx::gx_ld_nt_u4<true>(cp + 0);
                    const uint4 c1 = gx::gx_ld_nt_u4<true>(cp + 16);
#pragma unroll 1
                    for (int k = 0; k < 8; ++k) {
                        const uint32_t lo_w = (k & 2) ? ((k & 1) ? c0.w : c0.z) : ((k & 1) ? c0.y : c0.x);
                        const uint32_t hi_w = (k & 2) ? ((k & 1) ? c1.w : c1.z) : ((k & 1) ? c1.y : c1.x);
                        const uint32_t w = (k & 4) ? hi_w : lo_w;
                        const float w0 = sc * (float)(int8_t)(w & 0xFFu);
                        const float w1 = sc * (float)(int8_t)((w >> 8) & 0xFFu);
                        const float w2 = sc * (float)(int8_t)((w >> 16) & 0xFFu);
                        const float w3 = sc * (float)(int8_t)((w >> 24) & 0xFFu);
                        const int off_k = lo_b + (k << 2);
#pragma unroll
                        for (int tb = 0; tb < TB; ++tb) {
                            const float4 xv =
                                *(const float4*)(lo_s + tb * (kLrB * kBlkPad) + off_k);
                            float st = s[tb];
                            st = fmaf(w0, xv.x, st);
                            st = fmaf(w1, xv.y, st);
                            st = fmaf(w2, xv.z, st);
                            st = fmaf(w3, xv.w, st);
                            s[tb] = st;
                        }
                    }
                } else {
                    const uint4 w = gx::gx_ld_nt_u4<true>(codes + (size_t)r * cpr + (size_t)b * 16u);
#pragma unroll 1
                    for (int k = 0; k < 4; ++k) {
                        const uint32_t wk = (k & 2) ? ((k & 1) ? w.w : w.z) : ((k & 1) ? w.y : w.x);
#pragma unroll 1
                        for (int j = 0; j < 4; ++j) {
                            const uint32_t q = (wk >> (8 * j)) & 0xFFu;
                            const float w0 = sc * (float)((int)(q & 0xFu) - 8);
                            const float w1 = sc * (float)((int)(q >> 4) - 8);
                            const int off_kj = lo_b + k * 4 + j;
#pragma unroll
                            for (int tb = 0; tb < TB; ++tb) {
                                const float* xp = lo_s + tb * (kLrB * kBlkPad) + off_kj;
                                s[tb] = fmaf(w0, xp[0], s[tb]);
                                s[tb] = fmaf(w1, xp[16], s[tb]);
                            }
                        }
                    }
                }
            } else if constexpr (BITS == 8) {
                // §50.5 Probe #3: rolled k=0..7 + ternary select drops QFN k_hc_up_mix_q8_w6b 144 -> 72 VGPR (0 spill/priv!)
                const uint8_t* cp = codes + (size_t)r * cpr + (size_t)b * 32u;
                const uint4 c0 = gx::gx_ld_nt_u4<true>(cp + 0);
                const uint4 c1 = gx::gx_ld_nt_u4<true>(cp + 16);
#pragma unroll 1
                for (int k = 0; k < 8; ++k) {
                    const uint32_t w = (k < 4) ? ((k < 2) ? ((k == 0) ? c0.x : c0.y) : ((k == 2) ? c0.z : c0.w))
                                               : ((k < 6) ? ((k == 4) ? c1.x : c1.y) : ((k == 6) ? c1.z : c1.w));
                    const float w0 = sc * (float)(int8_t)(w & 0xFFu);
                    const float w1 = sc * (float)(int8_t)((w >> 8) & 0xFFu);
                    const float w2 = sc * (float)(int8_t)((w >> 16) & 0xFFu);
                    const float w3 = sc * (float)(int8_t)((w >> 24) & 0xFFu);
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
                const uint4 w = gx::gx_ld_nt_u4<true>(codes + (size_t)r * cpr + (size_t)b * 16u);
                const uint32_t wv[4] = {w.x, w.y, w.z, w.w};
#pragma unroll
                for (int k = 0; k < 4; ++k) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const float w0 = sc * (float)((int)((wv[k] >> (8 * j)) & 0xFu) - 8);
                        const float w1 = sc * (float)((int)((wv[k] >> (8 * j + 4)) & 0xFu) - 8);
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

#pragma unroll
        for (int tb = 0; tb < TB; ++tb) {
            float acc = 0.0f;
#pragma unroll
            for (int i = 0; i < kLrB; ++i) acc += __shfl(s[tb], base_lane + i, 32);
            if (b == 0 && active) sh_g[tb][c][d_loc] = acc;
        }
    }
    __syncthreads();

    for (int tb = warp; tb < TB; tb += 8) {
        const int d = d0 + lane;
        const float* xnt = xn_t + (size_t)tb * kD;
        float m = 0.0f;
#pragma unroll
        for (int cc = 0; cc < kHc; ++cc) {
            m += xnt[(size_t)cc * kEmbd + d] * sigm_f(sh_g[tb][cc][lane]);
        }
        const float mv = kInvHc * m;
        mdst[(size_t)tb * kEmbd + d] = mv;
        if (host_mixed) {
            __builtin_nontemporal_store(mv, host_mixed + (size_t)tb * kEmbd + d);
        }
        if (mixed_q8) {
            gxi::ibq_make_reg_warp(
                mv, mixed_q8 + (size_t)tb * (size_t)(kEmbd >> 5) + (int)blockIdx.x, lane);
        }
    }
    if (host_mixed) __threadfence_system();
}

template <typename Spec, int BITS>
static inline void launch_hc_read_w6b_bits(const Args* Pt, int T, const LayerAddr& A, int site,
                                           const BatchSpace& S, float* mdst, hipStream_t s,
                                           bool* out_has_q8,
                                           float* host_mixed = nullptr,
                                           bool* out_mirrored = nullptr) {
    (void)Pt;
    const int m = w6b_mask();
    const float* gamma = (const float*)A.hc_norm[site];
    const uint16_t* injw = (const uint16_t*)A.hc_inj[site];
    const void* wdown = A.hc_down[site];
    const void* wup = A.hc_up[site];
    gxi::BlockQ8_1* mq8 = ((m & 6) && S.mixed_q8) ? S.mixed_q8 : nullptr;

    // §50.1 Pass 3: Unified Split-K A8 HC skips k_hc_rms_b completely (0 new VRAM reusing S.hc_xn)!
    if constexpr (BITS == 8) {
        bool a8_done = false;
#define GX_S50_HCA8(N)                                                                           \
        case N: if constexpr (kMaxT >= (N)) { a8_done = s50_fast::launch_hc_read_b_a8_s50<Spec, N>(\
            S.R, A, site, S.hc_xn, mdst, mq8, S.inject, S.rs_t, s); } break
        switch (T) {
            GX_S50_HCA8(2);  GX_S50_HCA8(3);  GX_S50_HCA8(4);  GX_S50_HCA8(5);
            GX_S50_HCA8(6);  GX_S50_HCA8(7);  GX_S50_HCA8(8);  GX_S50_HCA8(9);
            GX_S50_HCA8(10); GX_S50_HCA8(11); GX_S50_HCA8(12); GX_S50_HCA8(13);
            GX_S50_HCA8(14); GX_S50_HCA8(15); GX_S50_HCA8(16);
        }
#undef GX_S50_HCA8
        if (a8_done) {
            if (out_has_q8) *out_has_q8 = (mq8 != nullptr);
            return;
        }
    }
    // Proven fastest FP32 HC Phase 1+2 (zero grid-wide barrier): k_hc_rms_b + k_hc_down_inj_b
    k_hc_rms_b<<<dim3(Spec::kHc, T), 256, 0, s>>>(S.R, gamma, S.hc_xn, S.rs_t, nullptr);

#define GX_W6B_HC_CASE(N)                                                                        \
    case N:                                                                                      \
        if constexpr ((N) <= 8 || (BITS == 8 && kMaxT >= (N))) {                                 \
            w4j_batch::k_hc_down_inj_b<Spec, BITS, N><<<Spec::kHc * N + Spec::kLR, 256, 0, s>>>( \
                S.hc_xn, injw, wdown, S.lo_t, S.inject);                                         \
            k_hc_up_mix_q8_w6b<Spec, BITS, N><<<Spec::kEmbdSubBlocks, 256, 0, s>>>(              \
                S.lo_t, wup, S.hc_xn, mdst, mq8, host_mixed);                                    \
            if (out_mirrored) *out_mirrored = (host_mixed != nullptr);                           \
        }                                                                                        \
        break
    switch (T) {
        GX_W6B_HC_CASE(2);
        GX_W6B_HC_CASE(3);
        GX_W6B_HC_CASE(4);
        GX_W6B_HC_CASE(5);
        GX_W6B_HC_CASE(6);
        GX_W6B_HC_CASE(7);
        GX_W6B_HC_CASE(8);
        GX_W6B_HC_CASE(9);
        GX_W6B_HC_CASE(10);
        GX_W6B_HC_CASE(11);
        GX_W6B_HC_CASE(12);
        GX_W6B_HC_CASE(13);
        GX_W6B_HC_CASE(14);
        GX_W6B_HC_CASE(15);
        GX_W6B_HC_CASE(16);
    }
#undef GX_W6B_HC_CASE

    if (out_has_q8) *out_has_q8 = (mq8 != nullptr);
}

template <typename Spec>
static inline bool launch_hc_read_w6b(const Args* Pt, int T, const LayerAddr& A, int site,
                                      const BatchSpace& S, float* mdst, hipStream_t s,
                                      bool* out_has_q8,
                                      float* host_mixed = nullptr,
                                      bool* out_mirrored = nullptr) {
    if (!(w6b_mask() & 1)) return false;
    if (!(d1_batch::d1_mask() & 2)) return false;
    if (!w4j_batch::w4j_bhc_enabled()) return false;
    if (T < 2 || T > kMaxT) return false;
    const int hcq = Pt[0].hc_quant;
    if (hcq != 8 && hcq != 4) return false;
    if (T > 8 && hcq != 8) return false;
    if (hcq == 8 && (gx::s4_mask() & 4) && S.hc_xn_q8) return false;
    if (!A.hc_down[site] || !A.hc_up[site]) return false;
    if (A.hcd8[site].dm16 == 12 || A.hcu8[site].dm16 == 12) return false;
    if (hcq == 8)
        launch_hc_read_w6b_bits<Spec, 8>(Pt, T, A, site, S, mdst, s, out_has_q8, host_mixed, out_mirrored);
    else
        launch_hc_read_w6b_bits<Spec, 4>(Pt, T, A, site, S, mdst, s, out_has_q8, host_mixed, out_mirrored);
    return true;
}

// ============================================================================
// Bit 1 (2): Zero-LDS Pre-Quantized `BlockQ8_1` Batched Dense GEMVs
// ============================================================================
template <int DM16, int TB, bool NT = false>
GXK void w6b_dot_q8_row(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                        const gxi::BlockQ8_1* __restrict__ bq_t, int64_t row, int64_t M,
                        int64_t K, int lane, float* acc) {
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    const int64_t nb = K >> 5;
    if constexpr (DM16 == 0 || DM16 == 1) {
        const int64_t ng = K >> 4;
        const int64_t nd = DM16 ? ng : nb;
        const int8_t* wrow = (const int8_t*)Wq + row * K;
        const float2* drow = (const float2*)Wdm + row * nd;
        const int half = (lane & 1) << 4;
        const int nb32 = (int)nb;
        int64_t g = lane;
        if constexpr (NT && DM16 == 0 && TB <= 8) {
            for (; g + 32 < ng; g += 64) {
                const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + ((g +  0) << 4));
                const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + ((g + 32) << 4));
                const int bl0 = (int)((g +  0) >> 1);
                const int bl1 = (int)((g + 32) >> 1);
                const float2 dm0 = drow[bl0];
                const float2 dm1 = drow[bl1];
                const auto step = [&](const uint4& w, const float2& dm, int bl) {
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        const gxi::BlockQ8_1& bk = bq_t[t * nb32 + bl];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w.w, (int)qx.w, a);
                        const float sy = half ? bk.sy1 : bk.sy0;
                        acc[t] = fmaf(dm.x * bk.d, (float)a, acc[t]) - dm.y * (bk.d * sy);
                    }
                };
                step(w0, dm0, bl0); step(w1, dm1, bl1);
            }
        }
        for (; g < ng; g += 32) {
            const int bl = (int)(g >> 1);
            const uint4 w = gx::gx_ld_nt_u4<NT>(wrow + (g << 4));
            const float2 dm = drow[DM16 ? g : bl];
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk = bq_t[t * nb32 + bl];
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
        // §50.1 Pass 3 Q8H16 (34 B/32): block-uniform SWZ on K==2048 + raw-u16 split-load NT.
        const int64_t ng = K >> 4;
        const int8_t* wrow = (const int8_t*)Wq + row * K;
        const uint16_t* drow = (const uint16_t*)Wdm + row * nb;
        const int half = (lane & 1) << 4;
        const int nb32 = (int)nb;
        const int swz = (K == 2048) ? (((int)(row >> 3) & 3) << 5) : 0;
        int64_t g = lane;
        if constexpr (TB <= 5) {
            for (; g + 96 < ng; g += 128) {
                const int64_t g0 = (K == 2048) ? ((g +  0 + swz) & 127) : (g +  0);
                const int64_t g1 = (K == 2048) ? ((g + 32 + swz) & 127) : (g + 32);
                const int64_t g2 = (K == 2048) ? ((g + 64 + swz) & 127) : (g + 64);
                const int64_t g3 = (K == 2048) ? ((g + 96 + swz) & 127) : (g + 96);
                const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + (g0 << 4));
                const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + (g1 << 4));
                const uint4 w2 = gx::gx_ld_nt_u4<true>(wrow + (g2 << 4));
                const uint4 w3 = gx::gx_ld_nt_u4<true>(wrow + (g3 << 4));
                const uint16_t d0 = drow[g0 >> 1];
                const uint16_t d1 = drow[g1 >> 1];
                const uint16_t d2 = drow[g2 >> 1];
                const uint16_t d3 = drow[g3 >> 1];
                const auto step = [&](const uint4& w, uint16_t dh, int bl) {
                    const float d = gxi::cmp_h2f(dh);
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        const gxi::BlockQ8_1& bk = bq_t[t * nb32 + bl];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w.w, (int)qx.w, a);
                        acc[t] = fmaf(d * bk.d, (float)a, acc[t]);
                    }
                };
                step(w0, d0, (int)(g0 >> 1)); step(w1, d1, (int)(g1 >> 1));
                step(w2, d2, (int)(g2 >> 1)); step(w3, d3, (int)(g3 >> 1));
            }
        } else if constexpr (TB <= 8) {
            for (; g + 32 < ng; g += 64) {
                const int64_t g0 = (K == 2048) ? ((g +  0 + swz) & 127) : (g +  0);
                const int64_t g1 = (K == 2048) ? ((g + 32 + swz) & 127) : (g + 32);
                const uint4 w0 = gx::gx_ld_nt_u4<true>(wrow + (g0 << 4));
                const uint4 w1 = gx::gx_ld_nt_u4<true>(wrow + (g1 << 4));
                const uint16_t d0 = drow[g0 >> 1];
                const uint16_t d1 = drow[g1 >> 1];
                const auto step = [&](const uint4& w, uint16_t dh, int bl) {
                    const float d = gxi::cmp_h2f(dh);
#pragma unroll
                    for (int t = 0; t < TB; ++t) {
                        const gxi::BlockQ8_1& bk = bq_t[t * nb32 + bl];
                        const uint4 qx = *(const uint4*)(bk.qs + half);
                        int a = gxi::sdot4((int)w.x, (int)qx.x, 0);
                        a = gxi::sdot4((int)w.y, (int)qx.y, a);
                        a = gxi::sdot4((int)w.z, (int)qx.z, a);
                        a = gxi::sdot4((int)w.w, (int)qx.w, a);
                        acc[t] = fmaf(d * bk.d, (float)a, acc[t]);
                    }
                };
                step(w0, d0, (int)(g0 >> 1)); step(w1, d1, (int)(g1 >> 1));
            }
        }
        for (; g < ng; g += 32) {
            const int64_t gi = (K == 2048) ? ((g + swz) & 127) : g;
            const uint4 w = gx::gx_ld_nt_u4<true>(wrow + (gi << 4));
            const int bl = (int)(gi >> 1);
            const float d = gxi::cmp_h2f(drow[bl]);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk = bq_t[t * nb32 + bl];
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
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 w = *(const uint4*)(wrow + (b << 4));
            const float2 dm = drow[b];
            const int wl0 = (int)(w.x & 0x0F0F0F0Fu), wl1 = (int)(w.y & 0x0F0F0F0Fu);
            const int wl2 = (int)(w.z & 0x0F0F0F0Fu), wl3 = (int)(w.w & 0x0F0F0F0Fu);
            const int wh0 = (int)((w.x >> 4) & 0x0F0F0F0Fu), wh1 = (int)((w.y >> 4) & 0x0F0F0F0Fu);
            const int wh2 = (int)((w.z >> 4) & 0x0F0F0F0Fu), wh3 = (int)((w.w >> 4) & 0x0F0F0F0Fu);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk = bq_t[(size_t)t * (size_t)nb + (size_t)b];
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
        for (int64_t b = lane; b < nb; b += 32) {
            compact_b_dot1<DM16, TB>(Wq, Wdm, bq_t + b, (int)nb, row, b, nb, M, K, acc);
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = gxi::warp_red(acc[t]);
}

template <int DM16, int TB>
__global__ void __launch_bounds__(256, (DM16 == 10 && TB <= 8) ? 4 : 2) k_gemv_q8_w6b(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                              const gxi::BlockQ8_1* __restrict__ bq_t, float* __restrict__ y,
                              int64_t M, int64_t K, int64_t ystride) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    float acc[TB];
    if constexpr (TB >= 9 && (DM16 == 10 || DM16 == 0)) {
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][16];
        s50_fast::s50_dot_q8_ktile<DM16, TB>(Wq, Wdm, bq_t, row, M, K, tid, lane, (int)blockIdx.x, sh_bq, acc);
    } else {
        if (row >= M) return;
        w6b_dot_q8_row<DM16, TB>(Wq, Wdm, bq_t, row, M, K, lane, acc);
    }
    if (row < M && lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) y[(int64_t)t * ystride + row] = acc[t];
    }
}

template <int TB>
static inline bool launch_gemv_q8_tb(const I8Mat& m, const gxi::BlockQ8_1* bq_t, float* y,
                                     int64_t M, int64_t K, int64_t ystride, hipStream_t s) {
    if (!m.q || !m.dm || !bq_t || m.dm16 == 3 || m.dm16 == 12 || (K & 63) != 0) return false;
#define GX_W6B_GQ8(D)                                                                            \
    case D:                                                                                      \
        if constexpr (TB <= 8 || (D) == 0 || (D) == 10) {                                        \
            k_gemv_q8_w6b<D, TB><<<grd(M, 8), 256, 0, s>>>(m.q, m.dm, bq_t, y, M, K, ystride);   \
            GXH(hipGetLastError());                                                              \
            return true;                                                                         \
        }                                                                                        \
        return false
    switch (m.dm16) {
        GX_W6B_GQ8(0); GX_W6B_GQ8(1); GX_W6B_GQ8(2);
        GX_W6B_GQ8(4); GX_W6B_GQ8(5); GX_W6B_GQ8(6);
        GX_W6B_GQ8(7); GX_W6B_GQ8(8); GX_W6B_GQ8(9); GX_W6B_GQ8(10);
        default: return false;
    }
#undef GX_W6B_GQ8
}

static inline bool launch_gemv_q8_w6b(const I8Mat& m, const gxi::BlockQ8_1* bq_t, float* y,
                                      int64_t M, int64_t K, int T, int64_t ystride,
                                      hipStream_t s) {
    if (!(w6b_mask() & 2) || bt_seq_mode() || !bq_t || T < 2) return false;
    if (T > kMaxT) {
        const int lim = (m.dm16 == 0 || m.dm16 == 10) ? kMaxT : 8;
        const int c = (T == lim + 1) ? (lim / 2 + 1) : lim;
        const int64_t nb = K >> 5;
        return launch_gemv_q8_w6b(m, bq_t, y, M, K, c, ystride, s) &&
               launch_gemv_q8_w6b(m, bq_t + (size_t)c * (size_t)nb,
                                  y + (size_t)c * (size_t)ystride, M, K, T - c, ystride, s);
    }
    switch (T) {
        case 2: return launch_gemv_q8_tb<2>(m, bq_t, y, M, K, ystride, s);
        case 3: return launch_gemv_q8_tb<3>(m, bq_t, y, M, K, ystride, s);
        case 4: return launch_gemv_q8_tb<4>(m, bq_t, y, M, K, ystride, s);
        case 5: return launch_gemv_q8_tb<5>(m, bq_t, y, M, K, ystride, s);
        case 6: return launch_gemv_q8_tb<6>(m, bq_t, y, M, K, ystride, s);
        case 7: return launch_gemv_q8_tb<7>(m, bq_t, y, M, K, ystride, s);
        case 8: return launch_gemv_q8_tb<8>(m, bq_t, y, M, K, ystride, s);
        case 9: if constexpr (kMaxT >= 9) { return launch_gemv_q8_tb<9>(m, bq_t, y, M, K, ystride, s); } break;
        case 10: if constexpr (kMaxT >= 10) { return launch_gemv_q8_tb<10>(m, bq_t, y, M, K, ystride, s); } break;
        case 11: if constexpr (kMaxT >= 11) { return launch_gemv_q8_tb<11>(m, bq_t, y, M, K, ystride, s); } break;
        case 12: if constexpr (kMaxT >= 12) { return launch_gemv_q8_tb<12>(m, bq_t, y, M, K, ystride, s); } break;
        case 13: if constexpr (kMaxT >= 13) { return launch_gemv_q8_tb<13>(m, bq_t, y, M, K, ystride, s); } break;
        case 14: if constexpr (kMaxT >= 14) { return launch_gemv_q8_tb<14>(m, bq_t, y, M, K, ystride, s); } break;
        case 15: if constexpr (kMaxT >= 15) { return launch_gemv_q8_tb<15>(m, bq_t, y, M, K, ystride, s); } break;
        case 16: if constexpr (kMaxT >= 16) { return launch_gemv_q8_tb<16>(m, bq_t, y, M, K, ystride, s); } break;
        default: return false;
    }
}

template <typename Spec, int DM16, int TB, bool ALL_QKV>
__global__ void __launch_bounds__(256, (DM16 == 10 && TB <= 8) ? 4 : 2) k_qsa_qkv_fused_q8_w6b(const void* __restrict__ qg_q,
                                       const void* __restrict__ qg_dm,
                                       const void* __restrict__ k_q,
                                       const void* __restrict__ k_dm,
                                       const void* __restrict__ v_q,
                                       const void* __restrict__ v_dm,
                                       const gxi::BlockQ8_1* __restrict__ bq_t,
                                       float* __restrict__ qg_t,
                                       float* __restrict__ kv_t) {
    GX_KACQ();
    static constexpr int kKvW = Spec::kLocKvHeads * Spec::kQsaHeadDim;
    static constexpr int kBqEnd = ALL_QKV ? (Spec::kQsaQLoc >> 3) : 0;
    static constexpr int kBkEnd = kBqEnd + (kKvW >> 3);
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int bx = (int)blockIdx.x;
    const bool is_q = ALL_QKV && (bx < kBqEnd);
    const bool is_k = (!is_q) && (bx < kBkEnd);
    const void* Wq = is_q ? qg_q : (is_k ? k_q : v_q);
    const void* Wdm = is_q ? qg_dm : (is_k ? k_dm : v_dm);
    const int64_t M = is_q ? (int64_t)Spec::kQsaQLoc : (int64_t)kKvW;
    const int row_blk = is_q ? bx : (is_k ? (bx - kBqEnd) : (bx - kBkEnd));
    const int64_t row = (int64_t)row_blk * 8 + wid;
    float acc[TB];
    if constexpr (TB >= 9 && (DM16 == 10 || DM16 == 0)) {
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][16];
        s50_fast::s50_dot_q8_ktile<DM16, TB>(Wq, Wdm, bq_t, row, M, Spec::kEmbd, (int)threadIdx.x, lane, row_blk, sh_bq, acc);
    } else if constexpr (DM16 == 10 && TB <= 8 && Spec::kEmbd == 2048) {
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][32];
        s50_fast::s50_dot_q8_lds32<TB>(Wq, Wdm, bq_t, row, M, Spec::kEmbd, (int)threadIdx.x, lane, row_blk, sh_bq, acc);
    } else {
        if (row >= M) return;
        w6b_dot_q8_row<DM16, TB>(Wq, Wdm, bq_t, row, M, Spec::kEmbd, lane, acc);
    }
    if (row < M && lane == 0) {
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
static inline int launch_qsa_qkv_q8_tb(const LayerAddr& A, const gxi::BlockQ8_1* bq_t,
                                       float* qg_t, float* kv_t, hipStream_t s) {
    static constexpr int kKvW = Spec::kLocKvHeads * Spec::kQsaHeadDim;
    const int blocks = ALL_QKV ? ((Spec::kQsaQLoc + 2 * kKvW) >> 3) : ((2 * kKvW) >> 3);
#define GX_W6B_QSA_DM(D)                                                                         \
    case D:                                                                                      \
        if constexpr (TB <= 8 || (D) == 0 || (D) == 10) {                                        \
            k_qsa_qkv_fused_q8_w6b<Spec, D, TB, ALL_QKV><<<blocks, 256, 0, s>>>(                 \
                A.qg8.q, A.qg8.dm, A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, qg_t, kv_t);          \
            GXH(hipGetLastError());                                                              \
            return ALL_QKV ? 2 : 1;                                                              \
        }                                                                                        \
        return 0
    switch (A.k8.dm16) {
        GX_W6B_QSA_DM(0); GX_W6B_QSA_DM(1); GX_W6B_QSA_DM(2);
        GX_W6B_QSA_DM(4); GX_W6B_QSA_DM(5); GX_W6B_QSA_DM(6);
        GX_W6B_QSA_DM(7); GX_W6B_QSA_DM(8); GX_W6B_QSA_DM(9); GX_W6B_QSA_DM(10);
        default: return 0;
    }
#undef GX_W6B_QSA_DM
}

template <typename Spec>
static inline int launch_qsa_qkv_fused_q8_w6b(const LayerAddr& A, int T,
                                              const gxi::BlockQ8_1* bq_t, float* qg_t,
                                              float* kv_t, hipStream_t s) {
    if (!(w6b_mask() & 2) || !(d1_batch::d1_mask() & 4) || bt_seq_mode() || !bq_t) return 0;
    if (T < 2 || (Spec::kEmbd & 63) != 0) return 0;
    if (!A.k8.q || !A.k8.dm || !A.v8.q || !A.v8.dm) return 0;
    if (A.k8.dm16 != A.v8.dm16 || A.k8.dm16 == 3 || A.k8.dm16 == 12) return 0;
    if (T > kMaxT) {
        const bool all_c = (A.qg8.q && A.qg8.dm && A.qg8.dm16 == A.k8.dm16);
        const int lim = (all_c && (A.k8.dm16 == 0 || A.k8.dm16 == 10)) ? kMaxT : 8;
        const int c = (T == lim + 1) ? (lim / 2 + 1) : lim;
        const size_t nb = (size_t)(Spec::kEmbd >> 5);
        const size_t kv_str = (size_t)(2 * Spec::kLocKvHeads * Spec::kQsaHeadDim);
        const int rc0 = launch_qsa_qkv_fused_q8_w6b<Spec>(A, c, bq_t, qg_t, kv_t, s);
        if (rc0 == 0) return 0;
        const int rc1 = launch_qsa_qkv_fused_q8_w6b<Spec>(
            A, T - c, bq_t + (size_t)c * nb, qg_t + (size_t)c * (size_t)Spec::kQsaQLoc,
            kv_t + (size_t)c * kv_str, s);
        return (rc1 == rc0) ? rc0 : 0;
    }
    const bool all = (A.qg8.q && A.qg8.dm && A.qg8.dm16 == A.k8.dm16);
    if (all) {
        switch (T) {
            case 2: return launch_qsa_qkv_q8_tb<Spec, 2, true>(A, bq_t, qg_t, kv_t, s);
            case 3: return launch_qsa_qkv_q8_tb<Spec, 3, true>(A, bq_t, qg_t, kv_t, s);
            case 4: return launch_qsa_qkv_q8_tb<Spec, 4, true>(A, bq_t, qg_t, kv_t, s);
            case 5: return launch_qsa_qkv_q8_tb<Spec, 5, true>(A, bq_t, qg_t, kv_t, s);
            case 6: return launch_qsa_qkv_q8_tb<Spec, 6, true>(A, bq_t, qg_t, kv_t, s);
            case 7: return launch_qsa_qkv_q8_tb<Spec, 7, true>(A, bq_t, qg_t, kv_t, s);
            case 8: return launch_qsa_qkv_q8_tb<Spec, 8, true>(A, bq_t, qg_t, kv_t, s);
            case 9: if constexpr (kMaxT >= 9) { return launch_qsa_qkv_q8_tb<Spec, 9, true>(A, bq_t, qg_t, kv_t, s); } break;
            case 10: if constexpr (kMaxT >= 10) { return launch_qsa_qkv_q8_tb<Spec, 10, true>(A, bq_t, qg_t, kv_t, s); } break;
            case 11: if constexpr (kMaxT >= 11) { return launch_qsa_qkv_q8_tb<Spec, 11, true>(A, bq_t, qg_t, kv_t, s); } break;
            case 12: if constexpr (kMaxT >= 12) { return launch_qsa_qkv_q8_tb<Spec, 12, true>(A, bq_t, qg_t, kv_t, s); } break;
            case 13: if constexpr (kMaxT >= 13) { return launch_qsa_qkv_q8_tb<Spec, 13, true>(A, bq_t, qg_t, kv_t, s); } break;
            case 14: if constexpr (kMaxT >= 14) { return launch_qsa_qkv_q8_tb<Spec, 14, true>(A, bq_t, qg_t, kv_t, s); } break;
            case 15: if constexpr (kMaxT >= 15) { return launch_qsa_qkv_q8_tb<Spec, 15, true>(A, bq_t, qg_t, kv_t, s); } break;
            case 16: if constexpr (kMaxT >= 16) { return launch_qsa_qkv_q8_tb<Spec, 16, true>(A, bq_t, qg_t, kv_t, s); } break;
            default: return 0;
        }
    }
    switch (T) {
        case 2: return launch_qsa_qkv_q8_tb<Spec, 2, false>(A, bq_t, qg_t, kv_t, s);
        case 3: return launch_qsa_qkv_q8_tb<Spec, 3, false>(A, bq_t, qg_t, kv_t, s);
        case 4: return launch_qsa_qkv_q8_tb<Spec, 4, false>(A, bq_t, qg_t, kv_t, s);
        case 5: return launch_qsa_qkv_q8_tb<Spec, 5, false>(A, bq_t, qg_t, kv_t, s);
        case 6: return launch_qsa_qkv_q8_tb<Spec, 6, false>(A, bq_t, qg_t, kv_t, s);
        case 7: return launch_qsa_qkv_q8_tb<Spec, 7, false>(A, bq_t, qg_t, kv_t, s);
        case 8: return launch_qsa_qkv_q8_tb<Spec, 8, false>(A, bq_t, qg_t, kv_t, s);
        default: return 0;
    }
}

template <typename Spec, int DM16, int TB>
__global__ void __launch_bounds__(256, (DM16 == 10 && TB <= 8) ? 4 : 2) k_gdn_qkv_gate_q8_w6b(const void* __restrict__ qkv_q,
                                      const void* __restrict__ qkv_dm,
                                      const void* __restrict__ gate_q,
                                      const void* __restrict__ gate_dm,
                                      const gxi::BlockQ8_1* __restrict__ bq_t,
                                      float* __restrict__ qkv_out,
                                      float* __restrict__ gate_out) {
    GX_KACQ();
    static constexpr int64_t kQkvM = Spec::kGdnQkvLoc;
    static constexpr int64_t kGateM = Spec::kGdnGateLoc;
    static constexpr int kQkvBlks = (int)(kQkvM >> 3);
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int bx = (int)blockIdx.x;
    const bool is_qkv = (bx < kQkvBlks);
    const void* Wq = is_qkv ? qkv_q : gate_q;
    const void* Wdm = is_qkv ? qkv_dm : gate_dm;
    const int64_t M = is_qkv ? kQkvM : kGateM;
    const int row_blk = is_qkv ? bx : (bx - kQkvBlks);
    const int64_t row = (int64_t)row_blk * 8 + wid;
    float acc[TB];
    if constexpr (TB >= 9 && (DM16 == 10 || DM16 == 0)) {
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][16];
        s50_fast::s50_dot_q8_ktile<DM16, TB>(Wq, Wdm, bq_t, row, M, Spec::kEmbd, (int)threadIdx.x, lane, row_blk, sh_bq, acc);
    } else if constexpr (DM16 == 10 && TB <= 8 && Spec::kEmbd == 2048) {
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][32];
        s50_fast::s50_dot_q8_lds32<TB>(Wq, Wdm, bq_t, row, M, Spec::kEmbd, (int)threadIdx.x, lane, row_blk, sh_bq, acc);
    } else {
        if (row >= M) return;
        w6b_dot_q8_row<DM16, TB>(Wq, Wdm, bq_t, row, M, Spec::kEmbd, lane, acc);
    }
    if (row < M && lane == 0) {
        if (is_qkv) {
#pragma unroll
            for (int t = 0; t < TB; ++t) qkv_out[(int64_t)t * kQkvM + row] = acc[t];
        } else {
#pragma unroll
            for (int t = 0; t < TB; ++t) gate_out[(int64_t)t * kGateM + row] = acc[t];
        }
    }
}

template <typename Spec, int TB>
static inline bool launch_gdn_qkv_gate_q8_tb(const LayerAddr& A, const gxi::BlockQ8_1* bq_t,
                                             float* qkv_out, float* gate_out, hipStream_t s) {
    const int blocks = (Spec::kGdnQkvLoc + Spec::kGdnGateLoc) >> 3;
#define GX_W6B_GDN_Q8(D)                                                                         \
    case D:                                                                                      \
        if constexpr (TB <= 8 || (D) == 0 || (D) == 10) {                                        \
            k_gdn_qkv_gate_q8_w6b<Spec, D, TB><<<blocks, 256, 0, s>>>(                           \
                A.qkv8.q, A.qkv8.dm, A.agate8.q, A.agate8.dm, bq_t, qkv_out, gate_out);          \
            GXH(hipGetLastError());                                                              \
            return true;                                                                         \
        }                                                                                        \
        return false
    switch (A.qkv8.dm16) {
        GX_W6B_GDN_Q8(0); GX_W6B_GDN_Q8(1); GX_W6B_GDN_Q8(2);
        GX_W6B_GDN_Q8(4); GX_W6B_GDN_Q8(5); GX_W6B_GDN_Q8(6);
        GX_W6B_GDN_Q8(7); GX_W6B_GDN_Q8(8); GX_W6B_GDN_Q8(9); GX_W6B_GDN_Q8(10);
        default: return false;
    }
#undef GX_W6B_GDN_Q8
}

template <typename Spec>
static inline bool launch_gdn_qkv_gate_q8_w6b(const LayerAddr& A, int T,
                                              const gxi::BlockQ8_1* bq_t, float* qkv_out,
                                              float* gate_out, hipStream_t s) {
    if (!(w6b_mask() & 2) || bt_seq_mode() || !bq_t || T < 2) return false;
    if (!A.qkv8.q || !A.qkv8.dm || !A.agate8.q || !A.agate8.dm) return false;
    if (A.qkv8.dm16 != A.agate8.dm16 || A.qkv8.dm16 == 3 || A.qkv8.dm16 == 12) return false;
    if (T > kMaxT) {
        const int lim = (A.qkv8.dm16 == 0 || A.qkv8.dm16 == 10) ? kMaxT : 8;
        const int c = (T == lim + 1) ? (lim / 2 + 1) : lim;
        const size_t nb = (size_t)(Spec::kEmbd >> 5);
        return launch_gdn_qkv_gate_q8_w6b<Spec>(A, c, bq_t, qkv_out, gate_out, s) &&
               launch_gdn_qkv_gate_q8_w6b<Spec>(
                   A, T - c, bq_t + (size_t)c * nb,
                   qkv_out + (size_t)c * (size_t)Spec::kGdnQkvLoc,
                   gate_out + (size_t)c * (size_t)Spec::kGdnGateLoc, s);
    }
    switch (T) {
        case 2: return launch_gdn_qkv_gate_q8_tb<Spec, 2>(A, bq_t, qkv_out, gate_out, s);
        case 3: return launch_gdn_qkv_gate_q8_tb<Spec, 3>(A, bq_t, qkv_out, gate_out, s);
        case 4: return launch_gdn_qkv_gate_q8_tb<Spec, 4>(A, bq_t, qkv_out, gate_out, s);
        case 5: return launch_gdn_qkv_gate_q8_tb<Spec, 5>(A, bq_t, qkv_out, gate_out, s);
        case 6: return launch_gdn_qkv_gate_q8_tb<Spec, 6>(A, bq_t, qkv_out, gate_out, s);
        case 7: return launch_gdn_qkv_gate_q8_tb<Spec, 7>(A, bq_t, qkv_out, gate_out, s);
        case 8: return launch_gdn_qkv_gate_q8_tb<Spec, 8>(A, bq_t, qkv_out, gate_out, s);
        case 9: if constexpr (kMaxT >= 9) { return launch_gdn_qkv_gate_q8_tb<Spec, 9>(A, bq_t, qkv_out, gate_out, s); } break;
        case 10: if constexpr (kMaxT >= 10) { return launch_gdn_qkv_gate_q8_tb<Spec, 10>(A, bq_t, qkv_out, gate_out, s); } break;
        case 11: if constexpr (kMaxT >= 11) { return launch_gdn_qkv_gate_q8_tb<Spec, 11>(A, bq_t, qkv_out, gate_out, s); } break;
        case 12: if constexpr (kMaxT >= 12) { return launch_gdn_qkv_gate_q8_tb<Spec, 12>(A, bq_t, qkv_out, gate_out, s); } break;
        case 13: if constexpr (kMaxT >= 13) { return launch_gdn_qkv_gate_q8_tb<Spec, 13>(A, bq_t, qkv_out, gate_out, s); } break;
        case 14: if constexpr (kMaxT >= 14) { return launch_gdn_qkv_gate_q8_tb<Spec, 14>(A, bq_t, qkv_out, gate_out, s); } break;
        case 15: if constexpr (kMaxT >= 15) { return launch_gdn_qkv_gate_q8_tb<Spec, 15>(A, bq_t, qkv_out, gate_out, s); } break;
        case 16: if constexpr (kMaxT >= 16) { return launch_gdn_qkv_gate_q8_tb<Spec, 16>(A, bq_t, qkv_out, gate_out, s); } break;
        default: return false;
    }
}

template <typename Spec, int DM16, int TB>
__global__ void __launch_bounds__(256, (DM16 == 10 && TB <= 8) ? 4 : 2) k_gemv_out_ar_q8_w6b(Args P, const void* __restrict__ Wq,
                                     const void* __restrict__ Wdm,
                                     const gxi::BlockQ8_1* __restrict__ bq_t,
                                     float* __restrict__ block_out_t, float* __restrict__ R_t,
                                     const float* __restrict__ inj_t, int64_t K, int ng) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    float acc[TB];
    if constexpr (TB >= 9 && (DM16 == 10 || DM16 == 0)) {
        __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][16];
        s50_fast::s50_dot_q8_ktile<DM16, TB>(Wq, Wdm, bq_t, row, Spec::kEmbd, K, tid, lane, (int)blockIdx.x, sh_bq, acc);
    } else if constexpr (DM16 == 10 && TB <= 8) {
        if ((K & 1023) == 0) {
            __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[TB][32];
            s50_fast::s50_dot_q8_lds32<TB>(Wq, Wdm, bq_t, row, Spec::kEmbd, K, tid, lane, (int)blockIdx.x, sh_bq, acc);
        } else {
            w6b_dot_q8_row<DM16, TB>(Wq, Wdm, bq_t, row, Spec::kEmbd, K, lane, acc);
        }
    } else {
        w6b_dot_q8_row<DM16, TB>(Wq, Wdm, bq_t, row, Spec::kEmbd, K, lane, acc);
    }
    d1_batch::t2_ar_b_epilogue_4grp<Spec, TB>(P, (int)blockIdx.x, wid, lane, ng, acc, block_out_t,
                                             R_t, inj_t);
}

template <typename Spec, int TB>
static inline bool launch_out_ar_q8_tb(const Args& P0, const I8Mat& m,
                                       const gxi::BlockQ8_1* bq_t, const BatchSpace& S,
                                       int64_t K, hipStream_t s) {
    if (!m.q || !m.dm || !bq_t || m.dm16 == 3 || m.dm16 == 12 || (K & 63) != 0) return false;
    const int ng = ar_launch_blk(true);
#define GX_W6B_OUTAR_Q8(D)                                                                       \
    case D:                                                                                      \
        if constexpr (TB <= 8 || (D) == 0 || (D) == 10) {                                        \
            k_gemv_out_ar_q8_w6b<Spec, D, TB><<<Spec::kArBlocks, 256, 0, s>>>(                   \
                P0, m.q, m.dm, bq_t, S.block_out, S.R, S.inject, K, ng);                         \
            GXH(hipGetLastError());                                                              \
            return true;                                                                         \
        }                                                                                        \
        return false
    switch (m.dm16) {
        GX_W6B_OUTAR_Q8(0); GX_W6B_OUTAR_Q8(1); GX_W6B_OUTAR_Q8(2);
        GX_W6B_OUTAR_Q8(4); GX_W6B_OUTAR_Q8(5); GX_W6B_OUTAR_Q8(6);
        GX_W6B_OUTAR_Q8(7); GX_W6B_OUTAR_Q8(8); GX_W6B_OUTAR_Q8(9); GX_W6B_OUTAR_Q8(10);
        default: return false;
    }
#undef GX_W6B_OUTAR_Q8
}

template <typename Spec>
static inline bool launch_out_ar_q8_w6b(const Args& P0, const I8Mat& m,
                                        const gxi::BlockQ8_1* bq_t, const BatchSpace& S,
                                        int64_t K, int T, hipStream_t s) {
    if (!(w6b_mask() & 2) || !d1_batch::d1_fused_ar_allowed<Spec>() || !bq_t) return false;
    if (!m.q || !m.dm || m.dm16 == 3 || m.dm16 == 12 || (K & 63) != 0) return false;
    if (T < 2) return false;
    if (T > kMaxT) {
        const int lim = (m.dm16 == 0 || m.dm16 == 10) ? kMaxT : 8;
        int off = 0;
        while (off < T) {
            const int rem = T - off;
            const int c = (rem == lim + 1) ? (lim / 2 + 1) : (rem > lim ? lim : rem);
            BatchSpace S_sub = S;
            S_sub.maxt      = c;
            S_sub.block_out = S.block_out + (size_t)off * (size_t)Spec::kEmbd;
            S_sub.R         = S.R         + (size_t)off * (size_t)Spec::kD;
            S_sub.inject    = S.inject    + (size_t)off * (size_t)Spec::kHc;
            if (!launch_out_ar_q8_w6b<Spec>(P0, m, bq_t + (size_t)off * (size_t)(K >> 5),
                                            S_sub, K, c, s))
                return false;
            off += c;
        }
        return true;
    }
    switch (T) {
        case 2: return launch_out_ar_q8_tb<Spec, 2>(P0, m, bq_t, S, K, s);
        case 3: return launch_out_ar_q8_tb<Spec, 3>(P0, m, bq_t, S, K, s);
        case 4: return launch_out_ar_q8_tb<Spec, 4>(P0, m, bq_t, S, K, s);
        case 5: return launch_out_ar_q8_tb<Spec, 5>(P0, m, bq_t, S, K, s);
        case 6: return launch_out_ar_q8_tb<Spec, 6>(P0, m, bq_t, S, K, s);
        case 7: return launch_out_ar_q8_tb<Spec, 7>(P0, m, bq_t, S, K, s);
        case 8: return launch_out_ar_q8_tb<Spec, 8>(P0, m, bq_t, S, K, s);
        case 9: if constexpr (kMaxT >= 9) { return launch_out_ar_q8_tb<Spec, 9>(P0, m, bq_t, S, K, s); } break;
        case 10: if constexpr (kMaxT >= 10) { return launch_out_ar_q8_tb<Spec, 10>(P0, m, bq_t, S, K, s); } break;
        case 11: if constexpr (kMaxT >= 11) { return launch_out_ar_q8_tb<Spec, 11>(P0, m, bq_t, S, K, s); } break;
        case 12: if constexpr (kMaxT >= 12) { return launch_out_ar_q8_tb<Spec, 12>(P0, m, bq_t, S, K, s); } break;
        case 13: if constexpr (kMaxT >= 13) { return launch_out_ar_q8_tb<Spec, 13>(P0, m, bq_t, S, K, s); } break;
        case 14: if constexpr (kMaxT >= 14) { return launch_out_ar_q8_tb<Spec, 14>(P0, m, bq_t, S, K, s); } break;
        case 15: if constexpr (kMaxT >= 15) { return launch_out_ar_q8_tb<Spec, 15>(P0, m, bq_t, S, K, s); } break;
        case 16: if constexpr (kMaxT >= 16) { return launch_out_ar_q8_tb<Spec, 16>(P0, m, bq_t, S, K, s); } break;
        default: return false;
    }
}

template <int DG, int DU, int TB>
__global__ void __launch_bounds__(256, (DG == 10 && DU == 10 && TB <= 8) ? 4 : 2) k_gemv_swiglu_q8_w6b(const void* __restrict__ Wg, const void* __restrict__ Dg,
                                     const void* __restrict__ Wu, const void* __restrict__ Du,
                                     const gxi::BlockQ8_1* __restrict__ bq_t,
                                     float* __restrict__ out, int64_t M, int64_t K,
                                     int64_t ystride) {
    GX_KACQ();
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    if (row >= M) return;
    float ga[TB], ua[TB];
    w6b_dot_q8_row<DG, TB>(Wg, Dg, bq_t, row, M, K, lane, ga);
    w6b_dot_q8_row<DU, TB>(Wu, Du, bq_t, row, M, K, lane, ua);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) out[(int64_t)t * ystride + row] = silu_f(ga[t]) * ua[t];
    }
}

template <int TB>
static inline bool launch_swiglu_q8_tb(const I8Mat& g, const I8Mat& u,
                                       const gxi::BlockQ8_1* bq_t, float* out, int64_t M,
                                       int64_t K, int64_t ystride, hipStream_t s) {
    if (!g.q || !g.dm || !u.q || !u.dm || !bq_t || (K & 63) != 0) return false;
    if (g.dm16 == 3 || g.dm16 == 12 || u.dm16 == 3 || u.dm16 == 12) return false;
    const int blocks = grd(M, 8);
    const int key = (g.dm16 << 4) | u.dm16;
#define GX_W6B_SWQ8(A, B)                                                                        \
    case ((A << 4) | B):                                                                         \
        if constexpr (TB <= 8 || ((A) == 0 && (B) == 0) || ((A) == 10 && (B) == 10)) {           \
            k_gemv_swiglu_q8_w6b<A, B, TB><<<blocks, 256, 0, s>>>(                               \
                g.q, g.dm, u.q, u.dm, bq_t, out, M, K, ystride);                                 \
            GXH(hipGetLastError());                                                              \
            return true;                                                                         \
        }                                                                                        \
        return false
    switch (key) {
        GX_W6B_SWQ8(0, 0); GX_W6B_SWQ8(1, 1); GX_W6B_SWQ8(2, 2);
        GX_W6B_SWQ8(4, 4); GX_W6B_SWQ8(5, 5); GX_W6B_SWQ8(6, 6);
        GX_W6B_SWQ8(7, 7); GX_W6B_SWQ8(8, 8); GX_W6B_SWQ8(9, 9); GX_W6B_SWQ8(10, 10);
        GX_W6B_SWQ8(4, 5); GX_W6B_SWQ8(5, 4); GX_W6B_SWQ8(4, 6); GX_W6B_SWQ8(6, 4);
        GX_W6B_SWQ8(4, 7); GX_W6B_SWQ8(7, 4); GX_W6B_SWQ8(4, 8); GX_W6B_SWQ8(8, 4);
        GX_W6B_SWQ8(5, 6); GX_W6B_SWQ8(6, 5); GX_W6B_SWQ8(5, 7); GX_W6B_SWQ8(7, 5);
        GX_W6B_SWQ8(5, 8); GX_W6B_SWQ8(8, 5); GX_W6B_SWQ8(6, 7); GX_W6B_SWQ8(7, 6);
        GX_W6B_SWQ8(6, 8); GX_W6B_SWQ8(8, 6); GX_W6B_SWQ8(7, 8); GX_W6B_SWQ8(8, 7);
        GX_W6B_SWQ8(2, 4); GX_W6B_SWQ8(4, 2); GX_W6B_SWQ8(2, 5); GX_W6B_SWQ8(5, 2);
        GX_W6B_SWQ8(2, 7); GX_W6B_SWQ8(7, 2); GX_W6B_SWQ8(2, 8); GX_W6B_SWQ8(8, 2);
        default: return false;
    }
#undef GX_W6B_SWQ8
}

static inline bool launch_swiglu_q8_w6b(const I8Mat& g, const I8Mat& u,
                                        const gxi::BlockQ8_1* bq_t, float* out, int64_t M,
                                        int64_t K, int T, int64_t ystride, hipStream_t s) {
    if (!(w6b_mask() & 2) || bt_seq_mode() || !bq_t || T < 2) return false;
    if (T > kMaxT) {
        const int lim = ((g.dm16 == 0 && u.dm16 == 0) || (g.dm16 == 10 && u.dm16 == 10)) ? kMaxT : 8;
        const int c = (T == lim + 1) ? (lim / 2 + 1) : lim;
        const int64_t nb = K >> 5;
        return launch_swiglu_q8_w6b(g, u, bq_t, out, M, K, c, ystride, s) &&
               launch_swiglu_q8_w6b(g, u, bq_t + (size_t)c * (size_t)nb,
                                    out + (size_t)c * (size_t)ystride, M, K, T - c, ystride, s);
    }
    switch (T) {
        case 2: return launch_swiglu_q8_tb<2>(g, u, bq_t, out, M, K, ystride, s);
        case 3: return launch_swiglu_q8_tb<3>(g, u, bq_t, out, M, K, ystride, s);
        case 4: return launch_swiglu_q8_tb<4>(g, u, bq_t, out, M, K, ystride, s);
        case 5: return launch_swiglu_q8_tb<5>(g, u, bq_t, out, M, K, ystride, s);
        case 6: return launch_swiglu_q8_tb<6>(g, u, bq_t, out, M, K, ystride, s);
        case 7: return launch_swiglu_q8_tb<7>(g, u, bq_t, out, M, K, ystride, s);
        case 8: return launch_swiglu_q8_tb<8>(g, u, bq_t, out, M, K, ystride, s);
        case 9: if constexpr (kMaxT >= 9) { return launch_swiglu_q8_tb<9>(g, u, bq_t, out, M, K, ystride, s); } break;
        case 10: if constexpr (kMaxT >= 10) { return launch_swiglu_q8_tb<10>(g, u, bq_t, out, M, K, ystride, s); } break;
        case 11: if constexpr (kMaxT >= 11) { return launch_swiglu_q8_tb<11>(g, u, bq_t, out, M, K, ystride, s); } break;
        case 12: if constexpr (kMaxT >= 12) { return launch_swiglu_q8_tb<12>(g, u, bq_t, out, M, K, ystride, s); } break;
        case 13: if constexpr (kMaxT >= 13) { return launch_swiglu_q8_tb<13>(g, u, bq_t, out, M, K, ystride, s); } break;
        case 14: if constexpr (kMaxT >= 14) { return launch_swiglu_q8_tb<14>(g, u, bq_t, out, M, K, ystride, s); } break;
        case 15: if constexpr (kMaxT >= 15) { return launch_swiglu_q8_tb<15>(g, u, bq_t, out, M, K, ystride, s); } break;
        case 16: if constexpr (kMaxT >= 16) { return launch_swiglu_q8_tb<16>(g, u, bq_t, out, M, K, ystride, s); } break;
        default: return false;
    }
}

// ============================================================================
// Bit 2 (4): Zero-Dynamic-LDS 8-Warp Pre-Quantized Fused Router
// ============================================================================
// Grid = `Spec::kNExperts >> 3` (64 blks QFN / 32 blks 35B), 256 threads (8 warps/blk):
//   - Reads L1/L2-hot `S.mixed_q8` (0 B dynamic LDS, 0 GEMV barriers, 0 `ibq_make_warp`!)
//   - Exact 8-warp ascending `shg[t]` on blocks `0..TB-1`
//   - Single last-finishing block runs 1-PASS parallel Top-K (`wid < TB`) for ALL T=2..8
//     (fixes rev5's 2-pass T=5..8 penalty!) + O(1) LDS dedup (`-48` launches).
static __device__ unsigned g_w6b_rtr_done;

template <typename Spec, int DM16, int TB>
__global__ void k_router_fused_q8_w6b(const int8_t* __restrict__ Wq,
                                      const float2* __restrict__ Wdm,
                                      const gxi::BlockQ8_1* __restrict__ mixed_q8,
                                      const float* __restrict__ mixed_t,
                                      float* __restrict__ rlogits_t, float* __restrict__ shg,
                                      int* __restrict__ ids_t, float* __restrict__ rw_t,
                                      int* __restrict__ local_e_t, float* __restrict__ lw_t,
                                      int* __restrict__ nl_t, const uint16_t* __restrict__ gi,
                                      int rank, int* __restrict__ uniq_li, int* __restrict__ uslot,
                                      unsigned* __restrict__ umask, int* __restrict__ ucount,
                                      const uint16_t* __restrict__ ex_map) {
    GX_KACQ();
    static constexpr int kE = Spec::kNExperts;
    static constexpr int kK = Spec::kTopK;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kLocE = Spec::kLocExp;
    static constexpr int kRouterBlks = kE >> 3;  // 8 rows/block, 8 warps = 1-pass Top-K for T<=8!
    static constexpr int kPerLane = kE / 32;
    static_assert((kE % 32) == 0 && kPerLane <= 16, "k_router_fused_q8_w6b kNExperts");
    static_assert((kEmbd % 256) == 0, "k_router_fused_q8_w6b kEmbd");
    static_assert(TB >= 2 && TB <= kMaxT, "k_router_fused_q8_w6b TB");

    const int bid = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int64_t row = (int64_t)bid * 8 + wid;

    // 1. Zero-LDS, zero-barrier exact router GEMV reading L1/L2-hot `mixed_q8`
    float acc[TB];
    w6b_dot_q8_row<DM16, TB>(Wq, Wdm, mixed_q8, row, kE, kEmbd, lane, acc);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) rlogits_t[(size_t)t * kE + row] = acc[t];
    }

    // 2. Exact 8-warp ascending `shg[t]` on blocks `0..TB-1`
    __shared__ float sh_w[8];
    if (bid < TB) {
        const float* mixed = mixed_t + (size_t)bid * kEmbd;
        float p = 0.0f;
        for (int blk = 0; blk < kEmbd; blk += 256) {
            const int i = blk + tid;
            p = fmaf(bf2f(gi[i]), mixed[i], p);
        }
        const float vr = warp_red(p);
        if (lane == 0) sh_w[wid] = vr;
        __syncthreads();
        if (tid == 0) {
            float s = 0.0f;
#pragma unroll
            for (int w = 0; w < 8; ++w) s += sh_w[w];
            shg[bid] = sigm_f(s);
        }
    }

    // 3. Single-last-block handoff
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(
            &g_w6b_rtr_done, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        if (prev == (unsigned)(kRouterBlks - 1)) {
            __hip_atomic_store(&g_w6b_rtr_done, 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            sh_last = 1;
        } else {
            sh_last = 0;
        }
    }
    __syncthreads();
    if (!sh_last) return;

    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    __shared__ int sh_nl[TB];
    __shared__ int sh_le[TB][kK];
    __shared__ int sh_map[kLocE > 0 ? kLocE : 1];

    for (int i = tid; i < kLocE; i += 256) sh_map[i] = -1;

    // 4. Parallel 8-warp Top-K across all TB <= kMaxT tokens (1 pass for TB<=8, 2 passes for TB<=16)
    for (int t = wid; t < TB; t += 8) {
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

template <typename Spec, int TB>
static inline bool launch_router_fused_tb(const Args& P0, const LayerAddr& A, const BatchSpace& S,
                                          const gxi::BlockQ8_1* mixed_q8, hipStream_t s,
                                          bool allow_sh = false, int* out_sh_mode = nullptr) {
    if (out_sh_mode) *out_sh_mode = 0;
    if (s50_fast::launch_router_sh_q8_b_s50<Spec, TB>(P0, A, S, mixed_q8, allow_sh, s, out_sh_mode)) {
        GXH(hipGetLastError());
        return true;
    }
    if (!A.router8.q || !A.router8.dm || !mixed_q8) return false;
    if (A.router8.dm16 != 0 && A.router8.dm16 != 1) return false;
    static constexpr int kBlks = Spec::kNExperts >> 3;
    if (A.router8.dm16 == 1) {
        k_router_fused_q8_w6b<Spec, 1, TB><<<kBlks, 256, 0, s>>>(
            A.router8.q, A.router8.dm, mixed_q8, S.mixed, S.rlogits, S.shg, S.ids, S.rw,
            S.local_e, S.lw, S.nl, (const uint16_t*)A.sh_inp, P0.rank, S.uniq_li, S.uslot,
            S.umask, S.ucount, A.ex_map);
    } else {
        k_router_fused_q8_w6b<Spec, 0, TB><<<kBlks, 256, 0, s>>>(
            A.router8.q, A.router8.dm, mixed_q8, S.mixed, S.rlogits, S.shg, S.ids, S.rw,
            S.local_e, S.lw, S.nl, (const uint16_t*)A.sh_inp, P0.rank, S.uniq_li, S.uslot,
            S.umask, S.ucount, A.ex_map);
    }
    GXH(hipGetLastError());
    return true;
}

template <typename Spec>
static inline bool launch_router_fused_w6b(const Args& P0, int T, const LayerAddr& A,
                                           const BatchSpace& S, const gxi::BlockQ8_1* mixed_q8,
                                           hipStream_t s, bool allow_sh = false,
                                           int* out_sh_mode = nullptr) {
    if (out_sh_mode) *out_sh_mode = 0;
    if (!(w6b_mask() & 4) || !(d1_batch::d1_mask() & 1) || !mixed_q8) return false;
    if (T < 2 || T > kMaxT) return false;
    switch (T) {
        case 2: return launch_router_fused_tb<Spec, 2>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode);
        case 3: return launch_router_fused_tb<Spec, 3>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode);
        case 4: return launch_router_fused_tb<Spec, 4>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode);
        case 5: return launch_router_fused_tb<Spec, 5>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode);
        case 6: return launch_router_fused_tb<Spec, 6>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode);
        case 7: return launch_router_fused_tb<Spec, 7>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode);
        case 8: return launch_router_fused_tb<Spec, 8>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode);
        case 9: if constexpr (kMaxT >= 9) { return launch_router_fused_tb<Spec, 9>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode); } break;
        case 10: if constexpr (kMaxT >= 10) { return launch_router_fused_tb<Spec, 10>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode); } break;
        case 11: if constexpr (kMaxT >= 11) { return launch_router_fused_tb<Spec, 11>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode); } break;
        case 12: if constexpr (kMaxT >= 12) { return launch_router_fused_tb<Spec, 12>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode); } break;
        case 13: if constexpr (kMaxT >= 13) { return launch_router_fused_tb<Spec, 13>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode); } break;
        case 14: if constexpr (kMaxT >= 14) { return launch_router_fused_tb<Spec, 14>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode); } break;
        case 15: if constexpr (kMaxT >= 15) { return launch_router_fused_tb<Spec, 15>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode); } break;
        case 16: if constexpr (kMaxT >= 16) { return launch_router_fused_tb<Spec, 16>(P0, A, S, mixed_q8, s, allow_sh, out_sh_mode); } break;
        default: return false;
    }
}

// ============================================================================
// Bit 3 (8): Zero-LDS Multi-Row 2D Expert-Parallel `Q2_0` MoE + Fused Combine
// ============================================================================
// 1. `k_moe_gu_q2_w6b`: `dim3(kFfn/16, maxu)` — 2 rows/warp on `na==1` (~80% of experts),
//    sharing `xv[16]` + `sx` across both rows (2x fewer WGs, 2x less `mixed` L2 traffic, 0 B LDS!).
// 2. `k_moe_down_q2_2d_w6b`: `dim3(kEmbd/32, maxu)` — 4 rows/warp on `na==1`, sharing `xv[16]`
//    + `sx` across 4 rows (4x fewer WGs [4,000 vs 16,000 at T=5], 4x less `hbuf` L2, 0 B LDS!).
// 3. `k_gemv_comb_ar_2d_w6b`: fuses exact ascending `down_part` combine into `shd8 + AR`!
template <typename Spec, int TB>
__global__ void k_moe_gu_q2_w6b(Args P, const float* __restrict__ mixed, float* __restrict__ hbuf,
                                const int* __restrict__ uniq_li, const unsigned* __restrict__ umask,
                                const int* __restrict__ uslot, const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn = Spec::kFfn;
    static constexpr int kTopK = Spec::kTopK;
    static_assert((kFfn % 16) == 0, "k_moe_gu_q2_w6b requires kFfn % 16 == 0");
    static_assert(TB >= 2 && TB <= 16, "k_moe_gu_q2_w6b supports TB in 2..16");
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r0 = ((int)blockIdx.x * 8 + wid) * 2;
    if (r0 >= kFfn) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;
    const int li = uniq_li[u];
    const uint8_t* ex = (const uint8_t*)P.lay[0].exps + (int64_t)li * kExpertBytes;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t nb = kEmbd >> 6;
    const int64_t cb = kEmbd >> 2;
    const int64_t xo = 16 * (int64_t)part;

    // ~80% of experts hit 1 single token: 2 rows per warp sharing `xv[16]` + `sx` in registers!
    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const float* xbase = mixed + (int64_t)t0 * kEmbd + xo;
        const uint8_t* cg0 = ex + (int64_t)r0 * cb;
        const uint8_t* cu0 = cg0 + kExpertMatBytes;
        const uint16_t* sg0 = (const uint16_t*)(ex + (int64_t)kFfn * cb) + (int64_t)r0 * nb;
        const uint16_t* su0 =
            (const uint16_t*)(ex + kExpertMatBytes + (int64_t)kFfn * cb) + (int64_t)r0 * nb;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int64_t b = sub; b < nb; b += 8) {
            float xv[16];
            const float* xp = xbase + (b << 6);
            ld_x8f(xp, xv);
            ld_x8f(xp + 8, xv + 8);
            float sx = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) sx += xv[i];

            {
                const uint32_t wg = gx::gx_ld_nt_u32<true>((const uint32_t*)(cg0 + b * 16 + 4 * part));
                const uint32_t wu = gx::gx_ld_nt_u32<true>((const uint32_t*)(cu0 + b * 16 + 4 * part));
                const float dg = h2f(gx::gx_ld_nt_u16<true>(sg0 + b));
                const float du = h2f(gx::gx_ld_nt_u16<true>(su0 + b));
                float qg = 0.0f, qu = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    qg = fmaf((float)((wg >> (2 * i)) & 3u), xv[i], qg);
                    qu = fmaf((float)((wu >> (2 * i)) & 3u), xv[i], qu);
                }
                ag0 += dg * (qg - sx);
                au0 += du * (qu - sx);
            }
            {
                const uint32_t wg = gx::gx_ld_nt_u32<true>((const uint32_t*)(cg0 + cb + b * 16 + 4 * part));
                const uint32_t wu = gx::gx_ld_nt_u32<true>((const uint32_t*)(cu0 + cb + b * 16 + 4 * part));
                const float dg = h2f(gx::gx_ld_nt_u16<true>(sg0 + nb + b));
                const float du = h2f(gx::gx_ld_nt_u16<true>(su0 + nb + b));
                float qg = 0.0f, qu = 0.0f;
#pragma unroll
                for (int i = 0; i < 16; ++i) {
                    qg = fmaf((float)((wg >> (2 * i)) & 3u), xv[i], qg);
                    qu = fmaf((float)((wu >> (2 * i)) & 3u), xv[i], qu);
                }
                ag1 += dg * (qg - sx);
                au1 += du * (qu - sx);
            }
        }
        ag0 = warp_red(ag0);
        au0 = warp_red(au0);
        ag1 = warp_red(ag1);
        au1 = warp_red(au1);
        if (lane == 0) {
            const int j = uslot[u * TB + t0];
            float* hp = hbuf + ((int64_t)t0 * kTopK + j) * kFfn + r0;
            hp[0] = silu_f(ag0) * au0;
            hp[1] = silu_f(ag1) * au1;
        }
        return;
    }

    // Multi-token path: 1 row at a time, processed in <=2 chunks of 8 tokens (`lo8`/`hi8`)
    // reusing static `ag[kChunkW], au[kChunkW]` with compile-time constant `k` -> 0 B LDS, 0 spills!
    static constexpr int kChunks = (TB + 7) >> 3;
    static constexpr int kChunkW = (TB < 8) ? TB : 8;
#pragma unroll 1
    for (int dr = 0; dr < 2; ++dr) {
        const int r = r0 + dr;
        const uint8_t* cg = ex + (int64_t)r * cb;
        const uint8_t* cu = cg + kExpertMatBytes;
        const uint16_t* sg = (const uint16_t*)(ex + (int64_t)kFfn * cb) + (int64_t)r * nb;
        const uint16_t* su =
            (const uint16_t*)(ex + kExpertMatBytes + (int64_t)kFfn * cb) + (int64_t)r * nb;
#pragma unroll 1
        for (int ch = 0; ch < kChunks; ++ch) {
            const int t_base = ch << 3;
            const unsigned smask = (mask >> t_base) & 0xFFu;
            if (smask == 0u) continue;
            float ag[kChunkW], au[kChunkW];
#pragma unroll
            for (int k = 0; k < kChunkW; ++k) { ag[k] = 0.0f; au[k] = 0.0f; }
            for (int64_t b = sub; b < nb; b += 8) {
                const uint32_t wg = gx::gx_ld_nt_u32<true>((const uint32_t*)(cg + b * 16 + 4 * part));
                const uint32_t wu = gx::gx_ld_nt_u32<true>((const uint32_t*)(cu + b * 16 + 4 * part));
                const float dg = h2f(gx::gx_ld_nt_u16<true>(sg + b));
                const float du = h2f(gx::gx_ld_nt_u16<true>(su + b));
#pragma unroll
                for (int k = 0; k < kChunkW; ++k) {
                    const int t = t_base + k;
                    if ((kChunks > 1 && t >= TB) || !((smask >> k) & 1u)) continue;
                    float xv[16];
                    const float* xp = mixed + (int64_t)t * kEmbd + (b << 6) + xo;
                    ld_x8f(xp, xv);
                    ld_x8f(xp + 8, xv + 8);
                    float sx = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) sx += xv[i];
                    float qg = 0.0f, qu = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) {
                        qg = fmaf((float)((wg >> (2 * i)) & 3u), xv[i], qg);
                        qu = fmaf((float)((wu >> (2 * i)) & 3u), xv[i], qu);
                    }
                    ag[k] += dg * (qg - sx);
                    au[k] += du * (qu - sx);
                }
            }
#pragma unroll
            for (int k = 0; k < kChunkW; ++k) {
                const int t = t_base + k;
                if ((kChunks > 1 && t >= TB) || !((smask >> k) & 1u)) continue;
                const float v_ag = warp_red(ag[k]);
                const float v_au = warp_red(au[k]);
                if (lane == 0) {
                    const int j = uslot[u * TB + t];
                    hbuf[((int64_t)t * kTopK + j) * kFfn + r] = silu_f(v_ag) * v_au;
                }
            }
        }
    }
}

template <typename Spec, int TB>
__global__ void k_moe_down_q2_2d_w6b(Args P, const float* __restrict__ hbuf,
                                     float* __restrict__ down_part,
                                     const int* __restrict__ uniq_li,
                                     const unsigned* __restrict__ umask,
                                     const int* __restrict__ uslot,
                                     const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn = Spec::kFfn;
    static constexpr int kTopK = Spec::kTopK;
    static_assert((kEmbd % 32) == 0, "k_moe_down_q2_2d_w6b requires kEmbd % 32 == 0");
    static_assert(TB >= 2 && TB <= 16, "k_moe_down_q2_2d_w6b supports TB in 2..16");
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r0 = ((int)blockIdx.x * 8 + wid) * 4;
    if (r0 >= kEmbd) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;

    const int li = uniq_li[u];
    const uint8_t* ex = (const uint8_t*)P.lay[0].exps + (int64_t)li * kExpertBytes;
    const uint8_t* base = ex + 2 * kExpertMatBytes;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t nb = kFfn >> 6;
    const int64_t cb = kFfn >> 2;
    const int64_t xo = 16 * (int64_t)part;

    // ~80% of experts hit 1 single token: 4 rows per warp sharing `xv[16]` + `sx`!
    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const int j0 = uslot[u * TB + t0];
        const float* hbase = hbuf + ((int64_t)t0 * kTopK + j0) * kFfn + xo;
        const uint8_t* cd0 = base + (int64_t)r0 * cb;
        const uint16_t* sd0 = (const uint16_t*)(base + (int64_t)kEmbd * cb) + (int64_t)r0 * nb;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int64_t b = sub; b < nb; b += 8) {
            float xv[16];
            const float* hp = hbase + (b << 6);
            ld_x8f(hp, xv);
            ld_x8f(hp + 8, xv + 8);
            float sx = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) sx += xv[i];

            const uint32_t w0 = gx::gx_ld_nt_u32<true>((const uint32_t*)(cd0 + 0 * cb + b * 16 + 4 * part));
            const float d0 = h2f(gx::gx_ld_nt_u16<true>(sd0 + 0 * nb + b));
            float q0 = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) q0 = fmaf((float)((w0 >> (2 * i)) & 3u), xv[i], q0);
            a0 += d0 * (q0 - sx);

            const uint32_t w1 = gx::gx_ld_nt_u32<true>((const uint32_t*)(cd0 + 1 * cb + b * 16 + 4 * part));
            const float d1 = h2f(gx::gx_ld_nt_u16<true>(sd0 + 1 * nb + b));
            float q1 = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) q1 = fmaf((float)((w1 >> (2 * i)) & 3u), xv[i], q1);
            a1 += d1 * (q1 - sx);

            const uint32_t w2 = gx::gx_ld_nt_u32<true>((const uint32_t*)(cd0 + 2 * cb + b * 16 + 4 * part));
            const float d2 = h2f(gx::gx_ld_nt_u16<true>(sd0 + 2 * nb + b));
            float q2 = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) q2 = fmaf((float)((w2 >> (2 * i)) & 3u), xv[i], q2);
            a2 += d2 * (q2 - sx);

            const uint32_t w3 = gx::gx_ld_nt_u32<true>((const uint32_t*)(cd0 + 3 * cb + b * 16 + 4 * part));
            const float d3 = h2f(gx::gx_ld_nt_u16<true>(sd0 + 3 * nb + b));
            float q3 = 0.0f;
#pragma unroll
            for (int i = 0; i < 16; ++i) q3 = fmaf((float)((w3 >> (2 * i)) & 3u), xv[i], q3);
            a3 += d3 * (q3 - sx);
        }
        a0 = warp_red(a0);
        a1 = warp_red(a1);
        a2 = warp_red(a2);
        a3 = warp_red(a3);
        if (lane == 0) {
            float4* dp4 = (float4*)(down_part + ((size_t)t0 * kTopK + j0) * kEmbd + r0);
            *dp4 = make_float4(a0, a1, a2, a3);
        }
        return;
    }

    // Multi-token path: 1 row at a time, processed in <=2 chunks of 8 tokens (`lo8`/`hi8`)
    // reusing static `a[kChunkW]` with compile-time constant `k` -> 0 B LDS, <= 56 VGPR!
    static constexpr int kChunks = (TB + 7) >> 3;
    static constexpr int kChunkW = (TB < 8) ? TB : 8;
#pragma unroll 1
    for (int dr = 0; dr < 4; ++dr) {
        const int r = r0 + dr;
        const uint8_t* cd = base + (int64_t)r * cb;
        const uint16_t* sd = (const uint16_t*)(base + (int64_t)kEmbd * cb) + (int64_t)r * nb;
#pragma unroll 1
        for (int ch = 0; ch < kChunks; ++ch) {
            const int t_base = ch << 3;
            const unsigned smask = (mask >> t_base) & 0xFFu;
            if (smask == 0u) continue;
            float a[kChunkW];
#pragma unroll
            for (int k = 0; k < kChunkW; ++k) a[k] = 0.0f;
            for (int64_t b = sub; b < nb; b += 8) {
                const uint32_t w = gx::gx_ld_nt_u32<true>((const uint32_t*)(cd + b * 16 + 4 * part));
                const float d = h2f(gx::gx_ld_nt_u16<true>(sd + b));
#pragma unroll
                for (int k = 0; k < kChunkW; ++k) {
                    const int t = t_base + k;
                    if ((kChunks > 1 && t >= TB) || !((smask >> k) & 1u)) continue;
                    const int j = uslot[u * TB + t];
                    const float* hp = hbuf + ((int64_t)t * kTopK + j) * kFfn + (b << 6) + xo;
                    float xv[16];
                    ld_x8f(hp, xv);
                    ld_x8f(hp + 8, xv + 8);
                    float sx = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) sx += xv[i];
                    float q = 0.0f;
#pragma unroll
                    for (int i = 0; i < 16; ++i) q = fmaf((float)((w >> (2 * i)) & 3u), xv[i], q);
                    a[k] += d * (q - sx);
                }
            }
#pragma unroll
            for (int k = 0; k < kChunkW; ++k) {
                const int t = t_base + k;
                if ((kChunks > 1 && t >= TB) || !((smask >> k) & 1u)) continue;
                const float vr = warp_red(a[k]);
                if (lane == 0) {
                    const int j = uslot[u * TB + t];
                    down_part[((size_t)t * kTopK + j) * kEmbd + r] = vr;
                }
            }
        }
    }
}

template <typename Spec, int TB>
__global__ void k_moe_down_fold_w6b(const float* __restrict__ down_part,
                                    const float* __restrict__ lw, const int* __restrict__ nl,
                                    float* __restrict__ routed) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kTopK = Spec::kTopK;
    const int r = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (r >= kEmbd) return;
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const int n = nl[t];
        float acc = 0.0f;
        for (int j = 0; j < n; ++j) {
            const float w = lw[t * kTopK + j];
            if (w != 0.0f) acc = fmaf(w, down_part[((size_t)t * kTopK + j) * kEmbd + r], acc);
        }
        routed[(size_t)t * kEmbd + r] = acc;
    }
}

template <typename Spec, int DM16, int TB>
__global__ void k_gemv_comb_ar_2d_w6b(Args P, const void* __restrict__ Wq,
                                      const void* __restrict__ Wdm, const float* __restrict__ x,
                                      const float* __restrict__ down_part,
                                      const float* __restrict__ lw, const int* __restrict__ nl,
                                      const float* __restrict__ shg,
                                      float* __restrict__ block_out_t, float* __restrict__ R_t,
                                      const float* __restrict__ inj_t, int64_t K, int64_t xstride,
                                      int coop, int ng) {
    GX_KACQ();
    static constexpr float kShScale = (Spec::kTP > 1) ? 0.5f : 1.0f;
    static constexpr int kTopK = Spec::kTopK;
    extern __shared__ __align__(16) char smem_raw[];
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    float acc[TB];
    d1_batch::d1_block_row_dot_dm<DM16, TB>(Wq, Wdm, x, xstride, row, Spec::kEmbd, K, true, coop,
                                            wid, lane, smem_raw, acc);
    if (lane == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int n = nl[t];
            float racc = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float w = lw[t * kTopK + j];
                if (w != 0.0f)
                    racc = fmaf(w, down_part[((size_t)t * kTopK + j) * Spec::kEmbd + row], racc);
            }
            acc[t] = racc + (kShScale * shg[t]) * acc[t];
        }
    }
    d1_batch::t2_ar_b_epilogue_4grp<Spec, TB>(P, (int)blockIdx.x, wid, lane, ng, acc, block_out_t,
                                             R_t, inj_t);
}

static inline bool qfn_comb_s50_on() {
    static const bool v = []() {
        const char* e = std::getenv("GX_QFN_NO_COMB_S50");
        return !(e && e[0] == '1');
    }();
    return v;
}

template <typename Spec>
static inline bool comb_ar_2d_s50_can_cold(const I8Mat& m, int64_t K, int T) {
    if constexpr (Spec::kTP > 1 && Spec::kFfn == 640 && Spec::kArBlocks * 8 == Spec::kEmbd) {
        return qfn_comb_s50_on() && d1_batch::d1_fused_ar_allowed<Spec>() &&
               m.q && m.dm && K == 640 && T >= 2 && T <= 16 &&
               (m.dm16 == 8 || m.dm16 == 10) && !std::getenv("GX_NOFUSESHEXP");
    }
    (void)m; (void)K; (void)T;
    return false;
}

template <typename Spec, int TB>
static inline bool launch_comb_ar_2d_tb(const Args& P0, const I8Mat& m, const float* x,
                                        const BatchSpace& S, int64_t K, int64_t xstride,
                                        hipStream_t s, const gxi::BlockQ8_1* sh_q8 = nullptr,
                                        bool do_hcw = true,
                                        const float* cold_out_t = nullptr,
                                        const uint32_t* cold_ep = nullptr) {
    if (!m.q || !m.dm || !S.down_part || m.dm16 == 12 || (K & 63) != 0) return false;
    if (std::getenv("GX_NOFUSESHEXP")) return false;
    const size_t smem = (m.dm16 == 3) ? ((size_t)TB * 512u * sizeof(float))
                                      : ((size_t)TB * 32u * sizeof(gxi::BlockQ8_1));
    const int coop = (gx::s1_mask() & 2) ? 1 : 0;
    const int ng = ar_launch_blk(true);
    if constexpr (Spec::kFfn == 512 && Spec::kArBlocks * 8 == Spec::kEmbd) {
        if (m.dm16 == 10 && K == 512 && (s50_fast::s50_mask<Spec>() & 16)) {
            if (sh_q8 != nullptr) {
                if (s50_fast::s50_shard_sh_on<Spec>()) {
                    s50_fast::k_gemv_comb_ar_2d_s50<Spec, TB, true, true, 10><<<Spec::kArBlocks, 128, 0, s>>>(
                        P0, m.q, m.dm, x, sh_q8, S.down_part, S.lw, S.nl, S.shg, S.routed,
                        S.block_out, S.R, S.inject, xstride, ng, kArBatchStride, kArSlotsB,
                        do_hcw ? 1 : 0, cold_out_t, cold_ep);
                } else {
                    s50_fast::k_gemv_comb_ar_2d_s50<Spec, TB, false, true, 10><<<Spec::kArBlocks, 128, 0, s>>>(
                        P0, m.q, m.dm, x, sh_q8, S.down_part, S.lw, S.nl, S.shg, S.routed,
                        S.block_out, S.R, S.inject, xstride, ng, kArBatchStride, kArSlotsB,
                        do_hcw ? 1 : 0, cold_out_t, cold_ep);
                }
            } else {
                s50_fast::k_gemv_comb_ar_2d_s50<Spec, TB, false, false, 10><<<Spec::kArBlocks, 128, 0, s>>>(
                    P0, m.q, m.dm, x, nullptr, S.down_part, S.lw, S.nl, S.shg, S.routed,
                    S.block_out, S.R, S.inject, xstride, ng, kArBatchStride, kArSlotsB,
                    do_hcw ? 1 : 0, cold_out_t, cold_ep);
            }
            GXH(hipGetLastError());
            return true;
        }
    }
    if constexpr (Spec::kFfn == 640 && Spec::kArBlocks * 8 == Spec::kEmbd && TB <= 16) {
        if (qfn_comb_s50_on() && K == 640 && (m.dm16 == 8 || m.dm16 == 10)) {
            if (m.dm16 == 8) {
                s50_fast::k_gemv_comb_ar_2d_s50<Spec, TB, false, false, 8><<<Spec::kArBlocks, 128, 0, s>>>(
                    P0, m.q, m.dm, x, nullptr, S.down_part, S.lw, S.nl, S.shg, S.routed,
                    S.block_out, S.R, S.inject, xstride, ng, kArBatchStride, kArSlotsB,
                    do_hcw ? 1 : 0, cold_out_t, cold_ep);
            } else {
                s50_fast::k_gemv_comb_ar_2d_s50<Spec, TB, false, false, 10><<<Spec::kArBlocks, 128, 0, s>>>(
                    P0, m.q, m.dm, x, nullptr, S.down_part, S.lw, S.nl, S.shg, S.routed,
                    S.block_out, S.R, S.inject, xstride, ng, kArBatchStride, kArSlotsB,
                    do_hcw ? 1 : 0, cold_out_t, cold_ep);
            }
            GXH(hipGetLastError());
            return true;
        }
    }
    if (cold_out_t != nullptr) return false;
    if (!do_hcw) return false;
#define GX_W6B_CMBAR2D(D)                                                                        \
    case D:                                                                                      \
        if constexpr (TB <= 8 || (D) == 0 || (D) == 10) {                                        \
            k_gemv_comb_ar_2d_w6b<Spec, D, TB><<<Spec::kArBlocks, 256, smem, s>>>(               \
                P0, m.q, m.dm, x, S.down_part, S.lw, S.nl, S.shg, S.block_out, S.R, S.inject, K, \
                xstride, coop, ng);                                                              \
            GXH(hipGetLastError());                                                              \
            return true;                                                                         \
        }                                                                                        \
        return false
    switch (m.dm16) {
        GX_W6B_CMBAR2D(0); GX_W6B_CMBAR2D(1); GX_W6B_CMBAR2D(2); GX_W6B_CMBAR2D(3);
        GX_W6B_CMBAR2D(4); GX_W6B_CMBAR2D(5); GX_W6B_CMBAR2D(6); GX_W6B_CMBAR2D(7);
        GX_W6B_CMBAR2D(8); GX_W6B_CMBAR2D(9); GX_W6B_CMBAR2D(10);
        default: return false;
    }
#undef GX_W6B_CMBAR2D
}

template <typename Spec>
static inline bool launch_comb_ar_2d_w6b(const Args& P0, const I8Mat& m, const float* x,
                                         const BatchSpace& S, int64_t K, int T, int64_t xstride,
                                         hipStream_t s, const gxi::BlockQ8_1* sh_q8 = nullptr,
                                         bool do_hcw = true,
                                         const float* cold_out_t = nullptr,
                                         const uint32_t* cold_ep = nullptr) {
    if (!d1_batch::d1_fused_ar_allowed<Spec>() || T < 2 || T > kMaxT) return false;
    switch (T) {
        case 2: return launch_comb_ar_2d_tb<Spec, 2>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep);
        case 3: return launch_comb_ar_2d_tb<Spec, 3>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep);
        case 4: return launch_comb_ar_2d_tb<Spec, 4>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep);
        case 5: return launch_comb_ar_2d_tb<Spec, 5>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep);
        case 6: return launch_comb_ar_2d_tb<Spec, 6>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep);
        case 7: return launch_comb_ar_2d_tb<Spec, 7>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep);
        case 8: return launch_comb_ar_2d_tb<Spec, 8>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep);
        case 9: if constexpr (kMaxT >= 9) { return launch_comb_ar_2d_tb<Spec, 9>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep); } break;
        case 10: if constexpr (kMaxT >= 10) { return launch_comb_ar_2d_tb<Spec, 10>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep); } break;
        case 11: if constexpr (kMaxT >= 11) { return launch_comb_ar_2d_tb<Spec, 11>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep); } break;
        case 12: if constexpr (kMaxT >= 12) { return launch_comb_ar_2d_tb<Spec, 12>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep); } break;
        case 13: if constexpr (kMaxT >= 13) { return launch_comb_ar_2d_tb<Spec, 13>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep); } break;
        case 14: if constexpr (kMaxT >= 14) { return launch_comb_ar_2d_tb<Spec, 14>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep); } break;
        case 15: if constexpr (kMaxT >= 15) { return launch_comb_ar_2d_tb<Spec, 15>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep); } break;
        case 16: if constexpr (kMaxT >= 16) { return launch_comb_ar_2d_tb<Spec, 16>(P0, m, x, S, K, xstride, s, sh_q8, do_hcw, cold_out_t, cold_ep); } break;
        default: return false;
    }
}

}  // namespace w6b_batch
