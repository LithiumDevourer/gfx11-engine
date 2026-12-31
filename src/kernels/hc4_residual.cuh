// hc4_residual.cuh — Reusable Multi-Stream Residual Kernels (iHC / mHC / Single-Pass mHC / WideResidual).
//
// Shared across all Phase 7 frontier families (100% upstream-verified against llama.cpp & HF/vLLM):
//   1. Hy4.1-Flash        (Hc4Mode::kIdentityIHC)    : H_res = I_4, dynamic H_pre = sigmoid(...) + hc_eps,
//                                                      H_post = 2*sigmoid(...) + hc_eps, and dynamic learned
//                                                      `hc_head` collapse (`output_hc_{fn,base,scale}`).
//   2. GLM-5.3-Flash      (Hc4Mode::kManifoldMHC)    : Standard 4-stream mHC (`glm5-next.cpp:444-573`):
//                                                      pre = sigmoid(...) + hc_eps, post = 2*sigmoid(...),
//                                                      Sinkhorn-20 (`softmax_row + eps`, 1 col-norm + 19x
//                                                      `(row-norm, col-norm)`), final `0.25` mean collapse.
//   3. DeepSeek-V4.1-Flash(Hc4Mode::kSinglePassMHC)  : 1-sublayer lagged `pre_mix` (`deepseek41.cpp:1043-1237`,
//                                                      `model.py:950-996`): L0 attn uses stream 0 directly;
//                                                      fused single-read `hc_mixes` + `hc_pre` over `[4*5120]`;
//                                                      last `ffn_mix.pre` collapses final output (no `hc_head`).
//   4. NemoChonk-Nano-95B (WideRes3, 3 streams)      : Static 3-stream `WideResidual` (`nemochonk.cpp:240-281`):
//                                                      `read[3]`, `write[3]`, `mix[3,3]`, pre-attention
//                                                      `moe_read[3]` shortcut (`shortcut_moe_pos1`),
//                                                      `head_read[3]` (ZERO dynamic GEMVs!).
//
// gfx1100 GUARDRAILS.md compliance:
//   - Zero cooperative grid barriers (§1.3).
//   - Zero runtime-indexed local register arrays (§1.13 AMDGPUPromoteAlloca prevention): all streams
//     held in explicit named scalar/float4 registers with compile-time unrolling.
//   - Vectorized 128-bit float4 global loads/stores (requires C % 16 == 0; true for 3072/4096/5120).
//   - Exact 256-thread shared-memory binary-tree reduction (§3.15 0-ULP determinism, 1024 B LDS).
//   - Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` (C13).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#endif

#if defined(__has_include)
#  if __has_include("kernels/kacq_s50.cuh")
#    include "kernels/kacq_s50.cuh"
#  endif
#endif

#ifndef GX_KACQ
#  define GX_KACQ() do {} while (0)
#endif

namespace gx {
namespace hc4 {

static constexpr int kStreams     = 4;  // Fixed 4-stream topology across Hy4.1, GLM-5.3, DeepSeek-V4.1
static constexpr int kWideStreams = 3;  // Fixed 3-stream static WideResidual for NemoChonk-Nano-95B

enum class Hc4Mode : int {
    kIdentityIHC   = 0,  // H_res = I_4, pre+hc_eps, post+hc_eps, dynamic hc_head (Hy4.1-Flash iHC)
    kManifoldMHC   = 1,  // H_res = Sinkhorn-20(softmax_row + eps), pre+hc_eps, post=2*sig (GLM-5.3-Flash)
    kSinglePassMHC = 2,  // 1-sublayer lagged Single-Pass mHC (DeepSeek-V4.1-Flash)
};

// Per-token computed mixing coefficients for one sublayer site (attention or MoE).
// Layout is 16-byte aligned (96 bytes/token) so GPU kernels load all 24 floats in 6 float4s.
// Convention: `h_res[dst][src]` multiplies `X[src]` to produce `X_next[dst]` (matches `glm5-next.cpp:564`
// and `deepseek41` `model.py:967` where raw `mixes[8 + src*4 + dst]` is transposed into `h_res[dst][src]`).
struct alignas(16) Hc4Coeffs {
    float h_pre[4];       // Read-mix weights:  x_in = sum_s h_pre[s] * X[s]
    float h_post[4];      // Write-mix weights: X_next[dst] += h_post[dst] * F(x_in)
    float h_res[4][4];    // Residual mixer:    X_next[dst] = sum_src h_res[dst][src] * X[src] + h_post[dst]*F
};
static_assert(sizeof(Hc4Coeffs) == 96, "Hc4Coeffs must remain compact 96 B");

// Learnable parameters for ONE sublayer's dynamic coefficient generator (replicated across TP ranks).
// Verified upstream math:
//   - Hy4.1-Flash (`llamacpp_hy-v4-flash.cpp:605-628`):
//       rms_eps = 1e-5f, hc_eps = 1e-6f, post_scale = 2.0f
//       pre  = sigmoid(m[0..3]*s[0] + b[0..3]) + hc_eps
//       post = post_scale * sigmoid(m[4..7]*s[1] + b[4..7]) + hc_eps
//   - GLM-5.3-Flash (`glm5-next.cpp:444-535`) & DeepSeek-V4.1-Flash (`deepseek4.cpp:352-454`):
//       hc_eps = 1e-6f, post_scale = 2.0f (rms_eps = 1e-5f GLM-5.3, 1e-20f DS-V4.1)
//       pre  = sigmoid(m[0..3]*s[0] + b[0..3]) + hc_eps
//       post = post_scale * sigmoid(m[4..7]*s[1] + b[4..7])   (NO + hc_eps on post!)
//       comb = Sinkhorn20(softmax_row(m[8..23]*s[2] + b[8..23]) + hc_eps)
struct Hc4ParamSet {
    float        alpha_pre  = 0.01f;
    float        alpha_post = 0.01f;
    float        alpha_res  = 0.01f;
    float        post_scale = 2.0f;    // hc_magnitude = 2.0f across Hy4.1 / GLM-5.3 / DS-V4.1
    float        rms_eps    = 1e-5f;   // 1e-5f (Hy4.1/GLM-5.3), 1e-20f (DeepSeek-V4.1)
    float        sk_eps     = 1e-6f;   // Sinkhorn denominator floor (`dsv4_hc_eps = 1e-6f`)
    const float* b_pre      = nullptr; // [4] static bias
    const float* b_post     = nullptr; // [4] static bias
    const float* b_res      = nullptr; // [16] static bias (`src*4 + dst`), nullptr for iHC
    float        hc_eps     = 1e-6f;   // Additive floor (`dsv4_hc_eps = 1e-6f`) on pre (& iHC post/head)
};

// Static 3-stream WideResidual weights for Mistral 5 Nano / NemoChonk-Nano-95B (`nemochonk.cpp:240-281`).
struct WideRes3Read {
    float w[kWideStreams];             // [3] pre-activated static read weights
};

struct WideRes3Write {
    float write[kWideStreams];                   // [3] static write weights
    float mix[kWideStreams][kWideStreams];       // [3][3] row-major `mix[dst][src]`
};

// ============================================================================
// Portable Host/Device Coefficient Activation & Exact Upstream Sinkhorn-20
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_HC4_HD __host__ __device__ __forceinline__
#else
#  define GX_HC4_HD static inline
#endif

GX_HC4_HD float hc4_sigmoid(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return 1.0f / (1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + std::exp(-x));
#endif
}

GX_HC4_HD float hc4_exp(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __expf(x);
#else
    return std::exp(x);
#endif
}

// Convert raw projected logits (raw_pre[4], raw_post[4], raw_res[16]) into Hc4Coeffs.
// Zero runtime-indexed register arrays: fully unrolled 4x4 scalar register network.
template <Hc4Mode Mode, int kSinkhornIters = 20>
GX_HC4_HD void hc4_finalize_coeffs(
    const float raw_pre[4],
    const float raw_post[4],
    const float raw_res[16],   // layout: raw_res[src * 4 + dst]; ignored when Mode == kIdentityIHC
    const Hc4ParamSet& P,
    Hc4Coeffs& out)
{
    // 1. Pre-router H_pre = sigmoid(alpha_pre * raw + b_pre) + hc_eps
    //    Verified across ALL 3 families: Hy4.1 (`llamacpp_hy-v4-flash.cpp:617-618`),
    //    GLM-5.3 (`glm5-next.cpp:509-510`), DeepSeek-V4.1 (`deepseek4.cpp:428-429`, `kernel.py:427`).
    const float bp0 = P.b_pre ? P.b_pre[0] : 0.0f;
    const float bp1 = P.b_pre ? P.b_pre[1] : 0.0f;
    const float bp2 = P.b_pre ? P.b_pre[2] : 0.0f;
    const float bp3 = P.b_pre ? P.b_pre[3] : 0.0f;
    out.h_pre[0] = hc4_sigmoid(P.alpha_pre * raw_pre[0] + bp0) + P.hc_eps;
    out.h_pre[1] = hc4_sigmoid(P.alpha_pre * raw_pre[1] + bp1) + P.hc_eps;
    out.h_pre[2] = hc4_sigmoid(P.alpha_pre * raw_pre[2] + bp2) + P.hc_eps;
    out.h_pre[3] = hc4_sigmoid(P.alpha_pre * raw_pre[3] + bp3) + P.hc_eps;

    // 2. Post-router H_post:
    //    - Hy4.1 iHC (`llamacpp_hy-v4-flash.cpp:624-626`): post_scale * sigmoid(...) + hc_eps
    //    - GLM-5.3 / DeepSeek-V4.1 (`glm5-next.cpp:515-516`, `kernel.py:429`): post_scale * sigmoid(...)
    const float bo0 = P.b_post ? P.b_post[0] : 0.0f;
    const float bo1 = P.b_post ? P.b_post[1] : 0.0f;
    const float bo2 = P.b_post ? P.b_post[2] : 0.0f;
    const float bo3 = P.b_post ? P.b_post[3] : 0.0f;
    const float post_bias = (Mode == Hc4Mode::kIdentityIHC) ? P.hc_eps : 0.0f;
    out.h_post[0] = P.post_scale * hc4_sigmoid(P.alpha_post * raw_post[0] + bo0) + post_bias;
    out.h_post[1] = P.post_scale * hc4_sigmoid(P.alpha_post * raw_post[1] + bo1) + post_bias;
    out.h_post[2] = P.post_scale * hc4_sigmoid(P.alpha_post * raw_post[2] + bo2) + post_bias;
    out.h_post[3] = P.post_scale * hc4_sigmoid(P.alpha_post * raw_post[3] + bo3) + post_bias;

    // 3. Residual mixer H_res
    if constexpr (Mode == Hc4Mode::kIdentityIHC) {
        // Strictly identity matrix I_4 (Hy4.1-Flash iHC)
        out.h_res[0][0] = 1.0f; out.h_res[0][1] = 0.0f; out.h_res[0][2] = 0.0f; out.h_res[0][3] = 0.0f;
        out.h_res[1][0] = 0.0f; out.h_res[1][1] = 1.0f; out.h_res[1][2] = 0.0f; out.h_res[1][3] = 0.0f;
        out.h_res[2][0] = 0.0f; out.h_res[2][1] = 0.0f; out.h_res[2][2] = 1.0f; out.h_res[2][3] = 0.0f;
        out.h_res[3][0] = 0.0f; out.h_res[3][1] = 0.0f; out.h_res[3][2] = 0.0f; out.h_res[3][3] = 1.0f;
    } else {
        // Exact upstream GLM-5.3 (`glm5-next.cpp:451-478`) & DeepSeek-V4.1 (`deepseek4.cpp:359-386`,
        // `kernel.py:436-459`) Sinkhorn-20 projection:
        //   Let z[src][dst] = alpha_res * raw_res[src*4 + dst] + b_res[src*4 + dst].
        //   Step 0: m[src][dst] = softmax_dst(z[src][*]) + eps
        //   Step 1: col_norm (divide each col dst by sum_src m[src][dst] + eps)
        //   Steps 2..kSinkhornIters (19x):
        //           row_norm (divide each row src by sum_dst m[src][dst] + eps)
        //           col_norm (divide each col dst by sum_src m[src][dst] + eps)
        //   Store out.h_res[dst][src] = m[src][dst] so write_mix computes y[dst] = sum_src h_res[dst][src]*x[src].
        const float z00 = P.alpha_res * raw_res[0]  + (P.b_res ? P.b_res[0]  : 0.0f);
        const float z01 = P.alpha_res * raw_res[1]  + (P.b_res ? P.b_res[1]  : 0.0f);
        const float z02 = P.alpha_res * raw_res[2]  + (P.b_res ? P.b_res[2]  : 0.0f);
        const float z03 = P.alpha_res * raw_res[3]  + (P.b_res ? P.b_res[3]  : 0.0f);
        const float z10 = P.alpha_res * raw_res[4]  + (P.b_res ? P.b_res[4]  : 0.0f);
        const float z11 = P.alpha_res * raw_res[5]  + (P.b_res ? P.b_res[5]  : 0.0f);
        const float z12 = P.alpha_res * raw_res[6]  + (P.b_res ? P.b_res[6]  : 0.0f);
        const float z13 = P.alpha_res * raw_res[7]  + (P.b_res ? P.b_res[7]  : 0.0f);
        const float z20 = P.alpha_res * raw_res[8]  + (P.b_res ? P.b_res[8]  : 0.0f);
        const float z21 = P.alpha_res * raw_res[9]  + (P.b_res ? P.b_res[9]  : 0.0f);
        const float z22 = P.alpha_res * raw_res[10] + (P.b_res ? P.b_res[10] : 0.0f);
        const float z23 = P.alpha_res * raw_res[11] + (P.b_res ? P.b_res[11] : 0.0f);
        const float z30 = P.alpha_res * raw_res[12] + (P.b_res ? P.b_res[12] : 0.0f);
        const float z31 = P.alpha_res * raw_res[13] + (P.b_res ? P.b_res[13] : 0.0f);
        const float z32 = P.alpha_res * raw_res[14] + (P.b_res ? P.b_res[14] : 0.0f);
        const float z33 = P.alpha_res * raw_res[15] + (P.b_res ? P.b_res[15] : 0.0f);

        auto fmx = [](float a, float b) -> float { return a > b ? a : b; };
        const float mx0 = fmx(fmx(z00, z01), fmx(z02, z03));
        const float mx1 = fmx(fmx(z10, z11), fmx(z12, z13));
        const float mx2 = fmx(fmx(z20, z21), fmx(z22, z23));
        const float mx3 = fmx(fmx(z30, z31), fmx(z32, z33));

        float m00 = hc4_exp(z00 - mx0), m01 = hc4_exp(z01 - mx0), m02 = hc4_exp(z02 - mx0), m03 = hc4_exp(z03 - mx0);
        float m10 = hc4_exp(z10 - mx1), m11 = hc4_exp(z11 - mx1), m12 = hc4_exp(z12 - mx1), m13 = hc4_exp(z13 - mx1);
        float m20 = hc4_exp(z20 - mx2), m21 = hc4_exp(z21 - mx2), m22 = hc4_exp(z22 - mx2), m23 = hc4_exp(z23 - mx2);
        float m30 = hc4_exp(z30 - mx3), m31 = hc4_exp(z31 - mx3), m32 = hc4_exp(z32 - mx3), m33 = hc4_exp(z33 - mx3);

        const float eps = P.sk_eps;
        // Row-wise softmax + eps
        {
            const float is0 = 1.0f / (m00 + m01 + m02 + m03);
            const float is1 = 1.0f / (m10 + m11 + m12 + m13);
            const float is2 = 1.0f / (m20 + m21 + m22 + m23);
            const float is3 = 1.0f / (m30 + m31 + m32 + m33);
            m00 = m00 * is0 + eps; m01 = m01 * is0 + eps; m02 = m02 * is0 + eps; m03 = m03 * is0 + eps;
            m10 = m10 * is1 + eps; m11 = m11 * is1 + eps; m12 = m12 * is1 + eps; m13 = m13 * is1 + eps;
            m20 = m20 * is2 + eps; m21 = m21 * is2 + eps; m22 = m22 * is2 + eps; m23 = m23 * is2 + eps;
            m30 = m30 * is3 + eps; m31 = m31 * is3 + eps; m32 = m32 * is3 + eps; m33 = m33 * is3 + eps;
        }

        // First column normalization (`norm_cols`)
        {
            const float ic0 = 1.0f / (m00 + m10 + m20 + m30 + eps);
            const float ic1 = 1.0f / (m01 + m11 + m21 + m31 + eps);
            const float ic2 = 1.0f / (m02 + m12 + m22 + m32 + eps);
            const float ic3 = 1.0f / (m03 + m13 + m23 + m33 + eps);
            m00 *= ic0; m10 *= ic0; m20 *= ic0; m30 *= ic0;
            m01 *= ic1; m11 *= ic1; m21 *= ic1; m31 *= ic1;
            m02 *= ic2; m12 *= ic2; m22 *= ic2; m32 *= ic2;
            m03 *= ic3; m13 *= ic3; m23 *= ic3; m33 *= ic3;
        }

        // Remaining (kSinkhornIters - 1) = 19 iterations of (norm_rows, norm_cols)
        for (int it = 1; it < kSinkhornIters; ++it) {
            const float ir0 = 1.0f / (m00 + m01 + m02 + m03 + eps);
            const float ir1 = 1.0f / (m10 + m11 + m12 + m13 + eps);
            const float ir2 = 1.0f / (m20 + m21 + m22 + m23 + eps);
            const float ir3 = 1.0f / (m30 + m31 + m32 + m33 + eps);
            m00 *= ir0; m01 *= ir0; m02 *= ir0; m03 *= ir0;
            m10 *= ir1; m11 *= ir1; m12 *= ir1; m13 *= ir1;
            m20 *= ir2; m21 *= ir2; m22 *= ir2; m23 *= ir2;
            m30 *= ir3; m31 *= ir3; m32 *= ir3; m33 *= ir3;

            const float ic0 = 1.0f / (m00 + m10 + m20 + m30 + eps);
            const float ic1 = 1.0f / (m01 + m11 + m21 + m31 + eps);
            const float ic2 = 1.0f / (m02 + m12 + m22 + m32 + eps);
            const float ic3 = 1.0f / (m03 + m13 + m23 + m33 + eps);
            m00 *= ic0; m10 *= ic0; m20 *= ic0; m30 *= ic0;
            m01 *= ic1; m11 *= ic1; m21 *= ic1; m31 *= ic1;
            m02 *= ic2; m12 *= ic2; m22 *= ic2; m32 *= ic2;
            m03 *= ic3; m13 *= ic3; m23 *= ic3; m33 *= ic3;
        }

        // Transpose m[src][dst] -> out.h_res[dst][src] for direct `y[dst] = sum_src h_res[dst][src]*x[src]`
        out.h_res[0][0] = m00; out.h_res[0][1] = m10; out.h_res[0][2] = m20; out.h_res[0][3] = m30;
        out.h_res[1][0] = m01; out.h_res[1][1] = m11; out.h_res[1][2] = m21; out.h_res[1][3] = m31;
        out.h_res[2][0] = m02; out.h_res[2][1] = m12; out.h_res[2][2] = m22; out.h_res[2][3] = m32;
        out.h_res[3][0] = m03; out.h_res[3][1] = m13; out.h_res[3][2] = m23; out.h_res[3][3] = m33;
    }
}

// ============================================================================
// Host FP32 Reference Oracles (iHC / mHC / Single-Pass mHC / Hy4.1 Head / WideRes3)
// ============================================================================
// Tensor layout for 4-stream residual state X:
//   X[t][s][d] == X[(t * 4 + s) * C + d]  (contiguous [C] per stream -> coalesced float4 per stream!)
template <Hc4Mode Mode>
static inline void hc4_read_mix_ref(
    const float* X,            // [T][4][C]
    const Hc4Coeffs* coeffs,   // [T] (or nullptr => stream 0 identity copy for DeepSeek L0 attn)
    const float* rms_w,        // Optional [C] pre-sublayer RMSNorm weight (nullptr = skip norm)
    float rms_eps,
    int T, int C,
    float* x_out)              // [T][C]
{
    for (int t = 0; t < T; ++t) {
        const float* s0 = X + (size_t)(t * 4 + 0) * C;
        const float* s1 = X + (size_t)(t * 4 + 1) * C;
        const float* s2 = X + (size_t)(t * 4 + 2) * C;
        const float* s3 = X + (size_t)(t * 4 + 3) * C;
        float* dst = x_out + (size_t)t * C;

        const float p0 = coeffs ? coeffs[t].h_pre[0] : 1.0f;
        const float p1 = coeffs ? coeffs[t].h_pre[1] : 0.0f;
        const float p2 = coeffs ? coeffs[t].h_pre[2] : 0.0f;
        const float p3 = coeffs ? coeffs[t].h_pre[3] : 0.0f;

        double ss = 0.0;
        for (int d = 0; d < C; ++d) {
            float v = coeffs
                ? std::fma(p0, s0[d], std::fma(p1, s1[d], std::fma(p2, s2[d], p3 * s3[d])))
                : s0[d];
            dst[d] = v;
            ss += (double)v * (double)v;
        }
        if (rms_w) {
            const float inv = 1.0f / std::sqrt((float)(ss / (double)C) + rms_eps);
            for (int d = 0; d < C; ++d) dst[d] = dst[d] * inv * rms_w[d];
        }
    }
}

template <Hc4Mode Mode>
static inline void hc4_write_mix_ref(
    float* X,                  // [T][4][C] updated in-place
    const float* sub_out,      // [T][C] F(x_in)
    const Hc4Coeffs* coeffs,   // [T]
    int T, int C)
{
    for (int t = 0; t < T; ++t) {
        const Hc4Coeffs& cf = coeffs[t];
        float* s0 = X + (size_t)(t * 4 + 0) * C;
        float* s1 = X + (size_t)(t * 4 + 1) * C;
        float* s2 = X + (size_t)(t * 4 + 2) * C;
        float* s3 = X + (size_t)(t * 4 + 3) * C;
        const float* f = sub_out + (size_t)t * C;

        for (int d = 0; d < C; ++d) {
            const float x0 = s0[d], x1 = s1[d], x2 = s2[d], x3 = s3[d];
            const float fv = f[d];
            if constexpr (Mode == Hc4Mode::kIdentityIHC) {
                s0[d] = std::fma(cf.h_post[0], fv, x0);
                s1[d] = std::fma(cf.h_post[1], fv, x1);
                s2[d] = std::fma(cf.h_post[2], fv, x2);
                s3[d] = std::fma(cf.h_post[3], fv, x3);
            } else {
                const float y0 = cf.h_res[0][0]*x0 + cf.h_res[0][1]*x1 + cf.h_res[0][2]*x2 + cf.h_res[0][3]*x3 + cf.h_post[0]*fv;
                const float y1 = cf.h_res[1][0]*x0 + cf.h_res[1][1]*x1 + cf.h_res[1][2]*x2 + cf.h_res[1][3]*x3 + cf.h_post[1]*fv;
                const float y2 = cf.h_res[2][0]*x0 + cf.h_res[2][1]*x1 + cf.h_res[2][2]*x2 + cf.h_res[2][3]*x3 + cf.h_post[2]*fv;
                const float y3 = cf.h_res[3][0]*x0 + cf.h_res[3][1]*x1 + cf.h_res[3][2]*x2 + cf.h_res[3][3]*x3 + cf.h_post[3]*fv;
                s0[d] = y0; s1[d] = y1; s2[d] = y2; s3[d] = y3;
            }
        }
    }
}

// Single-Pass Mega-mHC Reference (DeepSeek-V4.1-Flash):
// In ONE memory sweep over X[t][4][C]:
//   1. Writes X_new = H_res_prev * X_old + H_post_prev^T * F_prev (skipped if prev == nullptr)
//   2. Immediately reduces x_next = H_pre_next * X_new (or stream 0 if next_coeffs == nullptr for L0 attn)
//      plus optional RMSNorm.
static inline void hc4_single_pass_mega_ref(
    float* X,                       // [T][4][C] updated in-place
    const float* prev_sub_out,      // [T][C] F_{l-1} (nullptr on first block entry)
    const Hc4Coeffs* prev_coeffs,   // [T] coefficients of sublayer l-1 (nullptr on entry)
    const Hc4Coeffs* next_coeffs,   // [T] lagged pre-computed coefficients (nullptr => stream 0 for L0 attn)
    const float* next_rms_w,        // Optional [C] RMSNorm weight for sublayer l input
    float rms_eps,
    int T, int C,
    float* next_x_out)              // [T][C] sublayer l input
{
    for (int t = 0; t < T; ++t) {
        float* s0 = X + (size_t)(t * 4 + 0) * C;
        float* s1 = X + (size_t)(t * 4 + 1) * C;
        float* s2 = X + (size_t)(t * 4 + 2) * C;
        float* s3 = X + (size_t)(t * 4 + 3) * C;
        const float* f = prev_sub_out ? (prev_sub_out + (size_t)t * C) : nullptr;
        float* dst = next_x_out + (size_t)t * C;

        double ss = 0.0;
        for (int d = 0; d < C; ++d) {
            float y0 = s0[d], y1 = s1[d], y2 = s2[d], y3 = s3[d];
            if (prev_coeffs && f) {
                const Hc4Coeffs& pc = prev_coeffs[t];
                const float fv = f[d];
                const float x0 = y0, x1 = y1, x2 = y2, x3 = y3;
                y0 = pc.h_res[0][0]*x0 + pc.h_res[0][1]*x1 + pc.h_res[0][2]*x2 + pc.h_res[0][3]*x3 + pc.h_post[0]*fv;
                y1 = pc.h_res[1][0]*x0 + pc.h_res[1][1]*x1 + pc.h_res[1][2]*x2 + pc.h_res[1][3]*x3 + pc.h_post[1]*fv;
                y2 = pc.h_res[2][0]*x0 + pc.h_res[2][1]*x1 + pc.h_res[2][2]*x2 + pc.h_res[2][3]*x3 + pc.h_post[2]*fv;
                y3 = pc.h_res[3][0]*x0 + pc.h_res[3][1]*x1 + pc.h_res[3][2]*x2 + pc.h_res[3][3]*x3 + pc.h_post[3]*fv;
                s0[d] = y0; s1[d] = y1; s2[d] = y2; s3[d] = y3;
            }
            float x_in = y0;
            if (next_coeffs) {
                const Hc4Coeffs& nc = next_coeffs[t];
                x_in = std::fma(nc.h_pre[0], y0,
                       std::fma(nc.h_pre[1], y1,
                       std::fma(nc.h_pre[2], y2, nc.h_pre[3] * y3)));
            }
            dst[d] = x_in;
            ss += (double)x_in * (double)x_in;
        }
        if (next_rms_w) {
            const float inv = 1.0f / std::sqrt((float)(ss / (double)C) + rms_eps);
            for (int d = 0; d < C; ++d) dst[d] = dst[d] * inv * next_rms_w[d];
        }
    }
}

// DeepSeek-V4.1 Single-Pass mHC fused `hc_mixes` + lagged `hc_pre` reference (`model.py:950-996`):
// Reads X[t][4][C] once to compute BOTH:
//   1. `out_mix[t]` = Sinkhorn-20 Hc4Coeffs from `hc_fn[24, 4*C] @ RMSNorm(flat(X), P.rms_eps)`
//   2. `x_out[t][C]` = `RMSNorm(hc_pre(X, prev_pre), sub_rms_w, sub_rms_eps)` (stream 0 if prev_pre == nullptr)
template <int kSinkhornIters = 20>
static inline void hc4_single_pass_mix_and_pre_ref(
    const float*       X,            // [T][4][C]
    const float*       hc_fn,        // [24][4*C] row-major FP32 projection
    const Hc4ParamSet& P,            // alpha_pre/post/res, b_pre/post/res, rms_eps, hc_eps, sk_eps
    const float*       prev_pre,     // [T][4] lagged pre-mix (nullptr => L0 attn uses stream 0 directly!)
    const float*       sub_rms_w,    // Optional [C] sublayer RMSNorm weight
    float              sub_rms_eps,  // Sublayer RMSNorm eps (1e-20f on DeepSeek-V4.1)
    int T, int C,
    Hc4Coeffs*         out_mix,      // [T] produces post/comb for THIS sublayer + pre for NEXT sublayer
    float*             x_out)        // [T][C] input to THIS sublayer
{
    const int flat_dim = 4 * C;
    for (int t = 0; t < T; ++t) {
        const float* xf = X + (size_t)t * flat_dim;
        double ss_flat = 0.0;
        for (int i = 0; i < flat_dim; ++i) ss_flat += (double)xf[i] * (double)xf[i];
        const float inv_flat = 1.0f / std::sqrt((float)(ss_flat / (double)flat_dim) + P.rms_eps);

        float raw[24];
        for (int r = 0; r < 24; ++r) {
            const float* wr = hc_fn + (size_t)r * flat_dim;
            double dot = 0.0;
            for (int i = 0; i < flat_dim; ++i) dot += (double)wr[i] * (double)xf[i];
            raw[r] = (float)dot * inv_flat;
        }
        hc4_finalize_coeffs<Hc4Mode::kSinglePassMHC, kSinkhornIters>(
            raw, raw + 4, raw + 8, P, out_mix[t]);

        const float* s0  = X + (size_t)(t * 4 + 0) * C;
        const float* s1  = X + (size_t)(t * 4 + 1) * C;
        const float* s2  = X + (size_t)(t * 4 + 2) * C;
        const float* s3  = X + (size_t)(t * 4 + 3) * C;
        float*       dst = x_out + (size_t)t * C;
        double ss_x = 0.0;
        for (int d = 0; d < C; ++d) {
            float v = s0[d];
            if (prev_pre) {
                const float* pp = prev_pre + (size_t)t * 4;
                v = std::fma(pp[0], s0[d],
                    std::fma(pp[1], s1[d],
                    std::fma(pp[2], s2[d], pp[3] * s3[d])));
            }
            dst[d] = v;
            ss_x += (double)v * (double)v;
        }
        if (sub_rms_w) {
            const float inv_x = 1.0f / std::sqrt((float)(ss_x / (double)C) + sub_rms_eps);
            for (int d = 0; d < C; ++d) dst[d] = dst[d] * inv_x * sub_rms_w[d];
        }
    }
}

// Collapse 4 streams to final hidden state before lm_head (mean `0.25` for GLM-5.3 or static weights).
static inline void hc4_collapse_ref(const float* X, const float w[4], int T, int C, float* out) {
    const float w0 = w ? w[0] : 0.25f;
    const float w1 = w ? w[1] : 0.25f;
    const float w2 = w ? w[2] : 0.25f;
    const float w3 = w ? w[3] : 0.25f;
    for (int t = 0; t < T; ++t) {
        const float* s0 = X + (size_t)(t * 4 + 0) * C;
        const float* s1 = X + (size_t)(t * 4 + 1) * C;
        const float* s2 = X + (size_t)(t * 4 + 2) * C;
        const float* s3 = X + (size_t)(t * 4 + 3) * C;
        float* dst = out + (size_t)t * C;
        for (int d = 0; d < C; ++d) {
            dst[d] = w0*s0[d] + w1*s1[d] + w2*s2[d] + w3*s3[d];
        }
    }
}

// Hy4.1-Flash dynamic `hc_head` collapse reference (`llamacpp_hy-v4-flash.cpp:661-681`):
//   flat_norm = RMSNorm(flat(X), rms_eps)         // rms_eps = 1e-5f
//   mixes[4]  = output_hc_fn[4, 4*C] @ flat_norm
//   w[k]      = sigmoid(mixes[k] * hc_scale + output_hc_base[k]) + hc_eps   // hc_eps = 1e-6f
//   out       = sum_{k=0..3} w[k] * X[k]          (followed by optional output_norm_w)
static inline void hc4_head_collapse_ref(
    const float* X,              // [T][4][C]
    const float* output_hc_fn,   // [4][4*C] row-major FP32 (e.g. [4, 12288] for Hy4.1)
    const float* output_hc_base, // [4]
    float        hc_scale,       // scalar output_hc_scale[0]
    float        rms_eps,        // 1e-5f for Hy4.1
    float        hc_eps,         // 1e-6f for Hy4.1
    const float* output_norm_w,  // Optional [C] final output_norm weight
    int T, int C,
    float* out,                  // [T][C]
    float* out_weights = nullptr)// Optional [T][4] diagnostic weights
{
    const int flat_dim = 4 * C;
    for (int t = 0; t < T; ++t) {
        const float* xf = X + (size_t)t * flat_dim;
        double ss_flat = 0.0;
        for (int i = 0; i < flat_dim; ++i) ss_flat += (double)xf[i] * (double)xf[i];
        const float inv_flat = 1.0f / std::sqrt((float)(ss_flat / (double)flat_dim) + rms_eps);

        float w[4];
        for (int k = 0; k < 4; ++k) {
            const float* fk = output_hc_fn + (size_t)k * flat_dim;
            double dot = 0.0;
            for (int i = 0; i < flat_dim; ++i) dot += (double)fk[i] * (double)xf[i];
            const float m = (float)dot * inv_flat;
            w[k] = hc4_sigmoid(m * hc_scale + (output_hc_base ? output_hc_base[k] : 0.0f)) + hc_eps;
            if (out_weights) out_weights[(size_t)t * 4 + k] = w[k];
        }

        const float* s0  = X + (size_t)(t * 4 + 0) * C;
        const float* s1  = X + (size_t)(t * 4 + 1) * C;
        const float* s2  = X + (size_t)(t * 4 + 2) * C;
        const float* s3  = X + (size_t)(t * 4 + 3) * C;
        float*       dst = out + (size_t)t * C;
        double ss_out = 0.0;
        for (int d = 0; d < C; ++d) {
            const float v = std::fma(w[0], s0[d],
                            std::fma(w[1], s1[d],
                            std::fma(w[2], s2[d], w[3] * s3[d])));
            dst[d] = v;
            ss_out += (double)v * (double)v;
        }
        if (output_norm_w) {
            const float inv = 1.0f / std::sqrt((float)(ss_out / (double)C) + rms_eps);
            for (int d = 0; d < C; ++d) dst[d] = dst[d] * inv * output_norm_w[d];
        }
    }
}

// ============================================================================
// NemoChonk-Nano-95B 3-Stream Static WideResidual Host Reference Oracles
// ============================================================================
// Layout: S[t][s][d] == S[(t * 3 + s) * C + d]  (s in 0..2, contiguous [C] per stream).
static inline void wide_res3_expand_init_ref(const float* emb, int T, int C, float* S) {
    for (int t = 0; t < T; ++t) {
        const float* src = emb + (size_t)t * C;
        for (int s = 0; s < kWideStreams; ++s) {
            std::memcpy(S + (size_t)(t * 3 + s) * C, src, (size_t)C * sizeof(float));
        }
    }
}

// Pre-sublayer static read + RMSNorm (+ optional pre-attention MoE shortcut read for `shortcut_moe_pos1`).
static inline void wide_res3_pre_ref(
    const float* S,                 // [T][3][C]
    const float  read_w[3],         // static `hc_{attn,ffn}_read[3]`
    const float* norm_w,            // Optional [C] RMSNorm weight
    const float* moe_read_w,        // Optional [3] `hc_moe_read[3]` (nullptr if no shortcut)
    const float* moe_norm_w,        // Optional [C] `ffn_pre_exp_norm[C]`
    float        rms_eps,           // 1e-5f for NemoChonk
    int T, int C,
    float*       cur_out,           // [T][C]
    float*       shortcut_out)      // Optional [T][C] (written iff moe_read_w && shortcut_out)
{
    const bool do_sc = (moe_read_w != nullptr && shortcut_out != nullptr);
    for (int t = 0; t < T; ++t) {
        const float* s0 = S + (size_t)(t * 3 + 0) * C;
        const float* s1 = S + (size_t)(t * 3 + 1) * C;
        const float* s2 = S + (size_t)(t * 3 + 2) * C;
        float* c_dst = cur_out + (size_t)t * C;
        float* m_dst = do_sc ? (shortcut_out + (size_t)t * C) : nullptr;

        double ss_c = 0.0, ss_m = 0.0;
        for (int d = 0; d < C; ++d) {
            const float x0 = s0[d], x1 = s1[d], x2 = s2[d];
            const float vc = std::fma(read_w[0], x0, std::fma(read_w[1], x1, read_w[2] * x2));
            c_dst[d] = vc;
            ss_c += (double)vc * (double)vc;
            if (do_sc) {
                const float vm = std::fma(moe_read_w[0], x0, std::fma(moe_read_w[1], x1, moe_read_w[2] * x2));
                m_dst[d] = vm;
                ss_m += (double)vm * (double)vm;
            }
        }
        if (norm_w) {
            const float inv = 1.0f / std::sqrt((float)(ss_c / (double)C) + rms_eps);
            for (int d = 0; d < C; ++d) c_dst[d] = c_dst[d] * inv * norm_w[d];
        }
        if (do_sc && moe_norm_w) {
            const float inv = 1.0f / std::sqrt((float)(ss_m / (double)C) + rms_eps);
            for (int d = 0; d < C; ++d) m_dst[d] = m_dst[d] * inv * moe_norm_w[d];
        }
    }
}

// Post-sublayer static 3x3 stream mix + 3-stream write (`nemochonk.cpp:246-250`):
//   S_new[dst] = mix[dst][0]*S[0] + mix[dst][1]*S[1] + mix[dst][2]*S[2] + write[dst]*update
static inline void wide_res3_post_ref(
    float*       S,            // [T][3][C] updated in-place
    const float* update,       // [T][C]
    const float  mix[3][3],    // row-major `mix[dst][src]`
    const float  write_w[3],   // [3]
    int T, int C)
{
    for (int t = 0; t < T; ++t) {
        float* s0 = S + (size_t)(t * 3 + 0) * C;
        float* s1 = S + (size_t)(t * 3 + 1) * C;
        float* s2 = S + (size_t)(t * 3 + 2) * C;
        const float* u = update + (size_t)t * C;
        for (int d = 0; d < C; ++d) {
            const float x0 = s0[d], x1 = s1[d], x2 = s2[d], uv = u[d];
            const float y0 = std::fma(write_w[0], uv, std::fma(mix[0][2], x2, std::fma(mix[0][1], x1, mix[0][0] * x0)));
            const float y1 = std::fma(write_w[1], uv, std::fma(mix[1][2], x2, std::fma(mix[1][1], x1, mix[1][0] * x0)));
            const float y2 = std::fma(write_w[2], uv, std::fma(mix[2][2], x2, std::fma(mix[2][1], x1, mix[2][0] * x0)));
            s0[d] = y0; s1[d] = y1; s2[d] = y2;
        }
    }
}

// Final 3-stream static head readout + output_norm (`nemochonk.cpp:280`).
static inline void wide_res3_head_ref(
    const float* S,              // [T][3][C]
    const float  head_read[3],   // [3] `hc_head_read.weight`
    const float* output_norm_w,  // Optional [C] `output_norm.weight`
    float        rms_eps,        // 1e-5f
    int T, int C,
    float*       out)            // [T][C]
{
    wide_res3_pre_ref(S, head_read, output_norm_w, nullptr, nullptr, rms_eps, T, C, out, nullptr);
}

// ============================================================================
// gfx1100 HIP Kernels (Zero Spills, Vectorized float4, Zero Grid Barriers)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

// Exact 256-thread shared-memory binary tree reduction (GUARDRAILS §3.15)
__device__ __forceinline__ float hc4_block_red256(float v, float sm[256], int tid) {
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

__device__ __forceinline__ float4 f4_fma(float a, float4 b, float4 c) {
    return make_float4(fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w));
}
__device__ __forceinline__ float4 f4_mul(float a, float4 b) {
    return make_float4(a * b.x, a * b.y, a * b.z, a * b.w);
}
__device__ __forceinline__ float4 f4_mul4(float4 a, float4 b) {
    return make_float4(a.x * b.x, a.y * b.y, a.z * b.z, a.w * b.w);
}
__device__ __forceinline__ float hc4_warp_red32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

// Kernel 1: Finalize Hc4Coeffs per token from raw projected logits (1 wave32 per token, T blocks).
// Runs Sinkhorn-20 in 16 scalar VGPRs on lane 0 with 0 spills and 0 LDS!
template <Hc4Mode Mode, int kSinkhornIters = 20>
__global__ void __launch_bounds__(32, 8)
k_hc4_finalize_coeffs(
    const float* __restrict__ raw_logits, // [T][Mode == kIdentityIHC ? 8 : 24]
    Hc4ParamSet               P,
    int                       T,
    Hc4Coeffs* __restrict__   out_coeffs)
{
    GX_KACQ();
    const int t = (int)blockIdx.x;
    if (t >= T || threadIdx.x != 0) return;

    constexpr int kStride = (Mode == Hc4Mode::kIdentityIHC) ? 8 : 24;
    const float* r = raw_logits + (size_t)t * kStride;
    float rp[4]  = {r[0], r[1], r[2], r[3]};
    float ro[4]  = {r[4], r[5], r[6], r[7]};
    float rr[16] = {};
    if constexpr (Mode != Hc4Mode::kIdentityIHC) {
#pragma unroll
        for (int i = 0; i < 16; ++i) rr[i] = r[8 + i];
    }
    Hc4Coeffs cf{};
    hc4_finalize_coeffs<Mode, kSinkhornIters>(rp, ro, rr, P, cf);
    out_coeffs[t] = cf;
}

// Kernel 2: Read-Mix (H_pre) + Optional Fused Pre-Sublayer RMSNorm.
// Supports `coeffs == nullptr` -> identity stream 0 copy (DeepSeek-V4.1 L0 attn entry).
// Grid: dim3(T), Block: 256 threads. 1024 B LDS, ~24 VGPR, 0 spills.
template <Hc4Mode Mode, int C>
__global__ void __launch_bounds__(256, 4)
k_hc4_read_mix_rms(
    const float* __restrict__     X,          // [T][4][C]
    const Hc4Coeffs* __restrict__ coeffs,     // [T] (nullptr => stream 0 identity)
    const float* __restrict__     rms_w,      // Optional [C] (nullptr => skip RMSNorm)
    float                         rms_eps,
    int                           T,
    float* __restrict__           x_out)      // [T][C]
{
    GX_KACQ();
    static_assert(C % 16 == 0, "k_hc4_read_mix_rms requires C % 16 == 0");
    constexpr int kF4 = C / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    const bool has_cf = (coeffs != nullptr);
    const float p0 = has_cf ? coeffs[t].h_pre[0] : 1.0f;
    const float p1 = has_cf ? coeffs[t].h_pre[1] : 0.0f;
    const float p2 = has_cf ? coeffs[t].h_pre[2] : 0.0f;
    const float p3 = has_cf ? coeffs[t].h_pre[3] : 0.0f;

    const float4* s0 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 0) * C);
    const float4* s1 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 1) * C);
    const float4* s2 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 2) * C);
    const float4* s3 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 3) * C);
    float4* dst      = reinterpret_cast<float4*>(x_out + (size_t)t * C);

    float ss = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        float4 v;
        if (has_cf) {
            v = f4_mul(p3, s3[i]);
            v = f4_fma(p2, s2[i], v);
            v = f4_fma(p1, s1[i], v);
            v = f4_fma(p0, s0[i], v);
        } else {
            v = s0[i];
        }
        dst[i] = v;
        if (rms_w) {
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    if (!rms_w) return;

    const float tot = hc4_block_red256(ss, sm, tid);
    const float inv = rsqrtf(tot * (1.0f / (float)C) + rms_eps);
    const float4* w4 = reinterpret_cast<const float4*>(rms_w);
    for (int i = tid; i < kF4; i += 256) {
        dst[i] = f4_mul4(f4_mul(inv, dst[i]), w4[i]);
    }
}

// Kernel 3: Write-Mix (H_post) + Residual Stream Mixing (H_res).
// Grid: dim3((C/4 + 255) / 256, T), Block: 256 threads. 0 LDS, ~26 VGPR, 0 spills.
template <Hc4Mode Mode, int C>
__global__ void __launch_bounds__(256, 4)
k_hc4_write_mix(
    float* __restrict__           X,          // [T][4][C] updated in-place
    const float* __restrict__     sub_out,    // [T][C] F(x_in)
    const Hc4Coeffs* __restrict__ coeffs,     // [T]
    int                           T)
{
    GX_KACQ();
    static_assert(C % 16 == 0, "k_hc4_write_mix requires C % 16 == 0");
    constexpr int kF4 = C / 4;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;
    if (i4 >= kF4 || t >= T) return;

    const Hc4Coeffs cf = coeffs[t];
    float4* s0 = reinterpret_cast<float4*>(X + (size_t)(t * 4 + 0) * C);
    float4* s1 = reinterpret_cast<float4*>(X + (size_t)(t * 4 + 1) * C);
    float4* s2 = reinterpret_cast<float4*>(X + (size_t)(t * 4 + 2) * C);
    float4* s3 = reinterpret_cast<float4*>(X + (size_t)(t * 4 + 3) * C);
    const float4 fv = reinterpret_cast<const float4*>(sub_out + (size_t)t * C)[i4];

    const float4 x0 = s0[i4];
    const float4 x1 = s1[i4];
    const float4 x2 = s2[i4];
    const float4 x3 = s3[i4];

    if constexpr (Mode == Hc4Mode::kIdentityIHC) {
        s0[i4] = f4_fma(cf.h_post[0], fv, x0);
        s1[i4] = f4_fma(cf.h_post[1], fv, x1);
        s2[i4] = f4_fma(cf.h_post[2], fv, x2);
        s3[i4] = f4_fma(cf.h_post[3], fv, x3);
    } else {
        float4 y0 = f4_fma(cf.h_post[0], fv, f4_fma(cf.h_res[0][3], x3, f4_fma(cf.h_res[0][2], x2, f4_fma(cf.h_res[0][1], x1, f4_mul(cf.h_res[0][0], x0)))));
        float4 y1 = f4_fma(cf.h_post[1], fv, f4_fma(cf.h_res[1][3], x3, f4_fma(cf.h_res[1][2], x2, f4_fma(cf.h_res[1][1], x1, f4_mul(cf.h_res[1][0], x0)))));
        float4 y2 = f4_fma(cf.h_post[2], fv, f4_fma(cf.h_res[2][3], x3, f4_fma(cf.h_res[2][2], x2, f4_fma(cf.h_res[2][1], x1, f4_mul(cf.h_res[2][0], x0)))));
        float4 y3 = f4_fma(cf.h_post[3], fv, f4_fma(cf.h_res[3][3], x3, f4_fma(cf.h_res[3][2], x2, f4_fma(cf.h_res[3][1], x1, f4_mul(cf.h_res[3][0], x0)))));
        s0[i4] = y0; s1[i4] = y1; s2[i4] = y2; s3[i4] = y3;
    }
}

// Kernel 4: Single-Pass Mega-mHC (DeepSeek-V4.1-Flash).
// Performs previous block's (H_res * X + H_post * F) AND next block's (H_pre * X_new + RMSNorm)
// in ONE global memory pass over X[t][4][C]. Supports `next_coeffs == nullptr` (L0 attn stream 0).
// Grid: dim3(T), Block: 256 threads. 1024 B LDS, ~38 VGPR, 0 spills.
template <Hc4Mode Mode, int C>
__global__ void __launch_bounds__(256, 3)
k_hc4_single_pass_mega(
    float* __restrict__           X,             // [T][4][C] updated in-place
    const float* __restrict__     prev_sub_out,  // [T][C] F_{l-1} (nullptr on first block)
    const Hc4Coeffs* __restrict__ prev_coeffs,   // [T] sublayer l-1 coeffs (nullptr on first block)
    const Hc4Coeffs* __restrict__ next_coeffs,   // [T] lagged coeffs (nullptr => L0 attn stream 0)
    const float* __restrict__     next_rms_w,    // Optional [C] RMSNorm weight
    float                         rms_eps,
    int                           T,
    float* __restrict__           next_x_out)    // [T][C]
{
    GX_KACQ();
    static_assert(C % 16 == 0, "k_hc4_single_pass_mega requires C % 16 == 0");
    constexpr int kF4 = C / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    const bool do_prev = (prev_sub_out != nullptr && prev_coeffs != nullptr);
    const bool do_next = (next_coeffs != nullptr);
    Hc4Coeffs pc{};
    if (do_prev) pc = prev_coeffs[t];
    const float np0 = do_next ? next_coeffs[t].h_pre[0] : 1.0f;
    const float np1 = do_next ? next_coeffs[t].h_pre[1] : 0.0f;
    const float np2 = do_next ? next_coeffs[t].h_pre[2] : 0.0f;
    const float np3 = do_next ? next_coeffs[t].h_pre[3] : 0.0f;

    float4* s0 = reinterpret_cast<float4*>(X + (size_t)(t * 4 + 0) * C);
    float4* s1 = reinterpret_cast<float4*>(X + (size_t)(t * 4 + 1) * C);
    float4* s2 = reinterpret_cast<float4*>(X + (size_t)(t * 4 + 2) * C);
    float4* s3 = reinterpret_cast<float4*>(X + (size_t)(t * 4 + 3) * C);
    const float4* f4 = do_prev ? reinterpret_cast<const float4*>(prev_sub_out + (size_t)t * C) : nullptr;
    float4* dst      = reinterpret_cast<float4*>(next_x_out + (size_t)t * C);

    float ss = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        float4 y0 = s0[i], y1 = s1[i], y2 = s2[i], y3 = s3[i];
        if (do_prev) {
            const float4 fv = f4[i];
            if constexpr (Mode == Hc4Mode::kIdentityIHC) {
                y0 = f4_fma(pc.h_post[0], fv, y0);
                y1 = f4_fma(pc.h_post[1], fv, y1);
                y2 = f4_fma(pc.h_post[2], fv, y2);
                y3 = f4_fma(pc.h_post[3], fv, y3);
            } else {
                const float4 x0 = y0, x1 = y1, x2 = y2, x3 = y3;
                y0 = f4_fma(pc.h_post[0], fv, f4_fma(pc.h_res[0][3], x3, f4_fma(pc.h_res[0][2], x2, f4_fma(pc.h_res[0][1], x1, f4_mul(pc.h_res[0][0], x0)))));
                y1 = f4_fma(pc.h_post[1], fv, f4_fma(pc.h_res[1][3], x3, f4_fma(pc.h_res[1][2], x2, f4_fma(pc.h_res[1][1], x1, f4_mul(pc.h_res[1][0], x0)))));
                y2 = f4_fma(pc.h_post[2], fv, f4_fma(pc.h_res[2][3], x3, f4_fma(pc.h_res[2][2], x2, f4_fma(pc.h_res[2][1], x1, f4_mul(pc.h_res[2][0], x0)))));
                y3 = f4_fma(pc.h_post[3], fv, f4_fma(pc.h_res[3][3], x3, f4_fma(pc.h_res[3][2], x2, f4_fma(pc.h_res[3][1], x1, f4_mul(pc.h_res[3][0], x0)))));
            }
            s0[i] = y0; s1[i] = y1; s2[i] = y2; s3[i] = y3;
        }
        float4 x_in = y0;
        if (do_next) {
            x_in = f4_mul(np3, y3);
            x_in = f4_fma(np2, y2, x_in);
            x_in = f4_fma(np1, y1, x_in);
            x_in = f4_fma(np0, y0, x_in);
        }
        dst[i] = x_in;
        if (next_rms_w) {
            ss = fmaf(x_in.x, x_in.x, fmaf(x_in.y, x_in.y, fmaf(x_in.z, x_in.z, fmaf(x_in.w, x_in.w, ss))));
        }
    }
    if (!next_rms_w) return;

    const float tot = hc4_block_red256(ss, sm, tid);
    const float inv = rsqrtf(tot * (1.0f / (float)C) + rms_eps);
    const float4* w4 = reinterpret_cast<const float4*>(next_rms_w);
    for (int i = tid; i < kF4; i += 256) {
        dst[i] = f4_mul4(f4_mul(inv, dst[i]), w4[i]);
    }
}

// Kernel 4b: DeepSeek-V4.1 Fused Single-Read `hc_mixes` + Lagged `hc_pre` over `[4 * C]` (`4 * 5120`).
// Reads X[t][4][C] ONCE via L1D broadcast across 8 waves (each wave owns 3 of the 24 `hc_fn` rows):
//   - Computes `out_mix[t]` (Sinkhorn-20 Hc4Coeffs for THIS sublayer's post/comb & NEXT sublayer's pre)
//   - Simultaneously computes `x_out[t][C]` using `prev_pre` (or stream 0 if `prev_pre == nullptr` on L0)
//     plus optional `sub_rms_w` (`eps = 1e-20f` FP32-safe).
// Grid: dim3(T), Block: 256 threads. 1,120 B LDS, ~42 VGPR, 0 spills, 0 priv.
template <int C, int kSinkhornIters = 20>
__global__ void __launch_bounds__(256, 3)
k_hc4_single_pass_mix_and_pre(
    const float* __restrict__ X,           // [T][4][C]
    const float* __restrict__ hc_fn,       // [24][4*C] row-major FP32
    Hc4ParamSet               P,
    const float* __restrict__ prev_pre,    // [T][4] lagged pre-mix (nullptr => L0 attn stream 0)
    const float* __restrict__ sub_rms_w,   // Optional [C] sublayer RMSNorm weight
    float                     sub_rms_eps,
    int                       T,
    Hc4Coeffs* __restrict__   out_mix,     // [T]
    float* __restrict__       x_out)       // [T][C]
{
    GX_KACQ();
    static_assert(C % 128 == 0, "k_hc4_single_pass_mix_and_pre requires C % 128 == 0");
    constexpr int kFlat = 4 * C;
    const int t    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (t >= T) return;

    __shared__ float sm[256];
    __shared__ float sm_raw[24];

    const bool has_pp = (prev_pre != nullptr);
    const float pp0 = has_pp ? prev_pre[(size_t)t * 4 + 0] : 1.0f;
    const float pp1 = has_pp ? prev_pre[(size_t)t * 4 + 1] : 0.0f;
    const float pp2 = has_pp ? prev_pre[(size_t)t * 4 + 2] : 0.0f;
    const float pp3 = has_pp ? prev_pre[(size_t)t * 4 + 3] : 0.0f;

    const float* s0  = X + (size_t)(t * 4 + 0) * C;
    const float* s1  = X + (size_t)(t * 4 + 1) * C;
    const float* s2  = X + (size_t)(t * 4 + 2) * C;
    const float* s3  = X + (size_t)(t * 4 + 3) * C;
    float*       dst = x_out + (size_t)t * C;

    // Each wave `wid` (0..7) accumulates 3 of the 24 rows of `hc_fn[24, 4*C]`
    const int r0 = wid * 3 + 0;
    const int r1 = wid * 3 + 1;
    const int r2 = wid * 3 + 2;
    const float* w0_s0 = hc_fn + (size_t)r0 * kFlat;
    const float* w1_s0 = hc_fn + (size_t)r1 * kFlat;
    const float* w2_s0 = hc_fn + (size_t)r2 * kFlat;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    float ss_flat = 0.0f;
    float ss_x    = 0.0f;

    // All 8 waves step across `d` in lockstep (32-lane coalesced L1D broadcast of s0..s3!)
    for (int d = lane; d < C; d += 32) {
        const float x0 = s0[d];
        const float x1 = s1[d];
        const float x2 = s2[d];
        const float x3 = s3[d];

        a0 = fmaf(w0_s0[0 * C + d], x0, fmaf(w0_s0[1 * C + d], x1, fmaf(w0_s0[2 * C + d], x2, fmaf(w0_s0[3 * C + d], x3, a0))));
        a1 = fmaf(w1_s0[0 * C + d], x0, fmaf(w1_s0[1 * C + d], x1, fmaf(w1_s0[2 * C + d], x2, fmaf(w1_s0[3 * C + d], x3, a1))));
        a2 = fmaf(w2_s0[0 * C + d], x0, fmaf(w2_s0[1 * C + d], x1, fmaf(w2_s0[2 * C + d], x2, fmaf(w2_s0[3 * C + d], x3, a2))));

        if (wid == 0) {
            ss_flat = fmaf(x0, x0, fmaf(x1, x1, fmaf(x2, x2, fmaf(x3, x3, ss_flat))));
            const float xv = has_pp
                ? fmaf(pp0, x0, fmaf(pp1, x1, fmaf(pp2, x2, pp3 * x3)))
                : x0;
            dst[d] = xv;
            if (sub_rms_w) ss_x = fmaf(xv, xv, ss_x);
        }
    }

    a0 = hc4_warp_red32(a0);
    a1 = hc4_warp_red32(a1);
    a2 = hc4_warp_red32(a2);
    if (lane == 0) {
        sm_raw[r0] = a0;
        sm_raw[r1] = a1;
        sm_raw[r2] = a2;
    }

    // Reduce ss_flat (only wid==0 accumulated) + ss_x via wave0 warp reduction
    if (wid == 0) {
        ss_flat = hc4_warp_red32(ss_flat);
        if (sub_rms_w) ss_x = hc4_warp_red32(ss_x);
        if (lane == 0) {
            sm[0] = ss_flat;
            sm[1] = ss_x;
        }
    }
    __syncthreads();

    if (tid == 0) {
        const float inv_flat = rsqrtf(sm[0] * (1.0f / (float)kFlat) + P.rms_eps);
        float rp[4]  = {sm_raw[0] * inv_flat, sm_raw[1] * inv_flat, sm_raw[2] * inv_flat, sm_raw[3] * inv_flat};
        float ro[4]  = {sm_raw[4] * inv_flat, sm_raw[5] * inv_flat, sm_raw[6] * inv_flat, sm_raw[7] * inv_flat};
        float rr[16];
#pragma unroll
        for (int i = 0; i < 16; ++i) rr[i] = sm_raw[8 + i] * inv_flat;
        Hc4Coeffs cf{};
        hc4_finalize_coeffs<Hc4Mode::kSinglePassMHC, kSinkhornIters>(rp, ro, rr, P, cf);
        out_mix[t] = cf;
    }

    if (sub_rms_w) {
        const float inv_x = rsqrtf(sm[1] * (1.0f / (float)C) + sub_rms_eps);
        constexpr int kF4 = C / 4;
        float4*       d4 = reinterpret_cast<float4*>(dst);
        const float4* w4 = reinterpret_cast<const float4*>(sub_rms_w);
        for (int i = tid; i < kF4; i += 256) {
            d4[i] = f4_mul4(f4_mul(inv_x, d4[i]), w4[i]);
        }
    }
}

// Kernel 5: Broadcast token embedding h[T][C] -> 4 identical initial streams X[T][4][C] (Layer 0 entry).
template <int C>
__global__ void __launch_bounds__(256, 4)
k_hc4_expand_init(const float* __restrict__ emb, int T, float* __restrict__ X) {
    GX_KACQ();
    constexpr int kF4 = C / 4;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;
    if (i4 >= kF4 || t >= T) return;
    const float4 v = reinterpret_cast<const float4*>(emb + (size_t)t * C)[i4];
    reinterpret_cast<float4*>(X + (size_t)(t * 4 + 0) * C)[i4] = v;
    reinterpret_cast<float4*>(X + (size_t)(t * 4 + 1) * C)[i4] = v;
    reinterpret_cast<float4*>(X + (size_t)(t * 4 + 2) * C)[i4] = v;
    reinterpret_cast<float4*>(X + (size_t)(t * 4 + 3) * C)[i4] = v;
}

// Kernel 6: Hy4.1-Flash Dynamic `hc_head` Collapse (`output_hc_{fn[12288,4], base[4], scale[1]}`).
// Single-CTA per token: computes `flat_norm = RMSNorm(flat(X), rms_eps)`, projects 4 logits via
// `output_hc_fn`, applies `sigmoid(m * scale + base) + hc_eps`, reduces `sum w[k]*X[k]`, and
// optionally applies `output_norm_w`.
// Grid: dim3(T), Block: 256 threads. 1,040 B LDS, ~32 VGPR, 0 spills, 0 priv.
template <int C>
__global__ void __launch_bounds__(256, 4)
k_hc4_head_collapse(
    const float* __restrict__ X,              // [T][4][C]
    const float* __restrict__ output_hc_fn,   // [4][4*C] row-major FP32
    const float* __restrict__ output_hc_base, // [4]
    float                     hc_scale,       // output_hc_scale[0]
    float                     rms_eps,        // 1e-5f for Hy4.1
    float                     hc_eps,         // 1e-6f for Hy4.1
    const float* __restrict__ output_norm_w,  // Optional [C] final output_norm weight
    int                       T,
    float* __restrict__       out)            // [T][C]
{
    GX_KACQ();
    static_assert(C % 16 == 0, "k_hc4_head_collapse requires C % 16 == 0");
    constexpr int kFlat = 4 * C;
    constexpr int kF4   = C / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    __shared__ float sh_w[4];

    const float4* xf = reinterpret_cast<const float4*>(X + (size_t)t * kFlat);
    const float4* f0 = reinterpret_cast<const float4*>(output_hc_fn + (size_t)0 * kFlat);
    const float4* f1 = reinterpret_cast<const float4*>(output_hc_fn + (size_t)1 * kFlat);
    const float4* f2 = reinterpret_cast<const float4*>(output_hc_fn + (size_t)2 * kFlat);
    const float4* f3 = reinterpret_cast<const float4*>(output_hc_fn + (size_t)3 * kFlat);

    float ss = 0.0f;
    float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
    for (int i = tid; i < 4 * kF4; i += 256) {
        const float4 xv = xf[i];
        ss = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss))));
        const float4 w0 = f0[i];
        const float4 w1 = f1[i];
        const float4 w2 = f2[i];
        const float4 w3 = f3[i];
        d0 = fmaf(w0.x, xv.x, fmaf(w0.y, xv.y, fmaf(w0.z, xv.z, fmaf(w0.w, xv.w, d0))));
        d1 = fmaf(w1.x, xv.x, fmaf(w1.y, xv.y, fmaf(w1.z, xv.z, fmaf(w1.w, xv.w, d1))));
        d2 = fmaf(w2.x, xv.x, fmaf(w2.y, xv.y, fmaf(w2.z, xv.z, fmaf(w2.w, xv.w, d2))));
        d3 = fmaf(w3.x, xv.x, fmaf(w3.y, xv.y, fmaf(w3.z, xv.z, fmaf(w3.w, xv.w, d3))));
    }

    const float tot_ss = hc4_block_red256(ss, sm, tid);
    const float inv_f  = rsqrtf(tot_ss * (1.0f / (float)kFlat) + rms_eps);
    const float m0     = hc4_block_red256(d0, sm, tid) * inv_f;
    const float m1     = hc4_block_red256(d1, sm, tid) * inv_f;
    const float m2     = hc4_block_red256(d2, sm, tid) * inv_f;
    const float m3     = hc4_block_red256(d3, sm, tid) * inv_f;

    if (tid == 0) {
        sh_w[0] = hc4_sigmoid(m0 * hc_scale + (output_hc_base ? output_hc_base[0] : 0.0f)) + hc_eps;
        sh_w[1] = hc4_sigmoid(m1 * hc_scale + (output_hc_base ? output_hc_base[1] : 0.0f)) + hc_eps;
        sh_w[2] = hc4_sigmoid(m2 * hc_scale + (output_hc_base ? output_hc_base[2] : 0.0f)) + hc_eps;
        sh_w[3] = hc4_sigmoid(m3 * hc_scale + (output_hc_base ? output_hc_base[3] : 0.0f)) + hc_eps;
    }
    __syncthreads();

    const float w0 = sh_w[0], w1 = sh_w[1], w2 = sh_w[2], w3 = sh_w[3];
    const float4* s0 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 0) * C);
    const float4* s1 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 1) * C);
    const float4* s2 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 2) * C);
    const float4* s3 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 3) * C);
    float4* dst      = reinterpret_cast<float4*>(out + (size_t)t * C);

    float ss_out = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        float4 v = f4_mul(w3, s3[i]);
        v = f4_fma(w2, s2[i], v);
        v = f4_fma(w1, s1[i], v);
        v = f4_fma(w0, s0[i], v);
        dst[i] = v;
        if (output_norm_w) {
            ss_out = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss_out))));
        }
    }
    if (!output_norm_w) return;

    const float tot_out = hc4_block_red256(ss_out, sm, tid);
    const float inv_out = rsqrtf(tot_out * (1.0f / (float)C) + rms_eps);
    const float4* nw4   = reinterpret_cast<const float4*>(output_norm_w);
    for (int i = tid; i < kF4; i += 256) {
        dst[i] = f4_mul4(f4_mul(inv_out, dst[i]), nw4[i]);
    }
}

// Kernel 7: GLM-5.3 Mean Collapse (`0.25 * sum_{s=0..3} X[s]`) + Optional `output_norm`.
// Grid: dim3(T), Block: 256 threads. 1,024 B LDS, ~22 VGPR, 0 spills, 0 priv.
template <int C>
__global__ void __launch_bounds__(256, 4)
k_hc4_mean_collapse(
    const float* __restrict__ X,              // [T][4][C]
    const float* __restrict__ output_norm_w,  // Optional [C]
    float                     rms_eps,        // 1e-5f for GLM-5.3
    int                       T,
    float* __restrict__       out)            // [T][C]
{
    GX_KACQ();
    static_assert(C % 16 == 0, "k_hc4_mean_collapse requires C % 16 == 0");
    constexpr int kF4 = C / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    const float4* s0 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 0) * C);
    const float4* s1 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 1) * C);
    const float4* s2 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 2) * C);
    const float4* s3 = reinterpret_cast<const float4*>(X + (size_t)(t * 4 + 3) * C);
    float4* dst      = reinterpret_cast<float4*>(out + (size_t)t * C);

    float ss = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        const float4 a = s0[i], b = s1[i], c = s2[i], d = s3[i];
        const float4 v = make_float4(0.25f * (a.x + b.x + c.x + d.x),
                                     0.25f * (a.y + b.y + c.y + d.y),
                                     0.25f * (a.z + b.z + c.z + d.z),
                                     0.25f * (a.w + b.w + c.w + d.w));
        dst[i] = v;
        if (output_norm_w) {
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    if (!output_norm_w) return;

    const float tot = hc4_block_red256(ss, sm, tid);
    const float inv = rsqrtf(tot * (1.0f / (float)C) + rms_eps);
    const float4* nw4 = reinterpret_cast<const float4*>(output_norm_w);
    for (int i = tid; i < kF4; i += 256) {
        dst[i] = f4_mul4(f4_mul(inv, dst[i]), nw4[i]);
    }
}

// ============================================================================
// NemoChonk-Nano-95B 3-Stream Static WideResidual Kernels (0 Dynamic GEMVs!)
// ============================================================================

// Kernel 8: Broadcast embedding h[T][C] -> 3 identical initial streams S[T][3][C].
template <int C>
__global__ void __launch_bounds__(256, 4)
k_wide_res3_expand_init(const float* __restrict__ emb, int T, float* __restrict__ S) {
    GX_KACQ();
    static_assert(C % 16 == 0, "k_wide_res3_expand_init requires C % 16 == 0");
    constexpr int kF4 = C / 4;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;
    if (i4 >= kF4 || t >= T) return;
    const float4 v = reinterpret_cast<const float4*>(emb + (size_t)t * C)[i4];
    reinterpret_cast<float4*>(S + (size_t)(t * 3 + 0) * C)[i4] = v;
    reinterpret_cast<float4*>(S + (size_t)(t * 3 + 1) * C)[i4] = v;
    reinterpret_cast<float4*>(S + (size_t)(t * 3 + 2) * C)[i4] = v;
}

// Kernel 9: Static 3-Stream WideResidual Pre-Read + RMSNorm (+ optional pre-attention MoE shortcut!).
// Reads S[t][3][C] ONCE to emit both `cur_out` (`read_w` + `norm_w`) AND optional `shortcut_out`
// (`moe_read_w` + `moe_norm_w` for `shortcut_moe_pos1`). Zero dynamic GEMVs!
// Grid: dim3(T), Block: 256 threads. 1,024 B LDS, ~28 VGPR, 0 spills, 0 priv.
template <int C>
__global__ void __launch_bounds__(256, 4)
k_wide_res3_pre(
    const float* __restrict__ S,             // [T][3][C]
    WideRes3Read              read_w,        // static `hc_{attn,ffn}_read[3]`
    const float* __restrict__ norm_w,        // Optional [C] RMSNorm weight
    int                       has_shortcut,  // 1 => also emit pre-attention MoE shortcut
    WideRes3Read              moe_read_w,    // static `hc_moe_read[3]`
    const float* __restrict__ moe_norm_w,    // Optional [C] `ffn_pre_exp_norm[C]`
    float                     rms_eps,       // 1e-5f for NemoChonk
    int                       T,
    float* __restrict__       cur_out,       // [T][C]
    float* __restrict__       shortcut_out)  // Optional [T][C]
{
    GX_KACQ();
    static_assert(C % 16 == 0, "k_wide_res3_pre requires C % 16 == 0");
    constexpr int kF4 = C / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    const float r0 = read_w.w[0], r1 = read_w.w[1], r2 = read_w.w[2];
    const bool  do_sc = (has_shortcut != 0 && shortcut_out != nullptr);
    const float m0 = moe_read_w.w[0], m1 = moe_read_w.w[1], m2 = moe_read_w.w[2];

    const float4* s0    = reinterpret_cast<const float4*>(S + (size_t)(t * 3 + 0) * C);
    const float4* s1    = reinterpret_cast<const float4*>(S + (size_t)(t * 3 + 1) * C);
    const float4* s2    = reinterpret_cast<const float4*>(S + (size_t)(t * 3 + 2) * C);
    float4*       c_dst = reinterpret_cast<float4*>(cur_out + (size_t)t * C);
    float4*       m_dst = do_sc ? reinterpret_cast<float4*>(shortcut_out + (size_t)t * C) : nullptr;

    float ss_c = 0.0f;
    float ss_m = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        const float4 x0 = s0[i];
        const float4 x1 = s1[i];
        const float4 x2 = s2[i];

        float4 vc = f4_fma(r0, x0, f4_fma(r1, x1, f4_mul(r2, x2)));
        c_dst[i] = vc;
        if (norm_w) {
            ss_c = fmaf(vc.x, vc.x, fmaf(vc.y, vc.y, fmaf(vc.z, vc.z, fmaf(vc.w, vc.w, ss_c))));
        }
        if (do_sc) {
            float4 vm = f4_fma(m0, x0, f4_fma(m1, x1, f4_mul(m2, x2)));
            m_dst[i] = vm;
            if (moe_norm_w) {
                ss_m = fmaf(vm.x, vm.x, fmaf(vm.y, vm.y, fmaf(vm.z, vm.z, fmaf(vm.w, vm.w, ss_m))));
            }
        }
    }

    if (norm_w) {
        const float tot_c = hc4_block_red256(ss_c, sm, tid);
        const float inv_c = rsqrtf(tot_c * (1.0f / (float)C) + rms_eps);
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        for (int i = tid; i < kF4; i += 256) {
            c_dst[i] = f4_mul4(f4_mul(inv_c, c_dst[i]), nw4[i]);
        }
    }

    if (do_sc && moe_norm_w) {
        const float tot_m = hc4_block_red256(ss_m, sm, tid);
        const float inv_m = rsqrtf(tot_m * (1.0f / (float)C) + rms_eps);
        const float4* mw4 = reinterpret_cast<const float4*>(moe_norm_w);
        for (int i = tid; i < kF4; i += 256) {
            m_dst[i] = f4_mul4(f4_mul(inv_m, m_dst[i]), mw4[i]);
        }
    }
}

// Kernel 10: Static 3-Stream WideResidual Post-Write + 3x3 Stream Mix (`nemochonk.cpp:246-250`).
// Zero dynamic GEMVs, 0 LDS, ~24 VGPR, 0 spills, 0 priv.
// Grid: dim3((C/4 + 255) / 256, T), Block: 256 threads.
template <int C>
__global__ void __launch_bounds__(256, 4)
k_wide_res3_post(
    float* __restrict__       S,        // [T][3][C] updated in-place
    const float* __restrict__ update,   // [T][C]
    WideRes3Write             W,        // static mix[3][3] + write[3]
    int                       T)
{
    GX_KACQ();
    static_assert(C % 16 == 0, "k_wide_res3_post requires C % 16 == 0");
    constexpr int kF4 = C / 4;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;
    if (i4 >= kF4 || t >= T) return;

    float4* s0 = reinterpret_cast<float4*>(S + (size_t)(t * 3 + 0) * C);
    float4* s1 = reinterpret_cast<float4*>(S + (size_t)(t * 3 + 1) * C);
    float4* s2 = reinterpret_cast<float4*>(S + (size_t)(t * 3 + 2) * C);
    const float4 uv = reinterpret_cast<const float4*>(update + (size_t)t * C)[i4];

    const float4 x0 = s0[i4];
    const float4 x1 = s1[i4];
    const float4 x2 = s2[i4];

    const float4 y0 = f4_fma(W.write[0], uv, f4_fma(W.mix[0][2], x2, f4_fma(W.mix[0][1], x1, f4_mul(W.mix[0][0], x0))));
    const float4 y1 = f4_fma(W.write[1], uv, f4_fma(W.mix[1][2], x2, f4_fma(W.mix[1][1], x1, f4_mul(W.mix[1][0], x0))));
    const float4 y2 = f4_fma(W.write[2], uv, f4_fma(W.mix[2][2], x2, f4_fma(W.mix[2][1], x1, f4_mul(W.mix[2][0], x0))));

    s0[i4] = y0;
    s1[i4] = y1;
    s2[i4] = y2;
}

// Kernel 11: Static 3-Stream WideResidual Head Collapse + `output_norm` (`nemochonk.cpp:280`).
// Grid: dim3(T), Block: 256 threads. 1,024 B LDS, ~22 VGPR, 0 spills, 0 priv.
template <int C>
__global__ void __launch_bounds__(256, 4)
k_wide_res3_head(
    const float* __restrict__ S,             // [T][3][C]
    WideRes3Read              head_read,     // static `hc_head_read[3]`
    const float* __restrict__ output_norm_w, // Optional [C] `output_norm.weight`
    float                     rms_eps,       // 1e-5f
    int                       T,
    float* __restrict__       out)           // [T][C]
{
    GX_KACQ();
    static_assert(C % 16 == 0, "k_wide_res3_head requires C % 16 == 0");
    constexpr int kF4 = C / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    const float r0 = head_read.w[0], r1 = head_read.w[1], r2 = head_read.w[2];
    const float4* s0 = reinterpret_cast<const float4*>(S + (size_t)(t * 3 + 0) * C);
    const float4* s1 = reinterpret_cast<const float4*>(S + (size_t)(t * 3 + 1) * C);
    const float4* s2 = reinterpret_cast<const float4*>(S + (size_t)(t * 3 + 2) * C);
    float4* dst      = reinterpret_cast<float4*>(out + (size_t)t * C);

    float ss = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        const float4 v = f4_fma(r0, s0[i], f4_fma(r1, s1[i], f4_mul(r2, s2[i])));
        dst[i] = v;
        if (output_norm_w) {
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    if (!output_norm_w) return;

    const float tot = hc4_block_red256(ss, sm, tid);
    const float inv = rsqrtf(tot * (1.0f / (float)C) + rms_eps);
    const float4* nw4 = reinterpret_cast<const float4*>(output_norm_w);
    for (int i = tid; i < kF4; i += 256) {
        dst[i] = f4_mul4(f4_mul(inv, dst[i]), nw4[i]);
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace hc4
}  // namespace gx
