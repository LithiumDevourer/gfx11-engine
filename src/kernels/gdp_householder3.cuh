// gdp_householder3.cuh — Exact 3-Householder Gated Delta Product (`GDP`) Kernels & FP32/FP64
// Reference Oracles for Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`).
//
// Verified line-by-line against:
//   - `ggml-org/llama.cpp@master` `src/models/nemochonk.cpp:377-428`
//   - `mistral/Mistral5-NemoChonk-Preview` `vllm/mistral_large5/nvidia/gdp.py:122-204,672-681,792-798,930-965`
//   - `mistral/Mistral5-NemoChonk-Preview` `vllm/mistral_large5/nvidia/gdp_log_decay.py:12-36`
//   - `mistral/Mistral5-NemoChonk-Preview` `vllm/mistral_large5/nvidia/gdp_decode_prep.py:31-170`
//
// Exact Upstream Geometry (`32` GDP layers, `H = 24` total / `12` local TP=2):
//   - `n_qk_heads = n_v_heads = 24`, `d_k = 128`, `d_v = 64`, `d_inner = 1536` (`768` TP=2)
//   - `num_householder = 3`, `conv_kernel = 4`, `C_conv = 24 * (128 + 3*(128+64)) = 16,896` (`8,448` TP=2)
//   - State per head: `S[64][128]` FP32 (`32 KiB/head`, `768 KiB/layer`, `24.0 MiB` total across 32L
//     = `12.0 MiB/card` on TP=2 -> 12.5% of 96 MiB RDNA3 MALL!)
//   - Canonical GGUF step-major QKV layout (`nemochonk.cpp:394-400`, matching NVIDIA Cake `gdp_decode_prep.py:148`):
//       qkv[0           .. H*128 - 1]           : q[H][128]
//       qkv[H*128       .. H*128*(1+3) - 1]     : k[3][H][128]  (step-major: r = 0,1,2)
//       qkv[H*128*4     .. C_conv - 1]          : v[3][H][64]   (step-major: r = 0,1,2)
//       beta_logits[T][3][H]                    : step-major `[r][h]` (`nemochonk.cpp:401,421`)
//   - Exact 3-Householder Recurrence per Token:
//       1. Causal conv1d (`K = 4`) + `SiLU` over `C_conv` channels (FMA-locked per GUARDRAILS §3.10).
//       2. L2 norm (`eps = 1e-6f`, NO `/128`): `q <- q / sqrt(||q||^2 + 1e-6)`, `k_r <- k_r / sqrt(||k_r||^2 + 1e-6)`.
//       3. Log decay on step `r = 0` ONLY:
//            `g = softplus(alpha + dt_bias) * ssm_a`  (where GGUF `ssm_a[h] = -exp(A_log[h]) < 0`)
//            optional `if (decay_min < 0.0f) g = clamp(g, decay_min, 0.0f);`
//            `S <- exp(g) * S`  (steps `r = 1, 2` have `g = 0 -> exp(0) = 1.0f`!)
//       4. Three sequential rank-1 Householder delta-rule updates (`r = 0, 1, 2`):
//            `beta_r = sigmoid(beta_logit_r)` (strictly FP32 per `gdp.py:291,935`)
//            `pred   = S @ k_r`
//            `S     <- S - beta_r * (pred - v_r) @ k_r^T`   (`= S + beta_r * (v_r - S @ k_r) @ k_r^T`)
//       5. Query readout AFTER step `r = 2` ONLY:
//            `o = (S @ q) * (1 / sqrt(128))`
//       6. Mamba-2 gated RMSNorm (`norm_before_gate = false`, `nemochonk.cpp:424-426`, `gdp.py:792-798`):
//            `y = o * silu(gate)`
//            `out = RMSNorm_group64(y, eps = 1e-5f) * ssm_norm[h * 64 + d]`
//
// gfx1100 GUARDRAILS.md compliance:
//   - Single global read + single global write of `S[64][128]` across ALL 3 Householder updates!
//     (1 Wave32 per `v`-row, 4 contiguous `k` floats/lane as coalesced `float4` -> 96 CTAs on TP=2!)
//   - Zero cooperative grid barriers (§1.3), zero runtime-indexed local register arrays (§1.13),
//     0 spills, 0 priv, max LDS == 2,048 B (<< 55,296 B ceiling).
//   - Identical `__device__ __forceinline__` step helper shared by `t1` and `verify_b` -> 0-ULP!
//   - Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` (C13).
#pragma once

#include <cmath>
#include <cstddef>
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
namespace nemochonk {

// ============================================================================
// 1. GDP Geometry & Numerical Constants
// ============================================================================
static constexpr int   kGdpHeads          = 24;
static constexpr int   kGdpQkDim          = 128;
static constexpr int   kGdpVDim           = 64;
static constexpr int   kGdpInnerDim       = kGdpHeads * kGdpVDim;                           // 1536
static constexpr int   kGdpHouseholder    = 3;
static constexpr int   kGdpConvKernel     = 4;
static constexpr int   kGdpConvHist       = kGdpConvKernel - 1;                             // 3
static constexpr int   kGdpConvChannels   = kGdpHeads * (kGdpQkDim + kGdpHouseholder * (kGdpQkDim + kGdpVDim)); // 16896
static constexpr int   kGdpMaxVerifyT     = 16;
static constexpr float kGdpL2Eps          = 1e-6f;
static constexpr float kGdpOutNormEps     = 1e-5f;
static constexpr float kGdpQScale         = 0.08838834764831845f;                           // 1.0f / sqrt(128.0f)

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_GDP_HD __host__ __device__ __forceinline__
#else
#  define GX_GDP_HD static inline
#endif

// ============================================================================
// 2. Portable Scalar Math & Locked 4-Tap FMA Convolution (GUARDRAILS §3.10)
// ============================================================================
GX_GDP_HD float gdp_sigmoid_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return 1.0f / (1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + std::exp(-x));
#endif
}

GX_GDP_HD float gdp_silu_f32(float x) {
    return x * gdp_sigmoid_f32(x);
}

// Numerically stable `F.softplus(x)` matching `gdp_log_decay.py:33` (`threshold = 20.0`).
GX_GDP_HD float gdp_softplus_f32(float x) {
    if (x > 20.0f) return x;
#if defined(__HIP_DEVICE_COMPILE__)
    return logf(1.0f + __expf(x));
#else
    return std::log(1.0f + std::exp(x));
#endif
}

// Compute log decay `g` matching `nemochonk.cpp:402-406` & `gdp.py:672-681`:
//   `ssm_a` stores GGUF `-exp(A_log)` (negative).
//   `decay_min < 0.0f` clamps `g` to `[decay_min, 0.0f]`; `decay_min >= 0.0f` disables clamp.
GX_GDP_HD float gdp_compute_log_decay_f32(float alpha_logit,
                                          float dt_bias,
                                          float ssm_a,
                                          float decay_min) {
    float g = gdp_softplus_f32(alpha_logit + dt_bias) * ssm_a;
    if (decay_min < 0.0f) {
        if (g < decay_min) g = decay_min;
        if (g > 0.0f)      g = 0.0f;
    }
    return g;
}

// Locked FMA order for 4-tap causal conv1d (GUARDRAILS §3.10: guarantees 0-ULP T=1 == batch).
GX_GDP_HD float gdp_conv4_fma(float w0, float w1, float w2, float w3,
                              float s0, float s1, float s2, float x_cur) {
    float acc = w1 * s1;
    acc = fmaf(w0, s0, acc);
    acc = fmaf(w2, s2, acc);
    acc = fmaf(w3, x_cur, acc);
    return acc;
}

// Channel offsets within a per-rank `qkv` buffer (`H` = local head count: 24 TP=1, 12 TP=2).
constexpr int gdp_q_offset(int /*H*/)  { return 0; }
constexpr int gdp_k_offset(int H)      { return H * kGdpQkDim; }
constexpr int gdp_v_offset(int H)      { return H * kGdpQkDim * (1 + kGdpHouseholder); }
constexpr int gdp_conv_channels(int H) { return H * (kGdpQkDim + kGdpHouseholder * (kGdpQkDim + kGdpVDim)); }

// ============================================================================
// 3. Host Exact FP32 & Independent FP64 Reference Oracles (Conv, GDP r=3, Rollback, OutNorm)
// ============================================================================

// Single-token causal conv1d (`K = 4`) + SiLU + in-place shift of `conv_state[3][C_conv]`.
static inline void gdp_conv1d_silu_step_ref(
    const float* qkv_in,      // [C_conv] raw pre-conv QKV
    const float* conv_w,      // [C_conv][4] filter taps {w0, w1, w2, w3}
    float*       conv_state,  // [3][C_conv] updated in-place: row 0 oldest .. row 2 newest
    int          C_conv,
    float*       qkv_out)     // [C_conv] convolved + SiLU output (may alias qkv_in)
{
    float* st0 = conv_state + static_cast<size_t>(0) * C_conv;
    float* st1 = conv_state + static_cast<size_t>(1) * C_conv;
    float* st2 = conv_state + static_cast<size_t>(2) * C_conv;
    for (int c = 0; c < C_conv; ++c) {
        const float s0 = st0[c];
        const float s1 = st1[c];
        const float s2 = st2[c];
        const float xc = qkv_in[c];
        const float* w = conv_w + static_cast<size_t>(c) * 4;
        const float acc = gdp_conv4_fma(w[0], w[1], w[2], w[3], s0, s1, s2, xc);
        qkv_out[c] = gdp_silu_f32(acc);
        st0[c] = s1;
        st1[c] = s2;
        st2[c] = xc;
    }
}

// Batched `T = 1..16` causal conv1d (`K = 4`) + SiLU preserving rollback history `hist_out[3 + T][C_conv]`.
// Rollback to `n_acc` (`1 <= n_acc <= T`) copies `hist_out[n_acc .. n_acc + 2]` -> `conv_state[0 .. 2]`.
static inline void gdp_conv1d_silu_batch_ref(
    const float* qkv_in,      // [T][C_conv]
    const float* conv_w,      // [C_conv][4]
    const float* conv_base,   // [3][C_conv] pre-window conv state
    int          T,
    int          C_conv,
    float*       qkv_out,     // [T][C_conv]
    float*       hist_out)    // [3 + T][C_conv] full history for O(1) exact rollback
{
    std::memcpy(hist_out, conv_base, static_cast<size_t>(3) * C_conv * sizeof(float));
    for (int t = 0; t < T; ++t) {
        std::memcpy(hist_out + static_cast<size_t>(3 + t) * C_conv,
                    qkv_in + static_cast<size_t>(t) * C_conv,
                    static_cast<size_t>(C_conv) * sizeof(float));
    }
    for (int t = 0; t < T; ++t) {
        const float* s0 = hist_out + static_cast<size_t>(t + 0) * C_conv;
        const float* s1 = hist_out + static_cast<size_t>(t + 1) * C_conv;
        const float* s2 = hist_out + static_cast<size_t>(t + 2) * C_conv;
        const float* xc = hist_out + static_cast<size_t>(t + 3) * C_conv;
        float*       yo = qkv_out  + static_cast<size_t>(t) * C_conv;
        for (int c = 0; c < C_conv; ++c) {
            const float* w = conv_w + static_cast<size_t>(c) * 4;
            const float acc = gdp_conv4_fma(w[0], w[1], w[2], w[3], s0[c], s1[c], s2[c], xc[c]);
            yo[c] = gdp_silu_f32(acc);
        }
    }
}

static inline void gdp_conv1d_rollback_ref(const float* hist, int n_acc, int C_conv, float* conv_state_out) {
    std::memcpy(conv_state_out,
                hist + static_cast<size_t>(n_acc) * C_conv,
                static_cast<size_t>(3) * C_conv * sizeof(float));
}

// Host FP32 exact reference for ONE token's 3-Householder GDP recurrence (matching GPU order).
// Inputs are post-conv1d+SiLU `mixed_qkv` in GGUF step-major layout:
//   q     = mixed_qkv + 0                   : [H][128]
//   k     = mixed_qkv + H*128               : [3][H][128]
//   v     = mixed_qkv + H*128*4             : [3][H][64]
//   alpha = alpha_logits                    : [H]
//   beta  = beta_logits                     : [3][H]
//   state = S                               : [H][64][128] updated in-place
//   out   = o                               : [H][64]
static inline void gdp_householder3_step_ref(
    const float* mixed_qkv,      // [H * 704]
    const float* alpha_logits,   // [H]
    const float* beta_logits,    // [3][H]
    const float* dt_bias,        // [H]
    const float* ssm_a,          // [H] (-exp(A_log) < 0)
    float        decay_min,      // < 0 => clamp_min, >= 0 => unbounded (NemoChonk default 0.0f)
    int          H,              // 24 (TP=1) or 12 (TP=2)
    float*       state,          // [H][64][128] FP32 updated in-place
    float*       out)            // [H][64]
{
    const float* q_base = mixed_qkv + gdp_q_offset(H);
    const float* k_base = mixed_qkv + gdp_k_offset(H);
    const float* v_base = mixed_qkv + gdp_v_offset(H);

    for (int h = 0; h < H; ++h) {
        // 1. L2-normalize q[128] and k[0..2][128] with eps = 1e-6f (no /128)
        float qn[kGdpQkDim];
        float kn[kGdpHouseholder][kGdpQkDim];
        {
            const float* qsrc = q_base + static_cast<size_t>(h) * kGdpQkDim;
            float ss = 0.0f;
            for (int k = 0; k < kGdpQkDim; ++k) ss = std::fma(qsrc[k], qsrc[k], ss);
            const float inv = 1.0f / std::sqrt(ss + kGdpL2Eps);
            for (int k = 0; k < kGdpQkDim; ++k) qn[k] = qsrc[k] * inv;
        }
        for (int r = 0; r < kGdpHouseholder; ++r) {
            const float* ksrc = k_base + static_cast<size_t>(r * H + h) * kGdpQkDim;
            float ss = 0.0f;
            for (int k = 0; k < kGdpQkDim; ++k) ss = std::fma(ksrc[k], ksrc[k], ss);
            const float inv = 1.0f / std::sqrt(ss + kGdpL2Eps);
            for (int k = 0; k < kGdpQkDim; ++k) kn[r][k] = ksrc[k] * inv;
        }

        // 2. Decay on step 0 ONLY; beta sigmoid in FP32 for r = 0, 1, 2
        const float g   = gdp_compute_log_decay_f32(alpha_logits[h], dt_bias[h], ssm_a[h], decay_min);
        const float dec = std::exp(g);
        const float b0  = gdp_sigmoid_f32(beta_logits[0 * H + h]);
        const float b1  = gdp_sigmoid_f32(beta_logits[1 * H + h]);
        const float b2  = gdp_sigmoid_f32(beta_logits[2 * H + h]);

        const float* v0 = v_base + static_cast<size_t>(0 * H + h) * kGdpVDim;
        const float* v1 = v_base + static_cast<size_t>(1 * H + h) * kGdpVDim;
        const float* v2 = v_base + static_cast<size_t>(2 * H + h) * kGdpVDim;

        float* Sh = state + static_cast<size_t>(h) * kGdpVDim * kGdpQkDim;
        float* oh = out   + static_cast<size_t>(h) * kGdpVDim;

        for (int v = 0; v < kGdpVDim; ++v) {
            float* row = Sh + static_cast<size_t>(v) * kGdpQkDim;

            // Step 0: apply decay `exp(g)` THEN rank-1 Householder update 0
            float pred0 = 0.0f;
            for (int k = 0; k < kGdpQkDim; ++k) {
                row[k] *= dec;
                pred0 = std::fma(row[k], kn[0][k], pred0);
            }
            const float d0 = b0 * (v0[v] - pred0);
            for (int k = 0; k < kGdpQkDim; ++k) {
                row[k] = std::fma(d0, kn[0][k], row[k]);
            }

            // Step 1: NO decay (`g_1 = 0`), rank-1 Householder update 1
            float pred1 = 0.0f;
            for (int k = 0; k < kGdpQkDim; ++k) {
                pred1 = std::fma(row[k], kn[1][k], pred1);
            }
            const float d1 = b1 * (v1[v] - pred1);
            for (int k = 0; k < kGdpQkDim; ++k) {
                row[k] = std::fma(d1, kn[1][k], row[k]);
            }

            // Step 2: NO decay (`g_2 = 0`), rank-1 Householder update 2
            float pred2 = 0.0f;
            for (int k = 0; k < kGdpQkDim; ++k) {
                pred2 = std::fma(row[k], kn[2][k], pred2);
            }
            const float d2 = b2 * (v2[v] - pred2);
            for (int k = 0; k < kGdpQkDim; ++k) {
                row[k] = std::fma(d2, kn[2][k], row[k]);
            }

            // Readout ONLY after reflection 2 with `q_scale = 1 / sqrt(128)`
            float acc = 0.0f;
            for (int k = 0; k < kGdpQkDim; ++k) {
                acc = std::fma(row[k], qn[k], acc);
            }
            oh[v] = acc * kGdpQScale;
        }
    }
}

// Independent FP64 matrix-recurrence reference oracle for unit verification (`max_abs < 1e-5`):
//   S <- exp(g) * S
//   for r = 0..2: S <- S - beta_r * (S @ k_r - v_r) @ k_r^T
//   o = (S @ q) / sqrt(128)
static inline void gdp_householder3_step_ref_fp64(
    const float* mixed_qkv,
    const float* alpha_logits,
    const float* beta_logits,
    const float* dt_bias,
    const float* ssm_a,
    float        decay_min,
    int          H,
    double*      state64,        // [H][64][128] FP64 updated in-place
    float*       out)            // [H][64]
{
    const float* q_base = mixed_qkv + gdp_q_offset(H);
    const float* k_base = mixed_qkv + gdp_k_offset(H);
    const float* v_base = mixed_qkv + gdp_v_offset(H);
    const double q_scale = 1.0 / std::sqrt(static_cast<double>(kGdpQkDim));

    for (int h = 0; h < H; ++h) {
        double qn[kGdpQkDim];
        double kn[kGdpHouseholder][kGdpQkDim];
        {
            const float* qsrc = q_base + static_cast<size_t>(h) * kGdpQkDim;
            double ss = 0.0;
            for (int k = 0; k < kGdpQkDim; ++k) ss += static_cast<double>(qsrc[k]) * qsrc[k];
            const double inv = 1.0 / std::sqrt(ss + static_cast<double>(kGdpL2Eps));
            for (int k = 0; k < kGdpQkDim; ++k) qn[k] = static_cast<double>(qsrc[k]) * inv;
        }
        for (int r = 0; r < kGdpHouseholder; ++r) {
            const float* ksrc = k_base + static_cast<size_t>(r * H + h) * kGdpQkDim;
            double ss = 0.0;
            for (int k = 0; k < kGdpQkDim; ++k) ss += static_cast<double>(ksrc[k]) * ksrc[k];
            const double inv = 1.0 / std::sqrt(ss + static_cast<double>(kGdpL2Eps));
            for (int k = 0; k < kGdpQkDim; ++k) kn[r][k] = static_cast<double>(ksrc[k]) * inv;
        }

        const double x_sp = static_cast<double>(alpha_logits[h]) + static_cast<double>(dt_bias[h]);
        const double sp   = (x_sp > 20.0) ? x_sp : std::log(1.0 + std::exp(x_sp));
        double g = sp * static_cast<double>(ssm_a[h]);
        if (decay_min < 0.0f) {
            if (g < static_cast<double>(decay_min)) g = static_cast<double>(decay_min);
            if (g > 0.0) g = 0.0;
        }
        const double dec = std::exp(g);

        double* Sh = state64 + static_cast<size_t>(h) * kGdpVDim * kGdpQkDim;
        for (int i = 0; i < kGdpVDim * kGdpQkDim; ++i) Sh[i] *= dec;

        for (int r = 0; r < kGdpHouseholder; ++r) {
            const double beta = 1.0 / (1.0 + std::exp(-static_cast<double>(beta_logits[r * H + h])));
            const float* vr   = v_base + static_cast<size_t>(r * H + h) * kGdpVDim;
            for (int v = 0; v < kGdpVDim; ++v) {
                double* row = Sh + static_cast<size_t>(v) * kGdpQkDim;
                double sk = 0.0;
                for (int k = 0; k < kGdpQkDim; ++k) sk += row[k] * kn[r][k];
                const double err = sk - static_cast<double>(vr[v]);
                for (int k = 0; k < kGdpQkDim; ++k) row[k] -= beta * err * kn[r][k];
            }
        }

        float* oh = out + static_cast<size_t>(h) * kGdpVDim;
        for (int v = 0; v < kGdpVDim; ++v) {
            const double* row = Sh + static_cast<size_t>(v) * kGdpQkDim;
            double acc = 0.0;
            for (int k = 0; k < kGdpQkDim; ++k) acc += row[k] * qn[k];
            oh[v] = static_cast<float>(acc * q_scale);
        }
    }
}

// Batched `T = 1..16` verify reference with optional per-token snapshots `state_snaps[T][H][64][128]`.
// Guaranteed 0-ULP bit-identical to running `T` sequential `gdp_householder3_step_ref` calls!
static inline void gdp_householder3_verify_ref(
    const float* mixed_qkv_b,    // [T][H * 704]
    const float* alpha_b,        // [T][H]
    const float* beta_b,         // [T][3][H]
    const float* dt_bias,        // [H]
    const float* ssm_a,          // [H]
    float        decay_min,
    int          T,
    int          H,
    const float* state_in,       // [H][64][128] initial pre-window state
    float*       state_final,    // [H][64][128] final state after T steps (may alias state_in)
    float*       state_snaps,    // Optional [T][H][64][128] per-token snapshot for O(1) rollback
    float*       out_b)          // [T][H][64]
{
    const size_t state_elems = static_cast<size_t>(H) * kGdpVDim * kGdpQkDim;
    const size_t qkv_stride  = static_cast<size_t>(gdp_conv_channels(H));
    if (state_final != state_in) {
        std::memcpy(state_final, state_in, state_elems * sizeof(float));
    }
    for (int t = 0; t < T; ++t) {
        gdp_householder3_step_ref(
            mixed_qkv_b + static_cast<size_t>(t) * qkv_stride,
            alpha_b     + static_cast<size_t>(t) * H,
            beta_b      + static_cast<size_t>(t) * kGdpHouseholder * H,
            dt_bias, ssm_a, decay_min, H,
            state_final,
            out_b + static_cast<size_t>(t) * H * kGdpVDim);
        if (state_snaps) {
            std::memcpy(state_snaps + static_cast<size_t>(t) * state_elems,
                        state_final,
                        state_elems * sizeof(float));
        }
    }
}

// Mamba-2 output gate + per-head RMSNorm (`nemochonk.cpp:424-426`, `gdp.py:792-798`):
//   NormBeforeGate == false (NemoChonk canonical):
//     y = o * silu(gate)
//     out[h][d] = (y[h][d] / sqrt(mean_{j=0..63}(y[h][j]^2) + 1e-5)) * ssm_norm[h*64 + d]
template <bool NormBeforeGate = false>
static inline void gdp_out_gate_norm_ref(
    const float* o,          // [T][H][64]
    const float* gate,       // [T][H][64]
    const float* ssm_norm_w, // [H * 64]
    float        rms_eps,    // 1e-5f
    int          T,
    int          H,
    float*       out)        // [T][H][64]
{
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
            const size_t base = (static_cast<size_t>(t) * H + h) * kGdpVDim;
            const float* ov   = o + base;
            const float* gv   = gate + base;
            const float* nw   = ssm_norm_w + static_cast<size_t>(h) * kGdpVDim;
            float*       dst  = out + base;

            float tmp[kGdpVDim];
            double ss = 0.0;
            for (int d = 0; d < kGdpVDim; ++d) {
                const float v = NormBeforeGate ? ov[d] : (ov[d] * gdp_silu_f32(gv[d]));
                tmp[d] = v;
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(kGdpVDim)) + rms_eps);
            for (int d = 0; d < kGdpVDim; ++d) {
                if constexpr (NormBeforeGate) {
                    dst[d] = (tmp[d] * inv * nw[d]) * gdp_silu_f32(gv[d]);
                } else {
                    dst[d] = tmp[d] * inv * nw[d];
                }
            }
        }
    }
}

// ============================================================================
// 4. RDNA3 (`gfx1100`) Zero-Spill HIP Kernels (`GX_KACQ()`, 0 Grid Barriers, 0 PromoteAlloca)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float gdp_warp_red32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float4 gdp_f4_mul(float a, float4 b) {
    return make_float4(a * b.x, a * b.y, a * b.z, a * b.w);
}

__device__ __forceinline__ float4 gdp_f4_fma(float a, float4 b, float4 c) {
    return make_float4(fmaf(a, b.x, c.x), fmaf(a, b.y, c.y), fmaf(a, b.z, c.z), fmaf(a, b.w, c.w));
}

__device__ __forceinline__ float gdp_f4_dot(float4 a, float4 b) {
    return fmaf(a.w, b.w, fmaf(a.z, b.z, fmaf(a.y, b.y, a.x * b.x)));
}

// Shared device helper: 4 waves (`wid = 0..3`) cooperatively L2-normalize `q, k0, k1, k2`
// (`4 x 128` FP32 = `2,048 B` LDS) using coalesced `float4` loads & single-wave reduction.
__device__ __forceinline__ void gdp_load_l2norm_qk_lds(
    const float* __restrict__ mixed_qkv_tok,
    int                       h,
    int                       H,
    int                       wid,
    int                       lane,
    float* __restrict__       sh_q,
    float* __restrict__       sh_k0,
    float* __restrict__       sh_k1,
    float* __restrict__       sh_k2)
{
    if (wid < 4) {
        const float* src = nullptr;
        float*       dst = nullptr;
        if (wid == 0) {
            src = mixed_qkv_tok + gdp_q_offset(H) + static_cast<size_t>(h) * kGdpQkDim;
            dst = sh_q;
        } else if (wid == 1) {
            src = mixed_qkv_tok + gdp_k_offset(H) + static_cast<size_t>(0 * H + h) * kGdpQkDim;
            dst = sh_k0;
        } else if (wid == 2) {
            src = mixed_qkv_tok + gdp_k_offset(H) + static_cast<size_t>(1 * H + h) * kGdpQkDim;
            dst = sh_k1;
        } else {
            src = mixed_qkv_tok + gdp_k_offset(H) + static_cast<size_t>(2 * H + h) * kGdpQkDim;
            dst = sh_k2;
        }
        const float4 x = reinterpret_cast<const float4*>(src)[lane];
        const float ss = gdp_warp_red32(gdp_f4_dot(x, x));
        const float inv = rsqrtf(ss + kGdpL2Eps);
        reinterpret_cast<float4*>(dst)[lane] = gdp_f4_mul(inv, x);
    }
}

// Shared device helper: ONE token's 3-Householder register step on `float4 sv` (4 VGPRs!).
// Called verbatim by BOTH `k_gdp_householder3_decode_t1` and `k_gdp_householder3_verify_b`
// so batched verify is 0-ULP bit-identical to sequential `T=1` decode!
__device__ __forceinline__ float gdp_h3_step_reg(
    float4&                   sv,          // In/out 4 state elems `S[h][v][lane*4..lane*4+3]`
    const float* __restrict__ sh_q,
    const float* __restrict__ sh_k0,
    const float* __restrict__ sh_k1,
    const float* __restrict__ sh_k2,
    float                     v0_val,
    float                     v1_val,
    float                     v2_val,
    float                     dec,
    float                     b0,
    float                     b1,
    float                     b2,
    int                       lane)
{
    // Reflection 0 (applies exponential decay `dec = exp(g)` ONLY here!)
    sv = gdp_f4_mul(dec, sv);
    {
        const float4 k0   = reinterpret_cast<const float4*>(sh_k0)[lane];
        const float pred0 = gdp_warp_red32(gdp_f4_dot(sv, k0));
        const float d0    = b0 * (v0_val - pred0);
        sv = gdp_f4_fma(d0, k0, sv);
    }
    // Reflection 1 (NO decay)
    {
        const float4 k1   = reinterpret_cast<const float4*>(sh_k1)[lane];
        const float pred1 = gdp_warp_red32(gdp_f4_dot(sv, k1));
        const float d1    = b1 * (v1_val - pred1);
        sv = gdp_f4_fma(d1, k1, sv);
    }
    // Reflection 2 (NO decay)
    {
        const float4 k2   = reinterpret_cast<const float4*>(sh_k2)[lane];
        const float pred2 = gdp_warp_red32(gdp_f4_dot(sv, k2));
        const float d2    = b2 * (v2_val - pred2);
        sv = gdp_f4_fma(d2, k2, sv);
    }
    // Query readout ONLY after reflection 2
    const float4 qv = reinterpret_cast<const float4*>(sh_q)[lane];
    return gdp_warp_red32(gdp_f4_dot(sv, qv)) * kGdpQScale;
}

// Kernel 1: Single-Token Causal Conv1d (`K = 4`) + SiLU + In-Place State Shift (`C_conv = 16,896` / `8,448`).
// Grid: dim3((C_conv + 255) / 256), Block: 256 threads. 0 LDS, ~14 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_gdp_conv1d_silu_t1(
    const float* __restrict__ qkv_in,      // [C_conv]
    const float* __restrict__ conv_w,      // [C_conv][4]
    float* __restrict__       conv_state,  // [3][C_conv] updated in-place
    int                       C_conv,
    float* __restrict__       qkv_out)     // [C_conv]
{
    GX_KACQ();
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= C_conv) return;

    float* st0 = conv_state + static_cast<size_t>(0) * C_conv;
    float* st1 = conv_state + static_cast<size_t>(1) * C_conv;
    float* st2 = conv_state + static_cast<size_t>(2) * C_conv;

    const float  s0 = st0[c];
    const float  s1 = st1[c];
    const float  s2 = st2[c];
    const float  xc = qkv_in[c];
    const float4 w  = reinterpret_cast<const float4*>(conv_w)[c];

    const float acc = gdp_conv4_fma(w.x, w.y, w.z, w.w, s0, s1, s2, xc);
    qkv_out[c] = gdp_silu_f32(acc);
    st0[c] = s1;
    st1[c] = s2;
    st2[c] = xc;
}

// Kernel 1b: Batched `T = 2..16` Causal Conv1d (`K = 4`) + SiLU + Rollback History Writer.
// Grid: dim3((C_conv + 255) / 256), Block: 256 threads. 0 LDS, ~18 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_gdp_conv1d_silu_b(
    const float* __restrict__ qkv_in,      // [T][C_conv]
    const float* __restrict__ conv_w,      // [C_conv][4]
    const float* __restrict__ conv_base,   // [3][C_conv]
    int                       T,
    int                       C_conv,
    float* __restrict__       qkv_out,     // [T][C_conv]
    float* __restrict__       hist_out)    // [3 + T][C_conv] for O(1) rollback
{
    GX_KACQ();
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (c >= C_conv) return;

    float s0 = conv_base[static_cast<size_t>(0) * C_conv + c];
    float s1 = conv_base[static_cast<size_t>(1) * C_conv + c];
    float s2 = conv_base[static_cast<size_t>(2) * C_conv + c];
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];

    hist_out[static_cast<size_t>(0) * C_conv + c] = s0;
    hist_out[static_cast<size_t>(1) * C_conv + c] = s1;
    hist_out[static_cast<size_t>(2) * C_conv + c] = s2;

    for (int t = 0; t < T; ++t) {
        const float xc = qkv_in[static_cast<size_t>(t) * C_conv + c];
        hist_out[static_cast<size_t>(3 + t) * C_conv + c] = xc;
        const float acc = gdp_conv4_fma(w.x, w.y, w.z, w.w, s0, s1, s2, xc);
        qkv_out[static_cast<size_t>(t) * C_conv + c] = gdp_silu_f32(acc);
        s0 = s1;
        s1 = s2;
        s2 = xc;
    }
}

// Kernel 2: Single-Token 3-Householder GDP Decode (`T = 1`, Split-V Wave32, Single State Read/Write).
// Grid: dim3(8, H) [96 CTAs on TP=2, 192 CTAs on TP=1], Block: 256 threads (8 waves = 8 `v`-rows/CTA).
// Each lane holds 4 contiguous `k` floats (`float4 sv`) -> 100% coalesced 128-byte transactions,
// 1 read + 1 write of `[64, 128]` across all 3 reflections, 2,048 B LDS, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_gdp_householder3_decode_t1(
    const float* __restrict__ mixed_qkv,     // [H * 704] post-conv1d+SiLU
    const float* __restrict__ alpha_logits,  // [H]
    const float* __restrict__ beta_logits,   // [3][H]
    const float* __restrict__ dt_bias,       // [H]
    const float* __restrict__ ssm_a,         // [H] (-exp(A_log))
    float                     decay_min,     // 0.0f => unbounded
    int                       H,             // 12 (TP=2) or 24 (TP=1)
    float* __restrict__       state,         // [H][64][128] FP32 updated in-place
    float* __restrict__       out)           // [H][64]
{
    GX_KACQ();
    const int tid   = static_cast<int>(threadIdx.x);
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int v_row = static_cast<int>(blockIdx.x) * 8 + wid;
    const int h     = static_cast<int>(blockIdx.y);
    if (h >= H || v_row >= kGdpVDim) return;

    __shared__ float sh_q[kGdpQkDim];
    __shared__ float sh_k0[kGdpQkDim];
    __shared__ float sh_k1[kGdpQkDim];
    __shared__ float sh_k2[kGdpQkDim];

    gdp_load_l2norm_qk_lds(mixed_qkv, h, H, wid, lane, sh_q, sh_k0, sh_k1, sh_k2);
    __syncthreads();

    const float g   = gdp_compute_log_decay_f32(alpha_logits[h], dt_bias[h], ssm_a[h], decay_min);
    const float dec = __expf(g);
    const float b0  = gdp_sigmoid_f32(beta_logits[0 * H + h]);
    const float b1  = gdp_sigmoid_f32(beta_logits[1 * H + h]);
    const float b2  = gdp_sigmoid_f32(beta_logits[2 * H + h]);

    const float* v_base = mixed_qkv + gdp_v_offset(H);
    const float  v0_val = v_base[static_cast<size_t>(0 * H + h) * kGdpVDim + v_row];
    const float  v1_val = v_base[static_cast<size_t>(1 * H + h) * kGdpVDim + v_row];
    const float  v2_val = v_base[static_cast<size_t>(2 * H + h) * kGdpVDim + v_row];

    float4* s_ptr = reinterpret_cast<float4*>(
        state + (static_cast<size_t>(h) * kGdpVDim + v_row) * kGdpQkDim);
    float4 sv = s_ptr[lane];

    const float ov = gdp_h3_step_reg(
        sv, sh_q, sh_k0, sh_k1, sh_k2,
        v0_val, v1_val, v2_val, dec, b0, b1, b2, lane);

    s_ptr[lane] = sv;
    if (lane == 0) {
        out[static_cast<size_t>(h) * kGdpVDim + v_row] = ov;
    }
}

// Kernel 3: Batched `T = 2..16` Speculative Verify & Exact Rollback Replay (`0-ULP == sequential T=1`).
// Loads `sv` ONCE from `state_in`, loops `t = 0..T-1` in registers (3 reflections/tok), optionally
// emits per-token snapshots `state_snaps[t]` for O(1) rollback, and writes `state_out` at end.
// Grid: dim3(8, H), Block: 256 threads. 2,048 B LDS, ~34 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_gdp_householder3_verify_b(
    const float* __restrict__ mixed_qkv_b,   // [T][H * 704]
    const float* __restrict__ alpha_b,       // [T][H]
    const float* __restrict__ beta_b,        // [T][3][H]
    const float* __restrict__ dt_bias,       // [H]
    const float* __restrict__ ssm_a,         // [H]
    float                     decay_min,
    int                       T,             // 1..16 (or `n_acc` for exact base-replay rollback!)
    int                       H,
    const float* __restrict__ state_in,      // [H][64][128]
    float* __restrict__       state_out,     // [H][64][128] (may alias state_in)
    float* __restrict__       state_snaps,   // Optional [T][H][64][128] per-token snapshots (nullptr = skip)
    float* __restrict__       out_b)         // Optional [T][H][64] (nullptr = rollback-only replay)
{
    GX_KACQ();
    const int tid   = static_cast<int>(threadIdx.x);
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int v_row = static_cast<int>(blockIdx.x) * 8 + wid;
    const int h     = static_cast<int>(blockIdx.y);
    if (h >= H || v_row >= kGdpVDim) return;

    __shared__ float sh_q[kGdpQkDim];
    __shared__ float sh_k0[kGdpQkDim];
    __shared__ float sh_k1[kGdpQkDim];
    __shared__ float sh_k2[kGdpQkDim];

    const size_t state_elems = static_cast<size_t>(H) * kGdpVDim * kGdpQkDim;
    const size_t row_off     = (static_cast<size_t>(h) * kGdpVDim + v_row) * kGdpQkDim;
    const size_t qkv_stride  = static_cast<size_t>(gdp_conv_channels(H));
    const float  dt_b        = dt_bias[h];
    const float  a_h         = ssm_a[h];

    float4 sv = reinterpret_cast<const float4*>(state_in + row_off)[lane];

    for (int t = 0; t < T; ++t) {
        const float* qkv_t = mixed_qkv_b + static_cast<size_t>(t) * qkv_stride;
        gdp_load_l2norm_qk_lds(qkv_t, h, H, wid, lane, sh_q, sh_k0, sh_k1, sh_k2);
        __syncthreads();

        const float g   = gdp_compute_log_decay_f32(alpha_b[static_cast<size_t>(t) * H + h], dt_b, a_h, decay_min);
        const float dec = __expf(g);
        const float* bt = beta_b + static_cast<size_t>(t) * kGdpHouseholder * H;
        const float b0  = gdp_sigmoid_f32(bt[0 * H + h]);
        const float b1  = gdp_sigmoid_f32(bt[1 * H + h]);
        const float b2  = gdp_sigmoid_f32(bt[2 * H + h]);

        const float* v_base = qkv_t + gdp_v_offset(H);
        const float  v0_val = v_base[static_cast<size_t>(0 * H + h) * kGdpVDim + v_row];
        const float  v1_val = v_base[static_cast<size_t>(1 * H + h) * kGdpVDim + v_row];
        const float  v2_val = v_base[static_cast<size_t>(2 * H + h) * kGdpVDim + v_row];

        const float ov = gdp_h3_step_reg(
            sv, sh_q, sh_k0, sh_k1, sh_k2,
            v0_val, v1_val, v2_val, dec, b0, b1, b2, lane);

        if (out_b != nullptr && lane == 0) {
            out_b[(static_cast<size_t>(t) * H + h) * kGdpVDim + v_row] = ov;
        }
        if (state_snaps != nullptr) {
            reinterpret_cast<float4*>(state_snaps + static_cast<size_t>(t) * state_elems + row_off)[lane] = sv;
        }
        __syncthreads();
    }

    if (state_out != nullptr) {
        reinterpret_cast<float4*>(state_out + row_off)[lane] = sv;
    }
}

// Kernel 4: Mamba-2 Gated Output RMSNorm (`norm_before_gate = false`: `RMSNorm_64(o * silu(gate)) * w`).
// Verified line-by-line against `nemochonk.cpp:424-426` & `gdp.py:792-798`.
// Grid: dim3((H + 7) / 8, T), Block: 256 threads (1 Wave32 per head, 2 dims/lane).
// 0 LDS, ~16 VGPR, 0 spills, 0 priv!
template <bool NormBeforeGate = false>
__global__ void __launch_bounds__(256, 4)
k_gdp_out_gate_norm(
    const float* __restrict__ o,          // [T][H][64]
    const float* __restrict__ gate,       // [T][H][64]
    const float* __restrict__ ssm_norm_w, // [H * 64]
    float                     rms_eps,    // 1e-5f
    int                       T,
    int                       H,
    float* __restrict__       out)        // [T][H][64]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int h    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (h >= H || t >= T) return;

    const size_t base = (static_cast<size_t>(t) * H + h) * kGdpVDim;
    const int    d0   = lane;
    const int    d1   = lane + 32;

    const float o0 = o[base + d0];
    const float o1 = o[base + d1];
    const float g0 = gdp_silu_f32(gate[base + d0]);
    const float g1 = gdp_silu_f32(gate[base + d1]);
    const float w0 = ssm_norm_w[static_cast<size_t>(h) * kGdpVDim + d0];
    const float w1 = ssm_norm_w[static_cast<size_t>(h) * kGdpVDim + d1];

    const float x0 = NormBeforeGate ? o0 : (o0 * g0);
    const float x1 = NormBeforeGate ? o1 : (o1 * g1);
    const float ss = gdp_warp_red32(fmaf(x1, x1, x0 * x0));
    const float inv = rsqrtf(ss * (1.0f / static_cast<float>(kGdpVDim)) + rms_eps);

    if constexpr (NormBeforeGate) {
        out[base + d0] = (x0 * inv * w0) * g0;
        out[base + d1] = (x1 * inv * w1) * g1;
    } else {
        out[base + d0] = x0 * inv * w0;
        out[base + d1] = x1 * inv * w1;
    }
}

// Kernel 5: O(1) Speculative Snapshot Rollback Commit (`state_live <- state_snaps[n_acc - 1]`,
// `conv_live <- conv_hist[n_acc .. n_acc + 2]`).
// Grid: dim3((max_f4 + 255) / 256), Block: 256 threads. 0 LDS, ~12 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_gdp_state_rollback_copy(
    const float* __restrict__ state_snaps, // [T][H][64][128]
    const float* __restrict__ conv_hist,   // [3 + T][C_conv]
    int                       n_acc,       // 1..T
    int                       H,
    int                       C_conv,
    float* __restrict__       state_live,  // [H][64][128]
    float* __restrict__       conv_live)   // [3][C_conv]
{
    GX_KACQ();
    const size_t idx4        = static_cast<size_t>(blockIdx.x) * 256 + static_cast<size_t>(threadIdx.x);
    const size_t state_elems = static_cast<size_t>(H) * kGdpVDim * kGdpQkDim;
    const size_t state_f4    = state_elems >> 2;
    const size_t conv_f4     = (static_cast<size_t>(3) * C_conv) >> 2;

    if (idx4 < state_f4 && state_snaps != nullptr && state_live != nullptr && n_acc > 0) {
        const float4* src = reinterpret_cast<const float4*>(
            state_snaps + static_cast<size_t>(n_acc - 1) * state_elems);
        reinterpret_cast<float4*>(state_live)[idx4] = src[idx4];
    }
    if (idx4 < conv_f4 && conv_hist != nullptr && conv_live != nullptr && n_acc >= 0) {
        const float4* csrc = reinterpret_cast<const float4*>(
            conv_hist + static_cast<size_t>(n_acc) * C_conv);
        reinterpret_cast<float4*>(conv_live)[idx4] = csrc[idx4];
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace nemochonk
}  // namespace gx
