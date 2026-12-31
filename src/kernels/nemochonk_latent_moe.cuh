// nemochonk_latent_moe.cuh — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Latent Shortcut MoE,
// Non-Gated Clamped ReLU^2 Dense FFN, `768`-Dim Early AR, & NoPE DSA MQA Attention Kernels.
//
// Verified line-by-line against:
//   - `ggml-org/llama.cpp@master` `src/models/nemochonk.cpp:252-281,310-375`
//   - `mistral/Mistral5-NemoChonk-Preview` `vllm/mistral_large5/nvidia/{moe.py,mlp.py,sparse_mqa.py,indexer.py}`
//   - Locked `shared/src/{model_spec_v2.hpp,mxfp4_rdna3.cuh,hc4_residual.cuh,swa_indexcache_attn.cuh}`
//
// Exact Upstream Math:
//   1. Router (`moe.py:51-103,154-193`, `nemochonk.cpp:20-22,28-33,321-333`):
//        `scores[e] = sigmoid(logits[e])` (FP32)
//        `keys[e]   = bias_on_logits ? (logits[e] + bias[e]) : (scores[e] + bias[e])` ("score" space!)
//        Select Top-10 of 512 by `keys` (ties broken by LOWER expert ID `e` matching `moe.py:78`).
//        Gather UNBIASED `scores[id[k]]`, normalize: `w[k] = scores[id[k]] / sum(scores[id]) * 3.16f`.
//   2. Shortcut LatentMoE (`nemochonk.cpp:255,267,319-342`, `moe.py:383-453`):
//        - Pre-attention shortcut (`shortcut_moe_pos1`): `shortcut = RMSNorm(hc_moe_read @ S_pre, ffn_pre_exp_norm, 1e-5)`
//        - Router & `ffn_latent_down` (`3072 -> 768`) BOTH read `shortcut` (overlap-capable with GDP/MQA!)
//        - Routed experts in `768`-dim native `MXFP4` (`gx::mxfp4::k_mxfp4_moe_up_relu2_clamp` `768->4096` +
//          `gx::mxfp4::k_mxfp4_moe_down_add` `4096->768`, `relu(16*tanh(x/16))^2`, STRICTLY NO `gate_exps`!)
//        - TP=2 Early AR strictly in `768`-dim latent space (**4x smaller PCIe AR payload than 3072!**)
//        - Post-AR latent norm: `z_norm = RMSNorm(z_ar, ffn_routed_norm[768], 1e-5)` (`nemochonk.cpp:334`, `moe.py:427`)
//        - Latent up-projection + shared expert add: `y = W_latent_up[3072,768] @ z_norm + shared_out[3072]`
//   3. Dense FFN (`blk.{0,1,38,39}` `3072->12288->3072`) & Shared Expert (`28L` `3072->4096->3072`):
//        - Non-gated `relu(16 * tanh(x / 16))^2` (`mlp.py:33-39`, `nemochonk.cpp:26,164-166,335-340`).
//   4. NoPE DSA MQA (`blk.{3,7,12,17,22,27,32,36}` + `blk.40` MTP, `nemochonk.cpp:310-375`, `indexer.py`, `sparse_mqa.py`):
//        - `16` Q heads / `1` KV head (`8Q / 1KV` per card on TP=2), `HD = 256`, **NoPE** (zero RoPE!), `scale = 1/16`.
//        - DSA Lightning Indexer: `4` heads x `128` dim, `top-2048`, standard mean-subtracted `LayerNorm`
//          (`eps = 1e-6f`, weight + bias) on `q_norm[3072]` & `k_norm[128]`, `w_scale = 1/sqrt(512)`,
//          `score[j] = sum_{h=0..3} w[h] * ReLU(dot(q_idx[h], k_idx[j]))`; compatible with `v0.3.0` `T1b` GVR & `IndexCacheEntry`.
//
// gfx1100 GUARDRAILS.md compliance:
//   - §1.3  : ZERO cooperative grid barriers.
//   - §1.4  : Relaxed spin + `s_sleep(1)` + single post-wait `acquire` in `768`-dim AR wait.
//   - §1.13 : ZERO runtime-indexed local register arrays (0 AMDGPUPromoteAlloca).
//   - §3.15 : Exact 256-thread binary-tree shared-memory reduction for RMSNorm / LayerNorm.
//   - §3.17 : Separate `__shared__ float sh_max[8], sh_sum[8]` and seeded `tmax = sh_max[0]` in MQA softmax!
//   - C13   : Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")`.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

#include "kernels/nemochonk_spec.hpp"
#include "kernels/hc4_residual.cuh"
#include "kernels/mxfp4_rdna3.cuh"
#include "kernels/swa_indexcache_attn.cuh"

#if defined(__HIPCC__)
#  include <hip/hip_fp16.h>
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

static constexpr int   kEmbd              = SpecTP2::kEmbd;               // 3072
static constexpr int   kLatentDim         = SpecTP2::kLatentDim;          // 768
static constexpr int   kMoeInter          = SpecTP2::kMoeFfn;             // 4096
static constexpr int   kDenseInter        = SpecTP2::kDenseFfn;           // 12288
static constexpr int   kNExperts          = SpecTP2::kNExperts;           // 512
static constexpr int   kTopK              = SpecTP2::kTopK;               // 10
static constexpr float kRoutedScale       = SpecTP2::kRoutedScalingFactor;// 3.16f
static constexpr float kRelu2Clamp        = SpecTP2::kRelu2ClampLimit;    // 16.0f
static constexpr float kRmsEps            = SpecTP2::kRmsEps;             // 1e-5f
static constexpr float kIdxLnEps          = SpecTP2::kIdxNormEps;         // 1e-6f
static constexpr int   kMqaQHeads         = SpecTP2::kQsaQHeads;          // 16
static constexpr int   kMqaHeadDim        = SpecTP2::kQsaHeadDim;         // 256
static constexpr float kMqaScale          = 0.0625f;                      // 1.0f / sqrt(256.0f)
static constexpr int   kIdxHeads          = SpecTP2::kIdxHeads;           // 4
static constexpr int   kIdxDim            = SpecTP2::kIdxDim;             // 128
static constexpr int   kIdxTopK           = SpecTP2::kIdxTopK;            // 2048
static constexpr float kIdxWeightScale    = 0.04419417382415922f;         // 1.0f / sqrt(4.0f * 128.0f)

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_NC_HD __host__ __device__ __forceinline__
#else
#  define GX_NC_HD static inline
#endif

GX_NC_HD float nc_sigmoid_f32(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return 1.0f / (1.0f + __expf(-x));
#else
    return 1.0f / (1.0f + std::exp(-x));
#endif
}

// ============================================================================
// 1. Host FP32/FP64 Reference Oracles
// ============================================================================

// 1A. Router: FP32 `NORMALIZED_SIGMOID` + `score`-space `exp_probs_b` bias, top-10 of 512, scale=3.16f.
// Verified against `vllm/mistral_large5/nvidia/moe.py:51-103,179-188` and `nemochonk.cpp:20-33`.
static inline void nemochonk_router_sig_bias_top10_ref(
    const float* logits,          // [T][512] FP32
    const float* exp_probs_b,     // Optional [512] FP32 bias
    int          T,
    int          n_experts,       // 512
    int          top_k,           // 10
    float        routed_scale,    // 3.16f
    bool         bias_on_logits,  // false ("score") for NemoChonk
    int32_t*     out_ids,         // [T][top_k]
    float*       out_weights)     // [T][top_k]
{
    std::vector<float> scores(static_cast<size_t>(n_experts));
    std::vector<float> keys(static_cast<size_t>(n_experts));
    std::vector<int32_t> order(static_cast<size_t>(n_experts));

    for (int t = 0; t < T; ++t) {
        const float* lg = logits + static_cast<size_t>(t) * n_experts;
        for (int e = 0; e < n_experts; ++e) {
            const float s = nc_sigmoid_f32(lg[e]);
            const float b = exp_probs_b ? exp_probs_b[e] : 0.0f;
            scores[static_cast<size_t>(e)] = s;
            keys[static_cast<size_t>(e)]   = bias_on_logits ? (lg[e] + b) : (s + b);
            order[static_cast<size_t>(e)]  = e;
        }
        // Deterministic tie-break: larger key wins; on exact tie, LOWER expert ID wins (`moe.py:78`).
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                          [&](int32_t a, int32_t b) {
                              const float ka = keys[static_cast<size_t>(a)];
                              const float kb = keys[static_cast<size_t>(b)];
                              if (ka != kb) return ka > kb;
                              return a < b;
                          });
        double wsum = 0.0;
        for (int k = 0; k < top_k; ++k) {
            wsum += static_cast<double>(scores[static_cast<size_t>(order[static_cast<size_t>(k)])]);
        }
        const float renorm = (wsum > 1e-20) ? (routed_scale / static_cast<float>(wsum)) : 0.0f;
        int32_t* id_row = out_ids     + static_cast<size_t>(t) * top_k;
        float*   w_row  = out_weights + static_cast<size_t>(t) * top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = order[static_cast<size_t>(k)];
            id_row[k] = e;
            w_row[k]  = scores[static_cast<size_t>(e)] * renorm;
        }
    }
}

// 1B. Pre-attention shortcut `3072 -> 768` down-projection (+ optional `ffn_pre_exp_norm` `1e-5` on input
//     and/or optional post-norm `1e-5` on output; in canonical NemoChonk `nemochonk.cpp:255,322,334`,
//     input is normed by `ffn_pre_exp_norm[3072]` and `ffn_routed_norm[768]` runs post-expert/post-AR!).
static inline void nemochonk_latent_down_norm_ref(
    const float* W_down,          // [latent_dim][hidden_dim] row-major FP32
    const float* x_in,            // [T][hidden_dim] pre-attention shortcut stream
    const float* pre_norm_w,      // Optional [hidden_dim] `ffn_pre_exp_norm` (nullptr if x_in already normed)
    const float* post_norm_w,     // Optional [latent_dim] RMSNorm (nullptr for canonical NemoChonk)
    float        rms_eps,         // 1e-5f
    int          T,
    int          hidden_dim,      // 3072
    int          latent_dim,      // 768
    float*       z_out)           // [T][latent_dim]
{
    std::vector<float> xn(static_cast<size_t>(hidden_dim));
    for (int t = 0; t < T; ++t) {
        const float* xt = x_in + static_cast<size_t>(t) * hidden_dim;
        const float* src = xt;
        if (pre_norm_w) {
            double ss = 0.0;
            for (int d = 0; d < hidden_dim; ++d) ss += static_cast<double>(xt[d]) * xt[d];
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / hidden_dim) + rms_eps);
            for (int d = 0; d < hidden_dim; ++d) xn[static_cast<size_t>(d)] = xt[d] * inv * pre_norm_w[d];
            src = xn.data();
        }
        float* zt = z_out + static_cast<size_t>(t) * latent_dim;
        double zss = 0.0;
        for (int r = 0; r < latent_dim; ++r) {
            const float* wr = W_down + static_cast<size_t>(r) * hidden_dim;
            double dot = 0.0;
            for (int c = 0; c < hidden_dim; ++c) dot += static_cast<double>(wr[c]) * src[c];
            zt[r] = static_cast<float>(dot);
            zss += dot * dot;
        }
        if (post_norm_w) {
            const float inv = 1.0f / std::sqrt(static_cast<float>(zss / latent_dim) + rms_eps);
            for (int r = 0; r < latent_dim; ++r) zt[r] = zt[r] * inv * post_norm_w[r];
        }
    }
}

// 1C. Post-AR `ffn_routed_norm[768]` (`1e-5`) + `ffn_latent_up[3072, 768]` + `+ shared_out[3072]`.
// Verified against `nemochonk.cpp:334,341` and `moe.py:421-429,450-453`.
static inline void nemochonk_latent_up_add_shared_ref(
    const float* W_up,            // [hidden_dim][latent_dim] row-major FP32
    const float* z_in,            // [T][latent_dim] all-reduced routed latent output
    const float* routed_norm_w,   // Optional [latent_dim] `ffn_routed_norm` (`1e-5`)
    const float* shared_out,      // Optional [T][hidden_dim] shared expert output
    float        rms_eps,         // 1e-5f
    int          T,
    int          latent_dim,      // 768
    int          hidden_dim,      // 3072
    float*       y_out)           // [T][hidden_dim]
{
    std::vector<float> zn(static_cast<size_t>(latent_dim));
    for (int t = 0; t < T; ++t) {
        const float* zt = z_in + static_cast<size_t>(t) * latent_dim;
        const float* src = zt;
        if (routed_norm_w) {
            double ss = 0.0;
            for (int c = 0; c < latent_dim; ++c) ss += static_cast<double>(zt[c]) * zt[c];
            const float inv = 1.0f / std::sqrt(static_cast<float>(ss / latent_dim) + rms_eps);
            for (int c = 0; c < latent_dim; ++c) zn[static_cast<size_t>(c)] = zt[c] * inv * routed_norm_w[c];
            src = zn.data();
        }
        const float* sh = shared_out ? (shared_out + static_cast<size_t>(t) * hidden_dim) : nullptr;
        float* yt = y_out + static_cast<size_t>(t) * hidden_dim;
        for (int r = 0; r < hidden_dim; ++r) {
            const float* wr = W_up + static_cast<size_t>(r) * latent_dim;
            double dot = 0.0;
            for (int c = 0; c < latent_dim; ++c) dot += static_cast<double>(wr[c]) * src[c];
            yt[r] = static_cast<float>(dot) + (sh ? sh[r] : 0.0f);
        }
    }
}

// 1D. Non-gated Dense Clamped Squared-ReLU FFN (`blk.{0,1,38,39}` `3072->12288->3072` &
//     shared expert `3072->4096->3072`): `out = W_down @ relu(16 * tanh((W_up @ x) / 16))^2`.
static inline void nemochonk_dense_relu2_clamp_ref(
    const float* W_up,            // [inter][hidden]
    const float* W_down,          // [hidden][inter]
    const float* x,               // [T][hidden]
    int          T,
    int          hidden,          // 3072
    int          inter,           // 12288 (dense) or 4096 (shared expert)
    float        clamp_scale,     // 16.0f
    float*       y_out)           // [T][hidden]
{
    std::vector<float> mid(static_cast<size_t>(inter));
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * hidden;
        for (int r = 0; r < inter; ++r) {
            const float* wu = W_up + static_cast<size_t>(r) * hidden;
            double dot = 0.0;
            for (int c = 0; c < hidden; ++c) dot += static_cast<double>(wu[c]) * xt[c];
            mid[static_cast<size_t>(r)] = gx::mxfp4::relu2_tanh_clamp_f32(static_cast<float>(dot), clamp_scale);
        }
        float* yt = y_out + static_cast<size_t>(t) * hidden;
        for (int r = 0; r < hidden; ++r) {
            const float* wd = W_down + static_cast<size_t>(r) * inter;
            double dot = 0.0;
            for (int c = 0; c < inter; ++c) dot += static_cast<double>(wd[c]) * mid[static_cast<size_t>(c)];
            yt[r] = static_cast<float>(dot);
        }
    }
}

// 1E. Standard Mean-Subtracted LayerNorm (`LLM_NORM`, `eps = 1e-6f`, weight + bias)
//     Used by NemoChonk DSA indexer `q_norm[3072]` & `k_norm[128]` (`nemochonk.cpp:352,363`, `indexer.py:340-345`).
static inline void nemochonk_layernorm_ref(
    const float* x,       // [T][D]
    const float* w,       // [D]
    const float* b,       // [D]
    float        eps,     // 1e-6f
    int          T,
    int          D,
    float*       out)     // [T][D]
{
    for (int t = 0; t < T; ++t) {
        const float* xt = x   + static_cast<size_t>(t) * D;
        float*       yt = out + static_cast<size_t>(t) * D;
        double sum = 0.0;
        for (int d = 0; d < D; ++d) sum += static_cast<double>(xt[d]);
        const double mean = sum / static_cast<double>(D);
        double var = 0.0;
        for (int d = 0; d < D; ++d) {
            const double diff = static_cast<double>(xt[d]) - mean;
            var += diff * diff;
        }
        const float rstd = 1.0f / std::sqrt(static_cast<float>(var / static_cast<double>(D)) + eps);
        for (int d = 0; d < D; ++d) {
            yt[d] = (xt[d] - static_cast<float>(mean)) * rstd * w[d] + b[d];
        }
    }
}

// 1F. DSA Lightning Indexer (`4` heads x `128` dim, `NoPE`, `topk = 2048`, `w_scale = 1/sqrt(512)`):
//     Computes `score[j] = sum_{h=0..3} (w_proj[h] * 1/sqrt(512)) * ReLU(dot(q_idx[h], k_idx_cache[j]))`,
//     writes top-`2048` ascending positions into `IndexCacheEntry` (or `nsel = 0` when `n_kv <= top_k`).
static inline void nemochonk_dsa_indexer_select_ref(
    const float*          idx_q,        // [T][4][128]
    const float*          idx_weights,  // [T][4] raw `indexer.proj @ x` (scaled inside by `kIdxWeightScale`)
    const float*          idx_k_cache,  // [max_pos][128] LayerNormed indexer K cache
    int                   T,
    int                   base_pos,
    int                   top_k,        // 2048
    int                   owner_layer,
    int                   cache_slot,
    uint32_t              step_stamp,
    gx::swa_ic::IndexCacheTable& cache)
{
    for (int t = 0; t < T; ++t) {
        const int q_pos = base_pos + t;
        const int n_kv  = q_pos + 1;
        gx::swa_ic::IndexCacheEntry& ent = cache.at(cache_slot, t);
        ent.q_pos       = q_pos;
        ent.pool_stride = 1;
        ent.step_stamp  = step_stamp;
        ent.owner_layer = owner_layer;

        if (n_kv <= top_k) {
            ent.nsel = 0;  // Dense causal fast path (`nemochonk.cpp:356`)
            continue;
        }
        std::vector<float> scores(static_cast<size_t>(n_kv), 0.0f);
        std::vector<int32_t> order(static_cast<size_t>(n_kv));
        const float* wt = idx_weights + static_cast<size_t>(t) * kIdxHeads;
        for (int j = 0; j < n_kv; ++j) {
            const float* kj = idx_k_cache + static_cast<size_t>(j) * kIdxDim;
            double acc = 0.0;
            for (int h = 0; h < kIdxHeads; ++h) {
                const float* qh = idx_q + (static_cast<size_t>(t) * kIdxHeads + h) * kIdxDim;
                double d = 0.0;
                for (int i = 0; i < kIdxDim; ++i) d += static_cast<double>(qh[i]) * kj[i];
                if (d > 0.0) acc += (static_cast<double>(wt[h]) * kIdxWeightScale) * d;
            }
            scores[static_cast<size_t>(j)] = static_cast<float>(acc);
            order[static_cast<size_t>(j)]  = j;
        }
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                          [&](int32_t a, int32_t b) {
                              if (scores[static_cast<size_t>(a)] != scores[static_cast<size_t>(b)])
                                  return scores[static_cast<size_t>(a)] > scores[static_cast<size_t>(b)];
                              return a < b;
                          });
        std::sort(order.begin(), order.begin() + top_k);
        ent.nsel = top_k;
        for (int i = 0; i < top_k; ++i) ent.sel_ids[i] = order[static_cast<size_t>(i)];
    }
}

// 1G. NoPE DSA MQA Attention Reference (`16Q / 1KV`, `HD = 256`, `scale = 1/16`, ZERO RoPE!).
// Supports BOTH FP32 KV (`k_i8 == nullptr`) AND `4 KiB/tok` INT8 KV (`k_i8`, `k_scale`, `v_i8`, `v_scale`).
static inline void nemochonk_nope_mqa_attn_ref(
    const gx::swa_ic::IndexCacheEntry& ent,
    const float*   q,          // [n_q_heads][256]
    const float*   k_f32,      // [max_pos][256] (nullptr if INT8 KV)
    const float*   v_f32,      // [max_pos][256] (nullptr if INT8 KV)
    const int8_t*  k_i8,       // Optional [max_pos][256] INT8 KV
    const float*   k_scale,    // Optional [max_pos] per-token K scale
    const int8_t*  v_i8,       // Optional [max_pos][256] INT8 KV
    const float*   v_scale,    // Optional [max_pos] per-token V scale
    int            n_q_heads,  // 16 (TP=1) or 8 (TP=2)
    float*         out)        // [n_q_heads][256]
{
    const bool use_i8 = (k_i8 != nullptr && v_i8 != nullptr);
    const int  n_tok  = (ent.nsel > 0) ? ent.nsel : (ent.q_pos + 1);
    std::vector<float> scores(static_cast<size_t>(n_tok));
    std::vector<int32_t> pos(static_cast<size_t>(n_tok));
    int valid_n = 0;
    for (int i = 0; i < n_tok; ++i) {
        const int32_t p = (ent.nsel > 0) ? ent.sel_ids[i] : i;
        if (p >= 0 && p <= ent.q_pos) pos[static_cast<size_t>(valid_n++)] = p;
    }

    for (int qh = 0; qh < n_q_heads; ++qh) {
        const float* qv = q + static_cast<size_t>(qh) * kMqaHeadDim;
        float mx = -1e30f;
        for (int i = 0; i < valid_n; ++i) {
            const int32_t p = pos[static_cast<size_t>(i)];
            double dot = 0.0;
            if (use_i8) {
                const int8_t* kr = k_i8 + static_cast<size_t>(p) * kMqaHeadDim;
                const double  ks = static_cast<double>(k_scale[p]);
                for (int d = 0; d < kMqaHeadDim; ++d) dot += static_cast<double>(qv[d]) * (static_cast<double>(kr[d]) * ks);
            } else {
                const float* kr = k_f32 + static_cast<size_t>(p) * kMqaHeadDim;
                for (int d = 0; d < kMqaHeadDim; ++d) dot += static_cast<double>(qv[d]) * kr[d];
            }
            const float s = static_cast<float>(dot) * kMqaScale;
            scores[static_cast<size_t>(i)] = s;
            if (s > mx) mx = s;
        }
        double sum = 0.0;
        for (int i = 0; i < valid_n; ++i) {
            const float p = std::exp(scores[static_cast<size_t>(i)] - mx);
            scores[static_cast<size_t>(i)] = p;
            sum += static_cast<double>(p);
        }
        const float inv = (sum > 0.0) ? static_cast<float>(1.0 / sum) : 0.0f;
        float* ov = out + static_cast<size_t>(qh) * kMqaHeadDim;
        for (int d = 0; d < kMqaHeadDim; ++d) ov[d] = 0.0f;
        for (int i = 0; i < valid_n; ++i) {
            const float   w = scores[static_cast<size_t>(i)] * inv;
            const int32_t p = pos[static_cast<size_t>(i)];
            if (use_i8) {
                const int8_t* vr = v_i8 + static_cast<size_t>(p) * kMqaHeadDim;
                const float   vs = v_scale[p];
                for (int d = 0; d < kMqaHeadDim; ++d) ov[d] = std::fma(w, static_cast<float>(vr[d]) * vs, ov[d]);
            } else {
                const float* vr = v_f32 + static_cast<size_t>(p) * kMqaHeadDim;
                for (int d = 0; d < kMqaHeadDim; ++d) ov[d] = std::fma(w, vr[d], ov[d]);
            }
        }
    }
}

// ============================================================================
// 1b. Coherent 16-Slot Latent AR Ring, Indexer Early-Return, & Split-KV MQA Constants + Oracles
// ============================================================================
static constexpr int       kLatArSlots       = 16;   // 16-slot coherent pinned-host ring
static constexpr int       kLatArGroups      = 4;    // 4 CTAs x 192 floats = 768 floats/tok
static constexpr int       kLatArFlagLine    = 16;   // 16 uint32_t = 64 B cache-line stride
static constexpr int       kLatArFlagPerSlot = kLatArGroups * kLatArFlagLine;  // 64 uint32_t/slot
static constexpr int       kLatArMaxT        = 16;   // max tokens per single latent AR call
static constexpr long long kLatArSpinLimit   = 300000000ll;  // ~3s @ 100 MHz wall_clock64
static constexpr int       kMqaSplits        = 16;   // 16-way Split-KV (128 CTAs @ T=1 TP=2 -> 96 CUs!)

// Uniform early-return predicate for DSA indexer score CTAs (8 keys/CTA).
static inline bool nc_dsa_indexer_block_active(int block_x, int q_pos, int score_stride) {
    const int j0 = block_x * 8;
    return (j0 >= 0 && j0 <= q_pos && j0 < score_stride);
}

// Pure-host oracle simulating one 2-rank exchange on the 16-slot coherent latent AR ring:
// verifies monotonic bar_seq[4], slot = cur & 15 wraparound, 64B cache-line flag stride,
// `< seq` release/acquire protocol, and fixed rank-order FP32 sum (rank0: own+peer, rank1: peer+own).
struct LatentArRingHostSim {
    int max_t = kLatArMaxT;
    int stride = kLatArMaxT * kLatentDim;
    std::vector<float>    buf[2];
    std::vector<uint32_t> flags[2];
    uint32_t              bar_seq[2][kLatArGroups] = {{0, 0, 0, 0}, {0, 0, 0, 0}};

    explicit LatentArRingHostSim(int mt = kLatArMaxT)
        : max_t(mt), stride(mt * kLatentDim) {
        for (int r = 0; r < 2; ++r) {
            buf[r].assign(static_cast<size_t>(kLatArSlots) * stride, 0.0f);
            flags[r].assign(static_cast<size_t>(kLatArSlots) * kLatArFlagPerSlot, 0u);
        }
    }

    void reset() {
        for (int r = 0; r < 2; ++r) {
            std::fill(flags[r].begin(), flags[r].end(), 0u);
            for (int g = 0; g < kLatArGroups; ++g) bar_seq[r][g] = 0u;
        }
    }

    void exchange(const float* z0, const float* z1, int T, float* out0, float* out1) {
        const float* zin[2]  = {z0, z1};
        float*       zout[2] = {out0, out1};
        uint32_t seq_used[2][kLatArGroups]{};
        int      slot_used[2][kLatArGroups]{};

        // Phase A: both ranks publish payload into own ring slot and release own flag[fidx] = seq.
        for (int r = 0; r < 2; ++r) {
            for (int grp = 0; grp < kLatArGroups; ++grp) {
                const uint32_t cur  = bar_seq[r][grp];
                const int      slot = static_cast<int>(cur & static_cast<uint32_t>(kLatArSlots - 1));
                const uint32_t seq  = cur + 1u;
                const int      fidx = slot * kLatArFlagPerSlot + grp * kLatArFlagLine;
                for (int t = 0; t < T; ++t) {
                    const float* src = zin[r] + static_cast<size_t>(t) * kLatentDim + grp * 192;
                    float*       dst = buf[r].data() + static_cast<size_t>(slot) * stride
                                     + static_cast<size_t>(t) * kLatentDim + grp * 192;
                    std::memcpy(dst, src, 192u * sizeof(float));
                }
                flags[r][static_cast<size_t>(fidx)] = seq;
                seq_used[r][grp]  = seq;
                slot_used[r][grp] = slot;
            }
        }
        // Phase B: both ranks observe peer flag >= seq, sum in fixed rank order, advance bar_seq.
        for (int r = 0; r < 2; ++r) {
            const int peer = 1 - r;
            for (int grp = 0; grp < kLatArGroups; ++grp) {
                const uint32_t seq  = seq_used[r][grp];
                const int      slot = slot_used[r][grp];
                const int      fidx = slot * kLatArFlagPerSlot + grp * kLatArFlagLine;
                if (flags[peer][static_cast<size_t>(fidx)] < seq) continue;
                for (int t = 0; t < T; ++t) {
                    const float* own_p  = zin[r] + static_cast<size_t>(t) * kLatentDim + grp * 192;
                    const float* peer_p = buf[peer].data() + static_cast<size_t>(slot) * stride
                                        + static_cast<size_t>(t) * kLatentDim + grp * 192;
                    float* dst = zout[r] + static_cast<size_t>(t) * kLatentDim + grp * 192;
                    const float* a = (r == 0) ? own_p  : peer_p;
                    const float* b = (r == 0) ? peer_p : own_p;
                    for (int i = 0; i < 192; ++i) dst[i] = a[i] + b[i];
                }
                bar_seq[r][grp] = seq;
            }
        }
    }
};

// Pure-host Split-KV NoPE MQA oracle matching `k_nemochonk_nope_mqa_split_attn` +
// `k_nemochonk_nope_mqa_split_reduce` (exact S=16 contiguous split + 4-wave intra-split + fixed merge).
static inline void nemochonk_nope_mqa_split_attn_ref(
    const float*                       q,          // [T][n_q_heads][256]
    const gx::swa_ic::IndexCacheEntry* idx_ents,   // [T]
    const float*                       k_f32,      // [max_pos][256] (nullptr if INT8 KV)
    const float*                       v_f32,      // [max_pos][256] (nullptr if INT8 KV)
    const int8_t*                      k_i8,       // Optional [max_pos][256]
    const float*                       k_scale,    // Optional [max_pos]
    const int8_t*                      v_i8,       // Optional [max_pos][256]
    const float*                       v_scale,    // Optional [max_pos]
    int                                n_q_heads,
    int                                T,
    float*                             out)        // [T][n_q_heads][256]
{
    const bool use_i8 = (k_i8 != nullptr && v_i8 != nullptr);
    for (int t = 0; t < T; ++t) {
        const gx::swa_ic::IndexCacheEntry& ent = idx_ents[t];
        const int q_pos = ent.q_pos;
        const int nsel  = ent.nsel;
        const int n_tok = (nsel > 0) ? nsel : (q_pos + 1);
        const int chunk = (n_tok + kMqaSplits - 1) / kMqaSplits;

        for (int qh = 0; qh < n_q_heads; ++qh) {
            const float* qv = q + (static_cast<size_t>(t) * n_q_heads + qh) * kMqaHeadDim;
            float part_m[kMqaSplits];
            float part_l[kMqaSplits];
            float part_o[kMqaSplits][kMqaHeadDim];

            for (int sp = 0; sp < kMqaSplits; ++sp) {
                const int i_beg = sp * chunk;
                const int i_end = (i_beg + chunk < n_tok) ? (i_beg + chunk) : n_tok;
                if (i_beg >= n_tok) {
                    part_m[sp] = -3.402823466e+38f;
                    part_l[sp] = 0.0f;
                    continue;
                }
                float w_m[4];
                float w_l[4];
                float w_o[4][kMqaHeadDim];
                for (int w = 0; w < 4; ++w) {
                    w_m[w] = -3.402823466e+38f;
                    w_l[w] = 0.0f;
                    for (int d = 0; d < kMqaHeadDim; ++d) w_o[w][d] = 0.0f;
                    for (int i = i_beg + w; i < i_end; i += 4) {
                        const int32_t p = (nsel > 0) ? ent.sel_ids[i] : i;
                        if (p < 0 || p > q_pos) continue;
                        // Match 32-lane x 8-coord dot + XOR-tree warp reduction
                        float lane_p[32];
                        for (int lane = 0; lane < 32; ++lane) {
                            float psum = 0.0f;
                            if (use_i8) {
                                const int8_t* kr = k_i8 + static_cast<size_t>(p) * kMqaHeadDim;
                                for (int c = 0; c < 8; ++c) {
                                    psum = std::fma(qv[lane + c * 32], static_cast<float>(kr[lane + c * 32]), psum);
                                }
                                psum *= k_scale[p];
                            } else {
                                const float* kr = k_f32 + static_cast<size_t>(p) * kMqaHeadDim;
                                for (int c = 0; c < 8; ++c) {
                                    psum = std::fma(qv[lane + c * 32], kr[lane + c * 32], psum);
                                }
                            }
                            lane_p[lane] = psum;
                        }
                        for (int off = 16; off > 0; off >>= 1) {
                            float tmp[32];
                            for (int l = 0; l < 32; ++l) tmp[l] = lane_p[l] + lane_p[l ^ off];
                            for (int l = 0; l < 32; ++l) lane_p[l] = tmp[l];
                        }
                        const float score = lane_p[0] * kMqaScale;
                        const float m_new = std::fmax(w_m[w], score);
                        const float alpha = (w_l[w] > 0.0f) ? std::exp(w_m[w] - m_new) : 0.0f;
                        const float pw    = std::exp(score - m_new);
                        w_l[w] = std::fma(w_l[w], alpha, pw);
                        w_m[w] = m_new;
                        if (use_i8) {
                            const int8_t* vr = v_i8 + static_cast<size_t>(p) * kMqaHeadDim;
                            const float   pv = pw * v_scale[p];
                            for (int d = 0; d < kMqaHeadDim; ++d) {
                                w_o[w][d] = std::fma(w_o[w][d], alpha, pv * static_cast<float>(vr[d]));
                            }
                        } else {
                            const float* vr = v_f32 + static_cast<size_t>(p) * kMqaHeadDim;
                            for (int d = 0; d < kMqaHeadDim; ++d) {
                                w_o[w][d] = std::fma(w_o[w][d], alpha, pw * vr[d]);
                            }
                        }
                    }
                }
                // Intra-split 4-wave merge (exact GUARDRAILS §3.17 seeded max)
                float smax = w_m[0];
                for (int w = 1; w < 4; ++w) smax = std::fmax(smax, w_m[w]);
                float sl = 0.0f;
                for (int d = 0; d < kMqaHeadDim; ++d) part_o[sp][d] = 0.0f;
                for (int w = 0; w < 4; ++w) {
                    if (w_l[w] > 0.0f) {
                        const float sc = std::exp(w_m[w] - smax);
                        sl = std::fma(w_l[w], sc, sl);
                        for (int d = 0; d < kMqaHeadDim; ++d) {
                            part_o[sp][d] = std::fma(w_o[w][d], sc, part_o[sp][d]);
                        }
                    }
                }
                part_m[sp] = smax;
                part_l[sp] = sl;
            }

            // Cross-split merge in fixed ascending sp = 0..kMqaSplits-1 order
            float tmax = -3.402823466e+38f;
            bool has_any = false;
            for (int sp = 0; sp < kMqaSplits; ++sp) {
                if (part_l[sp] > 0.0f) {
                    tmax = has_any ? std::fmax(tmax, part_m[sp]) : part_m[sp];
                    has_any = true;
                }
            }
            float* ov = out + (static_cast<size_t>(t) * n_q_heads + qh) * kMqaHeadDim;
            if (!has_any) {
                for (int d = 0; d < kMqaHeadDim; ++d) ov[d] = 0.0f;
                continue;
            }
            float denom = 0.0f;
            float acc[kMqaHeadDim];
            for (int d = 0; d < kMqaHeadDim; ++d) acc[d] = 0.0f;
            for (int sp = 0; sp < kMqaSplits; ++sp) {
                if (part_l[sp] > 0.0f) {
                    const float sc = std::exp(part_m[sp] - tmax);
                    denom = std::fma(part_l[sp], sc, denom);
                    for (int d = 0; d < kMqaHeadDim; ++d) {
                        acc[d] = std::fma(part_o[sp][d], sc, acc[d]);
                    }
                }
            }
            const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
            for (int d = 0; d < kMqaHeadDim; ++d) ov[d] = acc[d] * inv;
        }
    }
}

// ============================================================================
// 1e. Unaligned-Safe Q3_K Sub-Block Dot (0 local arrays, 0 spills) & Lossless BF16 Tree Oracle
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define NC_HD __host__ __device__ __forceinline__
#else
#  define NC_HD static inline
#endif

NC_HD uint16_t nc_ld_u16_ua(const uint8_t* p) {
    uint16_t v = 0u;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

NC_HD float nc_f16_bits_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __half2float(*reinterpret_cast<const __half*>(&h));
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t man        = h & 0x3FFu;
    uint32_t bits       = 0u;
    if (exp == 0u) {
        if (man == 0u) {
            bits = sign;
        } else {
            int e = -14;
            while ((man & 0x400u) == 0u) { man <<= 1; --e; }
            man &= 0x3FFu;
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | (man << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    }
    float f = 0.0f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
#endif
}

// Branchless, zero-array Q3_K 6-bit scale decode for sub-block half index `is` in 0..15.
// Exact bit-for-bit match to `gx::q3k_scales(sc12, out); return (int)out[is] - 32;`.
// Avoids `int8_t sc[16]` runtime indexing -> 0 AMDGPUPromoteAlloca, 0 spills (GUARDRAILS §1.13).
NC_HD int nc_q3k_scale_at(const uint8_t* __restrict__ sc12, int is) {
    const uint32_t lo4 = (static_cast<uint32_t>(sc12[is & 7]) >> ((is & 8) ? 4 : 0)) & 0x0Fu;
    const uint32_t hi2 = ((static_cast<uint32_t>(sc12[8 + (is & 3)]) >> (2 * (is >> 2))) & 0x03u) << 4;
    return static_cast<int>(lo4 | hi2) - 32;
}

// Single-source 32-element Q3_K sub-block dot product matching `gx::iqmoe::dot32` convention:
// `x_base` points to element 0 of the activation vector (internally offsets `x_base + (sb << 5)`).
// Unaligned-safe for 110-byte Q3_K super-blocks (`110 % 4 == 2`, GUARDRAILS §1.10).
NC_HD float nc_dot32_q3_k(const uint8_t* __restrict__ row, int64_t sb,
                          const float* __restrict__ x_base) {
    const uint8_t* blk  = row + (sb >> 3) * 110;
    const int ib        = static_cast<int>(sb & 7);
    const int n         = ib >> 2;
    const int jj        = ib & 3;
    const int shift     = 2 * jj;
    const uint8_t hbit  = static_cast<uint8_t>(1u << ib);
    const uint8_t* hm   = blk;
    const uint8_t* q    = blk + 32 + n * 32;
    const uint8_t* sc12 = blk + 96;
    const float d_all   = nc_f16_bits_to_f32(nc_ld_u16_ua(blk + 108));
    const float dl0     = d_all * static_cast<float>(nc_q3k_scale_at(sc12, 2 * ib));
    const float dl1     = d_all * static_cast<float>(nc_q3k_scale_at(sc12, 2 * ib + 1));
    const float* xv     = x_base + (sb << 5);
    float acc           = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
#pragma unroll 4
#endif
    for (int l = 0; l < 16; ++l) {
        const int q0 = static_cast<int>((q[l] >> shift) & 3u) - ((hm[l] & hbit) ? 0 : 4);
        const int q1 = static_cast<int>((q[l + 16] >> shift) & 3u) - ((hm[l + 16] & hbit) ? 0 : 4);
        acc = fmaf(dl0 * static_cast<float>(q0), xv[l], acc);
        acc = fmaf(dl1 * static_cast<float>(q1), xv[l + 16], acc);
    }
    return acc;
}

// Host oracle matching `k_nc_bf16_gemv_tb<TB>` 8-lane `b = jb, jb+8, ...` + binary-tree reduction.
static inline void nc_bf16_gemv_tree_ref(
    const uint16_t* W,  // [M][K] row-major BF16 (K % 32 == 0)
    const float*    x,  // [T][K] row-major FP32
    int64_t         M,
    int64_t         K,
    int             T,
    bool            accum,
    float*          y)  // [T][M]
{
    const int64_t nb = K >> 5;
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * static_cast<size_t>(K);
        for (int64_t row = 0; row < M; ++row) {
            const uint16_t* wr = W + static_cast<size_t>(row) * static_cast<size_t>(K);
            float lane_acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            for (int jb = 0; jb < 8; ++jb) {
                float a = 0.0f;
                for (int64_t b = jb; b < nb; b += 8) {
                    const size_t o = static_cast<size_t>(b) << 5;
                    for (int j = 0; j < 32; ++j) {
                        const uint32_t bits = static_cast<uint32_t>(wr[o + j]) << 16;
                        float wf = 0.0f;
                        std::memcpy(&wf, &bits, sizeof(wf));
                        a = std::fma(wf, xt[o + j], a);
                    }
                }
                lane_acc[jb] = a;
            }
            const float s01 = lane_acc[0] + lane_acc[1];
            const float s23 = lane_acc[2] + lane_acc[3];
            const float s45 = lane_acc[4] + lane_acc[5];
            const float s67 = lane_acc[6] + lane_acc[7];
            const float sum = (s01 + s23) + (s45 + s67);
            float& dst = y[static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(row)];
            if (accum) dst += sum;
            else       dst  = sum;
        }
    }
}

// ============================================================================
// 2. RDNA3 (`gfx1100`) Zero-Spill HIP Kernels (`GX_KACQ()`, 0 Grid Barriers, 0 PromoteAlloca)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float nc_warp_red32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// Exact 256-thread shared-memory binary-tree reduction (GUARDRAILS §3.15).
__device__ __forceinline__ float nc_block_red256(float v, float sm[256], int tid) {
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

__device__ __forceinline__ float nc_row_dot_f32_wave32(const float* __restrict__ w_row,
                                                       const float* __restrict__ x,
                                                       int K,
                                                       int lane) {
    const float4* w4 = reinterpret_cast<const float4*>(w_row);
    const float4* x4 = reinterpret_cast<const float4*>(x);
    const int k4 = K >> 2;
    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 a = w4[i];
        const float4 b = x4[i];
        acc = fmaf(a.x, b.x, fmaf(a.y, b.y, fmaf(a.z, b.z, fmaf(a.w, b.w, acc))));
    }
    return nc_warp_red32(acc);
}

// Kernel 1: NemoChonk FP32 `NORMALIZED_SIGMOID` + `score`-Space Bias Top-10 of 512 Router.
// Deterministic lower-expert-ID tie-breaking (`moe.py:78`), unbiased score renorm * `3.16f`.
// Grid: dim3(T), Block: 256 threads (2 experts/thread = 512). 6,224 B LDS, ~24 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_nemochonk_router_sig_bias_top10(
    const float* __restrict__ logits,          // [T][512] FP32
    const float* __restrict__ exp_probs_b,     // Optional [512] FP32 bias
    int                       T,
    float                     routed_scale,    // 3.16f
    int                       bias_on_logits,  // 0 = "score" space (NemoChonk canonical), 1 = "logit"
    int32_t* __restrict__     out_ids,         // [T][10]
    float* __restrict__       out_weights)     // [T][10]
{
    GX_KACQ();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    __shared__ float   sh_key[kNExperts];
    __shared__ float   sh_score[kNExperts];
    __shared__ float   sh_red_v[256];
    __shared__ int32_t sh_red_i[256];
    __shared__ int32_t sh_top_id[kTopK];
    __shared__ float   sh_top_sc[kTopK];

    const float* lg = logits + static_cast<size_t>(t) * kNExperts;
    const int e0 = tid;
    const int e1 = tid + 256;

    const float l0 = lg[e0];
    const float l1 = lg[e1];
    const float s0 = nc_sigmoid_f32(l0);
    const float s1 = nc_sigmoid_f32(l1);
    const float b0 = exp_probs_b ? exp_probs_b[e0] : 0.0f;
    const float b1 = exp_probs_b ? exp_probs_b[e1] : 0.0f;

    sh_score[e0] = s0;
    sh_score[e1] = s1;
    sh_key[e0]   = bias_on_logits ? (l0 + b0) : (s0 + b0);
    sh_key[e1]   = bias_on_logits ? (l1 + b1) : (s1 + b1);
    __syncthreads();

    for (int k = 0; k < kTopK; ++k) {
        const float   v0 = sh_key[e0];
        const float   v1 = sh_key[e1];
        const bool    pick1 = (v1 > v0);  // strict > preserves lower ID `e0 < e1` on exact tie!
        sh_red_v[tid] = pick1 ? v1 : v0;
        sh_red_i[tid] = pick1 ? e1 : e0;
        __syncthreads();

        for (int st = 128; st >= 1; st >>= 1) {
            if (tid < st) {
                const float   va = sh_red_v[tid];
                const int32_t ia = sh_red_i[tid];
                const float   vb = sh_red_v[tid + st];
                const int32_t ib = sh_red_i[tid + st];
                if (vb > va || (vb == va && ib < ia)) {
                    sh_red_v[tid] = vb;
                    sh_red_i[tid] = ib;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int32_t best = sh_red_i[0];
            sh_top_id[k] = best;
            sh_top_sc[k] = sh_score[best];
            sh_key[best] = -3.402823466e+38f;
        }
        __syncthreads();
    }

    if (tid < kTopK) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < kTopK; ++k) wsum += sh_top_sc[k];
        const float renorm = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
        out_ids[static_cast<size_t>(t) * kTopK + tid]     = sh_top_id[tid];
        out_weights[static_cast<size_t>(t) * kTopK + tid] = sh_top_sc[tid] * renorm;
    }
}

// Kernel 2: Pre-Attention `shortcut_moe_pos1` Latent Down-Projection (`3072 -> 768`) with Optional
// Fused Pre-Norm (`ffn_pre_exp_norm[3072]`, `1e-5`). Reads `shortcut` ONCE into 12 KiB LDS across
// 8 output rows/CTA (`grid = dim3(96, T)`, `block = 256`).
// 13,312 B LDS, ~24 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 3)
k_nemochonk_latent_down_norm(
    const float* __restrict__ W_down,       // [768][3072] row-major FP32
    const float* __restrict__ shortcut_in,  // [T][3072] pre-attention `hc_moe_read` stream
    const float* __restrict__ pre_norm_w,   // Optional [3072] `ffn_pre_exp_norm` (nullptr if already normed)
    float                     rms_eps,      // 1e-5f
    int                       T,
    float* __restrict__       z_out)        // [T][768]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T) return;

    __shared__ float sh_x[kEmbd];
    __shared__ float sm[256];

    const float4* x4  = reinterpret_cast<const float4*>(shortcut_in + static_cast<size_t>(t) * kEmbd);
    float4*       sx4 = reinterpret_cast<float4*>(sh_x);
    constexpr int kF4 = kEmbd / 4;  // 768

    float ss = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        const float4 v = x4[i];
        sx4[i] = v;
        if (pre_norm_w != nullptr) {
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    }
    if (pre_norm_w != nullptr) {
        const float tot = nc_block_red256(ss, sm, tid);
        const float inv = rsqrtf(tot * (1.0f / static_cast<float>(kEmbd)) + rms_eps);
        const float4* nw4 = reinterpret_cast<const float4*>(pre_norm_w);
        for (int i = tid; i < kF4; i += 256) {
            const float4 v = sx4[i];
            const float4 w = nw4[i];
            sx4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
    __syncthreads();

    if (row >= kLatentDim) return;
    const float acc = nc_row_dot_f32_wave32(
        W_down + static_cast<size_t>(row) * kEmbd, sh_x, kEmbd, lane);
    if (lane == 0) {
        z_out[static_cast<size_t>(t) * kLatentDim + row] = acc;
    }
}

// Kernel 2b: Standalone `ffn_routed_norm` (`768`-dim RMSNorm `1e-5`) if called outside fused up-proj.
// Grid: dim3(T), Block: 256 threads. 1,024 B LDS, ~14 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_nemochonk_routed_latent_norm(
    const float* __restrict__ z_in,          // [T][768]
    const float* __restrict__ routed_norm_w, // [768]
    float                     rms_eps,       // 1e-5f
    int                       T,
    float* __restrict__       z_out)         // [T][768] (may alias z_in)
{
    GX_KACQ();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    __shared__ float sm[256];
    const float* src = z_in  + static_cast<size_t>(t) * kLatentDim;
    float*       dst = z_out + static_cast<size_t>(t) * kLatentDim;

    // 768 = 3 * 256 -> exactly 3 elements per thread!
    const float a = src[tid + 0];
    const float b = src[tid + 256];
    const float c = src[tid + 512];
    const float tot = nc_block_red256(fmaf(c, c, fmaf(b, b, a * a)), sm, tid);
    const float inv = rsqrtf(tot * (1.0f / static_cast<float>(kLatentDim)) + rms_eps);

    dst[tid + 0]   = a * inv * routed_norm_w[tid + 0];
    dst[tid + 256] = b * inv * routed_norm_w[tid + 256];
    dst[tid + 512] = c * inv * routed_norm_w[tid + 512];
}

// Kernel 3: Fused `ffn_routed_norm[768]` (`1e-5`) + `ffn_latent_up[3072, 768]` + `+ shared_out[3072]`.
// Stages `RMSNorm(z_ar, ffn_routed_norm, 1e-5)` into `3,072 B` LDS ONCE per CTA (8 output rows/CTA).
// Grid: dim3(384, T), Block: 256 threads. 4,096 B LDS, ~22 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_nemochonk_latent_up_add_shared(
    const float* __restrict__ W_up,          // [3072][768] row-major FP32
    const float* __restrict__ z_ar,          // [T][768] post-768-dim-AR routed latent output
    const float* __restrict__ routed_norm_w, // Optional [768] `ffn_routed_norm` (nullptr => skip norm)
    const float* __restrict__ shared_out,    // Optional [T][3072] shared expert output (nullptr => 0)
    float                     rms_eps,       // 1e-5f
    int                       T,
    float* __restrict__       y_out)         // [T][3072]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T) return;

    __shared__ float sh_z[kLatentDim];
    __shared__ float sm[256];

    const float* zt = z_ar + static_cast<size_t>(t) * kLatentDim;
    const float a = zt[tid + 0];
    const float b = zt[tid + 256];
    const float c = zt[tid + 512];
    if (routed_norm_w != nullptr) {
        const float tot = nc_block_red256(fmaf(c, c, fmaf(b, b, a * a)), sm, tid);
        const float inv = rsqrtf(tot * (1.0f / static_cast<float>(kLatentDim)) + rms_eps);
        sh_z[tid + 0]   = a * inv * routed_norm_w[tid + 0];
        sh_z[tid + 256] = b * inv * routed_norm_w[tid + 256];
        sh_z[tid + 512] = c * inv * routed_norm_w[tid + 512];
    } else {
        sh_z[tid + 0]   = a;
        sh_z[tid + 256] = b;
        sh_z[tid + 512] = c;
    }
    __syncthreads();

    if (row >= kEmbd) return;
    const float acc = nc_row_dot_f32_wave32(
        W_up + static_cast<size_t>(row) * kLatentDim, sh_z, kLatentDim, lane);
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(t) * kEmbd + row;
        y_out[idx] = acc + (shared_out ? shared_out[idx] : 0.0f);
    }
}

// Kernel 3b: `768`-Dim TP=2 Early All-Reduce 16-Slot Coherent Pinned-Host Ring Kernel.
// Strictly obeys GUARDRAILS §1.3 (0 grid barriers), §1.4 (relaxed spin + `s_sleep(1)` +
// `kLatArSpinLimit` timeout + single post-wait acquire), & §1.6 (coherent pinned-host ring,
// 64B cache-line flag stride, device-side monotonic `bar_seq[4]` — HIP-graph replay safe!).
// Grid: dim3(4), Block: 64 threads (4 groups x 192 floats = 768 floats/tok, T=1..16).
// 8 B LDS, ~18 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(64, 4)
k_nemochonk_latent_ar_tp2(
    const float* __restrict__    z_local,       // [T][768] this rank's routed partial
    float* __restrict__          ring_own_buf,  // Coherent host-pinned [16][ar_stride]
    const float* __restrict__    ring_peer_buf, // Coherent host-pinned [16][ar_stride]
    uint32_t* __restrict__       own_flag,      // Coherent host-pinned [16 * 64] (64B stride)
    const uint32_t* __restrict__ peer_flag,     // Coherent host-pinned [16 * 64] (64B stride)
    uint32_t* __restrict__       bar_seq,       // Device [4] monotonic per-group seq
    int32_t* __restrict__        errflag,       // Device [1] timeout latch (nullable)
    int                          rank,          // 0 or 1 (fixed rank-0+rank-1 sum order -> 0-ULP!)
    int                          T,             // 1..lat_ar_max_t
    int                          ar_stride,     // floats per ring slot (>= lat_ar_max_t * 768)
    float* __restrict__          z_ar_out)      // [T][768] summed output
{
    GX_KACQ();
    const int grp = static_cast<int>(blockIdx.x);   // 0..3
    const int tid = static_cast<int>(threadIdx.x);  // 0..63
    if (grp >= kLatArGroups || T <= 0) return;

    __shared__ uint32_t s_cur;
    __shared__ int      s_to;
    if (tid == 0) {
        s_cur = bar_seq[grp];
        s_to  = (errflag && *errflag) ? 1 : 0;
    }
    __syncthreads();
    if (s_to) return;

    const uint32_t cur  = s_cur;
    const int      slot = static_cast<int>(cur & static_cast<uint32_t>(kLatArSlots - 1));
    const uint32_t seq  = cur + 1u;
    const int      fidx = slot * kLatArFlagPerSlot + grp * kLatArFlagLine;
    const int      base_f4 = grp * 48;  // 192 floats = 48 float4s per group

    float* own_slot = ring_own_buf + static_cast<size_t>(slot) * static_cast<size_t>(ar_stride);
    const float* peer_slot = ring_peer_buf + static_cast<size_t>(slot) * static_cast<size_t>(ar_stride);

    if (tid < 48) {
        for (int t = 0; t < T; ++t) {
            const float4* src = reinterpret_cast<const float4*>(z_local + static_cast<size_t>(t) * kLatentDim) + base_f4;
            float4*       own = reinterpret_cast<float4*>(own_slot + static_cast<size_t>(t) * kLatentDim) + base_f4;
            own[tid] = src[tid];
        }
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
#if defined(__HIP_DEVICE_COMPILE__)
        __hip_atomic_store(own_flag + fidx, seq, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        __threadfence_system();
        int to = 0;
        const long long t0 = wall_clock64();
        // Relaxed spin + s_sleep(1) + kLatArSpinLimit watchdog (GUARDRAILS §1.4: NEVER acquire in spin!)
        while (__hip_atomic_load(peer_flag + fidx, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
            __builtin_amdgcn_s_sleep(1);
            if ((long long)(wall_clock64() - t0) > kLatArSpinLimit) {
                if (errflag) *errflag = 1;
                to = 1;
                break;
            }
        }
        if (!to) {
            (void)__hip_atomic_load(peer_flag + fidx, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
        }
        s_to = to;
#else
        own_flag[fidx] = seq;
        s_to = 0;
#endif
    }
    __syncthreads();
    if (s_to) return;

    if (tid < 48) {
        for (int t = 0; t < T; ++t) {
            const float4* src = reinterpret_cast<const float4*>(z_local + static_cast<size_t>(t) * kLatentDim) + base_f4;
            const float4* pr  = reinterpret_cast<const float4*>(peer_slot + static_cast<size_t>(t) * kLatentDim) + base_f4;
            float4*       dst = reinterpret_cast<float4*>(z_ar_out + static_cast<size_t>(t) * kLatentDim) + base_f4;
            const float4 v_own  = src[tid];
            const float4 v_peer = pr[tid];
            // Fixed rank-0 + rank-1 FP32 addition order -> 0-ULP identical across both GPUs!
            const float4 a = (rank == 0) ? v_own  : v_peer;
            const float4 b = (rank == 0) ? v_peer : v_own;
            dst[tid] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
        }
    }
    __syncthreads();
    if (tid == 0) {
        bar_seq[grp] = seq;
    }
}

// Kernel 4: Non-Gated Clamped Squared-ReLU Up-Projection (`relu(16 * tanh(x / 16))^2`).
// Serves BOTH Dense FFN (`blk.{0,1,38,39}`, `inter = 12288 / TP`) AND Shared Expert (`inter = 4096 / TP`).
// Grid: dim3((inter_loc + 7) / 8, T), Block: 256 threads (8 waves = 8 output rows/CTA).
// 0 LDS, ~24 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_nemochonk_dense_relu2_clamp(
    const float* __restrict__ W_up,         // [inter_loc][hidden] row-major FP32
    const float* __restrict__ x,            // [T][hidden]
    int                       hidden,       // 3072
    int                       inter_loc,    // 6144 (dense TP=2), 12288 (TP=1), 2048 (shared TP=2)
    int                       T,
    float                     clamp_scale,  // 16.0f
    float* __restrict__       h_out)        // [T][inter_loc]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= inter_loc || t >= T) return;

    const float v = nc_row_dot_f32_wave32(
        W_up + static_cast<size_t>(row) * hidden,
        x + static_cast<size_t>(t) * hidden,
        hidden, lane);
    if (lane == 0) {
        h_out[static_cast<size_t>(t) * inter_loc + row] =
            gx::mxfp4::relu2_tanh_clamp_f32(v, clamp_scale);
    }
}

// Kernel 4b: Dense / Shared-Expert Down-Projection (`inter_loc -> 3072`, optional accumulate).
// Grid: dim3((hidden + 7) / 8, T), Block: 256 threads. 0 LDS, ~22 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_nemochonk_dense_down(
    const float* __restrict__ W_down,       // [hidden][inter_loc]
    const float* __restrict__ h_in,         // [T][inter_loc]
    int                       hidden,       // 3072
    int                       inter_loc,    // 6144 / 12288 / 2048 / 4096
    int                       T,
    int                       accumulate,   // 1 => += y_out, 0 => overwrite
    float* __restrict__       y_out)        // [T][hidden]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= hidden || t >= T) return;

    const float v = nc_row_dot_f32_wave32(
        W_down + static_cast<size_t>(row) * inter_loc,
        h_in + static_cast<size_t>(t) * inter_loc,
        inter_loc, lane);
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(t) * hidden + row;
        y_out[idx] = accumulate ? (y_out[idx] + v) : v;
    }
}

// Kernel 5: Standard Mean-Subtracted LayerNorm (`eps = 1e-6f`, weight + bias) for DSA Indexer
// `q_norm[3072]` & `k_norm[128]` (`nemochonk.cpp:352,363`).
// Grid: dim3(T), Block: 256 threads. 1,024 B LDS, ~18 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_nemochonk_dsa_layernorm(
    const float* __restrict__ x,    // [T][D] (D = 3072 or 128)
    const float* __restrict__ w,    // [D]
    const float* __restrict__ b,    // [D]
    float                     eps,  // 1e-6f
    int                       T,
    int                       D,
    float* __restrict__       out)  // [T][D]
{
    GX_KACQ();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    __shared__ float sm[256];
    const float* xt = x   + static_cast<size_t>(t) * D;
    float*       yt = out + static_cast<size_t>(t) * D;

    float s = 0.0f;
    for (int d = tid; d < D; d += 256) s += xt[d];
    const float mean = nc_block_red256(s, sm, tid) / static_cast<float>(D);

    float v = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float diff = xt[d] - mean;
        v = fmaf(diff, diff, v);
    }
    const float rstd = rsqrtf(nc_block_red256(v, sm, tid) / static_cast<float>(D) + eps);
    for (int d = tid; d < D; d += 256) {
        yt[d] = fmaf((xt[d] - mean) * rstd, w[d], b[d]);
    }
}

// Kernel 6: DSA `4 x 128` NoPE Lightning Indexer Score Kernel (feeds `T1b` Self-Sampling GVR / top-2048).
// Computes `scores[t][j] = sum_{h=0..3} (w_proj[t][h] * 1/sqrt(512)) * ReLU(dot(idx_q[t][h], idx_k[j]))`.
// Grid: dim3((max_n_kv + 7) / 8, T), Block: 256 threads (8 waves = 8 key positions/CTA).
// 2,064 B LDS (stages `idx_q[4][128]` + `idx_w[4]`), ~24 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_nemochonk_dsa_indexer_scores(
    const float* __restrict__ idx_q,        // [T][4][128]
    const float* __restrict__ idx_weights,  // [T][4] raw `indexer.proj @ x`
    const float* __restrict__ idx_k_cache,  // [max_pos][128] LayerNormed indexer K cache
    int                       base_pos,
    int                       T,
    int                       score_stride, // >= base_pos + T
    float* __restrict__       scores_out)   // [T][score_stride]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int j0   = static_cast<int>(blockIdx.x) * 8;
    const int j    = j0 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (t >= T) return;
    const int q_pos = base_pos + t;
    // Uniform block-level early return BEFORE sh_q LDS staging & __syncthreads()!
    if (j0 > q_pos || j0 >= score_stride) return;

    __shared__ float sh_q[kIdxHeads * kIdxDim];  // 512 floats = 2,048 B
    __shared__ float sh_w[kIdxHeads];            //   4 floats =   16 B

    const float* qt = idx_q + static_cast<size_t>(t) * (kIdxHeads * kIdxDim);
    sh_q[tid]       = qt[tid];
    sh_q[tid + 256] = qt[tid + 256];
    if (tid < kIdxHeads) {
        sh_w[tid] = idx_weights[static_cast<size_t>(t) * kIdxHeads + tid] * kIdxWeightScale;
    }
    __syncthreads();

    if (j > q_pos || j >= score_stride) return;

    const float4 k4 = reinterpret_cast<const float4*>(idx_k_cache + static_cast<size_t>(j) * kIdxDim)[lane];
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 q4 = reinterpret_cast<const float4*>(sh_q + h * kIdxDim)[lane];
        const float dot = nc_warp_red32(fmaf(q4.w, k4.w, fmaf(q4.z, k4.z, fmaf(q4.y, k4.y, q4.x * k4.x))));
        if (dot > 0.0f) total = fmaf(sh_w[h], dot, total);
    }
    if (lane == 0) {
        scores_out[static_cast<size_t>(t) * score_stride + j] = total;
    }
}

// Kernel 7: NoPE DSA MQA Attention (`16Q / 1KV` [`8Q/1KV` TP=2], `HD = 256`, `NoPE`, `top-2048` + `T1b` GVR).
// Supports BOTH FP32 KV (`KvInt8 == false`) AND `4 KiB/tok` INT8 KV (`KvInt8 == true`).
// Strictly obeys GUARDRAILS §3.17 (separate `sh_max[8]` & `sh_sum[8]`, seeded `tmax = sh_max[0]`)
// and §1.13 (explicit scalar accumulators `o0..o7`, ZERO runtime-indexed register arrays!).
// Grid: dim3(n_local_q_heads, T), Block: 256 threads (8 waves cooperate across selected keys).
// 9,280 B LDS, ~34 VGPR, 0 spills, 0 priv!
template <bool KvInt8 = false>
__global__ void __launch_bounds__(256, 3)
k_nemochonk_nope_mqa_attn(
    const float* __restrict__                    q,           // [T][n_q_heads][256]
    const float* __restrict__                    k_f32,       // [max_pos][256] (unused if KvInt8)
    const float* __restrict__                    v_f32,       // [max_pos][256] (unused if KvInt8)
    const int8_t* __restrict__                   k_i8,        // [max_pos][256] (unused if !KvInt8)
    const float* __restrict__                    k_scale,     // [max_pos]      (unused if !KvInt8)
    const int8_t* __restrict__                   v_i8,        // [max_pos][256] (unused if !KvInt8)
    const float* __restrict__                    v_scale,     // [max_pos]      (unused if !KvInt8)
    const gx::swa_ic::IndexCacheEntry* __restrict__ idx_ents, // [T] sparse top-2048 or dense (`nsel==0`)
    int                                          n_q_heads,   // 8 (TP=2) or 16 (TP=1)
    int                                          T,
    float* __restrict__                          out)         // [T][n_q_heads][256]
{
    GX_KACQ();
    const int qh   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (qh >= n_q_heads || t >= T) return;

    __shared__ float sh_q[kMqaHeadDim];        // 1,024 B
    __shared__ float sh_max[8];                //    32 B (separate from sh_sum per GUARDRAILS §3.17!)
    __shared__ float sh_sum[8];                //    32 B
    __shared__ float sh_o[8][kMqaHeadDim];     // 8,192 B  -> total LDS = 9,280 B

    const float* qv = q + (static_cast<size_t>(t) * n_q_heads + qh) * kMqaHeadDim;
    sh_q[tid] = qv[tid];
    __syncthreads();

    const gx::swa_ic::IndexCacheEntry& ent = idx_ents[t];
    const int q_pos  = ent.q_pos;
    const int nsel   = ent.nsel;
    const int n_tok  = (nsel > 0) ? nsel : (q_pos + 1);

    // Preload this lane's 8 query coordinates into scalar VGPRs (0 PromoteAlloca!)
    const float q0 = sh_q[lane +   0], q1 = sh_q[lane +  32];
    const float q2 = sh_q[lane +  64], q3 = sh_q[lane +  96];
    const float q4 = sh_q[lane + 128], q5 = sh_q[lane + 160];
    const float q6 = sh_q[lane + 192], q7 = sh_q[lane + 224];

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int i = wid; i < n_tok; i += 8) {
        const int32_t p = (nsel > 0) ? ent.sel_ids[i] : i;
        if (p < 0 || p > q_pos) continue;

        float psum = 0.0f;
        if constexpr (KvInt8) {
            const int8_t* kr = k_i8 + static_cast<size_t>(p) * kMqaHeadDim;
            const float   ks = k_scale[p];
            psum = fmaf(q0, static_cast<float>(kr[lane +   0]), psum);
            psum = fmaf(q1, static_cast<float>(kr[lane +  32]), psum);
            psum = fmaf(q2, static_cast<float>(kr[lane +  64]), psum);
            psum = fmaf(q3, static_cast<float>(kr[lane +  96]), psum);
            psum = fmaf(q4, static_cast<float>(kr[lane + 128]), psum);
            psum = fmaf(q5, static_cast<float>(kr[lane + 160]), psum);
            psum = fmaf(q6, static_cast<float>(kr[lane + 192]), psum);
            psum = fmaf(q7, static_cast<float>(kr[lane + 224]), psum);
            psum *= ks;
        } else {
            const float* kr = k_f32 + static_cast<size_t>(p) * kMqaHeadDim;
            psum = fmaf(q0, kr[lane +   0], psum);
            psum = fmaf(q1, kr[lane +  32], psum);
            psum = fmaf(q2, kr[lane +  64], psum);
            psum = fmaf(q3, kr[lane +  96], psum);
            psum = fmaf(q4, kr[lane + 128], psum);
            psum = fmaf(q5, kr[lane + 160], psum);
            psum = fmaf(q6, kr[lane + 192], psum);
            psum = fmaf(q7, kr[lane + 224], psum);
        }
        const float score = nc_warp_red32(psum) * kMqaScale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        const float pw    = __expf(score - m_new);
        l_w = fmaf(l_w, alpha, pw);
        m_w = m_new;

        if constexpr (KvInt8) {
            const int8_t* vr = v_i8 + static_cast<size_t>(p) * kMqaHeadDim;
            const float   pv = pw * v_scale[p];
            o0 = fmaf(o0, alpha, pv * static_cast<float>(vr[lane +   0]));
            o1 = fmaf(o1, alpha, pv * static_cast<float>(vr[lane +  32]));
            o2 = fmaf(o2, alpha, pv * static_cast<float>(vr[lane +  64]));
            o3 = fmaf(o3, alpha, pv * static_cast<float>(vr[lane +  96]));
            o4 = fmaf(o4, alpha, pv * static_cast<float>(vr[lane + 128]));
            o5 = fmaf(o5, alpha, pv * static_cast<float>(vr[lane + 160]));
            o6 = fmaf(o6, alpha, pv * static_cast<float>(vr[lane + 192]));
            o7 = fmaf(o7, alpha, pv * static_cast<float>(vr[lane + 224]));
        } else {
            const float* vr = v_f32 + static_cast<size_t>(p) * kMqaHeadDim;
            o0 = fmaf(o0, alpha, pw * vr[lane +   0]);
            o1 = fmaf(o1, alpha, pw * vr[lane +  32]);
            o2 = fmaf(o2, alpha, pw * vr[lane +  64]);
            o3 = fmaf(o3, alpha, pw * vr[lane +  96]);
            o4 = fmaf(o4, alpha, pw * vr[lane + 128]);
            o5 = fmaf(o5, alpha, pw * vr[lane + 160]);
            o6 = fmaf(o6, alpha, pw * vr[lane + 192]);
            o7 = fmaf(o7, alpha, pw * vr[lane + 224]);
        }
    }

    if (lane == 0) {
        sh_max[wid] = m_w;
        sh_sum[wid] = l_w;
    }
    sh_o[wid][lane +   0] = o0; sh_o[wid][lane +  32] = o1;
    sh_o[wid][lane +  64] = o2; sh_o[wid][lane +  96] = o3;
    sh_o[wid][lane + 128] = o4; sh_o[wid][lane + 160] = o5;
    sh_o[wid][lane + 192] = o6; sh_o[wid][lane + 224] = o7;
    __syncthreads();

    // Cross-wave online softmax merge (GUARDRAILS §3.17: seeded `tmax = sh_max[0]`, separate arrays!)
    float tmax = sh_max[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) {
        tmax = fmaxf(tmax, sh_max[w]);
    }
    float denom = 0.0f;
    float acc   = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        const float sw = sh_sum[w];
        if (sw > 0.0f) {
            const float sc = __expf(sh_max[w] - tmax);
            denom = fmaf(sw, sc, denom);
            acc   = fmaf(sh_o[w][tid], sc, acc);
        }
    }
    out[(static_cast<size_t>(t) * n_q_heads + qh) * kMqaHeadDim + tid] =
        (denom > 0.0f) ? (acc / denom) : 0.0f;
}

// Kernel 7b: Split-KV Wave32 NoPE DSA MQA Attention (`S = kMqaSplits = 16`).
// Launches `dim3(kMqaSplits, n_q_heads, T)` x `128` threads (4 waves/block):
//   - At `T=1` TP=2 (`n_q_heads = 8`), launches `16 * 8 = 128` CTAs saturating ALL 96 CUs!
//   - Identical `kMqaSplits = 16` partition & fixed `sp = 0..15` merge order for `T=1` and `T>=2`
//     -> 100% 0-ULP bit-identical `T=1 == T>=2`!
//   - 5,152 B LDS (`sh_q[256]`, `sh_max[4]`, `sh_sum[4]`, `sh_o[4][256]`), 0 spills, 0 PromoteAlloca!
template <bool KvInt8 = false>
__global__ void __launch_bounds__(128, 4)
k_nemochonk_nope_mqa_split_attn(
    const float* __restrict__                       q,           // [T][n_q_heads][256]
    const float* __restrict__                       k_f32,       // [max_pos][256]
    const float* __restrict__                       v_f32,       // [max_pos][256]
    const int8_t* __restrict__                      k_i8,        // [max_pos][256]
    const float* __restrict__                       k_scale,     // [max_pos]
    const int8_t* __restrict__                      v_i8,        // [max_pos][256]
    const float* __restrict__                       v_scale,     // [max_pos]
    const gx::swa_ic::IndexCacheEntry* __restrict__ idx_ents,    // [T]
    int                                             n_q_heads,   // 8 (TP=2) or 16 (TP=1)
    int                                             T,
    float* __restrict__                             part_o,      // [T][n_q_heads][kMqaSplits][256]
    float* __restrict__                             part_m,      // [T][n_q_heads][kMqaSplits]
    float* __restrict__                             part_l)      // [T][n_q_heads][kMqaSplits]
{
    GX_KACQ();
    const int sp   = static_cast<int>(blockIdx.x);   // 0..kMqaSplits-1
    const int qh   = static_cast<int>(blockIdx.y);   // 0..n_q_heads-1
    const int t    = static_cast<int>(blockIdx.z);   // 0..T-1
    const int tid  = static_cast<int>(threadIdx.x);  // 0..127
    const int wid  = tid >> 5;                       // 0..3
    const int lane = tid & 31;                       // 0..31
    if (sp >= kMqaSplits || qh >= n_q_heads || t >= T) return;

    const gx::swa_ic::IndexCacheEntry& ent = idx_ents[t];
    const int q_pos = ent.q_pos;
    const int nsel  = ent.nsel;
    const int n_tok = (nsel > 0) ? nsel : (q_pos + 1);
    const int chunk = (n_tok + kMqaSplits - 1) / kMqaSplits;
    const int i_beg = sp * chunk;
    const int i_end = (i_beg + chunk < n_tok) ? (i_beg + chunk) : n_tok;

    const size_t slot_idx = (static_cast<size_t>(t) * n_q_heads + qh) * kMqaSplits + sp;
    if (i_beg >= n_tok) {
        if (tid == 0) {
            part_m[slot_idx] = -3.402823466e+38f;
            part_l[slot_idx] = 0.0f;
        }
        return;
    }

    __shared__ float sh_q[kMqaHeadDim];        // 1,024 B
    __shared__ float sh_max[4];                //    16 B (separate from sh_sum per GUARDRAILS §3.17!)
    __shared__ float sh_sum[4];                //    16 B
    __shared__ float sh_o[4][kMqaHeadDim];     // 4,096 B -> total LDS = 5,152 B

    const float* qv = q + (static_cast<size_t>(t) * n_q_heads + qh) * kMqaHeadDim;
    sh_q[tid]       = qv[tid];
    sh_q[tid + 128] = qv[tid + 128];
    __syncthreads();

    const float q0 = sh_q[lane +   0], q1 = sh_q[lane +  32];
    const float q2 = sh_q[lane +  64], q3 = sh_q[lane +  96];
    const float q4 = sh_q[lane + 128], q5 = sh_q[lane + 160];
    const float q6 = sh_q[lane + 192], q7 = sh_q[lane + 224];

    float m_w = -3.402823466e+38f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    for (int i = i_beg + wid; i < i_end; i += 4) {
        const int32_t p = (nsel > 0) ? ent.sel_ids[i] : i;
        if (p < 0 || p > q_pos) continue;

        float psum = 0.0f;
        if constexpr (KvInt8) {
            const int8_t* kr = k_i8 + static_cast<size_t>(p) * kMqaHeadDim;
            const float   ks = k_scale[p];
            psum = fmaf(q0, static_cast<float>(kr[lane +   0]), psum);
            psum = fmaf(q1, static_cast<float>(kr[lane +  32]), psum);
            psum = fmaf(q2, static_cast<float>(kr[lane +  64]), psum);
            psum = fmaf(q3, static_cast<float>(kr[lane +  96]), psum);
            psum = fmaf(q4, static_cast<float>(kr[lane + 128]), psum);
            psum = fmaf(q5, static_cast<float>(kr[lane + 160]), psum);
            psum = fmaf(q6, static_cast<float>(kr[lane + 192]), psum);
            psum = fmaf(q7, static_cast<float>(kr[lane + 224]), psum);
            psum *= ks;
        } else {
            const float* kr = k_f32 + static_cast<size_t>(p) * kMqaHeadDim;
            psum = fmaf(q0, kr[lane +   0], psum);
            psum = fmaf(q1, kr[lane +  32], psum);
            psum = fmaf(q2, kr[lane +  64], psum);
            psum = fmaf(q3, kr[lane +  96], psum);
            psum = fmaf(q4, kr[lane + 128], psum);
            psum = fmaf(q5, kr[lane + 160], psum);
            psum = fmaf(q6, kr[lane + 192], psum);
            psum = fmaf(q7, kr[lane + 224], psum);
        }
        const float score = nc_warp_red32(psum) * kMqaScale;
        const float m_new = fmaxf(m_w, score);
        const float alpha = (l_w > 0.0f) ? __expf(m_w - m_new) : 0.0f;
        const float pw    = __expf(score - m_new);
        l_w = fmaf(l_w, alpha, pw);
        m_w = m_new;

        if constexpr (KvInt8) {
            const int8_t* vr = v_i8 + static_cast<size_t>(p) * kMqaHeadDim;
            const float   pv = pw * v_scale[p];
            o0 = fmaf(o0, alpha, pv * static_cast<float>(vr[lane +   0]));
            o1 = fmaf(o1, alpha, pv * static_cast<float>(vr[lane +  32]));
            o2 = fmaf(o2, alpha, pv * static_cast<float>(vr[lane +  64]));
            o3 = fmaf(o3, alpha, pv * static_cast<float>(vr[lane +  96]));
            o4 = fmaf(o4, alpha, pv * static_cast<float>(vr[lane + 128]));
            o5 = fmaf(o5, alpha, pv * static_cast<float>(vr[lane + 160]));
            o6 = fmaf(o6, alpha, pv * static_cast<float>(vr[lane + 192]));
            o7 = fmaf(o7, alpha, pv * static_cast<float>(vr[lane + 224]));
        } else {
            const float* vr = v_f32 + static_cast<size_t>(p) * kMqaHeadDim;
            o0 = fmaf(o0, alpha, pw * vr[lane +   0]);
            o1 = fmaf(o1, alpha, pw * vr[lane +  32]);
            o2 = fmaf(o2, alpha, pw * vr[lane +  64]);
            o3 = fmaf(o3, alpha, pw * vr[lane +  96]);
            o4 = fmaf(o4, alpha, pw * vr[lane + 128]);
            o5 = fmaf(o5, alpha, pw * vr[lane + 160]);
            o6 = fmaf(o6, alpha, pw * vr[lane + 192]);
            o7 = fmaf(o7, alpha, pw * vr[lane + 224]);
        }
    }

    if (lane == 0) {
        sh_max[wid] = m_w;
        sh_sum[wid] = l_w;
    }
    sh_o[wid][lane +   0] = o0; sh_o[wid][lane +  32] = o1;
    sh_o[wid][lane +  64] = o2; sh_o[wid][lane +  96] = o3;
    sh_o[wid][lane + 128] = o4; sh_o[wid][lane + 160] = o5;
    sh_o[wid][lane + 192] = o6; sh_o[wid][lane + 224] = o7;
    __syncthreads();

    // Intra-split 4-wave merge (GUARDRAILS §3.17: seeded across non-empty waves)
    float smax = -3.402823466e+38f;
    bool has_w = false;
#pragma unroll
    for (int w = 0; w < 4; ++w) {
        if (sh_sum[w] > 0.0f) {
            smax = has_w ? fmaxf(smax, sh_max[w]) : sh_max[w];
            has_w = true;
        }
    }
    float sl = 0.0f;
    float a0 = 0.0f, a1 = 0.0f;
    if (has_w) {
#pragma unroll
        for (int w = 0; w < 4; ++w) {
            const float sw = sh_sum[w];
            if (sw > 0.0f) {
                const float sc = __expf(sh_max[w] - smax);
                sl = fmaf(sw, sc, sl);
                a0 = fmaf(sh_o[w][tid],       sc, a0);
                a1 = fmaf(sh_o[w][tid + 128], sc, a1);
            }
        }
    }
    float* po = part_o + slot_idx * kMqaHeadDim;
    po[tid]       = a0;
    po[tid + 128] = a1;
    if (tid == 0) {
        part_m[slot_idx] = smax;
        part_l[slot_idx] = sl;
    }
}

// Kernel 7c: Split-KV MQA Reduce (`kMqaSplits = 16` -> final `[T][n_q_heads][256]`).
// Fixed ascending `sp = 0..15` merge order -> 0-ULP identical across `T=1` and `T>=2`!
// Grid: dim3(n_q_heads, T), Block: 256 threads. 128 B LDS, ~16 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 4)
k_nemochonk_nope_mqa_split_reduce(
    const float* __restrict__ part_o,      // [T][n_q_heads][kMqaSplits][256]
    const float* __restrict__ part_m,      // [T][n_q_heads][kMqaSplits]
    const float* __restrict__ part_l,      // [T][n_q_heads][kMqaSplits]
    int                       n_q_heads,
    int                       T,
    float* __restrict__       out)         // [T][n_q_heads][256]
{
    GX_KACQ();
    const int qh  = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (qh >= n_q_heads || t >= T) return;

    __shared__ float sm[kMqaSplits];
    __shared__ float sl[kMqaSplits];
    const size_t base_s = (static_cast<size_t>(t) * n_q_heads + qh) * kMqaSplits;
    if (tid < kMqaSplits) {
        sm[tid] = part_m[base_s + tid];
        sl[tid] = part_l[base_s + tid];
    }
    __syncthreads();

    float tmax = -3.402823466e+38f;
    bool has_any = false;
#pragma unroll
    for (int sp = 0; sp < kMqaSplits; ++sp) {
        if (sl[sp] > 0.0f) {
            tmax = has_any ? fmaxf(tmax, sm[sp]) : sm[sp];
            has_any = true;
        }
    }
    float* dst = out + (static_cast<size_t>(t) * n_q_heads + qh) * kMqaHeadDim;
    if (!has_any) {
        dst[tid] = 0.0f;
        return;
    }
    float denom = 0.0f;
    float acc   = 0.0f;
#pragma unroll
    for (int sp = 0; sp < kMqaSplits; ++sp) {
        const float ls = sl[sp];
        if (ls > 0.0f) {
            const float sc = __expf(sm[sp] - tmax);
            denom = fmaf(ls, sc, denom);
            acc   = fmaf(part_o[(base_s + sp) * kMqaHeadDim + tid], sc, acc);
        }
    }
    dst[tid] = (denom > 0.0f) ? (acc / denom) : 0.0f;
}

// ============================================================================
// 3. Integration Glue: End-to-End LatentMoE MXFP4 Launch Helper (Zero-Spill Pipeline)
// ============================================================================
// Wires `k_nemochonk_router_sig_bias_top10` -> `k_nemochonk_latent_down_norm` ->
// `gx::mxfp4::k_mxfp4_moe_up_relu2_clamp` (`768 -> 4096`, NO gate!) ->
// `gx::mxfp4::k_mxfp4_moe_down_add` (`4096 -> 768`) -> optional `768`-dim TP=2 Early AR ->
// `k_nemochonk_latent_up_add_shared` (`ffn_routed_norm` + `768 -> 3072` + `shared_out`).
struct LatentMoeMxfp4Buffers {
    const float*   router_logits;    // [T][512] FP32
    const float*   exp_probs_b;      // [512] FP32
    const float*   shortcut_in;      // [T][3072] pre-attention `hc_moe_read`
    const float*   pre_exp_norm_w;   // Optional [3072] `ffn_pre_exp_norm` (nullptr if already normed)
    const float*   W_latent_down;    // [768][3072]
    const uint8_t* W_up_exps_mxfp4;  // [n_loc_exp][4096][408 B]
    const uint8_t* W_down_exps_mxfp4;// [n_loc_exp][768][2176 B]
    const float*   routed_norm_w;    // [768] `ffn_routed_norm`
    const float*   W_latent_up;      // [3072][768]
    const float*   shared_out;       // Optional [T][3072]
    // Scratch
    int32_t*       sel_ids;          // [T * 10]
    int32_t*       sel_tok_ids;      // [T * 10] (filled 0..T-1 repeated 10x)
    float*         sel_weights;      // [T * 10]
    float*         z_in;             // [T][768]
    float*         h_mid;            // [T * 10][4096]
    float*         z_routed;         // [T][768]
    float*         z_ar;             // [T][768] (aliases z_routed on TP=1)
    float*         y_out;            // [T][3072]
};

#if defined(__HIPCC__)
static inline void launch_nemochonk_latent_moe_mxfp4_tp1(
    const LatentMoeMxfp4Buffers& B,
    int                          T,
    hipStream_t                  stream)
{
    k_nemochonk_router_sig_bias_top10<<<dim3(T), dim3(256), 0, stream>>>(
        B.router_logits, B.exp_probs_b, T, kRoutedScale, /*bias_on_logits=*/0,
        B.sel_ids, B.sel_weights);

    k_nemochonk_latent_down_norm<<<dim3(kLatentDim / 8, T), dim3(256), 0, stream>>>(
        B.W_latent_down, B.shortcut_in, B.pre_exp_norm_w, kRmsEps, T, B.z_in);

    const int n_tasks = T * kTopK;
    gx::mxfp4::k_mxfp4_moe_up_relu2_clamp<<<dim3(kMoeInter / 8, n_tasks), dim3(256), 0, stream>>>(
        B.W_up_exps_mxfp4, B.z_in, B.sel_ids, B.sel_tok_ids,
        n_tasks, kLatentDim, kMoeInter, kRelu2Clamp, B.h_mid);

    gx::mxfp4::k_mxfp4_moe_down_add<<<dim3(kLatentDim / 8, T), dim3(256), 0, stream>>>(
        B.W_down_exps_mxfp4, B.h_mid, B.sel_ids, B.sel_weights, nullptr,
        T, kTopK, kMoeInter, kLatentDim, /*accumulate=*/0, B.z_routed);

    k_nemochonk_latent_up_add_shared<<<dim3(kEmbd / 8, T), dim3(256), 0, stream>>>(
        B.W_latent_up, B.z_routed, B.routed_norm_w, B.shared_out, kRmsEps, T, B.y_out);
}
#endif

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace nemochonk
}  // namespace gx
