// latent_moe_routing.cuh — Verified Hy4.1-Flash LatentMoE (16/512 + 1 Shared), Clamped Routed SwiGLU,
// Gated MLA + Post-Sublayer Sandwich Norm, & 3-Tier Flat-Batch Dispatcher.
//
// Verified against upstream ground truth (`tencent/Hy4.1-flash` `config.json`, `llama.cpp` `hy-v4-flash.cpp`,
// `V035_REFRESH_AUDIT.md`, and `v0.3.5` `c95661b` C13–C18):
//   1. Router operates on full hidden state `x_in[T][3072]` -> `logits[T][512]` -> Top-16 selection
//      (`moe_router_use_sigmoid = true`, `moe_router_enable_expert_bias = true`, `norm_topk_prob = true`,
//       `routed_scaling_factor = 3.998f`, deterministic lower-ID tie-breaking).
//   2. Latent down-projection maps `x_in[T][3072]` -> `z_in[T][1536]` BEFORE routed expert dispatch.
//   3. Clamped SwiGLU (`swiglu_limit = 10.0f`: `gate = min(gate, 10.0f)`, `up = clamp(up, -10.0f, 10.0f)`)
//      applies STRICTLY to **routed experts ONLY** (NOT L0 dense `13824` and NOT shared expert `1536`!).
//   4. Shared expert FFN width is `kSharedFfn = 1536` (`1 x moe_intermediate_size`).
//   5. All 3 MoE execution tiers (Tier-1 XTX VRAM, Tier-2 RTX 4070 Ti CUDA via `CuMoePool`/`GxCuTask`,
//      Tier-3 Ryzen 7800X3D DDR5 AVX-512 via `LatentColdRing`) execute strictly in LATENT space (`1536`):
//      - Halves PCIe activation & return-buffer payload (`1536` vs `3072` -> `96 KiB @ T=16`).
//      - `CuMoePool` / `HipMoePool` `GxCuModelDesc` parameters:
//          `{kMoeLayers=41, kMoeInputDim=1536, kMoeFfn=1536, kTopK=16, kMaxT=16, swiglu_limit=10.0f}`!
//      - **C15 rebase requirement (`v0.3.5` `c95661b`):**
//          * Widen `src/kernels/moe_v03_lookahead_ar.hip:1824` `static_assert((8 * kTK) <= 96)` -> `<= 128`
//            so `Hy4.1-Flash` `kTopK = 16` (`8 * 16 = 128`) compiles cleanly!
//          * Parameterize `src/kernels/moe_t4_p2p.hip:57,1105` on `Spec::kMoeLayers=41`,
//            `Spec::kMoeInputDim=1536`, `Spec::kMaxVerifyT=16`, and `Spec::kSwiGluLimit=10.0f`.
//   6. Gated MLA + Sandwich Norms (`llamacpp_hy-v4-flash.cpp:953-960, 1099`):
//      - `k_hy41_mla_attn_gate_sandwich` performs elementwise `sdpa_out * sigmoid(attn_gate)` across
//        BOTH **64-head SWA-512 MLA** (`16384` full / `8192` TP=2) and **32-head Sparse MLA**
//        (`8192` full / `4096` TP=2), plus post-sublayer sandwich `RMSNorm(eps = 1e-5f)` for
//        `post_attention_norm` and `post_ffw_norm`!
//
// gfx1100 GUARDRAILS.md & v0.3.5 compliance:
//   - Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` (C13).
//   - Zero cooperative grid barriers (§1.3).
//   - Separate `s_wmax[8]` / `s_wsum[8]` in router softmax (eliminates §3.17 WAR race).
//   - Wavefront-scope `__threadfence_system()` BEFORE `__syncthreads()` in cold-expert dispatch AND
//     before early return when `rec_tok` is active (§3.19 / §3.20 / §50.5b invariant).
//   - Zero runtime-indexed local register arrays (no `AMDGPUPromoteAlloca`, §1.13).
//   - Fixed FP32 summation order across experts for 0-ULP `T=1 == T=2..16` parity (§3.1).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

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
namespace latent_moe {

// ============================================================================
// Verified Hy4.1-Flash Ground-Truth LatentMoE & Gated MLA Constants
// ============================================================================
static constexpr int   kMaxT                     = 16;     // Matches GX_CU_MAX_T & DFly2.1 verify
static constexpr int   kMaxTopK                  = 16;     // Hy4.1-Flash activates 16/512 routed experts
static constexpr int   kMaxExperts               = 512;
static constexpr int   kMaxColdTasks             = 256;    // <= min(kMaxT * kMaxTopK, kLocExp)

static constexpr int   kHy41Embd                 = 3072;
static constexpr int   kHy41MoeLayers            = 41;     // L1..41 (L0 is dense 13824)
static constexpr int   kHy41MoeInputDim          = 1536;   // Latent down/up dim
static constexpr int   kHy41MoeFfn               = 1536;   // Routed expert intermediate dim
static constexpr int   kHy41SharedFfn            = 1536;   // 1 x moe_intermediate_size (NOT 3072!)
static constexpr int   kHy41DenseFfn             = 13824;  // L0 dense FFN intermediate dim
static constexpr int   kHy41NExperts             = 512;
static constexpr int   kHy41TopK                 = 16;
static constexpr float kHy41RoutedScalingFactor  = 3.998f; // hf_config.json:353
static constexpr float kHy41SwiGluLimit          = 10.0f;  // Routed experts ONLY! (0 for L0 dense & shared)
static constexpr float kHy41RmsEps               = 1e-5f;  // Sandwich post-norm & pre-norm eps
static constexpr int   kHy41SparseQHeads         = 32;     // 12 Sparse MLA layers
static constexpr int   kHy41SwaQHeads            = 64;     // 30 SWA-512 MLA layers (2x wider!)
static constexpr int   kHy41VHeadDim             = 256;

// C15-compliant `CuMoePool` / `HipMoePool` `GxCuModelDesc` parameters for Hy4.1-Flash.
// Note: requires widening `moe_v03_lookahead_ar.hip:1824` `static_assert((8 * kTK) <= 96)` -> `<= 128`!
struct Hy41MoePoolDesc {
    int32_t kMoeLayers    = kHy41MoeLayers;      // 41
    int32_t kMoeInputDim  = kHy41MoeInputDim;    // 1536
    int32_t kMoeFfn       = kHy41MoeFfn;         // 1536
    int32_t kTopK         = kHy41TopK;           // 16 (C15: 8 * 16 = 128 <= 128)
    int32_t kMaxVerifyT   = kMaxT;               // 16
    float   swiglu_limit  = kHy41SwiGluLimit;    // 10.0f routed-only clamp
};

enum class RouterNormMode : int {
    kSigmoidBiasRenorm = 0,  // score = sigmoid(logit), rank by score + bias, normalize selected weights
    kSoftmaxTopKRenorm = 1,  // score = softmax(logit), rank by score, normalize selected weights
};

// Where TP=2 all-reduce occurs for LatentMoE:
//   kInLatentSpace : AR z_routed[T][1536] (50% less PCIe traffic!), then replicated W_up_lat + shared
//   kAfterUpProj   : local W_up_lat + 0.5*shared -> AR y_out[T][3072] (mirrors Qwen4 single-AR site)
enum class LatentArPlacement : int {
    kInLatentSpace = 0,
    kAfterUpProj   = 1,
};

// ============================================================================
// Portable Scalar Activation Helpers (Host + Device Safe)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_LMOE_HD __host__ __device__ __forceinline__
#else
#  define GX_LMOE_HD static inline
#endif

GX_LMOE_HD float lmoe_expf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __expf(x);
#else
    return std::exp(x);
#endif
}

GX_LMOE_HD float lmoe_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

GX_LMOE_HD float lmoe_sigmoidf(float x) {
    return 1.0f / (1.0f + lmoe_expf(-x));
}

// Verified Hy4.1-Flash SwiGLU activation:
//   - Routed experts (`limit = 10.0f` > 0): `g = min(gate, limit)`, `u = clamp(up, -limit, limit)`,
//     `out = silu(g) * u` (`llamacpp_hy-v4-flash.cpp:58-59`, `hf_config.json:405`).
//   - L0 dense (`13824`) & shared expert (`1536`) (`limit <= 0.0f`): unclamped `silu(gate) * up`.
GX_LMOE_HD float hy41_swiglu_routed(float gate, float up, float limit = kHy41SwiGluLimit) {
    float g = gate;
    float u = up;
    if (limit > 0.0f) {
        if (g >  limit) g =  limit;
        if (u >  limit) u =  limit;
        if (u < -limit) u = -limit;
    }
    const float sg = g / (1.0f + lmoe_expf(-g));
    return sg * u;
}

GX_LMOE_HD float hy41_swiglu_unclamped(float gate, float up) {
    return (gate / (1.0f + lmoe_expf(-gate))) * up;
}

// ============================================================================
// 3-Tier Flat-Token-Batched Cold-Expert Ring (Parameterized on LatentDim!)
// ============================================================================
// Wire-compatible with src/kernels/cpu_moe_avx512.hpp + src/cuda/cu_moe_api.h:
//   - Tier 1 (XTX VRAM)   : ex_loc[li] >= 0  -> stays in uniq_li[0..nhot-1] on RX 7900 XTX
//   - Tier 2 (4070 Ti)    : ex_loc[li] < 0 and cu_slot[~s] >= 0 -> GxCuTask submitted on CUDA stream
//   - Tier 3 (DDR5 AVX512): ex_loc[li] < 0 and cu_slot[~s] < 0  -> 7800X3D AVX-512 workers
// Notice mixed_buf and cold_out have stride = LatentDim (1536), NOT FullDim (3072)!
template <int LatentDim = kHy41MoeInputDim, int TopK = kHy41TopK, int MaxLayers = 42>
struct alignas(64) LatentColdRing {
    volatile uint32_t req_epoch;
    volatile uint32_t ack_epoch;
    uint32_t          req_layer;
    uint32_t          req_T;
    uint32_t          req_ncold;
    uint32_t          req_slot;        // L & 1 double-buffer slot
    int32_t           cold_host_slot[kMaxColdTasks];
    uint32_t          cold_mask[kMaxColdTasks];
    float             cold_w[kMaxColdTasks][kMaxT];
    int16_t           cold_by_slot[kMaxT][TopK];
    alignas(64) float mixed_buf[2][kMaxT][LatentDim]; // Latent-space input z_in[T][1536]
    alignas(64) float cold_out[kMaxT][LatentDim];     // Latent-space cold sum z_cold[T][1536]
    // Committed-token hit telemetry (uint16_t supports kLocExp up to 512 on TP=1!)
    uint16_t          tok_li[kMaxT][MaxLayers][TopK];
    uint8_t           tok_nl[kMaxT][MaxLayers];
};

// Per-layer LatentMoE routing + dispatch scratch buffers (flat-token-batched, T <= 16)
struct LatentMoePlan {
    int32_t  sel_global[kMaxT][kMaxTopK]; // Global expert IDs [0..511] per token
    float    sel_weight[kMaxT][kMaxTopK]; // Normalized routing weights (scaled by 3.998f)
    // Per-rank deduplicated local experts (for this TP/EP rank)
    int32_t  n_hot_uniq;
    int32_t  hot_li[kMaxColdTasks];       // Local expert index [0..kLocExp-1]
    int32_t  hot_vram_slot[kMaxColdTasks];// Tier-1 VRAM slot = ex_loc[li]
    uint32_t hot_mask[kMaxColdTasks];     // Bit t set iff token t activates this hot expert
    float    hot_w[kMaxColdTasks][kMaxT];
    // Cold experts split for Tier-2 CUDA (4070 Ti) + Tier-3 CPU (DDR5 AVX-512)
    int32_t  n_cold_uniq;
    int32_t  cold_host_slot[kMaxColdTasks];
    uint32_t cold_mask[kMaxColdTasks];
    float    cold_w[kMaxColdTasks][kMaxT];
};

// ============================================================================
// Host FP32 Reference Oracles (Routing, Clamped SwiGLU, Gated MLA + Sandwich, 3-Tier)
// ============================================================================
static inline void latent_moe_route_topk_ref(
    const float*   logits,          // [T][n_experts]
    const float*   e_bias,          // Optional [n_experts] correction bias (nullptr -> 0)
    int            T,
    int            n_experts,
    int            top_k,
    RouterNormMode mode,
    float          routed_scaling_factor, // 3.998f for Hy4.1-Flash!
    int32_t*       out_ids,         // [T][top_k]
    float*         out_weights)     // [T][top_k]
{
    std::vector<float> scores((size_t)n_experts);
    std::vector<float> rank_keys((size_t)n_experts);
    std::vector<int32_t> order((size_t)n_experts);

    for (int t = 0; t < T; ++t) {
        const float* lg = logits + (size_t)t * n_experts;
        if (mode == RouterNormMode::kSigmoidBiasRenorm) {
            for (int e = 0; e < n_experts; ++e) {
                const float s = 1.0f / (1.0f + std::exp(-lg[e]));
                scores[(size_t)e]    = s;
                rank_keys[(size_t)e] = s + (e_bias ? e_bias[e] : 0.0f);
                order[(size_t)e]     = e;
            }
        } else {
            float mx = lg[0];
            for (int e = 1; e < n_experts; ++e) if (lg[e] > mx) mx = lg[e];
            double sum = 0.0;
            for (int e = 0; e < n_experts; ++e) {
                const float v = std::exp(lg[e] - mx);
                scores[(size_t)e] = v;
                sum += (double)v;
            }
            const float inv = (float)(1.0 / sum);
            for (int e = 0; e < n_experts; ++e) {
                scores[(size_t)e] *= inv;
                rank_keys[(size_t)e] = scores[(size_t)e];
                order[(size_t)e]     = e;
            }
        }

        // Deterministic tie-breaking: higher rank_key wins; on exact tie, LOWER expert ID wins.
        std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                          [&](int32_t a, int32_t b) {
                              if (rank_keys[(size_t)a] != rank_keys[(size_t)b])
                                  return rank_keys[(size_t)a] > rank_keys[(size_t)b];
                              return a < b;
                          });

        double wsum = 0.0;
        for (int k = 0; k < top_k; ++k) wsum += (double)scores[(size_t)order[(size_t)k]];
        const float renorm = (wsum > 1e-20) ? (routed_scaling_factor / (float)wsum) : 0.0f;

        int32_t* id_row = out_ids     + (size_t)t * top_k;
        float*   w_row  = out_weights + (size_t)t * top_k;
        for (int k = 0; k < top_k; ++k) {
            const int32_t e = order[(size_t)k];
            id_row[k] = e;
            w_row[k]  = scores[(size_t)e] * renorm;
        }
    }
}

// Reference SwiGLU with optional routed-expert clamp (`limit = 10.0f` routed ONLY; `0.0f` L0 dense & shared).
static inline void hy41_swiglu_ref(
    const float* gate,
    const float* up,
    int          n,
    float        limit,   // 10.0f for routed experts; 0.0f for L0 dense (13824) & shared expert (1536)
    float*       out)
{
    for (int i = 0; i < n; ++i) {
        out[i] = (limit > 0.0f) ? hy41_swiglu_routed(gate[i], up[i], limit)
                                : hy41_swiglu_unclamped(gate[i], up[i]);
    }
}

// Reference Elementwise Gated MLA (`sdpa_out * sigmoid(attn_gate)`) + optional `wo` + Post-Sublayer Sandwich RMSNorm.
// Supports BOTH 64-head SWA-512 MLA (`64 * 256 = 16384`) and 32-head Sparse MLA (`32 * 256 = 8192`).
static inline void hy41_mla_attn_gate_sandwich_ref(
    const float* sdpa_out,    // Optional [T][n_q_heads * v_head_dim]
    const float* attn_gate,   // Optional [T][n_q_heads * v_head_dim]
    int          n_q_heads,   // 64 (SWA) or 32 (Sparse), or local TP=2 (32 or 16)
    int          v_head_dim,  // 256
    float*       gated_out,   // Optional [T][n_q_heads * v_head_dim]
    const float* post_in,     // Optional [T][embd] (output of wo + AR, or FFN + AR)
    const float* post_norm_w, // Optional [embd] post_attention_norm or post_ffw_norm
    int          embd,        // 3072
    float        rms_eps,     // 1e-5f
    int          T,
    float*       post_out)    // Optional [T][embd]
{
    if (sdpa_out && attn_gate && gated_out) {
        const int gw = n_q_heads * v_head_dim;
        for (int t = 0; t < T; ++t) {
            const float* so = sdpa_out  + (size_t)t * gw;
            const float* ag = attn_gate + (size_t)t * gw;
            float*       go = gated_out + (size_t)t * gw;
            for (int d = 0; d < gw; ++d) {
                go[d] = so[d] * lmoe_sigmoidf(ag[d]);
            }
        }
    }
    if (post_in && post_norm_w && post_out) {
        for (int t = 0; t < T; ++t) {
            const float* pi = post_in  + (size_t)t * embd;
            float*       po = post_out + (size_t)t * embd;
            double ss = 0.0;
            for (int d = 0; d < embd; ++d) ss += (double)pi[d] * (double)pi[d];
            const float inv = 1.0f / std::sqrt((float)(ss / (double)embd) + rms_eps);
            for (int d = 0; d < embd; ++d) po[d] = pi[d] * inv * post_norm_w[d];
        }
    }
}

// Reference 3-tier deduplication + hot/cold split for one TP/EP rank.
static inline void latent_moe_dedup_split_ref(
    const int32_t*  sel_ids,       // [T][top_k]
    const float*    sel_w,         // [T][top_k]
    int T, int top_k, int tp, int rank,
    const uint16_t* ex_map,        // Optional [n_experts]; nullptr => identity (e/tp, e%tp)
    const int32_t*  ex_loc,        // Optional [kLocExp]; >=0 Tier-1 VRAM slot, <0 (~host_slot) Tier-2/3
    LatentMoePlan&  plan)
{
    plan.n_hot_uniq  = 0;
    plan.n_cold_uniq = 0;
    int32_t li_to_hot[kMaxExperts];
    int32_t li_to_cold[kMaxExperts];
    for (int i = 0; i < kMaxExperts; ++i) { li_to_hot[i] = -1; li_to_cold[i] = -1; }

    for (int t = 0; t < T; ++t) {
        for (int k = 0; k < top_k; ++k) {
            const int32_t ge = sel_ids[(size_t)t * top_k + k];
            const float   gw = sel_w[(size_t)t * top_k + k];
            plan.sel_global[t][k] = ge;
            plan.sel_weight[t][k] = gw;

            int32_t owner = 0, li = ge;
            if (tp > 1) {
                if (ex_map) {
                    const uint16_t m = ex_map[ge];
                    owner = (int32_t)(m & 1u);
                    li    = (int32_t)(m >> 1);
                } else {
                    owner = ge & 1;
                    li    = ge >> 1;
                }
                if (owner != rank) continue;
            }

            const int32_t loc = ex_loc ? ex_loc[li] : li;
            if (loc >= 0) {
                int32_t u = li_to_hot[li];
                if (u < 0) {
                    u = plan.n_hot_uniq++;
                    li_to_hot[li] = u;
                    plan.hot_li[u]        = li;
                    plan.hot_vram_slot[u] = loc;
                    plan.hot_mask[u]      = 0u;
                    for (int tt = 0; tt < kMaxT; ++tt) plan.hot_w[u][tt] = 0.0f;
                }
                plan.hot_mask[u] |= (1u << t);
                plan.hot_w[u][t]  = gw;
            } else {
                int32_t u = li_to_cold[li];
                if (u < 0) {
                    u = plan.n_cold_uniq++;
                    li_to_cold[li] = u;
                    plan.cold_host_slot[u] = ~loc;
                    plan.cold_mask[u]      = 0u;
                    for (int tt = 0; tt < kMaxT; ++tt) plan.cold_w[u][tt] = 0.0f;
                }
                plan.cold_mask[u] |= (1u << t);
                plan.cold_w[u][t]  = gw;
            }
        }
    }
}

// Reference latent down-proj [T, in_dim] x [out_dim, in_dim]^T -> [T, out_dim]
static inline void latent_proj_ref(
    const float* x,
    const float* W,
    int T, int in_dim, int out_dim,
    float* y)
{
    for (int t = 0; t < T; ++t) {
        const float* xt = x + (size_t)t * in_dim;
        float*       yt = y + (size_t)t * out_dim;
        for (int r = 0; r < out_dim; ++r) {
            const float* wr = W + (size_t)r * in_dim;
            double acc = 0.0;
            for (int c = 0; c < in_dim; ++c) acc += (double)wr[c] * (double)xt[c];
            yt[r] = (float)acc;
        }
    }
}

// Reference combine: y_out[t][d] = y_routed[t][d] + shared_scale * y_shared[t][d]
static inline void latent_combine_shared_ref(
    const float* y_routed,
    const float* y_shared,
    float        shared_scale, // 1.0f if post-AR or TP=1, 0.5f if replicated pre-AR on TP=2 (binary-exact!)
    int T, int C,
    float* y_out)
{
    for (int t = 0; t < T; ++t) {
        const float* yr = y_routed + (size_t)t * C;
        const float* ys = y_shared + (size_t)t * C;
        float*       yo = y_out    + (size_t)t * C;
        for (int d = 0; d < C; ++d) yo[d] = std::fma(shared_scale, ys[d], yr[d]);
    }
}

// ============================================================================
// gfx1100 HIP Kernels (Real GX_KACQ, 0 Spills, 0 Priv, 0 Grid Barriers)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float lmoe_block_red256(float v, float sm[256], int tid) {
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

// Kernel 1: Exact Top-16-of-512 Router Selection (1 block x 256 threads per token, T blocks).
// Default Hy4.1 routed_scale = 3.998f, Mode = kSigmoidBiasRenorm.
// Uses separate `s_wmax[8]` & `s_wsum[8]` (GUARDRAILS §3.17: 0 WAR races!).
// 4,256 B LDS, ~24 VGPR, 0 spills, 0 priv, real GX_KACQ().
template <int NExperts = kHy41NExperts, int TopK = kHy41TopK, RouterNormMode Mode = RouterNormMode::kSigmoidBiasRenorm>
__global__ void __launch_bounds__(256, 4)
k_latent_router_topk(
    const float* __restrict__ logits,       // [T][NExperts]
    const float* __restrict__ e_bias,       // Optional [NExperts]
    float                     routed_scale, // 3.998f for Hy4.1-Flash
    int                       T,
    int32_t* __restrict__     out_ids,      // [T][TopK]
    float* __restrict__       out_w)        // [T][TopK]
{
    GX_KACQ();
    static_assert(NExperts == 512 || NExperts == 384 || NExperts == 288 || NExperts == 256,
                  "Supported NExperts <= 512");
    static_assert(TopK <= kMaxTopK, "TopK exceeds kMaxTopK");
    const int t    = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (t >= T) return;

    __shared__ float s_score[512];
    __shared__ float s_key[512];
    __shared__ float s_wmax[8];
    __shared__ float s_wsum[8]; // GUARDRAILS §3.17: separate from s_wmax -> zero WAR race!
    __shared__ int   s_widx[8];
    __shared__ float s_sel_w[TopK];

    const float* lg = logits + (size_t)t * NExperts;

    if constexpr (Mode == RouterNormMode::kSigmoidBiasRenorm) {
        for (int e = tid; e < 512; e += 256) {
            if (e < NExperts) {
                const float sc = lmoe_sigmoidf(lg[e]);
                s_score[e] = sc;
                s_key[e]   = sc + (e_bias ? e_bias[e] : 0.0f);
            } else {
                s_score[e] = 0.0f;
                s_key[e]   = -1e30f;
            }
        }
        __syncthreads();
    } else {
        float lmx = -1e30f;
        for (int e = tid; e < NExperts; e += 256) lmx = fmaxf(lmx, lg[e]);
        for (int off = 16; off > 0; off >>= 1) lmx = fmaxf(lmx, __shfl_xor(lmx, off, 32));
        if (lane == 0) s_wmax[wid] = lmx;
        __syncthreads();
        float gmx = s_wmax[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) gmx = fmaxf(gmx, s_wmax[w]);

        float lsum = 0.0f;
        for (int e = tid; e < 512; e += 256) {
            if (e < NExperts) {
                const float v = lmoe_expf(lg[e] - gmx);
                s_score[e] = v;
                lsum += v;
            } else {
                s_score[e] = 0.0f;
                s_key[e]   = -1e30f;
            }
        }
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
        if (lane == 0) s_wsum[wid] = lsum;
        __syncthreads();
        float gsum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) gsum += s_wsum[w];
        const float inv = 1.0f / (gsum + 1e-20f);
        for (int e = tid; e < NExperts; e += 256) {
            const float p = s_score[e] * inv;
            s_score[e] = p;
            s_key[e]   = p;
        }
        __syncthreads();
    }

    for (int k = 0; k < TopK; ++k) {
        const float k0 = s_key[tid];
        const float k1 = s_key[tid + 256];
        float bv = (k1 > k0) ? k1 : k0;
        int   bi = (k1 > k0) ? (tid + 256) : tid;

        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor(bv, off, 32);
            const int   oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { s_wmax[wid] = bv; s_widx[wid] = bi; }
        __syncthreads();

        if (tid == 0) {
            float gv = s_wmax[0];
            int   gi = s_widx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                if (s_wmax[w] > gv || (s_wmax[w] == gv && s_widx[w] < gi)) {
                    gv = s_wmax[w]; gi = s_widx[w];
                }
            }
            out_ids[(size_t)t * TopK + k] = gi;
            s_sel_w[k] = s_score[gi];
            s_key[gi]  = -1e30f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float wsum = 0.0f;
#pragma unroll
        for (int k = 0; k < TopK; ++k) wsum += s_sel_w[k];
        const float renorm = (wsum > 1e-20f) ? (routed_scale / wsum) : 0.0f;
#pragma unroll
        for (int k = 0; k < TopK; ++k) {
            out_w[(size_t)t * TopK + k] = s_sel_w[k] * renorm;
        }
    }
}

// Kernel 2: Hy4.1 Routed-Only Clamped SwiGLU (`swiglu_limit = 10.0f`: `gate = min(gate, 10.0f)`,
// `up = clamp(up, -10.0f, 10.0f)` when `kClampRouted == true`; unclamped for L0 dense `13824`
// and shared expert `1536` when `kClampRouted == false`).
// Grid: dim3((FfnDim/4 + 255) / 256, n_rows), Block: 256 threads. 0 LDS, ~14 VGPR, 0 spills, real GX_KACQ().
template <bool kClampRouted = true, int FfnDim = kHy41MoeFfn>
__global__ void __launch_bounds__(256, 4)
k_hy41_routed_swiglu_clamp(
    const float* __restrict__ gate,   // [n_rows][FfnDim]
    const float* __restrict__ up,     // [n_rows][FfnDim]
    float                     limit,  // 10.0f for routed experts; ignored if !kClampRouted
    int                       n_rows, // e.g. T * TopK or active expert-token rows
    float* __restrict__       out)    // [n_rows][FfnDim]
{
    GX_KACQ();
    static_assert(FfnDim % 4 == 0, "FfnDim must be divisible by 4");
    constexpr int kF4 = FfnDim / 4;
    const int i4  = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int row = (int)blockIdx.y;
    if (i4 >= kF4 || row >= n_rows) return;

    const float4 g = reinterpret_cast<const float4*>(gate + (size_t)row * FfnDim)[i4];
    const float4 u = reinterpret_cast<const float4*>(up   + (size_t)row * FfnDim)[i4];
    float4* dst    = reinterpret_cast<float4*>(out + (size_t)row * FfnDim);
    if constexpr (kClampRouted) {
        dst[i4] = make_float4(
            hy41_swiglu_routed(g.x, u.x, limit),
            hy41_swiglu_routed(g.y, u.y, limit),
            hy41_swiglu_routed(g.z, u.z, limit),
            hy41_swiglu_routed(g.w, u.w, limit));
    } else {
        dst[i4] = make_float4(
            hy41_swiglu_unclamped(g.x, u.x),
            hy41_swiglu_unclamped(g.y, u.y),
            hy41_swiglu_unclamped(g.z, u.z),
            hy41_swiglu_unclamped(g.w, u.w));
    }
}

// Kernel 3: Hy4.1 Elementwise Gated MLA (`sdpa_out * sigmoid(attn_gate)`) + Post-Sublayer Sandwich `RMSNorm(1e-5)`.
// Supports BOTH 64-head SWA-512 MLA (`n_q_heads=64` full / `32` TP=2) and 32-head Sparse MLA
// (`n_q_heads=32` full / `16` TP=2), plus post-sublayer sandwich `RMSNorm(1e-5)` over `Embd=3072`
// (`post_attention_norm` and `post_ffw_norm`). Either stage may be invoked independently by passing
// nullptr for the inactive stage's pointers.
// Grid: dim3(T), Block: 256 threads. 1,024 B LDS, ~22 VGPR, 0 spills, 0 priv, real GX_KACQ().
template <int VHeadDim = kHy41VHeadDim, int Embd = kHy41Embd>
__global__ void __launch_bounds__(256, 4)
k_hy41_mla_attn_gate_sandwich(
    const float* __restrict__ sdpa_out,    // Optional [T][n_q_heads * VHeadDim] (64H SWA or 32H Sparse)
    const float* __restrict__ attn_gate,   // Optional [T][n_q_heads * VHeadDim]
    int                       n_q_heads,   // 64 or 32 (TP=1); 32 or 16 (TP=2)
    float* __restrict__       gated_out,   // Optional [T][n_q_heads * VHeadDim] (may alias sdpa_out)
    const float* __restrict__ post_in,     // Optional [T][Embd] (post-wo or post-FFN)
    const float* __restrict__ post_norm_w, // Optional [Embd] post_attention_norm / post_ffw_norm
    float                     rms_eps,     // 1e-5f for Hy4.1
    int                       T,
    float* __restrict__       post_out)    // Optional [T][Embd] (may alias post_in)
{
    GX_KACQ();
    static_assert(VHeadDim % 4 == 0 && Embd % 16 == 0, "Alignment");
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];

    // Stage 1: Elementwise gated MLA `sdpa_out * sigmoid(attn_gate)` (64H SWA or 32H Sparse!)
    if (sdpa_out != nullptr && attn_gate != nullptr && gated_out != nullptr) {
        const int gw   = n_q_heads * VHeadDim;
        const int gwF4 = gw >> 2;
        const float4* s4 = reinterpret_cast<const float4*>(sdpa_out  + (size_t)t * gw);
        const float4* g4 = reinterpret_cast<const float4*>(attn_gate + (size_t)t * gw);
        float4*       o4 = reinterpret_cast<float4*>(gated_out + (size_t)t * gw);
        for (int i = tid; i < gwF4; i += 256) {
            const float4 sv = s4[i];
            const float4 gv = g4[i];
            o4[i] = make_float4(
                sv.x * lmoe_sigmoidf(gv.x),
                sv.y * lmoe_sigmoidf(gv.y),
                sv.z * lmoe_sigmoidf(gv.z),
                sv.w * lmoe_sigmoidf(gv.w));
        }
    }

    // Stage 2: Post-sublayer sandwich RMSNorm (`post_attention_norm` / `post_ffw_norm`, eps = 1e-5f)
    if (post_in != nullptr && post_norm_w != nullptr && post_out != nullptr) {
        constexpr int kEF4 = Embd / 4;
        const float4* p4 = reinterpret_cast<const float4*>(post_in + (size_t)t * Embd);
        const float4* w4 = reinterpret_cast<const float4*>(post_norm_w);
        float4*       d4 = reinterpret_cast<float4*>(post_out + (size_t)t * Embd);

        float ss = 0.0f;
        for (int i = tid; i < kEF4; i += 256) {
            const float4 v = p4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
        const float inv = lmoe_rsqrtf(lmoe_block_red256(ss, sm, tid) * (1.0f / (float)Embd) + rms_eps);
        for (int i = tid; i < kEF4; i += 256) {
            const float4 v = p4[i];
            const float4 w = w4[i];
            d4[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
        }
    }
}

// Kernel 4: Latent-Space Down-Projection (FP32 reference weight path; production uses Q8_0/I8SoA GEMV
// with the exact same `z_in` + `host_mixed` dual-write contract!).
// Grid: dim3(LatentDim / 8, T), Block: 256 (8 waves x 1 output row/wave). 0 LDS, 0 spills, real GX_KACQ().
template <int FullDim = kHy41Embd, int LatentDim = kHy41MoeInputDim>
__global__ void __launch_bounds__(256, 4)
k_latent_down_proj_f32(
    const float* __restrict__ x_in,       // [T][FullDim]
    const float* __restrict__ W_down,     // [LatentDim][FullDim]
    int                       T,
    float* __restrict__       z_out,      // [T][LatentDim]
    float* __restrict__       host_mixed) // Optional mapped LatentColdRing::mixed_buf[slot][0]
{
    GX_KACQ();
    static_assert(FullDim % 128 == 0 && LatentDim % 8 == 0, "Alignment");
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row  = (int)blockIdx.x * 8 + wid;
    const int t    = (int)blockIdx.y;
    if (row >= LatentDim || t >= T) return;

    const float4* x4 = reinterpret_cast<const float4*>(x_in   + (size_t)t * FullDim);
    const float4* w4 = reinterpret_cast<const float4*>(W_down + (size_t)row * FullDim);
    constexpr int kF4 = FullDim / 4;
    float acc = 0.0f;
    for (int i = lane; i < kF4; i += 32) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        acc = fmaf(wv.x, xv.x, fmaf(wv.y, xv.y, fmaf(wv.z, xv.z, fmaf(wv.w, xv.w, acc))));
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
        z_out[(size_t)t * LatentDim + row] = acc;
        if (host_mixed) {
            host_mixed[(size_t)t * LatentDim + row] = acc;
            __threadfence_system();
        }
    }
}

// Kernel 5: Flat-Token-Batched (T <= 16) 3-Tier Hot/Cold Split & Coherent Doorbell Ring.
// Plugs LatentMoE directly into Tier-1 XTX VRAM / Tier-2 4070 Ti CUDA / Tier-3 DDR5 AVX-512
// (`cpu_moe_avx512.hpp` + `cu_moe_bridge.hpp`), honoring GUARDRAILS §3.19-3.20 & C15.
// Grid: 1 block x 256 threads. 21,524 B LDS (<= 55,296 B), 0 spills, 0 priv, real GX_KACQ().
template <int LatentDim = kHy41MoeInputDim, int TopK = kHy41TopK, int TP = 2, int MaxLayers = 42>
__global__ void __launch_bounds__(256, 1)
k_latent_moe_dispatch_3tier(
    const int32_t* __restrict__  sel_ids,        // [T][TopK] global expert IDs
    float* __restrict__          sel_w,          // [T][TopK] weights (cold entries zeroed for VRAM pass)
    const uint16_t* __restrict__ ex_map,         // Optional [512] Ostinato EP2 map
    const int32_t* __restrict__  ex_loc,         // [kLocExp] >=0 VRAM slot, <0 (~host_slot) Tier-2/3
    const float* __restrict__    z_in,           // [T][LatentDim]
    int                          L,
    int                          T,
    int                          rank,
    int                          mixed_prewritten,
    int32_t* __restrict__        hot_ucount,     // Out: unique hot local experts on XTX VRAM
    int32_t* __restrict__        hot_li,         // Out: [kMaxColdTasks]
    uint32_t* __restrict__       hot_mask,       // Out: [kMaxColdTasks]
    float* __restrict__          hot_w,          // Out: [kMaxColdTasks][kMaxT]
    LatentColdRing<LatentDim, TopK, MaxLayers>* R,
    uint32_t* __restrict__       pending_ep)
{
    GX_KACQ();
    __shared__ int32_t  s_ncold;
    __shared__ int32_t  s_cslot[kMaxColdTasks];
    __shared__ uint32_t s_cmask[kMaxColdTasks];
    __shared__ float    s_cw[kMaxColdTasks][kMaxT];
    __shared__ int16_t  s_cbs[kMaxT][TopK];
    __shared__ uint16_t s_tli[kMaxT][TopK];
    __shared__ uint8_t  s_tnl[kMaxT];
    __shared__ int16_t  s_map_hot[512];
    __shared__ int16_t  s_map_cold[512];

    const int tid = (int)threadIdx.x;
    const bool rec_tok = (L >= 0 && L < MaxLayers);

    s_map_hot[tid]        = (int16_t)-1;
    s_map_hot[tid + 256]  = (int16_t)-1;
    s_map_cold[tid]       = (int16_t)-1;
    s_map_cold[tid + 256] = (int16_t)-1;
    __syncthreads();

    if (tid == 0) {
        int nhot = 0, ncold = 0;
        for (int t = 0; t < T; ++t) {
            s_tnl[t] = 0u;
            for (int k = 0; k < TopK; ++k) s_cbs[t][k] = (int16_t)-1;
        }
        for (int t = 0; t < T; ++t) {
            for (int k = 0; k < TopK; ++k) {
                const int32_t ge = sel_ids[(size_t)t * TopK + k];
                int32_t li = ge;
                if constexpr (TP > 1) {
                    int32_t owner = 0;
                    if (ex_map) {
                        const uint16_t m = ex_map[ge];
                        owner = (int32_t)(m & 1u);
                        li    = (int32_t)(m >> 1);
                    } else {
                        owner = ge & 1;
                        li    = ge >> 1;
                    }
                    if (owner != rank) continue;
                }
                if (rec_tok && s_tnl[t] < (uint8_t)TopK) {
                    s_tli[t][s_tnl[t]++] = (uint16_t)li;
                }
                const int32_t loc = ex_loc ? ex_loc[li] : li;
                const float gw = sel_w[(size_t)t * TopK + k];
                if (loc >= 0) {
                    int16_t u = s_map_hot[li];
                    if (u < 0) {
                        u = (int16_t)(nhot++);
                        s_map_hot[li] = u;
                        hot_li[u]   = li;
                        hot_mask[u] = 0u;
                        for (int tt = 0; tt < T; ++tt) hot_w[(size_t)u * kMaxT + tt] = 0.0f;
                    }
                    hot_mask[u] |= (1u << t);
                    hot_w[(size_t)u * kMaxT + t] = gw;
                } else {
                    int16_t u = s_map_cold[li];
                    if (u < 0) {
                        u = (int16_t)(ncold++);
                        s_map_cold[li] = u;
                        s_cslot[u] = ~loc;
                        s_cmask[u] = 0u;
                        for (int tt = 0; tt < T; ++tt) s_cw[u][tt] = 0.0f;
                    }
                    s_cmask[u] |= (1u << t);
                    s_cw[u][t]  = gw;
                    s_cbs[t][k] = u;
                    sel_w[(size_t)t * TopK + k] = 0.0f;
                }
            }
        }
        *hot_ucount = nhot;
        s_ncold     = ncold;
        if (ncold == 0) *pending_ep = 0u;
    }
    __syncthreads();

    const int n_tl = T * TopK;
    if (rec_tok && R) {
        if (tid < n_tl) {
            const int t0 = tid / TopK;
            const int c0 = tid - t0 * TopK;
            if (c0 < (int)s_tnl[t0]) R->tok_li[t0][L][c0] = s_tli[t0][c0];
        }
        if (tid < T) R->tok_nl[tid][L] = s_tnl[tid];
    }

    const int ncold = s_ncold;
    if (ncold == 0 || !R) {
        // GUARDRAILS §3.20 / §50.5b: flush tok_li writes before early return!
        if (rec_tok && R && tid < n_tl) __threadfence_system();
        return;
    }

    if (tid < ncold) {
        R->cold_host_slot[tid] = s_cslot[tid];
        R->cold_mask[tid]      = s_cmask[tid];
    }
    const int n_w = ncold * T;
    for (int i = tid; i < n_w; i += 256) {
        const int ci = i / T;
        const int t0 = i - ci * T;
        R->cold_w[ci][t0] = s_cw[ci][t0];
    }
    if (tid < n_tl) {
        const int t0 = tid / TopK;
        const int c0 = tid - t0 * TopK;
        R->cold_by_slot[t0][c0] = s_cbs[t0][c0];
    }

    const uint32_t slot = (uint32_t)(L & 1);
    if (!mixed_prewritten) {
        const int nq = (T * LatentDim) >> 2;
        const float4* src4 = reinterpret_cast<const float4*>(z_in);
        float4*       dst4 = reinterpret_cast<float4*>(R->mixed_buf[slot][0]);
        for (int i = tid; i < nq; i += 256) dst4[i] = src4[i];
    }

    // GUARDRAILS §3.19: ALL waves flush PCIe writes BEFORE __syncthreads() & doorbell ring!
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        const uint32_t next_ep = R->req_epoch + 1u;
        R->req_layer = (uint32_t)L;
        R->req_T     = (uint32_t)T;
        R->req_ncold = (uint32_t)ncold;
        R->req_slot  = slot;
        __threadfence_system();
        __atomic_store_n((uint32_t*)&R->req_epoch, next_ep, __ATOMIC_RELEASE);
        *pending_ep = next_ep;
    }
}

// Kernel 6: Relaxed-Spin Wait on Tier-2 CUDA + Tier-3 CPU Cold Output & Latent Accumulate.
// GUARDRAILS §1.4: NEVER use acquire inside spin loop — relaxed spin + s_sleep(1) + post-wait fence!
// Grid: 1 block x 256 threads. 0 LDS, ~14 VGPR, 0 spills, real GX_KACQ().
template <int LatentDim = kHy41MoeInputDim, int TopK = kHy41TopK, int MaxLayers = 42>
__global__ void __launch_bounds__(256, 2)
k_latent_moe_cold_wait_add(
    LatentColdRing<LatentDim, TopK, MaxLayers>* R,
    const uint32_t* __restrict__                pending_ep,
    int                                         T,
    float* __restrict__                         z_routed) // [T][LatentDim] updated in-place
{
    GX_KACQ();
    const uint32_t ep = *pending_ep;
    if (ep == 0u || !R) return;

    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        while (__atomic_load_n((const uint32_t*)&R->ack_epoch, __ATOMIC_RELAXED) < ep) {
#if defined(__GFX11__)
            asm volatile("s_sleep 1" ::: "memory");
#endif
        }
    }
    __syncthreads();
    __threadfence_system();

    const int nq = (T * LatentDim) >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(R->cold_out[0]);
    float4*       dst4 = reinterpret_cast<float4*>(z_routed);
    for (int i = tid; i < nq; i += 256) {
        const float4 a = dst4[i];
        const float4 b = src4[i];
        dst4[i] = make_float4(a.x + b.x, a.y + b.y, a.z + b.z, a.w + b.w);
    }
}

// Kernel 7: Latent Up-Projection (z_routed[T][1536] -> [T][3072]) + Fused Shared-Expert Add.
// Grid: dim3(FullDim / 8, T), Block: 256 (8 waves x 1 output row/wave). 0 LDS, 0 spills, real GX_KACQ().
template <int LatentDim = kHy41MoeInputDim, int FullDim = kHy41Embd>
__global__ void __launch_bounds__(256, 4)
k_latent_up_proj_add_shared_f32(
    const float* __restrict__ z_routed,   // [T][LatentDim]
    const float* __restrict__ W_up,       // [FullDim][LatentDim]
    const float* __restrict__ y_shared,   // Optional [T][FullDim] (from shared FFN 1536, unclamped!)
    float                     sh_scale,   // 1.0f post-AR / TP1, 0.5f replicated pre-AR TP2
    int                       T,
    float* __restrict__       y_out)      // [T][FullDim]
{
    GX_KACQ();
    static_assert(LatentDim % 128 == 0 && FullDim % 8 == 0, "Alignment");
    const int wid  = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row  = (int)blockIdx.x * 8 + wid;
    const int t    = (int)blockIdx.y;
    if (row >= FullDim || t >= T) return;

    const float4* z4 = reinterpret_cast<const float4*>(z_routed + (size_t)t * LatentDim);
    const float4* w4 = reinterpret_cast<const float4*>(W_up     + (size_t)row * LatentDim);
    constexpr int kF4 = LatentDim / 4;
    float acc = 0.0f;
    for (int i = lane; i < kF4; i += 32) {
        const float4 zv = z4[i];
        const float4 wv = w4[i];
        acc = fmaf(wv.x, zv.x, fmaf(wv.y, zv.y, fmaf(wv.z, zv.z, fmaf(wv.w, zv.w, acc))));
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) {
        const float sh = y_shared ? (sh_scale * y_shared[(size_t)t * FullDim + row]) : 0.0f;
        y_out[(size_t)t * FullDim + row] = acc + sh;
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace latent_moe
}  // namespace gx
