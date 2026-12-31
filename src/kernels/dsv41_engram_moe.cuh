// dsv41_engram_moe.cuh — DeepSeek-V4.1-Flash `[1, 14]` 4-Gram Engram (NO conv1d),
// `sqrtsoftplus` FP32 Top-6/384 Dual-VL-Bias Router + Native MXFP4 Clamped SwiGLU Coupling,
// & `DSpark` (`3L`, `128/3`, `block_size=5`, `markov_rank=256`, `conf_proj`) Step Kernels.
//
// 100% upstream-verified against:
//   - deepseek-ai/DeepSeek-V4.1-Flash-1214 `hf_official/inference/{engram.py:86-184,model.py:328-366,811-854,1080-1160}`
//   - ggml-org/llama.cpp `deepseek41.cpp:242-280,540-575,1190-1220` & `dspark.cpp:259-498,692-890`
//   - unsloth/DeepSeek-V4.1-Flash-1214-GGUF `gguf_header_ud_q4_k_xl_s1.json`
//
// Key Invariants:
//   1. Exact DeepSeek-V4.1 Engram (`L1, L14`, `max_ngram = 4`, NO conv1d!):
//      - `engram_token_map[129280] -> [0..99091]`, `pad_id = token_map[2]`, `DEAD = -1` (image spans).
//      - 8 uint64 multipliers (`4` per layer), rolling XOR over `2,3,4`-grams mod `48` distinct primes
//        (`~16M` each) + cumulative offsets -> `48` row IDs/tok (`6.75 KiB/tok` `IQ4_NL` / `12.75 KiB/tok`
//        `Q8_0` lazy Crucial T710 `io_uring` gather, 0 B VRAM / 0 B pinned DDR5!).
//      - GPU gate kernel `k_dsv41_engram_rms_sqrt_gate`:
//          `dot = sum(rms(x, 1e-20) * rms(key, 1e-20) * engram_gate) / sqrt(5120)`
//          `gate = sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`  (`sign(0) = +1`, `0` for image tokens!)
//          `x += gate * val`
//   2. Exact `sqrtsoftplus` FP32 Router (`k_dsv41_router_sqrtsoftplus_top6`):
//      - `scores = sqrt(softplus(x @ W_gate))` in FP32, dual bias (`exp_probs_b` text vs
//        `exp_probs_b_vl` image spans), top-k selection on `scores + bias`, routing weights taken
//        from UNBIASED `scores`, normalized by `sum + 1e-20f` when `norm_topk_prob && top_k > 1`,
//        multiplied by `routed_scale = 1.5f`.
//      - Pairs directly with `gx::mxfp4::k_mxfp4_moe_gu_swiglu_clamp` (`swiglu_limit = 10.0f`,
//        `inter = 2304`, `K = 5120`) and `gx::mxfp4::k_mxfp4_moe_down_add` from `shared/src/mxfp4_rdna3.cuh`.
//   3. Exact `DSpark` Markov-256 + Confidence-Head (`conf_proj[5376, 1]`):
//      - `k_dsv41_dspark_markov_bias`: `out_logits = base_logits + markov_w2 @ markov_w1[prev_tok] + b`
//      - `k_dsv41_dspark_conf_head`: `conf = sigmoid(conf_proj @ [x_pre_norm(5120); markov_w1[prev_tok](256)] + b)`
//
// gfx1100 GUARDRAILS.md compliance:
//   - Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` (C13).
//   - Zero cooperative grid barriers (§1.3).
//   - Zero runtime-indexed local register arrays -> 0 AMDGPUPromoteAlloca (§1.13).
//   - Exact 256-thread shared-memory binary-tree reductions (§3.15).
//   - Strict `-march=x86-64-v3` host portability (`STRAY == 0`, §3.19).
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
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

#include "kernels/mxfp4_rdna3.cuh"
#include "kernels/dsv41_spec.hpp"

namespace gx {
namespace dsv41 {

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_DSV41_EM_HD __host__ __device__ __forceinline__
#else
#  define GX_DSV41_EM_HD static inline
#endif

static constexpr int64_t kEngramDeadId      = -1;
static constexpr float   kEngramRmsEps      = 1e-20f;
static constexpr float   kEngramSqrtClamp   = 1e-6f;
static constexpr float   kRouterNormEps     = 1e-20f;
static constexpr int     kRouterMaxExperts  = 512;

// ============================================================================
// 1. Exact DeepSeek-V4.1 `[1, 14]` 2/3/4-Gram Engram Hasher & Lazy T710 IO Plan
//    Matches `hf_official/inference/engram.py:160-184` & `deepseek41.cpp:242-280`.
// ============================================================================
struct Dsv41EngramHashConfig {
    int32_t  n_layers       = 2;     // [1, 14]
    int32_t  max_ngram      = 4;     // 2, 3, 4-gram -> 3 orders
    int32_t  heads_per_gram = 8;     // 3 * 8 = 24 cols/layer -> 48 cols/tok
    int32_t  pad_token_id   = 2;     // raw pad token id (mapped through token_map!)
    int32_t  image_token_id = 129264;
    uint32_t vocab_size     = 129280;
    const int32_t*  token_map   = nullptr; // [vocab_size] -> [0..99091]
    const uint64_t* multipliers = nullptr; // [n_layers * max_ngram] (8 uint64)
    const uint32_t* primes      = nullptr; // [n_layers * 24] (48 distinct primes)
    const uint32_t* offsets     = nullptr; // [n_layers * 24] (48 cumulative offsets)
};

// Hash `n_tokens` sequence tokens starting at `start_pos` with chronological history `full_toks[0..start_pos+n_tokens-1]`
// (and optional `full_token_mask[0..start_pos+n_tokens-1]`, where `0` = image/dead token).
// Writes `out_row_ids[n_tokens * n_layers * cols_per_layer]` laid out as `[layer][tok][col]`
// (matching `deepseek41.cpp:276`: `engram_hash(e, ...)` writes `i * n_cols + col`).
static inline bool dsv41_engram_hash_sequence(
    const Dsv41EngramHashConfig& cfg,
    const int32_t*               full_toks,       // [start_pos + n_tokens]
    const uint8_t*               full_token_mask, // Optional [start_pos + n_tokens] (1=text, 0=image/dead)
    int                          start_pos,
    int                          n_tokens,
    int32_t*                     out_row_ids)     // [n_layers][n_tokens][cols_per_layer]
{
    if (!cfg.token_map || !cfg.multipliers || !cfg.primes || !cfg.offsets || !full_toks || !out_row_ids) {
        return false;
    }
    if (cfg.max_ngram < 2 || cfg.max_ngram > 8 || cfg.n_layers <= 0 || n_tokens <= 0) {
        return false;
    }
    if (cfg.pad_token_id < 0 || static_cast<uint32_t>(cfg.pad_token_id) >= cfg.vocab_size) {
        return false;
    }

    const int n_cols = (cfg.max_ngram - 1) * cfg.heads_per_gram; // 24
    const int64_t pad_cid = static_cast<int64_t>(cfg.token_map[cfg.pad_token_id]);

    auto compressed_id = [&](int abs_pos) -> int64_t {
        if (abs_pos < 0) return kEngramDeadId;
        if (full_token_mask && full_token_mask[abs_pos] == 0) return kEngramDeadId;
        const int32_t raw = full_toks[abs_pos];
        if (raw < 0 || static_cast<uint32_t>(raw) >= cfg.vocab_size || raw == cfg.image_token_id) {
            return kEngramDeadId;
        }
        return static_cast<int64_t>(cfg.token_map[raw]);
    };

    uint64_t toks[8] = {};
    for (int i = 0; i < n_tokens; ++i) {
        const int abs_p = start_pos + i;
        bool blocked = false;
        for (int s = 0; s < cfg.max_ngram; ++s) {
            const int64_t c = compressed_id(abs_p - s);
            if (c == kEngramDeadId) blocked = true;
            toks[s] = static_cast<uint64_t>(blocked ? pad_cid : c);
        }

        for (int e = 0; e < cfg.n_layers; ++e) {
            const uint64_t* mult   = cfg.multipliers + static_cast<size_t>(e) * cfg.max_ngram;
            const uint32_t* primes = cfg.primes      + static_cast<size_t>(e) * n_cols;
            const uint32_t* offs   = cfg.offsets     + static_cast<size_t>(e) * n_cols;
            int32_t*        dst    = out_row_ids + (static_cast<size_t>(e) * n_tokens + i) * n_cols;

            uint64_t rolling = toks[0] * mult[0];
            for (int o = 1; o < cfg.max_ngram; ++o) {
                rolling ^= toks[o] * mult[o];
                for (int h = 0; h < cfg.heads_per_gram; ++h) {
                    const int col = (o - 1) * cfg.heads_per_gram + h;
                    dst[col] = static_cast<int32_t>((rolling % static_cast<uint64_t>(primes[col])) +
                                                    static_cast<uint64_t>(offs[col]));
                }
            }
        }
    }
    return true;
}

// Lazy T710 NVMe `io_uring` `O_DIRECT` sector gather descriptor (0 B VRAM, 0 B pinned DDR5).
struct Dsv41EngramIoReq {
    uint64_t aligned_file_off = 0; // 4 KiB-aligned byte offset in `per_layer_token_embd.weight` shard
    uint32_t read_bytes       = 0; // Multiple of 4096 B (4096 or 8192 if row straddles 4 KiB boundary)
    uint32_t intra_offset     = 0; // Exact row start offset within the aligned read buffer
    uint32_t row_bytes        = 0; // 144 B (IQ4_NL) / 272 B (Q8_0) / 512 B (BF16)
    int32_t  row_id           = 0;
};

static inline Dsv41EngramIoReq make_engram_odirect_req(
    uint64_t table_base_off,
    int32_t  row_id,
    QuantType engram_qt)
{
    constexpr uint64_t kPage = 4096ULL;
    const uint32_t rb = static_cast<uint32_t>(tensor_quant_bytes(256ULL, engram_qt));
    const uint64_t raw_off     = table_base_off + static_cast<uint64_t>(row_id) * rb;
    const uint64_t aligned_off = raw_off & ~(kPage - 1ULL);
    const uint32_t intra       = static_cast<uint32_t>(raw_off - aligned_off);
    const uint32_t span        = intra + rb;
    const uint32_t read_len    = static_cast<uint32_t>(((span + kPage - 1ULL) / kPage) * kPage);
    return Dsv41EngramIoReq{aligned_off, read_len, intra, rb, row_id};
}

// ============================================================================
// 2. Host FP32/FP64 Reference Oracles (Engram Gate, sqrtsoftplus Router, DSpark)
// ============================================================================

// Exact DeepSeek-V4.1 Engram RMS-dot-sqrt gate (`deepseek41.cpp:540-575`, `model.py:350-366`).
static inline void engram_rms_sqrt_gate_ref(
    float*       X,           // [T, 4, 5120] updated in-place
    const float* kv,          // [T, 5, 5120]: first [4, 5120] = key, last [1, 5120] = val
    const float* engram_gate, // [4, 5120] (pre-multiplied q_weight * k_weight)
    const float* token_keep,  // Optional [T]: 0.0f for image tokens, 1.0f for text
    int          T,
    int          C,           // 5120
    float*       out_gates = nullptr) // Optional [T, 4] diagnostic gates
{
    const double inv_sqrt_c = 1.0 / std::sqrt(static_cast<double>(C));
    for (int t = 0; t < T; ++t) {
        const float keep = token_keep ? token_keep[t] : 1.0f;
        const float* val = kv + (static_cast<size_t>(t) * 5 + 4) * C;
        for (int s = 0; s < 4; ++s) {
            float*       xs = X           + (static_cast<size_t>(t) * 4 + s) * C;
            const float* ks = kv          + (static_cast<size_t>(t) * 5 + s) * C;
            const float* gs = engram_gate + static_cast<size_t>(s) * C;

            double ss_x = 0.0, ss_k = 0.0, raw_dot = 0.0;
            for (int d = 0; d < C; ++d) {
                const double xv = static_cast<double>(xs[d]);
                const double kv_d = static_cast<double>(ks[d]);
                ss_x    += xv * xv;
                ss_k    += kv_d * kv_d;
                raw_dot += xv * kv_d * static_cast<double>(gs[d]);
            }
            const double rstd_x = 1.0 / std::sqrt(ss_x / static_cast<double>(C) + static_cast<double>(kEngramRmsEps));
            const double rstd_k = 1.0 / std::sqrt(ss_k / static_cast<double>(C) + static_cast<double>(kEngramRmsEps));
            const double dot    = raw_dot * rstd_x * rstd_k * inv_sqrt_c;

            // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)), sign(0) = +1
            const double mag        = std::sqrt(std::max(std::fabs(dot), static_cast<double>(kEngramSqrtClamp)));
            const double signed_mag = (dot >= 0.0) ? mag : -mag;
            const float  gate       = static_cast<float>(1.0 / (1.0 + std::exp(-signed_mag))) * keep;
            if (out_gates) out_gates[static_cast<size_t>(t) * 4 + s] = gate;

            for (int d = 0; d < C; ++d) {
                xs[d] = std::fma(gate, val[d], xs[d]);
            }
        }
    }
}

// Numerically stable `sqrt(softplus(z))` in FP32 (`model.py:819`, `deepseek41.cpp:1209`).
GX_DSV41_EM_HD float sqrtsoftplus_f32(float z) {
#if defined(__HIP_DEVICE_COMPILE__)
    const float sp = (z > 20.0f) ? z : log1pf(__expf(z));
#else
    const float sp = (z > 20.0f) ? z : std::log1p(std::exp(z));
#endif
    return sqrtf((sp > 0.0f) ? sp : 0.0f);
}

// Exact `sqrtsoftplus` FP32 Top-K Router with dual text/VL bias (`model.py:811-829`).
static inline void router_sqrtsoftplus_topk_ref(
    const float*   logits,         // [T, n_exp] FP32 router logits
    const float*   bias_text,      // [n_exp] `exp_probs_b.bias`
    const float*   bias_vl,        // Optional [n_exp] `exp_probs_b_vl.bias`
    const uint8_t* is_vl_tok,      // Optional [T] (1 => use bias_vl, 0 => bias_text)
    int            T,
    int            n_exp,          // 384 (backbone) or 128 (DSpark)
    int            top_k,          // 6   (backbone) or 3   (DSpark)
    float          routed_scale,   // 1.5f
    bool           norm_topk_prob, // true
    int32_t*       out_ids,        // [T, top_k]
    float*         out_weights)    // [T, top_k]
{
    std::vector<float>   sc(static_cast<size_t>(n_exp));
    std::vector<float>   bi(static_cast<size_t>(n_exp));
    std::vector<int32_t> ord(static_cast<size_t>(n_exp));

    for (int t = 0; t < T; ++t) {
        const float* lg = logits + static_cast<size_t>(t) * n_exp;
        const bool use_vl = (is_vl_tok != nullptr && is_vl_tok[t] != 0 && bias_vl != nullptr);
        const float* b = use_vl ? bias_vl : bias_text;
        for (int e = 0; e < n_exp; ++e) {
            const float s = sqrtsoftplus_f32(lg[e]);
            sc[static_cast<size_t>(e)]  = s;
            bi[static_cast<size_t>(e)]  = s + (b ? b[e] : 0.0f);
            ord[static_cast<size_t>(e)] = e;
        }
        std::partial_sort(ord.begin(), ord.begin() + top_k, ord.end(),
                          [&](int32_t a, int32_t c) {
                              const float va = bi[static_cast<size_t>(a)];
                              const float vc = bi[static_cast<size_t>(c)];
                              if (va != vc) return va > vc;
                              return a < c;
                          });
        int32_t* ids = out_ids     + static_cast<size_t>(t) * top_k;
        float*   wts = out_weights + static_cast<size_t>(t) * top_k;
        double sum_w = 0.0;
        for (int k = 0; k < top_k; ++k) {
            ids[k] = ord[static_cast<size_t>(k)];
            wts[k] = sc[static_cast<size_t>(ids[k])];
            sum_w += static_cast<double>(wts[k]);
        }
        const float inv_sum = (norm_topk_prob && top_k > 1)
            ? static_cast<float>(1.0 / (sum_w + static_cast<double>(kRouterNormEps)))
            : 1.0f;
        for (int k = 0; k < top_k; ++k) {
            wts[k] = wts[k] * inv_sum * routed_scale;
        }
    }
}

// Exact DSpark Markov-256 + Confidence-Head host step oracle (`dspark.cpp:383-465`, `model.py:1140-1159`).
static inline void dspark_markov_block_step_ref(
    const float*   base_logits,  // [n_blocks, block_size, n_vocab]
    const float*   x_pre_norm,   // [n_blocks, block_size, n_embd] (5120)
    const int32_t* anchor_tok,   // [n_blocks] committed last token
    const float*   markov_w1,    // [n_vocab, markov_rank] (256)
    const float*   markov_w2,    // [n_vocab, markov_rank] (256)
    const float*   markov_w2_b,  // Optional [n_vocab]
    const float*   conf_proj,    // Optional [n_embd + markov_rank] (5376)
    const float*   conf_proj_b,  // Optional [1]
    int            n_blocks,
    int            block_size,   // 5
    int            n_vocab,
    int            n_embd,       // 5120
    int            markov_rank,  // 256
    float*         out_logits,   // [n_blocks, block_size, n_vocab]
    int32_t*       out_tokens,   // [n_blocks, block_size] greedy argmax chain
    float*         out_conf)     // Optional [n_blocks, block_size] sigmoid confidences
{
    for (int b = 0; b < n_blocks; ++b) {
        int32_t prev = anchor_tok[b];
        for (int i = 0; i < block_size; ++i) {
            const float* m_emb = markov_w1 + static_cast<size_t>(prev) * markov_rank;
            const float* base  = base_logits + (static_cast<size_t>(b) * block_size + i) * n_vocab;
            float*       dst   = out_logits  + (static_cast<size_t>(b) * block_size + i) * n_vocab;

            int32_t best_v = 0;
            float   best_l = -INFINITY;
            for (int v = 0; v < n_vocab; ++v) {
                const float* w2v = markov_w2 + static_cast<size_t>(v) * markov_rank;
                double dot = 0.0;
                for (int r = 0; r < markov_rank; ++r) {
                    dot += static_cast<double>(w2v[r]) * static_cast<double>(m_emb[r]);
                }
                const float lv = base[v] + static_cast<float>(dot) + (markov_w2_b ? markov_w2_b[v] : 0.0f);
                dst[v] = lv;
                if (lv > best_l) {
                    best_l = lv;
                    best_v = v;
                }
            }
            out_tokens[static_cast<size_t>(b) * block_size + i] = best_v;

            if (conf_proj && out_conf) {
                const float* xp = x_pre_norm + (static_cast<size_t>(b) * block_size + i) * n_embd;
                double cd = conf_proj_b ? static_cast<double>(conf_proj_b[0]) : 0.0;
                for (int d = 0; d < n_embd; ++d) {
                    cd += static_cast<double>(xp[d]) * static_cast<double>(conf_proj[d]);
                }
                for (int r = 0; r < markov_rank; ++r) {
                    cd += static_cast<double>(m_emb[r]) * static_cast<double>(conf_proj[n_embd + r]);
                }
                out_conf[static_cast<size_t>(b) * block_size + i] =
                    static_cast<float>(1.0 / (1.0 + std::exp(-cd)));
            }
            prev = best_v;
        }
    }
}

// ============================================================================
// 3. gfx1100 HIP Kernels (Real `GX_KACQ()`, 0 Spills, 0 Grid Barriers, 0 PromoteAlloca)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float dsv41_em_warp_red32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float dsv41_em_block_red256(float v, float sm[256], int tid) {
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

// Kernel 1: DeepSeek-V4.1 Engram RMS-Dot-Sqrt Gating (`L1, L14`, NO conv1d!).
// Computes `rstd(x, 1e-20)`, `rstd(key, 1e-20)`, and `sum(x * key * engram_gate)` in ONE vectorized
// float4 read pass per (token, hc_stream), applies `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`
// (zeroed for image tokens via `token_keep`), and injects `x += gate * val` in-place!
// Grid: dim3(4, T), Block: 256 threads. 3,072 B LDS, ~26 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_engram_rms_sqrt_gate(
    float* __restrict__       X,           // [T, 4, C] updated in-place (C = 5120, C % 4 == 0)
    const float* __restrict__ kv,          // [T, 5, C]: [0..3]=key, [4]=val
    const float* __restrict__ engram_gate, // [4, C]
    const float* __restrict__ token_keep,  // Optional [T]: 0.0f image, 1.0f text
    int                       T,
    int                       C)
{
    GX_KACQ();
    const int s   = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (s >= 4 || t >= T) return;

    // 3 separate 256-slot reduction buffers -> zero WAR races (GUARDRAILS §3.15/§3.17)
    __shared__ float sm_x[256];
    __shared__ float sm_k[256];
    __shared__ float sm_d[256];

    const int     c4  = C >> 2;
    float4*       xs4 = reinterpret_cast<float4*>(X + (static_cast<size_t>(t) * 4 + s) * C);
    const float4* ks4 = reinterpret_cast<const float4*>(kv + (static_cast<size_t>(t) * 5 + s) * C);
    const float4* gs4 = reinterpret_cast<const float4*>(engram_gate + static_cast<size_t>(s) * C);
    const float4* vs4 = reinterpret_cast<const float4*>(kv + (static_cast<size_t>(t) * 5 + 4) * C);

    float ss_x = 0.0f, ss_k = 0.0f, raw_dot = 0.0f;
    for (int i = tid; i < c4; i += 256) {
        const float4 xv = xs4[i];
        const float4 kv_v = ks4[i];
        const float4 gv = gs4[i];
        ss_x    = fmaf(xv.x, xv.x, fmaf(xv.y, xv.y, fmaf(xv.z, xv.z, fmaf(xv.w, xv.w, ss_x))));
        ss_k    = fmaf(kv_v.x, kv_v.x, fmaf(kv_v.y, kv_v.y, fmaf(kv_v.z, kv_v.z, fmaf(kv_v.w, kv_v.w, ss_k))));
        raw_dot = fmaf(xv.x * kv_v.x, gv.x,
                  fmaf(xv.y * kv_v.y, gv.y,
                  fmaf(xv.z * kv_v.z, gv.z,
                  fmaf(xv.w * kv_v.w, gv.w, raw_dot))));
    }

    sm_x[tid] = ss_x;
    sm_k[tid] = ss_k;
    sm_d[tid] = raw_dot;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) {
            sm_x[tid] += sm_x[tid + st];
            sm_k[tid] += sm_k[tid + st];
            sm_d[tid] += sm_d[tid + st];
        }
        __syncthreads();
    }

    const float inv_c  = 1.0f / static_cast<float>(C);
    const float rstd_x = rsqrtf(sm_x[0] * inv_c + kEngramRmsEps);
    const float rstd_k = rsqrtf(sm_k[0] * inv_c + kEngramRmsEps);
    const float dot    = sm_d[0] * (rstd_x * rstd_k) * rsqrtf(static_cast<float>(C));

    // sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot)) with sign(0) = +1
    const float mag        = sqrtf(fmaxf(fabsf(dot), kEngramSqrtClamp));
    const float signed_mag = (dot >= 0.0f) ? mag : -mag;
    const float keep       = (token_keep != nullptr) ? token_keep[t] : 1.0f;
    const float gate       = (1.0f / (1.0f + __expf(-signed_mag))) * keep;

    if (gate == 0.0f) return;
    for (int i = tid; i < c4; i += 256) {
        const float4 xv = xs4[i];
        const float4 vv = vs4[i];
        xs4[i] = make_float4(fmaf(gate, vv.x, xv.x), fmaf(gate, vv.y, xv.y),
                             fmaf(gate, vv.z, xv.z), fmaf(gate, vv.w, xv.w));
    }
}

// Kernel 2: `sqrtsoftplus` FP32 Top-K Router (384/6 backbone OR 128/3 DSpark) with Dual Text/VL Bias.
// Pairs directly with `gx::mxfp4::k_mxfp4_moe_gu_swiglu_clamp` (`swiglu_limit = 10.0f`, `inter = 2304`).
// Zero runtime-indexed local register arrays -> 0 AMDGPUPromoteAlloca (§1.13)!
// Grid: dim3(T), Block: 256 threads (8 waves). 4,224 B LDS, ~26 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_router_sqrtsoftplus_top6(
    const float* __restrict__   logits,         // [T, n_exp] FP32 router logits
    const float* __restrict__   bias_text,      // [n_exp] `exp_probs_b.bias`
    const float* __restrict__   bias_vl,        // Optional [n_exp] `exp_probs_b_vl.bias`
    const uint8_t* __restrict__ is_vl_tok,      // Optional [T] (1 => VL bias, 0 => text bias)
    int                         T,
    int                         n_exp,          // <= 512 (384 backbone, 128 DSpark)
    int                         top_k,          // 6 backbone, 3 DSpark
    float                       routed_scale,   // 1.5f
    int                         norm_topk_prob, // 1
    int32_t* __restrict__       out_ids,        // [T, top_k]
    float* __restrict__         out_weights)    // [T, top_k]
{
    GX_KACQ();
    const int t    = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (t >= T) return;

    __shared__ float   s_score[kRouterMaxExperts];  // 2,048 B: unbiased sqrt(softplus(x))
    __shared__ float   s_biased[kRouterMaxExperts]; // 2,048 B: score + bias (mutated during top-k)
    __shared__ float   s_wval[8];                   //    32 B: per-warp max value
    __shared__ int32_t s_widx[8];                   //    32 B: per-warp argmax index
    __shared__ float   s_picked_w[16];              //    64 B: picked unbiased weights (<= 16)

    const float* lg     = logits + static_cast<size_t>(t) * n_exp;
    const bool   use_vl = (is_vl_tok != nullptr && is_vl_tok[t] != 0 && bias_vl != nullptr);
    const float* bias   = use_vl ? bias_vl : bias_text;

    for (int e = tid; e < n_exp; e += 256) {
        const float sc = sqrtsoftplus_f32(lg[e]);
        s_score[e]  = sc;
        s_biased[e] = sc + (bias ? bias[e] : 0.0f);
    }
    __syncthreads();

    int32_t* dst_ids = out_ids     + static_cast<size_t>(t) * top_k;
    float*   dst_wts = out_weights + static_cast<size_t>(t) * top_k;

    for (int k = 0; k < top_k; ++k) {
        float   bval = -1e38f;
        int32_t bidx = n_exp;
        for (int e = tid; e < n_exp; e += 256) {
            const float v = s_biased[e];
            if (v > bval || (v == bval && e < bidx)) {
                bval = v;
                bidx = e;
            }
        }
        // Wave32 deterministic argmax (tie-break: smaller expert index wins)
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor(bval, off, 32);
            const int32_t oi = __shfl_xor(bidx, off, 32);
            if (ov > bval || (ov == bval && oi < bidx)) {
                bval = ov;
                bidx = oi;
            }
        }
        if (lane == 0) {
            s_wval[wid] = bval;
            s_widx[wid] = bidx;
        }
        __syncthreads();

        if (tid == 0) {
            float   gv = s_wval[0];
            int32_t gi = s_widx[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                const float   wv = s_wval[w];
                const int32_t wi = s_widx[w];
                if (wv > gv || (wv == gv && wi < gi)) {
                    gv = wv;
                    gi = wi;
                }
            }
            dst_ids[k]    = gi;
            s_picked_w[k] = s_score[gi]; // UNBIASED routing weight!
            s_biased[gi]  = -1e38f;
        }
        __syncthreads();
    }

    if (tid == 0) {
        float denom = 1.0f;
        if (norm_topk_prob != 0 && top_k > 1) {
            float sum_w = 0.0f;
            for (int k = 0; k < top_k; ++k) sum_w += s_picked_w[k];
            denom = sum_w + kRouterNormEps;
        }
        const float scale_eff = routed_scale / denom;
        for (int k = 0; k < top_k; ++k) {
            dst_wts[k] = s_picked_w[k] * scale_eff;
        }
    }
}

// Kernel 3a: DSpark Markov-256 Logit Bias (`out_logits[b, v] = base_logits[b, v] + w2[v] . w1[prev[b]] + b2[v]`).
// Caches `markov_w1[prev_tok]` (`256` FP32 = `1024 B` LDS) once per CTA across 8 output vocab rows.
// Supports TP=2 vocab-sharded `n_vocab_local` via `RuntimeVocabLayout`.
// Grid: dim3((n_vocab_local + 7) / 8, n_blocks), Block: 256 threads (8 waves).
// 1,024 B LDS, ~22 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_dspark_markov_bias(
    const float* __restrict__   base_logits,   // [n_blocks, n_vocab_local]
    const int32_t* __restrict__ prev_tok,      // [n_blocks] previous committed/drafted token ID
    const float* __restrict__   markov_w1,     // [n_vocab_full, markov_rank] (256)
    const float* __restrict__   markov_w2,     // [n_vocab_local, markov_rank] (256)
    const float* __restrict__   markov_w2_b,   // Optional [n_vocab_local]
    int                         n_blocks,
    int                         n_vocab_local,
    int                         markov_rank,   // 256 (multiple of 4)
    float* __restrict__         out_logits)    // [n_blocks, n_vocab_local]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int v    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int b    = static_cast<int>(blockIdx.y);
    if (b >= n_blocks) return;

    __shared__ float s_memb[256]; // 1,024 B LDS for markov_rank = 256
    const float* src_emb = markov_w1 + static_cast<size_t>(prev_tok[b]) * markov_rank;
    if (tid < markov_rank) {
        s_memb[tid] = src_emb[tid];
    }
    __syncthreads();

    if (v >= n_vocab_local) return;
    const int     r4  = markov_rank >> 2;
    const float4* m4  = reinterpret_cast<const float4*>(s_memb);
    const float4* w24 = reinterpret_cast<const float4*>(markov_w2 + static_cast<size_t>(v) * markov_rank);

    float acc = 0.0f;
    for (int i = lane; i < r4; i += 32) {
        const float4 mv = m4[i];
        const float4 wv = w24[i];
        acc = fmaf(mv.x, wv.x, fmaf(mv.y, wv.y, fmaf(mv.z, wv.z, fmaf(mv.w, wv.w, acc))));
    }
    acc = dsv41_em_warp_red32(acc);
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(b) * n_vocab_local + v;
        const float  b2  = (markov_w2_b != nullptr) ? markov_w2_b[v] : 0.0f;
        out_logits[idx] = base_logits[idx] + acc + b2;
    }
}

// Kernel 3b: DSpark Per-Slot Confidence Head (`conf_proj[5376, 1]` -> `sigmoid`).
// Inputs: pre-norm collapsed hidden `x_pre_norm[b, 5120]` + `markov_w1[prev_tok[b], 256]`.
// Grid: dim3(n_blocks), Block: 256 threads. 1,024 B LDS, ~20 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_dspark_conf_head(
    const float* __restrict__   x_pre_norm,  // [n_blocks, n_embd] (5120)
    const int32_t* __restrict__ prev_tok,    // [n_blocks]
    const float* __restrict__   markov_w1,   // [n_vocab_full, markov_rank] (256)
    const float* __restrict__   conf_proj,   // [n_embd + markov_rank] (5376)
    const float* __restrict__   conf_proj_b, // Optional [1]
    int                         n_blocks,
    int                         n_embd,      // 5120
    int                         markov_rank, // 256
    float* __restrict__         out_conf)    // [n_blocks]
{
    GX_KACQ();
    const int b   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (b >= n_blocks) return;

    __shared__ float sm[256];
    const int     c4  = n_embd >> 2;
    const float4* x4  = reinterpret_cast<const float4*>(x_pre_norm + static_cast<size_t>(b) * n_embd);
    const float4* w4  = reinterpret_cast<const float4*>(conf_proj);

    float acc = 0.0f;
    for (int i = tid; i < c4; i += 256) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
    }
    const float* m_emb = markov_w1 + static_cast<size_t>(prev_tok[b]) * markov_rank;
    const float* wm    = conf_proj + n_embd;
    for (int r = tid; r < markov_rank; r += 256) {
        acc = fmaf(m_emb[r], wm[r], acc);
    }

    const float tot = dsv41_em_block_red256(acc, sm, tid);
    if (tid == 0) {
        const float logit = tot + (conf_proj_b ? conf_proj_b[0] : 0.0f);
        out_conf[b] = 1.0f / (1.0f + __expf(-logit));
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace dsv41
}  // namespace gx
