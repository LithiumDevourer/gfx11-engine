// swa_indexcache_attn.cuh — Ring-Buffer SWA KV, Learnable Attn Sinks, Variable Head Counts,
// Cross-Layer IndexCache, & `kpool=4` Learned Gated Key Compressor.
//
// Shared across all Phase 7 frontier families (100% upstream-verified):
//   - Hy4.1-Flash        : 30 SWA-512 MLA layers with 64 Q heads + attn_sinks[64] (ring_cap=1024)
//                          + 12 Sparse MLA layers with 32 Q heads + attn_sinks[32]
//                          + `kpool=4` learned gated key compressor (`16x128`, packed `(iv,ig)` 256-dim,
//                            `ape[128,4]`, `comp_norm` RMSNorm, trailing 64-dim RoPE at pool first pos,
//                            selects `511` history pools + `1` active tail pool = `2048` tokens!)
//   - GLM-5.3-Flash      : 11 NoPE MLA layers with 64 Q heads + `kpool=4` learned gated key compressor
//                          (`32x128`, packed `(iv,ig)` 256-dim, `ape[128,4]`, NoPE `n_rot=0`, `512` pools + tail)
//   - DeepSeek-V4.1-Flash: 40 SWA-128 layers with 64 Q heads + attn_sinks[64] (ring_cap=256,
//                          SWA Bounded Replay persists 0 B of SWA to SSD) + CSA2 IndexCache sharing
//   - NemoChonk-Nano-95B : 8 NoPE DSA MQA layers (16 Q / 1 KV, D=256) via IndexCache
//
// gfx1100 GUARDRAILS.md compliance:
//   - Separate __shared__ float w[8], w_sum[8] and seeded `tmax = w[0]` (§3.17 WAR race prevention!).
//   - Zero cooperative grid barriers (§1.3).
//   - Zero runtime-indexed local register arrays (§1.13 AMDGPUPromoteAlloca prevention).
//   - Max LDS <= 8,192 B (<< 55,296 B ceiling), 0 spills, 0 priv across ALL kernels.
//   - Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` (C13).
//
// Namespace note: canonical namespace `gx::swa_ic` preserved for `shared/dfly2/*` and existing
// callers, aliased as `gx::swa_idx` (`namespace swa_idx = swa_ic;`)!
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
namespace swa_ic {

static constexpr int kMaxBatchT      = 16;
static constexpr int kMaxIdxTopK     = 2056; // >= 2051 (Qwen4) and 2048 (Hy4.1 / GLM-5.3 / DS-V4.1)
static constexpr int kMaxIdxSlots    = 32;   // Up to 32 distinct IndexCache owner slots
static constexpr int kKPoolStride    = 4;    // Hy4.1-Flash & GLM-5.3-Flash learned gated pool stride
static constexpr int kKPoolIdxDim    = 128;  // Indexer key head dim (Hy4.1 16x128, GLM-5.3 32x128)
static constexpr int kKPoolPackedDim = 256;  // Packed (iv[128], ig[128]) per token in indexer cache

// Per-layer attention geometry descriptor supporting variable Q head counts across layers
// (e.g. Hy4.1-Flash: 64 Q heads on 30 SWA MLA layers vs 32 Q heads on 12 Sparse MLA layers).
struct LayerAttnGeom {
    int  n_q_heads  = 32;    // 64 on Hy4.1 SWA / GLM-5.3 / DS-V4.1; 32 on Hy4.1 Sparse; 16 on NemoChonk
    int  kv_heads   = 1;     // 1 for MLA / MQA
    int  k_dim      = 576;   // 576 (Hy4.1), 512 (GLM-5.3 / DS-V4.1), 256 (NemoChonk)
    int  v_dim      = 512;   // 512 (Hy4.1 / GLM-5.3 / DS-V4.1), 256 (NemoChonk)
    bool is_swa     = false;
    bool has_sinks  = false; // true on Hy4.1-Flash & DeepSeek-V4.1-Flash
};

// ============================================================================
// 1. Bounded Fixed-VRAM Ring-Buffer SWA KV Layout
// ============================================================================
struct SwaRingKvDesc {
    int   n_swa_layers;     // Number of SWA layers (30 Hy4.1, 40 DS-V4.1)
    int   window;           // Causal sliding window size W (512 Hy4.1, 128 DS-V4.1)
    int   ring_cap;         // Power-of-2 capacity >= window + kMaxBatchT (1024 or 256)
    int   ring_mask;        // ring_cap - 1 (single-cycle wrap)
    int   kv_heads;         // 1 for MLA compressed latent, or kLocKvHeads for GQA SWA
    int   k_dim;            // Key dim per cell (e.g. 576 MLA [512+64] or 128/256 GQA)
    int   v_dim;            // Value dim per cell (0 if unified MLA latent where V is first v_dim of k_ring)
    // Backing device pointers:
    //   k_ring: [n_swa_layers][kv_heads][ring_cap][k_dim]
    //   v_ring: [n_swa_layers][kv_heads][ring_cap][v_dim] (nullptr if unified MLA latent)
    float* k_ring;
    float* v_ring;
};

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_SWA_HD     __host__ __device__ __forceinline__
#  define GX_SWA_METHOD __host__ __device__ __forceinline__
#else
#  define GX_SWA_HD     static inline
#  define GX_SWA_METHOD inline
#endif

GX_SWA_HD int swa_ring_slot(int abs_pos, int ring_mask) {
    return abs_pos & ring_mask;
}

// Compute exact causal SWA range [lo, hi] (inclusive) for query at `q_pos`.
GX_SWA_HD void swa_window_bounds(int q_pos, int window, int& lo, int& hi) {
    hi = q_pos;
    lo = q_pos - window + 1;
    if (lo < 0) lo = 0;
}

// SWA Bounded Replay planner (DeepSeek-V4.1-Flash & Hy4.1-Flash SessionStore restore).
struct SwaBoundedReplayPlan {
    int replay_start_pos = 0;
    int replay_len       = 0;
};

static inline SwaBoundedReplayPlan plan_swa_bounded_replay(int committed_len, int window) {
    SwaBoundedReplayPlan p{};
    if (committed_len <= 0 || window <= 0) return p;
    p.replay_start_pos = std::max(0, committed_len - window);
    p.replay_len       = committed_len - p.replay_start_pos;
    return p;
}

// ============================================================================
// 2. Cross-Layer IndexPool / IndexCache Descriptor Sharing
// ============================================================================
struct IndexCacheEntry {
    int32_t  nsel;                  // Number of selected entries (0 => dense full causal up to q_pos)
    int32_t  q_pos;                 // Query position at which indices were selected
    int32_t  pool_stride;           // 1 = token-level, 4 = kpool=4 (Hy4.1/GLM-5.3), 8 = cand blocks
    uint32_t step_stamp;            // Monotonic step ID for freshness assertion
    int32_t  owner_layer;           // Backbone layer that produced this entry
    int32_t  pad_[3];
    int32_t  sel_ids[kMaxIdxTopK];  // Ascending selected token or pool-block indices
};

struct IndexCacheTable {
    int              n_slots = 0;       // <= kMaxIdxSlots
    int              max_T   = kMaxBatchT;
    IndexCacheEntry* entries = nullptr; // [n_slots * max_T] device or host buffer

    GX_SWA_METHOD IndexCacheEntry& at(int slot, int t) const {
        return entries[(size_t)slot * (size_t)max_T + (size_t)t];
    }
};

// Expand IndexPool block IDs -> concrete ascending token positions [0..max_out-1] (host oracle / debug)
static inline int expand_index_pool_tokens(
    const IndexCacheEntry& e,
    int32_t* out_toks,
    int max_out)
{
    const int n_kv = e.q_pos + 1;
    if (e.nsel <= 0) {
        const int cnt = std::min(n_kv, max_out);
        for (int i = 0; i < cnt; ++i) out_toks[i] = i;
        return cnt;
    }
    const int ps = (e.pool_stride > 1) ? e.pool_stride : 1;
    int out_n = 0;
    for (int i = 0; i < e.nsel && out_n < max_out; ++i) {
        const int base = e.sel_ids[i] * ps;
        for (int o = 0; o < ps && out_n < max_out; ++o) {
            const int pos = base + o;
            if (pos < n_kv) out_toks[out_n++] = pos;
        }
    }
    return out_n;
}

// ============================================================================
// 3. `kpool=4` Learned Gated Key Compressor Cache Descriptor (Hy4.1 & GLM-5.3)
// ============================================================================
// Stores per-token packed `(iv[idx_dim], ig[idx_dim])` = `256` dims/tok and completed
// compressed 4-token pool keys `pooled_k[max_pools][idx_dim]`.
// Matches `llamacpp_hy-v4-flash.cpp:786-862` and `glm5-next.cpp:934-1025`.
struct KPoolKeyCacheDesc {
    int    max_pos;        // Maximum sequence tokens in indexer cache
    int    max_pools;      // max_pos / 4
    int    idx_dim;        // 128
    int    pool_stride;    // 4
    float* packed_iv_ig;   // [max_pos][2 * idx_dim]: [0..idx_dim-1]=iv, [idx_dim..2*idx_dim-1]=ig
    float* pooled_k;       // [max_pools][idx_dim]: compressed pool keys
};

// ============================================================================
// 4. Host FP32 Reference Oracles (SWA + Sinks, IndexCache + Sinks, `kpool=4`)
// ============================================================================
static inline void swa_ring_append_ref(
    const SwaRingKvDesc& D,
    int swa_slot,
    int base_pos,
    int T,
    const float* k_new,     // [T][kv_heads][k_dim]
    const float* v_new)     // Optional [T][kv_heads][v_dim]
{
    for (int t = 0; t < T; ++t) {
        const int rslot = swa_ring_slot(base_pos + t, D.ring_mask);
        for (int h = 0; h < D.kv_heads; ++h) {
            const size_t src_k = ((size_t)t * D.kv_heads + h) * D.k_dim;
            const size_t dst_k = (((size_t)swa_slot * D.kv_heads + h) * D.ring_cap + rslot) * D.k_dim;
            std::memcpy(D.k_ring + dst_k, k_new + src_k, (size_t)D.k_dim * sizeof(float));
            if (D.v_ring && v_new && D.v_dim > 0) {
                const size_t src_v = ((size_t)t * D.kv_heads + h) * D.v_dim;
                const size_t dst_v = (((size_t)swa_slot * D.kv_heads + h) * D.ring_cap + rslot) * D.v_dim;
                std::memcpy(D.v_ring + dst_v, v_new + src_v, (size_t)D.v_dim * sizeof(float));
            }
        }
    }
}

// Exact FP32 SWA causal ring-buffer attention with optional learnable per-head `attn_sinks[n_q_heads]`.
// Works for both split K/V and unified MLA (`v_ring == nullptr`, V = first `out_v_dim` dims of `k_ring`,
// with `v_stride = k_dim` when `v_ring == nullptr`!).
// Learnable sink math (`ggml-cuda/fattn-vec.cuh:335-358`):
//   m = max(max_i s_i, sink_h), l = exp(sink_h - m) + sum_i exp(s_i - m), sink contributes 0 to V.
static inline void swa_ring_attn_ref(
    const SwaRingKvDesc& D,
    int swa_slot,
    int n_q_heads,
    int base_pos,
    int T,
    float scale,
    const float* q,                     // [T][n_q_heads][k_dim]
    float* out,                         // [T][n_q_heads][out_v_dim]
    const float* attn_sinks = nullptr)  // Optional [n_q_heads] learnable per-head sink logits
{
    const bool has_split_v = (D.v_ring != nullptr && D.v_dim > 0);
    const int out_v_dim    = (D.v_dim > 0) ? D.v_dim : D.k_dim;
    const int v_stride     = has_split_v ? D.v_dim : D.k_dim;
    const int gqa          = n_q_heads / D.kv_heads;
    std::vector<float> scores((size_t)D.window);

    for (int t = 0; t < T; ++t) {
        int lo = 0, hi = 0;
        swa_window_bounds(base_pos + t, D.window, lo, hi);
        const int len = hi - lo + 1;

        for (int qh = 0; qh < n_q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* qv = q + ((size_t)t * n_q_heads + qh) * D.k_dim;
            const float* kb = D.k_ring + ((size_t)swa_slot * D.kv_heads + kvh) * D.ring_cap * D.k_dim;
            const float* vb = has_split_v
                                ? (D.v_ring + ((size_t)swa_slot * D.kv_heads + kvh) * D.ring_cap * D.v_dim)
                                : kb;

            float mx = attn_sinks ? attn_sinks[qh] : -1e30f;
            for (int i = 0; i < len; ++i) {
                const int rs = swa_ring_slot(lo + i, D.ring_mask);
                const float* kr = kb + (size_t)rs * D.k_dim;
                double dot = 0.0;
                for (int d = 0; d < D.k_dim; ++d) dot += (double)qv[d] * (double)kr[d];
                const float s = (float)dot * scale;
                scores[(size_t)i] = s;
                if (s > mx) mx = s;
            }
            double sum = attn_sinks ? (double)std::exp(attn_sinks[qh] - mx) : 0.0;
            for (int i = 0; i < len; ++i) {
                const float p = std::exp(scores[(size_t)i] - mx);
                scores[(size_t)i] = p;
                sum += (double)p;
            }
            const float inv = (float)(1.0 / sum);
            float* ov = out + ((size_t)t * n_q_heads + qh) * out_v_dim;
            for (int d = 0; d < out_v_dim; ++d) ov[d] = 0.0f;
            for (int i = 0; i < len; ++i) {
                const float w = scores[(size_t)i] * inv;
                const int rs = swa_ring_slot(lo + i, D.ring_mask);
                const float* vr = vb + (size_t)rs * v_stride;
                for (int d = 0; d < out_v_dim; ++d) ov[d] = std::fma(w, vr[d], ov[d]);
            }
        }
    }
}

// Reference IndexPool / IndexCache owner selector (generic ReLU multi-head indexer).
static inline void index_cache_publish_ref(
    const float* idx_q,        // [T][idx_heads][idx_dim]
    const float* idx_k_pool,   // [n_blocks][idx_dim] pooled keys (block stride P)
    int T, int idx_heads, int idx_dim,
    int base_pos, int pool_stride, int top_k,
    int owner_layer, int cache_slot, uint32_t step_stamp,
    IndexCacheTable& cache)
{
    const int ps = (pool_stride > 1) ? pool_stride : 1;
    for (int t = 0; t < T; ++t) {
        const int q_pos = base_pos + t;
        const int n_blocks = (q_pos + ps) / ps;
        IndexCacheEntry& ent = cache.at(cache_slot, t);
        ent.q_pos       = q_pos;
        ent.pool_stride = ps;
        ent.step_stamp  = step_stamp;
        ent.owner_layer = owner_layer;

        const int max_blocks = (top_k + ps - 1) / ps;
        if (n_blocks <= max_blocks) {
            ent.nsel = 0;
            continue;
        }
        std::vector<float> bscore((size_t)n_blocks, 0.0f);
        std::vector<int32_t> order((size_t)n_blocks);
        for (int b = 0; b < n_blocks; ++b) {
            const float* kb = idx_k_pool + (size_t)b * idx_dim;
            double acc = 0.0;
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = idx_q + ((size_t)t * idx_heads + h) * idx_dim;
                double d = 0.0;
                for (int i = 0; i < idx_dim; ++i) d += (double)qh[i] * (double)kb[i];
                if (d > 0.0) acc += d;
            }
            bscore[(size_t)b] = (float)acc;
            order[(size_t)b]  = b;
        }
        std::partial_sort(order.begin(), order.begin() + max_blocks, order.end(),
                          [&](int32_t a, int32_t b) {
                              if (bscore[(size_t)a] != bscore[(size_t)b])
                                  return bscore[(size_t)a] > bscore[(size_t)b];
                              return a < b;
                          });
        std::sort(order.begin(), order.begin() + max_blocks);
        ent.nsel = max_blocks;
        for (int i = 0; i < max_blocks; ++i) ent.sel_ids[i] = order[(size_t)i];
    }
}

// Reference Sparse Attention consumer reading a shared IndexCacheEntry with optional `attn_sinks`.
static inline void index_cache_sparse_attn_ref(
    const IndexCacheEntry& ent,
    const float* q,                     // [n_q_heads][k_dim]
    const float* k_global,              // [kv_heads][max_pos][k_dim]
    const float* v_global,              // Optional [kv_heads][max_pos][v_dim] (nullptr => unified MLA)
    int n_q_heads, int kv_heads, int max_pos, int k_dim, int v_dim,
    float scale,
    float* out,                         // [n_q_heads][out_v_dim]
    const float* attn_sinks = nullptr)  // Optional [n_q_heads] learnable per-head sink logits
{
    const bool has_split_v = (v_global != nullptr && v_dim > 0);
    const int out_v_dim    = (v_dim > 0) ? v_dim : k_dim;
    const int v_stride     = has_split_v ? v_dim : k_dim;
    const int gqa          = n_q_heads / kv_heads;
    std::vector<int32_t> toks((size_t)(ent.q_pos + 1));
    const int n_tok = expand_index_pool_tokens(ent, toks.data(), (int)toks.size());
    std::vector<float> scores((size_t)n_tok);

    for (int qh = 0; qh < n_q_heads; ++qh) {
        const int kvh = qh / gqa;
        const float* qv = q + (size_t)qh * k_dim;
        const float* kb = k_global + (size_t)kvh * max_pos * k_dim;
        const float* vb = has_split_v ? (v_global + (size_t)kvh * max_pos * v_dim) : kb;

        float mx = attn_sinks ? attn_sinks[qh] : -1e30f;
        for (int i = 0; i < n_tok; ++i) {
            const float* kr = kb + (size_t)toks[(size_t)i] * k_dim;
            double dot = 0.0;
            for (int d = 0; d < k_dim; ++d) dot += (double)qv[d] * (double)kr[d];
            const float s = (float)dot * scale;
            scores[(size_t)i] = s;
            if (s > mx) mx = s;
        }
        double sum = attn_sinks ? (double)std::exp(attn_sinks[qh] - mx) : 0.0;
        for (int i = 0; i < n_tok; ++i) {
            const float p = std::exp(scores[(size_t)i] - mx);
            scores[(size_t)i] = p;
            sum += (double)p;
        }
        const float inv = (float)(1.0 / sum);
        float* ov = out + (size_t)qh * out_v_dim;
        for (int d = 0; d < out_v_dim; ++d) ov[d] = 0.0f;
        for (int i = 0; i < n_tok; ++i) {
            const float w = scores[(size_t)i] * inv;
            const float* vr = vb + (size_t)toks[(size_t)i] * v_stride;
            for (int d = 0; d < out_v_dim; ++d) ov[d] = std::fma(w, vr[d], ov[d]);
        }
    }
}

// ============================================================================
// 5. `kpool=4` Learned Gated Key Compressor Host Reference Oracles
// ============================================================================

// Append packed `(iv[idx_dim], ig[idx_dim])` = `256` floats/tok into `KPoolKeyCacheDesc`.
static inline void kpool4_append_pack_ref(
    const KPoolKeyCacheDesc& K,
    int base_pos,
    int T,
    const float* iv,     // [T][idx_dim]
    const float* ig)     // [T][idx_dim]
{
    const int D = K.idx_dim;
    for (int t = 0; t < T; ++t) {
        float* dst = K.packed_iv_ig + (size_t)(base_pos + t) * (2 * D);
        std::memcpy(dst,     iv + (size_t)t * D, (size_t)D * sizeof(float));
        std::memcpy(dst + D, ig + (size_t)t * D, (size_t)D * sizeof(float));
    }
}

// Compress completed 4-token pools `[pool_start .. pool_start + n_pools - 1]`:
//   1. Gather 4 members' `(iv, ig)` from `K.packed_iv_ig[(p*4 + m) * 256]`.
//   2. Per-channel softmax over `m = 0..3`: `prob[m, d] = softmax_m(ig[m, d] + ape[m * idx_dim + d])`.
//   3. Weighted value sum: `pooled[d] = sum_{m=0..3} prob[m, d] * iv[m, d]`.
//   4. Optional `RMSNorm(comp_norm_w, rms_eps)` (Hy4.1-Flash `rms_eps = 1e-5f`; nullptr on GLM-5.3).
//   5. Optional trailing `n_rot`-dim NORM adjacent-pair RoPE at pool's first member pos `p * 4`
//      (Hy4.1-Flash `n_rot = 64, freq_base = 1e7f`; `n_rot = 0` on NoPE GLM-5.3).
static inline void kpool4_compress_ref(
    const KPoolKeyCacheDesc& K,
    int          pool_start,
    int          n_pools,
    const float* ape,          // [4][idx_dim] (GGML shape {idx_dim, 4} = ape[m * idx_dim + d])
    const float* comp_norm_w,  // Optional [idx_dim] RMSNorm weight (Hy4.1; nullptr for GLM-5.3)
    float        rms_eps,      // 1e-5f
    int          n_rot,        // 64 for Hy4.1 trailing RoPE; 0 for GLM-5.3 NoPE
    float        freq_base)    // 1e7f for Hy4.1 Sparse MLA
{
    const int D = K.idx_dim;
    const int n_nope = D - n_rot;
    std::vector<float> tmp((size_t)D);

    for (int pi = 0; pi < n_pools; ++pi) {
        const int p    = pool_start + pi;
        const int base = p * 4;
        const float* r0 = K.packed_iv_ig + (size_t)(base + 0) * (2 * D);
        const float* r1 = K.packed_iv_ig + (size_t)(base + 1) * (2 * D);
        const float* r2 = K.packed_iv_ig + (size_t)(base + 2) * (2 * D);
        const float* r3 = K.packed_iv_ig + (size_t)(base + 3) * (2 * D);

        double ss = 0.0;
        for (int d = 0; d < D; ++d) {
            const float l0 = r0[D + d] + ape[0 * D + d];
            const float l1 = r1[D + d] + ape[1 * D + d];
            const float l2 = r2[D + d] + ape[2 * D + d];
            const float l3 = r3[D + d] + ape[3 * D + d];
            const float mx = std::max(std::max(l0, l1), std::max(l2, l3));
            const float e0 = std::exp(l0 - mx);
            const float e1 = std::exp(l1 - mx);
            const float e2 = std::exp(l2 - mx);
            const float e3 = std::exp(l3 - mx);
            const float inv_s = 1.0f / (e0 + e1 + e2 + e3);
            const float v = (e0 * r0[d] + e1 * r1[d] + e2 * r2[d] + e3 * r3[d]) * inv_s;
            tmp[(size_t)d] = v;
            ss += (double)v * (double)v;
        }
        if (comp_norm_w) {
            const float inv_n = 1.0f / std::sqrt((float)(ss / (double)D) + rms_eps);
            for (int d = 0; d < D; ++d) tmp[(size_t)d] = tmp[(size_t)d] * inv_n * comp_norm_w[d];
        }
        if (n_rot > 0) {
            const float pos_f = (float)base;  // first member position of pool `p`
            for (int pair = 0; pair < n_rot / 2; ++pair) {
                const int   i0    = n_nope + 2 * pair;
                const int   i1    = i0 + 1;
                const float freq  = std::pow(freq_base, -2.0f * (float)pair / (float)n_rot);
                const float theta = pos_f * freq;
                const float c     = std::cos(theta);
                const float s     = std::sin(theta);
                const float x0    = tmp[(size_t)i0];
                const float x1    = tmp[(size_t)i1];
                tmp[(size_t)i0]   = x0 * c - x1 * s;
                tmp[(size_t)i1]   = x0 * s + x1 * c;
            }
        }
        std::memcpy(K.pooled_k + (size_t)p * D, tmp.data(), (size_t)D * sizeof(float));
    }
}

// Weighted ReLU Lightning Indexer over completed `kpool=4` history pools + active tail pool:
//   - For query at `q_pos`:
//       `tail_pool = q_pos / 4` (contains tokens `tail_pool * 4 .. q_pos`, 1..4 tokens)
//       `n_hist_pools = tail_pool` (completed history pools `0 .. tail_pool - 1`)
//   - Hy4.1-Flash (`top_k=2048, select_tail=true, reserve_tail_slot=true`):
//       picks `511` top history pools + `1` active tail pool = `512` pools (`<= 2048` tokens)!
//   - GLM-5.3-Flash (`top_k=2048, select_tail=true, reserve_tail_slot=false`):
//       picks `512` top history pools + active tail pool (`<= 2051` tokens).
static inline void kpool4_score_and_select_ref(
    const KPoolKeyCacheDesc& K,
    const float*             idx_q,              // [T][idx_heads][idx_dim]
    const float*             idx_weights,        // Optional [T][idx_heads] (already / sqrt(H*D); nullptr => 1.0)
    int                      T,
    int                      idx_heads,
    int                      base_pos,
    int                      top_k,              // 2048
    bool                     select_tail,        // true (Hy4.1 / GLM-5.3)
    bool                     reserve_tail_slot,  // true => 511 hist + 1 tail (Hy4.1); false => 512 + tail (GLM-5.3)
    int                      owner_layer,
    int                      cache_slot,
    uint32_t                 step_stamp,
    IndexCacheTable&         cache,
    float*                   out_scores = nullptr) // Optional [T][max_hist_pools] debug scores
{
    const int D = K.idx_dim;
    const int max_hist_stride = (base_pos + T - 1) / 4;
    for (int t = 0; t < T; ++t) {
        const int q_pos        = base_pos + t;
        const int tail_pool    = q_pos / 4;
        const int n_hist_pools = tail_pool;
        const int max_pools    = top_k / 4;
        const int n_top_hist   = (select_tail && reserve_tail_slot) ? (max_pools - 1) : max_pools;

        IndexCacheEntry& ent = cache.at(cache_slot, t);
        ent.q_pos       = q_pos;
        ent.pool_stride = 4;
        ent.step_stamp  = step_stamp;
        ent.owner_layer = owner_layer;

        if (n_hist_pools <= n_top_hist) {
            ent.nsel = 0;  // All history + tail pools fit -> dense causal
            continue;
        }

        std::vector<float>   sc((size_t)n_hist_pools, 0.0f);
        std::vector<int32_t> ord((size_t)n_hist_pools);
        for (int p = 0; p < n_hist_pools; ++p) {
            const float* kp = K.pooled_k + (size_t)p * D;
            double acc = 0.0;
            for (int h = 0; h < idx_heads; ++h) {
                const float* qh = idx_q + ((size_t)t * idx_heads + h) * D;
                const float  wh = idx_weights ? idx_weights[(size_t)t * idx_heads + h] : 1.0f;
                double d = 0.0;
                for (int i = 0; i < D; ++i) d += (double)qh[i] * (double)kp[i];
                if (d > 0.0) acc += (double)wh * d;
            }
            sc[(size_t)p]  = (float)acc;
            ord[(size_t)p] = p;
            if (out_scores && max_hist_stride > 0) {
                out_scores[(size_t)t * max_hist_stride + p] = (float)acc;
            }
        }

        std::partial_sort(ord.begin(), ord.begin() + n_top_hist, ord.end(),
                          [&](int32_t a, int32_t b) {
                              if (sc[(size_t)a] != sc[(size_t)b]) return sc[(size_t)a] > sc[(size_t)b];
                              return a < b;
                          });
        std::sort(ord.begin(), ord.begin() + n_top_hist);
        for (int i = 0; i < n_top_hist; ++i) ent.sel_ids[i] = ord[(size_t)i];
        if (select_tail) {
            ent.sel_ids[n_top_hist] = tail_pool;
            ent.nsel = n_top_hist + 1;
        } else {
            ent.nsel = n_top_hist;
        }
    }
}

// ============================================================================
// 6. gfx1100 HIP Kernels (SWA + Sinks, IndexCache Sparse + Sinks, `kpool=4`)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

// Kernel 1: Coalesced Ring-Buffer SWA KV Append (T tokens, vectorized float4).
// Grid: dim3(kv_heads, T), Block: 256 threads. 0 LDS, ~16 VGPR, 0 spills.
__global__ void __launch_bounds__(256, 4)
k_swa_ring_append(
    SwaRingKvDesc             D,
    int                       swa_slot,
    int                       base_pos,
    int                       T,
    const float* __restrict__ k_new,   // [T][kv_heads][k_dim]
    const float* __restrict__ v_new)   // Optional [T][kv_heads][v_dim]
{
    GX_KACQ();
    const int kvh = (int)blockIdx.x;
    const int t   = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (kvh >= D.kv_heads || t >= T) return;

    const int rslot = swa_ring_slot(base_pos + t, D.ring_mask);
    const int kF4 = D.k_dim >> 2;
    const float4* ks = reinterpret_cast<const float4*>(k_new + ((size_t)t * D.kv_heads + kvh) * D.k_dim);
    float4*       kd = reinterpret_cast<float4*>(D.k_ring + (((size_t)swa_slot * D.kv_heads + kvh) * D.ring_cap + rslot) * D.k_dim);
    for (int i = tid; i < kF4; i += 256) kd[i] = ks[i];

    if (D.v_ring && v_new && D.v_dim > 0) {
        const int vF4 = D.v_dim >> 2;
        const float4* vs = reinterpret_cast<const float4*>(v_new + ((size_t)t * D.kv_heads + kvh) * D.v_dim);
        float4*       vd = reinterpret_cast<float4*>(D.v_ring + (((size_t)swa_slot * D.kv_heads + kvh) * D.ring_cap + rslot) * D.v_dim);
        for (int i = tid; i < vF4; i += 256) vd[i] = vs[i];
    }
}

// Shared device implementation for Single-Pass Ring-Buffer SWA Attention (with optional `attn_sinks`).
// Strictly obeys GUARDRAILS §3.17: separate `w[8]` and `w_sum[8]` + seeded `tmax = w[0]`.
// Handles variable per-layer Q head counts (64H SWA vs 32H Sparse MLA) and unified MLA (`v_stride = KDim`).
template <int KDim, int VDim, int MaxWin>
__device__ __forceinline__ void d_swa_ring_attn_impl(
    const SwaRingKvDesc&      D,
    int                       swa_slot,
    int                       n_q_heads,
    int                       base_pos,
    int                       T,
    float                     scale,
    const float* __restrict__ q,
    const float* __restrict__ attn_sinks, // Optional [n_q_heads] learnable per-head sink logits
    float* __restrict__       out)
{
    static_assert(MaxWin <= 512 && (KDim % 32 == 0) && (VDim % 32 == 0), "SWA alignment");
    const int qh   = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (qh >= n_q_heads || t >= T) return;

    __shared__ float s_sc[MaxWin];
    __shared__ float w[8];      // GUARDRAILS §3.17: dedicated max-reduction scratch
    __shared__ float w_sum[8];  // GUARDRAILS §3.17: separate sum-reduction scratch (0 WAR race!)

    int lo = 0, hi = 0;
    swa_window_bounds(base_pos + t, D.window, lo, hi);
    const int len = hi - lo + 1;

    const int kvh = qh / (n_q_heads / D.kv_heads);
    const bool has_split_v = (D.v_ring != nullptr && D.v_dim > 0);
    const int v_stride     = has_split_v ? VDim : KDim;
    const float* qv = q + ((size_t)t * n_q_heads + qh) * KDim;
    const float* kb = D.k_ring + ((size_t)swa_slot * D.kv_heads + kvh) * D.ring_cap * KDim;
    const float* vb = has_split_v
                        ? (D.v_ring + ((size_t)swa_slot * D.kv_heads + kvh) * D.ring_cap * VDim)
                        : kb;

    // Phase 1: 8 waves compute Q*K^T over causal window (1 wave per key position)
    float lmx = -1e30f;
    for (int i = wid; i < len; i += 8) {
        const int rs = swa_ring_slot(lo + i, D.ring_mask);
        const float* kr = kb + (size_t)rs * KDim;
        float dot = 0.0f;
        for (int d = lane; d < KDim; d += 32) dot = fmaf(qv[d], kr[d], dot);
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (lane == 0) {
            const float sc = dot * scale;
            s_sc[i] = sc;
            lmx = fmaxf(lmx, sc);
        }
    }
    if (lane == 0) w[wid] = lmx;
    __syncthreads();

    // GUARDRAILS §3.17: ALWAYS seed tmax from w[0] before loop!
    float tmax = w[0];
#pragma unroll
    for (int i = 1; i < 8; ++i) tmax = fmaxf(tmax, w[i]);

    // Incorporate learnable per-head attention sink logit into softmax max
    const bool  has_sink = (attn_sinks != nullptr);
    const float sink_h   = has_sink ? attn_sinks[qh] : -1e30f;
    if (has_sink) tmax = fmaxf(tmax, sink_h);

    // Phase 2: Softmax exp & sum across 256 threads
    float lsum = 0.0f;
    for (int i = tid; i < len; i += 256) {
        const float p = __expf(s_sc[i] - tmax);
        s_sc[i] = p;
        lsum += p;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    if (lane == 0) w_sum[wid] = lsum;
    __syncthreads();

    float tsum = has_sink ? __expf(sink_h - tmax) : 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) tsum += w_sum[i];
    const float inv = 1.0f / (tsum + 1e-20f);

    // Phase 3: Weighted V accumulation (0 V contribution from attention sink!)
    float* ov = out + ((size_t)t * n_q_heads + qh) * VDim;
    for (int d = tid; d < VDim; d += 256) {
        float acc = 0.0f;
        for (int i = 0; i < len; ++i) {
            const int rs = swa_ring_slot(lo + i, D.ring_mask);
            acc = fmaf(s_sc[i] * inv, vb[(size_t)rs * v_stride + d], acc);
        }
        ov[d] = acc;
    }
}

// Kernel 2a: Backward-compatible 8-arg SWA Ring Attention (no sinks).
template <int KDim, int VDim, int MaxWin = 512>
__global__ void __launch_bounds__(256, 3)
k_swa_ring_attn(
    SwaRingKvDesc             D,
    int                       swa_slot,
    int                       n_q_heads,
    int                       base_pos,
    int                       T,
    float                     scale,
    const float* __restrict__ q,
    float* __restrict__       out)
{
    GX_KACQ();
    d_swa_ring_attn_impl<KDim, VDim, MaxWin>(D, swa_slot, n_q_heads, base_pos, T, scale, q, nullptr, out);
}

// Kernel 2b: 9-arg SWA Ring Attention with learnable per-head `attn_sinks[n_q_heads]`.
// Grid: dim3(n_q_heads, T) (supports 64H Hy4.1 SWA, 64H DS-V4.1 SWA-128, etc.).
template <int KDim, int VDim, int MaxWin = 512>
__global__ void __launch_bounds__(256, 3)
k_swa_ring_attn(
    SwaRingKvDesc             D,
    int                       swa_slot,
    int                       n_q_heads,
    int                       base_pos,
    int                       T,
    float                     scale,
    const float* __restrict__ q,
    float* __restrict__       out,
    const float* __restrict__ attn_sinks)
{
    GX_KACQ();
    d_swa_ring_attn_impl<KDim, VDim, MaxWin>(D, swa_slot, n_q_heads, base_pos, T, scale, q, attn_sinks, out);
}

// Shared device implementation for IndexCache-Driven Sparse Attention (with optional `attn_sinks`).
// Online Flash-softmax over `ent.sel_ids` (block-expanded by `pool_stride`).
// Strictly obeys GUARDRAILS §3.17 (separate `w[8]` / `w_sum[8]` + seeded `tile_max = w[0]`).
template <int KDim, int VDim>
__device__ __forceinline__ void d_indexcache_sparse_attn_impl(
    const IndexCacheTable&    cache,
    int                       cache_slot,
    int                       n_q_heads,
    int                       kv_heads,
    int                       max_pos,
    int                       T,
    float                     scale,
    const float* __restrict__ q,
    const float* __restrict__ k_global,
    const float* __restrict__ v_global,
    const float* __restrict__ attn_sinks, // Optional [n_q_heads] learnable per-head sink logits
    float* __restrict__       out)
{
    constexpr int kTile = 256;
    const int qh   = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (qh >= n_q_heads || t >= T) return;

    __shared__ float   s_sc[kTile];
    __shared__ int32_t s_pos[kTile];
    __shared__ float   w[8];
    __shared__ float   w_sum[8];

    const IndexCacheEntry& ent = cache.at(cache_slot, t);
    const int n_kv   = ent.q_pos + 1;
    const int sparse = (ent.nsel > 0) ? 1 : 0;
    const int ps     = (ent.pool_stride > 1) ? ent.pool_stride : 1;
    const int n_work = sparse ? (ent.nsel * ps) : n_kv;

    const int kvh          = qh / (n_q_heads / kv_heads);
    const bool has_split_v = (v_global != nullptr);
    const int v_stride     = has_split_v ? VDim : KDim;
    const float* qv = q + ((size_t)t * n_q_heads + qh) * KDim;
    const float* kb = k_global + (size_t)kvh * max_pos * KDim;
    const float* vb = has_split_v ? (v_global + (size_t)kvh * max_pos * VDim) : kb;

    static_assert(VDim <= 512, "VDim <= 512 keeps <= 2 acc regs/thread");
    constexpr int kRegs = (VDim + 255) / 256;
    float acc0 = 0.0f, acc1 = 0.0f;

    // Seed online softmax with learnable sink (m_run = sink_h, l_run = 1.0f, acc = 0 -> exact
    // `exp(sink_h - m_final)` denominator term with zero V contribution!).
    const bool has_sink = (attn_sinks != nullptr);
    float m_run = has_sink ? attn_sinks[qh] : -1e30f;
    float l_run = has_sink ? 1.0f : 0.0f;

    for (int base = 0; base < n_work; base += kTile) {
        const int cnt = min(kTile, n_work - base);
        if (tid < cnt) {
            const int wi = base + tid;
            int pos = wi;
            if (sparse) {
                const int bi = wi / ps;
                const int bo = wi - bi * ps;
                pos = ent.sel_ids[bi] * ps + bo;
            }
            s_pos[tid] = (pos < n_kv) ? pos : -1;
        }
        __syncthreads();

        float lmx = -1e30f;
        for (int i = wid; i < cnt; i += 8) {
            const int pos = s_pos[i];
            if (pos < 0) {
                if (lane == 0) s_sc[i] = -1e30f;
                continue;
            }
            const float* kr = kb + (size_t)pos * KDim;
            float dot = 0.0f;
            for (int d = lane; d < KDim; d += 32) dot = fmaf(qv[d], kr[d], dot);
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            if (lane == 0) {
                const float sc = dot * scale;
                s_sc[i] = sc;
                lmx = fmaxf(lmx, sc);
            }
        }
        if (lane == 0) w[wid] = lmx;
        __syncthreads();

        float tile_max = w[0];
#pragma unroll
        for (int i = 1; i < 8; ++i) tile_max = fmaxf(tile_max, w[i]);
        const float m_new = fmaxf(m_run, tile_max);
        const float rescale = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;

        float lsum = 0.0f;
        if (tid < cnt) {
            const float p = (s_pos[tid] >= 0) ? __expf(s_sc[tid] - m_new) : 0.0f;
            s_sc[tid] = p;
            lsum = p;
        }
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
        if (lane == 0) w_sum[wid] = lsum;
        __syncthreads();

        float tile_sum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tile_sum += w_sum[i];

        acc0 *= rescale;
        if constexpr (kRegs > 1) acc1 *= rescale;

        if (tid < VDim) {
            for (int i = 0; i < cnt; ++i) {
                const int pos = s_pos[i];
                if (pos >= 0) acc0 = fmaf(s_sc[i], vb[(size_t)pos * v_stride + tid], acc0);
            }
        }
        if constexpr (kRegs > 1) {
            const int d1 = tid + 256;
            if (d1 < VDim) {
                for (int i = 0; i < cnt; ++i) {
                    const int pos = s_pos[i];
                    if (pos >= 0) acc1 = fmaf(s_sc[i], vb[(size_t)pos * v_stride + d1], acc1);
                }
            }
        }
        l_run = l_run * rescale + tile_sum;
        m_run = m_new;
        __syncthreads();
    }

    const float inv_l = 1.0f / (l_run + 1e-20f);
    float* ov = out + ((size_t)t * n_q_heads + qh) * VDim;
    if (tid < VDim) ov[tid] = acc0 * inv_l;
    if constexpr (kRegs > 1) {
        if (tid + 256 < VDim) ov[tid + 256] = acc1 * inv_l;
    }
}

// Kernel 3a: Backward-compatible 11-arg IndexCache Sparse Attention (no sinks).
template <int KDim, int VDim>
__global__ void __launch_bounds__(256, 2)
k_indexcache_sparse_attn(
    IndexCacheTable           cache,
    int                       cache_slot,
    int                       n_q_heads,
    int                       kv_heads,
    int                       max_pos,
    int                       T,
    float                     scale,
    const float* __restrict__ q,
    const float* __restrict__ k_global,
    const float* __restrict__ v_global,
    float* __restrict__       out)
{
    GX_KACQ();
    d_indexcache_sparse_attn_impl<KDim, VDim>(
        cache, cache_slot, n_q_heads, kv_heads, max_pos, T, scale, q, k_global, v_global, nullptr, out);
}

// Kernel 3b: 12-arg IndexCache Sparse Attention with learnable per-head `attn_sinks[n_q_heads]`.
// Grid: dim3(n_q_heads, T) (supports 32H Hy4.1 Sparse MLA, 64H DS-V4.1 CSA2, 64H GLM-5.3, etc.).
template <int KDim, int VDim>
__global__ void __launch_bounds__(256, 2)
k_indexcache_sparse_attn(
    IndexCacheTable           cache,
    int                       cache_slot,
    int                       n_q_heads,
    int                       kv_heads,
    int                       max_pos,
    int                       T,
    float                     scale,
    const float* __restrict__ q,
    const float* __restrict__ k_global,
    const float* __restrict__ v_global,
    float* __restrict__       out,
    const float* __restrict__ attn_sinks)
{
    GX_KACQ();
    d_indexcache_sparse_attn_impl<KDim, VDim>(
        cache, cache_slot, n_q_heads, kv_heads, max_pos, T, scale, q, k_global, v_global, attn_sinks, out);
}

// ============================================================================
// 7. `kpool=4` Learned Gated Key Compressor GPU Kernels (Hy4.1 & GLM-5.3)
// ============================================================================

// Kernel 4: Pack and append `(iv[IdxDim], ig[IdxDim])` = `256` dims/tok into `KPoolKeyCacheDesc`.
// Grid: dim3(T), Block: 64 threads (64 float4 = 256 floats/tok!). 0 LDS, ~12 VGPR, 0 spills.
template <int IdxDim = 128>
__global__ void __launch_bounds__(64, 8)
k_kpool4_append_pack(
    KPoolKeyCacheDesc         K,
    int                       base_pos,
    int                       T,
    const float* __restrict__ iv,  // [T][IdxDim]
    const float* __restrict__ ig)  // [T][IdxDim]
{
    GX_KACQ();
    static_assert(IdxDim % 4 == 0, "IdxDim must be multiple of 4");
    constexpr int kF4 = IdxDim / 4;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    float4* dst = reinterpret_cast<float4*>(K.packed_iv_ig + (size_t)(base_pos + t) * (2 * IdxDim));
    if (tid < kF4) {
        dst[tid] = reinterpret_cast<const float4*>(iv + (size_t)t * IdxDim)[tid];
    } else if (tid < 2 * kF4) {
        const int j = tid - kF4;
        dst[tid] = reinterpret_cast<const float4*>(ig + (size_t)t * IdxDim)[j];
    }
}

// Kernel 5: `kpool=4` Learned Gated Key Compression (`softmax(ig + ape[128,4]) * iv` ->
// optional `RMSNorm(comp_norm_w)` -> optional trailing `n_rot`-dim NORM RoPE at `pool_pos = p * 4`).
// Grid: dim3(n_pools), Block: 128 threads (1 thread per channel `d = 0..127`).
// 512 B LDS, ~24 VGPR, 0 spills, 0 priv, 0 AMDGPUPromoteAlloca.
template <int IdxDim = 128>
__global__ void __launch_bounds__(128, 4)
k_kpool4_compress(
    KPoolKeyCacheDesc         K,
    int                       pool_start,
    int                       n_pools,
    const float* __restrict__ ape,          // [4][IdxDim] (`ape[m * IdxDim + d]`)
    const float* __restrict__ comp_norm_w,  // Optional [IdxDim] (Hy4.1; nullptr for GLM-5.3)
    float                     rms_eps,      // 1e-5f
    int                       n_rot,        // 64 for Hy4.1 trailing RoPE; 0 for GLM-5.3 NoPE
    float                     freq_base)    // 1e7f for Hy4.1
{
    GX_KACQ();
    static_assert(IdxDim == 128, "k_kpool4_compress specialized for IdxDim == 128");
    const int pi = (int)blockIdx.x;
    const int d  = (int)threadIdx.x;
    if (pi >= n_pools || d >= IdxDim) return;

    __shared__ float sm[128];

    const int p    = pool_start + pi;
    const int base = p * 4;
    const float* r0 = K.packed_iv_ig + (size_t)(base + 0) * (2 * IdxDim);
    const float* r1 = K.packed_iv_ig + (size_t)(base + 1) * (2 * IdxDim);
    const float* r2 = K.packed_iv_ig + (size_t)(base + 2) * (2 * IdxDim);
    const float* r3 = K.packed_iv_ig + (size_t)(base + 3) * (2 * IdxDim);

    const float v0 = r0[d],          g0 = r0[IdxDim + d] + ape[0 * IdxDim + d];
    const float v1 = r1[d],          g1 = r1[IdxDim + d] + ape[1 * IdxDim + d];
    const float v2 = r2[d],          g2 = r2[IdxDim + d] + ape[2 * IdxDim + d];
    const float v3 = r3[d],          g3 = r3[IdxDim + d] + ape[3 * IdxDim + d];

    const float mx = fmaxf(fmaxf(g0, g1), fmaxf(g2, g3));
    const float e0 = __expf(g0 - mx);
    const float e1 = __expf(g1 - mx);
    const float e2 = __expf(g2 - mx);
    const float e3 = __expf(g3 - mx);
    const float inv_s = 1.0f / (e0 + e1 + e2 + e3);
    float val = fmaf(e3, v3, fmaf(e2, v2, fmaf(e1, v1, e0 * v0))) * inv_s;

    if (comp_norm_w != nullptr) {
        sm[d] = val * val;
        __syncthreads();
        for (int st = 64; st >= 1; st >>= 1) {
            if (d < st) sm[d] += sm[d + st];
            __syncthreads();
        }
        const float inv_n = rsqrtf(sm[0] * (1.0f / (float)IdxDim) + rms_eps);
        val = val * inv_n * comp_norm_w[d];
    }

    // Optional trailing `n_rot`-dim NORM adjacent-pair RoPE via 1-cycle `__shfl_xor(val, 1, 32)`
    if (n_rot > 0) {
        const int n_nope = IdxDim - n_rot;
        const float partner = __shfl_xor(val, 1, 32);
        if (d >= n_nope) {
            const int   pair  = (d - n_nope) >> 1;
            const float theta = (float)base * powf(freq_base, -2.0f * (float)pair / (float)n_rot);
            const float c     = cosf(theta);
            const float s     = sinf(theta);
            val = ((d & 1) == 0) ? (val * c - partner * s) : (partner * s + val * c);
        }
    }

    K.pooled_k[(size_t)p * IdxDim + d] = val;
}

// Kernel 6: `kpool=4` Weighted ReLU Lightning Indexer Scorer (Hy4.1 `16x128` & GLM-5.3 `32x128`).
// Grid: dim3((n_hist_pools + 7) / 8, T), Block: 256 threads (1 wave32 per history pool `p`).
// 0 LDS, ~24 VGPR, 0 spills, 0 priv.
template <int IdxDim = 128>
__global__ void __launch_bounds__(256, 4)
k_kpool4_score(
    KPoolKeyCacheDesc         K,
    const float* __restrict__ idx_q,        // [T][idx_heads][IdxDim]
    const float* __restrict__ idx_weights,  // Optional [T][idx_heads] (nullptr => 1.0f)
    int                       T,
    int                       idx_heads,    // 16 (Hy4.1) or 32 (GLM-5.3)
    int                       n_hist_pools, // max completed history pools across batch
    int                       base_pos,
    float* __restrict__       out_scores)   // [T][n_hist_pools]
{
    GX_KACQ();
    static_assert(IdxDim % 32 == 0, "IdxDim must be multiple of 32");
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int p    = (int)blockIdx.x * 8 + wid;
    const int t    = (int)blockIdx.y;
    if (p >= n_hist_pools || t >= T) return;

    const int tail_pool = (base_pos + t) >> 2;
    if (p >= tail_pool) {
        if (lane == 0) out_scores[(size_t)t * n_hist_pools + p] = -1e30f;
        return;
    }

    const float* kp = K.pooled_k + (size_t)p * IdxDim;
    float acc = 0.0f;
    for (int h = 0; h < idx_heads; ++h) {
        const float* qh = idx_q + ((size_t)t * idx_heads + h) * IdxDim;
        float dot = 0.0f;
#pragma unroll
        for (int d = lane; d < IdxDim; d += 32) {
            dot = fmaf(qh[d], kp[d], dot);
        }
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (lane == 0 && dot > 0.0f) {
            const float wh = idx_weights ? idx_weights[(size_t)t * idx_heads + h] : 1.0f;
            acc = fmaf(wh, dot, acc);
        }
    }
    if (lane == 0) {
        out_scores[(size_t)t * n_hist_pools + p] = acc;
    }
}

// Helper for tiled LDS bitonic compare-swap (descending by score, tie-break ascending by pool ID).
__device__ __forceinline__ bool kpool_better(float va, int32_t ia, float vb, int32_t ib) {
    if (va != vb) return va > vb;
    if (ia < 0) return false;
    if (ib < 0) return true;
    return ia < ib;
}

// Kernel 7: `kpool=4` Tiled LDS Bitonic Top-K Pool Selector (`511` history pools + `1` tail pool = `512` pools).
// Scans arbitrary `n_hist_pools` (up to 256K pools = 1M ctx) in 512-pool tiles with fixed 8,192 B LDS!
// Emits strictly ascending pool IDs into `cache.at(cache_slot, t)` (0 grid barriers, 0 spills, 0 priv).
// Grid: dim3(T), Block: 256 threads. 8,192 B LDS, ~24 VGPR, 0 spills.
__global__ void __launch_bounds__(256, 4)
k_kpool4_select_topk(
    const float* __restrict__ scores,            // [T][scores_stride]
    int                       scores_stride,     // >= max tail_pool
    int                       T,
    int                       base_pos,
    int                       top_k,             // 2048
    int                       select_tail,       // 1 => append active tail pool
    int                       reserve_tail_slot, // 1 => 511 hist + 1 tail (Hy4.1); 0 => 512 + tail (GLM-5.3)
    int                       owner_layer,
    int                       cache_slot,
    uint32_t                  step_stamp,
    IndexCacheTable           cache)
{
    GX_KACQ();
    constexpr int kTile = 512;
    constexpr int kBuf  = 1024;
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    const int q_pos        = base_pos + t;
    const int tail_pool    = q_pos >> 2;
    const int n_hist_pools = tail_pool;
    const int max_pools    = top_k >> 2;
    const int n_top_hist   = (select_tail && reserve_tail_slot) ? (max_pools - 1) : max_pools;

    IndexCacheEntry& ent = cache.at(cache_slot, t);
    if (tid == 0) {
        ent.q_pos       = q_pos;
        ent.pool_stride = 4;
        ent.step_stamp  = step_stamp;
        ent.owner_layer = owner_layer;
    }
    if (n_hist_pools <= n_top_hist) {
        if (tid == 0) ent.nsel = 0;
        return;
    }

    __shared__ float   s_val[kBuf];
    __shared__ int32_t s_id[kBuf];

    // Initialize top-512 reservoir to (-INF, -1)
    s_val[tid]       = -1e38f; s_id[tid]       = -1;
    s_val[tid + 256] = -1e38f; s_id[tid + 256] = -1;
    __syncthreads();

    const float* row = scores + (size_t)t * scores_stride;
    for (int base = 0; base < n_hist_pools; base += kTile) {
        // Load next tile (<= 512 pools) into upper half [512..1023]
        const int p0 = base + tid;
        const int p1 = base + tid + 256;
        s_val[512 + tid]       = (p0 < n_hist_pools) ? row[p0] : -1e38f;
        s_id[512 + tid]        = (p0 < n_hist_pools) ? p0      : -1;
        s_val[512 + tid + 256] = (p1 < n_hist_pools) ? row[p1] : -1e38f;
        s_id[512 + tid + 256]  = (p1 < n_hist_pools) ? p1      : -1;
        __syncthreads();

        // Full bitonic sort of 1024 entries descending by (score, -id) -> best 512 in [0..511]
        for (int size = 2; size <= kBuf; size <<= 1) {
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                for (int pass = 0; pass < 2; ++pass) {
                    const int idx = tid + pass * 256;
                    const int pos = (idx / stride) * (stride << 1) + (idx % stride);
                    const int ixj = pos + stride;
                    const bool desc = ((pos & size) == 0);
                    const float   va = s_val[pos], vb = s_val[ixj];
                    const int32_t ia = s_id[pos],  ib = s_id[ixj];
                    const bool a_better = kpool_better(va, ia, vb, ib);
                    if (desc ? !a_better : a_better) {
                        s_val[pos] = vb; s_id[pos] = ib;
                        s_val[ixj] = va; s_id[ixj] = ia;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Pad slots [n_top_hist .. 511] with INT32_MAX so ascending ID sort pushes them to the end
    if (tid >= n_top_hist)       s_id[tid]       = 0x7FFFFFFF;
    if (tid + 256 >= n_top_hist) s_id[tid + 256] = 0x7FFFFFFF;
    __syncthreads();

    // Bitonic sort s_id[0..511] ascending by pool ID for coalesced KV / CardPager access
    for (int size = 2; size <= kTile; size <<= 1) {
        for (int stride = size >> 1; stride > 0; stride >>= 1) {
            const int pos = (tid / stride) * (stride << 1) + (tid % stride);
            const int ixj = pos + stride;
            const bool asc = ((pos & size) == 0);
            const int32_t ia = s_id[pos], ib = s_id[ixj];
            if (asc ? (ia > ib) : (ia < ib)) {
                s_id[pos] = ib;
                s_id[ixj] = ia;
            }
            __syncthreads();
        }
    }

    if (tid < n_top_hist)       ent.sel_ids[tid]       = s_id[tid];
    if (tid + 256 < n_top_hist) ent.sel_ids[tid + 256] = s_id[tid + 256];
    if (tid == 0) {
        if (select_tail) {
            ent.sel_ids[n_top_hist] = tail_pool;
            ent.nsel = n_top_hist + 1;
        } else {
            ent.nsel = n_top_hist;
        }
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace swa_ic

// Alias requested by multi-family shared kernel contract while keeping `gx::swa_ic` 100% intact.
namespace swa_idx = swa_ic;

}  // namespace gx
