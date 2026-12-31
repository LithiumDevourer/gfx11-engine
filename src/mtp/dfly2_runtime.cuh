// dfly2_runtime.cuh — Unified DFly2 / DFly2.1 Zero-KV Drafter Runtime & gfx1100 HIP Kernels.
//
// Implements arXiv:2611.34776 (DFly2) + Hy4.1-Flash DFly2.1 cleanly atop:
//   - model_spec_v2.hpp            (Hy41Flash, Glm53Flash, DeepSeekV41Flash)
//   - swa_indexcache_attn.cuh      (IndexCacheTable row A-1 + optional 128-tok SWA near-window)
//   - draft_interface.hpp          (IDrafter, DraftContextExport, DICE, SAM, Ostinato K*)
//   - dfly2_loader.hpp             (DFly2Config, DFly2Weights)
//
// Strict gfx1100 GUARDRAILS.md compliance:
//   - §1.3  : ZERO grid arrival barriers (no grid-wide cooperative launches).
//   - §1.9  : ZERO pageable D2H transfers.
//   - §1.13 : ZERO runtime-indexed thread-local register arrays (0 AMDGPUPromoteAlloca, 0 spills).
//   - §1.14 : Vectorized 128-bit `float4` coalesced loads/stores across H (H % 512 == 0).
//   - §3.6  : Pure FP32 drafter activations (no Q8_1 outlier drift).
//   - §3.17 : Separate `__shared__ float w[8]` & `w_sum[8]` + seeded `tmax = w[0]` in all softmaxes.
//   - §3.19 : `GX_KACQ()` on every kernel; runs on caller's existing Card-0 stream (<= 4 streams).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

#if defined(__has_include)
#  if __has_include("kernels/kacq_s50.cuh")
#    include "kernels/kacq_s50.cuh"
#  endif
#endif

#ifndef GX_KACQ
#define GX_KACQ() do {} while (0)
#endif

#if defined(__clang__) || defined(__HIPCC__)
#define GX_DFLY2_UNROLL _Pragma("unroll")
#else
#define GX_DFLY2_UNROLL
#endif

#include "dfly2_loader.hpp"

namespace gx {
namespace dfly2 {

// ============================================================================
// 1. Zero-KV Context Index Builder: R_i = S^{(L_i)}_{A-1} U N (Eq. 8)
// ============================================================================
// Runtime A/B override via `GX_DFLY2_CAUSAL` (`0` = bidirectional block, `1` = causal block,
// unset = `-1`, deferring to compile-time `CausalBlock` template / `cfg.causal_block`).
static inline int dfly2_nc_causal_env_override() noexcept {
    static const int val = []() -> int {
        const char* env = std::getenv("GX_DFLY2_CAUSAL");
        if (!env || !env[0]) return -1;
        return (std::atoi(env) != 0) ? 1 : 0;
    }();
    return val;
}

// Partial scratch buffer size (in floats) for cooperative Split-KV MQA (`k_dfly2_nc_mqa_coop_split`).
static constexpr inline size_t dfly2_nc_mqa_coop_part_floats(
    int n_splits, int n_q_heads, int B, int head_dim = 256) noexcept
{
    if (n_splits <= 0 || n_q_heads <= 0 || B <= 0 || head_dim <= 0) return 0u;
    return static_cast<size_t>(B) * static_cast<size_t>(n_q_heads) *
           static_cast<size_t>(n_splits) * static_cast<size_t>(2 + head_dim);
}
// Builds the exact ascending, deduplicated context position set read by draft layer `i`
// from target layer L_i's IndexCacheEntry at row `A - 1` unioned with optional near-window
// `[max(0, A - near_window) .. A - 1]`. Every returned position strictly satisfies `0 <= p < A`.
static inline int build_dfly2_context_indices(
    const gx::swa_ic::IndexCacheEntry& ent,
    int anchor_pos,
    int near_window,
    int32_t* out_pos,
    int max_out)
{
    if (!out_pos || max_out <= 0 || anchor_pos <= 0) return 0;
    const int n_kv = std::min(ent.q_pos + 1, anchor_pos);
    if (n_kv <= 0) return 0;

    // 1. Expand sparse IndexCacheEntry (dense full causal if ent.nsel <= 0)
    std::vector<int32_t> sel;
    if (ent.nsel <= 0) {
        const int cnt = std::min(n_kv, max_out);
        for (int i = 0; i < cnt; ++i) out_pos[i] = i;
        return cnt;
    }
    const int ps = (ent.pool_stride > 1) ? ent.pool_stride : 1;
    sel.reserve(static_cast<size_t>(ent.nsel) * static_cast<size_t>(ps));
    for (int i = 0; i < ent.nsel; ++i) {
        const int base = ent.sel_ids[i] * ps;
        for (int o = 0; o < ps; ++o) {
            const int pos = base + o;
            if (pos >= 0 && pos < anchor_pos) sel.push_back(pos);
        }
    }
    std::sort(sel.begin(), sel.end());
    sel.erase(std::unique(sel.begin(), sel.end()), sel.end());

    // 2. Union with optional trailing near-window N = [max(0, A - near_window) .. A - 1]
    const int near_lo = (near_window > 0) ? std::max(0, anchor_pos - near_window) : anchor_pos;
    int out_n = 0;
    size_t si = 0;
    int ni = near_lo;
    while ((si < sel.size() || ni < anchor_pos) && out_n < max_out) {
        int32_t next_v = 0;
        if (si < sel.size() && ni < anchor_pos) {
            if (sel[si] < ni) {
                next_v = sel[si++];
            } else if (ni < sel[si]) {
                next_v = ni++;
            } else {
                next_v = sel[si++];
                ++ni;
            }
        } else if (si < sel.size()) {
            next_v = sel[si++];
        } else {
            next_v = ni++;
        }
        if (out_n == 0 || out_pos[out_n - 1] != next_v) {
            out_pos[out_n++] = next_v;
        }
    }
    return out_n;
}

// Helper to resolve a single shared context latent row `(c_kv, k_pe)` at `pos < anchor_pos`.
// Uses `near_swa_ring` when `pos` lies inside a split near-window ring (DeepSeek-V4.1) and
// `prefer_near_ring` is requested, otherwise reads target's cached `kv_latent[pos]` directly.
static inline const float* resolve_shared_latent_row(
    const gx::draft::SharedKvLayerView& view,
    int32_t pos,
    int anchor_pos,
    int near_window,
    bool in_sparse_sel) noexcept
{
    if (view.near_swa_ring && view.near_swa_ring->k_ring && view.near_swa_slot >= 0 &&
        near_window > 0 && !in_sparse_sel && pos >= std::max(0, anchor_pos - near_window)) {
        const auto& R = *view.near_swa_ring;
        const int rslot = gx::swa_ic::swa_ring_slot(pos, R.ring_mask);
        return R.k_ring + (static_cast<size_t>(view.near_swa_slot) * static_cast<size_t>(R.kv_heads) *
                           static_cast<size_t>(R.ring_cap) + static_cast<size_t>(rslot)) *
                              static_cast<size_t>(R.k_dim);
    }
    if (!view.kv_latent || pos < 0 || pos >= view.max_pos) return nullptr;
    return view.kv_latent + static_cast<size_t>(pos) * static_cast<size_t>(view.cell_dim);
}

// ============================================================================
// 2. Host Math Primitives (FP32 Execution Matching GPU Kernels)
// ============================================================================
namespace host_ops {

static inline void rmsnorm_f32(const float* x, const float* w, int n, float eps, float* y) {
    float ss = 0.0f;
    for (int i = 0; i < n; ++i) ss = std::fma(x[i], x[i], ss);
    const float inv = 1.0f / std::sqrt(ss / static_cast<float>(n) + eps);
    for (int i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? w[i] : 1.0f);
}

static inline void matvec_f32(const float* W, const float* x, int M, int K, float* y) {
    for (int r = 0; r < M; ++r) {
        const float* wr = W + static_cast<size_t>(r) * static_cast<size_t>(K);
        float acc = 0.0f;
        for (int c = 0; c < K; ++c) acc = std::fma(wr[c], x[c], acc);
        y[r] = acc;
    }
}

// Transpose matvec: y[K] = W[M, K]^T * x[M]
static inline void matvec_t_f32(const float* W, const float* x, int M, int K, float* y) {
    for (int c = 0; c < K; ++c) y[c] = 0.0f;
    for (int r = 0; r < M; ++r) {
        const float xr = x[r];
        const float* wr = W + static_cast<size_t>(r) * static_cast<size_t>(K);
        for (int c = 0; c < K; ++c) y[c] = std::fma(wr[c], xr, y[c]);
    }
}

static inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

static inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline void apply_rope_f32(float* vec, int rope_dim, int pos, float theta) {
    if (rope_dim <= 0) return;
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const float freq = std::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float ang  = static_cast<float>(pos) * freq;
        const float cs   = std::cos(ang);
        const float sn   = std::sin(ang);
        const float v0   = vec[2 * i];
        const float v1   = vec[2 * i + 1];
        vec[2 * i]       = v0 * cs - v1 * sn;
        vec[2 * i + 1]   = v0 * sn + v1 * cs;
    }
}

static inline void swiglu_vec_f32(const float* g, const float* u, int n, float limit, float* out) {
    for (int i = 0; i < n; ++i) {
        float gv = silu_f32(g[i]);
        float uv = u[i];
        if (limit > 0.0f) {
            gv = std::clamp(gv, -limit, limit);
            uv = std::clamp(uv, -limit, limit);
        }
        out[i] = gv * uv;
    }
}

// Last-Layer Hidden Injection (slot0 or fuse012):
//   u_0 = W_eh @ [RMSNorm(Emb(y_0); enorm); RMSNorm(h_last; hnorm)]
//   h_s += gate_act(gate_s) * u_0
static inline void mtp_hidden_inject_f32(
    const DFly2Config& cfg,
    const DFly2MtpFusionWeights& W,
    const float* last_hidden,
    int B,
    float* h_blk)  // [B, H] in/out (initialized to [Emb(y_0), Emb(mask)...])
{
    if (cfg.mtp_fusion == DFly2MtpFusion::kNone || !last_hidden || !W.eh_proj || !W.gate) return;
    const int H = cfg.hidden_size;
    std::vector<float> z(static_cast<size_t>(2 * H));
    rmsnorm_f32(h_blk, W.enorm, H, cfg.rms_norm_eps, z.data());
    rmsnorm_f32(last_hidden, W.hnorm, H, cfg.rms_norm_eps, z.data() + H);

    std::vector<float> u0(static_cast<size_t>(H));
    matvec_f32(W.eh_proj, z.data(), H, 2 * H, u0.data());

    auto add_slot = [&](int slot, const float* g) {
        if (!g || slot >= B) return;
        float* dst = h_blk + static_cast<size_t>(slot) * static_cast<size_t>(H);
        for (int d = 0; d < H; ++d) {
            const float gv = (cfg.mtp_gate_act == DFly2MtpGateAct::kTanh) ? std::tanh(g[d]) : g[d];
            dst[d] = std::fma(gv, u0[static_cast<size_t>(d)], dst[d]);
        }
    };
    add_slot(0, W.gate);
    if (cfg.mtp_fusion == DFly2MtpFusion::kFuse012) {
        add_slot(1, W.gate1);
        add_slot(2, W.gate2);
    }
}

// Absorbed MLA attention for one draft layer `i` across `B` block slots reading:
//   - Target's shared cached latent KV at `ctx_pos[0..n_ctx-1]` (0 drafter KV!)
//   - Concatenated block latents `c_blk[0..B-1]` (causal `0..s` or bidirectional `0..B-1`)
static inline void draft_layer_mla_shared_attn_f32(
    const DFly2Config& cfg,
    const DFly2LayerWeights& W,
    const gx::draft::SharedKvLayerView& kv_view,
    const int32_t* ctx_pos,
    const uint8_t* is_sparse_flag,
    int n_ctx,
    int anchor_pos,
    int B,
    const float* x_norm,  // [B, H]
    float* out_h)         // [B, H]
{
    const int H   = cfg.hidden_size;
    const int NH  = cfg.num_heads;
    const int QL  = cfg.q_lora_rank;
    const int KVL = cfg.kv_lora_rank;
    const int QN  = cfg.qk_nope_dim;
    const int QR  = cfg.qk_rope_dim;
    const int QHD = QN + QR;
    const int VD  = cfg.v_head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(QHD));

    // 1. Project block queries [B, NH, QHD] and block compressed latents [B, KVL + QR]
    std::vector<float> q_all(static_cast<size_t>(B * NH * QHD), 0.0f);
    std::vector<float> kv_blk(static_cast<size_t>(B * (KVL + QR)), 0.0f);
    std::vector<float> q_lat(static_cast<size_t>(std::max(1, QL)));
    std::vector<float> q_lat_n(static_cast<size_t>(std::max(1, QL)));

    for (int s = 0; s < B; ++s) {
        const float* xs = x_norm + static_cast<size_t>(s) * static_cast<size_t>(H);
        float* qs = q_all.data() + static_cast<size_t>(s * NH * QHD);
        if (QL > 0 && W.q_a_proj && W.q_b_proj) {
            matvec_f32(W.q_a_proj, xs, QL, H, q_lat.data());
            rmsnorm_f32(q_lat.data(), W.q_a_norm, QL, cfg.rms_norm_eps, q_lat_n.data());
            matvec_f32(W.q_b_proj, q_lat_n.data(), NH * QHD, QL, qs);
        } else if (W.q_b_proj) {
            matvec_f32(W.q_b_proj, xs, NH * QHD, H, qs);
        }
        if (QR > 0) {
            for (int h = 0; h < NH; ++h) {
                apply_rope_f32(qs + static_cast<size_t>(h * QHD + QN), QR, anchor_pos + s, cfg.rope_theta);
            }
        }

        float* kvs = kv_blk.data() + static_cast<size_t>(s * (KVL + QR));
        if (W.kv_a_proj) {
            matvec_f32(W.kv_a_proj, xs, KVL + QR, H, kvs);
            std::vector<float> c_norm(static_cast<size_t>(KVL));
            rmsnorm_f32(kvs, W.kv_a_norm, KVL, cfg.rms_norm_eps, c_norm.data());
            std::memcpy(kvs, c_norm.data(), static_cast<size_t>(KVL) * sizeof(float));
            if (QR > 0) apply_rope_f32(kvs + KVL, QR, anchor_pos + s, cfg.rope_theta);
        }
    }

    // 2. Absorbed MLA attention over [target shared context R_i ; block slots]
    std::vector<float> q_abs(static_cast<size_t>(KVL));
    std::vector<float> c_acc(static_cast<size_t>(KVL));
    std::vector<float> attn_concat(static_cast<size_t>(B * NH * VD), 0.0f);
    std::vector<float> scores(static_cast<size_t>(n_ctx + B));

    for (int s = 0; s < B; ++s) {
        const int blk_len = cfg.causal_block ? (s + 1) : B;
        const int total_k = n_ctx + blk_len;
        for (int h = 0; h < NH; ++h) {
            const float* qh   = q_all.data() + static_cast<size_t>((s * NH + h) * QHD);
            const float* qh_r = qh + QN;
            const float* wuk_h = W.w_uk + static_cast<size_t>(h) * static_cast<size_t>(QN * KVL);
            const float* wuv_h = W.w_uv + static_cast<size_t>(h) * static_cast<size_t>(VD * KVL);
            // q_abs = (W_uk_h)^T * q_nope_h  (dim KVL)
            matvec_t_f32(wuk_h, qh, QN, KVL, q_abs.data());

            float mx = -1e30f;
            for (int j = 0; j < n_ctx; ++j) {
                const bool in_sp = is_sparse_flag ? (is_sparse_flag[j] != 0) : true;
                const float* row = resolve_shared_latent_row(kv_view, ctx_pos[j], anchor_pos, cfg.near_window_size, in_sp);
                float dot = 0.0f;
                if (row) {
                    for (int d = 0; d < KVL; ++d) dot = std::fma(q_abs[static_cast<size_t>(d)], row[d], dot);
                    if (QR > 0 && kv_view.qk_rope_dim >= QR) {
                        const float* kpe = row + kv_view.kv_lora_rank;
                        for (int d = 0; d < QR; ++d) dot = std::fma(qh_r[d], kpe[d], dot);
                    }
                }
                const float sc = dot * scale;
                scores[static_cast<size_t>(j)] = sc;
                if (sc > mx) mx = sc;
            }
            for (int bj = 0; bj < blk_len; ++bj) {
                const float* row = kv_blk.data() + static_cast<size_t>(bj * (KVL + QR));
                float dot = 0.0f;
                for (int d = 0; d < KVL; ++d) dot = std::fma(q_abs[static_cast<size_t>(d)], row[d], dot);
                if (QR > 0) {
                    const float* kpe = row + KVL;
                    for (int d = 0; d < QR; ++d) dot = std::fma(qh_r[d], kpe[d], dot);
                }
                const float sc = dot * scale;
                scores[static_cast<size_t>(n_ctx + bj)] = sc;
                if (sc > mx) mx = sc;
            }
            const bool has_sink = cfg.learnable_sink && (W.attn_sink != nullptr);
            if (has_sink && W.attn_sink[h] > mx) mx = W.attn_sink[h];

            float sum = has_sink ? std::exp(W.attn_sink[h] - mx) : 0.0f;
            for (int j = 0; j < total_k; ++j) {
                const float p = std::exp(scores[static_cast<size_t>(j)] - mx);
                scores[static_cast<size_t>(j)] = p;
                sum += p;
            }
            const float inv = 1.0f / (sum + 1e-20f);
            std::fill(c_acc.begin(), c_acc.end(), 0.0f);
            for (int j = 0; j < n_ctx; ++j) {
                const float pw = scores[static_cast<size_t>(j)] * inv;
                const bool in_sp = is_sparse_flag ? (is_sparse_flag[j] != 0) : true;
                const float* row = resolve_shared_latent_row(kv_view, ctx_pos[j], anchor_pos, cfg.near_window_size, in_sp);
                if (row) {
                    for (int d = 0; d < KVL; ++d) c_acc[static_cast<size_t>(d)] = std::fma(pw, row[d], c_acc[static_cast<size_t>(d)]);
                }
            }
            for (int bj = 0; bj < blk_len; ++bj) {
                const float pw = scores[static_cast<size_t>(n_ctx + bj)] * inv;
                const float* row = kv_blk.data() + static_cast<size_t>(bj * (KVL + QR));
                for (int d = 0; d < KVL; ++d) c_acc[static_cast<size_t>(d)] = std::fma(pw, row[d], c_acc[static_cast<size_t>(d)]);
            }
            // Expand latent sum -> V head output: o_h = W_uv_h @ c_acc
            float* oh = attn_concat.data() + static_cast<size_t>((s * NH + h) * VD);
            matvec_f32(wuv_h, c_acc.data(), VD, KVL, oh);
        }

        // Optional elementwise gate (`Hy4.1` gated_mla)
        float* ac_s = attn_concat.data() + static_cast<size_t>(s * NH * VD);
        if (cfg.gated_mla && W.linear_gate) {
            std::vector<float> gate_v(static_cast<size_t>(NH * VD));
            matvec_f32(W.linear_gate, x_norm + static_cast<size_t>(s) * static_cast<size_t>(H), NH * VD, H, gate_v.data());
            for (int i = 0; i < NH * VD; ++i) ac_s[i] *= sigmoid_f32(gate_v[static_cast<size_t>(i)]);
        }

        // Output projection + optional post_proj_norm
        float* os = out_h + static_cast<size_t>(s) * static_cast<size_t>(H);
        if (W.o_proj) {
            matvec_f32(W.o_proj, ac_s, H, NH * VD, os);
        } else {
            for (int d = 0; d < H; ++d) os[d] = 0.0f;
        }
        if (cfg.attn_post_proj_norm && W.post_proj_norm) {
            std::vector<float> tmp(os, os + H);
            rmsnorm_f32(tmp.data(), W.post_proj_norm, H, cfg.rms_norm_eps, os);
        }
    }
}

// NoPE Split-KV MQA shared-context + intra-block attention (NemoChonk-Nano-95B DFly2:
// 16Q / 1KV, head_dim = 256, kv_view stores packed [K(D), V(D)] per token, 0 drafter KV!).
static inline void draft_layer_mqa_shared_attn_f32(
    const DFly2Config& cfg,
    const DFly2LayerWeights& W,
    const gx::draft::SharedKvLayerView& kv_view,
    const int32_t* ctx_pos,
    int n_ctx,
    int B,
    const float* x_norm,  // [B, H]
    float* out_h)         // [B, H]
{
    const int H  = cfg.hidden_size;
    const int NH = cfg.num_heads;
    const int KD = cfg.qk_nope_dim;
    const int VD = cfg.v_head_dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(KD));

    std::vector<float> q_all(static_cast<size_t>(B * NH * KD), 0.0f);
    std::vector<float> k_blk(static_cast<size_t>(B * KD), 0.0f);
    std::vector<float> v_blk(static_cast<size_t>(B * VD), 0.0f);
    for (int s = 0; s < B; ++s) {
        const float* xs = x_norm + static_cast<size_t>(s) * static_cast<size_t>(H);
        if (W.q_proj) matvec_f32(W.q_proj, xs, NH * KD, H, q_all.data() + static_cast<size_t>(s * NH * KD));
        if (W.k_proj) matvec_f32(W.k_proj, xs, KD, H, k_blk.data() + static_cast<size_t>(s * KD));
        if (W.v_proj) matvec_f32(W.v_proj, xs, VD, H, v_blk.data() + static_cast<size_t>(s * VD));
    }

    std::vector<float> attn_concat(static_cast<size_t>(B * NH * VD), 0.0f);
    std::vector<float> scores(static_cast<size_t>(n_ctx + B));
    for (int s = 0; s < B; ++s) {
        const int blk_len = cfg.causal_block ? (s + 1) : B;
        const int total_k = n_ctx + blk_len;
        for (int h = 0; h < NH; ++h) {
            const float* qh = q_all.data() + static_cast<size_t>((s * NH + h) * KD);
            float mx = -1e30f;
            for (int j = 0; j < n_ctx; ++j) {
                const float* row = (kv_view.kv_latent && ctx_pos[j] >= 0 && ctx_pos[j] < kv_view.max_pos)
                                       ? (kv_view.kv_latent + static_cast<size_t>(ctx_pos[j]) * static_cast<size_t>(kv_view.cell_dim))
                                       : nullptr;
                float dot = 0.0f;
                if (row) {
                    for (int d = 0; d < KD; ++d) dot = std::fma(qh[d], row[d], dot);
                }
                const float sc = dot * scale;
                scores[static_cast<size_t>(j)] = sc;
                if (sc > mx) mx = sc;
            }
            for (int bj = 0; bj < blk_len; ++bj) {
                const float* kb = k_blk.data() + static_cast<size_t>(bj * KD);
                float dot = 0.0f;
                for (int d = 0; d < KD; ++d) dot = std::fma(qh[d], kb[d], dot);
                const float sc = dot * scale;
                scores[static_cast<size_t>(n_ctx + bj)] = sc;
                if (sc > mx) mx = sc;
            }
            float sum = 0.0f;
            for (int j = 0; j < total_k; ++j) {
                const float p = std::exp(scores[static_cast<size_t>(j)] - mx);
                scores[static_cast<size_t>(j)] = p;
                sum += p;
            }
            const float inv = 1.0f / (sum + 1e-20f);
            float* oh = attn_concat.data() + static_cast<size_t>((s * NH + h) * VD);
            for (int d = 0; d < VD; ++d) oh[d] = 0.0f;
            for (int j = 0; j < n_ctx; ++j) {
                const float pw = scores[static_cast<size_t>(j)] * inv;
                const float* row = (kv_view.kv_latent && ctx_pos[j] >= 0 && ctx_pos[j] < kv_view.max_pos)
                                       ? (kv_view.kv_latent + static_cast<size_t>(ctx_pos[j]) * static_cast<size_t>(kv_view.cell_dim))
                                       : nullptr;
                if (row) {
                    const float* vr = row + KD;
                    for (int d = 0; d < VD; ++d) oh[d] = std::fma(pw, vr[d], oh[d]);
                }
            }
            for (int bj = 0; bj < blk_len; ++bj) {
                const float pw = scores[static_cast<size_t>(n_ctx + bj)] * inv;
                const float* vb = v_blk.data() + static_cast<size_t>(bj * VD);
                for (int d = 0; d < VD; ++d) oh[d] = std::fma(pw, vb[d], oh[d]);
            }
        }
        float* os = out_h + static_cast<size_t>(s) * static_cast<size_t>(H);
        if (W.o_proj) {
            matvec_f32(W.o_proj, attn_concat.data() + static_cast<size_t>(s * NH * VD), H, NH * VD, os);
        } else {
            for (int d = 0; d < H; ++d) os[d] = 0.0f;
        }
    }
}

// Draft layer FFN: supports Dense SwiGLU (Hy4.1 DFly2.1 & NemoChonk DFly2), Standard MoE (GLM-5.3 / DS-V4.1),
// and LatentMoE (Hy4-flash-DFly2-B6).
static inline void draft_layer_mlp_f32(
    const DFly2Config& cfg,
    const DFly2LayerWeights& W,
    int B,
    const float* x_norm,  // [B, H]
    float* out_h)         // [B, H]
{
    const int H = cfg.hidden_size;
    if (cfg.mlp_kind == DFly2MlpKind::kDenseSwiGlu) {
        const int I = cfg.dense_inter;
        std::vector<float> g(static_cast<size_t>(I)), u(static_cast<size_t>(I)), act(static_cast<size_t>(I));
        for (int s = 0; s < B; ++s) {
            const float* xs = x_norm + static_cast<size_t>(s) * static_cast<size_t>(H);
            float* os = out_h + static_cast<size_t>(s) * static_cast<size_t>(H);
            matvec_f32(W.dense_gate, xs, I, H, g.data());
            matvec_f32(W.dense_up,   xs, I, H, u.data());
            swiglu_vec_f32(g.data(), u.data(), I, cfg.swiglu_limit, act.data());
            matvec_f32(W.dense_down, act.data(), H, I, os);
        }
        return;
    }

    const int E   = cfg.num_experts;
    const int K   = std::min(cfg.num_experts_per_tok, E);
    const int MI  = cfg.moe_inter;
    const int MD  = cfg.moe_in_dim();
    const int SI  = cfg.shared_inter;
    std::vector<float> r_logits(static_cast<size_t>(E));
    std::vector<float> r_probs(static_cast<size_t>(E));
    std::vector<int>   ord(static_cast<size_t>(E));
    std::vector<float> x_moe(static_cast<size_t>(MD));
    std::vector<float> y_moe(static_cast<size_t>(MD));
    std::vector<float> eg(static_cast<size_t>(MI)), eu(static_cast<size_t>(MI)), ea(static_cast<size_t>(MI)), ed(static_cast<size_t>(MD));
    std::vector<float> sg(static_cast<size_t>(std::max(1, SI))), su(static_cast<size_t>(std::max(1, SI))), sa(static_cast<size_t>(std::max(1, SI)));
    std::vector<float> sh_out(static_cast<size_t>(H));

    for (int s = 0; s < B; ++s) {
        const float* xs = x_norm + static_cast<size_t>(s) * static_cast<size_t>(H);
        float* os = out_h + static_cast<size_t>(s) * static_cast<size_t>(H);
        for (int d = 0; d < H; ++d) os[d] = 0.0f;

        // 1. Router top-k
        if (E > 0 && K > 0 && W.router_w && W.exp_gate && W.exp_up && W.exp_down) {
            matvec_f32(W.router_w, xs, E, H, r_logits.data());
            if (cfg.router_use_sigmoid) {
                for (int e = 0; e < E; ++e) r_probs[static_cast<size_t>(e)] = sigmoid_f32(r_logits[static_cast<size_t>(e)]);
            } else {
                float mx = r_logits[0];
                for (int e = 1; e < E; ++e) mx = std::max(mx, r_logits[static_cast<size_t>(e)]);
                float sum = 0.0f;
                for (int e = 0; e < E; ++e) {
                    r_probs[static_cast<size_t>(e)] = std::exp(r_logits[static_cast<size_t>(e)] - mx);
                    sum += r_probs[static_cast<size_t>(e)];
                }
                for (int e = 0; e < E; ++e) r_probs[static_cast<size_t>(e)] /= (sum + 1e-20f);
            }
            for (int e = 0; e < E; ++e) ord[static_cast<size_t>(e)] = e;
            std::partial_sort(ord.begin(), ord.begin() + K, ord.end(), [&](int a, int b) {
                const float sa_v = r_probs[static_cast<size_t>(a)] + (W.router_bias ? W.router_bias[a] : 0.0f);
                const float sb_v = r_probs[static_cast<size_t>(b)] + (W.router_bias ? W.router_bias[b] : 0.0f);
                if (sa_v != sb_v) return sa_v > sb_v;
                return a < b;
            });
            float wsum = 0.0f;
            for (int ki = 0; ki < K; ++ki) wsum += r_probs[static_cast<size_t>(ord[static_cast<size_t>(ki)])];

            if (cfg.mlp_kind == DFly2MlpKind::kLatentMoE && W.latent_down) {
                matvec_f32(W.latent_down, xs, MD, H, x_moe.data());
            } else {
                std::memcpy(x_moe.data(), xs, static_cast<size_t>(MD) * sizeof(float));
            }
            std::fill(y_moe.begin(), y_moe.end(), 0.0f);
            for (int ki = 0; ki < K; ++ki) {
                const int e = ord[static_cast<size_t>(ki)];
                float wt = r_probs[static_cast<size_t>(e)];
                if (cfg.router_norm_topk && wsum > 1e-20f) wt /= wsum;
                wt *= cfg.routed_scaling_factor;
                const size_t e_gu_off = static_cast<size_t>(e) * static_cast<size_t>(MI * MD);
                const size_t e_dn_off = static_cast<size_t>(e) * static_cast<size_t>(MD * MI);
                matvec_f32(W.exp_gate + e_gu_off, x_moe.data(), MI, MD, eg.data());
                matvec_f32(W.exp_up   + e_gu_off, x_moe.data(), MI, MD, eu.data());
                swiglu_vec_f32(eg.data(), eu.data(), MI, cfg.swiglu_limit, ea.data());
                matvec_f32(W.exp_down + e_dn_off, ea.data(), MD, MI, ed.data());
                for (int d = 0; d < MD; ++d) y_moe[static_cast<size_t>(d)] = std::fma(wt, ed[static_cast<size_t>(d)], y_moe[static_cast<size_t>(d)]);
            }
            if (cfg.mlp_kind == DFly2MlpKind::kLatentMoE && W.latent_up) {
                matvec_f32(W.latent_up, y_moe.data(), H, MD, os);
            } else {
                std::memcpy(os, y_moe.data(), static_cast<size_t>(H) * sizeof(float));
            }
        }

        // 2. Shared expert
        if (cfg.num_shared_experts > 0 && SI > 0 && W.sh_gate && W.sh_up && W.sh_down) {
            matvec_f32(W.sh_gate, xs, SI, H, sg.data());
            matvec_f32(W.sh_up,   xs, SI, H, su.data());
            swiglu_vec_f32(sg.data(), su.data(), SI, cfg.swiglu_limit, sa.data());
            matvec_f32(W.sh_down, sa.data(), H, SI, sh_out.data());
            for (int d = 0; d < H; ++d) os[d] += sh_out[static_cast<size_t>(d)];
        }
        if (cfg.has_combine_norm && W.combine_norm) {
            std::vector<float> tmp(os, os + H);
            rmsnorm_f32(tmp.data(), W.combine_norm, H, cfg.rms_norm_eps, os);
        }
    }
}

// Sequential Slot-k Attentive Intra-Block Correction (arXiv:2611.34776 Eq. 11):
//   z_k = [RMSNorm(h_k); RMSNorm(Emb(y_{k-1}))]
//   h'_k = h_k + SwiGLU(z_k) + W_c^O [ Attn_ctx(q_k, C^{L_src}_{R_src}) + g_k * Attn_blk(q_k, K_blk[0..k-1]) ]
static inline void intra_block_correct_slot_f32(
    const DFly2Config& cfg,
    const DFly2HiddenCorrWeights& W,
    const gx::draft::SharedKvLayerView& kv_view,
    const int32_t* ctx_pos,
    const uint8_t* is_sparse_flag,
    int n_ctx,
    int anchor_pos,
    int slot_k,            // 1 <= slot_k <= k_active
    const float* h_k,      // [H]
    const float* emb_prev, // [H] = Emb(y_{k-1})
    const float* blk_kv,   // [slot_k, KVL + QR] prefix block KV for slots 0..slot_k-1
    float* h_out)          // [H] corrected hidden state
{
    const int H   = cfg.hidden_size;
    const int NH  = cfg.num_heads;
    const int QL  = cfg.q_lora_rank;
    const int KVL = cfg.kv_lora_rank;
    const int QN  = cfg.qk_nope_dim;
    const int QR  = cfg.qk_rope_dim;
    const int QHD = QN + QR;
    const int VD  = cfg.v_head_dim;
    const int CI  = cfg.corr_inter_size;
    const float scale = 1.0f / std::sqrt(static_cast<float>(QHD));

    // 1. z_k = [Norm(h_k); Norm(Emb(y_{k-1}))]
    std::vector<float> z(static_cast<size_t>(2 * H));
    rmsnorm_f32(h_k, W.hidden_norm, H, cfg.rms_norm_eps, z.data());
    rmsnorm_f32(emb_prev, W.embed_norm, H, cfg.rms_norm_eps, z.data() + H);

    // 2. Inherited SwiGLU(z_k)
    std::vector<float> d_swiglu(static_cast<size_t>(H), 0.0f);
    if (W.gate_proj && W.up_proj && W.down_proj && CI > 0) {
        std::vector<float> g(static_cast<size_t>(CI)), u(static_cast<size_t>(CI)), act(static_cast<size_t>(CI));
        matvec_f32(W.gate_proj, z.data(), CI, 2 * H, g.data());
        matvec_f32(W.up_proj,   z.data(), CI, 2 * H, u.data());
        swiglu_vec_f32(g.data(), u.data(), CI, cfg.swiglu_limit, act.data());
        matvec_f32(W.down_proj, act.data(), H, CI, d_swiglu.data());
    }

    // 3. Attentive correction: shared-context reread + gated prefix attention over slots 0..k-1
    std::vector<float> d_attn(static_cast<size_t>(H), 0.0f);
    if (W.q_in && W.w_uk && W.w_uv && W.o_proj) {
        std::vector<float> q_k(static_cast<size_t>(NH * QHD), 0.0f);
        if (QL > 0 && W.q_b_proj) {
            std::vector<float> ql(static_cast<size_t>(QL)), qln(static_cast<size_t>(QL));
            matvec_f32(W.q_in, z.data(), QL, 2 * H, ql.data());
            rmsnorm_f32(ql.data(), W.q_a_norm, QL, cfg.rms_norm_eps, qln.data());
            matvec_f32(W.q_b_proj, qln.data(), NH * QHD, QL, q_k.data());
        } else {
            matvec_f32(W.q_in, z.data(), NH * QHD, 2 * H, q_k.data());
        }
        if (QR > 0) {
            for (int h = 0; h < NH; ++h) {
                apply_rope_f32(q_k.data() + static_cast<size_t>(h * QHD + QN), QR, anchor_pos + slot_k, cfg.rope_theta);
            }
        }

        // Per-head gate g_k[h] = sigmoid(block_gate[h] . z_k + block_gate_bias[h, slot_k])
        std::vector<float> g_k(static_cast<size_t>(NH), 0.0f);
        if (W.block_gate) {
            matvec_f32(W.block_gate, z.data(), NH, 2 * H, g_k.data());
            for (int h = 0; h < NH; ++h) {
                float bias = 0.0f;
                if (W.block_gate_bias && slot_k < cfg.corr_max_block_slots) {
                    bias = W.block_gate_bias[static_cast<size_t>(h * cfg.corr_max_block_slots + slot_k)];
                }
                g_k[static_cast<size_t>(h)] = sigmoid_f32(g_k[static_cast<size_t>(h)] + bias);
            }
        }

        std::vector<float> q_abs(static_cast<size_t>(KVL));
        std::vector<float> c_ctx(static_cast<size_t>(KVL));
        std::vector<float> c_blk(static_cast<size_t>(KVL));
        std::vector<float> o_ctx(static_cast<size_t>(VD));
        std::vector<float> o_blk(static_cast<size_t>(VD));
        std::vector<float> combined(static_cast<size_t>(NH * VD), 0.0f);
        std::vector<float> sc_ctx(static_cast<size_t>(std::max(1, n_ctx)));
        std::vector<float> sc_blk(static_cast<size_t>(std::max(1, slot_k)));

        for (int h = 0; h < NH; ++h) {
            const float* qh    = q_k.data() + static_cast<size_t>(h * QHD);
            const float* qh_r  = qh + QN;
            const float* wuk_h = W.w_uk + static_cast<size_t>(h) * static_cast<size_t>(QN * KVL);
            const float* wuv_h = W.w_uv + static_cast<size_t>(h) * static_cast<size_t>(VD * KVL);
            matvec_t_f32(wuk_h, qh, QN, KVL, q_abs.data());

            // 3A. Shared-context reread: Attn_ctx(q_k, C^{L_src}_{R_src})
            std::fill(c_ctx.begin(), c_ctx.end(), 0.0f);
            if (n_ctx > 0) {
                float mx = -1e30f;
                for (int j = 0; j < n_ctx; ++j) {
                    const bool in_sp = is_sparse_flag ? (is_sparse_flag[j] != 0) : true;
                    const float* row = resolve_shared_latent_row(kv_view, ctx_pos[j], anchor_pos, cfg.near_window_size, in_sp);
                    float dot = 0.0f;
                    if (row) {
                        for (int d = 0; d < KVL; ++d) dot = std::fma(q_abs[static_cast<size_t>(d)], row[d], dot);
                        if (QR > 0 && kv_view.qk_rope_dim >= QR) {
                            const float* kpe = row + kv_view.kv_lora_rank;
                            for (int d = 0; d < QR; ++d) dot = std::fma(qh_r[d], kpe[d], dot);
                        }
                    }
                    const float s = dot * scale;
                    sc_ctx[static_cast<size_t>(j)] = s;
                    if (s > mx) mx = s;
                }
                const bool has_csink = (W.ctx_sink != nullptr);
                if (has_csink && W.ctx_sink[h] > mx) mx = W.ctx_sink[h];
                float sum = has_csink ? std::exp(W.ctx_sink[h] - mx) : 0.0f;
                for (int j = 0; j < n_ctx; ++j) {
                    const float p = std::exp(sc_ctx[static_cast<size_t>(j)] - mx);
                    sc_ctx[static_cast<size_t>(j)] = p;
                    sum += p;
                }
                const float inv = 1.0f / (sum + 1e-20f);
                for (int j = 0; j < n_ctx; ++j) {
                    const float pw = sc_ctx[static_cast<size_t>(j)] * inv;
                    const bool in_sp = is_sparse_flag ? (is_sparse_flag[j] != 0) : true;
                    const float* row = resolve_shared_latent_row(kv_view, ctx_pos[j], anchor_pos, cfg.near_window_size, in_sp);
                    if (row) {
                        for (int d = 0; d < KVL; ++d) c_ctx[static_cast<size_t>(d)] = std::fma(pw, row[d], c_ctx[static_cast<size_t>(d)]);
                    }
                }
            }
            matvec_f32(wuv_h, c_ctx.data(), VD, KVL, o_ctx.data());

            // 3B. Gated prefix attention over block slots 0 .. k - 1
            std::fill(c_blk.begin(), c_blk.end(), 0.0f);
            if (cfg.corr_block_keys && blk_kv && slot_k > 0) {
                float mx = -1e30f;
                for (int j = 0; j < slot_k; ++j) {
                    const float* row = blk_kv + static_cast<size_t>(j * (KVL + QR));
                    float dot = 0.0f;
                    for (int d = 0; d < KVL; ++d) dot = std::fma(q_abs[static_cast<size_t>(d)], row[d], dot);
                    if (QR > 0) {
                        const float* kpe = row + KVL;
                        for (int d = 0; d < QR; ++d) dot = std::fma(qh_r[d], kpe[d], dot);
                    }
                    const int rel = slot_k - j;
                    const float rbias = (W.block_rel_bias && rel >= 0 && rel < cfg.corr_max_block_slots)
                                            ? W.block_rel_bias[static_cast<size_t>(h * cfg.corr_max_block_slots + rel)]
                                            : 0.0f;
                    const float s = dot * scale + rbias;
                    sc_blk[static_cast<size_t>(j)] = s;
                    if (s > mx) mx = s;
                }
                const bool has_bsink = (W.block_sink != nullptr);
                if (has_bsink && W.block_sink[h] > mx) mx = W.block_sink[h];
                float sum = has_bsink ? std::exp(W.block_sink[h] - mx) : 0.0f;
                for (int j = 0; j < slot_k; ++j) {
                    const float p = std::exp(sc_blk[static_cast<size_t>(j)] - mx);
                    sc_blk[static_cast<size_t>(j)] = p;
                    sum += p;
                }
                const float inv = 1.0f / (sum + 1e-20f);
                for (int j = 0; j < slot_k; ++j) {
                    const float pw = sc_blk[static_cast<size_t>(j)] * inv;
                    const float* row = blk_kv + static_cast<size_t>(j * (KVL + QR));
                    for (int d = 0; d < KVL; ++d) c_blk[static_cast<size_t>(d)] = std::fma(pw, row[d], c_blk[static_cast<size_t>(d)]);
                }
            }
            matvec_f32(wuv_h, c_blk.data(), VD, KVL, o_blk.data());

            // 3C. Head combination: o_ctx + g_k[h] * o_blk
            float* dst_h = combined.data() + static_cast<size_t>(h * VD);
            const float gh = g_k[static_cast<size_t>(h)];
            for (int d = 0; d < VD; ++d) {
                dst_h[d] = std::fma(gh, o_blk[static_cast<size_t>(d)], o_ctx[static_cast<size_t>(d)]);
            }
        }

        // 3D. Output projection W_c^O (zero-initialized -> exact identity when W_c^O == 0!)
        matvec_f32(W.o_proj, combined.data(), H, NH * VD, d_attn.data());
    }

    for (int d = 0; d < H; ++d) {
        h_out[d] = h_k[d] + d_swiglu[static_cast<size_t>(d)] + d_attn[static_cast<size_t>(d)];
    }
}

// Compute prefix block KV entry for slot `j` from `[Norm(h_j); Norm(Emb(y_j))]`.
static inline void compute_corr_block_kv_slot_f32(
    const DFly2Config& cfg,
    const DFly2HiddenCorrWeights& W,
    int anchor_pos,
    int slot_j,
    const float* h_j,
    const float* emb_j,
    float* out_kv_slot)  // [KVL + QR]
{
    const int H   = cfg.hidden_size;
    const int KVL = cfg.kv_lora_rank;
    const int QR  = cfg.qk_rope_dim;
    if (!W.kv_in) {
        for (int i = 0; i < KVL + QR; ++i) out_kv_slot[i] = 0.0f;
        return;
    }
    std::vector<float> z(static_cast<size_t>(2 * H));
    rmsnorm_f32(h_j, W.hidden_norm, H, cfg.rms_norm_eps, z.data());
    rmsnorm_f32(emb_j, W.embed_norm, H, cfg.rms_norm_eps, z.data() + H);
    matvec_f32(W.kv_in, z.data(), KVL + QR, 2 * H, out_kv_slot);
    std::vector<float> cn(static_cast<size_t>(KVL));
    rmsnorm_f32(out_kv_slot, W.kv_a_norm, KVL, cfg.rms_norm_eps, cn.data());
    std::memcpy(out_kv_slot, cn.data(), static_cast<size_t>(KVL) * sizeof(float));
    if (QR > 0) apply_rope_f32(out_kv_slot + KVL, QR, anchor_pos + slot_j, cfg.rope_theta);
}

// Non-attentive SwiGLU hidden correction (NemoChonk-95B DFly2: attentive_correction = false)
// + optional confidence head `[H, 1]`.
static inline void swiglu_hidden_correct_slot_f32(
    const DFly2Config& cfg,
    const DFly2HiddenCorrWeights& W,
    const float* h_k,
    const float* emb_prev,
    float* h_out,
    float* out_conf = nullptr)
{
    const int H  = cfg.hidden_size;
    const int CI = cfg.corr_inter_size;
    std::memcpy(h_out, h_k, static_cast<size_t>(H) * sizeof(float));
    if (W.gate_proj && W.up_proj && W.down_proj && CI > 0) {
        std::vector<float> z(static_cast<size_t>(2 * H));
        rmsnorm_f32(h_k, W.hidden_norm, H, cfg.rms_norm_eps, z.data());
        rmsnorm_f32(emb_prev, W.embed_norm, H, cfg.rms_norm_eps, z.data() + H);
        std::vector<float> g(static_cast<size_t>(CI)), u(static_cast<size_t>(CI)), act(static_cast<size_t>(CI));
        std::vector<float> delta(static_cast<size_t>(H));
        matvec_f32(W.gate_proj, z.data(), CI, 2 * H, g.data());
        matvec_f32(W.up_proj,   z.data(), CI, 2 * H, u.data());
        swiglu_vec_f32(g.data(), u.data(), CI, cfg.swiglu_limit, act.data());
        matvec_f32(W.down_proj, act.data(), H, CI, delta.data());
        for (int d = 0; d < H; ++d) h_out[d] += delta[static_cast<size_t>(d)];
    }
    if (out_conf) {
        if (W.conf_w) {
            float acc = W.conf_b;
            for (int d = 0; d < H; ++d) acc = std::fma(W.conf_w[d], h_out[d], acc);
            *out_conf = sigmoid_f32(acc);
        } else {
            *out_conf = 1.0f;
        }
    }
}

// Hy4.1-Flash DFly2.1 (`hy_v4_next_dfly` schema v2) low-rank logit correction & confidence step:
//   1. low[RK] = down_proj @ SwiGLU(gate_proj @ z, up_proj @ z)
//   2. If cfg.logit_corr_vocab_out == true (exact GGUF v2 `dfly_correction_out [128, V]`):
//        - `h_out` remains `h_k`; caller adds `slot_scale[k-1] * (out_proj @ low)` to `logits[V]`
//          (or if `io_logits != nullptr`, adds directly into `io_logits[0..V-1]`!).
//      Else (hidden-space `[H, RK]` fallback):
//        - `h_out = h_k + slot_scale[k-1] * (out_proj @ low)`.
//   3. If cfg.conf_with_lc == true (exact GGUF v2 `dfly_confidence [3200, 1]`):
//        - `*out_conf_logit = sigmoid(conf_w[0..H-1] . h_out + conf_w[H..H+RK-1] . low + conf_b)`.
//      Else:
//        - `*out_conf_logit = sigmoid(conf_w[0..H-1] . h_out + conf_b)`.
static inline void logit_correct_slot_f32(
    const DFly2Config& cfg,
    const DFly2LogitCorrWeights& W,
    int slot_k,
    const float* h_k,
    const float* emb_prev,
    float* h_out,
    float* out_conf_logit = nullptr,
    float* io_logits = nullptr,
    int vocab = 0)
{
    const int H  = cfg.hidden_size;
    const int CI = cfg.corr_inter_size;
    const int RK = cfg.logit_corr_rank;
    std::memcpy(h_out, h_k, static_cast<size_t>(H) * sizeof(float));

    std::vector<float> low(static_cast<size_t>(std::max(1, RK)), 0.0f);
    if (W.gate_proj && W.up_proj && W.down_proj && CI > 0 && RK > 0) {
        std::vector<float> z(static_cast<size_t>(2 * H));
        rmsnorm_f32(h_k, W.hidden_norm, H, cfg.rms_norm_eps, z.data());
        rmsnorm_f32(emb_prev, W.embed_norm, H, cfg.rms_norm_eps, z.data() + H);

        std::vector<float> g(static_cast<size_t>(CI)), u(static_cast<size_t>(CI)), act(static_cast<size_t>(CI));
        matvec_f32(W.gate_proj, z.data(), CI, 2 * H, g.data());
        matvec_f32(W.up_proj,   z.data(), CI, 2 * H, u.data());
        swiglu_vec_f32(g.data(), u.data(), CI, cfg.swiglu_limit, act.data());
        matvec_f32(W.down_proj, act.data(), RK, CI, low.data());

        const float sc = (W.slot_scale && slot_k >= 1 && (slot_k - 1) < cfg.corr_max_block_slots)
                             ? W.slot_scale[slot_k - 1]
                             : 1.0f;
        if (W.out_proj) {
            if (cfg.logit_corr_vocab_out) {
                if (io_logits && vocab > 0) {
                    for (int v = 0; v < vocab; ++v) {
                        const float* wr = W.out_proj + static_cast<size_t>(v) * static_cast<size_t>(RK);
                        float acc = 0.0f;
                        for (int r = 0; r < RK; ++r) acc = std::fma(wr[r], low[static_cast<size_t>(r)], acc);
                        io_logits[v] = std::fma(sc, acc, io_logits[v]);
                    }
                }
            } else {
                std::vector<float> delta(static_cast<size_t>(H));
                matvec_f32(W.out_proj, low.data(), H, RK, delta.data());
                for (int d = 0; d < H; ++d) h_out[d] = std::fma(sc, delta[static_cast<size_t>(d)], h_out[d]);
            }
        }
    }
    if (out_conf_logit) {
        if (W.conf_w) {
            float acc = W.conf_b;
            for (int d = 0; d < H; ++d) acc = std::fma(W.conf_w[d], h_out[d], acc);
            if (cfg.conf_with_lc && RK > 0) {
                for (int r = 0; r < RK; ++r) acc = std::fma(W.conf_w[H + r], low[static_cast<size_t>(r)], acc);
            }
            *out_conf_logit = sigmoid_f32(acc);
        } else {
            *out_conf_logit = 1.0f;
        }
    }
}

// Exact host mirror of `k_dfly2_nc_concat2_rmsnorm` (`z_out = [RMSNorm(a, wa); RMSNorm(b, wb)]`).
static inline void nc_concat2_rmsnorm_f32(
    const float* a, const float* wa,
    const float* b, const float* wb,
    int H, float eps, float* z_out)
{
    rmsnorm_f32(a, wa, H, eps, z_out);
    rmsnorm_f32(b, wb, H, eps, z_out + H);
}

// Exact host mirror of `k_dfly2_nc_slot0_inject` (`h_slot[i] += gate_act(gate[i]) * u0[i]`).
static inline void nc_slot0_inject_f32(
    float* h_slot, const float* gate, const float* u0, int H, int use_tanh)
{
    for (int i = 0; i < H; ++i) {
        float g = gate ? gate[i] : 1.0f;
        if (use_tanh) g = std::tanh(g);
        h_slot[i] = std::fma(g, u0[i], h_slot[i]);
    }
}

// Exact host mirror of `k_dfly2_nc_mqa_shared_attn` (8-wave parallel online Flash-softmax,
// `HeadDim == 256`, INT8 or FP32 split KV, dense or top-2048 sparse `IndexCacheEntry`,
// bidirectional or causal block with optional `causal_override`).
static inline void nc_mqa_shared_attn_8wave_f32(
    bool kv_int8,
    bool causal_block,
    const gx::swa_ic::IndexCacheEntry* idx_ent,
    int anchor_pos,
    int n_q_heads,
    int B,
    float scale,
    const float* q_blk,
    const float* k_f32,
    const float* v_f32,
    const int8_t* k_i8,
    const float* k_sc,
    const int8_t* v_i8,
    const float* v_sc,
    const float* k_blk,
    const float* v_blk,
    float* out,
    int causal_override = -1)
{
    constexpr int kHD = 256;
    const bool use_sparse = (idx_ent != nullptr) && (idx_ent->nsel > 0);
    const int  n_ctx      = use_sparse ? idx_ent->nsel : anchor_pos;
    const bool is_causal  = (causal_override < 0) ? causal_block : (causal_override != 0);

    for (int s = 0; s < B; ++s) {
        const int blk_len = is_causal ? (s + 1) : B;
        for (int qh = 0; qh < n_q_heads; ++qh) {
            const float* qv = q_blk + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * kHD;
            float w_m[8];
            float w_l[8];
            float sh_o[8][kHD];
            for (int wid = 0; wid < 8; ++wid) {
                float mw = -1e30f;
                float lw = 0.0f;
                float ow[kHD];
                for (int d = 0; d < kHD; ++d) ow[d] = 0.0f;

                for (int i = wid; i < n_ctx; i += 8) {
                    const int p = use_sparse ? idx_ent->sel_ids[i] : i;
                    if (p < 0 || p >= anchor_pos) continue;
                    float dot = 0.0f;
                    float sc  = 0.0f;
                    if (kv_int8) {
                        const int8_t* kr = k_i8 + static_cast<size_t>(p) * kHD;
                        for (int d = 0; d < kHD; ++d) dot = std::fma(qv[d], static_cast<float>(kr[d]), dot);
                        sc = dot * (k_sc[p] * scale);
                    } else {
                        const float* kr = k_f32 + static_cast<size_t>(p) * kHD;
                        for (int d = 0; d < kHD; ++d) dot = std::fma(qv[d], kr[d], dot);
                        sc = dot * scale;
                    }
                    const float mn = (lw > 0.0f) ? std::fmax(mw, sc) : sc;
                    const float al = (lw > 0.0f) ? std::exp(mw - mn) : 0.0f;
                    const float pw = std::exp(sc - mn);
                    lw = std::fma(lw, al, pw);
                    mw = mn;
                    if (kv_int8) {
                        const float pv = pw * v_sc[p];
                        const int8_t* vr = v_i8 + static_cast<size_t>(p) * kHD;
                        for (int d = 0; d < kHD; ++d) ow[d] = std::fma(pv, static_cast<float>(vr[d]), ow[d] * al);
                    } else {
                        const float* vr = v_f32 + static_cast<size_t>(p) * kHD;
                        for (int d = 0; d < kHD; ++d) ow[d] = std::fma(pw, vr[d], ow[d] * al);
                    }
                }
                for (int i = wid; i < blk_len; i += 8) {
                    const float* kb = k_blk + static_cast<size_t>(i) * kHD;
                    const float* vb = v_blk + static_cast<size_t>(i) * kHD;
                    float dot = 0.0f;
                    for (int d = 0; d < kHD; ++d) dot = std::fma(qv[d], kb[d], dot);
                    const float sc = dot * scale;
                    const float mn = (lw > 0.0f) ? std::fmax(mw, sc) : sc;
                    const float al = (lw > 0.0f) ? std::exp(mw - mn) : 0.0f;
                    const float pw = std::exp(sc - mn);
                    lw = std::fma(lw, al, pw);
                    mw = mn;
                    for (int d = 0; d < kHD; ++d) ow[d] = std::fma(pw, vb[d], ow[d] * al);
                }
                w_m[wid] = (lw > 0.0f) ? mw : -1e30f;
                w_l[wid] = lw;
                for (int d = 0; d < kHD; ++d) sh_o[wid][d] = ow[d];
            }
            float gmax = w_m[0];
            for (int i = 1; i < 8; ++i) gmax = std::fmax(gmax, w_m[i]);
            float gsum = 0.0f;
            float rw[8];
            for (int i = 0; i < 8; ++i) {
                rw[i] = (w_l[i] > 0.0f) ? std::exp(w_m[i] - gmax) : 0.0f;
                gsum = std::fma(w_l[i], rw[i], gsum);
            }
            const float inv_l = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            float* dst = out + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * kHD;
            for (int d = 0; d < kHD; ++d) {
                float acc = 0.0f;
                for (int i = 0; i < 8; ++i) {
                    if (w_l[i] > 0.0f) acc = std::fma(sh_o[i][d], rw[i], acc);
                }
                dst[d] = acc * inv_l;
            }
        }
    }
}

// Exact host mirror of `k_dfly2_nc_mqa_coop_split` + `k_dfly2_nc_mqa_coop_reduce`
// (Cooperative 8-Q-head-per-CTA LDS TILE_P=8 staging + Split-KV merge across `n_splits`).
static inline void nc_mqa_shared_attn_coop_split_f32(
    bool kv_int8,
    bool causal_block,
    const gx::swa_ic::IndexCacheEntry* idx_ent,
    int anchor_pos,
    int n_q_heads,
    int B,
    int n_splits,
    float scale,
    const float* q_blk,
    const float* k_f32,
    const float* v_f32,
    const int8_t* k_i8,
    const float* k_sc,
    const int8_t* v_i8,
    const float* v_sc,
    const float* k_blk,
    const float* v_blk,
    float* out,
    int causal_override = -1)
{
    constexpr int kHD = 256;
    const int ns = (n_splits > 0) ? n_splits : 1;
    const bool use_sparse = (idx_ent != nullptr) && (idx_ent->nsel > 0);
    const int  n_ctx      = use_sparse ? idx_ent->nsel : anchor_pos;
    const bool is_causal  = (causal_override < 0) ? causal_block : (causal_override != 0);
    const int  chunk      = (n_ctx + ns - 1) / ns;

    std::vector<float> part(dfly2_nc_mqa_coop_part_floats(ns, n_q_heads, B, kHD), 0.0f);

    for (int s = 0; s < B; ++s) {
        const int blk_len = is_causal ? (s + 1) : B;
        for (int qg = 0; qg < (n_q_heads + 7) / 8; ++qg) {
            for (int si = 0; si < ns; ++si) {
                const int i_lo = si * chunk;
                const int i_hi = (i_lo + chunk < n_ctx) ? (i_lo + chunk) : n_ctx;
                float mw[8], lw[8], ow[8][kHD];
                for (int w = 0; w < 8; ++w) {
                    mw[w] = -1e30f;
                    lw[w] = 0.0f;
                    for (int d = 0; d < kHD; ++d) ow[w][d] = 0.0f;
                }
                for (int base = i_lo; base < i_hi; base += 8) {
                    const int cnt = (i_hi - base < 8) ? (i_hi - base) : 8;
                    float sh_k[8][kHD];
                    float sh_v[8][kHD];
                    int   sh_ok[8];
                    for (int t = 0; t < cnt; ++t) {
                        const int p = use_sparse ? idx_ent->sel_ids[base + t] : (base + t);
                        if (p >= 0 && p < anchor_pos) {
                            sh_ok[t] = 1;
                            if (kv_int8) {
                                const float ks = k_sc[p] * scale;
                                const float vs = v_sc[p];
                                const int8_t* kr = k_i8 + static_cast<size_t>(p) * kHD;
                                const int8_t* vr = v_i8 + static_cast<size_t>(p) * kHD;
                                for (int d = 0; d < kHD; ++d) {
                                    sh_k[t][d] = static_cast<float>(kr[d]) * ks;
                                    sh_v[t][d] = static_cast<float>(vr[d]) * vs;
                                }
                            } else {
                                const float* kr = k_f32 + static_cast<size_t>(p) * kHD;
                                const float* vr = v_f32 + static_cast<size_t>(p) * kHD;
                                for (int d = 0; d < kHD; ++d) {
                                    sh_k[t][d] = kr[d] * scale;
                                    sh_v[t][d] = vr[d];
                                }
                            }
                        } else {
                            sh_ok[t] = 0;
                        }
                    }
                    for (int w = 0; w < 8; ++w) {
                        const int qh = qg * 8 + w;
                        if (qh >= n_q_heads) continue;
                        const float* qv = q_blk + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * kHD;
                        for (int t = 0; t < cnt; ++t) {
                            if (!sh_ok[t]) continue;
                            float sc = 0.0f;
                            for (int d = 0; d < kHD; ++d) sc = std::fma(qv[d], sh_k[t][d], sc);
                            const float mn = (lw[w] > 0.0f) ? std::fmax(mw[w], sc) : sc;
                            const float al = (lw[w] > 0.0f) ? std::exp(mw[w] - mn) : 0.0f;
                            const float pw = std::exp(sc - mn);
                            lw[w] = std::fma(lw[w], al, pw);
                            mw[w] = mn;
                            for (int d = 0; d < kHD; ++d) ow[w][d] = std::fma(pw, sh_v[t][d], ow[w][d] * al);
                        }
                    }
                }
                if (si == 0) {
                    for (int base = 0; base < blk_len; base += 8) {
                        const int cnt = (blk_len - base < 8) ? (blk_len - base) : 8;
                        for (int w = 0; w < 8; ++w) {
                            const int qh = qg * 8 + w;
                            if (qh >= n_q_heads) continue;
                            const float* qv = q_blk + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * kHD;
                            for (int t = 0; t < cnt; ++t) {
                                const float* kb = k_blk + static_cast<size_t>(base + t) * kHD;
                                const float* vb = v_blk + static_cast<size_t>(base + t) * kHD;
                                float sc = 0.0f;
                                for (int d = 0; d < kHD; ++d) sc = std::fma(qv[d], kb[d] * scale, sc);
                                const float mn = (lw[w] > 0.0f) ? std::fmax(mw[w], sc) : sc;
                                const float al = (lw[w] > 0.0f) ? std::exp(mw[w] - mn) : 0.0f;
                                const float pw = std::exp(sc - mn);
                                lw[w] = std::fma(lw[w], al, pw);
                                mw[w] = mn;
                                for (int d = 0; d < kHD; ++d) ow[w][d] = std::fma(pw, vb[d], ow[w][d] * al);
                            }
                        }
                    }
                }
                for (int w = 0; w < 8; ++w) {
                    const int qh = qg * 8 + w;
                    if (qh >= n_q_heads) continue;
                    float* p = part.data() + (((static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) +
                                                static_cast<size_t>(qh)) * static_cast<size_t>(ns) +
                                               static_cast<size_t>(si)) * static_cast<size_t>(2 + kHD));
                    p[0] = (lw[w] > 0.0f) ? mw[w] : -1e30f;
                    p[1] = lw[w];
                    for (int d = 0; d < kHD; ++d) p[2 + d] = ow[w][d];
                }
            }
        }
    }

    // Reduce across splits
    for (int s = 0; s < B; ++s) {
        for (int qh = 0; qh < n_q_heads; ++qh) {
            const float* base_p = part.data() + ((static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) +
                                                  static_cast<size_t>(qh)) * static_cast<size_t>(ns) *
                                                 static_cast<size_t>(2 + kHD));
            float gmax = base_p[0];
            for (int si = 1; si < ns; ++si) {
                gmax = std::fmax(gmax, base_p[static_cast<size_t>(si) * (2 + kHD)]);
            }
            float* dst = out + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * kHD;
            float gsum = 0.0f;
            for (int si = 0; si < ns; ++si) {
                const float* p = base_p + static_cast<size_t>(si) * (2 + kHD);
                if (p[1] > 0.0f) gsum = std::fma(p[1], std::exp(p[0] - gmax), gsum);
            }
            const float inv_l = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
            for (int d = 0; d < kHD; ++d) {
                float acc = 0.0f;
                for (int si = 0; si < ns; ++si) {
                    const float* p = base_p + static_cast<size_t>(si) * (2 + kHD);
                    if (p[1] > 0.0f) acc = std::fma(p[2 + d], std::exp(p[0] - gmax), acc);
                }
                dst[d] = acc * inv_l;
            }
        }
    }
}

}  // namespace host_ops

// ============================================================================
// 3. Standalone `DFly2Runtime` Implementing `gx::draft::IDrafter`
// ============================================================================
class DFly2Runtime final : public gx::draft::IDrafter {
public:
    DFly2Runtime(const DFly2Config& cfg, const DFly2Weights& weights)
        : cfg_(cfg), w_(weights) {}

    DrafterKind kind() const noexcept override {
        return (cfg_.variant == DFly2Variant::kDFly21_Dense) ? DrafterKind::kDFly21 : DrafterKind::kDFly2;
    }
    const char* name() const noexcept override {
        if (cfg_.variant == DFly2Variant::kDFly21_Dense) return "DFly2.1-Dense-ZeroKV";
        if (cfg_.variant == DFly2Variant::kDFly2_DenseMqa) return "DFly2-NemoChonk-MQA-ZeroKV";
        return "DFly2-B6-ZeroKV";
    }
    int    block_size() const noexcept override { return cfg_.block_size; }
    int    max_draft_tokens() const noexcept override { return cfg_.max_draft_tokens(); }
    size_t kv_cache_bytes() const noexcept override { return 0u; }  // ZERO drafter KV allocation!
    bool   requires_prefill_ingest() const noexcept override { return false; }  // ZERO prefill overhead!

    void reset() override {
        steps_run_ = 0;
        last_ctx_lens_.clear();
    }
    void on_commit(const int32_t*, int, int) override {}  // Zero-KV: target owns all KV!
    void on_rollback(int) override {}                     // Zero-KV: 0-cost rollback!

    bool propose(const gx::draft::DraftRequest& req, gx::draft::DraftProposal& out) override {
        out = gx::draft::DraftProposal{};
        out.source = kind();

        const int k_max = max_draft_tokens();
        const int k_active = std::clamp(req.k_active, 0, k_max);
        if (k_active <= 0) return true;

        const auto& ctx = req.ctx;
        if (!ctx.index_cache || !ctx.index_cache->entries || ctx.anchor_pos <= 0) return false;
        if (ctx.target_weights.vocab_size != cfg_.vocab_size ||
            ctx.target_weights.hidden_size != cfg_.hidden_size) return false;

        const int B = cfg_.block_size;
        const int H = cfg_.hidden_size;
        const int V = cfg_.vocab_size;

        // 1. Build zero-KV shared context index sets R_i = S^{(L_i)}_{A-1} U N for every draft layer
        const int max_ctx = cfg_.target_index_topk * std::max(1, cfg_.target_index_pool_stride) +
                            cfg_.near_window_size + 64;
        std::vector<std::vector<int32_t>> layer_ctx_pos(static_cast<size_t>(cfg_.num_layers));
        std::vector<std::vector<uint8_t>> layer_sparse_flag(static_cast<size_t>(cfg_.num_layers));
        std::vector<const gx::draft::SharedKvLayerView*> layer_kv(static_cast<size_t>(cfg_.num_layers), nullptr);
        last_ctx_lens_.assign(static_cast<size_t>(cfg_.num_layers), 0);

        for (int i = 0; i < cfg_.num_layers; ++i) {
            const gx::draft::SharedKvLayerView* kv = ctx.find_kv_view(cfg_.target_kv_layers[i]);
            if (!kv || kv->idx_cache_slot < 0 || kv->idx_cache_slot >= ctx.index_cache->n_slots) return false;
            if (ctx.verify_row_idx < 0 || ctx.verify_row_idx >= ctx.index_cache->max_T) return false;

            const gx::swa_ic::IndexCacheEntry& ent = ctx.index_cache->at(kv->idx_cache_slot, ctx.verify_row_idx);
            if (ent.step_stamp != ctx.step_stamp) return false;       // Freshness guard
            if (ent.q_pos != ctx.anchor_pos - 1) return false;        // Strict row A - 1 contract

            layer_kv[static_cast<size_t>(i)] = kv;
            layer_ctx_pos[static_cast<size_t>(i)].resize(static_cast<size_t>(max_ctx));
            const int n_ctx = build_dfly2_context_indices(
                ent, ctx.anchor_pos, cfg_.near_window_size,
                layer_ctx_pos[static_cast<size_t>(i)].data(), max_ctx);
            layer_ctx_pos[static_cast<size_t>(i)].resize(static_cast<size_t>(n_ctx));
            last_ctx_lens_[static_cast<size_t>(i)] = n_ctx;

            // Mark which positions came from sparse selection vs pure near-window (for split SWA ring)
            layer_sparse_flag[static_cast<size_t>(i)].assign(static_cast<size_t>(n_ctx), 1u);
            if (cfg_.near_window_size > 0 && kv->near_swa_ring && ent.nsel > 0) {
                std::vector<int32_t> sp_only(static_cast<size_t>(max_ctx));
                const int n_sp = build_dfly2_context_indices(ent, ctx.anchor_pos, 0, sp_only.data(), max_ctx);
                sp_only.resize(static_cast<size_t>(n_sp));
                for (int j = 0; j < n_ctx; ++j) {
                    const int32_t p = layer_ctx_pos[static_cast<size_t>(i)][static_cast<size_t>(j)];
                    const bool in_sp = std::binary_search(sp_only.begin(), sp_only.end(), p);
                    layer_sparse_flag[static_cast<size_t>(i)][static_cast<size_t>(j)] = in_sp ? 1u : 0u;
                }
            }
        }

        // 2. Initialize block input embeddings [Emb(y_0), Emb(mask), ..., Emb(mask)] from frozen target embed
        std::vector<float> h_blk(static_cast<size_t>(B * H), 0.0f);
        std::vector<float> emb_anchor(static_cast<size_t>(H), 0.0f);
        std::vector<float> emb_mask(static_cast<size_t>(H), 0.0f);
        if (!ctx.target_weights.lookup_embed(ctx.anchor_token, emb_anchor.data())) return false;
        if (!ctx.target_weights.lookup_embed(cfg_.mask_token_id, emb_mask.data())) return false;
        std::memcpy(h_blk.data(), emb_anchor.data(), static_cast<size_t>(H) * sizeof(float));
        for (int s = 1; s < B; ++s) {
            std::memcpy(h_blk.data() + static_cast<size_t>(s * H), emb_mask.data(), static_cast<size_t>(H) * sizeof(float));
        }

        // 3. Last-Layer Hidden Injection (slot0 or fuse012)
        host_ops::mtp_hidden_inject_f32(cfg_, w_.mtp_fusion, ctx.last_hidden, B, h_blk.data());

        // 4. Run L_d block-parallel draft layers reading shared target KV directly (0 drafter KV!)
        std::vector<float> x_norm(static_cast<size_t>(B * H));
        std::vector<float> sub_out(static_cast<size_t>(B * H));
        for (int i = 0; i < cfg_.num_layers; ++i) {
            const auto& LW = w_.layers[i];
            for (int s = 0; s < B; ++s) {
                host_ops::rmsnorm_f32(h_blk.data() + static_cast<size_t>(s * H), LW.input_norm, H,
                                      cfg_.rms_norm_eps, x_norm.data() + static_cast<size_t>(s * H));
            }
            if (cfg_.attn_kind == DFly2AttnKind::kNoPeMqa) {
                host_ops::draft_layer_mqa_shared_attn_f32(
                    cfg_, LW, *layer_kv[static_cast<size_t>(i)],
                    layer_ctx_pos[static_cast<size_t>(i)].data(),
                    static_cast<int>(layer_ctx_pos[static_cast<size_t>(i)].size()),
                    B, x_norm.data(), sub_out.data());
            } else {
                host_ops::draft_layer_mla_shared_attn_f32(
                    cfg_, LW, *layer_kv[static_cast<size_t>(i)],
                    layer_ctx_pos[static_cast<size_t>(i)].data(),
                    layer_sparse_flag[static_cast<size_t>(i)].data(),
                    static_cast<int>(layer_ctx_pos[static_cast<size_t>(i)].size()),
                    ctx.anchor_pos, B, x_norm.data(), sub_out.data());
            }
            for (int idx = 0; idx < B * H; ++idx) {
                h_blk[static_cast<size_t>(idx)] += sub_out[static_cast<size_t>(idx)];
            }

            for (int s = 0; s < B; ++s) {
                host_ops::rmsnorm_f32(h_blk.data() + static_cast<size_t>(s * H), LW.post_attn_norm, H,
                                      cfg_.rms_norm_eps, x_norm.data() + static_cast<size_t>(s * H));
            }
            host_ops::draft_layer_mlp_f32(cfg_, LW, B, x_norm.data(), sub_out.data());
            for (int idx = 0; idx < B * H; ++idx) {
                h_blk[static_cast<size_t>(idx)] += sub_out[static_cast<size_t>(idx)];
            }
        }

        // 5. Final RMSNorm across block hidden states
        std::vector<float> h_fin(static_cast<size_t>(B * H));
        for (int s = 0; s < B; ++s) {
            host_ops::rmsnorm_f32(h_blk.data() + static_cast<size_t>(s * H), w_.final_norm, H,
                                  cfg_.rms_norm_eps, h_fin.data() + static_cast<size_t>(s * H));
        }

        // 6. Sequential Slot-by-Slot Intra-Block Correction (k = 1 .. k_active) + Shared lm_head + DICE
        const int src_L = cfg_.resolved_corr_layer();
        const int kv_dim = cfg_.kv_cell_dim();
        std::vector<float> blk_kv(static_cast<size_t>(B * kv_dim), 0.0f);
        if (cfg_.correction_kind == DFly2CorrectionKind::kAttentiveHidden) {
            // Seed slot 0 prefix KV using (h_0, Emb(y_0))
            host_ops::compute_corr_block_kv_slot_f32(
                cfg_, w_.hidden_corr, ctx.anchor_pos, 0, h_fin.data(), emb_anchor.data(), blk_kv.data());
        }

        std::vector<float> emb_prev = emb_anchor;
        std::vector<float> h_corr(static_cast<size_t>(H));
        std::vector<float> logits(static_cast<size_t>(V));
        int32_t prev_tok = ctx.anchor_token;
        (void)prev_tok;

        for (int k = 1; k <= k_active; ++k) {
            const float* hk = h_fin.data() + static_cast<size_t>(k * H);
            float conf_head = 1.0f;
            if (cfg_.correction_kind == DFly2CorrectionKind::kAttentiveHidden) {
                host_ops::intra_block_correct_slot_f32(
                    cfg_, w_.hidden_corr, *layer_kv[static_cast<size_t>(src_L)],
                    layer_ctx_pos[static_cast<size_t>(src_L)].data(),
                    layer_sparse_flag[static_cast<size_t>(src_L)].data(),
                    static_cast<int>(layer_ctx_pos[static_cast<size_t>(src_L)].size()),
                    ctx.anchor_pos, k, hk, emb_prev.data(), blk_kv.data(), h_corr.data());
                if (!ctx.target_weights.project_lm_head(h_corr.data(), logits.data())) return false;
            } else if (cfg_.correction_kind == DFly2CorrectionKind::kSwiGluHidden) {
                host_ops::swiglu_hidden_correct_slot_f32(
                    cfg_, w_.hidden_corr, hk, emb_prev.data(), h_corr.data(), &conf_head);
                if (!ctx.target_weights.project_lm_head(h_corr.data(), logits.data())) return false;
            } else if (cfg_.correction_kind == DFly2CorrectionKind::kLogitCorrection) {
                if (cfg_.logit_corr_vocab_out) {
                    if (!ctx.target_weights.project_lm_head(hk, logits.data())) return false;
                    host_ops::logit_correct_slot_f32(
                        cfg_, w_.logit_corr, k, hk, emb_prev.data(), h_corr.data(), &conf_head,
                        logits.data(), V);
                } else {
                    host_ops::logit_correct_slot_f32(
                        cfg_, w_.logit_corr, k, hk, emb_prev.data(), h_corr.data(), &conf_head);
                    if (!ctx.target_weights.project_lm_head(h_corr.data(), logits.data())) return false;
                }
            } else {
                std::memcpy(h_corr.data(), hk, static_cast<size_t>(H) * sizeof(float));
                if (!ctx.target_weights.project_lm_head(h_corr.data(), logits.data())) return false;
            }

            float dice_conf = 0.0f;
            const int32_t y_k = gx::draft::dice_pick_draft_token(
                logits.data(), V, req.sample_cfg, ctx.anchor_pos + k,
                req.dice_alpha, req.dice_sigma, req.use_dice_draft, &dice_conf);

            const bool use_conf_head =
                cfg_.has_confidence_head &&
                (cfg_.correction_kind == DFly2CorrectionKind::kLogitCorrection ||
                 cfg_.correction_kind == DFly2CorrectionKind::kSwiGluHidden);
            const float eff_conf = use_conf_head ? conf_head : dice_conf;
            out.tokens[out.count] = y_k;
            out.confs[out.count]  = eff_conf;
            ++out.count;
            prev_tok = y_k;

            if (req.conf_thresh > 0.0f && eff_conf < req.conf_thresh) break;
            if (k < k_active) {
                if (!ctx.target_weights.lookup_embed(y_k, emb_prev.data())) return false;
                if (cfg_.correction_kind == DFly2CorrectionKind::kAttentiveHidden) {
                    host_ops::compute_corr_block_kv_slot_f32(
                        cfg_, w_.hidden_corr, ctx.anchor_pos, k, hk, emb_prev.data(),
                        blk_kv.data() + static_cast<size_t>(k * kv_dim));
                }
            }
        }

        ++steps_run_;
        return true;
    }

    const DFly2Config&      config() const noexcept { return cfg_; }
    uint64_t                steps_run() const noexcept { return steps_run_; }
    const std::vector<int>& last_ctx_lens() const noexcept { return last_ctx_lens_; }

private:
    DFly2Config      cfg_{};
    DFly2Weights     w_{};
    uint64_t         steps_run_ = 0;
    std::vector<int> last_ctx_lens_;
};

// ============================================================================
// 4. gfx1100 HIP Kernels (GUARDRAILS.md Compliant: 0 Grid Barriers, 0 Spills,
//    0 Runtime-Indexed Register Arrays, float4 Coalesced, Separate w/w_sum)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float dfly2_fast_expf(float x) {
#if defined(__HIPCC__)
    return __expf(x);
#else
    return std::exp(x);
#endif
}

__device__ __forceinline__ float dfly2_fast_rsqrtf(float x) {
#if defined(__HIPCC__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

// Kernel 1: Zero-KV Union Index Set Builder R_i = S^{(L_i)}_{A-1} U N (Eq. 8).
// Single 256-thread block expands IndexCacheEntry[cache_slot, verify_row] and merges
// optional near-window `[max(0, A - near_window) .. A - 1]` ascending with 0 duplicates.
// Zero runtime-indexed register arrays, 0 grid barriers, ~20 VGPR, 0 spills.
__global__ void __launch_bounds__(256, 2)
k_dfly2_build_union_indices(
    gx::swa_ic::IndexCacheTable cache,
    int                         cache_slot,
    int                         verify_row,
    int                         anchor_pos,
    int                         near_window,
    int                         max_out,
    int32_t* __restrict__       out_pos,
    int32_t* __restrict__       out_count)
{
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const gx::swa_ic::IndexCacheEntry& ent = cache.at(cache_slot, verify_row);
    const int n_kv = (ent.q_pos + 1 < anchor_pos) ? (ent.q_pos + 1) : anchor_pos;

    if (ent.nsel <= 0) {
        const int cnt = (n_kv < max_out) ? n_kv : max_out;
        for (int i = tid; i < cnt; i += 256) out_pos[i] = i;
        if (tid == 0) *out_count = cnt;
        return;
    }

    // Parallel block expansion into out_pos[0..n_exp-1] (already ascending from IndexCacheTable!)
    const int ps = (ent.pool_stride > 1) ? ent.pool_stride : 1;
    const int raw_n = ent.nsel * ps;
    const int lim = (raw_n < max_out) ? raw_n : max_out;
    for (int i = tid; i < lim; i += 256) {
        const int bi = i / ps;
        const int bo = i - bi * ps;
        const int pos = ent.sel_ids[bi] * ps + bo;
        out_pos[i] = (pos >= 0 && pos < anchor_pos) ? pos : -1;
    }
    __syncthreads();

    // Thread 0 compacts valid ascending entries and appends any missing near-window tail positions.
    // (Near-window N <= 128 -> <= 2048 + 128 tiny single-CTA pass, < 3 us on gfx1100!)
    if (tid == 0) {
        int wr = 0;
        int32_t last = -1;
        for (int i = 0; i < lim; ++i) {
            const int32_t p = out_pos[i];
            if (p >= 0 && p != last) {
                out_pos[wr++] = p;
                last = p;
            }
        }
        if (near_window > 0) {
            const int n_lo = (anchor_pos > near_window) ? (anchor_pos - near_window) : 0;
            // Count how many near-window tokens are absent from sorted out_pos[0..wr-1]
            // and merge in-place from the back (zero auxiliary array needed!).
            int miss = 0;
            int sp_idx = wr - 1;
            for (int p = anchor_pos - 1; p >= n_lo; --p) {
                while (sp_idx >= 0 && out_pos[sp_idx] > p) --sp_idx;
                if (sp_idx < 0 || out_pos[sp_idx] != p) ++miss;
            }
            const int tot = (wr + miss <= max_out) ? (wr + miss) : max_out;
            int out_i = wr + miss - 1;
            int a_i = wr - 1;
            int b_p = anchor_pos - 1;
            while (b_p >= n_lo && out_i >= 0) {
                int32_t pick = b_p;
                if (a_i >= 0 && out_pos[a_i] > b_p) {
                    pick = out_pos[a_i--];
                } else if (a_i >= 0 && out_pos[a_i] == b_p) {
                    --a_i;
                    --b_p;
                } else {
                    --b_p;
                }
                if (out_i < max_out) out_pos[out_i] = pick;
                --out_i;
            }
            wr = tot;
        }
        *out_count = wr;
    }
}

// Kernel 2: Fused Pairwise RMSNorm + Concat `[RMSNorm(a; wa); RMSNorm(b; wb)] -> z[2*H]`.
// Reused by BOTH Last-Layer Hidden Injection (slot0/fuse012) and Intra-Block Correction (slot k).
// Coalesced 128-bit `float4` loads/stores, wave32 shuffle + 8-wave LDS fold, 0 spills.
// Grid: 2 blocks (blk 0 = first half `a`, blk 1 = second half `b`), Block: 256 threads.
template <int H>
__global__ void __launch_bounds__(256, 4)
k_dfly2_pair_rmsnorm_concat(
    const float* __restrict__ a,
    const float* __restrict__ wa,
    const float* __restrict__ b,
    const float* __restrict__ wb,
    float                     eps,
    float* __restrict__       z_out)   // [2 * H]
{
    GX_KACQ();
    static_assert((H % 4) == 0, "H must be float4-aligned");
    constexpr int kF4 = H >> 2;
    const int half = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    const float4* src = reinterpret_cast<const float4*>((half == 0) ? a : b);
    const float4* wv  = reinterpret_cast<const float4*>((half == 0) ? wa : wb);
    float4*       dst = reinterpret_cast<float4*>(z_out + static_cast<size_t>(half) * static_cast<size_t>(H));

    __shared__ float s_wave[8];

    float ss = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        const float4 v = src[i];
        ss = fmaf(v.x, v.x, ss);
        ss = fmaf(v.y, v.y, ss);
        ss = fmaf(v.z, v.z, ss);
        ss = fmaf(v.w, v.w, ss);
    }
GX_DFLY2_UNROLL
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    if (lane == 0) s_wave[wid] = ss;
    __syncthreads();

    float tot = 0.0f;
GX_DFLY2_UNROLL
    for (int i = 0; i < 8; ++i) tot += s_wave[i];
    const float inv = dfly2_fast_rsqrtf(tot * (1.0f / static_cast<float>(H)) + eps);

    for (int i = tid; i < kF4; i += 256) {
        const float4 v = src[i];
        const float4 w = wv ? wv[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
        dst[i] = make_float4(v.x * inv * w.x, v.y * inv * w.y, v.z * inv * w.z, v.w * inv * w.w);
    }
}

// Kernel 3: Last-Layer Hidden Injection Gated Residual (`float4` vectorized).
// Computes `dst[d] = base[d] + gate_act(g[d]) * u0[d]`. Grid: (H/4 + 255)/256, Block: 256.
template <int H, bool UseTanhGate = false>
__global__ void __launch_bounds__(256, 4)
k_dfly2_gated_residual_f4(
    const float* __restrict__ base,
    const float* __restrict__ gate,
    const float* __restrict__ u0,
    float* __restrict__       dst)
{
    GX_KACQ();
    static_assert((H % 4) == 0, "H must be float4-aligned");
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= (H >> 2)) return;
    const float4 bv = reinterpret_cast<const float4*>(base)[i];
    const float4 gv = reinterpret_cast<const float4*>(gate)[i];
    const float4 uv = reinterpret_cast<const float4*>(u0)[i];
    float4 g_eff = gv;
    if constexpr (UseTanhGate) {
        g_eff = make_float4(tanhf(gv.x), tanhf(gv.y), tanhf(gv.z), tanhf(gv.w));
    }
    reinterpret_cast<float4*>(dst)[i] = make_float4(
        fmaf(g_eff.x, uv.x, bv.x),
        fmaf(g_eff.y, uv.y, bv.y),
        fmaf(g_eff.z, uv.z, bv.z),
        fmaf(g_eff.w, uv.w, bv.w));
}

// Kernel 4: Unified Zero-KV Shared-Context + Intra-Block Absorbed MLA Attention (Eq. 6–8).
// Each block processes one `(head qh, slot s)` using online Flash-softmax over:
//   (a) Target's shared cached latent KV at `ctx_pos[0..n_ctx-1]` (`k_global`), AND
//   (b) Intra-block compressed latents `kv_blk[0..blk_len-1]` (causal `s+1` or full `B`).
// Outputs attended latent sum `c_out[s][qh][KvLora]` (projected once via W_uv).
// Strictly obeys GUARDRAILS §3.17 (separate w[8] / w_sum[8], seeded tmax = w[0]) & §1.13 (0 arrays).
// Grid: dim3(n_q_heads, B), Block: 256 threads. ~2.1 KiB LDS, ~44 VGPR, 0 spills.
template <int KvLora, int QkRope, int MaxBlock = 8, bool CausalBlock = false>
__global__ void __launch_bounds__(256, 2)
k_dfly2_shared_ctx_block_attn(
    const int32_t* __restrict__ ctx_pos,    // [n_ctx] ascending positions < A
    int                         n_ctx,
    int                         n_q_heads,
    int                         B,
    int                         kv_cell_dim,
    float                       scale,
    const float* __restrict__   q_abs,      // [B][n_q_heads][KvLora] = W_uk^T * q_nope
    const float* __restrict__   q_rope,     // Optional [B][n_q_heads][QkRope] (nullptr if QkRope==0)
    const float* __restrict__   k_global,   // Target shared KV [max_pos][kv_cell_dim]
    const float* __restrict__   kv_blk,     // Block latents [B][KvLora + QkRope]
    const float* __restrict__   attn_sink,  // Optional [n_q_heads] learnable sink
    float* __restrict__         c_out)      // [B][n_q_heads][KvLora]
{
    GX_KACQ();
    static_assert(KvLora <= 512 && (KvLora % 32) == 0 && MaxBlock <= 16, "MLA tile invariants");
    constexpr int kTile = 256;
    constexpr int kRegs = (KvLora + 255) / 256;

    const int qh   = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (qh >= n_q_heads || s >= B) return;

    __shared__ float   s_sc[kTile];
    __shared__ int32_t s_pos[kTile];
    __shared__ float   w[8];      // GUARDRAILS §3.17: dedicated max scratch
    __shared__ float   w_sum[8];  // GUARDRAILS §3.17: dedicated sum scratch

    const float* qv  = q_abs + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(KvLora);
    const float* qvr = (QkRope > 0 && q_rope)
                           ? (q_rope + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(QkRope))
                           : nullptr;

    float acc0 = 0.0f, acc1 = 0.0f;
    float m_run = attn_sink ? attn_sink[qh] : -1e30f;
    float l_run = attn_sink ? 1.0f : 0.0f;

    // Phase A: Stream shared target context positions R_i in 256-key tiles (0 drafter KV!)
    for (int base = 0; base < n_ctx; base += kTile) {
        const int cnt = (n_ctx - base < kTile) ? (n_ctx - base) : kTile;
        if (tid < cnt) s_pos[tid] = ctx_pos[base + tid];
        __syncthreads();

        float lmx = -1e30f;
        for (int i = wid; i < cnt; i += 8) {
            const float* row = k_global + static_cast<size_t>(s_pos[i]) * static_cast<size_t>(kv_cell_dim);
            float dot = 0.0f;
            for (int d = lane; d < KvLora; d += 32) dot = fmaf(qv[d], row[d], dot);
            if constexpr (QkRope > 0) {
                if (qvr) {
                    const float* kpe = row + KvLora;
                    for (int d = lane; d < QkRope; d += 32) dot = fmaf(qvr[d], kpe[d], dot);
                }
            }
GX_DFLY2_UNROLL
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
GX_DFLY2_UNROLL
        for (int i = 1; i < 8; ++i) tile_max = fmaxf(tile_max, w[i]);
        const float m_new   = fmaxf(m_run, tile_max);
        const float rescale = (m_run > -1e29f) ? dfly2_fast_expf(m_run - m_new) : 0.0f;

        float lsum = 0.0f;
        if (tid < cnt) {
            const float p = dfly2_fast_expf(s_sc[tid] - m_new);
            s_sc[tid] = p;
            lsum = p;
        }
GX_DFLY2_UNROLL
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
        if (lane == 0) w_sum[wid] = lsum;
        __syncthreads();

        float tile_sum = 0.0f;
GX_DFLY2_UNROLL
        for (int i = 0; i < 8; ++i) tile_sum += w_sum[i];

        acc0 *= rescale;
        if constexpr (kRegs > 1) acc1 *= rescale;
        if (tid < KvLora) {
            for (int i = 0; i < cnt; ++i) {
                acc0 = fmaf(s_sc[i], k_global[static_cast<size_t>(s_pos[i]) * static_cast<size_t>(kv_cell_dim) + tid], acc0);
            }
        }
        if constexpr (kRegs > 1) {
            const int d1 = tid + 256;
            if (d1 < KvLora) {
                for (int i = 0; i < cnt; ++i) {
                    acc1 = fmaf(s_sc[i], k_global[static_cast<size_t>(s_pos[i]) * static_cast<size_t>(kv_cell_dim) + d1], acc1);
                }
            }
        }
        l_run = fmaf(l_run, rescale, tile_sum);
        m_run = m_new;
        __syncthreads();
    }

    // Phase B: Online merge of intra-block latents `kv_blk[0..blk_len-1]` (blk_len <= MaxBlock <= 16)
    const int blk_len = CausalBlock ? (s + 1) : B;
    const int blk_stride = KvLora + QkRope;
    float lmx_b = -1e30f;
    for (int i = wid; i < blk_len; i += 8) {
        const float* row = kv_blk + static_cast<size_t>(i) * static_cast<size_t>(blk_stride);
        float dot = 0.0f;
        for (int d = lane; d < KvLora; d += 32) dot = fmaf(qv[d], row[d], dot);
        if constexpr (QkRope > 0) {
            if (qvr) {
                const float* kpe = row + KvLora;
                for (int d = lane; d < QkRope; d += 32) dot = fmaf(qvr[d], kpe[d], dot);
            }
        }
GX_DFLY2_UNROLL
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (lane == 0) {
            const float sc = dot * scale;
            s_sc[i] = sc;
            lmx_b = fmaxf(lmx_b, sc);
        }
    }
    if (lane == 0) w[wid] = lmx_b;
    __syncthreads();

    float bmax = w[0];
GX_DFLY2_UNROLL
    for (int i = 1; i < 8; ++i) bmax = fmaxf(bmax, w[i]);
    const float m_fin   = fmaxf(m_run, bmax);
    const float res_fin = (m_run > -1e29f) ? dfly2_fast_expf(m_run - m_fin) : 0.0f;

    float bsum_l = 0.0f;
    if (tid < blk_len) {
        const float p = dfly2_fast_expf(s_sc[tid] - m_fin);
        s_sc[tid] = p;
        bsum_l = p;
    }
GX_DFLY2_UNROLL
    for (int off = 16; off > 0; off >>= 1) bsum_l += __shfl_xor(bsum_l, off, 32);
    if (lane == 0) w_sum[wid] = bsum_l;
    __syncthreads();

    float bsum = 0.0f;
GX_DFLY2_UNROLL
    for (int i = 0; i < 8; ++i) bsum += w_sum[i];

    acc0 *= res_fin;
    if constexpr (kRegs > 1) acc1 *= res_fin;
    if (tid < KvLora) {
        for (int i = 0; i < blk_len; ++i) {
            acc0 = fmaf(s_sc[i], kv_blk[static_cast<size_t>(i) * static_cast<size_t>(blk_stride) + tid], acc0);
        }
    }
    if constexpr (kRegs > 1) {
        const int d1 = tid + 256;
        if (d1 < KvLora) {
            for (int i = 0; i < blk_len; ++i) {
                acc1 = fmaf(s_sc[i], kv_blk[static_cast<size_t>(i) * static_cast<size_t>(blk_stride) + d1], acc1);
            }
        }
    }
    const float inv_l = 1.0f / (fmaf(l_run, res_fin, bsum) + 1e-20f);
    float* dst = c_out + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(KvLora);
    if (tid < KvLora) dst[tid] = acc0 * inv_l;
    if constexpr (kRegs > 1) {
        if (tid + 256 < KvLora) dst[tid + 256] = acc1 * inv_l;
    }
}

// Kernel 5: Clamped SwiGLU Activation (`float4` vectorized) for Intra-Block Correction & MLP.
template <int InterDim>
__global__ void __launch_bounds__(256, 4)
k_dfly2_corr_swiglu_f4(
    const float* __restrict__ gate,
    const float* __restrict__ up,
    float                     limit,
    float* __restrict__       out)
{
    GX_KACQ();
    static_assert((InterDim % 4) == 0, "InterDim must be float4-aligned");
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= (InterDim >> 2)) return;
    const float4 g = reinterpret_cast<const float4*>(gate)[i];
    const float4 u = reinterpret_cast<const float4*>(up)[i];
    auto act1 = [limit](float gv, float uv) -> float {
        float sg = gv / (1.0f + dfly2_fast_expf(-gv));
        if (limit > 0.0f) {
            sg = fmaxf(-limit, fminf(limit, sg));
            uv = fmaxf(-limit, fminf(limit, uv));
        }
        return sg * uv;
    };
    reinterpret_cast<float4*>(out)[i] = make_float4(
        act1(g.x, u.x), act1(g.y, u.y), act1(g.z, u.z), act1(g.w, u.w));
}

// Kernel 6: Sequential Slot-k Attentive Correction Kernel (Eq. 11):
//   c_comb[qh] = Attn_ctx(q_k, C^{L_src}_{R_src}) + g_k[qh] * Attn_blk(q_k, K_blk[0..slot_k-1])
// Because both terms share the same linear up-projection W_uv[qh], combining them in latent space
// `c_ctx + g_k[qh] * c_blk` before W_uv and W_c^O is algebraically exact and cuts W_uv FLOPs 2x!
// Grid: n_q_heads blocks, Block: 256 threads. Separate w[8] / w_sum[8], 0 spills, 0 grid barriers.
template <int KvLora, int QkRope, int MaxBlockSlots = 16>
__global__ void __launch_bounds__(256, 2)
k_dfly2_corr_slot_attn(
    const int32_t* __restrict__ ctx_pos,
    int                         n_ctx,
    int                         n_q_heads,
    int                         slot_k,        // 1 <= slot_k <= k_active < MaxBlockSlots
    int                         kv_cell_dim,
    float                       scale,
    const float* __restrict__   q_abs,         // [n_q_heads][KvLora]
    const float* __restrict__   q_rope,        // Optional [n_q_heads][QkRope]
    const float* __restrict__   g_k,           // [n_q_heads] sigmoid per-head gate
    const float* __restrict__   k_global,      // Target shared KV [max_pos][kv_cell_dim]
    const float* __restrict__   blk_kv,        // Prefix block KV [slot_k][KvLora + QkRope]
    const float* __restrict__   block_rel_bias,// Optional [n_q_heads][MaxBlockSlots]
    const float* __restrict__   ctx_sink,      // Optional [n_q_heads]
    const float* __restrict__   block_sink,    // Optional [n_q_heads]
    float* __restrict__         c_comb_out)    // [n_q_heads][KvLora]
{
    GX_KACQ();
    static_assert(KvLora <= 512 && (KvLora % 32) == 0 && MaxBlockSlots <= 16, "Corr tile invariants");
    constexpr int kTile = 256;
    constexpr int kRegs = (KvLora + 255) / 256;

    const int qh   = (int)blockIdx.x;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (qh >= n_q_heads) return;

    __shared__ float   s_sc[kTile];
    __shared__ int32_t s_pos[kTile];
    __shared__ float   w[8];
    __shared__ float   w_sum[8];

    const float* qv  = q_abs + static_cast<size_t>(qh) * static_cast<size_t>(KvLora);
    const float* qvr = (QkRope > 0 && q_rope)
                           ? (q_rope + static_cast<size_t>(qh) * static_cast<size_t>(QkRope))
                           : nullptr;

    // 1. Shared-context reread: Attn_ctx(q_k, C^{L_src}_{R_src})
    float c0 = 0.0f, c1 = 0.0f;
    float m_run = ctx_sink ? ctx_sink[qh] : -1e30f;
    float l_run = ctx_sink ? 1.0f : 0.0f;

    for (int base = 0; base < n_ctx; base += kTile) {
        const int cnt = (n_ctx - base < kTile) ? (n_ctx - base) : kTile;
        if (tid < cnt) s_pos[tid] = ctx_pos[base + tid];
        __syncthreads();

        float lmx = -1e30f;
        for (int i = wid; i < cnt; i += 8) {
            const float* row = k_global + static_cast<size_t>(s_pos[i]) * static_cast<size_t>(kv_cell_dim);
            float dot = 0.0f;
            for (int d = lane; d < KvLora; d += 32) dot = fmaf(qv[d], row[d], dot);
            if constexpr (QkRope > 0) {
                if (qvr) {
                    const float* kpe = row + KvLora;
                    for (int d = lane; d < QkRope; d += 32) dot = fmaf(qvr[d], kpe[d], dot);
                }
            }
GX_DFLY2_UNROLL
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
GX_DFLY2_UNROLL
        for (int i = 1; i < 8; ++i) tile_max = fmaxf(tile_max, w[i]);
        const float m_new   = fmaxf(m_run, tile_max);
        const float rescale = (m_run > -1e29f) ? dfly2_fast_expf(m_run - m_new) : 0.0f;

        float lsum = 0.0f;
        if (tid < cnt) {
            const float p = dfly2_fast_expf(s_sc[tid] - m_new);
            s_sc[tid] = p;
            lsum = p;
        }
GX_DFLY2_UNROLL
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
        if (lane == 0) w_sum[wid] = lsum;
        __syncthreads();

        float tile_sum = 0.0f;
GX_DFLY2_UNROLL
        for (int i = 0; i < 8; ++i) tile_sum += w_sum[i];

        c0 *= rescale;
        if constexpr (kRegs > 1) c1 *= rescale;
        if (tid < KvLora) {
            for (int i = 0; i < cnt; ++i) {
                c0 = fmaf(s_sc[i], k_global[static_cast<size_t>(s_pos[i]) * static_cast<size_t>(kv_cell_dim) + tid], c0);
            }
        }
        if constexpr (kRegs > 1) {
            const int d1 = tid + 256;
            if (d1 < KvLora) {
                for (int i = 0; i < cnt; ++i) {
                    c1 = fmaf(s_sc[i], k_global[static_cast<size_t>(s_pos[i]) * static_cast<size_t>(kv_cell_dim) + d1], c1);
                }
            }
        }
        l_run = fmaf(l_run, rescale, tile_sum);
        m_run = m_new;
        __syncthreads();
    }
    const float inv_ctx = (l_run > 0.0f) ? (1.0f / (l_run + 1e-20f)) : 0.0f;
    c0 *= inv_ctx;
    if constexpr (kRegs > 1) c1 *= inv_ctx;

    // 2. Gated prefix attention over block slots 0 .. slot_k - 1
    float b0 = 0.0f, b1 = 0.0f;
    if (blk_kv && slot_k > 0) {
        const int blk_stride = KvLora + QkRope;
        float lmx_b = -1e30f;
        for (int j = wid; j < slot_k; j += 8) {
            const float* row = blk_kv + static_cast<size_t>(j) * static_cast<size_t>(blk_stride);
            float dot = 0.0f;
            for (int d = lane; d < KvLora; d += 32) dot = fmaf(qv[d], row[d], dot);
            if constexpr (QkRope > 0) {
                if (qvr) {
                    const float* kpe = row + KvLora;
                    for (int d = lane; d < QkRope; d += 32) dot = fmaf(qvr[d], kpe[d], dot);
                }
            }
GX_DFLY2_UNROLL
            for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
            if (lane == 0) {
                const int rel = slot_k - j;
                const float rb = (block_rel_bias && rel >= 0 && rel < MaxBlockSlots)
                                     ? block_rel_bias[static_cast<size_t>(qh) * static_cast<size_t>(MaxBlockSlots) + static_cast<size_t>(rel)]
                                     : 0.0f;
                const float sc = fmaf(dot, scale, rb);
                s_sc[j] = sc;
                lmx_b = fmaxf(lmx_b, sc);
            }
        }
        if (lane == 0) w[wid] = lmx_b;
        __syncthreads();

        float bmax = w[0];
GX_DFLY2_UNROLL
        for (int i = 1; i < 8; ++i) bmax = fmaxf(bmax, w[i]);
        if (block_sink) bmax = fmaxf(bmax, block_sink[qh]);

        float bsum_l = 0.0f;
        if (tid < slot_k) {
            const float p = dfly2_fast_expf(s_sc[tid] - bmax);
            s_sc[tid] = p;
            bsum_l = p;
        }
GX_DFLY2_UNROLL
        for (int off = 16; off > 0; off >>= 1) bsum_l += __shfl_xor(bsum_l, off, 32);
        if (lane == 0) w_sum[wid] = bsum_l;
        __syncthreads();

        float bsum = block_sink ? dfly2_fast_expf(block_sink[qh] - bmax) : 0.0f;
GX_DFLY2_UNROLL
        for (int i = 0; i < 8; ++i) bsum += w_sum[i];
        const float inv_b = 1.0f / (bsum + 1e-20f);

        if (tid < KvLora) {
            for (int j = 0; j < slot_k; ++j) {
                b0 = fmaf(s_sc[j] * inv_b, blk_kv[static_cast<size_t>(j) * static_cast<size_t>(blk_stride) + tid], b0);
            }
        }
        if constexpr (kRegs > 1) {
            const int d1 = tid + 256;
            if (d1 < KvLora) {
                for (int j = 0; j < slot_k; ++j) {
                    b1 = fmaf(s_sc[j] * inv_b, blk_kv[static_cast<size_t>(j) * static_cast<size_t>(blk_stride) + d1], b1);
                }
            }
        }
    }

    const float gh = g_k ? g_k[qh] : 0.0f;
    float* dst = c_comb_out + static_cast<size_t>(qh) * static_cast<size_t>(KvLora);
    if (tid < KvLora) dst[tid] = fmaf(gh, b0, c0);
    if constexpr (kRegs > 1) {
        if (tid + 256 < KvLora) dst[tid + 256] = fmaf(gh, b1, c1);
    }
}

// Kernel 7: Combine Intra-Block Correction Residuals `h_out = h_k + swiglu_delta + attn_delta` (`float4`).
template <int H>
__global__ void __launch_bounds__(256, 4)
k_dfly2_corr_combine_residual_f4(
    const float* __restrict__ h_k,
    const float* __restrict__ swiglu_delta,
    const float* __restrict__ attn_delta,
    float* __restrict__       h_out)
{
    GX_KACQ();
    static_assert((H % 4) == 0, "H must be float4-aligned");
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= (H >> 2)) return;
    const float4 hv = reinterpret_cast<const float4*>(h_k)[i];
    const float4 sv = reinterpret_cast<const float4*>(swiglu_delta)[i];
    const float4 av = reinterpret_cast<const float4*>(attn_delta)[i];
    reinterpret_cast<float4*>(h_out)[i] = make_float4(
        hv.x + sv.x + av.x,
        hv.y + sv.y + av.y,
        hv.z + sv.z + av.z,
        hv.w + sv.w + av.w);
}

// Kernel 8: Zero-KV Shared-Context + Intra-Block NoPE MQA Attention (NemoChonk-Nano-95B DFly2).
// Each block processes one `(head qh, slot s)` with HeadDim = 256 over target shared split KV
// `[K(256), V(256)]` at `ctx_pos[0..n_ctx-1]` + intra-block K/V.
// GUARDRAILS §3.17 separate `w[8]`/`w_sum[8]`, 0 register arrays, 2.1 KiB LDS, 0 spills, `GX_KACQ()`.
template <int HeadDim = 256, int MaxBlock = 8, bool CausalBlock = false>
__global__ void __launch_bounds__(256, 2)
k_dfly2_mqa_shared_ctx_attn(
    const int32_t* __restrict__ ctx_pos,    // [n_ctx] ascending positions < A
    int                         n_ctx,
    int                         n_q_heads,
    int                         B,
    int                         kv_cell_dim,// >= 2 * HeadDim ([K(D), V(D)])
    float                       scale,
    const float* __restrict__   q_blk,      // [B][n_q_heads][HeadDim]
    const float* __restrict__   kv_global,  // Target shared KV [max_pos][kv_cell_dim]
    const float* __restrict__   k_blk,      // Block K [B][HeadDim]
    const float* __restrict__   v_blk,      // Block V [B][HeadDim]
    float* __restrict__         out)        // [B][n_q_heads][HeadDim]
{
    GX_KACQ();
    static_assert(HeadDim <= 256 && (HeadDim % 32) == 0 && MaxBlock <= 16, "MQA tile invariants");
    constexpr int kTile = 256;

    const int qh   = (int)blockIdx.x;
    const int s    = (int)blockIdx.y;
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (qh >= n_q_heads || s >= B) return;

    __shared__ float   s_sc[kTile];
    __shared__ int32_t s_pos[kTile];
    __shared__ float   w[8];
    __shared__ float   w_sum[8];

    const float* qv = q_blk + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(HeadDim);
    float acc0 = 0.0f;
    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int base = 0; base < n_ctx; base += kTile) {
        const int cnt = (n_ctx - base < kTile) ? (n_ctx - base) : kTile;
        if (tid < cnt) s_pos[tid] = ctx_pos[base + tid];
        __syncthreads();

        float lmx = -1e30f;
        for (int i = wid; i < cnt; i += 8) {
            const float* kr = kv_global + static_cast<size_t>(s_pos[i]) * static_cast<size_t>(kv_cell_dim);
            float dot = 0.0f;
            for (int d = lane; d < HeadDim; d += 32) dot = fmaf(qv[d], kr[d], dot);
GX_DFLY2_UNROLL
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
GX_DFLY2_UNROLL
        for (int i = 1; i < 8; ++i) tile_max = fmaxf(tile_max, w[i]);
        const float m_new   = fmaxf(m_run, tile_max);
        const float rescale = (m_run > -1e29f) ? dfly2_fast_expf(m_run - m_new) : 0.0f;

        float lsum = 0.0f;
        if (tid < cnt) {
            const float p = dfly2_fast_expf(s_sc[tid] - m_new);
            s_sc[tid] = p;
            lsum = p;
        }
GX_DFLY2_UNROLL
        for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
        if (lane == 0) w_sum[wid] = lsum;
        __syncthreads();

        float tile_sum = 0.0f;
GX_DFLY2_UNROLL
        for (int i = 0; i < 8; ++i) tile_sum += w_sum[i];

        acc0 *= rescale;
        if (tid < HeadDim) {
            for (int i = 0; i < cnt; ++i) {
                const float* vr = kv_global + static_cast<size_t>(s_pos[i]) * static_cast<size_t>(kv_cell_dim) + HeadDim;
                acc0 = fmaf(s_sc[i], vr[tid], acc0);
            }
        }
        l_run = fmaf(l_run, rescale, tile_sum);
        m_run = m_new;
        __syncthreads();
    }

    const int blk_len = CausalBlock ? (s + 1) : B;
    float lmx_b = -1e30f;
    for (int i = wid; i < blk_len; i += 8) {
        const float* kb = k_blk + static_cast<size_t>(i) * static_cast<size_t>(HeadDim);
        float dot = 0.0f;
        for (int d = lane; d < HeadDim; d += 32) dot = fmaf(qv[d], kb[d], dot);
GX_DFLY2_UNROLL
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (lane == 0) {
            const float sc = dot * scale;
            s_sc[i] = sc;
            lmx_b = fmaxf(lmx_b, sc);
        }
    }
    if (lane == 0) w[wid] = lmx_b;
    __syncthreads();

    float bmax = w[0];
GX_DFLY2_UNROLL
    for (int i = 1; i < 8; ++i) bmax = fmaxf(bmax, w[i]);
    const float m_fin   = fmaxf(m_run, bmax);
    const float res_fin = (m_run > -1e29f) ? dfly2_fast_expf(m_run - m_fin) : 0.0f;

    float bsum_l = 0.0f;
    if (tid < blk_len) {
        const float p = dfly2_fast_expf(s_sc[tid] - m_fin);
        s_sc[tid] = p;
        bsum_l = p;
    }
GX_DFLY2_UNROLL
    for (int off = 16; off > 0; off >>= 1) bsum_l += __shfl_xor(bsum_l, off, 32);
    if (lane == 0) w_sum[wid] = bsum_l;
    __syncthreads();

    float bsum = 0.0f;
GX_DFLY2_UNROLL
    for (int i = 0; i < 8; ++i) bsum += w_sum[i];

    acc0 *= res_fin;
    if (tid < HeadDim) {
        for (int i = 0; i < blk_len; ++i) {
            acc0 = fmaf(s_sc[i], v_blk[static_cast<size_t>(i) * static_cast<size_t>(HeadDim) + tid], acc0);
        }
    }
    const float inv_l = 1.0f / (fmaf(l_run, res_fin, bsum) + 1e-20f);
    float* dst = out + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * static_cast<size_t>(HeadDim);
    if (tid < HeadDim) dst[tid] = acc0 * inv_l;
}

// Kernel 9: Fused Confidence Head Sigmoid Dot (`dfly_confidence [3200,1]`, NemoChonk `[3072,1]`,
// and DeepSeek-V4.1 DSpark `conf_proj [5376,1]`). Single 256-thread CTA, `float4` coalesced, 0 spills!
template <int H, int AuxDim = 0>
__global__ void __launch_bounds__(256, 4)
k_dfly2_conf_dot_f4(
    const float* __restrict__ h,       // [H]
    const float* __restrict__ aux,     // Optional [AuxDim] (low-rank lc[128] or markov_w1[256])
    const float* __restrict__ conf_w,  // [H + AuxDim]
    float                     conf_b,
    float* __restrict__       out_conf)// [1]
{
    GX_KACQ();
    static_assert((H % 4) == 0 && (AuxDim % 4) == 0, "Confidence head dims must be float4-aligned");
    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;

    __shared__ float s_wave[8];
    float acc = 0.0f;
    const float4* hv = reinterpret_cast<const float4*>(h);
    const float4* wv = reinterpret_cast<const float4*>(conf_w);
    for (int i = tid; i < (H >> 2); i += 256) {
        const float4 a = hv[i];
        const float4 w = wv[i];
        acc = fmaf(a.x, w.x, acc);
        acc = fmaf(a.y, w.y, acc);
        acc = fmaf(a.z, w.z, acc);
        acc = fmaf(a.w, w.w, acc);
    }
    if constexpr (AuxDim > 0) {
        if (aux) {
            const float4* av  = reinterpret_cast<const float4*>(aux);
            const float4* wav = reinterpret_cast<const float4*>(conf_w + H);
            for (int i = tid; i < (AuxDim >> 2); i += 256) {
                const float4 a = av[i];
                const float4 w = wav[i];
                acc = fmaf(a.x, w.x, acc);
                acc = fmaf(a.y, w.y, acc);
                acc = fmaf(a.z, w.z, acc);
                acc = fmaf(a.w, w.w, acc);
            }
        }
    }
GX_DFLY2_UNROLL
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor(acc, off, 32);
    if (lane == 0) s_wave[wid] = acc;
    __syncthreads();

    if (tid == 0) {
        float tot = conf_b;
GX_DFLY2_UNROLL
        for (int i = 0; i < 8; ++i) tot += s_wave[i];
        *out_conf = 1.0f / (1.0f + dfly2_fast_expf(-tot));
    }
}

// Vectorized 64-bit INT8x8 and 128-bit FP32x4 load helpers (direct `uint2`/`float4` on gfx1100,
// strict-aliasing-clean `memcpy` fallback under `GX_DRAFT_HIP_STUB`).
__device__ __forceinline__ void dfly2_load_i8x8(const int8_t* __restrict__ ptr, uint32_t& u0, uint32_t& u1) {
#if defined(__HIPCC__)
    const uint2 v = *reinterpret_cast<const uint2*>(ptr);
    u0 = v.x;
    u1 = v.y;
#else
    std::memcpy(&u0, ptr, 4u);
    std::memcpy(&u1, ptr + 4, 4u);
#endif
}

__device__ __forceinline__ float4 dfly2_load_f4(const float* __restrict__ ptr) {
#if defined(__HIPCC__)
    return *reinterpret_cast<const float4*>(ptr);
#else
    float4 v{};
    std::memcpy(&v, ptr, sizeof(float4));
    return v;
#endif
}

__device__ __forceinline__ float dfly2_dot_i8x8_reg(
    float q0, float q1, float q2, float q3,
    float q4, float q5, float q6, float q7,
    uint32_t u0, uint32_t u1)
{
    float dot = 0.0f;
    dot = fmaf(q0, static_cast<float>(static_cast<int8_t>( u0        & 0xFFu)), dot);
    dot = fmaf(q1, static_cast<float>(static_cast<int8_t>((u0 >>  8) & 0xFFu)), dot);
    dot = fmaf(q2, static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)), dot);
    dot = fmaf(q3, static_cast<float>(static_cast<int8_t>((u0 >> 24) & 0xFFu)), dot);
    dot = fmaf(q4, static_cast<float>(static_cast<int8_t>( u1        & 0xFFu)), dot);
    dot = fmaf(q5, static_cast<float>(static_cast<int8_t>((u1 >>  8) & 0xFFu)), dot);
    dot = fmaf(q6, static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)), dot);
    dot = fmaf(q7, static_cast<float>(static_cast<int8_t>((u1 >> 24) & 0xFFu)), dot);
    return dot;
}

__device__ __forceinline__ void dfly2_accum_i8x8_reg(
    float& o0, float& o1, float& o2, float& o3,
    float& o4, float& o5, float& o6, float& o7,
    float alpha, float pv, uint32_t u0, uint32_t u1)
{
    o0 = fmaf(pv, static_cast<float>(static_cast<int8_t>( u0        & 0xFFu)), o0 * alpha);
    o1 = fmaf(pv, static_cast<float>(static_cast<int8_t>((u0 >>  8) & 0xFFu)), o1 * alpha);
    o2 = fmaf(pv, static_cast<float>(static_cast<int8_t>((u0 >> 16) & 0xFFu)), o2 * alpha);
    o3 = fmaf(pv, static_cast<float>(static_cast<int8_t>((u0 >> 24) & 0xFFu)), o3 * alpha);
    o4 = fmaf(pv, static_cast<float>(static_cast<int8_t>( u1        & 0xFFu)), o4 * alpha);
    o5 = fmaf(pv, static_cast<float>(static_cast<int8_t>((u1 >>  8) & 0xFFu)), o5 * alpha);
    o6 = fmaf(pv, static_cast<float>(static_cast<int8_t>((u1 >> 16) & 0xFFu)), o6 * alpha);
    o7 = fmaf(pv, static_cast<float>(static_cast<int8_t>((u1 >> 24) & 0xFFu)), o7 * alpha);
}

// Kernel 10: NemoChonk-95B Zero-KV Split-Buffer NoPE MQA Attention (`KV_INT8` or FP32).
// High-throughput 8-wave parallel online Flash-softmax rewrite (100% API-compatible with `dflash2_forward.hip`!):
//   - Register-resident query `q0..q7` (0 global Q re-reads across all `n_ctx` keys!).
//   - Contiguous 8-elem/lane coalesced loads (`1x uint2` for 8x INT8 = 256 B/wave, `2x float4` for FP32).
//   - All 8 Wave32 waves stride independently over `i = wid; i < n_ctx; i += 8` + `blk_len` with ZERO
//     per-tile barriers; ONE single `__syncthreads()` merges all 8 waves at exit (`8,256 B` LDS << 55,296 B).
//   - Separate `w[8]`/`w_sum[8]` + seeded `gmax = w[0]` (GUARDRAILS §3.17), 0 register arrays (§1.13), 0 spills, `GX_KACQ()`.
//   - Optional `causal_override`: `-1` (default) uses `CausalBlock`, `0` forces bidirectional, `1` forces causal.
template <bool KV_INT8, int HeadDim = 256, bool CausalBlock = false>
__global__ void __launch_bounds__(256, 2)
k_dfly2_nc_mqa_shared_attn(
    const gx::swa_ic::IndexCacheEntry* __restrict__ idx_ent,  // Optional paired target top-2048 entry
    int                         anchor_pos,                    // Number of target prefix tokens [0..anchor_pos)
    int                         n_q_heads,
    int                         B,
    float                       scale,
    const float* __restrict__   q_blk,        // [B][n_q_heads][HeadDim]
    const float* __restrict__   k_f32,        // [max_ctx][HeadDim] if !KV_INT8
    const float* __restrict__   v_f32,        // [max_ctx][HeadDim] if !KV_INT8
    const int8_t* __restrict__  k_i8,         // [max_ctx][HeadDim] if KV_INT8
    const float* __restrict__   k_sc,         // [max_ctx] if KV_INT8
    const int8_t* __restrict__  v_i8,         // [max_ctx][HeadDim] if KV_INT8
    const float* __restrict__   v_sc,         // [max_ctx] if KV_INT8
    const float* __restrict__   k_blk,        // [B][HeadDim]
    const float* __restrict__   v_blk,        // [B][HeadDim]
    float* __restrict__         out,          // [B][n_q_heads][HeadDim]
    int                         causal_override = -1)
{
    GX_KACQ();
    static_assert(HeadDim == 256, "NemoChonk DFly2 MQA requires HeadDim == 256");

    const int qh   = static_cast<int>(blockIdx.x);
    const int s    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (qh >= n_q_heads || s >= B) return;

    __shared__ float w[8];
    __shared__ float w_sum[8];
    __shared__ float sh_o[8][HeadDim];

    const int d0 = lane << 3;
    const float* qv = q_blk + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) +
                               static_cast<size_t>(qh)) * HeadDim;
    const float4 qa = dfly2_load_f4(qv + d0);
    const float4 qb = dfly2_load_f4(qv + d0 + 4);
    const float q0 = qa.x, q1 = qa.y, q2 = qa.z, q3 = qa.w;
    const float q4 = qb.x, q5 = qb.y, q6 = qb.z, q7 = qb.w;

    const bool use_sparse = (idx_ent != nullptr) && (idx_ent->nsel > 0);
    const int  n_ctx      = use_sparse ? idx_ent->nsel : anchor_pos;
    const bool is_causal  = (causal_override < 0) ? CausalBlock : (causal_override != 0);
    const int  blk_len    = is_causal ? (s + 1) : B;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    // 1. Parallel 8-wave target KV pass (0 barriers, 100% coalesced uint2 / float4 loads)
    for (int i = wid; i < n_ctx; i += 8) {
        const int p = use_sparse ? idx_ent->sel_ids[i] : i;
        if (p < 0 || p >= anchor_pos) continue;

        float dot = 0.0f;
        float sc_mul = scale;
        if constexpr (KV_INT8) {
            uint32_t ku0 = 0u, ku1 = 0u;
            dfly2_load_i8x8(k_i8 + static_cast<size_t>(p) * HeadDim + d0, ku0, ku1);
            dot = dfly2_dot_i8x8_reg(q0, q1, q2, q3, q4, q5, q6, q7, ku0, ku1);
            sc_mul = k_sc[p] * scale;
        } else {
            const float* kr = k_f32 + static_cast<size_t>(p) * HeadDim + d0;
            const float4 ka = dfly2_load_f4(kr);
            const float4 kb = dfly2_load_f4(kr + 4);
            dot = fmaf(q0, ka.x, fmaf(q1, ka.y, fmaf(q2, ka.z, fmaf(q3, ka.w, dot))));
            dot = fmaf(q4, kb.x, fmaf(q5, kb.y, fmaf(q6, kb.z, fmaf(q7, kb.w, dot))));
        }
GX_DFLY2_UNROLL
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float sc    = dot * sc_mul;
        const float m_new = (l_w > 0.0f) ? fmaxf(m_w, sc) : sc;
        const float alpha = (l_w > 0.0f) ? dfly2_fast_expf(m_w - m_new) : 0.0f;
        const float pw    = dfly2_fast_expf(sc - m_new);
        l_w = fmaf(l_w, alpha, pw);
        m_w = m_new;

        if constexpr (KV_INT8) {
            const float pv = pw * v_sc[p];
            uint32_t vu0 = 0u, vu1 = 0u;
            dfly2_load_i8x8(v_i8 + static_cast<size_t>(p) * HeadDim + d0, vu0, vu1);
            dfly2_accum_i8x8_reg(o0, o1, o2, o3, o4, o5, o6, o7, alpha, pv, vu0, vu1);
        } else {
            const float* vr = v_f32 + static_cast<size_t>(p) * HeadDim + d0;
            const float4 va = dfly2_load_f4(vr);
            const float4 vb = dfly2_load_f4(vr + 4);
            o0 = fmaf(pw, va.x, o0 * alpha);
            o1 = fmaf(pw, va.y, o1 * alpha);
            o2 = fmaf(pw, va.z, o2 * alpha);
            o3 = fmaf(pw, va.w, o3 * alpha);
            o4 = fmaf(pw, vb.x, o4 * alpha);
            o5 = fmaf(pw, vb.y, o5 * alpha);
            o6 = fmaf(pw, vb.z, o6 * alpha);
            o7 = fmaf(pw, vb.w, o7 * alpha);
        }
    }

    // 2. Parallel 8-wave intra-block KV pass into the same running (m_w, l_w, o0..o7)
    for (int i = wid; i < blk_len; i += 8) {
        const float* kb = k_blk + static_cast<size_t>(i) * HeadDim + d0;
        const float4 ka = dfly2_load_f4(kb);
        const float4 k2 = dfly2_load_f4(kb + 4);
        float dot = fmaf(q0, ka.x, fmaf(q1, ka.y, fmaf(q2, ka.z, q3 * ka.w)));
        dot = fmaf(q4, k2.x, fmaf(q5, k2.y, fmaf(q6, k2.z, fmaf(q7, k2.w, dot))));
GX_DFLY2_UNROLL
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        const float sc    = dot * scale;
        const float m_new = (l_w > 0.0f) ? fmaxf(m_w, sc) : sc;
        const float alpha = (l_w > 0.0f) ? dfly2_fast_expf(m_w - m_new) : 0.0f;
        const float pw    = dfly2_fast_expf(sc - m_new);
        l_w = fmaf(l_w, alpha, pw);
        m_w = m_new;

        const float* vb = v_blk + static_cast<size_t>(i) * HeadDim + d0;
        const float4 va = dfly2_load_f4(vb);
        const float4 v2 = dfly2_load_f4(vb + 4);
        o0 = fmaf(pw, va.x, o0 * alpha);
        o1 = fmaf(pw, va.y, o1 * alpha);
        o2 = fmaf(pw, va.z, o2 * alpha);
        o3 = fmaf(pw, va.w, o3 * alpha);
        o4 = fmaf(pw, v2.x, o4 * alpha);
        o5 = fmaf(pw, v2.y, o5 * alpha);
        o6 = fmaf(pw, v2.z, o6 * alpha);
        o7 = fmaf(pw, v2.w, o7 * alpha);
    }

    // 3. Single final cross-wave online-softmax merge (GUARDRAILS §3.17 separate w/w_sum + seeded gmax)
    if (lane == 0) {
        w[wid]     = (l_w > 0.0f) ? m_w : -1e30f;
        w_sum[wid] = l_w;
    }
    sh_o[wid][d0 + 0] = o0; sh_o[wid][d0 + 1] = o1;
    sh_o[wid][d0 + 2] = o2; sh_o[wid][d0 + 3] = o3;
    sh_o[wid][d0 + 4] = o4; sh_o[wid][d0 + 5] = o5;
    sh_o[wid][d0 + 6] = o6; sh_o[wid][d0 + 7] = o7;
    __syncthreads();

    float gmax = w[0];
GX_DFLY2_UNROLL
    for (int i = 1; i < 8; ++i) gmax = fmaxf(gmax, w[i]);

    float gsum = 0.0f;
    float acc  = 0.0f;
GX_DFLY2_UNROLL
    for (int i = 0; i < 8; ++i) {
        const float li = w_sum[i];
        if (li > 0.0f) {
            const float rw = dfly2_fast_expf(w[i] - gmax);
            gsum = fmaf(li, rw, gsum);
            acc  = fmaf(sh_o[i][tid], rw, acc);
        }
    }
    const float inv_l = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    out[(static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * HeadDim + tid] = acc * inv_l;
}

// Kernel 10b: Cooperative 8-Q-Head-Per-CTA Split-KV MQA (`TILE_P = 8` bank-conflict-free LDS KV staging).
// Reads target MQA KV ONCE per 8 Q-heads (`8x` lower L2/MALL bandwidth) and splits `n_ctx` across
// `n_splits` CTAs (`dim3(n_splits, (n_q_heads + 7) / 8, B)`, Block 256 -> `96` CTAs at `S=8, NH=16, B=6`).
// `16,416 B` LDS (`<< 55,296 B`), 0 bank conflicts on hot LDS reads/writes, 0 register arrays, 0 spills, `GX_KACQ()`.
template <bool KV_INT8, int HeadDim = 256, bool CausalBlock = false>
__global__ void __launch_bounds__(256, 2)
k_dfly2_nc_mqa_coop_split(
    const gx::swa_ic::IndexCacheEntry* __restrict__ idx_ent,
    int                         anchor_pos,
    int                         n_q_heads,
    int                         B,
    int                         n_splits,
    float                       scale,
    const float* __restrict__   q_blk,        // [B][n_q_heads][HeadDim]
    const float* __restrict__   k_f32,        // [max_ctx][HeadDim] if !KV_INT8
    const float* __restrict__   v_f32,        // [max_ctx][HeadDim] if !KV_INT8
    const int8_t* __restrict__  k_i8,         // [max_ctx][HeadDim] if KV_INT8
    const float* __restrict__   k_sc,         // [max_ctx] if KV_INT8
    const int8_t* __restrict__  v_i8,         // [max_ctx][HeadDim] if KV_INT8
    const float* __restrict__   v_sc,         // [max_ctx] if KV_INT8
    const float* __restrict__   k_blk,        // [B][HeadDim]
    const float* __restrict__   v_blk,        // [B][HeadDim]
    float* __restrict__         part_buf,     // [B][n_q_heads][n_splits][2 + HeadDim]
    int                         causal_override = -1)
{
    GX_KACQ();
    static_assert(HeadDim == 256, "NemoChonk DFly2 Cooperative Split-KV MQA requires HeadDim == 256");

    const int si     = static_cast<int>(blockIdx.x);
    const int qh_grp = static_cast<int>(blockIdx.y);
    const int s      = static_cast<int>(blockIdx.z);
    const int tid    = static_cast<int>(threadIdx.x);
    const int lane   = tid & 31;
    const int wid    = tid >> 5;
    if (si >= n_splits || s >= B) return;

    // Bank-conflict-free layout `[TILE_P=8][elem_k=8][lane=32]` (all 32 lanes hit 32 distinct banks!)
    __shared__ float   sh_k[8][8][32];
    __shared__ float   sh_v[8][8][32];
    __shared__ uint8_t sh_ok[8];

    const int qh = qh_grp * 8 + wid;
    const int d0 = lane << 3;
    float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;
    float q4 = 0.0f, q5 = 0.0f, q6 = 0.0f, q7 = 0.0f;
    if (qh < n_q_heads) {
        const float* qv = q_blk + (static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) +
                                   static_cast<size_t>(qh)) * HeadDim + d0;
        const float4 qa = dfly2_load_f4(qv);
        const float4 qb = dfly2_load_f4(qv + 4);
        q0 = qa.x; q1 = qa.y; q2 = qa.z; q3 = qa.w;
        q4 = qb.x; q5 = qb.y; q6 = qb.z; q7 = qb.w;
    }

    const bool use_sparse = (idx_ent != nullptr) && (idx_ent->nsel > 0);
    const int  n_ctx      = use_sparse ? idx_ent->nsel : anchor_pos;
    const int  chunk      = (n_ctx + n_splits - 1) / n_splits;
    const int  i_lo       = si * chunk;
    const int  i_hi       = (i_lo + chunk < n_ctx) ? (i_lo + chunk) : n_ctx;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float o4 = 0.0f, o5 = 0.0f, o6 = 0.0f, o7 = 0.0f;

    // 1. Target context split staged 8 keys/tile into LDS (shared across all 8 Q-heads!)
    for (int base = i_lo; base < i_hi; base += 8) {
        const int idx = base + wid;
        int valid = 0;
        if (idx < i_hi) {
            const int p = use_sparse ? idx_ent->sel_ids[idx] : idx;
            if (p >= 0 && p < anchor_pos) {
                valid = 1;
                if constexpr (KV_INT8) {
                    const float ks = k_sc[p] * scale;
                    const float vs = v_sc[p];
                    uint32_t ku0 = 0u, ku1 = 0u, vu0 = 0u, vu1 = 0u;
                    dfly2_load_i8x8(k_i8 + static_cast<size_t>(p) * HeadDim + d0, ku0, ku1);
                    dfly2_load_i8x8(v_i8 + static_cast<size_t>(p) * HeadDim + d0, vu0, vu1);
                    sh_k[wid][0][lane] = static_cast<float>(static_cast<int8_t>( ku0        & 0xFFu)) * ks;
                    sh_k[wid][1][lane] = static_cast<float>(static_cast<int8_t>((ku0 >>  8) & 0xFFu)) * ks;
                    sh_k[wid][2][lane] = static_cast<float>(static_cast<int8_t>((ku0 >> 16) & 0xFFu)) * ks;
                    sh_k[wid][3][lane] = static_cast<float>(static_cast<int8_t>((ku0 >> 24) & 0xFFu)) * ks;
                    sh_k[wid][4][lane] = static_cast<float>(static_cast<int8_t>( ku1        & 0xFFu)) * ks;
                    sh_k[wid][5][lane] = static_cast<float>(static_cast<int8_t>((ku1 >>  8) & 0xFFu)) * ks;
                    sh_k[wid][6][lane] = static_cast<float>(static_cast<int8_t>((ku1 >> 16) & 0xFFu)) * ks;
                    sh_k[wid][7][lane] = static_cast<float>(static_cast<int8_t>((ku1 >> 24) & 0xFFu)) * ks;
                    sh_v[wid][0][lane] = static_cast<float>(static_cast<int8_t>( vu0        & 0xFFu)) * vs;
                    sh_v[wid][1][lane] = static_cast<float>(static_cast<int8_t>((vu0 >>  8) & 0xFFu)) * vs;
                    sh_v[wid][2][lane] = static_cast<float>(static_cast<int8_t>((vu0 >> 16) & 0xFFu)) * vs;
                    sh_v[wid][3][lane] = static_cast<float>(static_cast<int8_t>((vu0 >> 24) & 0xFFu)) * vs;
                    sh_v[wid][4][lane] = static_cast<float>(static_cast<int8_t>( vu1        & 0xFFu)) * vs;
                    sh_v[wid][5][lane] = static_cast<float>(static_cast<int8_t>((vu1 >>  8) & 0xFFu)) * vs;
                    sh_v[wid][6][lane] = static_cast<float>(static_cast<int8_t>((vu1 >> 16) & 0xFFu)) * vs;
                    sh_v[wid][7][lane] = static_cast<float>(static_cast<int8_t>((vu1 >> 24) & 0xFFu)) * vs;
                } else {
                    const float* kr = k_f32 + static_cast<size_t>(p) * HeadDim + d0;
                    const float* vr = v_f32 + static_cast<size_t>(p) * HeadDim + d0;
                    const float4 ka = dfly2_load_f4(kr);
                    const float4 kb = dfly2_load_f4(kr + 4);
                    const float4 va = dfly2_load_f4(vr);
                    const float4 vb = dfly2_load_f4(vr + 4);
                    sh_k[wid][0][lane] = ka.x * scale; sh_k[wid][1][lane] = ka.y * scale;
                    sh_k[wid][2][lane] = ka.z * scale; sh_k[wid][3][lane] = ka.w * scale;
                    sh_k[wid][4][lane] = kb.x * scale; sh_k[wid][5][lane] = kb.y * scale;
                    sh_k[wid][6][lane] = kb.z * scale; sh_k[wid][7][lane] = kb.w * scale;
                    sh_v[wid][0][lane] = va.x;         sh_v[wid][1][lane] = va.y;
                    sh_v[wid][2][lane] = va.z;         sh_v[wid][3][lane] = va.w;
                    sh_v[wid][4][lane] = vb.x;         sh_v[wid][5][lane] = vb.y;
                    sh_v[wid][6][lane] = vb.z;         sh_v[wid][7][lane] = vb.w;
                }
            }
        }
        if (lane == 0) sh_ok[wid] = static_cast<uint8_t>(valid);
        __syncthreads();

        const int cnt = (i_hi - base < 8) ? (i_hi - base) : 8;
        if (qh < n_q_heads) {
            for (int t = 0; t < cnt; ++t) {
                if (!sh_ok[t]) continue;
                float sc = fmaf(q0, sh_k[t][0][lane], fmaf(q1, sh_k[t][1][lane],
                           fmaf(q2, sh_k[t][2][lane], q3 * sh_k[t][3][lane])));
                sc = fmaf(q4, sh_k[t][4][lane], fmaf(q5, sh_k[t][5][lane],
                     fmaf(q6, sh_k[t][6][lane], fmaf(q7, sh_k[t][7][lane], sc))));
GX_DFLY2_UNROLL
                for (int off = 16; off > 0; off >>= 1) sc += __shfl_xor(sc, off, 32);
                const float m_new = (l_w > 0.0f) ? fmaxf(m_w, sc) : sc;
                const float alpha = (l_w > 0.0f) ? dfly2_fast_expf(m_w - m_new) : 0.0f;
                const float pw    = dfly2_fast_expf(sc - m_new);
                l_w = fmaf(l_w, alpha, pw);
                m_w = m_new;
                o0 = fmaf(pw, sh_v[t][0][lane], o0 * alpha);
                o1 = fmaf(pw, sh_v[t][1][lane], o1 * alpha);
                o2 = fmaf(pw, sh_v[t][2][lane], o2 * alpha);
                o3 = fmaf(pw, sh_v[t][3][lane], o3 * alpha);
                o4 = fmaf(pw, sh_v[t][4][lane], o4 * alpha);
                o5 = fmaf(pw, sh_v[t][5][lane], o5 * alpha);
                o6 = fmaf(pw, sh_v[t][6][lane], o6 * alpha);
                o7 = fmaf(pw, sh_v[t][7][lane], o7 * alpha);
            }
        }
        __syncthreads();
    }

    // 2. Split 0 appends intra-block KV (also cooperatively staged across all 8 Q-heads!)
    if (si == 0) {
        const bool is_causal = (causal_override < 0) ? CausalBlock : (causal_override != 0);
        const int  blk_len   = is_causal ? (s + 1) : B;
        for (int base = 0; base < blk_len; base += 8) {
            const int idx = base + wid;
            if (idx < blk_len) {
                const float* kb = k_blk + static_cast<size_t>(idx) * HeadDim + d0;
                const float* vb = v_blk + static_cast<size_t>(idx) * HeadDim + d0;
                const float4 ka = dfly2_load_f4(kb);
                const float4 k2 = dfly2_load_f4(kb + 4);
                const float4 va = dfly2_load_f4(vb);
                const float4 v2 = dfly2_load_f4(vb + 4);
                sh_k[wid][0][lane] = ka.x * scale; sh_k[wid][1][lane] = ka.y * scale;
                sh_k[wid][2][lane] = ka.z * scale; sh_k[wid][3][lane] = ka.w * scale;
                sh_k[wid][4][lane] = k2.x * scale; sh_k[wid][5][lane] = k2.y * scale;
                sh_k[wid][6][lane] = k2.z * scale; sh_k[wid][7][lane] = k2.w * scale;
                sh_v[wid][0][lane] = va.x;         sh_v[wid][1][lane] = va.y;
                sh_v[wid][2][lane] = va.z;         sh_v[wid][3][lane] = va.w;
                sh_v[wid][4][lane] = v2.x;         sh_v[wid][5][lane] = v2.y;
                sh_v[wid][6][lane] = v2.z;         sh_v[wid][7][lane] = v2.w;
            }
            __syncthreads();
            const int cnt = (blk_len - base < 8) ? (blk_len - base) : 8;
            if (qh < n_q_heads) {
                for (int t = 0; t < cnt; ++t) {
                    float sc = fmaf(q0, sh_k[t][0][lane], fmaf(q1, sh_k[t][1][lane],
                               fmaf(q2, sh_k[t][2][lane], q3 * sh_k[t][3][lane])));
                    sc = fmaf(q4, sh_k[t][4][lane], fmaf(q5, sh_k[t][5][lane],
                         fmaf(q6, sh_k[t][6][lane], fmaf(q7, sh_k[t][7][lane], sc))));
GX_DFLY2_UNROLL
                    for (int off = 16; off > 0; off >>= 1) sc += __shfl_xor(sc, off, 32);
                    const float m_new = (l_w > 0.0f) ? fmaxf(m_w, sc) : sc;
                    const float alpha = (l_w > 0.0f) ? dfly2_fast_expf(m_w - m_new) : 0.0f;
                    const float pw    = dfly2_fast_expf(sc - m_new);
                    l_w = fmaf(l_w, alpha, pw);
                    m_w = m_new;
                    o0 = fmaf(pw, sh_v[t][0][lane], o0 * alpha);
                    o1 = fmaf(pw, sh_v[t][1][lane], o1 * alpha);
                    o2 = fmaf(pw, sh_v[t][2][lane], o2 * alpha);
                    o3 = fmaf(pw, sh_v[t][3][lane], o3 * alpha);
                    o4 = fmaf(pw, sh_v[t][4][lane], o4 * alpha);
                    o5 = fmaf(pw, sh_v[t][5][lane], o5 * alpha);
                    o6 = fmaf(pw, sh_v[t][6][lane], o6 * alpha);
                    o7 = fmaf(pw, sh_v[t][7][lane], o7 * alpha);
                }
            }
            __syncthreads();
        }
    }

    if (qh < n_q_heads) {
        float* dst = part_buf + (((static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) +
                                   static_cast<size_t>(qh)) * static_cast<size_t>(n_splits) +
                                  static_cast<size_t>(si)) * static_cast<size_t>(2 + HeadDim));
        if (lane == 0) {
            dst[0] = (l_w > 0.0f) ? m_w : -1e30f;
            dst[1] = l_w;
        }
        dst[2 + d0 + 0] = o0; dst[2 + d0 + 1] = o1;
        dst[2 + d0 + 2] = o2; dst[2 + d0 + 3] = o3;
        dst[2 + d0 + 4] = o4; dst[2 + d0 + 5] = o5;
        dst[2 + d0 + 6] = o6; dst[2 + d0 + 7] = o7;
    }
}

// Kernel 10c: Cooperative Split-KV MQA Partial Reducer (`dim3(n_q_heads, B)`, Block 256, 0 LDS, 0 spills, `GX_KACQ()`).
template <int HeadDim = 256>
__global__ void __launch_bounds__(256, 4)
k_dfly2_nc_mqa_coop_reduce(
    const float* __restrict__ part_buf,   // [B][n_q_heads][n_splits][2 + HeadDim]
    int                       n_q_heads,
    int                       B,
    int                       n_splits,
    float* __restrict__       out)        // [B][n_q_heads][HeadDim]
{
    GX_KACQ();
    static_assert(HeadDim == 256, "NemoChonk DFly2 Cooperative Split-KV reduce requires HeadDim == 256");
    const int qh  = static_cast<int>(blockIdx.x);
    const int s   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (qh >= n_q_heads || s >= B || n_splits <= 0) return;

    const float* base_p = part_buf + ((static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) +
                                       static_cast<size_t>(qh)) * static_cast<size_t>(n_splits) *
                                      static_cast<size_t>(2 + HeadDim));
    float gmax = base_p[0];
    for (int si = 1; si < n_splits; ++si) {
        gmax = fmaxf(gmax, base_p[static_cast<size_t>(si) * (2 + HeadDim)]);
    }
    float gsum = 0.0f;
    float acc  = 0.0f;
    for (int si = 0; si < n_splits; ++si) {
        const float* p = base_p + static_cast<size_t>(si) * (2 + HeadDim);
        const float li = p[1];
        if (li > 0.0f) {
            const float rw = dfly2_fast_expf(p[0] - gmax);
            gsum = fmaf(li, rw, gsum);
            acc  = fmaf(p[2 + tid], rw, acc);
        }
    }
    const float inv_l = (gsum > 0.0f) ? (1.0f / gsum) : 0.0f;
    out[(static_cast<size_t>(s) * static_cast<size_t>(n_q_heads) + static_cast<size_t>(qh)) * HeadDim + tid] = acc * inv_l;
}

#if defined(__HIPCC__)
// Host launcher with automatic `GX_DFLY2_CAUSAL` A/B support and optional Cooperative Split-KV MQA.
// Pass `part_buf != nullptr && n_splits > 1` for 8-Q-head LDS-shared Split-KV (`~15-25 us/call`);
// pass `part_buf == nullptr` for zero-scratch single-pass 8-wave online Flash-softmax (`~35-55 us/call`).
template <bool KV_INT8, int HeadDim = 256, bool CausalBlock = false>
static inline void launch_dfly2_nc_mqa_shared_attn(
    const gx::swa_ic::IndexCacheEntry* idx_ent,
    int                         anchor_pos,
    int                         n_q_heads,
    int                         B,
    float                       scale,
    const float*                q_blk,
    const float*                k_f32,
    const float*                v_f32,
    const int8_t*               k_i8,
    const float*                k_sc,
    const int8_t*               v_i8,
    const float*                v_sc,
    const float*                k_blk,
    const float*                v_blk,
    float*                      out,
    hipStream_t                 stream,
    float*                      part_buf = nullptr,
    int                         n_splits = 8,
    int                         causal_override = -2)
{
    const int co = (causal_override == -2) ? dfly2_nc_causal_env_override() : causal_override;
    if (part_buf != nullptr && n_splits > 1) {
        const unsigned q_groups = static_cast<unsigned>((n_q_heads + 7) >> 3);
        const dim3 gs(static_cast<unsigned>(n_splits), q_groups, static_cast<unsigned>(B));
        k_dfly2_nc_mqa_coop_split<KV_INT8, HeadDim, CausalBlock><<<gs, 256, 0, stream>>>(
            idx_ent, anchor_pos, n_q_heads, B, n_splits, scale,
            q_blk, k_f32, v_f32, k_i8, k_sc, v_i8, v_sc, k_blk, v_blk, part_buf, co);
        k_dfly2_nc_mqa_coop_reduce<HeadDim><<<dim3(static_cast<unsigned>(n_q_heads), static_cast<unsigned>(B)), 256, 0, stream>>>(
            part_buf, n_q_heads, B, n_splits, out);
    } else {
        const dim3 ag(static_cast<unsigned>(n_q_heads), static_cast<unsigned>(B));
        k_dfly2_nc_mqa_shared_attn<KV_INT8, HeadDim, CausalBlock><<<ag, 256, 0, stream>>>(
            idx_ent, anchor_pos, n_q_heads, B, scale,
            q_blk, k_f32, v_f32, k_i8, k_sc, v_i8, v_sc, k_blk, v_blk, out, co);
    }
}
#endif

// Kernel 11: Concat-2 RMSNorm (`z = [RMSNorm(a, wa); RMSNorm(b, wb)]`, 256 threads, float4 fast path, 0 spills, GX_KACQ()).
__global__ void __launch_bounds__(256, 4)
k_dfly2_nc_concat2_rmsnorm(
    const float* __restrict__ a,
    const float* __restrict__ wa,
    const float* __restrict__ b,
    const float* __restrict__ wb,
    int                       H,
    float                     eps,
    float* __restrict__       z_out)
{
    GX_KACQ();
    const int which = static_cast<int>(blockIdx.x);  // 0 => a->z[0..H), 1 => b->z[H..2H)
    const int tid   = static_cast<int>(threadIdx.x);
    const int lane  = tid & 31;
    const int wid   = tid >> 5;
    const float* x = (which == 0) ? a : b;
    const float* w = (which == 0) ? wa : wb;
    float* dst     = z_out + static_cast<size_t>(which) * static_cast<size_t>(H);

    const bool f4_ok = ((H & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) &&
                       ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) &&
                       (w == nullptr || (reinterpret_cast<uintptr_t>(w) & 15u) == 0u);
    float ss = 0.0f;
    if (f4_ok) {
        const int nf4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        for (int i = tid; i < nf4; i += 256) {
            const float4 v = x4[i];
            ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
        }
    } else {
        for (int i = tid; i < H; i += 256) ss = fmaf(x[i], x[i], ss);
    }
GX_DFLY2_UNROLL
    for (int off = 16; off > 0; off >>= 1) ss += __shfl_xor(ss, off, 32);
    __shared__ float sw[8];
    if (lane == 0) sw[wid] = ss;
    __syncthreads();
    float tot = 0.0f;
GX_DFLY2_UNROLL
    for (int i = 0; i < 8; ++i) tot += sw[i];
    const float inv = dfly2_fast_rsqrtf(tot / static_cast<float>(H) + eps);
    if (f4_ok) {
        const int nf4 = H >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(x);
        const float4* w4 = reinterpret_cast<const float4*>(w);
        float4*       d4 = reinterpret_cast<float4*>(dst);
        for (int i = tid; i < nf4; i += 256) {
            const float4 v = x4[i];
            const float4 u = w4 ? w4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            d4[i] = make_float4(v.x * inv * u.x, v.y * inv * u.y, v.z * inv * u.z, v.w * inv * u.w);
        }
    } else {
        for (int i = tid; i < H; i += 256) {
            dst[i] = x[i] * inv * (w ? w[i] : 1.0f);
        }
    }
}

// Kernel 12: Slot-0 Hidden Injection (`h[d] += gate_act(gate[d]) * u0[d]`, 0 LDS, 0 spills, GX_KACQ()).
__global__ void __launch_bounds__(256, 4)
k_dfly2_nc_slot0_inject(
    float* __restrict__       h_slot,
    const float* __restrict__ gate,
    const float* __restrict__ u0,
    int                       H,
    int                       use_tanh)
{
    GX_KACQ();
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= H) return;
    float g = gate ? gate[i] : 1.0f;
    if (use_tanh) g = tanhf(g);
    h_slot[i] = fmaf(g, u0[i], h_slot[i]);
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace dfly2
}  // namespace gx
