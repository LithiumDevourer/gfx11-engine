// src/vision/qwen4_vit_cpu.hpp — Exact FP32 CPU reference ViT + PatchMerger oracle (v0.3.5)
//
// Serves as both `--mmproj-residency cpu` and the `--mmproj-selftest` FP32 ground-truth oracle
// for GPU WMMA / FlashAttention verification. Clean portable -march=x86-64-v3 host code
// (0 AVX-512 instructions -> STRAY_NON_AVX512_SYMS == 0 by construction).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include "vision/mmproj_loader.hpp"
#include "vision/vis_types.hpp"

namespace gx {
namespace vis {

// ViT MLP activation: gelu_pytorch_tanh
inline float gelu_pytorch_tanh(float x) {
    static constexpr float kSqrt2OverPi = 0.7978845608028654f;
    const float inner = kSqrt2OverPi * x * (1.0f + 0.044715f * x * x);
    return 0.5f * x * (1.0f + std::tanh(inner));
}

// PatchMerger activation: cancellation-safe exact erff / erfcf GELU (matching ggml vec.h:1014-1019,
// vllm/main/qwen3_vl.py:346 nn.GELU(), and fastembed/qwen3_vl.rs:430 gelu_erf()).
inline float gelu_exact_erf(float x) {
    static constexpr float kInvSqrt2 = 0.7071067811865475f;
    if (x < -5.5f) {
        return 0.5f * x * std::erfcf(-x * kInvSqrt2);
    }
    return 0.5f * x * (1.0f + std::erff(x * kInvSqrt2));
}

// Row-wise LayerNorm(dim, eps=1e-6) with weight and bias in FP32 (double accumulation for stability).
inline void layer_norm_f32(const float* x, const float* w, const float* b,
                           float* y, int n_rows, int dim, float eps) {
    const double inv_d = 1.0 / static_cast<double>(dim);
    for (int r = 0; r < n_rows; ++r) {
        const float* xr = x + (size_t)r * (size_t)dim;
        float* yr = y + (size_t)r * (size_t)dim;
        double sum = 0.0;
        for (int j = 0; j < dim; ++j) sum += static_cast<double>(xr[j]);
        const double mean = sum * inv_d;
        double var_sum = 0.0;
        for (int j = 0; j < dim; ++j) {
            const double d = static_cast<double>(xr[j]) - mean;
            var_sum += d * d;
        }
        const float inv_std = 1.0f / std::sqrt(static_cast<float>(var_sum * inv_d) + eps);
        const float mean_f = static_cast<float>(mean);
        for (int j = 0; j < dim; ++j) {
            yr[j] = (xr[j] - mean_f) * inv_std * w[j] + b[j];
        }
    }
}

// Endpoint-aligned 48x48 bilinear learned pos_embed interpolation matching
// torch.linspace(0, pos_grid - 1, H_grid / W_grid) and GGML_SCALE_FLAG_ALIGN_CORNERS.
inline void interp_pos_embed_48x48(const float* pos_table,
                                   int pos_grid,
                                   int hidden,
                                   int h_grid,
                                   int w_grid,
                                   const int32_t* grid_h,
                                   const int32_t* grid_w,
                                   int n_raw,
                                   float* out,
                                   bool accumulate) {
    const float max_idx = static_cast<float>(pos_grid - 1);
    for (int s = 0; s < n_raw; ++s) {
        const float fy = (h_grid > 1)
                             ? (static_cast<float>(grid_h[s]) * max_idx / static_cast<float>(h_grid - 1))
                             : 0.0f;
        const float fx = (w_grid > 1)
                             ? (static_cast<float>(grid_w[s]) * max_idx / static_cast<float>(w_grid - 1))
                             : 0.0f;
        int y0 = static_cast<int>(std::floor(fy));
        int x0 = static_cast<int>(std::floor(fx));
        if (y0 < 0) y0 = 0;
        if (y0 > pos_grid - 1) y0 = pos_grid - 1;
        if (x0 < 0) x0 = 0;
        if (x0 > pos_grid - 1) x0 = pos_grid - 1;
        const int y1 = std::min(pos_grid - 1, y0 + 1);
        const int x1 = std::min(pos_grid - 1, x0 + 1);
        const float dy = fy - static_cast<float>(y0);
        const float dx = fx - static_cast<float>(x0);

        const float w00 = (1.0f - dy) * (1.0f - dx);
        const float w01 = (1.0f - dy) * dx;
        const float w10 = dy * (1.0f - dx);
        const float w11 = dy * dx;

        const float* p00 = pos_table + (size_t)(y0 * pos_grid + x0) * (size_t)hidden;
        const float* p01 = pos_table + (size_t)(y0 * pos_grid + x1) * (size_t)hidden;
        const float* p10 = pos_table + (size_t)(y1 * pos_grid + x0) * (size_t)hidden;
        const float* p11 = pos_table + (size_t)(y1 * pos_grid + x1) * (size_t)hidden;
        float* dst = out + (size_t)s * (size_t)hidden;

        if (accumulate) {
            for (int d = 0; d < hidden; ++d) {
                dst[d] += w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        } else {
            for (int d = 0; d < hidden; ++d) {
                dst[d] = w00 * p00[d] + w01 * p01[d] + w10 * p10[d] + w11 * p11[d];
            }
        }
    }
}

// Build 2D ViT rotary cos/sin tables: head_dim = 72 -> rot_dim = 36 (18 H freqs + 18 W freqs).
inline void build_vit_2d_rope_cos_sin(const int32_t* grid_h,
                                      const int32_t* grid_w,
                                      int total_raw,
                                      int head_dim,
                                      float theta,
                                      std::vector<float>& cos_tbl,
                                      std::vector<float>& sin_tbl) {
    const int rot_dim  = head_dim / 2;
    const int half_rot = rot_dim / 2;
    std::vector<float> inv_freq((size_t)half_rot);
    for (int k = 0; k < half_rot; ++k) {
        inv_freq[(size_t)k] = std::pow(theta, -2.0f * static_cast<float>(k) / static_cast<float>(rot_dim));
    }

    cos_tbl.resize((size_t)total_raw * (size_t)rot_dim);
    sin_tbl.resize((size_t)total_raw * (size_t)rot_dim);
    for (int s = 0; s < total_raw; ++s) {
        const float gh = static_cast<float>(grid_h[s]);
        const float gw = static_cast<float>(grid_w[s]);
        float* c = cos_tbl.data() + (size_t)s * (size_t)rot_dim;
        float* sn = sin_tbl.data() + (size_t)s * (size_t)rot_dim;
        for (int k = 0; k < half_rot; ++k) {
            const float ah = gh * inv_freq[(size_t)k];
            c[k] = std::cos(ah);
            sn[k] = std::sin(ah);
        }
        for (int k = 0; k < half_rot; ++k) {
            const float aw = gw * inv_freq[(size_t)k];
            c[half_rot + k] = std::cos(aw);
            sn[half_rot + k] = std::sin(aw);
        }
    }
}

// Apply 2D ViT rotate_half RoPE to a single [head_dim] vector using cos/sin of length head_dim/2.
inline void apply_vit_2d_rope_vec(float* v,
                                  const float* cos_s,
                                  const float* sin_s,
                                  int head_dim) {
    const int rot_dim = head_dim / 2;
    for (int j = 0; j < rot_dim; ++j) {
        const float c = cos_s[j];
        const float sn = sin_s[j];
        const float v0 = v[j];
        const float v1 = v[j + rot_dim];
        v[j]           = v0 * c - v1 * sn;
        v[j + rot_dim] = v1 * c + v0 * sn;
    }
}

namespace detail {

inline bool load_tensor_f32_either(const MmprojModel& model,
                                   const MmprojTensorInfo& ti,
                                   std::vector<float>& buf,
                                   std::string& err) {
    if (model.mmap_base != nullptr) {
        const uint8_t* ptr = model.tensor_ptr(ti);
        if (!ptr) {
            err = "encode_vit_cpu_fp32: tensor_ptr returned null for " + ti.name;
            return false;
        }
        const int64_t total_elems = ti.ne[0] * ti.ne[1] * ti.ne[2] * ti.ne[3];
        if (total_elems <= 0) {
            err = "encode_vit_cpu_fp32: invalid shape for " + ti.name;
            return false;
        }
        buf.resize((size_t)total_elems);
        if (!MmprojModel::dequant_tensor_f32(ti, ptr, buf.data())) {
            err = "encode_vit_cpu_fp32: dequant_tensor_f32 failed for " + ti.name;
            return false;
        }
        return true;
    }
    return MmprojModel::read_tensor_f32_pread(model.fd, ti, buf, err);
}

// Y[M, N] = X[M, K] @ W[N, K]^T + bias[N] (if add_residual, Y += result).
inline void linear_f32(const float* X, const float* W, const float* bias,
                       float* Y, int M, int N, int K, bool add_residual = false) {
    int m = 0;
    for (; m + 3 < M; m += 4) {
        const float* x0 = X + (size_t)(m + 0) * (size_t)K;
        const float* x1 = X + (size_t)(m + 1) * (size_t)K;
        const float* x2 = X + (size_t)(m + 2) * (size_t)K;
        const float* x3 = X + (size_t)(m + 3) * (size_t)K;
        float* y0 = Y + (size_t)(m + 0) * (size_t)N;
        float* y1 = Y + (size_t)(m + 1) * (size_t)N;
        float* y2 = Y + (size_t)(m + 2) * (size_t)N;
        float* y3 = Y + (size_t)(m + 3) * (size_t)N;
        for (int n = 0; n < N; ++n) {
            const float* wn = W + (size_t)n * (size_t)K;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float wk = wn[k];
                a0 += x0[k] * wk;
                a1 += x1[k] * wk;
                a2 += x2[k] * wk;
                a3 += x3[k] * wk;
            }
            const float b = bias ? bias[n] : 0.0f;
            if (add_residual) {
                y0[n] += a0 + b;
                y1[n] += a1 + b;
                y2[n] += a2 + b;
                y3[n] += a3 + b;
            } else {
                y0[n] = a0 + b;
                y1[n] = a1 + b;
                y2[n] = a2 + b;
                y3[n] = a3 + b;
            }
        }
    }
    for (; m < M; ++m) {
        const float* xm = X + (size_t)m * (size_t)K;
        float* ym = Y + (size_t)m * (size_t)N;
        for (int n = 0; n < N; ++n) {
            const float* wn = W + (size_t)n * (size_t)K;
            float a = 0.0f;
            for (int k = 0; k < K; ++k) a += xm[k] * wn[k];
            const float b = bias ? bias[n] : 0.0f;
            if (add_residual) ym[n] += a + b;
            else              ym[n]  = a + b;
        }
    }
}

}  // namespace detail

// Exact FP32 CPU ViT + PatchMerger forward pass over a heterogeneous cu_seqlens batch.
// Works identically with mmap_base != nullptr AND pread-only fallback (mmap_base == nullptr).
inline bool encode_vit_cpu_fp32(const MmprojModel& model,
                                const PackedImageBatch& batch,
                                std::vector<float>& out_emb_f32,
                                std::string& err) {
    const MmprojMeta& M = model.meta;
    const int total_raw = batch.total_raw;
    const int total_llm = batch.total_llm;

    if (total_raw == 0) {
        out_emb_f32.clear();
        return true;
    }
    if (total_raw < 0 || (total_raw % 4) != 0 || total_llm != total_raw / 4) {
        err = "encode_vit_cpu_fp32: invalid batch total_raw / total_llm";
        return false;
    }
    if (batch.cu_seqlens.size() < 2 || batch.cu_seqlens.front() != 0 ||
        batch.cu_seqlens.back() != total_raw) {
        err = "encode_vit_cpu_fp32: invalid cu_seqlens";
        return false;
    }
    const size_t n_imgs = batch.cu_seqlens.size() - 1u;
    if (batch.img_h_grid.size() != n_imgs || batch.img_w_grid.size() != n_imgs ||
        batch.grid_h.size() != (size_t)total_raw || batch.grid_w.size() != (size_t)total_raw ||
        batch.patches_chw.size() != (size_t)total_raw * 768u) {
        err = "encode_vit_cpu_fp32: batch array sizes inconsistent";
        return false;
    }
    if ((int)model.layers.size() != M.depth ||
        model.patch_w_still.size() != (size_t)M.hidden * 768u ||
        model.patch_b.size() != (size_t)M.hidden ||
        model.pos_embd.size() != (size_t)M.num_pos * (size_t)M.hidden ||
        model.post_ln_w.size() != (size_t)M.hidden ||
        model.post_ln_b.size() != (size_t)M.hidden) {
        err = "encode_vit_cpu_fp32: model weights not loaded";
        return false;
    }

    const int D = M.hidden;      // 1152
    const int H = M.heads;       // 16
    const int Dh = M.head_dim;   // 72
    const int F = M.ffn_hidden;  // 4304 or 4352

    // 1. Patch projection: W_still @ patches_chw + patch_b
    std::vector<float> hidden((size_t)total_raw * (size_t)D);
    detail::linear_f32(batch.patches_chw.data(),
                       model.patch_w_still.data(),
                       model.patch_b.data(),
                       hidden.data(),
                       total_raw, D, 768, false);

    // 2. Endpoint-aligned 48x48 bilinear pos_embed per image in batch
    for (size_t im = 0; im < n_imgs; ++im) {
        const int s0 = batch.cu_seqlens[im];
        const int s1 = batch.cu_seqlens[im + 1u];
        const int len = s1 - s0;
        if (len <= 0) continue;
        interp_pos_embed_48x48(model.pos_embd.data(),
                               M.pos_grid,
                               D,
                               batch.img_h_grid[im],
                               batch.img_w_grid[im],
                               batch.grid_h.data() + s0,
                               batch.grid_w.data() + s0,
                               len,
                               hidden.data() + (size_t)s0 * (size_t)D,
                               true);
    }

    // 3. Precompute 2D ViT RoPE cos/sin table for all tokens in batch
    std::vector<float> rope_cos, rope_sin;
    build_vit_2d_rope_cos_sin(batch.grid_h.data(),
                              batch.grid_w.data(),
                              total_raw,
                              Dh,
                              M.rope_theta,
                              rope_cos,
                              rope_sin);

    // Reusable activation & weight buffers
    std::vector<float> normed((size_t)total_raw * (size_t)D);
    std::vector<float> qkv((size_t)total_raw * (size_t)(3 * D));
    std::vector<float> attn_ctx((size_t)total_raw * (size_t)D);
    std::vector<float> ffn_act((size_t)total_raw * (size_t)F);
    std::vector<float> w_buf, b_buf, w2_buf, b2_buf;
    std::vector<float> attn_scores;

    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(Dh));
    const int rot_dim = Dh / 2;

    // 4. 27 ViT Transformer Blocks
    for (int l = 0; l < M.depth; ++l) {
        const MmprojLayer& L = model.layers[(size_t)l];

        // Pre-attention LayerNorm
        if (!detail::load_tensor_f32_either(model, L.ln1_w, w_buf, err) ||
            !detail::load_tensor_f32_either(model, L.ln1_b, b_buf, err)) {
            return false;
        }
        layer_norm_f32(hidden.data(), w_buf.data(), b_buf.data(),
                       normed.data(), total_raw, D, M.ln_eps);

        // Fused QKV projection [total_raw, 1152] -> [total_raw, 3456]
        if (!detail::load_tensor_f32_either(model, L.qkv_w, w_buf, err) ||
            !detail::load_tensor_f32_either(model, L.qkv_b, b_buf, err)) {
            return false;
        }
        detail::linear_f32(normed.data(), w_buf.data(), b_buf.data(),
                           qkv.data(), total_raw, 3 * D, D, false);

        // Apply 2D ViT rotate_half RoPE to Q and K (all heads)
        for (int s = 0; s < total_raw; ++s) {
            float* qs = qkv.data() + (size_t)s * (size_t)(3 * D);
            float* ks = qs + D;
            const float* cs = rope_cos.data() + (size_t)s * (size_t)rot_dim;
            const float* sn = rope_sin.data() + (size_t)s * (size_t)rot_dim;
            for (int h = 0; h < H; ++h) {
                apply_vit_2d_rope_vec(qs + h * Dh, cs, sn, Dh);
                apply_vit_2d_rope_vec(ks + h * Dh, cs, sn, Dh);
            }
        }

        // Bidirectional (unmasked!) per-image cu_seqlens multi-head attention
        for (size_t im = 0; im < n_imgs; ++im) {
            const int s0 = batch.cu_seqlens[im];
            const int s1 = batch.cu_seqlens[im + 1u];
            const int seq = s1 - s0;
            if (seq <= 0) continue;
            if ((int)attn_scores.size() < seq) attn_scores.resize((size_t)seq);

            for (int h = 0; h < H; ++h) {
                for (int i = 0; i < seq; ++i) {
                    const int si = s0 + i;
                    const float* qi = qkv.data() + (size_t)si * (size_t)(3 * D) + (size_t)h * (size_t)Dh;
                    float max_s = -std::numeric_limits<float>::infinity();
                    for (int j = 0; j < seq; ++j) {
                        const int sj = s0 + j;
                        const float* kj = qkv.data() + (size_t)sj * (size_t)(3 * D) + (size_t)D + (size_t)h * (size_t)Dh;
                        float dot = 0.0f;
                        for (int d = 0; d < Dh; ++d) dot += qi[d] * kj[d];
                        const float sc = dot * attn_scale;
                        attn_scores[(size_t)j] = sc;
                        if (sc > max_s) max_s = sc;
                    }
                    double sum_e = 0.0;
                    for (int j = 0; j < seq; ++j) {
                        const float e = std::exp(attn_scores[(size_t)j] - max_s);
                        attn_scores[(size_t)j] = e;
                        sum_e += static_cast<double>(e);
                    }
                    const float inv_e = static_cast<float>(1.0 / sum_e);
                    float* oi = attn_ctx.data() + (size_t)si * (size_t)D + (size_t)h * (size_t)Dh;
                    for (int d = 0; d < Dh; ++d) oi[d] = 0.0f;
                    for (int j = 0; j < seq; ++j) {
                        const float w = attn_scores[(size_t)j] * inv_e;
                        const int sj = s0 + j;
                        const float* vj = qkv.data() + (size_t)sj * (size_t)(3 * D) + (size_t)(2 * D) + (size_t)h * (size_t)Dh;
                        for (int d = 0; d < Dh; ++d) oi[d] += w * vj[d];
                    }
                }
            }
        }

        // Attention output projection + residual add
        if (!detail::load_tensor_f32_either(model, L.out_w, w_buf, err) ||
            !detail::load_tensor_f32_either(model, L.out_b, b_buf, err)) {
            return false;
        }
        detail::linear_f32(attn_ctx.data(), w_buf.data(), b_buf.data(),
                           hidden.data(), total_raw, D, D, true);

        // Pre-MLP LayerNorm
        if (!detail::load_tensor_f32_either(model, L.ln2_w, w_buf, err) ||
            !detail::load_tensor_f32_either(model, L.ln2_b, b_buf, err)) {
            return false;
        }
        layer_norm_f32(hidden.data(), w_buf.data(), b_buf.data(),
                       normed.data(), total_raw, D, M.ln_eps);

        // MLP up [1152 -> ffn_hidden] + gelu_pytorch_tanh
        if (!detail::load_tensor_f32_either(model, L.up_w, w_buf, err) ||
            !detail::load_tensor_f32_either(model, L.up_b, b_buf, err)) {
            return false;
        }
        detail::linear_f32(normed.data(), w_buf.data(), b_buf.data(),
                           ffn_act.data(), total_raw, F, D, false);
        for (float& v : ffn_act) v = gelu_pytorch_tanh(v);

        // MLP down [ffn_hidden -> 1152] + residual add
        if (!detail::load_tensor_f32_either(model, L.down_w, w_buf, err) ||
            !detail::load_tensor_f32_either(model, L.down_b, b_buf, err)) {
            return false;
        }
        detail::linear_f32(ffn_act.data(), w_buf.data(), b_buf.data(),
                           hidden.data(), total_raw, D, F, true);
    }

    // 5. PatchMerger: v.post_ln(1152) -> zero-copy [total_llm, 4608] -> mm.0 -> exact erf GELU -> mm.2
    layer_norm_f32(hidden.data(), model.post_ln_w.data(), model.post_ln_b.data(),
                   normed.data(), total_raw, D, M.ln_eps);

    const int merged_dim = D * (M.spatial_merge * M.spatial_merge); // 4608
    std::vector<float> mm0_out((size_t)total_llm * (size_t)merged_dim);
    if (!detail::load_tensor_f32_either(model, model.merger.mm0_w, w_buf, err) ||
        !detail::load_tensor_f32_either(model, model.merger.mm0_b, b_buf, err)) {
        return false;
    }
    detail::linear_f32(normed.data(), w_buf.data(), b_buf.data(),
                       mm0_out.data(), total_llm, merged_dim, merged_dim, false);
    for (float& v : mm0_out) v = gelu_exact_erf(v);

    if (!detail::load_tensor_f32_either(model, model.merger.mm2_w, w2_buf, err) ||
        !detail::load_tensor_f32_either(model, model.merger.mm2_b, b2_buf, err)) {
        return false;
    }
    out_emb_f32.resize((size_t)total_llm * (size_t)M.out_dim);
    detail::linear_f32(mm0_out.data(), w2_buf.data(), b2_buf.data(),
                       out_emb_f32.data(), total_llm, M.out_dim, merged_dim, false);
    return true;
}

}  // namespace vis
}  // namespace gx
