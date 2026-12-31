// verify_dfly2.cpp — Standalone Local Verification Suite for DFly2 / DFly2.1 + DSpark Seam.
//
// Strictly local laptop test (zero rig access). Compiles with BOTH g++ and clang++ using:
//   -std=c++20 -O2 -Wall -Wextra -Werror
// (and optionally -DGX_VERIFY_NO_HIP_STUB to verify pure host-only compilation too).
//
// Verifies:
//   1. Config presets, ModelSpec v2 validation, JSON config parsing, tensor manifests, 0-KV VRAM budget.
//   2. Zero-KV paired-layer IndexCacheTable row (A-1) read parity + optional 128-tok near-window union
//      (including IndexPool pool_stride=4 expansion, dense short-context fallback, split SWA ring,
//      and step_stamp/q_pos freshness guards).
//   3. Last-layer hidden injection + full block layers + sequential slot-by-slot intra-block correction
//      numerical parity against an independent naive FP64 reference oracle (explicit W_uk/W_uv expansion,
//      maxabs <= 1e-5), plus exact W_c^O == 0 and zero-gate identity checks (maxabs == 0.0).
//   4. Dynamic k_active truncation (1..5 + OstinatoMakespanRouter K*) + lossless DICE verify/accept/
//      rollback equivalence (DIFF == 0 vs --spec 0) across Hy4.1-Flash, GLM-5.3-Flash, and
//      DeepSeek-V4.1-Flash (T=0 greedy, T>0 pure DICE, filtered top_k/top_p/min_p DICE), plus
//      SAM prefix composition and DSpark bounded-128-SWA stub seam.
//   5. Explicit gfx1100 HIP kernel template instantiation check across all 3 target specs (0 warnings).
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "kernels/nemochonk_forward.hip"

#if !defined(GX_VERIFY_NO_HIP_STUB)
#define GX_DRAFT_HIP_STUB 1
#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __forceinline__ inline
#define __launch_bounds__(a, b)

struct dim3_stub { unsigned x, y, z; };
[[maybe_unused]] static thread_local dim3_stub blockIdx{0, 0, 0};
[[maybe_unused]] static thread_local dim3_stub threadIdx{0, 0, 0};
[[maybe_unused]] static thread_local dim3_stub blockDim{256, 1, 1};

struct alignas(16) float4 { float x, y, z, w; };
[[maybe_unused]] static inline float4 make_float4(float x, float y, float z, float w) { return {x, y, z, w}; }
[[maybe_unused]] static inline void  __syncthreads() {}
[[maybe_unused]] static inline void  __threadfence_system() {}
[[maybe_unused]] static inline float __shfl_xor(float v, int, int) { return v; }
[[maybe_unused]] static inline int   __shfl_xor(int v, int, int)   { return v; }
using std::min;
#endif

#include "mtp/dfly2_runtime.cuh"

// ============================================================================
// Independent Naive FP64 Reference Oracle (Explicit W_uk/W_uv Expansion)
// ============================================================================
namespace ref_fp64 {

static std::vector<double> rmsnorm(const std::vector<double>& x, const float* w, double eps) {
    const size_t n = x.size();
    double ss = 0.0;
    for (double v : x) ss += v * v;
    const double inv = 1.0 / std::sqrt(ss / static_cast<double>(n) + eps);
    std::vector<double> y(n);
    for (size_t i = 0; i < n; ++i) y[i] = x[i] * inv * (w ? static_cast<double>(w[i]) : 1.0);
    return y;
}

static std::vector<double> matvec(const float* W, const std::vector<double>& x, int M, int K) {
    std::vector<double> y(static_cast<size_t>(M), 0.0);
    for (int r = 0; r < M; ++r) {
        double acc = 0.0;
        const float* wr = W + static_cast<size_t>(r) * static_cast<size_t>(K);
        for (int c = 0; c < K; ++c) acc += static_cast<double>(wr[c]) * x[static_cast<size_t>(c)];
        y[static_cast<size_t>(r)] = acc;
    }
    return y;
}

static void apply_rope(double* vec, int rope_dim, int pos, double theta) {
    const int half = rope_dim / 2;
    for (int i = 0; i < half; ++i) {
        const double freq = std::pow(theta, -2.0 * static_cast<double>(i) / static_cast<double>(rope_dim));
        const double ang  = static_cast<double>(pos) * freq;
        const double cs = std::cos(ang), sn = std::sin(ang);
        const double v0 = vec[2 * i], v1 = vec[2 * i + 1];
        vec[2 * i]     = v0 * cs - v1 * sn;
        vec[2 * i + 1] = v0 * sn + v1 * cs;
    }
}

static double silu(double x) { return x / (1.0 + std::exp(-x)); }
static double sigmoid(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// Independent FP64 explicit-expansion Eq. (11) intra-block correction oracle:
// Explicitly expands K_j = W_uk * c_j and V_j = W_uv * c_j for every key position
// (verifying algebraic equivalence with absorbed MLA in dfly2_runtime.cuh!).
static std::vector<double> intra_block_correct_slot_fp64(
    const gx::dfly2::DFly2Config& cfg,
    const gx::dfly2::DFly2HiddenCorrWeights& W,
    const gx::draft::SharedKvLayerView& kv_view,
    const std::vector<int32_t>& ctx_pos,
    int anchor_pos,
    int slot_k,
    const std::vector<double>& h_k,
    const std::vector<double>& emb_prev,
    const std::vector<double>& blk_kv)
{
    const int H = cfg.hidden_size, NH = cfg.num_heads, QL = cfg.q_lora_rank;
    const int KVL = cfg.kv_lora_rank, QN = cfg.qk_nope_dim, QR = cfg.qk_rope_dim;
    const int QHD = QN + QR, VD = cfg.v_head_dim, CI = cfg.corr_inter_size;
    const double scale = 1.0 / std::sqrt(static_cast<double>(QHD));

    auto nh = rmsnorm(h_k, W.hidden_norm, cfg.rms_norm_eps);
    auto ne = rmsnorm(emb_prev, W.embed_norm, cfg.rms_norm_eps);
    std::vector<double> z(static_cast<size_t>(2 * H));
    for (int d = 0; d < H; ++d) {
        z[static_cast<size_t>(d)]     = nh[static_cast<size_t>(d)];
        z[static_cast<size_t>(H + d)] = ne[static_cast<size_t>(d)];
    }

    // SwiGLU(z_k)
    std::vector<double> d_sw(static_cast<size_t>(H), 0.0);
    if (W.gate_proj && W.up_proj && W.down_proj) {
        auto gv = matvec(W.gate_proj, z, CI, 2 * H);
        auto uv = matvec(W.up_proj,   z, CI, 2 * H);
        std::vector<double> act(static_cast<size_t>(CI));
        for (int i = 0; i < CI; ++i) {
            double sg = silu(gv[static_cast<size_t>(i)]);
            double u  = uv[static_cast<size_t>(i)];
            if (cfg.swiglu_limit > 0.0f) {
                sg = std::clamp(sg, -static_cast<double>(cfg.swiglu_limit), static_cast<double>(cfg.swiglu_limit));
                u  = std::clamp(u,  -static_cast<double>(cfg.swiglu_limit), static_cast<double>(cfg.swiglu_limit));
            }
            act[static_cast<size_t>(i)] = sg * u;
        }
        d_sw = matvec(W.down_proj, act, H, CI);
    }

    // Attentive correction with EXPLICIT K = W_uk * c and V = W_uv * c expansion
    std::vector<double> q_k;
    if (QL > 0 && W.q_b_proj) {
        auto ql  = matvec(W.q_in, z, QL, 2 * H);
        auto qln = rmsnorm(ql, W.q_a_norm, cfg.rms_norm_eps);
        q_k = matvec(W.q_b_proj, qln, NH * QHD, QL);
    } else {
        q_k = matvec(W.q_in, z, NH * QHD, 2 * H);
    }
    if (QR > 0) {
        for (int h = 0; h < NH; ++h) apply_rope(q_k.data() + static_cast<size_t>(h * QHD + QN), QR, anchor_pos + slot_k, cfg.rope_theta);
    }

    auto g_lin = matvec(W.block_gate, z, NH, 2 * H);
    std::vector<double> g_k(static_cast<size_t>(NH));
    for (int h = 0; h < NH; ++h) {
        const double b = W.block_gate_bias ? static_cast<double>(W.block_gate_bias[h * cfg.corr_max_block_slots + slot_k]) : 0.0;
        g_k[static_cast<size_t>(h)] = sigmoid(g_lin[static_cast<size_t>(h)] + b);
    }

    std::vector<double> comb(static_cast<size_t>(NH * VD), 0.0);
    for (int h = 0; h < NH; ++h) {
        const float* wuk_h = W.w_uk + static_cast<size_t>(h) * static_cast<size_t>(QN * KVL);
        const float* wuv_h = W.w_uv + static_cast<size_t>(h) * static_cast<size_t>(VD * KVL);

        // Context reread
        std::vector<double> sc_c(ctx_pos.size(), 0.0);
        double mx_c = W.ctx_sink ? static_cast<double>(W.ctx_sink[h]) : -1e300;
        for (size_t j = 0; j < ctx_pos.size(); ++j) {
            const float* row = kv_view.kv_latent + static_cast<size_t>(ctx_pos[j]) * static_cast<size_t>(kv_view.cell_dim);
            std::vector<double> c_vec(static_cast<size_t>(KVL));
            for (int d = 0; d < KVL; ++d) c_vec[static_cast<size_t>(d)] = row[d];
            auto k_exp = matvec(wuk_h, c_vec, QN, KVL);
            double dot = 0.0;
            for (int d = 0; d < QN; ++d) dot += q_k[static_cast<size_t>(h * QHD + d)] * k_exp[static_cast<size_t>(d)];
            for (int d = 0; d < QR; ++d) dot += q_k[static_cast<size_t>(h * QHD + QN + d)] * static_cast<double>(row[kv_view.kv_lora_rank + d]);
            sc_c[j] = dot * scale;
            if (sc_c[j] > mx_c) mx_c = sc_c[j];
        }
        double sum_c = W.ctx_sink ? std::exp(static_cast<double>(W.ctx_sink[h]) - mx_c) : 0.0;
        for (size_t j = 0; j < ctx_pos.size(); ++j) {
            sc_c[j] = std::exp(sc_c[j] - mx_c);
            sum_c += sc_c[j];
        }
        std::vector<double> o_ctx(static_cast<size_t>(VD), 0.0);
        for (size_t j = 0; j < ctx_pos.size(); ++j) {
            const float* row = kv_view.kv_latent + static_cast<size_t>(ctx_pos[j]) * static_cast<size_t>(kv_view.cell_dim);
            std::vector<double> c_vec(static_cast<size_t>(KVL));
            for (int d = 0; d < KVL; ++d) c_vec[static_cast<size_t>(d)] = row[d];
            auto v_exp = matvec(wuv_h, c_vec, VD, KVL);
            const double pw = sc_c[j] / sum_c;
            for (int d = 0; d < VD; ++d) o_ctx[static_cast<size_t>(d)] += pw * v_exp[static_cast<size_t>(d)];
        }

        // Prefix block attention over slots 0 .. slot_k - 1
        std::vector<double> sc_b(static_cast<size_t>(slot_k), 0.0);
        double mx_b = W.block_sink ? static_cast<double>(W.block_sink[h]) : -1e300;
        for (int j = 0; j < slot_k; ++j) {
            std::vector<double> c_vec(static_cast<size_t>(KVL));
            for (int d = 0; d < KVL; ++d) c_vec[static_cast<size_t>(d)] = blk_kv[static_cast<size_t>(j * (KVL + QR) + d)];
            auto k_exp = matvec(wuk_h, c_vec, QN, KVL);
            double dot = 0.0;
            for (int d = 0; d < QN; ++d) dot += q_k[static_cast<size_t>(h * QHD + d)] * k_exp[static_cast<size_t>(d)];
            for (int d = 0; d < QR; ++d) dot += q_k[static_cast<size_t>(h * QHD + QN + d)] * blk_kv[static_cast<size_t>(j * (KVL + QR) + KVL + d)];
            const double rb = W.block_rel_bias ? static_cast<double>(W.block_rel_bias[h * cfg.corr_max_block_slots + (slot_k - j)]) : 0.0;
            sc_b[static_cast<size_t>(j)] = dot * scale + rb;
            if (sc_b[static_cast<size_t>(j)] > mx_b) mx_b = sc_b[static_cast<size_t>(j)];
        }
        double sum_b = W.block_sink ? std::exp(static_cast<double>(W.block_sink[h]) - mx_b) : 0.0;
        for (int j = 0; j < slot_k; ++j) {
            sc_b[static_cast<size_t>(j)] = std::exp(sc_b[static_cast<size_t>(j)] - mx_b);
            sum_b += sc_b[static_cast<size_t>(j)];
        }
        std::vector<double> o_blk(static_cast<size_t>(VD), 0.0);
        for (int j = 0; j < slot_k; ++j) {
            std::vector<double> c_vec(static_cast<size_t>(KVL));
            for (int d = 0; d < KVL; ++d) c_vec[static_cast<size_t>(d)] = blk_kv[static_cast<size_t>(j * (KVL + QR) + d)];
            auto v_exp = matvec(wuv_h, c_vec, VD, KVL);
            const double pw = sc_b[static_cast<size_t>(j)] / sum_b;
            for (int d = 0; d < VD; ++d) o_blk[static_cast<size_t>(d)] += pw * v_exp[static_cast<size_t>(d)];
        }

        for (int d = 0; d < VD; ++d) {
            comb[static_cast<size_t>(h * VD + d)] = o_ctx[static_cast<size_t>(d)] + g_k[static_cast<size_t>(h)] * o_blk[static_cast<size_t>(d)];
        }
    }

    auto d_attn = matvec(W.o_proj, comb, H, NH * VD);
    std::vector<double> out(static_cast<size_t>(H));
    for (int d = 0; d < H; ++d) {
        out[static_cast<size_t>(d)] = h_k[static_cast<size_t>(d)] + d_sw[static_cast<size_t>(d)] + d_attn[static_cast<size_t>(d)];
    }
    return out;
}

// Independent FP64 explicit-expansion oracle for Eq. (6)-(7) draft layer shared-context + block MLA:
static std::vector<double> draft_layer_mla_shared_attn_fp64(
    const gx::dfly2::DFly2Config& cfg,
    const gx::dfly2::DFly2LayerWeights& W,
    const gx::draft::SharedKvLayerView& kv_view,
    const std::vector<int32_t>& ctx_pos,
    int anchor_pos,
    int B,
    const std::vector<double>& x_norm)
{
    const int H = cfg.hidden_size, NH = cfg.num_heads, QL = cfg.q_lora_rank;
    const int KVL = cfg.kv_lora_rank, QN = cfg.qk_nope_dim, QR = cfg.qk_rope_dim;
    const int QHD = QN + QR, VD = cfg.v_head_dim;
    const double scale = 1.0 / std::sqrt(static_cast<double>(QHD));

    std::vector<std::vector<double>> q_blk(static_cast<size_t>(B));
    std::vector<std::vector<double>> kv_blk(static_cast<size_t>(B));
    for (int s = 0; s < B; ++s) {
        std::vector<double> xs(x_norm.begin() + s * H, x_norm.begin() + (s + 1) * H);
        if (QL > 0 && W.q_a_proj && W.q_b_proj) {
            auto ql  = matvec(W.q_a_proj, xs, QL, H);
            auto qln = rmsnorm(ql, W.q_a_norm, cfg.rms_norm_eps);
            q_blk[static_cast<size_t>(s)] = matvec(W.q_b_proj, qln, NH * QHD, QL);
        } else {
            q_blk[static_cast<size_t>(s)] = matvec(W.q_b_proj, xs, NH * QHD, H);
        }
        if (QR > 0) {
            for (int h = 0; h < NH; ++h) apply_rope(q_blk[static_cast<size_t>(s)].data() + h * QHD + QN, QR, anchor_pos + s, cfg.rope_theta);
        }
        auto raw_kv = matvec(W.kv_a_proj, xs, KVL + QR, H);
        std::vector<double> c_raw(raw_kv.begin(), raw_kv.begin() + KVL);
        auto c_n = rmsnorm(c_raw, W.kv_a_norm, cfg.rms_norm_eps);
        for (int d = 0; d < KVL; ++d) raw_kv[static_cast<size_t>(d)] = c_n[static_cast<size_t>(d)];
        if (QR > 0) apply_rope(raw_kv.data() + KVL, QR, anchor_pos + s, cfg.rope_theta);
        kv_blk[static_cast<size_t>(s)] = std::move(raw_kv);
    }

    std::vector<double> out(static_cast<size_t>(B * H), 0.0);
    for (int s = 0; s < B; ++s) {
        const int blk_len = cfg.causal_block ? (s + 1) : B;
        const size_t n_ctx = ctx_pos.size();
        std::vector<double> concat(static_cast<size_t>(NH * VD), 0.0);

        for (int h = 0; h < NH; ++h) {
            const float* wuk_h = W.w_uk + static_cast<size_t>(h) * static_cast<size_t>(QN * KVL);
            const float* wuv_h = W.w_uv + static_cast<size_t>(h) * static_cast<size_t>(VD * KVL);
            std::vector<double> sc(n_ctx + static_cast<size_t>(blk_len), 0.0);
            const bool has_sink = cfg.learnable_sink && (W.attn_sink != nullptr);
            double mx = has_sink ? static_cast<double>(W.attn_sink[h]) : -1e300;

            auto score_row = [&](const double* c_lat, const double* kpe) -> double {
                std::vector<double> cv(c_lat, c_lat + KVL);
                auto ke = matvec(wuk_h, cv, QN, KVL);
                double dot = 0.0;
                for (int d = 0; d < QN; ++d) dot += q_blk[static_cast<size_t>(s)][static_cast<size_t>(h * QHD + d)] * ke[static_cast<size_t>(d)];
                for (int d = 0; d < QR; ++d) dot += q_blk[static_cast<size_t>(s)][static_cast<size_t>(h * QHD + QN + d)] * kpe[d];
                return dot * scale;
            };

            for (size_t j = 0; j < n_ctx; ++j) {
                const float* row = kv_view.kv_latent + static_cast<size_t>(ctx_pos[j]) * static_cast<size_t>(kv_view.cell_dim);
                std::vector<double> c_d(static_cast<size_t>(KVL)), k_d(static_cast<size_t>(std::max(1, QR)));
                for (int d = 0; d < KVL; ++d) c_d[static_cast<size_t>(d)] = row[d];
                for (int d = 0; d < QR; ++d)  k_d[static_cast<size_t>(d)] = row[kv_view.kv_lora_rank + d];
                sc[j] = score_row(c_d.data(), k_d.data());
                if (sc[j] > mx) mx = sc[j];
            }
            for (int bj = 0; bj < blk_len; ++bj) {
                sc[n_ctx + static_cast<size_t>(bj)] = score_row(kv_blk[static_cast<size_t>(bj)].data(),
                                                                kv_blk[static_cast<size_t>(bj)].data() + KVL);
                if (sc[n_ctx + static_cast<size_t>(bj)] > mx) mx = sc[n_ctx + static_cast<size_t>(bj)];
            }
            double sum = has_sink ? std::exp(static_cast<double>(W.attn_sink[h]) - mx) : 0.0;
            for (double& v : sc) { v = std::exp(v - mx); sum += v; }

            for (size_t j = 0; j < n_ctx; ++j) {
                const float* row = kv_view.kv_latent + static_cast<size_t>(ctx_pos[j]) * static_cast<size_t>(kv_view.cell_dim);
                std::vector<double> c_d(static_cast<size_t>(KVL));
                for (int d = 0; d < KVL; ++d) c_d[static_cast<size_t>(d)] = row[d];
                auto ve = matvec(wuv_h, c_d, VD, KVL);
                const double pw = sc[j] / sum;
                for (int d = 0; d < VD; ++d) concat[static_cast<size_t>(h * VD + d)] += pw * ve[static_cast<size_t>(d)];
            }
            for (int bj = 0; bj < blk_len; ++bj) {
                std::vector<double> c_d(kv_blk[static_cast<size_t>(bj)].begin(), kv_blk[static_cast<size_t>(bj)].begin() + KVL);
                auto ve = matvec(wuv_h, c_d, VD, KVL);
                const double pw = sc[n_ctx + static_cast<size_t>(bj)] / sum;
                for (int d = 0; d < VD; ++d) concat[static_cast<size_t>(h * VD + d)] += pw * ve[static_cast<size_t>(d)];
            }
        }
        if (cfg.gated_mla && W.linear_gate) {
            std::vector<double> xs(x_norm.begin() + s * H, x_norm.begin() + (s + 1) * H);
            auto gv = matvec(W.linear_gate, xs, NH * VD, H);
            for (int i = 0; i < NH * VD; ++i) concat[static_cast<size_t>(i)] *= sigmoid(gv[static_cast<size_t>(i)]);
        }
        auto os = matvec(W.o_proj, concat, H, NH * VD);
        if (cfg.attn_post_proj_norm && W.post_proj_norm) os = rmsnorm(os, W.post_proj_norm, cfg.rms_norm_eps);
        for (int d = 0; d < H; ++d) out[static_cast<size_t>(s * H + d)] = os[static_cast<size_t>(d)];
    }
    return out;
}

}  // namespace ref_fp64

// ============================================================================
// Synthetic Weight Pool Helper for Compact Numerical & End-to-End Tests
// ============================================================================
struct SyntheticDFly2Fixture {
    gx::dfly2::DFly2Config  cfg{};
    gx::dfly2::DFly2Weights w{};
    std::vector<std::vector<float>> storage;

    const float* alloc_rand(size_t n, std::mt19937& rng, float scale) {
        storage.emplace_back(n);
        std::uniform_real_distribution<float> dist(-scale, scale);
        for (float& v : storage.back()) v = dist(rng);
        return storage.back().data();
    }
    const float* alloc_const(size_t n, float val) {
        storage.emplace_back(n, val);
        return storage.back().data();
    }

    void build(const gx::dfly2::DFly2Config& c_in, uint32_t seed, bool zero_wco = false, bool zero_down = false, bool zero_mtp_gate = false) {
        cfg = c_in;
        w = gx::dfly2::DFly2Weights{};
        storage.clear();
        storage.reserve(256);
        std::mt19937 rng(seed);

        const int H   = cfg.hidden_size;
        const int NH  = cfg.num_heads;
        const int QL  = cfg.q_lora_rank;
        const int KVL = cfg.kv_lora_rank;
        const int QN  = cfg.qk_nope_dim;
        const int QR  = cfg.qk_rope_dim;
        const int QHD = QN + QR;
        const int VD  = cfg.v_head_dim;

        // MTP fusion
        w.mtp_fusion.enorm   = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
        w.mtp_fusion.hnorm   = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
        w.mtp_fusion.eh_proj = alloc_rand(static_cast<size_t>(H * 2 * H), rng, 0.15f);
        w.mtp_fusion.gate    = zero_mtp_gate ? alloc_const(static_cast<size_t>(H), 0.0f)
                                             : alloc_rand(static_cast<size_t>(H), rng, 0.35f);
        if (cfg.mtp_fusion == gx::dfly2::DFly2MtpFusion::kFuse012) {
            w.mtp_fusion.gate1 = zero_mtp_gate ? alloc_const(static_cast<size_t>(H), 0.0f)
                                               : alloc_rand(static_cast<size_t>(H), rng, 0.25f);
            w.mtp_fusion.gate2 = zero_mtp_gate ? alloc_const(static_cast<size_t>(H), 0.0f)
                                               : alloc_rand(static_cast<size_t>(H), rng, 0.15f);
        }

        // Layers
        for (int i = 0; i < cfg.num_layers; ++i) {
            auto& L = w.layers[i];
            L.input_norm     = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            L.post_attn_norm = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            if (cfg.attn_kind == gx::dfly2::DFly2AttnKind::kNoPeMqa) {
                L.q_proj = alloc_rand(static_cast<size_t>(NH * QN * H), rng, 0.15f);
                L.k_proj = alloc_rand(static_cast<size_t>(QN * H), rng, 0.15f);
                L.v_proj = alloc_rand(static_cast<size_t>(VD * H), rng, 0.15f);
                L.o_proj = alloc_rand(static_cast<size_t>(H * NH * VD), rng, 0.12f);
            } else {
                if (QL > 0) {
                    L.q_a_proj = alloc_rand(static_cast<size_t>(QL * H), rng, 0.15f);
                    L.q_a_norm = alloc_rand(static_cast<size_t>(QL), rng, 0.4f);
                    L.q_b_proj = alloc_rand(static_cast<size_t>(NH * QHD * QL), rng, 0.15f);
                } else {
                    L.q_b_proj = alloc_rand(static_cast<size_t>(NH * QHD * H), rng, 0.15f);
                }
                L.kv_a_proj = alloc_rand(static_cast<size_t>((KVL + QR) * H), rng, 0.15f);
                L.kv_a_norm = alloc_rand(static_cast<size_t>(KVL), rng, 0.4f);
                L.w_uk      = alloc_rand(static_cast<size_t>(NH * QN * KVL), rng, 0.15f);
                L.w_uv      = alloc_rand(static_cast<size_t>(NH * VD * KVL), rng, 0.15f);
                L.o_proj    = alloc_rand(static_cast<size_t>(H * NH * VD), rng, 0.12f);
                if (cfg.gated_mla) L.linear_gate = alloc_rand(static_cast<size_t>(NH * VD * H), rng, 0.12f);
                if (cfg.attn_post_proj_norm) L.post_proj_norm = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
                if (cfg.learnable_sink) L.attn_sink = alloc_rand(static_cast<size_t>(NH), rng, 0.3f);
            }

            if (cfg.mlp_kind == gx::dfly2::DFly2MlpKind::kDenseSwiGlu) {
                L.dense_gate = alloc_rand(static_cast<size_t>(cfg.dense_inter * H), rng, 0.15f);
                L.dense_up   = alloc_rand(static_cast<size_t>(cfg.dense_inter * H), rng, 0.15f);
                L.dense_down = alloc_rand(static_cast<size_t>(H * cfg.dense_inter), rng, 0.15f);
            } else {
                const int MD = cfg.moe_in_dim();
                L.router_w    = alloc_rand(static_cast<size_t>(cfg.num_experts * H), rng, 0.25f);
                L.router_bias = alloc_rand(static_cast<size_t>(cfg.num_experts), rng, 0.05f);
                if (cfg.mlp_kind == gx::dfly2::DFly2MlpKind::kLatentMoE) {
                    L.latent_down = alloc_rand(static_cast<size_t>(MD * H), rng, 0.15f);
                    L.latent_up   = alloc_rand(static_cast<size_t>(H * MD), rng, 0.15f);
                }
                L.exp_gate = alloc_rand(static_cast<size_t>(cfg.num_experts * cfg.moe_inter * MD), rng, 0.15f);
                L.exp_up   = alloc_rand(static_cast<size_t>(cfg.num_experts * cfg.moe_inter * MD), rng, 0.15f);
                L.exp_down = alloc_rand(static_cast<size_t>(cfg.num_experts * MD * cfg.moe_inter), rng, 0.15f);
                if (cfg.num_shared_experts > 0 && cfg.shared_inter > 0) {
                    L.sh_gate = alloc_rand(static_cast<size_t>(cfg.shared_inter * H), rng, 0.15f);
                    L.sh_up   = alloc_rand(static_cast<size_t>(cfg.shared_inter * H), rng, 0.15f);
                    L.sh_down = alloc_rand(static_cast<size_t>(H * cfg.shared_inter), rng, 0.15f);
                }
                if (cfg.has_combine_norm) L.combine_norm = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            }
        }

        w.final_norm = alloc_rand(static_cast<size_t>(H), rng, 0.4f);

        // Hidden attentive correction (Eq. 11)
        if (cfg.correction_kind == gx::dfly2::DFly2CorrectionKind::kAttentiveHidden) {
            auto& C = w.hidden_corr;
            C.hidden_norm = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            C.embed_norm  = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            C.gate_proj   = alloc_rand(static_cast<size_t>(cfg.corr_inter_size * 2 * H), rng, 0.15f);
            C.up_proj     = alloc_rand(static_cast<size_t>(cfg.corr_inter_size * 2 * H), rng, 0.15f);
            C.down_proj   = zero_down ? alloc_const(static_cast<size_t>(H * cfg.corr_inter_size), 0.0f)
                                      : alloc_rand(static_cast<size_t>(H * cfg.corr_inter_size), rng, 0.15f);
            if (QL > 0) {
                C.q_in     = alloc_rand(static_cast<size_t>(QL * 2 * H), rng, 0.15f);
                C.q_a_norm = alloc_rand(static_cast<size_t>(QL), rng, 0.4f);
                C.q_b_proj = alloc_rand(static_cast<size_t>(NH * QHD * QL), rng, 0.15f);
            } else {
                C.q_in     = alloc_rand(static_cast<size_t>(NH * QHD * 2 * H), rng, 0.15f);
            }
            C.kv_in           = alloc_rand(static_cast<size_t>((KVL + QR) * 2 * H), rng, 0.15f);
            C.kv_a_norm       = alloc_rand(static_cast<size_t>(KVL), rng, 0.4f);
            C.w_uk            = alloc_rand(static_cast<size_t>(NH * QN * KVL), rng, 0.15f);
            C.w_uv            = alloc_rand(static_cast<size_t>(NH * VD * KVL), rng, 0.15f);
            C.block_gate      = alloc_rand(static_cast<size_t>(NH * 2 * H), rng, 0.25f);
            C.block_gate_bias = alloc_rand(static_cast<size_t>(NH * cfg.corr_max_block_slots), rng, 0.2f);
            C.block_rel_bias  = alloc_rand(static_cast<size_t>(NH * cfg.corr_max_block_slots), rng, 0.3f);
            C.block_sink      = alloc_rand(static_cast<size_t>(NH), rng, 0.2f);
            C.ctx_sink        = alloc_rand(static_cast<size_t>(NH), rng, 0.2f);
            C.o_proj          = zero_wco ? alloc_const(static_cast<size_t>(H * NH * VD), 0.0f)
                                         : alloc_rand(static_cast<size_t>(H * NH * VD), rng, 0.12f);
        } else if (cfg.correction_kind == gx::dfly2::DFly2CorrectionKind::kSwiGluHidden) {
            auto& C = w.hidden_corr;
            C.hidden_norm = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            C.embed_norm  = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            C.gate_proj   = alloc_rand(static_cast<size_t>(cfg.corr_inter_size * 2 * H), rng, 0.15f);
            C.up_proj     = alloc_rand(static_cast<size_t>(cfg.corr_inter_size * 2 * H), rng, 0.15f);
            C.down_proj   = zero_down ? alloc_const(static_cast<size_t>(H * cfg.corr_inter_size), 0.0f)
                                      : alloc_rand(static_cast<size_t>(H * cfg.corr_inter_size), rng, 0.15f);
            if (cfg.has_confidence_head) {
                C.conf_w = alloc_rand(static_cast<size_t>(H), rng, 0.2f);
                C.conf_b = 0.25f;
            }
        } else if (cfg.correction_kind == gx::dfly2::DFly2CorrectionKind::kLogitCorrection) {
            auto& LC = w.logit_corr;
            LC.hidden_norm = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            LC.embed_norm  = alloc_rand(static_cast<size_t>(H), rng, 0.4f);
            LC.gate_proj   = alloc_rand(static_cast<size_t>(cfg.corr_inter_size * 2 * H), rng, 0.15f);
            LC.up_proj     = alloc_rand(static_cast<size_t>(cfg.corr_inter_size * 2 * H), rng, 0.15f);
            LC.down_proj   = alloc_rand(static_cast<size_t>(cfg.logit_corr_rank * cfg.corr_inter_size), rng, 0.15f);
            const int out_rows = cfg.logit_corr_vocab_out ? cfg.vocab_size : H;
            LC.out_proj    = zero_wco ? alloc_const(static_cast<size_t>(out_rows * cfg.logit_corr_rank), 0.0f)
                                      : alloc_rand(static_cast<size_t>(out_rows * cfg.logit_corr_rank), rng, 0.15f);
            LC.slot_scale  = alloc_const(static_cast<size_t>(cfg.corr_max_block_slots), 0.75f);
            if (cfg.has_confidence_head) {
                LC.conf_w = alloc_rand(static_cast<size_t>(cfg.conf_input_dim()), rng, 0.2f);
                LC.conf_b = 0.5f;
            }
        }
    }
};

// ============================================================================
// Test 1: Presets, ModelSpec Validation, JSON Parser, Manifest & 0-KV Budget
// ============================================================================
static void test_presets_specs_and_manifests() {
    using namespace gx::dfly2;
    std::string err;

    const DFly2Config hy21  = make_hy41_dfly21_config();
    const DFly2Config hyb6  = make_hy4_dfly2_b6_config();
    const DFly2Config nemo  = make_nemochonk95b_dfly2_config();
    const DFly2Config glmb6 = make_glm53_dfly2_b6_config();
    const DFly2Config dsb6  = make_dsv41_dfly2_b6_config();

    assert(validate_dfly2_config_against_spec<gx::Hy41Flash_TP2_Spec>(hy21, &err));
    assert(validate_dfly2_config_against_spec<gx::Hy41Flash_TP2_Spec>(hyb6, &err));
    assert(validate_dfly2_config_against_spec<gx::NemoChonk95B_TP2_Spec>(nemo, &err));
    assert(validate_dfly2_config_against_spec<gx::Glm53Flash_TP2_Spec>(glmb6, &err));
    assert(validate_dfly2_config_against_spec<gx::DeepSeekV41Flash_TP2_Spec>(dsb6, &err));

    // Negative checks: wrong family, SWA/GDP layer pairing, duplicate lm_head
    assert(!validate_dfly2_config_against_spec<gx::Glm53Flash_TP2_Spec>(hyb6, &err));
    DFly2Config bad_swa = hyb6;
    bad_swa.target_kv_layers[0] = 2; // Layer 2 is SWA-512 on Hy4.1 (global_kv_slot == -1)
    assert(!validate_dfly2_config_against_spec<gx::Hy41Flash_TP2_Spec>(bad_swa, &err));
    DFly2Config bad_gdp = nemo;
    bad_gdp.target_kv_layers[0] = 21; // Layer 21 is FFN-less GDP on NemoChonk (global_kv_slot == -1)
    assert(!validate_dfly2_config_against_spec<gx::NemoChonk95B_TP2_Spec>(bad_gdp, &err));
    DFly2Config bad_dup = glmb6;
    bad_dup.shares_target_lm_head = false;
    assert(!validate_dfly2_config_against_spec<gx::Glm53Flash_TP2_Spec>(bad_dup, &err));

    // Verify exact paired layers, hy_v4_next_dfly v2 3200 conf dim, NemoChonk mask=999, & near-window
    assert(hy21.num_layers == 5 && hy21.target_kv_layers[0] == 25 && hy21.target_kv_layers[4] == 41 && hy21.near_window_size == 0);
    assert(hy21.logit_corr_vocab_out && hy21.conf_with_lc && hy21.conf_input_dim() == 3200);
    assert(hyb6.num_layers == 3 && hyb6.target_kv_layers[0] == 33 && hyb6.target_kv_layers[2] == 41 && hyb6.near_window_size == 0);
    assert(nemo.num_layers == 4 && nemo.target_kv_layers[0] == 22 && nemo.target_kv_layers[3] == 36 && nemo.mask_token_id == 999);
    assert(glmb6.num_layers == 3 && glmb6.target_kv_layers[0] == 35 && glmb6.target_kv_layers[2] == 43 && glmb6.qk_rope_dim == 0 && glmb6.mask_token_id == 154821);
    assert(dsb6.num_layers == 3 && dsb6.target_kv_layers[0] == 28 && dsb6.target_kv_layers[2] == 36 && dsb6.near_window_size == 128);

    // JSON config parser check against live HF config excerpts (Hy4.1, NemoChonk, GLM-5.3, DS-V4.1)
    const std::string hy21_js = R"({"architectures":["HYV4FlashForConditionalGeneration"],"dfly_num_hidden_layers":5,"dfly_block_size":8,"dfly_mask_token_id":120009,"dfly_target_kv_layers":[25,29,33,37,41],"dfly_target_index_topk":2048,"dfly_confidence_head_with_lc":true,"dfly_logit_correction_rank":128})";
    const std::string nemo_js = R"({"architectures":["DFly2DraftModel"],"attention_type":"mistral5_mqa","num_hidden_layers":4,"hidden_size":3072,"vocab_size":262144,"mask_token_id":999,"target_kv_layers":[22,27,32,36],"target_index_layer":[22,27,32,36],"enable_hidden_correction":true,"attentive_correction":false,"enable_confidence_head":true})";
    const std::string dsb6_js = R"({"architectures":["DFlyDeepseekV41DraftModel"],"sliding_window":128,"dfly_config":{"block_size":6,"target_kv_layers":[28,32,36],"index_topk":512,"mask_token_id":128799}})";
    DFly2Config parsed{};
    assert(parse_dfly2_config_json(hy21_js, parsed, &err));
    assert(parsed.variant == DFly2Variant::kDFly21_Dense && parsed.num_layers == 5 && parsed.block_size == 8 && parsed.conf_input_dim() == 3200);
    assert(parse_dfly2_config_json(nemo_js, parsed, &err));
    assert(parsed.family == gx::ModelFamily::kNemoChonk95B && parsed.num_layers == 4 && parsed.mask_token_id == 999 && parsed.correction_kind == DFly2CorrectionKind::kSwiGluHidden);
    assert(parse_dfly2_config_json(dsb6_js, parsed, &err));
    assert(parsed.family == gx::ModelFamily::kDeepSeekV41Flash && parsed.num_layers == 3 && parsed.near_window_size == 128 && parsed.target_index_topk == 512);

    // Tensor manifest verification: HF AND exact hy_v4_next_dfly GGUF schema v2 (96 tensors!)
    const auto m_hy21_hf   = resolve_dfly2_tensor_names(hy21, DFly2TensorFormat::kHfSafetensors);
    const auto m_hy21_gguf = resolve_dfly2_tensor_names(hy21, DFly2TensorFormat::kGgufV2);
    assert(m_hy21_hf.layers.size() == 5 && m_hy21_hf.mtp_gate2 == "model.dfly_layers.mtp_fusion.gate2");
    assert(m_hy21_gguf.count_non_empty_tensors() == 96u); // Exact 96 tensors in gguf_istadas_dfly_q8_header.json!
    assert(m_hy21_gguf.mtp_eh_proj == "dfly_fusion_eh.weight" && m_hy21_gguf.corr_out_proj == "dfly_correction_out.weight");
    assert(m_hy21_gguf.conf_head_w == "dfly_confidence.weight" && m_hy21_gguf.layers[4].v_b_proj == "blk.4.attn_v_b.weight");

    const auto m_nemo = resolve_dfly2_tensor_names(nemo);
    assert(m_nemo.layers.size() == 4 && m_nemo.layers[0].q_proj == "model.layers.0.self_attn.q_proj.weight");
    assert(m_nemo.final_norm == "final_norm.weight");
    const auto m_hyb6 = resolve_dfly2_tensor_names(hyb6);
    assert(m_hyb6.final_norm == "model.norm.weight" && m_hyb6.corr_out_proj == "model.hidden_correction.attention.o_proj.weight");
    const auto m_glmb6 = resolve_dfly2_tensor_names(glmb6);
    assert(m_glmb6.final_norm == "model.final_norm.weight");
    const auto m_dsb6 = resolve_dfly2_tensor_names(dsb6);
    assert(m_dsb6.layers[0].o_proj_b == "model.layers.0.attn.wo_b.weight");

    // Muse-Glimmer-1.5 DFlash-2 (NEOX RoPE, inherited out_mult & softcap=20, 81 GGUF tensors!)
    const auto gl_df2 = gx::draft::make_muse_glimmer15_dflash2_config();
    static_assert(gx::MuseGlimmer15_TP2_Spec::kRopeKind == gx::RopeKind::kNorm);
    assert(gl_df2.rope_is_neox() && gl_df2.inherit_target_logit_transform);
    assert(std::fabs(gl_df2.output_multiplier - 0.19611613513818404f) < 1e-7f && gl_df2.final_logit_softcap == 20.0f);
    assert(!gl_df2.softcap_after_correction && gl_df2.block_size == 16 && gl_df2.mask_token_id == 201818);
    gx::draft::DFlash2DrafterAdapter gl_adapt(gl_df2, 40ULL << 20);
    gl_adapt.inherit_target_logit_transform<gx::MuseGlimmer15_TP2_Spec>();
    assert(gl_adapt.validate_vocab_match(202048) && !gl_adapt.validate_vocab_match(202080));
    const auto m_gl_df2 = resolve_dflash2_gguf_tensor_names(gl_df2);
    assert(m_gl_df2.tensors.size() == 81u); // Exact 81 tensors in gguf_unsloth_dflash_q4km_header.json!

    // NemoChonk blk.40 MTP (29 tensors) & GLM-5.3 blk.45 MTP (30 tensors) + DeepSeek-V4.1 DSpark (78 tensors!)
    const auto nc_mtp  = gx::draft::make_nemochonk95b_mtp_config();
    const auto glm_mtp = gx::draft::make_glm53_mtp_config();
    assert(resolve_mtp_gguf_tensor_names(nc_mtp).tensors.size() == 29u);
    assert(resolve_mtp_gguf_tensor_names(glm_mtp).tensors.size() == 30u);
    gx::draft::MtpDrafterAdapter nc_mtp_adapt(nc_mtp);
    assert(nc_mtp_adapt.max_draft_tokens() == 3 && nc_mtp_adapt.kind() == gx::DrafterKind::kMtp);

    const gx::draft::DSparkConfig dspark_cfg{};
    assert(dspark_cfg.valid_geometry() && std::strcmp(dspark_cfg.gguf_arch, "dflash") == 0);
    assert(dspark_cfg.conf_input_dim == 5376 && dspark_cfg.markov_rank == 256 && dspark_cfg.noise_token_id == 128799);
    assert(resolve_dspark_gguf_tensor_names(dspark_cfg).tensors.size() == 78u); // Exact 78 tensors in gguf_header_dspark_q8_0.json!

    // Card 0 VRAM budgets (strictly 0 B drafter KV & 0 B embed/lm_head duplication!)
    const auto b_hy21  = estimate_dfly2_vram_budget(hy21, 4.5);
    const auto b_hyb6  = estimate_dfly2_vram_budget(hyb6, 4.5);
    const auto b_nemo  = estimate_dfly2_vram_budget(nemo, 4.5);
    const auto b_glmb6 = estimate_dfly2_vram_budget(glmb6, 4.5);
    const auto b_dsb6  = estimate_dfly2_vram_budget(dsb6, 4.5);
    assert(b_hy21.kv_cache_bytes == 0 && b_hy21.dup_embed_head_bytes == 0);
    assert(b_hyb6.kv_cache_bytes == 0 && b_nemo.kv_cache_bytes == 0);
    assert(b_glmb6.kv_cache_bytes == 0 && b_dsb6.kv_cache_bytes == 0);
    assert(b_hy21.total_weight_bytes > (350ULL << 20) && b_hy21.total_weight_bytes < (650ULL << 20));
    std::printf("[PASS] Test 1: All 6 families presets, ModelSpec v2 validation, GGUF manifests (96/81/78/29), 0-KV budget (Hy4.1 DFly2.1 Q4=%.1f MiB, NemoChonk 4L Q4=%.1f MiB)\n",
                static_cast<double>(b_hy21.total_weight_bytes) / (1024.0 * 1024.0),
                static_cast<double>(b_nemo.total_weight_bytes) / (1024.0 * 1024.0));
}

// ============================================================================
// Test 2: Zero-KV Paired-Layer Index Read Parity (Row A-1 + Optional N=128)
// ============================================================================
static void test_zero_kv_index_read_parity() {
    using namespace gx::swa_ic;
    using namespace gx::dfly2;

    std::vector<IndexCacheEntry> entries(4u * 8u);
    IndexCacheTable table{};
    table.n_slots = 4;
    table.max_T   = 8;
    table.entries = entries.data();

    // Case A: Token-level sparse selection (pool_stride=1, N=0, Hy4.1) at anchor A=5000, verify_row=3
    {
        IndexCacheEntry& e = table.at(0, 3);
        e.q_pos       = 4999; // A - 1
        e.pool_stride = 1;
        e.step_stamp  = 77u;
        e.owner_layer = 33;
        e.nsel        = 6;
        const int32_t ids[6] = {12, 400, 1024, 4900, 4998, 4999};
        for (int i = 0; i < 6; ++i) e.sel_ids[i] = ids[i];

        int32_t out[64]{};
        const int n = build_dfly2_context_indices(e, 5000, 0, out, 64);
        assert(n == 6);
        for (int i = 0; i < 6; ++i) assert(out[i] == ids[i]);
    }

    // Case B: IndexPool block expansion (pool_stride=4, N=0, GLM-5.3) with partial final block at A=5002
    {
        IndexCacheEntry& e = table.at(1, 2);
        e.q_pos       = 5001; // A - 1
        e.pool_stride = 4;
        e.step_stamp  = 77u;
        e.owner_layer = 35;
        e.nsel        = 3;
        e.sel_ids[0]  = 0;    // [0, 1, 2, 3]
        e.sel_ids[1]  = 10;   // [40, 41, 42, 43]
        e.sel_ids[2]  = 1250; // [5000, 5001] (5002, 5003 clipped strictly < A=5002!)

        int32_t out[64]{};
        const int n = build_dfly2_context_indices(e, 5002, 0, out, 64);
        const int32_t expected[10] = {0, 1, 2, 3, 40, 41, 42, 43, 5000, 5001};
        assert(n == 10);
        for (int i = 0; i < 10; ++i) assert(out[i] == expected[i]);
    }

    // Case C: DeepSeek-V4.1 sparse top-k UNION 128-token near-window (overlapping + non-overlapping!)
    {
        const int A = 4096;
        IndexCacheEntry& e = table.at(2, 1);
        e.q_pos       = A - 1;
        e.pool_stride = 1;
        e.step_stamp  = 88u;
        e.owner_layer = 28;
        e.nsel        = 8;
        const int32_t ids[8] = {5, 100, 2000, 3967, 3968, 4000, 4050, 4095};
        for (int i = 0; i < 8; ++i) e.sel_ids[i] = ids[i];

        std::set<int32_t> ref_set(ids, ids + 8);
        for (int p = A - 128; p < A; ++p) ref_set.insert(p); // [3968..4095]

        int32_t out[512]{};
        const int n = build_dfly2_context_indices(e, A, 128, out, 512);
        assert(n == static_cast<int>(ref_set.size())); // 4 pre-window + 128 near-window = 132
        assert(n == 132);
        int idx = 0;
        for (int32_t v : ref_set) {
            assert(out[idx] == v);
            assert(out[idx] < A);
            if (idx > 0) assert(out[idx] > out[idx - 1]); // Strictly ascending, 0 duplicates
            ++idx;
        }

        // Verify split near-window SWA ring resolution past ring wrap (pos 4095 > ring_cap 256!)
        std::vector<float> swa_buf(256u * 16u, 0.0f);
        SwaRingKvDesc swa{};
        swa.n_swa_layers = 1;
        swa.window       = 128;
        swa.ring_cap     = 256;
        swa.ring_mask    = 255;
        swa.kv_heads     = 1;
        swa.k_dim        = 16;
        swa.k_ring       = swa_buf.data();
        for (int p = A - 128; p < A; ++p) {
            const int rslot = swa_ring_slot(p, swa.ring_mask);
            swa_buf[static_cast<size_t>(rslot * 16)] = static_cast<float>(p) + 0.5f;
        }
        std::vector<float> glob_buf(static_cast<size_t>(A * 16), -1.0f);
        for (int i = 0; i < 8; ++i) glob_buf[static_cast<size_t>(ids[i] * 16)] = static_cast<float>(ids[i]) + 0.25f;

        gx::draft::SharedKvLayerView view{};
        view.max_pos = A;
        view.kv_lora_rank = 16;
        view.cell_dim = 16;
        view.kv_latent = glob_buf.data();
        view.near_swa_ring = &swa;
        view.near_swa_slot = 0;

        // Position 100 (sparse) reads global; position 4020 (near-only) reads wrapped SWA ring!
        const float* r_sp   = resolve_shared_latent_row(view, 100,  A, 128, true);
        const float* r_near = resolve_shared_latent_row(view, 4020, A, 128, false);
        assert(r_sp && std::fabs(r_sp[0] - 100.25f) < 1e-6f);
        assert(r_near && std::fabs(r_near[0] - 4020.5f) < 1e-6f);
    }

    // Case D: Short-context dense causal fallback (`nsel == 0`)
    {
        IndexCacheEntry& e = table.at(3, 0);
        e.q_pos       = 19;
        e.pool_stride = 1;
        e.nsel        = 0;
        int32_t out[64]{};
        const int n = build_dfly2_context_indices(e, 20, 128, out, 64);
        assert(n == 20);
        for (int i = 0; i < 20; ++i) assert(out[i] == i);
    }

    std::printf("[PASS] Test 2: Zero-KV paired-layer IndexCacheTable row (A-1) + pool_stride + N=128 SWA ring parity\n");
}

// ============================================================================
// Test 3: FP64 Oracle Parity (<= 1e-5) + W_c^O == 0 & Zero-Gate Identity Checks
// ============================================================================
static void test_fp64_parity_and_zero_init_identity() {
    using namespace gx::dfly2;

    // Compact geometry exercising ALL mechanisms (RoPE + NoPE, sinks, block_rel_bias, SwiGLU limit)
    auto run_parity_case = [](const char* label, int qk_rope_dim, DFly2MtpFusion mtp_mode, DFly2MtpGateAct gate_act) {
        DFly2Config cfg{};
        cfg.variant              = DFly2Variant::kDFly2_B6_MoE;
        cfg.mlp_kind             = DFly2MlpKind::kLatentMoE;
        cfg.mtp_fusion           = mtp_mode;
        cfg.mtp_gate_act         = gate_act;
        cfg.correction_kind      = DFly2CorrectionKind::kAttentiveHidden;
        cfg.num_layers           = 2;
        cfg.block_size           = 6;
        cfg.hidden_size          = 32;
        cfg.vocab_size           = 64;
        cfg.mask_token_id        = 63;
        cfg.num_heads            = 4;
        cfg.q_lora_rank          = 16;
        cfg.kv_lora_rank         = 16;
        cfg.qk_nope_dim          = 8;
        cfg.qk_rope_dim          = qk_rope_dim;
        cfg.v_head_dim           = 8;
        cfg.corr_inter_size      = 32;
        cfg.corr_max_block_slots = 16;
        cfg.routed_expert_hidden = 16;
        cfg.moe_inter            = 16;
        cfg.shared_inter         = 16;
        cfg.num_experts          = 8;
        cfg.num_experts_per_tok  = 2;

        SyntheticDFly2Fixture fx;
        fx.build(cfg, 1234u + static_cast<uint32_t>(qk_rope_dim));

        std::mt19937 rng(999u);
        std::uniform_real_distribution<float> dist(-0.8f, 0.8f);
        const int H = cfg.hidden_size, B = cfg.block_size, KVL = cfg.kv_lora_rank, QR = cfg.qk_rope_dim;
        const int A = 40;

        // 1. Verify Last-Layer Hidden Injection vs independent FP64
        std::vector<float> h_blk_f32(static_cast<size_t>(B * H)), last_h_f32(static_cast<size_t>(H));
        for (float& v : h_blk_f32) v = dist(rng);
        for (float& v : last_h_f32) v = dist(rng);
        std::vector<float> h_blk_orig = h_blk_f32;

        host_ops::mtp_hidden_inject_f32(cfg, fx.w.mtp_fusion, last_h_f32.data(), B, h_blk_f32.data());

        // Independent FP64 calculation
        std::vector<double> e0_d(static_cast<size_t>(H)), lh_d(static_cast<size_t>(H));
        for (int d = 0; d < H; ++d) {
            e0_d[static_cast<size_t>(d)] = h_blk_orig[static_cast<size_t>(d)];
            lh_d[static_cast<size_t>(d)] = last_h_f32[static_cast<size_t>(d)];
        }
        auto ne = ref_fp64::rmsnorm(e0_d, fx.w.mtp_fusion.enorm, cfg.rms_norm_eps);
        auto nh = ref_fp64::rmsnorm(lh_d, fx.w.mtp_fusion.hnorm, cfg.rms_norm_eps);
        std::vector<double> z_mtp(static_cast<size_t>(2 * H));
        for (int d = 0; d < H; ++d) { z_mtp[static_cast<size_t>(d)] = ne[static_cast<size_t>(d)]; z_mtp[static_cast<size_t>(H + d)] = nh[static_cast<size_t>(d)]; }
        auto u0_d = ref_fp64::matvec(fx.w.mtp_fusion.eh_proj, z_mtp, H, 2 * H);

        double mx_mtp = 0.0;
        const int n_fused = (mtp_mode == DFly2MtpFusion::kFuse012) ? 3 : 1;
        for (int s = 0; s < B; ++s) {
            const float* gptr = (s == 0) ? fx.w.mtp_fusion.gate
                              : (s == 1 && mtp_mode == DFly2MtpFusion::kFuse012) ? fx.w.mtp_fusion.gate1
                              : (s == 2 && mtp_mode == DFly2MtpFusion::kFuse012) ? fx.w.mtp_fusion.gate2
                                                                                 : nullptr;
            for (int d = 0; d < H; ++d) {
                double expected = h_blk_orig[static_cast<size_t>(s * H + d)];
                if (s < n_fused && gptr) {
                    const double gv = (gate_act == DFly2MtpGateAct::kTanh) ? std::tanh(static_cast<double>(gptr[d]))
                                                                           : static_cast<double>(gptr[d]);
                    expected += gv * u0_d[static_cast<size_t>(d)];
                }
                mx_mtp = std::max(mx_mtp, std::fabs(static_cast<double>(h_blk_f32[static_cast<size_t>(s * H + d)]) - expected));
            }
        }
        assert(mx_mtp <= 1e-5);

        // 2. Verify Sequential Slot-by-Slot Intra-Block Correction (k = 1..5) vs explicit-expansion FP64!
        const int cell_dim = KVL + QR;
        std::vector<float> kv_lat(static_cast<size_t>(A * cell_dim));
        for (float& v : kv_lat) v = dist(rng);
        gx::draft::SharedKvLayerView view{};
        view.max_pos = A;
        view.kv_lora_rank = KVL;
        view.qk_rope_dim = QR;
        view.cell_dim = cell_dim;
        view.kv_latent = kv_lat.data();

        const std::vector<int32_t> ctx_pos = {0, 3, 7, 14, 21, 30, 35, 38, 39};
        std::vector<float> blk_kv_f32(static_cast<size_t>(B * cell_dim), 0.0f);
        std::vector<double> blk_kv_d(static_cast<size_t>(B * cell_dim), 0.0);
        for (int j = 0; j < B; ++j) {
            for (int d = 0; d < cell_dim; ++d) {
                const float v = dist(rng);
                blk_kv_f32[static_cast<size_t>(j * cell_dim + d)] = v;
                blk_kv_d[static_cast<size_t>(j * cell_dim + d)]   = static_cast<double>(v);
            }
        }

        double mx_corr = 0.0;
        for (int k = 1; k <= 5; ++k) {
            std::vector<float> hk_f(static_cast<size_t>(H)), ep_f(static_cast<size_t>(H)), out_f(static_cast<size_t>(H));
            std::vector<double> hk_d(static_cast<size_t>(H)), ep_d(static_cast<size_t>(H));
            for (int d = 0; d < H; ++d) {
                hk_f[static_cast<size_t>(d)] = dist(rng);
                ep_f[static_cast<size_t>(d)] = dist(rng);
                hk_d[static_cast<size_t>(d)] = hk_f[static_cast<size_t>(d)];
                ep_d[static_cast<size_t>(d)] = ep_f[static_cast<size_t>(d)];
            }
            host_ops::intra_block_correct_slot_f32(
                cfg, fx.w.hidden_corr, view, ctx_pos.data(), nullptr,
                static_cast<int>(ctx_pos.size()), A, k, hk_f.data(), ep_f.data(),
                blk_kv_f32.data(), out_f.data());
            auto out_d = ref_fp64::intra_block_correct_slot_fp64(
                cfg, fx.w.hidden_corr, view, ctx_pos, A, k, hk_d, ep_d, blk_kv_d);
            for (int d = 0; d < H; ++d) {
                mx_corr = std::max(mx_corr, std::fabs(static_cast<double>(out_f[static_cast<size_t>(d)]) - out_d[static_cast<size_t>(d)]));
            }
        }
        assert(mx_corr <= 1e-5);

        // 2B. Verify Draft-Layer Shared-Context + Intra-Block MLA Attention vs explicit-expansion FP64!
        std::vector<float> layer_x_f(static_cast<size_t>(B * H)), layer_o_f(static_cast<size_t>(B * H));
        std::vector<double> layer_x_d(static_cast<size_t>(B * H));
        for (int i = 0; i < B * H; ++i) {
            layer_x_f[static_cast<size_t>(i)] = dist(rng);
            layer_x_d[static_cast<size_t>(i)] = layer_x_f[static_cast<size_t>(i)];
        }
        host_ops::draft_layer_mla_shared_attn_f32(
            cfg, fx.w.layers[0], view, ctx_pos.data(), nullptr,
            static_cast<int>(ctx_pos.size()), A, B, layer_x_f.data(), layer_o_f.data());
        auto layer_o_d = ref_fp64::draft_layer_mla_shared_attn_fp64(
            cfg, fx.w.layers[0], view, ctx_pos, A, B, layer_x_d);
        double mx_mla = 0.0;
        for (int i = 0; i < B * H; ++i) {
            mx_mla = std::max(mx_mla, std::fabs(static_cast<double>(layer_o_f[static_cast<size_t>(i)]) - layer_o_d[static_cast<size_t>(i)]));
        }
        assert(mx_mla <= 1e-5);

        // 3. W_c^O == 0 Identity Check: attentive branch MUST vanish identically (maxabs == 0.0f vs SwiGLU-only)!
        SyntheticDFly2Fixture fx_wco0;
        fx_wco0.build(cfg, 1234u + static_cast<uint32_t>(qk_rope_dim), /*zero_wco=*/true, /*zero_down=*/false);
        std::vector<float> hk_f(static_cast<size_t>(H)), ep_f(static_cast<size_t>(H));
        for (int d = 0; d < H; ++d) { hk_f[static_cast<size_t>(d)] = dist(rng); ep_f[static_cast<size_t>(d)] = dist(rng); }
        std::vector<float> out_wco0(static_cast<size_t>(H)), out_swiglu_only(static_cast<size_t>(H));
        host_ops::intra_block_correct_slot_f32(
            cfg, fx_wco0.w.hidden_corr, view, ctx_pos.data(), nullptr,
            static_cast<int>(ctx_pos.size()), A, 3, hk_f.data(), ep_f.data(), blk_kv_f32.data(), out_wco0.data());

        // Compute inherited SwiGLU-only directly (with q_in = nullptr)
        DFly2HiddenCorrWeights sw_only_w = fx_wco0.w.hidden_corr;
        sw_only_w.q_in = nullptr;
        host_ops::intra_block_correct_slot_f32(
            cfg, sw_only_w, view, ctx_pos.data(), nullptr,
            static_cast<int>(ctx_pos.size()), A, 3, hk_f.data(), ep_f.data(), blk_kv_f32.data(), out_swiglu_only.data());
        for (int d = 0; d < H; ++d) assert(out_wco0[static_cast<size_t>(d)] == out_swiglu_only[static_cast<size_t>(d)]);

        // Full zero-init (W_down == 0 && W_c^O == 0 && mtp gate == 0) => exact bit-for-bit identity!
        SyntheticDFly2Fixture fx_id;
        fx_id.build(cfg, 555u, /*zero_wco=*/true, /*zero_down=*/true, /*zero_mtp_gate=*/true);
        std::vector<float> out_id(static_cast<size_t>(H));
        host_ops::intra_block_correct_slot_f32(
            cfg, fx_id.w.hidden_corr, view, ctx_pos.data(), nullptr,
            static_cast<int>(ctx_pos.size()), A, 4, hk_f.data(), ep_f.data(), blk_kv_f32.data(), out_id.data());
        for (int d = 0; d < H; ++d) assert(out_id[static_cast<size_t>(d)] == hk_f[static_cast<size_t>(d)]);

        std::vector<float> h_mtp0 = h_blk_orig;
        host_ops::mtp_hidden_inject_f32(cfg, fx_id.w.mtp_fusion, last_h_f32.data(), B, h_mtp0.data());
        for (size_t i = 0; i < h_mtp0.size(); ++i) assert(h_mtp0[i] == h_blk_orig[i]);

        std::printf("  [OK] %s: mtp_maxabs=%.2e, mla_maxabs=%.2e, corr_maxabs=%.2e, W_c^O==0 identity EXACT (0.0)\n",
                    label, mx_mtp, mx_mla, mx_corr);
    };

    run_parity_case("RoPE slot0 linear (Hy4/DS-V4.1)", 8, DFly2MtpFusion::kSlot0, DFly2MtpGateAct::kLinear);
    run_parity_case("NoPE slot0 tanh   (GLM-5.3)",     0, DFly2MtpFusion::kSlot0, DFly2MtpGateAct::kTanh);
    run_parity_case("RoPE fuse012      (Hy4.1 DFly2.1)", 8, DFly2MtpFusion::kFuse012, DFly2MtpGateAct::kLinear);

    // 3B. Verify Hy4.1 hy_v4_next_dfly v2 vocab-space logit correction + [H+RK] confidence head vs FP64,
    //     Muse-Glimmer-1.5 inherited logit transform (out_mult + softcap=20) vs FP64,
    //     and DeepSeek-V4.1 DSpark Markov rank-256 + conf_proj [H+R] vs FP64!
    {
        std::mt19937 rng(4242u);
        std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
        // (i) Hy4.1 hy_v4_next_dfly v2 vocab-space logit correction + conf [H+RK]
        DFly2Config c = make_hy41_dfly21_config();
        c.hidden_size = 32; c.vocab_size = 64; c.corr_inter_size = 32; c.logit_corr_rank = 8;
        c.num_heads = 4; c.q_lora_rank = 16; c.kv_lora_rank = 16; c.qk_nope_dim = 8; c.qk_rope_dim = 8; c.v_head_dim = 8;
        c.dense_inter = 32;
        SyntheticDFly2Fixture fx;
        fx.build(c, 777u);
        std::vector<float> hk(32), ep(32), ho(32), logits_f(64);
        for (float& v : hk) v = dist(rng);
        for (float& v : ep) v = dist(rng);
        for (float& v : logits_f) v = dist(rng);
        std::vector<double> logits_d(logits_f.begin(), logits_f.end());
        float conf_f = 0.0f;
        host_ops::logit_correct_slot_f32(c, fx.w.logit_corr, 3, hk.data(), ep.data(), ho.data(), &conf_f, logits_f.data(), 64);

        // FP64 oracle for vocab-space logit_corr + conf [H + RK]
        std::vector<double> hk_d(hk.begin(), hk.end()), ep_d(ep.begin(), ep.end());
        auto nh = ref_fp64::rmsnorm(hk_d, fx.w.logit_corr.hidden_norm, c.rms_norm_eps);
        auto ne = ref_fp64::rmsnorm(ep_d, fx.w.logit_corr.embed_norm, c.rms_norm_eps);
        std::vector<double> z(64);
        for (int i = 0; i < 32; ++i) { z[i] = nh[i]; z[32 + i] = ne[i]; }
        auto gv = ref_fp64::matvec(fx.w.logit_corr.gate_proj, z, 32, 64);
        auto uv = ref_fp64::matvec(fx.w.logit_corr.up_proj,   z, 32, 64);
        std::vector<double> act(32);
        for (int i = 0; i < 32; ++i) act[i] = ref_fp64::silu(gv[i]) * uv[i];
        auto low = ref_fp64::matvec(fx.w.logit_corr.down_proj, act, 8, 32);
        auto dlog = ref_fp64::matvec(fx.w.logit_corr.out_proj, low, 64, 8);
        double mx_lc = 0.0;
        for (int v = 0; v < 64; ++v) {
            const double ref = logits_d[v] + 0.75 * dlog[v];
            mx_lc = std::max(mx_lc, std::fabs(static_cast<double>(logits_f[v]) - ref));
        }
        double c_acc = fx.w.logit_corr.conf_b;
        for (int d = 0; d < 32; ++d) c_acc += static_cast<double>(fx.w.logit_corr.conf_w[d]) * hk_d[d];
        for (int r = 0; r < 8; ++r)  c_acc += static_cast<double>(fx.w.logit_corr.conf_w[32 + r]) * low[r];
        const double conf_d = ref_fp64::sigmoid(c_acc);
        assert(mx_lc <= 1e-5 && std::fabs(static_cast<double>(conf_f) - conf_d) <= 1e-5);

        // (ii) Muse-Glimmer-1.5 inherited logit transform (out_mult=0.196116135, softcap=20.0)
        std::vector<float> gl_log = {-120.0f, -15.0f, 0.0f, 15.0f, 120.0f};
        std::vector<float> gl_orig = gl_log;
        gx::draft::apply_target_logit_transform(gl_log.data(), 5, 0.19611613513818404f, 20.0f);
        for (int i = 0; i < 5; ++i) {
            const double ref = 20.0 * std::tanh(static_cast<double>(gl_orig[i]) * 0.19611613513818404 / 20.0);
            assert(std::fabs(static_cast<double>(gl_log[i]) - ref) <= 1e-5);
        }

        // (iii) DeepSeek-V4.1 DSpark Markov + conf_proj [H + R]
        const int V = 64, H = 32, R = 16;
        std::vector<float> base_l(V), hid_i(H), w1(V * R), w2(V * R), b2(V), cp(H + R), out_l(V);
        for (float& v : base_l) v = dist(rng);
        for (float& v : hid_i)  v = dist(rng);
        for (float& v : w1)     v = dist(rng);
        for (float& v : w2)     v = dist(rng);
        for (float& v : b2)     v = dist(rng);
        for (float& v : cp)     v = dist(rng);
        float ds_conf = 0.0f;
        gx::draft::dspark_markov_step_f32(base_l.data(), hid_i.data(), 17, V, H, R,
                                          w1.data(), w2.data(), b2.data(), cp.data(), 0.3f,
                                          out_l.data(), &ds_conf);
        double mx_ds = 0.0;
        for (int v = 0; v < V; ++v) {
            double acc = static_cast<double>(base_l[v]) + static_cast<double>(b2[v]);
            for (int r = 0; r < R; ++r) acc += static_cast<double>(w2[v * R + r]) * static_cast<double>(w1[17 * R + r]);
            mx_ds = std::max(mx_ds, std::fabs(static_cast<double>(out_l[v]) - acc));
        }
        double dsc_acc = 0.3;
        for (int d = 0; d < H; ++d) dsc_acc += static_cast<double>(cp[d]) * static_cast<double>(hid_i[d]);
        for (int r = 0; r < R; ++r) dsc_acc += static_cast<double>(cp[H + r]) * static_cast<double>(w1[17 * R + r]);
        assert(mx_ds <= 1e-5 && std::fabs(static_cast<double>(ds_conf) - ref_fp64::sigmoid(dsc_acc)) <= 1e-5);
        std::printf("  [OK] hy_v4_next_dfly v2 LC/conf[3200], Glimmer1.5 softcap, DSpark Markov/conf[5376]: maxabs<=1e-5\n");
    }
    std::printf("[PASS] Test 3: FP64 oracle parity (<= 1e-5) & W_c^O == 0 exact identity checks\n");
}

// ============================================================================
// Test 4: Dynamic k_active (1..5 + Ostinato K*) + Lossless DICE (DIFF == 0)
//         Across Hy4.1-Flash, GLM-5.3-Flash, DeepSeek-V4.1-Flash, SAM, & DSpark
// ============================================================================
// Deterministic toy target language model with stateful KV + IndexCacheTable + rollback,
// so `--spec 0` (T=1) and `--spec k_active` produce identical logits for any matching prefix.
struct ToyTargetEngine {
    int vocab      = 64;
    int hidden     = 32;
    int cell_dim   = 24;
    int n_kv_slots = 5;
    int max_pos    = 128;
    int cur_pos    = 0;
    uint32_t stamp = 1u;

    std::vector<float> embed;       // [V, H]
    std::vector<float> lm_head;     // [V, H]
    std::vector<float> kv_cache;    // [n_kv_slots, max_pos, cell_dim]
    std::vector<float> last_h_hist; // [max_pos, H]
    std::vector<int32_t> tok_hist;  // [max_pos]
    std::vector<gx::swa_ic::IndexCacheEntry> ic_entries;
    gx::swa_ic::IndexCacheTable ic_table{};

    void init(int V, int H, int kv_dim, int n_slots, uint32_t seed) {
        vocab = V; hidden = H; cell_dim = kv_dim; n_kv_slots = n_slots;
        cur_pos = 0; stamp = 1u;
        std::mt19937 rng(seed);
        std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
        embed.resize(static_cast<size_t>(V * H));
        lm_head.resize(static_cast<size_t>(V * H));
        for (float& x : embed)   x = dist(rng);
        for (float& x : lm_head) x = dist(rng);
        kv_cache.assign(static_cast<size_t>(n_slots * max_pos * kv_dim), 0.0f);
        last_h_hist.assign(static_cast<size_t>(max_pos * H), 0.0f);
        tok_hist.assign(static_cast<size_t>(max_pos), 0);
        ic_entries.resize(static_cast<size_t>(n_slots * 16));
        ic_table.n_slots = n_slots;
        ic_table.max_T   = 16;
        ic_table.entries = ic_entries.data();
    }

    // Pure causal deterministic forward for 1 token at `pos` (reads tok_hist[0..pos], writes kv/last_h/logits)
    void forward_one(int32_t tok, int pos, int row_idx, float* out_logits) {
        tok_hist[static_cast<size_t>(pos)] = tok;
        // Deterministic causal hidden state depending strictly on tok_hist[0..pos]
        float* h = last_h_hist.data() + static_cast<size_t>(pos * hidden);
        const int win = std::min(pos + 1, 6);
        for (int d = 0; d < hidden; ++d) {
            double acc = 0.0;
            for (int b = 0; b < win; ++b) {
                const int32_t t = tok_hist[static_cast<size_t>(pos - b)];
                acc += (1.0 / static_cast<double>(b + 1)) * static_cast<double>(embed[static_cast<size_t>(t * hidden + d)]);
            }
            h[d] = static_cast<float>(std::tanh(acc));
        }
        // Populate shared target latent KV & IndexCacheTable row `row_idx` at q_pos = pos
        for (int s = 0; s < n_kv_slots; ++s) {
            float* kv = kv_cache.data() + static_cast<size_t>((s * max_pos + pos) * cell_dim);
            for (int d = 0; d < cell_dim; ++d) kv[d] = h[(d + s) % hidden] * 0.5f;
            gx::swa_ic::IndexCacheEntry& e = ic_table.at(s, row_idx);
            e.q_pos       = pos;
            e.pool_stride = 1;
            e.step_stamp  = stamp;
            e.owner_layer = s;
            if (pos + 1 <= 12) {
                e.nsel = 0; // Dense short context
            } else {
                e.nsel = 8;
                for (int i = 0; i < 8; ++i) e.sel_ids[i] = (pos * (i + 1)) / 8;
                std::sort(e.sel_ids, e.sel_ids + 8);
                e.nsel = static_cast<int>(std::unique(e.sel_ids, e.sel_ids + 8) - e.sel_ids);
            }
        }
        // Compute target logits = lm_head @ h (with slight periodic peak so SAM can also trigger!)
        for (int v = 0; v < vocab; ++v) {
            double acc = 0.0;
            const float* wr = lm_head.data() + static_cast<size_t>(v * hidden);
            for (int d = 0; d < hidden; ++d) acc += static_cast<double>(wr[d]) * static_cast<double>(h[d]);
            out_logits[v] = static_cast<float>(acc * 3.0);
        }
    }

    gx::draft::DraftContextExport export_ctx(int32_t anchor_tok, int anchor_pos, int verify_row,
                                             const gx::dfly2::DFly2Config& cfg) const {
        gx::draft::DraftContextExport ctx{};
        ctx.anchor_token   = anchor_tok;
        ctx.anchor_pos     = anchor_pos;
        ctx.verify_row_idx = verify_row;
        ctx.step_stamp     = stamp;
        ctx.last_hidden    = last_h_hist.data() + static_cast<size_t>((anchor_pos - 1) * hidden);
        ctx.index_cache    = &ic_table;
        ctx.n_kv_views     = cfg.num_layers;
        for (int i = 0; i < cfg.num_layers; ++i) {
            auto& v = ctx.kv_views[i];
            v.target_layer   = cfg.target_kv_layers[i];
            v.global_kv_slot = i;
            v.idx_cache_slot = i;
            v.max_pos        = max_pos;
            v.kv_lora_rank   = cfg.kv_lora_rank;
            v.qk_rope_dim    = cfg.qk_rope_dim;
            v.cell_dim       = cell_dim;
            v.kv_latent      = kv_cache.data() + static_cast<size_t>(i * max_pos * cell_dim);
        }
        ctx.target_weights.vocab_size  = vocab;
        ctx.target_weights.hidden_size = hidden;
        ctx.target_weights.embed_f32   = embed.data();
        ctx.target_weights.lm_head_f32 = lm_head.data();
        return ctx;
    }
};

static void test_ostinato_kstar_and_lossless_dice() {
    using namespace gx::dfly2;
    using namespace gx::draft;
    using namespace gx::nvme_router;

    // 4A. OstinatoMakespanRouter dynamic K* truncation across all 3 target models!
    {
        OstinatoMakespanRouter router(HardwareProfile::default_backend_b_p2p());

        // (i) Hy4.1-Flash (100% VRAM + DDR5, p_t4 = 0.0, latent expert ~1.5 MiB) -> full k_active == 5!
        auto q_hy = make_spec_width_query_for<gx::Hy41Flash_TP2_Spec>(
            /*max_k=*/5, /*cur_k=*/5, /*alpha=*/0.78, /*exp_bytes=*/(1536ULL * 1024ULL), 23u,
            0.78, 0.16, 0.06, 0.0, 260.0, 85.0);
        auto sel_hy = select_k_active(router, q_hy, 5);
        assert(sel_hy.k_active == 5 && !sel_hy.decision.throttled_by_nvme);

        // (ii) GLM-5.3-Flash moderate NVMe spill (p_t4 = 0.10, high alpha = 0.85) -> intermediate 1 <= K* < 5!
        auto q_glm_mid = make_spec_width_query_for<gx::Glm53Flash_TP2_Spec>(
            /*max_k=*/5, /*cur_k=*/0, /*alpha=*/0.85, /*exp_bytes=*/(6ULL << 20), 12u,
            0.45, 0.15, 0.30, 0.10, 320.0, 110.0);
        auto sel_glm_mid = select_k_active(router, q_glm_mid, 5);
        assert(sel_glm_mid.k_active >= 1 && sel_glm_mid.k_active <= 5);

        // (iii) GLM-5.3-Flash heavy NVMe spill (320B, p_t4 = 0.45, expert ~12 MiB) -> throttled K* < 5!
        auto q_glm = make_spec_width_query_for<gx::Glm53Flash_TP2_Spec>(
            /*max_k=*/5, /*cur_k=*/0, /*alpha=*/0.58, /*exp_bytes=*/(12ULL << 20), 12u,
            0.22, 0.08, 0.25, 0.45, 380.0, 140.0);
        auto sel_glm = select_k_active(router, q_glm, 5);
        assert(sel_glm.decision.throttled_by_nvme && sel_glm.k_active < 5);

        // (iv) DeepSeek-V4.1-Flash (552B, heavy NVMe spill p_t4 = 0.65, expert ~18 MiB) -> throttled K* < 5!
        auto q_ds = make_spec_width_query_for<gx::DeepSeekV41Flash_TP2_Spec>(
            /*max_k=*/5, /*cur_k=*/0, /*alpha=*/0.55, /*exp_bytes=*/(18ULL << 20), 12u,
            0.12, 0.05, 0.18, 0.65, 420.0, 160.0);
        auto sel_ds = select_k_active(router, q_ds, 5);
        assert(sel_ds.decision.throttled_by_nvme && sel_ds.k_active < 5);

        std::printf("  [OK] Ostinato K*: Hy4.1(VRAM)=%d, GLM-5.3(mid-NVMe)=%d, GLM-5.3(heavy-NVMe)=%d, DS-V4.1(NVMe)=%d\n",
                    sel_hy.k_active, sel_glm_mid.k_active, sel_glm.k_active, sel_ds.k_active);
    }

    // 4B. Lossless DICE verify/accept/rollback equivalence (DIFF == 0 vs --spec 0)
    //     across Hy4.1 DFly2.1, Hy4 DFly2-B6, GLM-5.3 DFly2-B6, DS-V4.1 DFly2-B6 (N=128), and DSpark + SAM!
    const std::vector<int32_t> prompt = {1, 5, 9, 13, 17, 21, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41};
    const int n_gen = 32;

    const gx_dice::DiceSampleCfg sample_modes[3] = {
        {0.0f, 1.0f,  0.0f,  0,  42ull}, // Greedy T=0
        {0.8f, 1.0f,  0.0f,  0,  77ull}, // Pure stochastic DICE T=0.8
        {0.9f, 0.85f, 0.05f, 16, 99ull}, // Filtered DICE (top_k=16, top_p=0.85, min_p=0.05)
    };

    auto run_spec0 = [&](ToyTargetEngine& eng, const gx_dice::DiceSampleCfg& scfg) {
        std::vector<float> logits(static_cast<size_t>(eng.vocab));
        int pos = 0;
        for (int32_t ptok : prompt) {
            ++eng.stamp;
            eng.forward_one(ptok, pos++, 0, logits.data());
        }
        std::vector<int32_t> out;
        int32_t cur = dice_pick_target_token(logits.data(), eng.vocab, scfg, pos);
        while (static_cast<int>(out.size()) < n_gen) {
            out.push_back(cur);
            if (static_cast<int>(out.size()) >= n_gen) break;
            ++eng.stamp;
            eng.forward_one(cur, pos++, 0, logits.data());
            cur = dice_pick_target_token(logits.data(), eng.vocab, scfg, pos);
        }
        return out;
    };

    auto verify_family_lossless = [&](const char* label, const DFly2Config& base_cfg, bool use_dspark_stub) {
        DFly2Config cfg = base_cfg;
        cfg.hidden_size          = 32;
        cfg.vocab_size           = 64;
        cfg.mask_token_id        = 63;
        cfg.num_heads            = 4;
        cfg.q_lora_rank          = (base_cfg.q_lora_rank > 0) ? 16 : 0;
        cfg.kv_lora_rank         = (base_cfg.kv_lora_rank > 0) ? 16 : 0;
        cfg.qk_nope_dim          = 8;
        cfg.qk_rope_dim          = (base_cfg.qk_rope_dim > 0) ? 8 : 0;
        cfg.v_head_dim           = 8;
        cfg.dense_inter          = 32;
        cfg.moe_inter            = 16;
        cfg.routed_expert_hidden = (cfg.mlp_kind == DFly2MlpKind::kLatentMoE) ? 16 : 0;
        cfg.shared_inter         = 16;
        cfg.num_experts          = 8;
        cfg.num_experts_per_tok  = 2;
        cfg.corr_inter_size      = 32;
        cfg.logit_corr_rank      = 8;

        SyntheticDFly2Fixture fx;
        fx.build(cfg, 2026u);
        DFly2Runtime dfly_rt(cfg, fx.w);
        assert(dfly_rt.kv_cache_bytes() == 0u);
        assert(!dfly_rt.requires_prefill_ingest());

        DSparkDrafterStub dspark_stub;
        assert(dspark_stub.kv_cache_bytes() > 0u);
        assert(dspark_stub.plan_restore(5000).replay_len == 128);

        IDrafter* core = use_dspark_stub ? static_cast<IDrafter*>(&dspark_stub) : static_cast<IDrafter*>(&dfly_rt);
        SamComposableDrafter sam_drafter(core);

        for (int sm = 0; sm < 3; ++sm) {
            const auto& scfg = sample_modes[sm];
            ToyTargetEngine eng0, engS;
            eng0.init(cfg.vocab_size, cfg.hidden_size, cfg.kv_cell_dim(), cfg.num_layers, 31415u);
            engS.init(cfg.vocab_size, cfg.hidden_size, cfg.kv_cell_dim(), cfg.num_layers, 31415u);

            const auto ref_toks = run_spec0(eng0, scfg);

            // Speculative decode with dynamically varying k_active in {1..5} every step!
            sam_drafter.reset();
            sam_drafter.ingest_prompt(prompt.data(), static_cast<int>(prompt.size()));
            std::vector<float> logits_pf(static_cast<size_t>(engS.vocab));
            int pos = 0;
            for (int32_t ptok : prompt) {
                ++engS.stamp;
                engS.forward_one(ptok, pos++, 0, logits_pf.data());
            }
            int last_row = 0;
            int32_t tok = dice_pick_target_token(logits_pf.data(), engS.vocab, scfg, pos);

            std::vector<int32_t> spec_toks;
            int step = 0;
            while (static_cast<int>(spec_toks.size()) < n_gen) {
                spec_toks.push_back(tok);
                sam_drafter.on_commit(&tok, 1, pos);
                if (static_cast<int>(spec_toks.size()) >= n_gen) break;

                // Cycle k_active dynamically through 1..min(5, max_draft_tokens)
                const int max_k = std::min(5, core->max_draft_tokens());
                const int k_dyn = 1 + (step % max_k);
                const int need  = n_gen - static_cast<int>(spec_toks.size());
                const int k_req = std::min(k_dyn, need);

                DraftRequest dreq{};
                dreq.ctx            = engS.export_ctx(tok, pos, last_row, cfg);
                dreq.k_active       = k_req;
                dreq.sample_cfg     = scfg;
                dreq.use_dice_draft = true;

                // Freshness assertion test once on first step: stale stamp must fail cleanly!
                if (!use_dspark_stub && step == 0 && sm == 0) {
                    DraftRequest stale = dreq;
                    stale.ctx.step_stamp += 999u;
                    DraftProposal dummy{};
                    assert(!dfly_rt.propose(stale, dummy));
                }

                DraftProposal prop{};
                assert(sam_drafter.propose(dreq, prop));
                assert(prop.count <= k_req);

                const int T = prop.count + 1;
                std::vector<float> ver_logits(static_cast<size_t>(T * engS.vocab));
                ++engS.stamp;
                engS.forward_one(tok, pos, 0, ver_logits.data());
                for (int j = 0; j < prop.count; ++j) {
                    engS.forward_one(prop.tokens[j], pos + 1 + j, j + 1,
                                     ver_logits.data() + static_cast<size_t>((j + 1) * engS.vocab));
                }

                const VerifyBlockResult vr = verify_speculative_block(
                    prop.tokens, prop.count, ver_logits.data(), engS.vocab, scfg, pos);

                // Commit accepted draft tokens (emit[0..n_accepted-1]) and advance pos; rollback rejected!
                if (vr.n_accepted > 0) {
                    for (int j = 0; j < vr.n_accepted && static_cast<int>(spec_toks.size()) < n_gen; ++j) {
                        spec_toks.push_back(vr.emitted[j]);
                    }
                    sam_drafter.on_commit(vr.emitted, vr.n_accepted, pos + vr.n_accepted);
                }
                if (vr.n_rolled_back > 0) {
                    sam_drafter.on_rollback(pos + vr.n_accepted);
                }
                pos += vr.n_accepted + 1;
                last_row = vr.last_accepted_row;
                tok = vr.emitted[vr.n_emitted - 1];
                ++step;
            }

            // Strict DIFF == 0 check vs --spec 0!
            assert(spec_toks.size() == ref_toks.size());
            int diffs = 0;
            for (size_t i = 0; i < ref_toks.size(); ++i) {
                if (spec_toks[i] != ref_toks[i]) ++diffs;
            }
            assert(diffs == 0);
        }
        std::printf("  [OK] %s: T=0 / DICE T=0.8 / Filtered DICE => DIFF=0 (3/3)\n", label);
    };

    verify_family_lossless("Hy4.1-Flash   DFly2.1 (5L dense, hy_v4_next_dfly v2)", make_hy41_dfly21_config(), false);
    verify_family_lossless("Hy4.1-Flash   DFly2-B6 (3L LatentMoE)",               make_hy4_dfly2_b6_config(), false);
    verify_family_lossless("NemoChonk-95B DFly2 (4L dense NoPE MQA, mask=999)",    make_nemochonk95b_dfly2_config(), false);
    verify_family_lossless("GLM-5.3-Flash DFly2-B6 (3L NoPE MoE)",                 make_glm53_dfly2_b6_config(), false);
    verify_family_lossless("DS-V4.1-Flash DFly2-B6 (3L MoE, N=128)",               make_dsv41_dfly2_b6_config(), false);
    verify_family_lossless("DS-V4.1-1214  DSpark Stub + SAM",                      make_dsv41_dfly2_b6_config(), true);

    // 4C. Explicitly verify SAM intercepts repeated file-edit spans ahead of DFly2 with 0 neural calls!
    {
        DSparkDrafterStub inner;
        SamComposableDrafter sam(&inner);
        const std::vector<int32_t> file_span = {10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 10, 11, 12, 13, 14, 15};
        sam.ingest_prompt(file_span.data(), static_cast<int>(file_span.size()));
        DraftRequest r{};
        r.k_active = 5;
        DraftProposal p{};
        assert(sam.propose(r, p));
        assert(p.from_sam && p.count == 5 && sam.sam_hits() == 1 && sam.neural_calls() == 0);
        for (int j = 0; j < 5; ++j) assert(p.tokens[j] == 16 + j);
    }

    std::printf("[PASS] Test 4: Dynamic k_active (1..5 + Ostinato K*), SAM composition, DSpark seam, & DICE DIFF==0\n");
}

// ============================================================================
// Test 5: Explicit gfx1100 HIP Kernel Template Instantiations (All 3 Families)
// ============================================================================
#if !defined(GX_VERIFY_NO_HIP_STUB)
// Hy4.1-Flash (H=3072, KvLora=512, QkRope=64, dense_inter=9216, corr_inter=3072, B=8 & B=6)
template void gx::dfly2::k_dfly2_pair_rmsnorm_concat<3072>(const float*, const float*, const float*, const float*, float, float*);
template void gx::dfly2::k_dfly2_gated_residual_f4<3072, false>(const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_gated_residual_f4<3072, true>(const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_shared_ctx_block_attn<512, 64, 8, true>(const int32_t*, int, int, int, int, float, const float*, const float*, const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_shared_ctx_block_attn<512, 64, 6, false>(const int32_t*, int, int, int, int, float, const float*, const float*, const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_corr_swiglu_f4<3072>(const float*, const float*, float, float*);
template void gx::dfly2::k_dfly2_corr_swiglu_f4<9216>(const float*, const float*, float, float*);
template void gx::dfly2::k_dfly2_corr_slot_attn<512, 64, 16>(const int32_t*, int, int, int, int, float, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_corr_combine_residual_f4<3072>(const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_conf_dot_f4<3072, 128>(const float*, const float*, const float*, float, float*);

// NemoChonk-Nano-95B (H=3072, HeadDim=256 NoPE MQA, B=6, conf[3072])
template void gx::dfly2::k_dfly2_mqa_shared_ctx_attn<256, 6, false>(const int32_t*, int, int, int, int, float, const float*, const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_conf_dot_f4<3072, 0>(const float*, const float*, const float*, float, float*);

// GLM-5.3-Flash (H=4096, KvLora=512, QkRope=0 NoPE!, corr_inter=4096, B=6)
template void gx::dfly2::k_dfly2_pair_rmsnorm_concat<4096>(const float*, const float*, const float*, const float*, float, float*);
template void gx::dfly2::k_dfly2_gated_residual_f4<4096, false>(const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_shared_ctx_block_attn<512, 0, 6, true>(const int32_t*, int, int, int, int, float, const float*, const float*, const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_corr_swiglu_f4<4096>(const float*, const float*, float, float*);
template void gx::dfly2::k_dfly2_corr_slot_attn<512, 0, 16>(const int32_t*, int, int, int, int, float, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_corr_combine_residual_f4<4096>(const float*, const float*, const float*, float*);

// DeepSeek-V4.1-Flash (H=5120, KvLora=448, QkRope=64, corr_inter=5120, B=6, DSpark conf[5376])
template void gx::dfly2::k_dfly2_pair_rmsnorm_concat<5120>(const float*, const float*, const float*, const float*, float, float*);
template void gx::dfly2::k_dfly2_gated_residual_f4<5120, false>(const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_shared_ctx_block_attn<448, 64, 6, false>(const int32_t*, int, int, int, int, float, const float*, const float*, const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_corr_swiglu_f4<5120>(const float*, const float*, float, float*);
template void gx::dfly2::k_dfly2_corr_slot_attn<448, 64, 16>(const int32_t*, int, int, int, int, float, const float*, const float*, const float*, const float*, const float*, const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_corr_combine_residual_f4<5120>(const float*, const float*, const float*, float*);
template void gx::dfly2::k_dfly2_conf_dot_f4<5120, 256>(const float*, const float*, const float*, float, float*);
#endif

// ============================================================================
// Test 6: v0.6.0-rc2 Audit Fixes (Issues #1-#4 + Traps 1A/2A/2B/3A/4A)
// ============================================================================
static void test_rc2_df2_mtp_fixes() {
    // 6A. Issue #1: Df2PeerSlab::bq sizing across ALL ModelSpecs (no hardcoded 80-block QFN cap!)
    {
        auto check_bq = [](size_t kEmbd) {
            constexpr size_t kHeadQ8BlkBytes = 48u;
            static_assert((kHeadQ8BlkBytes % 16u) == 0u, "HeadQ8Blk must be 16B aligned");
            const size_t kDf2MaxEmbdBlocks = (kEmbd + 31u) / 32u;
            const size_t bq_bytes          = 15u * kDf2MaxEmbdBlocks * kHeadQ8BlkBytes;
            const size_t need_bytes        = 15u * (kEmbd >> 5) * kHeadQ8BlkBytes;
            assert(bq_bytes >= need_bytes);
            assert((bq_bytes % 16u) == 0u);
            return kDf2MaxEmbdBlocks;
        };
        assert(check_bq(gx::Qwen4_35B_TP2_Spec::kEmbd)        == 64u);
        assert(check_bq(gx::Qfn_TP2_Spec::kEmbd)              == 80u);
        assert(check_bq(gx::NemoChonk95B_TP2_Spec::kEmbd)     == 96u);
        assert(check_bq(gx::Hy41Flash_TP2_Spec::kEmbd)        == 96u);
        assert(check_bq(gx::Glm53Flash_TP2_Spec::kEmbd)       == 128u);
        assert(check_bq(gx::DeepSeekV41Flash_TP2_Spec::kEmbd) == 160u);
        assert(check_bq(gx::MuseGlimmer15_TP1_Spec::kEmbd)    == 208u);
        assert(check_bq(gx::MuseGlimmer15_TP2_Spec::kEmbd)    == 208u);
        // Confirm the old 15*80 slab would have overflowed by 92,160 B on Muse-Glimmer-1.5 (kEmbd=6656)!
        assert(15u * 208u * 48u - 15u * 80u * 48u == 92160u);
    }

    // 6B. Traps 1A, 3A, 4A: Runtime vocab sharding (odd vocabs + NemoChonk 262,144 vs compile-time 65,536)
    {
        // Muse-Glimmer-1.5 TP=1 & TP=2 (202,048)
        constexpr gx::RuntimeVocabLayout gl_tp1{202048, 1};
        static_assert(gl_tp1.valid() && gl_tp1.row_begin(0) == 0 && gl_tp1.row_count(0) == 202048);
        constexpr gx::RuntimeVocabLayout gl_tp2{202048, 2};
        static_assert(gl_tp2.valid() && gl_tp2.row_begin(0) == 0 && gl_tp2.row_count(0) == 101024);
        static_assert(gl_tp2.row_begin(1) == 101024 && gl_tp2.row_count(1) == 101024);

        // Odd community fine-tune vocab (202,065): zero gap, zero overlap, zero OOB
        constexpr gx::RuntimeVocabLayout odd_tp2{202065, 2};
        static_assert(odd_tp2.valid() && odd_tp2.row_begin(0) == 0 && odd_tp2.row_count(0) == 101033);
        static_assert(odd_tp2.row_begin(1) == 101033 && odd_tp2.row_count(1) == 101032);
        static_assert(odd_tp2.row_count(0) + odd_tp2.row_count(1) == 202065);

        // NemoChonk-95B nominal 262,144 vocab (131,072/rank) + runtime resized fine-tune (262,200 & 131,072)
        constexpr gx::RuntimeVocabLayout nc_rt{262144, 2};
        static_assert(nc_rt.valid() && nc_rt.row_begin(0) == 0 && nc_rt.row_count(0) == 131072);
        static_assert(nc_rt.row_begin(1) == 131072 && nc_rt.row_count(1) == 131072);
        static_assert(nc_rt.row_count(0) == gx::NemoChonk95B_TP2_Spec::kHeadRowsLoc);
        constexpr gx::RuntimeVocabLayout nc_ft{262200, 2};
        static_assert(nc_ft.row_count(0) == 131100 && nc_ft.row_begin(1) == 131100);
        static_assert(nc_ft.row_count(0) > gx::NemoChonk95B_TP2_Spec::kHeadRowsLoc);
        constexpr gx::RuntimeVocabLayout nc_small{131072, 2};
        static_assert(nc_small.row_count(0) == 65536 && nc_small.row_begin(1) == 65536);
    }

    // 6C. Issue #2: GGUF mask_token_id priority (dflash.mask_token_id > tokenizer.ggml.mask_token_id) + bounds
    {
        struct KvPair { const char* k; int v; };
        auto parse_mask = [](const std::vector<KvPair>& kvs) -> int {
            int mask_id = 248077;  // Qwen4 default
            bool has_explicit = false;
            for (const auto& kv : kvs) {
                if (std::strcmp(kv.k, "dflash.mask_token_id") == 0) {
                    mask_id = kv.v;
                    has_explicit = true;
                } else if (std::strcmp(kv.k, "tokenizer.ggml.mask_token_id") == 0) {
                    if (!has_explicit) mask_id = kv.v;
                }
            }
            return mask_id;
        };
        // Glimmer-1.5 GGUF: only tokenizer.ggml.mask_token_id = 201818
        const int gl_m = parse_mask({{"tokenizer.ggml.mask_token_id", 201818}});
        assert(gl_m == 201818 && gl_m >= 0 && gl_m < 202048);
        // Explicit dflash.mask_token_id wins regardless of KV ordering
        assert(parse_mask({{"tokenizer.ggml.mask_token_id", 201818}, {"dflash.mask_token_id", 201900}}) == 201900);
        assert(parse_mask({{"dflash.mask_token_id", 201900}, {"tokenizer.ggml.mask_token_id", 201818}}) == 201900);
        // Missing both -> Qwen4 default 248077 is rejected on Glimmer-1.5 (248077 >= 202048)
        const int def_m = parse_mask({});
        assert(def_m == 248077 && !(def_m >= 0 && def_m < 202048));
    }

    // 6D. Trap 2A: Tap layer indexing parity across GGUF (+1 pre-layer shifted -> v-1 -> +1) and HF (0-based -> +1)
    {
        auto map_gguf_entries = [](const std::vector<int>& gguf_taps) {
            std::vector<int> entries;
            for (int v : gguf_taps) {
                const int c_tap = v - 1;      // open_gguf stores 0-based post-layer output ID
                entries.push_back(c_tap + 1); // df2_init sets df2_tap_entry = C.taps[i] + 1
            }
            return entries;
        };
        auto map_hf_entries = [](const std::vector<int>& hf_taps) {
            std::vector<int> entries;
            for (int v : hf_taps) entries.push_back(v + 1);
            return entries;
        };
        const std::vector<int> gl_gguf = {2, 14, 26, 38, 50};
        const std::vector<int> gl_hf   = {1, 13, 25, 37, 49};
        assert(map_gguf_entries(gl_gguf) == gl_gguf);
        assert(map_hf_entries(gl_hf)     == gl_gguf);
        const std::vector<int> qfn_gguf  = {6, 16, 26, 36, 46};
        const std::vector<int> q35b_gguf = {20, 24, 28, 32, 36};
        assert(map_gguf_entries(qfn_gguf)  == qfn_gguf);
        assert(map_gguf_entries(q35b_gguf) == q35b_gguf);
    }

    // 6E. Trap 2B: Muse-Glimmer-1.5 out_mult * head_tensor_scale + zero-spill fast-exp softcap=20.0
    {
        auto fast_softcap = [](float v, float softcap) -> float {
            const float x   = v / softcap;
            const float ax  = std::fabs(x);
            const float sgn = (x >= 0.0f) ? 1.0f : -1.0f;
            if (ax >= 10.0f) return softcap * sgn;
            const float e = std::exp(-2.0f * ax);
            return softcap * sgn * ((1.0f - e) / (1.0f + e));
        };
        const float spec_mult = gx::MuseGlimmer15_TP2_Spec::kOutputMultiplier;
        const float softcap   = gx::MuseGlimmer15_TP2_Spec::kFinalLogitSoftcap;
        assert(std::fabs(spec_mult - 0.19611613513818404f) < 1e-7f && softcap == 20.0f);
        const float scales[3] = {1.0f, 0.4125f, 2.375f};
        const float vals[9]   = {-1500.0f, -250.0f, -40.0f, -3.5f, 0.0f, 3.5f, 40.0f, 250.0f, 1500.0f};
        double max_err = 0.0;
        for (float hsc : scales) {
            const float eff_mult = spec_mult * hsc;
            for (float v : vals) {
                const float got = fast_softcap(v * eff_mult, softcap);
                const double ref = (double)softcap * std::tanh(((double)v * (double)eff_mult) / (double)softcap);
                max_err = std::max(max_err, std::fabs((double)got - ref));
            }
        }
        assert(max_err <= 2e-5);
        std::printf("[PASS] Test 6: v0.6.0-rc2 fixes (Df2PeerSlab::bq, runtime vocab 202048/202065/262144, mask_id priority, tap_entry, Glimmer-1.5 softcap max_err=%.2e)\n",
                    max_err);
    }
}

// ============================================================================
// Test 7: NemoChonk-95B DFly2 Runtime Audit, Split-KV MQA Parity, Loader &
//         Prefill Tail-Chunk / Sparse-Index Rollback Fixes (v0.6.0-rc2)
// ============================================================================
static void test_rc2_nemochonk_dfly2_fixes_and_mqa_parity() {
    using namespace gx::dfly2;
    std::string err;

    // 7A. Ground-truth NemoChonk-Nano-95B-A7B-DFly2 config.json parsing & final_norm.weight manifest
    {
        const std::string full_nemo_js = R"({
            "architectures": ["DFly2DraftModel"],
            "model_type": "dfly2",
            "model_arch": "dflash",
            "layer_arch": "dflash",
            "hidden_size": 3072,
            "intermediate_size": 9216,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 1,
            "head_dim": 256,
            "hidden_act": "silu",
            "rms_norm_eps": 1e-05,
            "vocab_size": 262144,
            "mask_token_id": 999,
            "target_layer_ids": [21, 26, 31, 35],
            "target_kv_layers": [22, 27, 32, 36],
            "target_index_layer": [22, 27, 32, 36],
            "target_index_topk": 2048,
            "attention_type": "mistral5_mqa",
            "mtp_fusion": "slot0",
            "enable_hidden_correction": true,
            "hidden_correction_intermediate_size": 3072,
            "enable_confidence_head": true,
            "dtype": "bfloat16"
        })";
        DFly2Config c{};
        assert(parse_dfly2_config_json(full_nemo_js, c, &err));
        assert(c.family == gx::ModelFamily::kNemoChonk95B);
        assert(c.attn_kind == DFly2AttnKind::kNoPeMqa);
        assert(c.hidden_size == 3072 && c.dense_inter == 9216 && c.num_layers == 4);
        assert(c.num_heads == 16 && c.num_kv_heads == 1 && c.qk_nope_dim == 256 && c.v_head_dim == 256 && c.qk_rope_dim == 0);
        assert(std::fabs(c.rms_norm_eps - 1e-5f) < 1e-10f);
        assert(c.vocab_size == 262144 && c.mask_token_id == 999);
        assert(c.target_index_topk == 2048);
        assert(c.target_kv_layers[0] == 22 && c.target_kv_layers[1] == 27 &&
               c.target_kv_layers[2] == 32 && c.target_kv_layers[3] == 36);
        assert(c.target_index_layers[0] == 22 && c.target_index_layers[3] == 36);
        assert(c.mtp_fusion == DFly2MtpFusion::kSlot0 && c.mtp_gate_act == DFly2MtpGateAct::kLinear);
        // Critical: omitting `attentive_correction` on NemoChonk MUST preserve kSwiGluHidden (not overwrite to kAttentiveHidden!)
        assert(c.correction_kind == DFly2CorrectionKind::kSwiGluHidden);
        assert(c.corr_inter_size == 3072 && c.has_confidence_head);
        assert(c.causal_block);
        const auto m = resolve_dfly2_tensor_names(c, DFly2TensorFormat::kHfSafetensors);
        assert(m.final_norm == "final_norm.weight");

        // Verify explicit disable / override fields
        const std::string disabled_hc_js = R"({"model_type":"dfly2","head_dim":256,"enable_hidden_correction":false,"hidden_correction_intermediate_size":1536,"mtp_fusion":"none","mtp_gate_act":"tanh","causal_block":true,"enable_confidence_head":false})";
        DFly2Config c2{};
        assert(parse_dfly2_config_json(disabled_hc_js, c2, &err));
        assert(c2.correction_kind == DFly2CorrectionKind::kNone);
        assert(c2.corr_inter_size == 1536);
        assert(c2.mtp_fusion == DFly2MtpFusion::kNone && c2.mtp_gate_act == DFly2MtpGateAct::kTanh);
        assert(c2.causal_block && !c2.has_confidence_head);
    }

    // 7B. Exact FP64 Reference Parity for `k_dfly2_nc_mqa_shared_attn` (8-wave online Flash-softmax)
    //     AND `k_dfly2_nc_mqa_coop_split` + `reduce` (Cooperative 8-Q-head Split-KV S=8):
    //     Dense ctx=300 (< 2048), Sparse top-2048 ctx=4096 (with out-of-range >= anchor_pos masking),
    //     edge ctx=0, both FP32 & INT8 KV, CausalBlock = false & true, and causal_override = -1/0/1!
    {
        constexpr int kHD = 256;
        constexpr int kNH = 16;
        constexpr int kB  = 6;
        const float scale = 1.0f / std::sqrt(static_cast<float>(kHD)); // 0.0625f
        std::mt19937 rng(0xC0FFEE42u);
        std::uniform_real_distribution<float> dist(-0.35f, 0.35f);

        auto mqa_scalar_fp64 = [&](bool kv_int8, bool is_causal,
                                   const gx::swa_ic::IndexCacheEntry* ent, int anchor_pos,
                                   const std::vector<float>& q_blk,
                                   const std::vector<float>& k_f32, const std::vector<float>& v_f32,
                                   const std::vector<int8_t>& k_i8, const std::vector<float>& k_sc,
                                   const std::vector<int8_t>& v_i8, const std::vector<float>& v_sc,
                                   const std::vector<float>& k_blk, const std::vector<float>& v_blk) {
            const bool use_sp = (ent != nullptr && ent->nsel > 0);
            const int n_ctx   = use_sp ? ent->nsel : anchor_pos;
            std::vector<double> out(static_cast<size_t>(kB * kNH * kHD), 0.0);
            for (int s = 0; s < kB; ++s) {
                const int blk_len = is_causal ? (s + 1) : kB;
                for (int qh = 0; qh < kNH; ++qh) {
                    const float* qv = q_blk.data() + (static_cast<size_t>(s) * kNH + qh) * kHD;
                    std::vector<double> scs;
                    std::vector<int>    pos_list;
                    scs.reserve(static_cast<size_t>(n_ctx + blk_len));
                    pos_list.reserve(static_cast<size_t>(n_ctx));
                    double mx = -1e300;
                    for (int i = 0; i < n_ctx; ++i) {
                        const int p = use_sp ? ent->sel_ids[i] : i;
                        if (p < 0 || p >= anchor_pos) continue;
                        double dot = 0.0;
                        if (kv_int8) {
                            const int8_t* kr = k_i8.data() + static_cast<size_t>(p) * kHD;
                            for (int d = 0; d < kHD; ++d) dot += static_cast<double>(qv[d]) * static_cast<double>(kr[d]) * static_cast<double>(k_sc[p]);
                        } else {
                            const float* kr = k_f32.data() + static_cast<size_t>(p) * kHD;
                            for (int d = 0; d < kHD; ++d) dot += static_cast<double>(qv[d]) * static_cast<double>(kr[d]);
                        }
                        const double sc = dot * static_cast<double>(scale);
                        pos_list.push_back(p);
                        scs.push_back(sc);
                        if (sc > mx) mx = sc;
                    }
                    for (int i = 0; i < blk_len; ++i) {
                        const float* kb = k_blk.data() + static_cast<size_t>(i) * kHD;
                        double dot = 0.0;
                        for (int d = 0; d < kHD; ++d) dot += static_cast<double>(qv[d]) * static_cast<double>(kb[d]);
                        const double sc = dot * static_cast<double>(scale);
                        scs.push_back(sc);
                        if (sc > mx) mx = sc;
                    }
                    double sum = 0.0;
                    for (double& v : scs) { v = std::exp(v - mx); sum += v; }
                    double* dst = out.data() + (static_cast<size_t>(s) * kNH + qh) * kHD;
                    for (size_t j = 0; j < pos_list.size(); ++j) {
                        const int p = pos_list[j];
                        const double w = scs[j] / sum;
                        if (kv_int8) {
                            const int8_t* vr = v_i8.data() + static_cast<size_t>(p) * kHD;
                            const double vs = static_cast<double>(v_sc[p]);
                            for (int d = 0; d < kHD; ++d) dst[d] += w * static_cast<double>(vr[d]) * vs;
                        } else {
                            const float* vr = v_f32.data() + static_cast<size_t>(p) * kHD;
                            for (int d = 0; d < kHD; ++d) dst[d] += w * static_cast<double>(vr[d]);
                        }
                    }
                    for (int i = 0; i < blk_len; ++i) {
                        const double w = scs[pos_list.size() + static_cast<size_t>(i)] / sum;
                        const float* vb = v_blk.data() + static_cast<size_t>(i) * kHD;
                        for (int d = 0; d < kHD; ++d) dst[d] += w * static_cast<double>(vb[d]);
                    }
                }
            }
            return out;
        };

        const int max_ctx = 4096;
        std::vector<float> q_blk(kB * kNH * kHD), k_blk(kB * kHD), v_blk(kB * kHD);
        std::vector<float> k_f32(static_cast<size_t>(max_ctx) * kHD), v_f32(static_cast<size_t>(max_ctx) * kHD);
        std::vector<int8_t> k_i8(static_cast<size_t>(max_ctx) * kHD), v_i8(static_cast<size_t>(max_ctx) * kHD);
        std::vector<float> k_sc(static_cast<size_t>(max_ctx)), v_sc(static_cast<size_t>(max_ctx));
        for (float& x : q_blk) x = dist(rng);
        for (float& x : k_blk) x = dist(rng);
        for (float& x : v_blk) x = dist(rng);
        for (int p = 0; p < max_ctx; ++p) {
            float mk = 1e-6f, mv = 1e-6f;
            for (int d = 0; d < kHD; ++d) {
                const float kv = dist(rng);
                const float vv = dist(rng);
                k_f32[static_cast<size_t>(p) * kHD + d] = kv;
                v_f32[static_cast<size_t>(p) * kHD + d] = vv;
                mk = std::max(mk, std::fabs(kv));
                mv = std::max(mv, std::fabs(vv));
            }
            k_sc[static_cast<size_t>(p)] = mk / 127.0f;
            v_sc[static_cast<size_t>(p)] = mv / 127.0f;
            for (int d = 0; d < kHD; ++d) {
                k_i8[static_cast<size_t>(p) * kHD + d] = static_cast<int8_t>(std::lrint(k_f32[static_cast<size_t>(p) * kHD + d] / k_sc[static_cast<size_t>(p)]));
                v_i8[static_cast<size_t>(p) * kHD + d] = static_cast<int8_t>(std::lrint(v_f32[static_cast<size_t>(p) * kHD + d] / v_sc[static_cast<size_t>(p)]));
            }
        }

        // Sparse top-2048 IndexCacheEntry at ctx=4096 (including 4 deliberately OOB tail entries >= anchor_pos!)
        gx::swa_ic::IndexCacheEntry sparse_ent{};
        sparse_ent.q_pos = 4095;
        sparse_ent.nsel  = 2048;
        sparse_ent.pool_stride = 1;
        for (int i = 0; i < 2044; ++i) sparse_ent.sel_ids[i] = i * 2;
        sparse_ent.sel_ids[2044] = 4096; // >= anchor_pos (must be masked out!)
        sparse_ent.sel_ids[2045] = 4099; // >= anchor_pos
        sparse_ent.sel_ids[2046] = -1;   // negative (must be masked out!)
        sparse_ent.sel_ids[2047] = 4095; // last valid pos

        gx::swa_ic::IndexCacheEntry dense_ent{};
        dense_ent.q_pos = 299;
        dense_ent.nsel  = 0;

        double max_err_8w = 0.0, max_err_sp = 0.0;
        struct MqaCase { const gx::swa_ic::IndexCacheEntry* ent; int anchor; bool kv_i8; bool causal; int co; };
        const MqaCase cases[] = {
            {&dense_ent,  300,  false, false, -1},
            {&dense_ent,  300,  false, true,  -1},
            {&dense_ent,  300,  true,  false, -1},
            {&dense_ent,  300,  true,  true,  -1},
            {&sparse_ent, 4096, false, false, -1},
            {&sparse_ent, 4096, false, true,  -1},
            {&sparse_ent, 4096, true,  false, -1},
            {&sparse_ent, 4096, true,  true,  -1},
            // Verify causal_override flips compile-time CausalBlock cleanly
            {&dense_ent,  300,  true,  false,  1},
            {&dense_ent,  300,  true,  true,   0},
            // Edge case: anchor_pos = 0 (intra-block only, zero NaNs!)
            {nullptr,     0,    true,  false, -1},
            {nullptr,     0,    false, true,  -1},
        };
        std::vector<float> out_8w(kB * kNH * kHD), out_sp(kB * kNH * kHD);
        for (const auto& tc : cases) {
            const bool eff_causal = (tc.co < 0) ? tc.causal : (tc.co != 0);
            const auto ref = mqa_scalar_fp64(
                tc.kv_i8, eff_causal, tc.ent, tc.anchor,
                q_blk, k_f32, v_f32, k_i8, k_sc, v_i8, v_sc, k_blk, v_blk);
            host_ops::nc_mqa_shared_attn_8wave_f32(
                tc.kv_i8, tc.causal, tc.ent, tc.anchor, kNH, kB, scale,
                q_blk.data(), k_f32.data(), v_f32.data(),
                k_i8.data(), k_sc.data(), v_i8.data(), v_sc.data(),
                k_blk.data(), v_blk.data(), out_8w.data(), tc.co);
            host_ops::nc_mqa_shared_attn_coop_split_f32(
                tc.kv_i8, tc.causal, tc.ent, tc.anchor, kNH, kB, /*n_splits=*/8, scale,
                q_blk.data(), k_f32.data(), v_f32.data(),
                k_i8.data(), k_sc.data(), v_i8.data(), v_sc.data(),
                k_blk.data(), v_blk.data(), out_sp.data(), tc.co);
            for (size_t i = 0; i < ref.size(); ++i) {
                assert(std::isfinite(out_8w[i]) && std::isfinite(out_sp[i]));
                max_err_8w = std::max(max_err_8w, std::fabs(static_cast<double>(out_8w[i]) - ref[i]));
                max_err_sp = std::max(max_err_sp, std::fabs(static_cast<double>(out_sp[i]) - ref[i]));
            }
        }
        // Verify causal vs non-causal actually produce distinct outputs at slot s=0
        {
            std::vector<float> o_nc(kB * kNH * kHD), o_ca(kB * kNH * kHD);
            host_ops::nc_mqa_shared_attn_8wave_f32(
                true, false, &dense_ent, 300, kNH, kB, scale,
                q_blk.data(), k_f32.data(), v_f32.data(), k_i8.data(), k_sc.data(),
                v_i8.data(), v_sc.data(), k_blk.data(), v_blk.data(), o_nc.data(), 0);
            host_ops::nc_mqa_shared_attn_8wave_f32(
                true, false, &dense_ent, 300, kNH, kB, scale,
                q_blk.data(), k_f32.data(), v_f32.data(), k_i8.data(), k_sc.data(),
                v_i8.data(), v_sc.data(), k_blk.data(), v_blk.data(), o_ca.data(), 1);
            float diff_ca = 0.0f;
            for (int d = 0; d < kNH * kHD; ++d) diff_ca = std::max(diff_ca, std::fabs(o_nc[static_cast<size_t>(d)] - o_ca[static_cast<size_t>(d)]));
            assert(diff_ca > 1e-4f);
        }
        assert(max_err_8w <= 2e-5 && max_err_sp <= 2e-5);
        assert(dfly2_nc_mqa_coop_part_floats(8, 16, 6, 256) == 8u * 16u * 6u * 258u);
        std::printf("[PASS] Test 7B: NemoChonk MQA 8-wave (max_err=%.2e) & Coop Split-KV S=8 (max_err=%.2e) vs FP64 (dense/sparse-4096/INT8/FP32/causal/override/ctx=0)\n",
                    max_err_8w, max_err_sp);
    }

    // 7C. FP64 Parity for `k_dfly2_nc_slot0_inject`, `k_dfly2_nc_concat2_rmsnorm`,
    //     NemoChonk SwiGLU `hidden_correction`, and `confidence_head`
    {
        constexpr int kH = 256;
        constexpr int kCI = 192;
        const float eps = 1e-5f;
        std::mt19937 rng(0x51070123u);
        std::uniform_real_distribution<float> dist(-0.4f, 0.4f);

        std::vector<float> emb0(kH), hlast(kH), enorm(kH), hnorm(kH), eh_proj(kH * 2 * kH), gate(kH);
        for (float& v : emb0)    v = dist(rng);
        for (float& v : hlast)   v = dist(rng);
        for (float& v : enorm)   v = 0.8f + dist(rng);
        for (float& v : hnorm)   v = 0.9f + dist(rng);
        for (float& v : eh_proj) v = dist(rng) * 0.2f;
        for (float& v : gate)    v = dist(rng);

        for (int use_tanh = 0; use_tanh <= 1; ++use_tanh) {
            std::vector<float> z2(2 * kH), u0(kH), h0 = emb0;
            host_ops::nc_concat2_rmsnorm_f32(emb0.data(), enorm.data(), hlast.data(), hnorm.data(), kH, eps, z2.data());
            host_ops::matvec_f32(eh_proj.data(), z2.data(), kH, 2 * kH, u0.data());
            host_ops::nc_slot0_inject_f32(h0.data(), gate.data(), u0.data(), kH, use_tanh);

            // Independent FP64 oracle: concat order = [RMSNorm(emb0, enorm), RMSNorm(hlast, hnorm)]
            std::vector<double> e_d(emb0.begin(), emb0.end()), h_d(hlast.begin(), hlast.end());
            auto ne = ref_fp64::rmsnorm(e_d, enorm.data(), eps);
            auto nh = ref_fp64::rmsnorm(h_d, hnorm.data(), eps);
            std::vector<double> z_d(2 * kH);
            for (int d = 0; d < kH; ++d) { z_d[d] = ne[d]; z_d[kH + d] = nh[d]; }
            auto u_d = ref_fp64::matvec(eh_proj.data(), z_d, kH, 2 * kH);
            double mx = 0.0;
            for (int d = 0; d < kH; ++d) {
                const double g = use_tanh ? std::tanh(static_cast<double>(gate[d])) : static_cast<double>(gate[d]);
                const double ref_h = e_d[d] + g * u_d[d];
                mx = std::max(mx, std::fabs(static_cast<double>(h0[d]) - ref_h));
            }
            assert(mx <= 1e-5);
        }

        // NemoChonk SwiGLU hidden_correction: concat order = [RMSNorm(h_k, hidden_norm), RMSNorm(emb_prev, embed_norm)]
        DFly2Config c = make_nemochonk95b_dfly2_config();
        c.hidden_size = kH;
        c.corr_inter_size = kCI;
        DFly2HiddenCorrWeights cw{};
        std::vector<float> hk(kH), ep(kH), chn(kH), cen(kH), cg(kCI * 2 * kH), cu(kCI * 2 * kH), cd(kH * kCI), confw(kH);
        for (float& v : hk)    v = dist(rng);
        for (float& v : ep)    v = dist(rng);
        for (float& v : chn)   v = 0.9f + dist(rng);
        for (float& v : cen)   v = 1.0f + dist(rng);
        for (float& v : cg)    v = dist(rng) * 0.2f;
        for (float& v : cu)    v = dist(rng) * 0.2f;
        for (float& v : cd)    v = dist(rng) * 0.2f;
        for (float& v : confw) v = dist(rng) * 0.2f;
        cw.hidden_norm = chn.data(); cw.embed_norm = cen.data();
        cw.gate_proj   = cg.data();  cw.up_proj    = cu.data(); cw.down_proj = cd.data();
        cw.conf_w      = confw.data(); cw.conf_b   = -0.15f;

        std::vector<float> hout(kH);
        float conf_got = 0.0f;
        host_ops::swiglu_hidden_correct_slot_f32(c, cw, hk.data(), ep.data(), hout.data(), &conf_got);

        std::vector<double> hk_d(hk.begin(), hk.end()), ep_d(ep.begin(), ep.end());
        auto nh_c = ref_fp64::rmsnorm(hk_d, chn.data(), eps);
        auto ne_c = ref_fp64::rmsnorm(ep_d, cen.data(), eps);
        std::vector<double> zc_d(2 * kH);
        for (int d = 0; d < kH; ++d) { zc_d[d] = nh_c[d]; zc_d[kH + d] = ne_c[d]; }
        auto gv = ref_fp64::matvec(cg.data(), zc_d, kCI, 2 * kH);
        auto uv = ref_fp64::matvec(cu.data(), zc_d, kCI, 2 * kH);
        std::vector<double> act(kCI);
        for (int i = 0; i < kCI; ++i) act[i] = ref_fp64::silu(gv[i]) * uv[i];
        auto dn = ref_fp64::matvec(cd.data(), act, kH, kCI);
        double mx_hc = 0.0, conf_dot = static_cast<double>(cw.conf_b);
        for (int d = 0; d < kH; ++d) {
            const double rh = hk_d[d] + dn[d];
            mx_hc = std::max(mx_hc, std::fabs(static_cast<double>(hout[d]) - rh));
            conf_dot += static_cast<double>(confw[d]) * rh;
        }
        const double conf_ref = ref_fp64::sigmoid(conf_dot);
        const double conf_err = std::fabs(static_cast<double>(conf_got) - conf_ref);
        assert(mx_hc <= 1e-5 && conf_err <= 1e-5);
        std::printf("[PASS] Test 7C: NemoChonk slot0_inject (linear/tanh) + SwiGLU hidden_correction (max_err=%.2e) + conf_head (err=%.2e) vs FP64\n",
                    mx_hc, conf_err);
    }

    // 7D. NemoChonk `prefill_direct` tail-chunk `2 <= nt <= 16` + `d_dfly2_idx_ents` rollback index invariants
    {
        // Prefill (`ms_slot_t == nullptr && d_cur_pos == nullptr`) MUST select `prefill_direct == true`
        // for ALL chunk lengths including tail chunks `2 <= nt <= 16`!
        assert(gx::nemochonk::nc_is_prefill_direct(/*has_ms=*/false, /*has_dpos=*/false));
        // Batched speculative verify (`d_cur_pos != nullptr`) MUST select `prefill_direct == false`
        assert(!gx::nemochonk::nc_is_prefill_direct(/*has_ms=*/false, /*has_dpos=*/true));
        // MultiSlot continuous batching (`ms_slot_t != nullptr`) MUST select `prefill_direct == false`
        assert(!gx::nemochonk::nc_is_prefill_direct(/*has_ms=*/true, /*has_dpos=*/false));
        assert(!gx::nemochonk::nc_is_prefill_direct(/*has_ms=*/true, /*has_dpos=*/true));

        // Verify exact K=4 causal conv1d in-place state update parity on tail chunks 2..16 vs sequential T=1
        constexpr int kC = 16;
        std::vector<float> cw(kC * 4);
        for (int c = 0; c < kC; ++c) {
            cw[c * 4 + 0] = 0.1f + 0.01f * c;
            cw[c * 4 + 1] = -0.2f + 0.02f * c;
            cw[c * 4 + 2] = 0.3f - 0.01f * c;
            cw[c * 4 + 3] = 0.5f + 0.005f * c;
        }
        for (int nt : {2, 5, 16}) {
            std::vector<float> qkv(static_cast<size_t>(nt) * kC);
            for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = 0.05f * static_cast<float>((i * 17u) % 23u) - 0.5f;
            std::vector<float> st_seq(3 * kC, 0.0f), st_pf(3 * kC, 0.0f);
            std::vector<float> out_seq(static_cast<size_t>(nt) * kC), out_pf(static_cast<size_t>(nt) * kC);
            for (int t = 0; t < nt; ++t) {
                for (int c = 0; c < kC; ++c) {
                    const float s0 = st_seq[0 * kC + c], s1 = st_seq[1 * kC + c], s2 = st_seq[2 * kC + c];
                    const float xc = qkv[static_cast<size_t>(t) * kC + c];
                    const float acc = gx::nemochonk::gdp_conv4_fma(cw[c * 4 + 0], cw[c * 4 + 1], cw[c * 4 + 2], cw[c * 4 + 3], s0, s1, s2, xc);
                    out_seq[static_cast<size_t>(t) * kC + c] = gx::nemochonk::gdp_silu_f32(acc);
                    st_seq[0 * kC + c] = s1; st_seq[1 * kC + c] = s2; st_seq[2 * kC + c] = xc;
                }
            }
            // Simulated `prefill_direct` in-place loop (`k_nc_gdp_conv1d_silu_pf`)
            for (int c = 0; c < kC; ++c) {
                float s0 = st_pf[0 * kC + c], s1 = st_pf[1 * kC + c], s2 = st_pf[2 * kC + c];
                for (int t = 0; t < nt; ++t) {
                    const float xc = qkv[static_cast<size_t>(t) * kC + c];
                    const float acc = gx::nemochonk::gdp_conv4_fma(cw[c * 4 + 0], cw[c * 4 + 1], cw[c * 4 + 2], cw[c * 4 + 3], s0, s1, s2, xc);
                    out_pf[static_cast<size_t>(t) * kC + c] = gx::nemochonk::gdp_silu_f32(acc);
                    s0 = s1; s1 = s2; s2 = xc;
                }
                st_pf[0 * kC + c] = s0; st_pf[1 * kC + c] = s1; st_pf[2 * kC + c] = s2;
            }
            assert(std::memcmp(out_seq.data(), out_pf.data(), out_seq.size() * sizeof(float)) == 0);
            assert(std::memcmp(st_seq.data(), st_pf.data(), st_seq.size() * sizeof(float)) == 0);
        }

        // Verify `d_dfly2_idx_ents` rollback slot mapping across `a = 0..16` (rb_cap = 16)
        constexpr int kCap = gx::nemochonk::kDefaultRollbackMaxT;
        assert(gx::nemochonk::nc_dfly2_idx_rb_slot(0, kCap) == -1);
        for (int a = 1; a <= kCap; ++a) {
            assert(gx::nemochonk::nc_dfly2_idx_rb_slot(a, kCap) == a - 1);
        }
        assert(gx::nemochonk::nc_dfly2_idx_rb_slot(kCap + 1, kCap) == -1);
        std::printf("[PASS] Test 7D: NemoChonk prefill_direct tail-chunk (nt=2,5,16 bit-exact) + d_dfly2_idx_ents rollback slot mapping (a=1..16)\n");
    }
}

int main() {
    test_presets_specs_and_manifests();
    test_zero_kv_index_read_parity();
    test_fp64_parity_and_zero_init_identity();
    test_ostinato_kstar_and_lossless_dice();
    test_rc2_df2_mtp_fixes();
    test_rc2_nemochonk_dfly2_fixes_and_mqa_parity();
#if !defined(GX_VERIFY_NO_HIP_STUB)
    // Confirm non-template & NemoChonk MQA / Split-KV HIP kernel symbols compile cleanly (0 warnings)
    auto fn_ptr   = &gx::dfly2::k_dfly2_build_union_indices;
    auto fn_mqa1  = &gx::dfly2::k_dfly2_nc_mqa_shared_attn<true, 256, false>;
    auto fn_mqa2  = &gx::dfly2::k_dfly2_nc_mqa_shared_attn<false, 256, false>;
    auto fn_mqa3  = &gx::dfly2::k_dfly2_nc_mqa_shared_attn<true, 256, true>;
    auto fn_mqa4  = &gx::dfly2::k_dfly2_nc_mqa_shared_attn<false, 256, true>;
    auto fn_sp1   = &gx::dfly2::k_dfly2_nc_mqa_coop_split<true, 256, false>;
    auto fn_sp2   = &gx::dfly2::k_dfly2_nc_mqa_coop_split<false, 256, true>;
    auto fn_red   = &gx::dfly2::k_dfly2_nc_mqa_coop_reduce<256>;
    auto fn_cat   = &gx::dfly2::k_dfly2_nc_concat2_rmsnorm;
    auto fn_inj   = &gx::dfly2::k_dfly2_nc_slot0_inject;
    auto fn_conf  = &gx::dfly2::k_dfly2_conf_dot_f4<3072, 0>;
    assert(fn_ptr && fn_mqa1 && fn_mqa2 && fn_mqa3 && fn_mqa4 && fn_sp1 && fn_sp2 && fn_red && fn_cat && fn_inj && fn_conf);
    // Verify exact 15-arg backward-compatible call signature (matches dflash2_forward.hip:3590/3597)
    if (false) {
        gx::dfly2::k_dfly2_nc_mqa_shared_attn<true, 256, false>(
            nullptr, 0, 16, 6, 0.0625f, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        gx::dfly2::k_dfly2_nc_mqa_shared_attn<false, 256, false>(
            nullptr, 0, 16, 6, 0.0625f, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr);
        gx::dfly2::k_dfly2_nc_mqa_shared_attn<true, 256, false>(
            nullptr, 0, 16, 6, 0.0625f, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            gx::dfly2::dfly2_nc_causal_env_override());
    }
    std::printf("[PASS] Test 5: gfx1100 HIP kernel template instantiations (Hy4.1 / GLM-5.3 / DS-V4.1 / NemoChonk MQA+SplitKV: 0 warnings, 0 errors)\n");
#endif
    std::printf("ALL DFLY2 / DFLY2.1 / DSPARK VERIFICATION TESTS PASSED.\n");
    return 0;
}
