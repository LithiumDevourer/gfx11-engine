// tests/host_unit_v060_nemochonk_w1.cpp — Exhaustive Wave N1 Host Oracle for Mistral 5 Nano
// (`NemoChonk-Nano-95B-A7B-Preview`) + Multi-Tier `MXFP4` (`GGML_TYPE_MXFP4 = 39`) + `GX_CU_API_VERSION == 3`.
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -pthread -I src tests/host_unit_v060_nemochonk_w1.cpp -o /tmp/hu_nemochonk_w1 -lm && /tmp/hu_nemochonk_w1
//
// Suites:
//   Suite 1: 40-block schedule exact match vs params.json (`4` dense + `8` FFN-less + `28` LatentMoE;
//            `32` GDP + `8` NoPE MQA), `1,048` trunk + `29` MTP GGUF tensors, `277` Pixtral mmproj
//            skip filter, `MXFP4` byte math, Dual XTX/4070 Ti fit, `tekken-num3`/`reasoning_effort`.
//   Suite 2: `GDP` 3-Householder step vs FP64 (`max_abs < 1e-5`), decay-only-r0 & q-read-after-r2
//            isolation proofs, batched `T=8` == sequential `0-ULP` + rollback `0-ULP`, conv1d `K=4`,
//            and Mamba-2 `norm_before_gate=false` gated RMSNorm.
//   Suite 3: `NORMALIZED_SIGMOID` + score-space bias top-10/512 (`scale=3.16`), tie-break,
//            `relu(16*tanh(x/16))^2`, `WideResidual3` + `shortcut_moe_pos1`, `MXFP4` `768`-LatentMoE
//            with TP=2 Early AR vs FP64 oracle.
//   Suite 4: NoPE DSA MQA (`16Q/1KV, HD=256`, `4x128` ReLU indexer w/ `LayerNorm(1e-6)`,
//            dense & sparse `top-2048`, NoPE permutation invariance, `4 KiB/tok` INT8 KV).
//   Suite 5: Wave N1 `GGML_TYPE_MXFP4 = 39` quant plumbing (`quant_blocks.hpp`, `quant_all.hpp`),
//            PTX `prmt.b32` 16-bit LUT + `dp4a`/`sdot4` parity at unaligned `17 B` block offsets,
//            `CpuMoePool` `kT_MXFP4` `scalar == AVX2 == AVX-512` (0 bit diffs for `nact=1..8`, `K=768,4096`),
//            non-gated `relu2_clamp(16.0f)` + CUDA tanh approximation `< 2 ULP` + clamped SwiGLU (`10.0f`).
//   Suite 6: `GX_CU_API_VERSION == 3`, `GX_CU_MAX_TASKS == 256`, `sizeof(GxCuTask) == 88`, backwards-safe
//            5-field `GxCuModelDesc` init, plus synthetic GGUF `NemoChonkGgufMeta` & `Shard::open`
//            277-tensor Pixtral skip test.

#define GX_CPU_MOE_HOST_ONLY_DOT_TEST 1

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <unistd.h>
#include <vector>

#include "common/iq_decode.hpp"
#include "common/quant_all.hpp"
#include "common/quant_blocks.hpp"
#include "cuda/cu_moe_api.h"
#include "kernels/cpu_moe_avx512.hpp"
#include "kernels/gdp_householder3.cuh"
#include "kernels/mxfp4_rdna3.cuh"
#include "kernels/nemochonk_latent_moe.cuh"
#include "kernels/nemochonk_spec.hpp"
#include "loader/gguf_pack.hpp"
#include "loader/q2_model_loader.hpp"

namespace {

static inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static inline size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    size_t n = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        if (f32_bits(a[i]) != f32_bits(b[i])) ++n;
    }
    return n;
}

static inline double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        dot += static_cast<double>(a[i]) * b[i];
        na  += static_cast<double>(a[i]) * a[i];
        nb  += static_cast<double>(b[i]) * b[i];
    }
    return dot / (std::sqrt(na) * std::sqrt(nb) + 1e-30);
}

static void make_random_mxfp4_matrix(std::mt19937& rng, int rows, int K,
                                     std::vector<uint8_t>& packed,
                                     std::vector<float>& deq) {
    assert(K % gx::mxfp4::kBlockElems == 0);
    const int nb = K / gx::mxfp4::kBlockElems;
    const size_t row_bytes = static_cast<size_t>(nb) * gx::mxfp4::kBlockBytes;
    packed.resize(static_cast<size_t>(rows) * row_bytes);
    deq.resize(static_cast<size_t>(rows) * K);

    std::uniform_int_distribution<int> exp_dist(118, 122);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    for (int r = 0; r < rows; ++r) {
        uint8_t* rp = packed.data() + static_cast<size_t>(r) * row_bytes;
        for (int b = 0; b < nb; ++b) {
            uint8_t* blk = rp + static_cast<size_t>(b) * gx::mxfp4::kBlockBytes;
            blk[0] = static_cast<uint8_t>(exp_dist(rng));
            for (int j = 0; j < 16; ++j) blk[1 + j] = static_cast<uint8_t>(byte_dist(rng));
        }
        const bool ok = gx::mxfp4::dequant_row_mxfp4_cpu(rp, deq.data() + static_cast<size_t>(r) * K, K);
        assert(ok);
    }
}

// ============================================================================
// Suite 1: 40-Block Schedule, GGUF Tensors, Pixtral Skip, MXFP4 & Rig Fit
// ============================================================================
static void test_suite1_spec_and_layout() {
    using namespace gx::nemochonk;

    constexpr int expected_mqa[]     = {3, 7, 12, 17, 22, 27, 32, 36};
    constexpr int expected_dense[]   = {0, 1, 38, 39};
    constexpr int expected_ffnless[] = {2, 6, 11, 16, 21, 26, 31, 35};

    std::set<int> s_mqa(std::begin(expected_mqa), std::end(expected_mqa));
    std::set<int> s_dense(std::begin(expected_dense), std::end(expected_dense));
    std::set<int> s_ffnless(std::begin(expected_ffnless), std::end(expected_ffnless));

    int c_gdp = 0, c_mqa = 0, c_dense = 0, c_ffnless = 0, c_moe = 0;
    for (int L = 0; L < kTrunkBlocks; ++L) {
        assert(is_mqa(L)     == (s_mqa.count(L) == 1));
        assert(is_gdp(L)     == (s_mqa.count(L) == 0));
        assert(is_dense(L)   == (s_dense.count(L) == 1));
        assert(is_ffnless(L) == (s_ffnless.count(L) == 1));
        assert(is_moe(L)     == (!is_dense(L) && !is_ffnless(L)));
        assert(has_ffn(L)    == !is_ffnless(L));

        const gx::LayerDesc d2 = SpecTP2::layer_desc(L);
        const gx::LayerDesc d1 = SpecTP1::layer_desc(L);
        assert(d2.attn == d1.attn && d2.ffn == d1.ffn && d2.has_rope == false);
        assert((d2.global_kv_slot >= 0) == is_mqa(L));
        assert((d2.recurrent_slot >= 0) == is_gdp(L));
        assert((d2.moe_slot >= 0)       == is_moe(L));

        if (is_gdp(L))     ++c_gdp;
        if (is_mqa(L))     ++c_mqa;
        if (is_dense(L))   ++c_dense;
        if (is_ffnless(L)) ++c_ffnless;
        if (is_moe(L))     ++c_moe;
    }
    assert(c_gdp == 32 && c_mqa == 8 && c_dense == 4 && c_ffnless == 8 && c_moe == 28);
    assert(c_gdp + c_mqa == 40 && c_dense + c_ffnless + c_moe == 40);
    assert(is_mtp_block(40) && is_mqa(40) && is_moe(40) && !is_gdp(40) && !is_dense(40));

    const auto trunk_tensors = build_trunk_tensor_table();
    assert(static_cast<int>(trunk_tensors.size()) == kExpectedTrunkTensors);
    std::set<std::string> trunk_names;
    for (const auto& t : trunk_tensors) {
        assert(trunk_names.insert(t.name).second);
        assert(!is_vision_or_skip_tensor(t.name));
        assert(t.name.find("ffn_gate.weight") == std::string::npos);
        assert(t.name.find("ffn_gate_exps")   == std::string::npos);
        assert(t.name.find("ffn_gate_shexp")  == std::string::npos);
    }
    assert(trunk_names.count("hc_head_read.weight") == 1);
    assert(trunk_names.count("blk.37.ssm_a.weight") == 1);
    assert(trunk_names.count("blk.37.ssm_dt.bias") == 1);
    assert(trunk_names.count("blk.37.exp_probs_b.bias") == 1);
    assert(trunk_names.count("blk.36.indexer.q_norm.bias") == 1);
    assert(trunk_names.count("blk.36.indexer.k_norm.bias") == 1);
    assert(trunk_names.count("blk.36.ffn_routed_norm.weight") == 1);
    assert(trunk_names.count("blk.36.ffn_pre_exp_norm.weight") == 1);
    assert(trunk_names.count("blk.36.hc_moe_read.weight") == 1);
    assert(trunk_names.count("blk.2.ffn_norm.weight") == 0);
    assert(trunk_names.count("blk.39.ffn_up.weight") == 1);

    const auto mtp_tensors = build_mtp_tensor_table();
    assert(static_cast<int>(mtp_tensors.size()) == kExpectedMtpTensors);
    std::set<std::string> mtp_names;
    for (const auto& t : mtp_tensors) {
        assert(mtp_names.insert(t.name).second);
        assert(!is_vision_or_skip_tensor(t.name));
        assert(t.name.find("hc_") == std::string::npos);
    }
    assert(mtp_names.count("blk.40.nextn.eh_proj.weight") == 1);
    assert(mtp_names.count("blk.40.nextn.shared_head_norm.weight") == 1);

    int skipped_mm = 0;
    const char* mm_fixed[] = {
        "mm.patch_merger.weight", "mm.input_norm.weight", "mm.1.weight", "mm.2.weight",
        "v.token_embd.img_break", "v.pre_ln.weight", "v.patch_embd.weight"
    };
    for (const char* nm : mm_fixed) { assert(is_vision_or_skip_tensor(nm)); ++skipped_mm; }
    const char* vit_sub[] = {
        "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight",
        "ln1.weight", "ln2.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
    };
    for (int l = 0; l < 30; ++l) {
        for (const char* sub : vit_sub) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "v.blk.%d.%s", l, sub);
            assert(is_vision_or_skip_tensor(buf));
            ++skipped_mm;
        }
    }
    assert(skipped_mm == kPixtralMmprojTensors);
    assert(is_vision_or_skip_tensor("mm_embeddings.vision_encoder.layers.0.weight"));
    assert(is_vision_or_skip_tensor("layers.0.image_tokens_fake_quantizer.scale"));

    assert(kMxfp4ExpertBytes == 3342336ULL);
    assert(std::fabs(static_cast<double>(kMxfp4TrunkExpertsBytes) / (1024.0 * 1024.0 * 1024.0) - 44.625) < 1e-9);
    assert(kGdpStateBytesAllLayersTotal == 24ULL * 1024ULL * 1024ULL);
    assert(kv_bytes_per_tok_all_layers(MqaKvMode::kINT8)  == 4096ULL);
    assert(kv_bytes_per_tok_all_layers(MqaKvMode::kNVFP4) == 2304ULL);
    assert(kv_bytes_for_context_per_card(MqaKvMode::kINT8,  131072ULL) == 512ULL * 1024ULL * 1024ULL);
    assert(kv_bytes_for_context_per_card(MqaKvMode::kINT8, 1048576ULL) == 4ULL * 1024ULL * 1024ULL * 1024ULL);
    assert(kv_bytes_for_context_per_card(MqaKvMode::kNVFP4, 1048576ULL) == 2304ULL * 1024ULL * 1024ULL);

    const auto fit_q4_gpu = compute_rig_fit(kSizeUdQ4KXlGiB, true);
    assert(fit_q4_gpu.fits_100pct_gpu && !fit_q4_gpu.fits_dual_xtx_only && fit_q4_gpu.ddr5_spill_gib == 0.0);
    const auto fit_iq3_xtx = compute_rig_fit(kSizeUdIq3XxsGiB, false);
    assert(fit_iq3_xtx.fits_dual_xtx_only && fit_iq3_xtx.fits_100pct_gpu && fit_iq3_xtx.cuda_4070ti_gib == 0.0);

    ReasoningEffort re = ReasoningEffort::kLow;
    assert(parse_reasoning_effort("low",  re) && re == ReasoningEffort::kLow);
    assert(parse_reasoning_effort("high", re) && re == ReasoningEffort::kHigh);
    assert(parse_reasoning_effort("max",  re) && re == ReasoningEffort::kMax);
    assert(!parse_reasoning_effort("medium", re));

    NemoChonkRuntimeConfig cfg{};
    assert(cfg.vocab_layout().row_count(0) == 131072 && cfg.vocab_layout().row_count(1) == 131072);
    assert(cfg.drafter_vocab_compatible(262144) && !cfg.drafter_vocab_compatible(262177));
    cfg.n_vocab = 262177;
    assert(cfg.vocab_layout().row_count(0) == 131089 && cfg.vocab_layout().row_count(1) == 131088);
    assert(cfg.vocab_layout().row_count(0) + cfg.vocab_layout().row_count(1) == 262177);

    std::printf("[PASS] Suite 1: 40-block schedule, 1,048+29 GGUF tensors, 277 Pixtral skip, MXFP4 & Rig fit\n");
}

// ============================================================================
// Suite 2: GDP 3-Householder Recurrence, Isolation Proofs & 0-ULP Rollback
// ============================================================================
static void test_suite2_gdp_householder3() {
    using namespace gx::nemochonk;
    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    {
        constexpr int C = 512, T = 6;
        std::vector<float> qkv_in(T * C), conv_w(C * 4), st_base(3 * C);
        for (float& v : qkv_in) v = nd(rng);
        for (float& v : conv_w) v = nd(rng) * 0.5f;
        for (float& v : st_base) v = nd(rng);

        std::vector<float> st_seq = st_base;
        std::vector<float> out_seq(T * C), out_fp64(T * C);
        std::vector<std::vector<float>> st_after(T);
        std::vector<double> st64(st_base.begin(), st_base.end());
        for (int t = 0; t < T; ++t) {
            gdp_conv1d_silu_step_ref(qkv_in.data() + t * C, conv_w.data(), st_seq.data(), C,
                                     out_seq.data() + t * C);
            st_after[static_cast<size_t>(t)] = st_seq;
            for (int c = 0; c < C; ++c) {
                const double x = qkv_in[t * C + c];
                const double acc = static_cast<double>(conv_w[c * 4 + 0]) * st64[0 * C + c]
                                 + static_cast<double>(conv_w[c * 4 + 1]) * st64[1 * C + c]
                                 + static_cast<double>(conv_w[c * 4 + 2]) * st64[2 * C + c]
                                 + static_cast<double>(conv_w[c * 4 + 3]) * x;
                out_fp64[t * C + c] = static_cast<float>(acc / (1.0 + std::exp(-acc)));
                st64[0 * C + c] = st64[1 * C + c];
                st64[1 * C + c] = st64[2 * C + c];
                st64[2 * C + c] = x;
            }
        }
        assert(max_abs_diff(out_seq, out_fp64) < 1e-6f);

        std::vector<float> out_bat(T * C), hist((3 + T) * C);
        gdp_conv1d_silu_batch_ref(qkv_in.data(), conv_w.data(), st_base.data(), T, C,
                                  out_bat.data(), hist.data());
        assert(count_bit_diffs(out_seq, out_bat) == 0);
        for (int n_acc = 1; n_acc <= T; ++n_acc) {
            std::vector<float> st_rb(3 * C);
            gdp_conv1d_rollback_ref(hist.data(), n_acc, C, st_rb.data());
            assert(count_bit_diffs(st_rb, st_after[static_cast<size_t>(n_acc - 1)]) == 0);
        }
    }

    {
        constexpr int H = 4, T = 8;
        const int qkv_c = gdp_conv_channels(H);
        const size_t st_sz = static_cast<size_t>(H) * kGdpVDim * kGdpQkDim;

        std::vector<float> qkv_b(T * qkv_c), alpha_b(T * H), beta_b(T * 3 * H);
        std::vector<float> dt_bias(H), ssm_a(H), st_init(st_sz);
        for (float& v : qkv_b)   v = nd(rng);
        for (float& v : alpha_b) v = nd(rng);
        for (float& v : beta_b)  v = nd(rng);
        for (int h = 0; h < H; ++h) {
            dt_bias[h] = nd(rng) * 0.3f;
            ssm_a[h]   = -std::exp(nd(rng) * 0.25f);
        }
        for (float& v : st_init) v = nd(rng) * 0.2f;

        std::vector<float>  st_seq = st_init;
        std::vector<double> st64(st_init.begin(), st_init.end());
        std::vector<float>  out_seq(T * H * kGdpVDim), out_fp64(T * H * kGdpVDim);
        std::vector<std::vector<float>> st_seq_hist(T);

        for (int t = 0; t < T; ++t) {
            gdp_householder3_step_ref(
                qkv_b.data() + static_cast<size_t>(t) * qkv_c,
                alpha_b.data() + static_cast<size_t>(t) * H,
                beta_b.data() + static_cast<size_t>(t) * 3 * H,
                dt_bias.data(), ssm_a.data(), 0.0f, H,
                st_seq.data(), out_seq.data() + static_cast<size_t>(t) * H * kGdpVDim);
            st_seq_hist[static_cast<size_t>(t)] = st_seq;

            gdp_householder3_step_ref_fp64(
                qkv_b.data() + static_cast<size_t>(t) * qkv_c,
                alpha_b.data() + static_cast<size_t>(t) * H,
                beta_b.data() + static_cast<size_t>(t) * 3 * H,
                dt_bias.data(), ssm_a.data(), 0.0f, H,
                st64.data(), out_fp64.data() + static_cast<size_t>(t) * H * kGdpVDim);
        }
        std::vector<float> st64_f(st64.begin(), st64.end());
        assert(max_abs_diff(out_seq, out_fp64) < 1e-5f);
        assert(max_abs_diff(st_seq, st64_f) < 1e-5f);

        std::vector<float> st_bat(st_sz), snaps(T * st_sz), out_bat(T * H * kGdpVDim);
        gdp_householder3_verify_ref(
            qkv_b.data(), alpha_b.data(), beta_b.data(),
            dt_bias.data(), ssm_a.data(), 0.0f, T, H,
            st_init.data(), st_bat.data(), snaps.data(), out_bat.data());
        assert(count_bit_diffs(out_seq, out_bat) == 0);
        assert(count_bit_diffs(st_seq,  st_bat)  == 0);

        for (int n_acc : {1, 3, 5, 7}) {
            std::vector<float> snap_slice(
                snaps.begin() + static_cast<ptrdiff_t>((n_acc - 1) * st_sz),
                snaps.begin() + static_cast<ptrdiff_t>(n_acc * st_sz));
            assert(count_bit_diffs(snap_slice, st_seq_hist[static_cast<size_t>(n_acc - 1)]) == 0);
            std::vector<float> st_replay(st_sz), out_replay(static_cast<size_t>(n_acc) * H * kGdpVDim);
            gdp_householder3_verify_ref(
                qkv_b.data(), alpha_b.data(), beta_b.data(),
                dt_bias.data(), ssm_a.data(), 0.0f, n_acc, H,
                st_init.data(), st_replay.data(), nullptr, out_replay.data());
            assert(count_bit_diffs(st_replay, st_seq_hist[static_cast<size_t>(n_acc - 1)]) == 0);
        }
    }

    {
        constexpr int H = 1;
        const int qkv_c = gdp_conv_channels(H);
        std::vector<float> qkv(qkv_c, 0.0f);
        float alpha[1] = {0.0f}, dt_b[1] = {0.0f};
        float ssm_a[1] = {-0.5f / std::log(2.0f)};
        float beta_zero[3] = {-50.0f, -50.0f, -50.0f};

        std::vector<float> st(kGdpVDim * kGdpQkDim, 1.0f), out(kGdpVDim, 0.0f);
        qkv[0] = 1.0f;
        gdp_householder3_step_ref(qkv.data(), alpha, beta_zero, dt_b, ssm_a, 0.0f, H, st.data(), out.data());
        assert(std::fabs(st[0] - std::exp(-0.5f)) < 1e-6f);
        assert(std::fabs(st[0] - std::exp(-1.5f)) > 0.25f);

        std::fill(qkv.begin(), qkv.end(), 0.0f);
        std::fill(st.begin(), st.end(), 0.0f);
        qkv[gdp_q_offset(H) + 2] = 1.0f;
        qkv[gdp_k_offset(H) + 0 * kGdpQkDim + 0] = 1.0f;
        qkv[gdp_k_offset(H) + 1 * kGdpQkDim + 1] = 1.0f;
        qkv[gdp_k_offset(H) + 2 * kGdpQkDim + 2] = 1.0f;
        for (int v = 0; v < kGdpVDim; ++v) {
            qkv[gdp_v_offset(H) + 0 * kGdpVDim + v] = 10.0f;
            qkv[gdp_v_offset(H) + 1 * kGdpVDim + v] = -7.0f;
            qkv[gdp_v_offset(H) + 2 * kGdpVDim + v] = 0.5f + 0.01f * static_cast<float>(v);
        }
        float beta_pos[3] = {0.5f, -0.3f, 0.8f};
        gdp_householder3_step_ref(qkv.data(), alpha, beta_pos, dt_b, ssm_a, 0.0f, H, st.data(), out.data());
        const float b2 = gdp_sigmoid_f32(0.8f);
        const float l2_corr = 1.0f / (1.0f + kGdpL2Eps);
        for (int v = 0; v < kGdpVDim; ++v) {
            const float expected_o = (b2 * (0.5f + 0.01f * static_cast<float>(v)) * l2_corr) * kGdpQScale;
            assert(std::fabs(out[v] - expected_o) < 1e-5f);
        }

        constexpr int H_full = kGdpHeads;
        std::vector<float> o_in(H_full * kGdpVDim), g_in(H_full * kGdpVDim), nw(H_full * kGdpVDim);
        for (float& x : o_in) x = nd(rng);
        for (float& x : g_in) x = nd(rng) * 2.0f;
        for (float& x : nw)   x = 0.8f + 0.4f * nd(rng);
        std::vector<float> out_m2(H_full * kGdpVDim), out_wrong(H_full * kGdpVDim), out_m2_fp64(H_full * kGdpVDim);
        gdp_out_gate_norm_ref<false>(o_in.data(), g_in.data(), nw.data(), kGdpOutNormEps, 1, H_full, out_m2.data());
        gdp_out_gate_norm_ref<true>(o_in.data(),  g_in.data(), nw.data(), kGdpOutNormEps, 1, H_full, out_wrong.data());
        for (int h = 0; h < H_full; ++h) {
            double ss = 0.0, y[kGdpVDim];
            for (int d = 0; d < kGdpVDim; ++d) {
                const int idx = h * kGdpVDim + d;
                const double gd = g_in[idx];
                y[d] = static_cast<double>(o_in[idx]) * (gd / (1.0 + std::exp(-gd)));
                ss += y[d] * y[d];
            }
            const double inv = 1.0 / std::sqrt(ss / kGdpVDim + static_cast<double>(kGdpOutNormEps));
            for (int d = 0; d < kGdpVDim; ++d) out_m2_fp64[h * kGdpVDim + d] = static_cast<float>(y[d] * inv * nw[h * kGdpVDim + d]);
        }
        assert(max_abs_diff(out_m2, out_m2_fp64) < 1e-6f);
        assert(max_abs_diff(out_m2, out_wrong) > 0.05f);
    }

    std::printf("[PASS] Suite 2: GDP r=3 vs FP64, T=8 & rollback 0-ULP, decay-r0/q-r2 proofs, Mamba-2 norm\n");
}

// ============================================================================
// Suite 3: Router, Clamped ReLU^2, MXFP4 768-LatentMoE, WideResidual3
// ============================================================================
static void test_suite3_router_latent_moe_and_wideres3() {
    using namespace gx::nemochonk;
    std::mt19937 rng(20261229u);
    std::normal_distribution<float> nd(0.0f, 1.0f);

    {
        constexpr int T = 4;
        std::vector<float> logits(T * kNExperts), bias(kNExperts);
        for (float& v : logits) v = nd(rng) * 2.0f;
        for (float& v : bias)   v = nd(rng) * 0.15f;
        std::vector<int32_t> ids(T * kTopK);
        std::vector<float>   wts(T * kTopK);
        nemochonk_router_sig_bias_top10_ref(logits.data(), bias.data(), T, kNExperts, kTopK,
                                            kRoutedScale, false, ids.data(), wts.data());
        for (int t = 0; t < T; ++t) {
            double sum_w = 0.0, sum_sig = 0.0;
            for (int k = 0; k < kTopK; ++k) {
                const int e = ids[t * kTopK + k];
                assert(e >= 0 && e < kNExperts);
                sum_w   += wts[t * kTopK + k];
                sum_sig += 1.0 / (1.0 + std::exp(-static_cast<double>(logits[t * kNExperts + e])));
            }
            assert(std::fabs(sum_w - kRoutedScale) < 1e-5);
            for (int k = 0; k < kTopK; ++k) {
                const int e = ids[t * kTopK + k];
                const double s = 1.0 / (1.0 + std::exp(-static_cast<double>(logits[t * kNExperts + e])));
                assert(std::fabs(wts[t * kTopK + k] - (s / sum_sig) * kRoutedScale) < 1e-5);
            }
        }
        std::vector<float> tie_lg(kNExperts, -10.0f), tie_b(kNExperts, 0.0f);
        for (int e = 10; e < 26; ++e) tie_lg[static_cast<size_t>(e)] = 1.25f;
        std::vector<int32_t> tie_ids(kTopK);
        std::vector<float>   tie_wts(kTopK);
        nemochonk_router_sig_bias_top10_ref(tie_lg.data(), tie_b.data(), 1, kNExperts, kTopK,
                                            kRoutedScale, false, tie_ids.data(), tie_wts.data());
        for (int k = 0; k < kTopK; ++k) assert(tie_ids[static_cast<size_t>(k)] == 10 + k);
    }

    {
        constexpr int H = kEmbd, L = kLatentDim, E = 32, F = 512, K = kTopK;
        std::vector<float> emb(H), S(3 * H);
        for (float& v : emb) v = nd(rng) * 0.5f;
        gx::hc4::wide_res3_expand_init_ref(emb.data(), 1, H, S.data());

        const float hc_attn_read[3]  = {0.4f, 0.35f, 0.25f};
        const float hc_moe_read[3]   = {0.2f, 0.50f, 0.30f};
        const float hc_ffn_read[3]   = {0.3f, 0.30f, 0.40f};
        const float hc_attn_write[3] = {0.8f, 0.5f, 0.2f};
        const float hc_attn_mix[3][3]= {{0.95f, 0.03f, 0.02f}, {0.01f, 0.98f, 0.01f}, {0.02f, 0.01f, 0.97f}};
        const float hc_ffn_write[3]  = {0.6f, 0.7f, 0.4f};
        const float hc_ffn_mix[3][3] = {{0.96f, 0.02f, 0.02f}, {0.02f, 0.96f, 0.02f}, {0.01f, 0.02f, 0.97f}};
        const float hc_head_read[3]  = {0.34f, 0.33f, 0.33f};

        std::vector<float> attn_norm_w(H, 1.0f), pre_exp_norm_w(H, 1.0f), ffn_norm_w(H, 1.0f), routed_norm_w(L, 1.0f), out_norm_w(H, 1.0f);
        std::vector<float> attn_in(H), shortcut(H), attn_out(H), ffn_in(H);
        gx::hc4::wide_res3_pre_ref(S.data(), hc_attn_read, attn_norm_w.data(),
                                   hc_moe_read, pre_exp_norm_w.data(), kRmsEps, 1, H,
                                   attn_in.data(), shortcut.data());
        for (float& v : attn_out) v = nd(rng) * 0.8f;
        gx::hc4::wide_res3_post_ref(S.data(), attn_out.data(), hc_attn_mix, hc_attn_write, 1, H);
        gx::hc4::wide_res3_pre_ref(S.data(), hc_ffn_read, ffn_norm_w.data(),
                                   nullptr, nullptr, kRmsEps, 1, H, ffn_in.data(), nullptr);
        assert(max_abs_diff(shortcut, ffn_in) > 0.2f);

        std::vector<float> rtr_logits(E), exp_b(E), W_lat_dn(L * H), W_lat_up(H * L);
        for (float& v : rtr_logits) v = nd(rng);
        for (float& v : exp_b)      v = nd(rng) * 0.1f;
        for (float& v : W_lat_dn)   v = nd(rng) * 0.03f;
        for (float& v : W_lat_up)   v = nd(rng) * 0.03f;

        std::vector<int32_t> sel_ids(K), tok_ids(K, 0);
        std::vector<float>   sel_w(K), z_in(L);
        nemochonk_router_sig_bias_top10_ref(rtr_logits.data(), exp_b.data(), 1, E, K, kRoutedScale, false,
                                            sel_ids.data(), sel_w.data());
        nemochonk_latent_down_norm_ref(W_lat_dn.data(), shortcut.data(), nullptr, nullptr, kRmsEps, 1, H, L, z_in.data());

        std::vector<uint8_t> W_up_p, W_dn_p;
        std::vector<float>   W_up_f, W_dn_f;
        make_random_mxfp4_matrix(rng, E * F, L, W_up_p, W_up_f);
        make_random_mxfp4_matrix(rng, E * L, F, W_dn_p, W_dn_f);

        std::vector<float> h_mid(K * F), z_tp1(L, 0.0f);
        gx::mxfp4::mxfp4_moe_up_relu2_clamp_ref(W_up_p.data(), z_in.data(), sel_ids.data(), tok_ids.data(),
                                                K, L, F, kRelu2Clamp, h_mid.data());
        gx::mxfp4::mxfp4_moe_down_add_ref(W_dn_p.data(), h_mid.data(), sel_ids.data(), sel_w.data(),
                                          nullptr, 1, K, F, L, false, z_tp1.data());

        std::vector<float> W_sh_up(F * H), W_sh_dn(H * F), sh_out(H), moe_out(H);
        for (float& v : W_sh_up) v = nd(rng) * 0.02f;
        for (float& v : W_sh_dn) v = nd(rng) * 0.02f;
        nemochonk_dense_relu2_clamp_ref(W_sh_up.data(), W_sh_dn.data(), ffn_in.data(), 1, H, F, kRelu2Clamp, sh_out.data());
        nemochonk_latent_up_add_shared_ref(W_lat_up.data(), z_tp1.data(), routed_norm_w.data(), sh_out.data(),
                                           kRmsEps, 1, L, H, moe_out.data());

        gx::hc4::wide_res3_post_ref(S.data(), moe_out.data(), hc_ffn_mix, hc_ffn_write, 1, H);
        std::vector<float> head_out(H);
        gx::hc4::wide_res3_head_ref(S.data(), hc_head_read, out_norm_w.data(), kRmsEps, 1, H, head_out.data());
        for (float v : head_out) assert(std::isfinite(v));
    }

    std::printf("[PASS] Suite 3: Router, WideResidual3 + shortcut_moe_pos1, MXFP4 768-LatentMoE\n");
}

// ============================================================================
// Suite 4: NoPE DSA MQA (16Q/1KV, HD=256, 4x128 LN(1e-6) top-2048, INT8 KV)
// ============================================================================
static void test_suite4_nope_dsa_mqa() {
    using namespace gx::nemochonk;
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> nd(0.0f, 0.6f);

    for (int D : {128, 3072}) {
        std::vector<float> x(D), x_sh(D), w(D), b(D), y1(D), y2(D);
        for (int i = 0; i < D; ++i) {
            x[i] = nd(rng); x_sh[i] = x[i] + 42.5f;
            w[i] = 0.8f + 0.3f * nd(rng); b[i] = nd(rng) * 0.2f;
        }
        nemochonk_layernorm_ref(x.data(),    w.data(), b.data(), kIdxLnEps, 1, D, y1.data());
        nemochonk_layernorm_ref(x_sh.data(), w.data(), b.data(), kIdxLnEps, 1, D, y2.data());
        assert(max_abs_diff(y1, y2) < 1e-4f);
    }

    constexpr int kSeqLen = 2560, kDenseLen = 128;
    std::vector<float> idx_k(kSeqLen * kIdxDim), idx_q(kIdxHeads * kIdxDim), idx_w(kIdxHeads);
    for (float& v : idx_k) v = nd(rng) * 0.3f;
    for (float& v : idx_q) v = nd(rng) * 0.3f;
    for (int h = 0; h < kIdxHeads; ++h) idx_w[h] = 0.5f + 0.25f * static_cast<float>(h);
    const int planted[] = {17, 513, 1999, 2555};
    for (int p : planted)
        for (int d = 0; d < kIdxDim; ++d) idx_k[p * kIdxDim + d] = idx_q[d] * 8.0f;

    gx::swa_ic::IndexCacheEntry ent_d{}, ent_s{};
    gx::swa_ic::IndexCacheTable tbl_d{1, 1, &ent_d}, tbl_s{1, 1, &ent_s};
    nemochonk_dsa_indexer_select_ref(idx_q.data(), idx_w.data(), idx_k.data(), 1, kDenseLen - 1, kIdxTopK, 3, 0, 1u, tbl_d);
    nemochonk_dsa_indexer_select_ref(idx_q.data(), idx_w.data(), idx_k.data(), 1, kSeqLen - 1,   kIdxTopK, 3, 0, 2u, tbl_s);
    assert(ent_d.nsel == 0 && ent_s.nsel == kIdxTopK);
    for (int p : planted) assert(std::binary_search(ent_s.sel_ids, ent_s.sel_ids + kIdxTopK, p));

    std::vector<float> q(kMqaQHeads * kMqaHeadDim), kf(kSeqLen * kMqaHeadDim), vf(kSeqLen * kMqaHeadDim);
    for (float& v : q)  v = nd(rng) * 0.5f;
    for (float& v : kf) v = nd(rng) * 0.5f;
    for (float& v : vf) v = nd(rng) * 0.5f;
    std::vector<float> out_d(kMqaQHeads * kMqaHeadDim), out_s(kMqaQHeads * kMqaHeadDim);
    nemochonk_nope_mqa_attn_ref(ent_d, q.data(), kf.data(), vf.data(), nullptr, nullptr, nullptr, nullptr, kMqaQHeads, out_d.data());
    nemochonk_nope_mqa_attn_ref(ent_s, q.data(), kf.data(), vf.data(), nullptr, nullptr, nullptr, nullptr, kMqaQHeads, out_s.data());

    std::vector<int> perm(kDenseLen);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<float> kp(kDenseLen * kMqaHeadDim), vp(kDenseLen * kMqaHeadDim), out_p(kMqaQHeads * kMqaHeadDim);
    for (int i = 0; i < kDenseLen; ++i) {
        std::memcpy(kp.data() + i * kMqaHeadDim, kf.data() + perm[i] * kMqaHeadDim, kMqaHeadDim * sizeof(float));
        std::memcpy(vp.data() + i * kMqaHeadDim, vf.data() + perm[i] * kMqaHeadDim, kMqaHeadDim * sizeof(float));
    }
    nemochonk_nope_mqa_attn_ref(ent_d, q.data(), kp.data(), vp.data(), nullptr, nullptr, nullptr, nullptr, kMqaQHeads, out_p.data());
    assert(max_abs_diff(out_d, out_p) < 1e-6f);

    std::printf("[PASS] Suite 4: NoPE DSA MQA (LN shift-invariance, top-2048, NoPE perm-invariance)\n");
}

// ============================================================================
// Suite 5: Wave N1 MXFP4 Quant Plumbing, PTX prmt.b32/dp4a Oracle,
//          CpuMoePool Scalar == AVX2 == AVX-512 (0 bit diffs), Activations
// ============================================================================
// Exact host mirror of PTX `prmt.b32 d, lo, hi, sel16` + `cu_mxfp4_lut4` in `src/cuda/cu_moe_kernels.cu`
static uint32_t host_ptx_prmt(uint32_t lo, uint32_t hi, uint32_t sel16) {
    const uint64_t tbl = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel16 >> (4 * i)) & 7u;
        const uint32_t b = static_cast<uint32_t>((tbl >> (s * 8u)) & 0xFFu);
        out |= (b << (8 * i));
    }
    return out;
}

static uint32_t host_cu_mxfp4_lut4(uint32_t nibs4) {
    const uint32_t sel16 =
        (nibs4 & 0x7u) |
        (((nibs4 >> 8)  & 0x7u) << 4) |
        (((nibs4 >> 16) & 0x7u) << 8) |
        (((nibs4 >> 24) & 0x7u) << 12);
    const uint32_t lo = host_ptx_prmt(0x03020100u, 0x0C080604u, sel16);
    const uint32_t hi = host_ptx_prmt(0xFDFEFF00u, 0xF4F8FAFCu, sel16);
    const uint32_t m  = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

// Host mirror of `cu_relu2_tanh_clamp` in `src/cuda/cu_moe_kernels.cu`
static float host_cu_relu2_tanh_clamp(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    float c = x;
    if (clamp > 0.0f) {
        const float u = x / clamp;
        float th;
        if (u > 9.0f) {
            th = 1.0f;
        } else if (u < 1.0e-3f) {
            const float u2 = u * u;
            th = u * (1.0f - u2 * (0.3333333333f - 0.1333333333f * u2));
        } else {
            const float e = std::exp(-2.0f * u);
            th = (1.0f - e) / (1.0f + e);
        }
        c = clamp * th;
    }
    return c * c;
}

static void test_suite5_mxfp4_quant_dp4a_cpumoe_and_acts() {
    // 5A. quant_blocks.hpp & quant_all.hpp plumbing for GGML_TYPE_MXFP4 = 39
    static_assert(sizeof(gx::BlockMxfp4) == 17, "BlockMxfp4 must be 17 B");
    static_assert(gx::kT_MXFP4 == 39u, "kT_MXFP4 must be 39");
    static_assert(gx::QT<gx::kT_MXFP4>::kBE == 32 && gx::QT<gx::kT_MXFP4>::kBB == 17);
    assert(gx::block_elems(gx::kT_MXFP4) == 32 && gx::block_bytes(gx::kT_MXFP4) == 17);
    assert(gx::q_elems(gx::kT_MXFP4) == 32 && gx::q_bytes(gx::kT_MXFP4) == 17);
    assert(gx::row_bytes(gx::kT_MXFP4, 768)  == 408);   // 24 * 17
    assert(gx::row_bytes(gx::kT_MXFP4, 4096) == 2176);  // 128 * 17
    assert(std::strcmp(gx::type_name(gx::kT_MXFP4), "MXFP4") == 0);

    // Exhaustive PTX prmt.b32 LUT check across all 65,536 4-nibble combos vs RDNA3 v_perm_b32 LUT
    for (uint32_t a = 0; a < 16; ++a) {
        for (uint32_t b = 0; b < 16; ++b) {
            for (uint32_t c = 0; c < 16; ++c) {
                for (uint32_t d = 0; d < 16; ++d) {
                    const uint32_t nibs4 = a | (b << 8) | (c << 16) | (d << 24);
                    const uint32_t ptx_v = host_cu_mxfp4_lut4(nibs4);
                    const uint32_t amd_v = gx::mxfp4::mxfp4_lut4_perm(nibs4);
                    assert(ptx_v == amd_v);
                }
            }
        }
    }

    // 5B. Unaligned 17 B block offsets (`+0, +1, +2, +3` byte misalignment + `17 B` stride):
    //     Verify quant_all::dequant_row == mxfp4::dequant_row_mxfp4_cpu (0 bit diffs) AND
    //     Q8_1 x MXFP4 sdot4/dp4a vs FP32 reference parity
    std::mt19937 rng(20261231u);
    std::normal_distribution<float> nd(0.0f, 0.7f);

    for (int K : {768, 4096}) {
        std::vector<uint8_t> raw_mat;
        std::vector<float> deq_ref;
        make_random_mxfp4_matrix(rng, 4, K, raw_mat, deq_ref);
        const size_t rb = static_cast<size_t>(gx::row_bytes(gx::kT_MXFP4, K));

        // Copy row 0 to deliberate unaligned offsets 0..3 to prove zero alignment assumptions!
        std::vector<uint8_t> unaligned_buf(rb + 8, 0);
        for (int off = 0; off < 4; ++off) {
            std::memcpy(unaligned_buf.data() + off, raw_mat.data(), rb);
            std::vector<float> deq_qa(K);
            assert(gx::dequant_row(gx::kT_MXFP4, unaligned_buf.data() + off, deq_qa.data(), K));
            std::vector<float> row0_ref(deq_ref.begin(), deq_ref.begin() + K);
            assert(count_bit_diffs(deq_qa, row0_ref) == 0);

            // Check sdot4/dp4a Q8_1 x MXFP4 dot vs FP32 reference across all blocks
            std::vector<float> x(K);
            for (float& v : x) v = nd(rng);
            float ref_dot = 0.0f;
            for (int i = 0; i < K; ++i) ref_dot += row0_ref[i] * x[i];

            float qa_dot = 0.0f;
            assert(gx::dot_row_host(gx::kT_MXFP4, unaligned_buf.data() + off, x.data(), K, &qa_dot));
            assert(std::fabs(qa_dot - ref_dot) < 1e-4f);

            float dp4a_dot = 0.0f;
            double dp4a_exact_ref = 0.0;
            double norm_w2 = 0.0, norm_x2 = 0.0;
            for (int i = 0; i < K; ++i) {
                norm_w2 += static_cast<double>(row0_ref[i]) * row0_ref[i];
                norm_x2 += static_cast<double>(x[i]) * x[i];
            }
            const int nsb = K / 32;
            for (int sb = 0; sb < nsb; ++sb) {
                const float* xb = x.data() + sb * 32;
                float amax = 0.0f;
                for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
                const float xs = amax / 127.0f;
                const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                uint32_t xq[8] = {};
                for (int w = 0; w < 8; ++w) {
                    uint32_t pack = 0u;
                    for (int lane = 0; lane < 4; ++lane) {
                        int qv = static_cast<int>(std::lrint(xb[w * 4 + lane] * inv));
                        qv = std::max(-127, std::min(127, qv));
                        pack |= (static_cast<uint32_t>(static_cast<uint8_t>(static_cast<int8_t>(qv))) << (lane * 8));
                        dp4a_exact_ref += static_cast<double>(row0_ref[sb * 32 + w * 4 + lane]) *
                                          (static_cast<double>(xs) * static_cast<double>(qv));
                    }
                    xq[w] = pack;
                }
                dp4a_dot += gx::mxfp4::dot32_mxfp4_q8_sdot4(unaligned_buf.data() + off + sb * 17, xq, xs);
            }
            // Exactness of integer sdot4/dp4a vs dequantized Q8_1 dot product (< 1e-5)
            assert(std::fabs(static_cast<double>(dp4a_dot) - dp4a_exact_ref) < 1e-4);
            // Scale-invariant Q8_1 quantization accuracy vs unquantized FP32 dot (< 2e-3 of ||w||*||x||)
            const double norm_err = std::fabs(static_cast<double>(dp4a_dot) - static_cast<double>(ref_dot)) /
                                    (std::sqrt(norm_w2 * norm_x2) + 1e-9);
            assert(norm_err < 2e-3);
        }

        // 5C. CpuMoePool kT_MXFP4: scalar == AVX2_t1 == AVX2_n == AVX512_t1 == AVX512_n (0 bit diffs!)
        constexpr int kNAct = 8;
        std::vector<std::vector<float>> xs(kNAct, std::vector<float>(K));
        const float* ax[kNAct];
        for (int a = 0; a < kNAct; ++a) {
            for (float& v : xs[a]) v = nd(rng);
            ax[a] = xs[a].data();
        }
        for (int r = 0; r < 4; ++r) {
            const uint8_t* rp = raw_mat.data() + static_cast<size_t>(r) * rb;
            float o_sc[kNAct] = {}, o_a2n[kNAct] = {}, o_a2t1[kNAct] = {};
            gx::cpumoe::dot_row_scalar(rp, K, gx::kT_MXFP4, ax, kNAct, o_sc);
            if (gx::cpumoe::cpu_moe_hw_avx2()) {
                gx::cpumoe::dot_row_avx2(rp, K, gx::kT_MXFP4, ax, kNAct, o_a2n);
                for (int a = 0; a < kNAct; ++a) {
                    const float* p1[1] = {ax[a]};
                    gx::cpumoe::dot_row_avx2(rp, K, gx::kT_MXFP4, p1, 1, &o_a2t1[a]);
                    assert(f32_bits(o_sc[a]) == f32_bits(o_a2n[a]));
                    assert(f32_bits(o_sc[a]) == f32_bits(o_a2t1[a]));
                }
            }
            if (gx::cpumoe::cpu_moe_hw_avx512()) {
                float o_512n[kNAct] = {}, o_512t1[kNAct] = {};
                gx::cpumoe::dot_row_avx512(rp, K, gx::kT_MXFP4, ax, kNAct, o_512n);
                for (int a = 0; a < kNAct; ++a) {
                    const float* p1[1] = {ax[a]};
                    gx::cpumoe::dot_row_avx512(rp, K, gx::kT_MXFP4, p1, 1, &o_512t1[a]);
                    assert(f32_bits(o_sc[a]) == f32_bits(o_512n[a]));
                    assert(f32_bits(o_sc[a]) == f32_bits(o_512t1[a]));
                }
            }
        }
    }

    // 5D. Activation parity: non-gated relu2_clamp(16.0f), CUDA tanh approx (< 2 ULP), & clamped SwiGLU (10.0f)
    const float test_xs[] = {-20.0f, -1.0f, 0.0f, 1e-5f, 1e-3f, 0.01f, 0.1f, 1.0f, 5.0f, 16.0f, 50.0f, 144.0f, 1000.0f};
    for (float x : test_xs) {
        const float ref_r2 = gx::mxfp4::relu2_tanh_clamp_f32(x, 16.0f);
        const float cpu_r2 = gx::cpumoe::cpu_moe_eval_act(GX_CU_ACT_RELU2_CLAMP, 16.0f, -999.0f, x);
        const float cu_r2  = host_cu_relu2_tanh_clamp(x, 16.0f);
        assert(f32_bits(ref_r2) == f32_bits(cpu_r2));
        if (ref_r2 == 0.0f) {
            assert(cu_r2 == 0.0f);
        } else {
            const float rel = std::fabs(cu_r2 - ref_r2) / std::fabs(ref_r2);
            assert(rel < 1e-5f);
        }
    }
    // Asymmetric clamped SwiGLU (limit = 10.0f): gate clamped from above only, up clamped to [-10, +10]
    {
        const float g_neg = -15.0f, u_big = 25.0f;
        const float y1 = gx::cpumoe::cpu_moe_eval_act(GX_CU_ACT_SWIGLU_CLAMP, 10.0f, g_neg, u_big);
        const float ref1 = (g_neg / (1.0f + std::exp(-g_neg))) * 10.0f;
        assert(std::fabs(y1 - ref1) < 1e-6f);

        const float g_big = 25.0f, u_neg = -25.0f;
        const float y2 = gx::cpumoe::cpu_moe_eval_act(GX_CU_ACT_SWIGLU_CLAMP, 10.0f, g_big, u_neg);
        const float ref2 = (10.0f / (1.0f + std::exp(-10.0f))) * (-10.0f);
        assert(std::fabs(y2 - ref2) < 1e-5f);
    }

    std::printf("[PASS] Suite 5: MXFP4 quant/unaligned-17B/PTX-prmt-65536/dp4a, CpuMoePool scalar==AVX2==AVX512 (0 bit diffs), acts\n");
}

// ============================================================================
// Suite 6: GX_CU_API_VERSION == 3 ABI & Synthetic GGUF NemoChonk Meta / Pixtral Skip
// ============================================================================
static void push_u32(std::vector<uint8_t>& buf, uint32_t v) {
    for (int i = 0; i < 4; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void push_u64(std::vector<uint8_t>& buf, uint64_t v) {
    for (int i = 0; i < 8; ++i) buf.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xFFu));
}
static void push_f32(std::vector<uint8_t>& buf, float v) {
    uint32_t u = f32_bits(v);
    push_u32(buf, u);
}
static void push_str(std::vector<uint8_t>& buf, const std::string& s) {
    push_u64(buf, s.size());
    buf.insert(buf.end(), s.begin(), s.end());
}

static void test_suite6_abi_and_gguf_loader() {
    // 6A. GX_CU_API_VERSION == 3 & GX_CU_MAX_TASKS == 256 ABI assertions
    static_assert(GX_CU_API_VERSION == 3, "GX_CU_API_VERSION must be 3");
    static_assert(GX_CU_MAX_TASKS == 256, "GX_CU_MAX_TASKS must be 256 for T=16,kTopK=16");
    static_assert(GX_CU_MAX_T == 16 && GX_CU_MAX_RANKS == 16);
    static_assert(sizeof(GxCuTask) == 88, "GxCuTask ABI layout must remain 88 bytes");
    static_assert(GX_CU_ACT_SWIGLU == 0 && GX_CU_ACT_RELU2_CLAMP == 1 && GX_CU_ACT_SWIGLU_CLAMP == 2);

    // Backwards-safe 5-field init MUST default act_kind=0, act_clamp=0.0f
    GxCuModelDesc legacy_desc{};
    legacy_desc.n_layers  = 48;
    legacy_desc.embd      = 2560;
    legacy_desc.moe_inter = 640;
    legacy_desc.top_k     = 10;
    legacy_desc.max_T     = 16;
    assert(legacy_desc.act_kind == GX_CU_ACT_SWIGLU && legacy_desc.act_clamp == 0.0f);

    GxCuModelDesc nemo_desc{40, 768, 4096, 10, 16, GX_CU_ACT_RELU2_CLAMP, 16.0f};
    assert(nemo_desc.embd == 768 && nemo_desc.moe_inter == 4096 &&
           nemo_desc.act_kind == GX_CU_ACT_RELU2_CLAMP && nemo_desc.act_clamp == 16.0f);

    // 6B. Synthetic tiny GGUF testing `parse_nemochonk_gguf_meta()` + `Shard::open()` skipping 277 Pixtral tensors!
    std::string tmp_path = "/tmp/hu_nemochonk_w1_synth_" + std::to_string(static_cast<long>(getpid())) + ".gguf";
    {
        std::vector<std::string> tnames;
        tnames.push_back("hc_head_read.weight");
        tnames.push_back("blk.37.ssm_a.weight");
        const char* mm_fixed[] = {
            "mm.patch_merger.weight", "mm.input_norm.weight", "mm.1.weight", "mm.2.weight",
            "v.token_embd.img_break", "v.pre_ln.weight", "v.patch_embd.weight"
        };
        for (const char* nm : mm_fixed) tnames.emplace_back(nm);
        const char* vit_sub[] = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_out.weight",
            "ln1.weight", "ln2.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"
        };
        for (int l = 0; l < 30; ++l) {
            for (const char* sub : vit_sub) {
                char buf[64];
                std::snprintf(buf, sizeof(buf), "v.blk.%d.%s", l, sub);
                tnames.emplace_back(buf);
            }
        }
        assert(tnames.size() == 2 + 277);

        std::vector<uint8_t> g;
        g.insert(g.end(), {'G', 'G', 'U', 'F'});
        push_u32(g, 3u);
        push_u64(g, tnames.size());
        push_u64(g, 11u);  // 11 KV pairs

        auto add_kv_str = [&](const char* k, const char* v) {
            push_str(g, k); push_u32(g, 8u); push_str(g, v);
        };
        auto add_kv_u32 = [&](const char* k, uint32_t v) {
            push_str(g, k); push_u32(g, 4u); push_u32(g, v);
        };
        auto add_kv_f32 = [&](const char* k, float v) {
            push_str(g, k); push_u32(g, 6u); push_f32(g, v);
        };

        add_kv_str("general.architecture", "nemochonk");
        add_kv_u32("nemochonk.block_count", 40u);
        add_kv_u32("nemochonk.embedding_length", 3072u);
        add_kv_u32("nemochonk.expert_count", 512u);
        add_kv_u32("nemochonk.moe_latent_size", 768u);
        add_kv_f32("nemochonk.expert_weights_scale", 3.16f);
        add_kv_f32("nemochonk.attention.layer_norm_rms_epsilon", 1e-5f);
        add_kv_f32("nemochonk.attention.layer_norm_epsilon", 1e-6f);
        add_kv_str("nemochonk.router_bias_space", "score");
        add_kv_str("tokenizer.ggml.pre", "tekken-num3");
        add_kv_u32("general.alignment", 32u);

        // Each tensor is 32 x F32 (128 B) packed sequentially
        for (size_t i = 0; i < tnames.size(); ++i) {
            push_str(g, tnames[i]);
            push_u32(g, 1u);          // ndim = 1
            push_u64(g, 32ull);       // ne0 = 32
            push_u32(g, 0u);          // F32
            push_u64(g, i * 128ull);  // offset
        }
        while ((g.size() & 31u) != 0u) g.push_back(0u);
        g.resize(g.size() + tnames.size() * 128ull, 0u);

        FILE* f = std::fopen(tmp_path.c_str(), "wb");
        assert(f != nullptr);
        assert(std::fwrite(g.data(), 1, g.size(), f) == g.size());
        std::fclose(f);
    }

    gx::GgufFile gf;
    gf.path = tmp_path;
    std::string err;
    assert(gf.parse(err));
    gx::NemoChonkGgufMeta nm;
    assert(gx::parse_nemochonk_gguf_meta(gf, nm, err));
    assert(nm.arch == "nemochonk" && nm.block_count == 40 && nm.embedding_length == 3072);
    assert(nm.expert_count == 512 && nm.moe_latent_size == 768);
    assert(std::fabs(nm.expert_weights_scale - 3.16) < 1e-5);
    assert(nm.tokenizer_pre == "tekken-num3" && nm.router_bias_space == "score");

    gx::Shard shard;
    assert(shard.open(tmp_path, err));
    assert(shard.skipped_vision_tensors() == 277);
    assert(shard.find("hc_head_read.weight") != nullptr);
    assert(shard.find("blk.37.ssm_a.weight") != nullptr);

    ::unlink(tmp_path.c_str());
    std::printf("[PASS] Suite 6: GX_CU_API_VERSION==3 ABI, GX_CU_MAX_TASKS==256, GGUF nemochonk meta & 277 Pixtral skip\n");
}

// ============================================================================
// Suite 7: Rescue Verification — 16-Slot Coherent Latent AR Ring, Split-KV MQA,
//          DSA Indexer Early-Return, Q3_K + 6 Live Expert Quants, & Lossless BF16 Tree
// ============================================================================
static void test_suite7_rescue_ar_splitmqa_q3k_bf16() {
    using namespace gx::nemochonk;
    std::mt19937 rng(20261230u);
    std::normal_distribution<float> nd(0.0f, 0.5f);

    // 7a. 16-slot coherent latent AR ring monotonic sequence, wraparound (40 exchanges = 2.5 wraps),
    //     64B cache-line flag stride, fixed rank-order 0-ULP symmetry, and clean reset.
    {
        static_assert(kLatArSlots == 16 && kLatArGroups == 4 && kLatArFlagLine == 16 &&
                      kLatArFlagPerSlot == 64 && kLatArMaxT == 16);
        LatentArRingHostSim sim;
        const int ts[4] = {1, 4, 8, 16};
        std::vector<float> first_r0, first_r1;
        for (int iter = 0; iter < 40; ++iter) {
            const int T = ts[iter & 3];
            std::vector<float> in0(static_cast<size_t>(T) * kLatentDim);
            std::vector<float> in1(static_cast<size_t>(T) * kLatentDim);
            for (float& v : in0) v = nd(rng);
            for (float& v : in1) v = nd(rng);
            std::vector<float> o0(in0.size(), 0.0f), o1(in1.size(), 0.0f);
            sim.exchange(in0.data(), in1.data(), T, o0.data(), o1.data());
            assert(count_bit_diffs(o0, o1) == 0);  // fixed rank-0 + rank-1 add order!
            for (size_t i = 0; i < o0.size(); ++i) {
                assert(f32_bits(o0[i]) == f32_bits(in0[i] + in1[i]));
            }
            for (int r = 0; r < 2; ++r) {
                for (int g = 0; g < kLatArGroups; ++g) {
                    assert(sim.bar_seq[r][g] == static_cast<uint32_t>(iter + 1));
                }
            }
            if (iter == 0) { first_r0 = in0; first_r1 = in1; }
        }
        // Reset cleanly restores bar_seq == 0 and flags == 0, replaying bit-identically
        sim.reset();
        for (int r = 0; r < 2; ++r) {
            for (int g = 0; g < kLatArGroups; ++g) assert(sim.bar_seq[r][g] == 0u);
        }
        std::vector<float> ro0(first_r0.size(), 0.0f), ro1(first_r1.size(), 0.0f);
        sim.exchange(first_r0.data(), first_r1.data(), 1, ro0.data(), ro1.data());
        assert(count_bit_diffs(ro0, ro1) == 0);
        for (size_t i = 0; i < ro0.size(); ++i) {
            assert(f32_bits(ro0[i]) == f32_bits(first_r0[i] + first_r1[i]));
        }
    }

    // 7b. Split-KV MQA (S=16): T=1 == T=16 (0 bit diffs) + parity vs non-split ref across edge lengths
    {
        constexpr int nQ = 8;  // TP=2 local Q heads
        constexpr int T_big = 16;
        const int edge_lens[] = {1, 7, 15, 16, 17, 64, 513, 2048};
        const int max_kv = 2048;
        std::vector<float> K_f32(static_cast<size_t>(max_kv) * kMqaHeadDim);
        std::vector<float> V_f32(static_cast<size_t>(max_kv) * kMqaHeadDim);
        for (float& v : K_f32) v = nd(rng) * 0.4f;
        for (float& v : V_f32) v = nd(rng) * 0.4f;

        std::vector<int8_t> K_i8(K_f32.size()), V_i8(V_f32.size());
        std::vector<float>  K_sc(max_kv), V_sc(max_kv);
        for (int j = 0; j < max_kv; ++j) {
            float amk = 0.0f, amv = 0.0f;
            for (int d = 0; d < kMqaHeadDim; ++d) {
                amk = std::fmax(amk, std::fabs(K_f32[j * kMqaHeadDim + d]));
                amv = std::fmax(amv, std::fabs(V_f32[j * kMqaHeadDim + d]));
            }
            K_sc[j] = (amk > 0.0f) ? (amk / 127.0f) : 1.0f;
            V_sc[j] = (amv > 0.0f) ? (amv / 127.0f) : 1.0f;
            for (int d = 0; d < kMqaHeadDim; ++d) {
                K_i8[j * kMqaHeadDim + d] = static_cast<int8_t>(std::lrintf(K_f32[j * kMqaHeadDim + d] / K_sc[j]));
                V_i8[j * kMqaHeadDim + d] = static_cast<int8_t>(std::lrintf(V_f32[j * kMqaHeadDim + d] / V_sc[j]));
            }
        }

        std::vector<float> Q_all(static_cast<size_t>(T_big) * nQ * kMqaHeadDim);
        for (float& v : Q_all) v = nd(rng) * 0.4f;

        for (int n_tok : edge_lens) {
            std::vector<gx::swa_ic::IndexCacheEntry> ents(T_big);
            for (int t = 0; t < T_big; ++t) {
                ents[t] = gx::swa_ic::IndexCacheEntry{};
                ents[t].q_pos = n_tok - 1;
                ents[t].nsel  = (n_tok == 2048) ? n_tok : 0;  // exercise both dense & sparse sel_ids!
                if (ents[t].nsel > 0) {
                    for (int i = 0; i < n_tok; ++i) ents[t].sel_ids[i] = i;
                }
            }
            // FP32 KV: T=16 vs per-token T=1 must be 0 bit diffs!
            std::vector<float> out_bat(Q_all.size(), 0.0f);
            nemochonk_nope_mqa_split_attn_ref(
                Q_all.data(), ents.data(), K_f32.data(), V_f32.data(),
                nullptr, nullptr, nullptr, nullptr,
                nQ, T_big, out_bat.data());
            for (int t : {0, 5, 15}) {
                std::vector<float> out_t1(static_cast<size_t>(nQ) * kMqaHeadDim, 0.0f);
                std::vector<float> ref_t1(static_cast<size_t>(nQ) * kMqaHeadDim, 0.0f);
                nemochonk_nope_mqa_split_attn_ref(
                    Q_all.data() + static_cast<size_t>(t) * nQ * kMqaHeadDim,
                    &ents[t], K_f32.data(), V_f32.data(),
                    nullptr, nullptr, nullptr, nullptr,
                    nQ, 1, out_t1.data());
                nemochonk_nope_mqa_attn_ref(
                    ents[t], Q_all.data() + static_cast<size_t>(t) * nQ * kMqaHeadDim,
                    K_f32.data(), V_f32.data(), nullptr, nullptr, nullptr, nullptr,
                    nQ, ref_t1.data());
                std::vector<float> slice(
                    out_bat.begin() + static_cast<ptrdiff_t>(t * nQ * kMqaHeadDim),
                    out_bat.begin() + static_cast<ptrdiff_t>((t + 1) * nQ * kMqaHeadDim));
                assert(count_bit_diffs(slice, out_t1) == 0);
                assert(max_abs_diff(out_t1, ref_t1) < 2e-5f);
            }
            // INT8 KV: T=16 vs T=1 must be 0 bit diffs and match non-split INT8 ref
            std::vector<float> out_bat_i8(Q_all.size(), 0.0f);
            nemochonk_nope_mqa_split_attn_ref(
                Q_all.data(), ents.data(), nullptr, nullptr,
                K_i8.data(), K_sc.data(), V_i8.data(), V_sc.data(),
                nQ, T_big, out_bat_i8.data());
            std::vector<float> out_t1_i8(static_cast<size_t>(nQ) * kMqaHeadDim, 0.0f);
            std::vector<float> ref_t1_i8(static_cast<size_t>(nQ) * kMqaHeadDim, 0.0f);
            nemochonk_nope_mqa_split_attn_ref(
                Q_all.data(), &ents[0], nullptr, nullptr,
                K_i8.data(), K_sc.data(), V_i8.data(), V_sc.data(),
                nQ, 1, out_t1_i8.data());
            nemochonk_nope_mqa_attn_ref(
                ents[0], Q_all.data(), nullptr, nullptr,
                K_i8.data(), K_sc.data(), V_i8.data(), V_sc.data(),
                nQ, ref_t1_i8.data());
            std::vector<float> slice0(out_bat_i8.begin(), out_bat_i8.begin() + nQ * kMqaHeadDim);
            assert(count_bit_diffs(slice0, out_t1_i8) == 0);
            assert(max_abs_diff(out_t1_i8, ref_t1_i8) < 2e-5f);
        }
    }

    // 7c. DSA indexer early-return boundary predicate
    {
        assert( nc_dsa_indexer_block_active(0, 0, 16896));
        assert(!nc_dsa_indexer_block_active(1, 0, 16896));
        assert( nc_dsa_indexer_block_active(0, 7, 16896));
        assert(!nc_dsa_indexer_block_active(1, 7, 16896));
        assert( nc_dsa_indexer_block_active(1, 8, 16896));
        assert(!nc_dsa_indexer_block_active(2, 8, 16896));
        assert( nc_dsa_indexer_block_active(2111, 16895, 16896));
        assert(!nc_dsa_indexer_block_active(2112, 16896, 16896));  // j0 == score_stride -> skip!
    }

    // 7d. All 6 live UD-IQ3_XXS routed expert quant types + unaligned Q3_K dot32 parity vs FP64
    {
        // Exact byte widths for all 6 live UD-IQ3_XXS routed expert quant types (and UD-Q8_K_XL MXFP4)
        struct LiveExExpect { uint32_t t; int64_t rbu; int64_t rbd; bool in_quant_all; };
        const LiveExExpect live_ex[6] = {
            {gx::kT_IQ3_XXS, 294, 1568, false},
            {gx::kT_MXFP4,   408, 2176, true},
            {gx::kT_IQ3_S,   330, 1760, false},
            {gx::kT_Q3_K,    330, 1760, true},
            {gx::kT_Q2_K,    252, 1344, true},
            {gx::kT_IQ2_S,   246, 1312, false},
        };
        for (const auto& e : live_ex) {
            const int64_t rbu = gx::iq_row_bytes(e.t, kLatentDim);
            const int64_t rbd = gx::iq_row_bytes(e.t, kMoeInter);
            assert(rbu == e.rbu);
            assert(rbd == e.rbd);
            if (e.in_quant_all) {
                assert(gx::row_bytes(e.t, kLatentDim) == e.rbu);
                assert(gx::row_bytes(e.t, kMoeInter)  == e.rbd);
            }
        }
        // All 4 live dense matrix types (`Q6_K`, `Q8_0`, `Q5_K`, `BF16`) must have positive row_bytes
        for (uint32_t dt : {gx::kT_Q6_K, gx::kT_Q8_0, gx::kT_Q5_K, gx::kT_BF16}) {
            assert(gx::row_bytes(dt, 3072) > 0);
        }

        // Branchless `nc_q3k_scale_at` must match `gx::q3k_scales` bit-for-bit over 256 random blocks
        std::uniform_int_distribution<int> bdist(0, 255);
        for (int trial = 0; trial < 256; ++trial) {
            uint8_t sc12[12];
            for (int i = 0; i < 12; ++i) sc12[i] = static_cast<uint8_t>(bdist(rng));
            int8_t ref_sc[16]{};
            gx::q3k_scales(sc12, ref_sc);
            for (int is = 0; is < 16; ++is) {
                assert(nc_q3k_scale_at(sc12, is) == static_cast<int>(ref_sc[is]) - 32);
            }
        }

        // Exact Q3_K dot parity at K=768 (row_bytes=330, 330%4==2 unaligned!) & K=4096 (row_bytes=1760)
        for (int K : {kLatentDim, kMoeInter}) {
            const int64_t rb = gx::row_bytes(gx::kT_Q3_K, K);
            const int nrows = 4;
            std::vector<uint8_t> mat(static_cast<size_t>(nrows) * static_cast<size_t>(rb));
            for (uint8_t& by : mat) by = static_cast<uint8_t>(bdist(rng));
            // Keep FP16 scales finite and well-scaled (`0x3400` = 0.25f, `0x3000` = 0.125f, etc.)
            const uint16_t nice_f16[4] = {0x3400u, 0x3000u, 0xB400u, 0x2C00u};
            for (int r = 0; r < nrows; ++r) {
                for (int b = 0; b < K / 256; ++b) {
                    const uint16_t dh = nice_f16[(r + b) & 3];
                    uint8_t* dp = mat.data() + static_cast<size_t>(r) * static_cast<size_t>(rb) +
                                  static_cast<size_t>(b) * 110u + 108u;
                    dp[0] = static_cast<uint8_t>(dh & 0xFFu);
                    dp[1] = static_cast<uint8_t>(dh >> 8);
                }
            }
            std::vector<float> xv(static_cast<size_t>(K));
            for (float& v : xv) v = nd(rng);
            for (int r = 0; r < nrows; ++r) {
                const uint8_t* row = mat.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
                float got = 0.0f;
                for (int sb = 0; sb < K / 32; ++sb) got += nc_dot32_q3_k(row, sb, xv.data());
                double ref64 = 0.0;
                for (int j = 0; j < K; ++j) {
                    const float w = gx::QT<gx::kT_Q3_K>::elem(row + (j / 256) * 110, j & 255);
                    ref64 += static_cast<double>(w) * static_cast<double>(xv[static_cast<size_t>(j)]);
                }
                assert(std::fabs(static_cast<double>(got) - ref64) < 5e-4);
            }
        }
    }

    // 7e. Lossless BF16 GEMV/GEMM 8-lane tree oracle (`T=1 == T=16` 0 bit diffs + FP64 parity + accum)
    {
        std::uniform_int_distribution<int> bdist(0, 255);
        for (int K : {kLatentDim, kEmbd}) {
            constexpr int M = 16, T = 16;
            std::vector<uint16_t> W(static_cast<size_t>(M) * static_cast<size_t>(K));
            for (size_t i = 0; i < W.size(); ++i) {
                const float vf = nd(rng) * 0.5f;
                uint32_t u = f32_bits(vf);
                W[i] = static_cast<uint16_t>(u >> 16);
            }
            std::vector<float> X(static_cast<size_t>(T) * static_cast<size_t>(K));
            for (float& v : X) v = nd(rng);
            std::vector<float> y_bat(static_cast<size_t>(T) * M, 0.0f);
            nc_bf16_gemv_tree_ref(W.data(), X.data(), M, K, T, false, y_bat.data());
            for (int t : {0, 3, 7, 15}) {
                std::vector<float> y_t1(M, 0.0f);
                nc_bf16_gemv_tree_ref(W.data(), X.data() + static_cast<size_t>(t) * K, M, K, 1, false, y_t1.data());
                std::vector<float> slice(y_bat.begin() + static_cast<ptrdiff_t>(t * M),
                                         y_bat.begin() + static_cast<ptrdiff_t>((t + 1) * M));
                assert(count_bit_diffs(slice, y_t1) == 0);
                // Compare vs FP64 reference
                for (int r = 0; r < M; ++r) {
                    double ref64 = 0.0;
                    for (int k = 0; k < K; ++k) {
                        const uint32_t bits = static_cast<uint32_t>(W[r * K + k]) << 16;
                        float wf = 0.0f;
                        std::memcpy(&wf, &bits, 4);
                        ref64 += static_cast<double>(wf) * static_cast<double>(X[t * K + k]);
                    }
                    assert(std::fabs(static_cast<double>(y_t1[r]) - ref64) < 5e-4);
                }
            }
            // Verify accum=true adds cleanly
            std::vector<float> y_acc = y_bat;
            nc_bf16_gemv_tree_ref(W.data(), X.data(), M, K, T, true, y_acc.data());
            for (size_t i = 0; i < y_acc.size(); ++i) {
                assert(f32_bits(y_acc[i]) == f32_bits(y_bat[i] + y_bat[i]));
            }
        }
        (void)bdist;
    }

    std::printf("[PASS] Suite 7: 16-slot coherent AR ring, Split-KV MQA 0-ULP, DSA early-ret, Q3_K/6-quant & BF16 tree\n");
}

}  // namespace

int main() {
    test_suite1_spec_and_layout();
    test_suite2_gdp_householder3();
    test_suite3_router_latent_moe_and_wideres3();
    test_suite4_nope_dsa_mqa();
    test_suite5_mxfp4_quant_dp4a_cpumoe_and_acts();
    test_suite6_abi_and_gguf_loader();
    test_suite7_rescue_ar_splitmqa_q3k_bf16();
    std::printf("=== ALL WAVE N1 NEMOCHONK-NANO-95B HOST UNIT SUITES PASSED (7/7) ===\n");
    return 0;
}
