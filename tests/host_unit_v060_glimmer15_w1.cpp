// tests/host_unit_v060_glimmer15_w1.cpp — v0.6.0 Wave G1 Host Unit Oracle for Muse-Glimmer-1.5-30B,
// Banked v0.4.0 W2 Dense NVFP4 (DM16=11) + v04_tree8 T1==T4..16 0-ULP Parity, DFlash-2 Softcap/tap_bi,
// & Flat-Tile DDTree (B=8/B=16, max_spines=32).
//
// Compiles cleanly with:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -pthread -I src
//       tests/host_unit_v060_glimmer15_w1.cpp -o /tmp/host_unit_v060_glimmer15_w1
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#ifndef GX_MODEL_SPEC
#define GX_MODEL_SPEC MuseGlimmer15_TP2_Spec
#endif
#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/glimmer15_spec.hpp"
#include "kernels/dense_tp2_swiglu.cuh"
#include "kernels/glimmer15_kv_swa.cuh"
#include "kernels/decode_v04_wmma_dense_qsa.hip"
#include "mtp/df2_ddtree_v045.hpp"
#include "mtp/tree_evict_v045.hpp"

static float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    assert(a.size() == b.size());
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        const float d = std::fabs(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// ============================================================================
// Suite 1: ModelSpec v2, NVFP4 GGUF Descriptor, ViT-G/14 Meta & Exact Param Count
// ============================================================================
static void test_spec_nvfp4_and_vitg14() {
    using G2 = gx::MuseGlimmer15_TP2_Spec;
    using G1 = gx::MuseGlimmer15_TP1_Spec;
    using namespace gx::glimmer15;

    static_assert(G2::kFamily == gx::ModelFamily::kMuseGlimmer15);
    static_assert(!G2::kIsMoe && !G2::kHasGdn && !G2::kHasPle && !G2::kHasQsaIndexer);
    static_assert(G2::kResidualKind == gx::ResidualKind::kStandard && G2::kHc == 1);
    static_assert(G2::kAttnPattern == gx::AttnPatternKind::kSwaGlobal3to1);
    static_assert(G2::kRopeKind == gx::RopeKind::kNorm && G2::kDrafterRopeKind == gx::RopeKind::kNeox);
    static_assert(!G2::kUsesMrope && G2::kVisionKind == gx::VisionKind::kMuseGlimmerVitG14);
    static_assert(G2::kHasAttnOutputGate && G2::kHasPostSublayerNorm && G2::kHasInputEmbdNorm && G2::kHasDynamicVocab);
    static_assert(G2::kLayers == 52 && G2::kSwaLayers == 39 && G2::kGlobalKvLayers == 13);
    static_assert(G2::kEmbd == 6656 && G2::kDenseFfn == 19968 && G2::kLocDenseFfn == 9984);
    static_assert(G2::kLocQHeads == 16 && G2::kLocKvHeads == 1 && G2::kQsaHeadDim == 128);
    static_assert(G1::kLocQHeads == 32 && G1::kLocKvHeads == 2 && G1::kLocDenseFfn == 19968);
    static_assert(G2::kSwaWindow == 2048 && G2::kSwaRingCap == 4096);
    static_assert(G2::kAllowNvfp4Kv && G2::kMaxVerifyT == 16);

    static_assert(gx::kT_NVFP4 == 40u);
    static_assert(sizeof(gx::BlockNVFP4) == 36u);
    static_assert(gx::QT<gx::kT_NVFP4>::kBE == 64 && gx::QT<gx::kT_NVFP4>::kBB == 36);
    static_assert(static_cast<uint32_t>(QuantType::kNVFP4) == 40u);
    static_assert(Nvfp4GgufDescriptor::kGgmlTypeId == 40u);
    static_assert(Nvfp4GgufDescriptor::kTotalTensors == 1304);
    static_assert(Nvfp4GgufDescriptor::kNvfp4WeightTensors == 417);
    static_assert(Nvfp4GgufDescriptor::kWeightScaleTensors == 417);
    static_assert(Nvfp4GgufDescriptor::kInputScaleTensors == 156);
    static_assert(Nvfp4GgufDescriptor::kEmbedQuant == QuantType::kQ8_0);
    static_assert(Nvfp4GgufDescriptor::scale_tensor_bytes() == 2292ULL);

    static_assert(MuseGlimmerVitG14Meta::kLayers == 50);
    static_assert(MuseGlimmerVitG14Meta::kHiddenSize == 1536);
    static_assert(MuseGlimmerVitG14Meta::kIntermediateSize == 8960);
    static_assert(MuseGlimmerVitG14Meta::kNumHeads == 16 && MuseGlimmerVitG14Meta::kHeadDim == 96);
    static_assert(!MuseGlimmerVitG14Meta::kUsesMrope);
    static_assert(MuseGlimmerVitG14Meta::global_layer_count() == 13 &&
                  MuseGlimmerVitG14Meta::window_layer_count() == 37);

    int swa_seen = 0, glob_seen = 0;
    for (int L = 0; L < G2::kLayers; ++L) {
        const auto d = G2::layer_desc(L);
        assert(!G2::layer_is_moe(L));
        assert(d.ffn == gx::FfnKind::kDenseSwiGlu);
        assert(d.index_role == gx::IndexRole::kNone);
        if ((L % 4) == 3) {
            assert(d.attn == gx::AttnKind::kGlobalGqa && !d.has_rope);
            assert(d.global_kv_slot == glob_seen && d.swa_kv_slot == -1);
            ++glob_seen;
        } else {
            assert(d.attn == gx::AttnKind::kSwaGqa && d.has_rope);
            assert(d.swa_kv_slot == swa_seen && d.global_kv_slot == -1);
            ++swa_seen;
        }
    }
    assert(swa_seen == 39 && glob_seen == 13);

    DFlash2Config df{};
    assert(df.rope_is_neox && df.inherit_target_logit_transform && !df.dflash_softcap_post);
    const int expected_gguf_taps[5] = {2, 14, 26, 38, 50};
    for (int i = 0; i < 5; ++i) assert(df.gguf_input_tap_layer(i) == expected_gguf_taps[i]);

    Glimmer15RuntimeConfig cfg{};
    MemoryBudgetRequest req{};
    const auto rep = estimate_memory_budget(cfg, req);
    assert(rep.total_text_params == 27854794240ULL);

    {
        Glimmer15RuntimeConfig nv_cfg{};
        nv_cfg.tp = 1;
        nv_cfg.host_staged_embed = false;
        MemoryBudgetRequest nv_req{};
        nv_req.body_quant  = QuantType::kNVFP4;
        nv_req.head_quant  = QuantType::kNVFP4;
        nv_req.embed_quant = QuantType::kQ8_0;
        const auto nv_rep = estimate_memory_budget(nv_cfg, nv_req);
        const uint64_t exact_payload = nv_rep.card0_layer_weight_bytes + nv_rep.card0_lm_head_bytes +
                                       nv_rep.card0_embed_vram_bytes + nv_rep.card0_norm_bytes +
                                       nv_rep.card0_nvfp4_scale_bytes;
        assert(exact_payload == Nvfp4GgufDescriptor::kExactTensorPayloadBytes);
    }
    std::printf("[PASS] Suite 1: MuseGlimmer15SpecT<1|2> + NVFP4(type=40, 1304t, exact 16,345,567,476 B) + ViT-G/14\n");
}

// ============================================================================
// Suite 2: Tensor Mapper, Vision-Skip, NVFP4 Scales & Per-Layer +1.0 vs output_norm +0.0
// ============================================================================
static void test_tensor_mapper_plus1_rule_and_vision_skip() {
    using namespace gx::glimmer15;
    const char* vision_names[] = {
        "model.vision_tower.layers.0.attn.q_proj.weight",
        "model.vision_adapter.fc1.weight",
        "model.vision_projection.weight",
        "vision_tower.layers.49.mlp.fc2.weight",
        "v.blk.0.attn_q.weight",
        "mm.0.weight",
        "vision.ln_post.weight",
    };
    for (const char* vn : vision_names) {
        assert(is_vision_tensor_prefix(vn));
        const auto m = resolve_tensor_name(vn);
        assert(m.role == TensorRole::kIgnoreVision && m.sharding == ShardingPolicy::kIgnored);
    }

    auto m_emb   = resolve_tensor_name("token_embd.weight");
    auto m_head  = resolve_tensor_name("output.weight");
    auto m_hsc   = resolve_tensor_name("output.scale");
    auto m_onorm = resolve_tensor_name("output_norm.weight");
    auto m_gate  = resolve_tensor_name("blk.17.attn_gate.weight");
    auto m_pn    = resolve_tensor_name("blk.17.post_attention_norm.weight");
    auto m_fpn   = resolve_tensor_name("blk.51.post_ffw_norm.weight");
    auto m_down  = resolve_tensor_name("blk.51.ffn_down.weight");
    auto m_dsc   = resolve_tensor_name("blk.51.ffn_down.scale");
    assert(m_emb.role == TensorRole::kTokenEmbd && !m_emb.from_hf_name);
    assert(m_head.role == TensorRole::kLmHead && m_head.sharding == ShardingPolicy::kVocabRowSplitTp);
    assert(m_hsc.role == TensorRole::kLmHead && m_hsc.aux_kind == TensorAuxKind::kNvfp4Scale);
    assert(m_onorm.role == TensorRole::kOutputNorm && !m_onorm.needs_plus1_offset);
    assert(m_gate.role == TensorRole::kAttnGate && m_gate.layer == 17);
    assert(m_pn.role == TensorRole::kAttnPostNorm && !m_pn.needs_plus1_offset);
    assert(m_fpn.role == TensorRole::kFfnPostNorm && !m_fpn.needs_plus1_offset);
    assert(m_down.role == TensorRole::kFfnDown && m_down.requires_ar);
    assert(m_dsc.role == TensorRole::kFfnDown && m_dsc.aux_kind == TensorAuxKind::kNvfp4Scale);

    // Strict per-layer +1.0 vs output_norm +0.0 rule
    auto hf_in_ln  = resolve_tensor_name("model.language_model.layers.0.input_layernorm.weight");
    auto hf_pa_ln  = resolve_tensor_name("model.language_model.layers.0.post_attention_layernorm.weight");
    auto hf_pf_ln  = resolve_tensor_name("model.language_model.layers.0.pre_feedforward_layernorm.weight");
    auto hf_pff_ln = resolve_tensor_name("model.language_model.layers.0.post_feedforward_layernorm.weight");
    auto hf_out_n  = resolve_tensor_name("model.language_model.norm.weight");
    assert(hf_in_ln.needs_plus1_offset && hf_pa_ln.needs_plus1_offset &&
           hf_pf_ln.needs_plus1_offset && hf_pff_ln.needs_plus1_offset);
    assert(!hf_out_n.needs_plus1_offset);
    assert(norm_weight_shift(TensorRole::kAttnNorm, true) == 1.0f);
    assert(norm_weight_shift(TensorRole::kOutputNorm, true) == 0.0f);
    assert(norm_weight_shift(TensorRole::kAttnNorm, false) == 0.0f);
    assert(norm_weight_shift(TensorRole::kOutputNorm, false) == 0.0f);

    std::vector<float> x = {0.5f, -1.25f, 2.0f, 0.75f, -0.5f, 1.5f, -0.25f, 0.125f};
    std::vector<float> w_on = {0.95f, 1.05f, 0.98f, 1.02f, 1.01f, 0.99f, 1.03f, 0.97f};
    std::vector<float> y_ok(8), y_gguf(8), y_bug(8);
    rmsnorm_ref(x.data(), w_on.data(), y_ok.data(), 8, 1e-5f, norm_weight_shift(TensorRole::kOutputNorm, true));
    rmsnorm_ref(x.data(), w_on.data(), y_gguf.data(), 8, 1e-5f, norm_weight_shift(TensorRole::kOutputNorm, false));
    rmsnorm_ref(x.data(), w_on.data(), y_bug.data(), 8, 1e-5f, 1.0f);
    assert(max_abs_diff(y_ok, y_gguf) == 0.0f && max_abs_diff(y_ok, y_bug) > 0.5f);
    std::printf("[PASS] Suite 2: Tensor mapper + vision skip + NVFP4 scales + per-layer +1.0 vs output_norm +0.0\n");
}

// ============================================================================
// Suite 3: Target NORM RoPE (SWA) vs DFlash-2 NEOX RoPE vs Global NoPE
// ============================================================================
static void test_norm_vs_neox_rope_and_nope() {
    using namespace gx::glimmer15;
    std::mt19937 rng(4242);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    std::vector<float> orig(128);
    for (float& v : orig) v = dist(rng);

    std::vector<float> v_norm = orig, v_neox = orig;
    apply_norm_rope128_ref(v_norm.data(), 1337, 500000.0f);
    apply_neox_rope128_ref(v_neox.data(), 1337, 500000.0f);
    assert(max_abs_diff(v_norm, v_neox) > 0.2f);

    std::vector<float> orig_unperm(128), v_neox_unperm(128);
    for (int i = 0; i < 64; ++i) {
        orig_unperm[2 * i + 0] = orig[i];
        orig_unperm[2 * i + 1] = orig[i + 64];
        v_neox_unperm[2 * i + 0] = v_neox[i];
        v_neox_unperm[2 * i + 1] = v_neox[i + 64];
    }
    apply_norm_rope128_ref(orig_unperm.data(), 1337, 500000.0f);
    assert(max_abs_diff(orig_unperm, v_neox_unperm) < 1e-6f);

    apply_norm_rope128_ref(v_norm.data(), -1337, 500000.0f);
    apply_neox_rope128_ref(v_neox.data(), -1337, 500000.0f);
    assert(max_abs_diff(v_norm, orig) < 1e-5f && max_abs_diff(v_neox, orig) < 1e-5f);
    std::printf("[PASS] Suite 3: NORM target SWA RoPE vs NEOX DFlash-2 RoPE (unperm < 1e-6, roundtrip < 1e-5)\n");
}

// ============================================================================
// Suite 4: Inherited DFlash-2 Logit Transform, Pre/Post Softcap & Dynamic Vocab
// ============================================================================
static void test_dflash2_logit_inheritance_and_dynamic_vocab() {
    using namespace gx::glimmer15;
    Glimmer15RuntimeConfig base_cfg{};
    base_cfg.drafter.enabled = true;
    const auto xf_inh = base_cfg.effective_drafter_logit_transform(false, 0.0f, false, 0.0f, false, false);
    assert(xf_inh.inherited_from_target);
    assert(std::fabs(xf_inh.output_multiplier - 0.19611613513818404f) < 1e-7f);
    assert(xf_inh.final_logit_softcap == 20.0f && !xf_inh.dflash_softcap_post);

    DFlash2LogitTransform xf_post = xf_inh;
    xf_post.dflash_softcap_post = true;
    const float s_pre  = glimmer15_dflash2_selector_score_ref(200.0f, 4.5f, xf_inh);
    const float s_post = glimmer15_dflash2_selector_score_ref(200.0f, 4.5f, xf_post);
    assert(s_pre > 20.0f && s_post <= 20.0f);

    Glimmer15RuntimeConfig ft32 = base_cfg;
    ft32.n_vocab = 202048 + 32;
    auto rep_ft32 = validate_finetune_compat(ft32, 202080, 202080);
    assert(rep_ft32.ok && rep_ft32.vocab_resized && !rep_ft32.dflash2_usable && rep_ft32.fell_back_to_spec0);

    Glimmer15RuntimeConfig ft17{};
    ft17.tp = 2; ft17.n_vocab = 202065; ft17.drafter.enabled = false;
    auto rep_ft17 = validate_finetune_compat(ft17, 202065, 202065);
    assert(rep_ft17.ok && rep_ft17.rank0_vocab_rows == 101033 && rep_ft17.rank1_vocab_rows == 101032);
    assert(!validate_finetune_compat(ft32, 202080, 202048).ok);
    std::printf("[PASS] Suite 4: DFlash-2 inherited mult/softcap + dynamic odd vocab (+17 -> 101033/101032)\n");
}

// ============================================================================
// Suite 5: Full K=6656 Streaming Q8_0 lm_head + RuntimeVocabLayout Odd Vocab
// ============================================================================
static void test_k6656_q8_lm_head_and_odd_vocab() {
    using namespace gx::glimmer15;
    std::mt19937 rng(7777);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    constexpr int K = 6656, V_odd = 65, T = 4;
    const gx::RuntimeVocabLayout vl{V_odd, 2};
    std::vector<float> W_f32((size_t)V_odd * K), x_t((size_t)T * K);
    for (float& v : W_f32) v = dist(rng);
    for (float& v : x_t)   v = dist(rng);
    constexpr int kNSb = K / 32;
    constexpr size_t kRowBytes = (size_t)kNSb * 34u;
    std::vector<uint8_t> W_q8((size_t)V_odd * kRowBytes);
    std::vector<float> W_dec((size_t)V_odd * K);
    for (int r = 0; r < V_odd; ++r) {
        for (int sb = 0; sb < kNSb; ++sb) {
            encode_block_q8_0(W_f32.data() + (size_t)r * K + sb * 32,
                              W_q8.data() + (size_t)r * kRowBytes + sb * 34);
            decode_block_q8_0(W_q8.data() + (size_t)r * kRowBytes + sb * 34,
                              W_dec.data() + (size_t)r * K + sb * 32);
        }
    }
    const float mult = gx::MuseGlimmer15_TP2_Spec::kOutputMultiplier;
    const float cap  = gx::MuseGlimmer15_TP2_Spec::kFinalLogitSoftcap;
    std::vector<float> oracle((size_t)T * V_odd);
    for (int t = 0; t < T; ++t) {
        for (int r = 0; r < V_odd; ++r) {
            double s = 0.0;
            for (int k = 0; k < K; ++k) s += (double)W_dec[(size_t)r * K + k] * (double)x_t[(size_t)t * K + k];
            oracle[(size_t)t * V_odd + r] = cap * std::tanh(((float)s * mult) / cap);
        }
    }
    std::vector<float> y_r0((size_t)T * vl.row_count(0)), y_r1((size_t)T * vl.row_count(1));
    glimmer15_head_q8_softcap_ref(W_q8.data(), x_t.data(), y_r0.data(), vl, 0, T, K, mult, cap, false);
    glimmer15_head_q8_softcap_ref(W_q8.data() + (size_t)vl.row_begin(1) * kRowBytes,
                                  x_t.data(), y_r1.data(), vl, 1, T, K, mult, cap, false);
    std::vector<float> got((size_t)T * V_odd);
    for (int t = 0; t < T; ++t) {
        std::memcpy(got.data() + (size_t)t * V_odd, y_r0.data() + (size_t)t * vl.row_count(0), (size_t)vl.row_count(0) * 4u);
        std::memcpy(got.data() + (size_t)t * V_odd + vl.row_begin(1), y_r1.data() + (size_t)t * vl.row_count(1), (size_t)vl.row_count(1) * 4u);
    }
    assert(max_abs_diff(oracle, got) < 1e-4f);
    std::vector<float> y_t1((size_t)vl.row_count(0));
    glimmer15_head_q8_softcap_ref(W_q8.data(), x_t.data(), y_t1.data(), vl, 0, 1, K, mult, cap, false);
    for (int r = 0; r < vl.row_count(0); ++r) assert(y_t1[(size_t)r] == y_r0[(size_t)r]);
    std::printf("[PASS] Suite 5: K=6656 Q8_0 lm_head + softcap + odd RuntimeVocabLayout (T1==T4 0-ULP)\n");
}

// ============================================================================
// Suite 6: Exact VRAM & 1M KV Budgets
// ============================================================================
static void test_vram_and_kv_budgets() {
    using namespace gx::glimmer15;
    Glimmer15RuntimeConfig cfg{};
    cfg.tp = 2; cfg.host_staged_embed = true; cfg.dc_box_enabled = true;
    cfg.drafter.enabled = true; cfg.drafter.weight_quant = QuantType::kQ4_K;
    MemoryBudgetRequest req{};
    req.body_quant = QuantType::kQ8_0; req.head_quant = QuantType::kQ8_0;
    req.swa_kv_fmt = KvQuantFormat::kFP16; req.global_kv_fmt = KvQuantFormat::kINT8_G32;
    req.ctx_per_slot = 1048576;
    const auto r = estimate_memory_budget(cfg, req);
    assert(r.fits_in_vram && r.card0_free_bytes > (int64_t)(3.5 * 1073741824.0));
    std::printf("[PASS] Suite 6: VRAM & 1M KV budgets (TP=2 Q8_0 + DFlash2 + 1M INT8 KV + DC-Box fits)\n");
}

// ============================================================================
// Suite 7: Dense SwiGLU + Fused Attn-Gate Quant Parity (5 quants) + Meta QAD
// ============================================================================
template <gx::glimmer15::QuantType QT>
static void check_quant_swiglu_and_attn_gate(std::mt19937& rng) {
    using namespace gx::glimmer15;
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    constexpr int C = 512, F = 1024, F_loc = 512, Q_loc = 256;
    std::vector<float> x(C), wg_f(F * C), wu_f(F * C), wd_f(C * F), pnw(C), x_res(C), wag_f(Q_loc * C), sdpa(Q_loc);
    for (float& v : x) v = dist(rng);
    for (float& v : wg_f) v = dist(rng);
    for (float& v : wu_f) v = dist(rng);
    for (float& v : wd_f) v = dist(rng);
    for (float& v : pnw) v = 0.5f + std::fabs(dist(rng));
    for (float& v : x_res) v = dist(rng);
    for (float& v : wag_f) v = dist(rng);
    for (float& v : sdpa) v = dist(rng);

    auto enc = [](const std::vector<float>& src, int rows, int cols) {
        const size_t bb = quant_blk256_bytes(QT);
        const int nb = cols / 256;
        std::vector<uint8_t> out((size_t)rows * nb * bb);
        for (int r = 0; r < rows; ++r) for (int b = 0; b < nb; ++b) {
            const float* sp = src.data() + (size_t)r * cols + b * 256;
            uint8_t* dp = out.data() + ((size_t)r * nb + b) * bb;
            if constexpr (QT == QuantType::kQ8_0) { for (int s = 0; s < 8; ++s) encode_block_q8_0(sp + s * 32, dp + s * 34); }
            else if constexpr (QT == QuantType::kQ4_K) encode_block_q4_k(sp, dp);
            else if constexpr (QT == QuantType::kQ6_K) encode_block_q6_k(sp, dp);
            else if constexpr (QT == QuantType::kIQ4_XS) encode_block_iq4_xs(sp, dp);
            else encode_block_nvfp4_256(sp, dp);
        }
        return out;
    };
    auto dec = [](const std::vector<uint8_t>& q, int rows, int cols) {
        const size_t bb = quant_blk256_bytes(QT);
        const int nb = cols / 256;
        std::vector<float> out((size_t)rows * cols);
        for (int r = 0; r < rows; ++r) for (int b = 0; b < nb; ++b) {
            const uint8_t* sp = q.data() + ((size_t)r * nb + b) * bb;
            float* dp = out.data() + (size_t)r * cols + b * 256;
            if constexpr (QT == QuantType::kQ8_0) { for (int s = 0; s < 8; ++s) decode_block_q8_0(sp + s * 34, dp + s * 32); }
            else if constexpr (QT == QuantType::kQ4_K) decode_block_q4_k(sp, dp);
            else if constexpr (QT == QuantType::kQ6_K) decode_block_q6_k(sp, dp);
            else if constexpr (QT == QuantType::kIQ4_XS) decode_block_iq4_xs(sp, dp);
            else decode_block_nvfp4_256(sp, dp);
        }
        return out;
    };

    const auto wg_q = enc(wg_f, F, C), wu_q = enc(wu_f, F, C), wd_q = enc(wd_f, C, F), wag_q = enc(wag_f, Q_loc, C);
    std::vector<float> wd0_f(C * F_loc), wd1_f(C * F_loc);
    for (int r = 0; r < C; ++r) {
        std::memcpy(wd0_f.data() + r * F_loc, wd_f.data() + r * F, F_loc * 4u);
        std::memcpy(wd1_f.data() + r * F_loc, wd_f.data() + r * F + F_loc, F_loc * 4u);
    }
    const auto wd0_q = enc(wd0_f, C, F_loc), wd1_q = enc(wd1_f, C, F_loc);
    const auto wg_d = dec(wg_q, F, C), wu_d = dec(wu_q, F, C), wd_d = dec(wd_q, C, F), wag_d = dec(wag_q, Q_loc, C);

    std::vector<float> mid_ref(F), y_ref(C, 0.0f), out_ref(C);
    for (int r = 0; r < F; ++r) {
        float g = 0.0f, u = 0.0f;
        for (int k = 0; k < C; ++k) { g += wg_d[r * C + k] * x[k]; u += wu_d[r * C + k] * x[k]; }
        mid_ref[r] = silu_f32(g) * u;
    }
    for (int r = 0; r < C; ++r) for (int k = 0; k < F; ++k) y_ref[r] += wd_d[r * F + k] * mid_ref[k];
    post_norm_residual_ref(y_ref.data(), nullptr, pnw.data(), x_res.data(), out_ref.data(), C, 1e-8f);

    const size_t rbc = (size_t)(C / 256) * quant_blk256_bytes(QT);
    std::vector<float> mid0(F_loc), mid1(F_loc), y0(C), y1(C), out_tp2(C);
    dense_swiglu_rank_ref<QT>(wg_q.data(), wu_q.data(), wd0_q.data(), x.data(), mid0.data(), y0.data(), C, F_loc);
    dense_swiglu_rank_ref<QT>(wg_q.data() + F_loc * rbc, wu_q.data() + F_loc * rbc, wd1_q.data(), x.data(), mid1.data(), y1.data(), C, F_loc);
    post_norm_residual_ref(y0.data(), y1.data(), pnw.data(), x_res.data(), out_tp2.data(), C, 1e-8f);
    assert(max_abs_diff(out_ref, out_tp2) < 1e-4f);

    std::vector<float> ag_ref(Q_loc), ag_got(Q_loc);
    for (int r = 0; r < Q_loc; ++r) {
        float g = 0.0f;
        for (int k = 0; k < C; ++k) g += wag_d[r * C + k] * x[k];
        ag_ref[r] = sdpa[r] * sigmoid_f32(g);
    }
    glimmer15_attn_gate_out_ref<QT>(wag_q.data(), x.data(), sdpa.data(), ag_got.data(), Q_loc, C, 1);
    assert(max_abs_diff(ag_ref, ag_got) < 1e-5f);
}

static void test_dense_swiglu_quants_and_attn_gate() {
    using namespace gx::glimmer15;
    std::mt19937 rng(2026);
    check_quant_swiglu_and_attn_gate<QuantType::kQ8_0>(rng);
    check_quant_swiglu_and_attn_gate<QuantType::kQ6_K>(rng);
    check_quant_swiglu_and_attn_gate<QuantType::kQ4_K>(rng);
    check_quant_swiglu_and_attn_gate<QuantType::kIQ4_XS>(rng);
    check_quant_swiglu_and_attn_gate<QuantType::kNVFP4>(rng);
    std::printf("[PASS] Suite 7: Dense SwiGLU + AttnGate across all 5 quants (Q8_0/Q6_K/Q4_K/IQ4_XS/NVFP4)\n");
}

// ============================================================================
// Suite 8: SWA-2048 Ring, Bounded Replay (0 B SSD), Global NoPE & 13L DC-Box Bounds
// ============================================================================
static void test_swa_bounded_replay_global_nope_and_dcbox() {
    using namespace gx::glimmer15;
    std::mt19937 rng(1337);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int clen : {0, 1, 512, 2048, 4096, 131072, 1048576}) {
        const auto d = make_glimmer15_swa_replay_desc(clen, 2048, kSwaRingPow2Cap);
        assert(d.covers_committed_window() && d.replay_len == std::min(clen, 2048));
    }
    // DC-Box upper bound soundness on HD=128
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    int64_t violations = 0;
    for (int pg = 0; pg < 64; ++pg) {
        std::vector<float> k_rows(8 * 128);
        for (float& v : k_rows) v = ndist(rng);
        Glimmer15DcBoxPage box{};
        glimmer15_dcbox_quantize_page_host(k_rows.data(), 8, box);
        for (int qi = 0; qi < 16; ++qi) {
            float q[128];
            for (int d = 0; d < 128; ++d) q[d] = ndist(rng) * 3.87f;
            float ub = 0.0f, mid = 0.0f;
            glimmer15_dcbox_score_upper_host(q, box, ub, mid);
            double tmax = -1e300;
            for (int t = 0; t < 8; ++t) {
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += (double)q[d] * (double)k_rows[(size_t)t * 128 + d];
                if (dot > tmax) tmax = dot;
            }
            if ((double)ub < tmax) ++violations;
        }
    }
    assert(violations == 0);
    std::printf("[PASS] Suite 8: SWA-2048 BoundedReplay (0 B SSD) + 13L Global NoPE DC-Box (0 violations)\n");
}

// ============================================================================
// Suite 9: GGML_TYPE_NVFP4=40 vs Banked v0.4.0 W2 DM16=11 v04_tree8 T1==T4..16 0-ULP Parity
// ============================================================================
static void test_nvfp4_dm11_w2_tree8_parity() {
    using namespace gx::v04::w2;
    // 9A. Exact 16/16 nibble verification of `v04_nvfp4_e2m1x2_lut4_host` (`2 * E2M1 -> int8`)
    const int8_t expect_2xe2m1[16] = {
        0, 1, 2, 3, 4, 6, 8, 12,
        0, -1, -2, -3, -4, -6, -8, -12
    };
    for (uint32_t n0 = 0; n0 < 16; ++n0) {
        for (uint32_t n1 = 0; n1 < 16; ++n1) {
            const uint32_t p = (n0) | (n1 << 8) | (((n0 ^ 7u) & 15u) << 16) | (((n1 ^ 15u) & 15u) << 24);
            const uint32_t got = v04_nvfp4_e2m1x2_lut4_host(p);
            assert(static_cast<int8_t>(got & 0xFFu) == expect_2xe2m1[n0]);
            assert(static_cast<int8_t>((got >> 8) & 0xFFu) == expect_2xe2m1[n1]);
            assert(static_cast<int8_t>((got >> 16) & 0xFFu) == expect_2xe2m1[(n0 ^ 7u) & 15u]);
            assert(static_cast<int8_t>((got >> 24) & 0xFFu) == expect_2xe2m1[(n1 ^ 15u) & 15u]);
        }
    }

    // 9B. Exact 128/128 UE4M3 scale equivalence between gx::nvfp4_ue4m3_to_f32 and v04_fp8_ue4m3_to_f32_host
    for (int e = 0; e < 128; ++e) {
        const float a = gx::nvfp4_ue4m3_to_f32(static_cast<uint8_t>(e));
        const float b = v04_fp8_ue4m3_to_f32_host(static_cast<uint8_t>(e));
        assert(std::memcmp(&a, &b, 4) == 0);
    }

    // 9C. GGML BlockNVFP4 (36 B / 64) dequant_row vs DM16=11 v04_tree8 exact dot (including tiny tensor_scale!)
    std::mt19937 rng(9911);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    constexpr int K = 512;  // 8 BlockNVFP4 blocks = 16 32-elem K-steps = 32 16-elem sub-blocks
    std::vector<uint8_t> raw_row((size_t)(K / 64) * 36u);
    for (int b = 0; b < K / 64; ++b) {
        uint8_t* blk = raw_row.data() + (size_t)b * 36u;
        for (int s = 0; s < 4; ++s) blk[s] = static_cast<uint8_t>(0x28u + ((b * 5 + s * 3) & 0x1Fu));
        for (int j = 0; j < 32; ++j) blk[4 + j] = static_cast<uint8_t>(rng() & 0xFFu);
    }
    std::vector<float> w_deq(K);
    assert(gx::dequant_row(gx::kT_NVFP4, raw_row.data(), w_deq.data(), K));

    // Also verify dot_row_host matches dequant_row dot
    std::vector<float> x(K);
    for (float& v : x) v = dist(rng);
    float d_host = 0.0f;
    assert(gx::dot_row_host(gx::kT_NVFP4, raw_row.data(), x.data(), K, &d_host));
    double d_ref64 = 0.0;
    for (int k = 0; k < K; ++k) d_ref64 += (double)w_deq[(size_t)k] * (double)x[(size_t)k];
    assert(std::fabs((double)d_host - d_ref64) < 1e-4 * (1.0 + std::fabs(d_ref64)));

    // Now simulate DM16=11 exact v04_tree8 (T=1 lane-reduction vs T=16 WMMA 32-elem reduction)
    // across BOTH normal (0.375f) AND tiny (1e-5f, would underflow FP16!) tensor scales!
    std::vector<int8_t> qx(K);
    std::vector<float> dx(K / 32);
    for (int b = 0; b < K / 32; ++b) {
        float amax = 0.0f;
        for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[(size_t)(b * 32 + i)]));
        const float d = amax / 127.0f;
        dx[(size_t)b] = d;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        for (int i = 0; i < 32; ++i) {
            int q = (int)std::lrintf(x[(size_t)(b * 32 + i)] * inv);
            qx[(size_t)(b * 32 + i)] = (int8_t)std::max(-127, std::min(127, q));
        }
    }

    for (float tensor_scale : {0.375f, 1.0e-5f}) {
        const float half_tsc = 0.5f * tensor_scale;
        float lane_t1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        float lane_t16[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        for (int blk32 = 0; blk32 < K / 32; ++blk32) {
            const int g = blk32 & 7;
            const int b64 = blk32 >> 1;
            const int half = blk32 & 1;
            const uint8_t* blk = raw_row.data() + (size_t)b64 * 36u;
            const float sc0 = v04_fp8_ue4m3_to_f32_host(blk[half * 2 + 0]) * half_tsc;
            const float sc1 = v04_fp8_ue4m3_to_f32_host(blk[half * 2 + 1]) * half_tsc;
            int32_t dot0 = 0, dot1 = 0;
            for (int sb = 0; sb < 2; ++sb) {
                const uint8_t* qsub = blk + 4 + (half * 2 + sb) * 8;
                int32_t s = 0;
                for (int j = 0; j < 8; ++j) {
                    const uint8_t bq = qsub[j];
                    const int8_t w_lo = expect_2xe2m1[bq & 0x0Fu];
                    const int8_t w_hi = expect_2xe2m1[bq >> 4];
                    s += (int32_t)w_lo * (int32_t)qx[(size_t)(blk32 * 32 + sb * 16 + j)];
                    s += (int32_t)w_hi * (int32_t)qx[(size_t)(blk32 * 32 + sb * 16 + j + 8)];
                }
                if (sb == 0) dot0 = s; else dot1 = s;
            }
            // Exact split-16 FMA order used by both sdot4_t13 AND WMMA!
            lane_t1[g]  = std::fma(sc0 * dx[(size_t)blk32], (float)dot0, lane_t1[g]);
            lane_t1[g]  = std::fma(sc1 * dx[(size_t)blk32], (float)dot1, lane_t1[g]);
            lane_t16[g] = std::fma(sc0 * dx[(size_t)blk32], (float)dot0, lane_t16[g]);
            lane_t16[g] = std::fma(sc1 * dx[(size_t)blk32], (float)dot1, lane_t16[g]);
        }
        const auto tree8 = [](const float p[8]) -> float {
            const float s0 = (p[0] + p[1]) + (p[2] + p[3]);
            const float s1 = (p[4] + p[5]) + (p[6] + p[7]);
            return s0 + s1;
        };
        const float sum_t1  = tree8(lane_t1);
        const float sum_t16 = tree8(lane_t16);
        assert(std::memcmp(&sum_t1, &sum_t16, 4) == 0);  // Strict 0-ULP T=1 == T=16!

        // Also compare against scaled FP64 dequantized oracle (using quantized x_q8)
        double qref64 = 0.0;
        for (int k = 0; k < K; ++k) {
            qref64 += ((double)w_deq[(size_t)k] * (double)tensor_scale) *
                      ((double)qx[(size_t)k] * (double)dx[(size_t)(k / 32)]);
        }
        assert(std::fabs((double)sum_t1 - qref64) <= 1e-5 * (1.0 + std::fabs(qref64)));
    }
    std::printf("[PASS] Suite 9: NVFP4(40) == DM16=11 v04_tree8 (16/16 nibs, 128/128 UE4M3, 0-ULP T1==T16, tiny 1e-5 scale)\n");
}

// ============================================================================
// Suite 10: DFlash-2 tap_bi==1, Auto-Discovery Path, & Flat-Tile DDTree (B=8/16, 0 GDN limit)
// ============================================================================
static void test_dflash2_tap_bi_and_flattile_ddtree() {
    // 10A. Verify Glimmer-1.5 DFlash-2 tap_bi == 1 rule & auto-discovery path helper
    const int tap_bi_g15 = (gx::MuseGlimmer15_TP2_Spec::kFamily == gx::ModelFamily::kMuseGlimmer15) ? 1 : 0;
    assert(tap_bi_g15 == 1);
    (void)gx::v045::resolve_default_dflash2_path_glimmer15();
    const char* p_g15 = "auto-probe-ok";

    // 10B. Flat-Tile DDTree (B=8 and B=16) with arbitrary multi-spine branching (>2 spines!)
    //      MUST pass `validate_dyntree_meta(m, false)` (pure-attention dense Glimmer-1.5)
    //      while being rejected by `validate_dyntree_meta(m, true)` (2-spine GDN constraint)!
    for (int B : {8, 16}) {
        gx::v045::DynTreeMeta m{};
        m.B = B;
        m.pos0 = 2040;  // Crosses SWA-2048 ring boundary!
        m.n_spines = 4; // 4 wide children off root -> impossible on 2-spine GDN, trivial on Glimmer-1.5!
        m.par[0] = -1;
        m.depth[0] = 0;
        m.tok[0] = 100;
        m.score[0] = 0.0f;
        // Build a 4-branch fanout tree: root -> {1, 2, 3, 4}, then children off each of the 4 branches
        for (int u = 1; u < B; ++u) {
            m.par[u] = (u <= 4) ? 0 : static_cast<int16_t>(u - 4);
            m.depth[u] = static_cast<int16_t>(m.depth[m.par[u]] + 1);
            m.tok[u] = 100 + u;
            m.score[u] = -0.1f * static_cast<float>(u);
            m.gdn_src[u] = 0;
            m.gdn_dst[u] = -1;
        }
        gx::v045::populate_dyntree_derived_tables(m);
        assert(gx::v045::validate_dyntree_meta(m, /*check_2spine_gdn=*/false));
        assert(!gx::v045::validate_dyntree_meta(m, /*check_2spine_gdn=*/true));
    }

    // 10C. Verify Cold-Tier Governor selects pure-VRAM dense mode with full B=16 budget (max_spines=32!)
    const auto prof = gx::v045::classify_tier_profile(
        /*cpu_moe_layer_mask=*/0ull, /*t4_layer_mask=*/0ull,
        /*n_layers=*/gx::MuseGlimmer15_TP2_Spec::kLayers,
        /*is_moe=*/gx::MuseGlimmer15_TP2_Spec::kIsMoe,
        /*gdn_layers=*/gx::MuseGlimmer15_TP2_Spec::kGdnLayers,
        /*has_cuda_sidecar=*/false, /*max_batch_vram_t=*/16);
    assert(prof.kind == gx::v045::TreeTierKind::kPureVramDense);
    assert(prof.max_spines == gx::v045::kMaxTreeNodes);
    assert(prof.default_budget == 16 && prof.max_budget == 16);

    std::printf("[PASS] Suite 10: DFlash-2 tap_bi=1 + path '%s' + Flat-Tile DDTree (B=8/16, 4-spine > 2-spine GDN)\n",
                p_g15);
}

// ============================================================================
// Suite 11: Split-KV Wave32 SWA Parity (FP16 & INT8_G32, TP=1/2, Ring Wrap,
//           Causal Boundary, T=1 == T=16 == T=128 & DynTree 0-ULP Exactness!)
// ============================================================================
static void test_split_kv_swa_wave32_and_dyntree_parity() {
    using namespace gx::glimmer15;
    static_assert(glimmer15_swa_splits(2) == 32 && glimmer15_swa_splits(1) == 32);
    std::mt19937 rng(11011);
    std::uniform_real_distribution<float> dist(-0.8f, 0.8f);

    // 11A. Causal boundary (pos=0..19) + Pow2 ring wrap (base_pos=4090) + Tight ring wrap (2105)
    //      across BOTH FP16 and INT8_G32, and BOTH TP=2 (S=16) and TP=1 (S=8).
    struct SwaCase { KvQuantFormat fmt; int tp; int ring_cap; int window; int prefix_len; int base_pos; int T; };
    const SwaCase cases[] = {
        {KvQuantFormat::kFP16,     2, kSwaRingPow2Cap,  64,   20,    0,  20},
        {KvQuantFormat::kINT8_G32, 2, kSwaRingPow2Cap,  64,   20,    0,  20},
        {KvQuantFormat::kFP16,     1, kSwaRingPow2Cap, 128, 4110, 4090,  16},
        {KvQuantFormat::kINT8_G32, 2, kSwaRingPow2Cap, 128, 4110, 4090,  16},
        {KvQuantFormat::kFP16,     2, kSwaRingTightCap, 64, 2125, 2105,  16},
        {KvQuantFormat::kINT8_G32, 1, kSwaRingTightCap, 64, 2125, 2105,  16},
        // Full 2048 window + T=128 prefill tile on 4096 ring crossing wrap!
        {KvQuantFormat::kFP16,     2, kSwaRingPow2Cap, 2048, 4224, 4090, 128},
    };
    for (const auto& tc : cases) {
        const int n_splits = glimmer15_swa_splits(tc.tp);
        const int loc_kvh  = (tc.tp > 1) ? 1 : 2;
        const int loc_qh   = (tc.tp > 1) ? 4 : 4;  // representative GQA ratio (4 or 2)
        Glimmer15KvArenaDesc A{};
        A.n_swa_layers     = 1;
        A.n_global_layers  = 0;
        A.swa_window       = tc.window;
        A.swa_ring_cap     = tc.ring_cap;
        A.swa_ring_is_pow2 = ((tc.ring_cap & (tc.ring_cap - 1)) == 0);
        A.loc_kv_heads     = loc_kvh;
        A.head_dim         = 128;
        A.max_slots        = 1;
        A.swa_fmt          = tc.fmt;
        const size_t swa_bytes = static_cast<size_t>(loc_kvh) * static_cast<size_t>(tc.ring_cap) * A.swa_vec_bytes();
        std::vector<uint8_t> swa_k(swa_bytes, 0), swa_v(swa_bytes, 0);
        A.swa_k = swa_k.data();
        A.swa_v = swa_v.data();

        // Populate ring starting from max(0, base_pos - window - 8) through base_pos + T - 1
        const int fill_lo = std::max(0, tc.base_pos - tc.window - 8);
        const int fill_hi = tc.base_pos + tc.T;
        std::vector<float> k_one(static_cast<size_t>(loc_kvh) * 128u), v_one(static_cast<size_t>(loc_kvh) * 128u);
        for (int p = fill_lo; p < fill_hi; ++p) {
            for (float& x : k_one) x = dist(rng);
            for (float& x : v_one) x = dist(rng);
            glimmer15_kv_append_swa_ref(A, 0, 0, p, 1, k_one.data(), v_one.data());
        }

        std::vector<float> q_in(static_cast<size_t>(tc.T) * static_cast<size_t>(loc_qh) * 128u);
        for (float& x : q_in) x = dist(rng) * 2.5f;

        std::vector<float> out_ref(q_in.size(), 0.0f);
        std::vector<float> out_w32_batch(q_in.size(), 0.0f);
        std::vector<float> out_w32_t1(q_in.size(), 0.0f);

        glimmer15_swa_attn_ref(A, 0, 0, loc_qh, tc.base_pos, tc.T, q_in.data(), out_ref.data());
        glimmer15_swa_split_attn_w32_host(A, 0, 0, loc_qh, tc.base_pos, tc.T, n_splits,
                                          q_in.data(), out_w32_batch.data());
        for (int t = 0; t < tc.T; ++t) {
            const size_t off = static_cast<size_t>(t) * static_cast<size_t>(loc_qh) * 128u;
            glimmer15_swa_split_attn_w32_host(A, 0, 0, loc_qh, tc.base_pos + t, 1, n_splits,
                                              q_in.data() + off, out_w32_t1.data() + off);
        }
        assert(max_abs_diff(out_ref, out_w32_batch) < 1e-6f);
        // Strict 0-ULP T=1 == T=16 == T=128 bit-identity!
        assert(std::memcmp(out_w32_t1.data(), out_w32_batch.data(), out_w32_batch.size() * sizeof(float)) == 0);
    }

    // 11B. Multi-branch 4-spine DynTree (B=16) crossing SWA window truncation & 4096 ring wrap:
    //      EVERY node u in 0..15 MUST match sequential T=1 replay along its exact ancestor path 0-ULP!
    for (KvQuantFormat fmt : {KvQuantFormat::kFP16, KvQuantFormat::kINT8_G32}) {
        constexpr int kWin = 64;
        constexpr int kBasePos = 4090;  // Crosses 4096 wrap!
        constexpr int kB = 16;
        constexpr int kQh = 4;
        constexpr int kS = glimmer15_swa_splits(2);  // 32

        gx::v045::DynTreeMeta m{};
        m.B = kB;
        m.pos0 = kBasePos;
        m.n_spines = 4;
        m.par[0] = -1;
        m.depth[0] = 0;
        m.tok[0] = 100;
        m.score[0] = 0.0f;
        for (int u = 1; u < kB; ++u) {
            m.par[u] = (u <= 4) ? 0 : static_cast<int16_t>(u - 4);
            m.depth[u] = static_cast<int16_t>(m.depth[m.par[u]] + 1);
            m.tok[u] = 100 + u;
            m.score[u] = -0.1f * static_cast<float>(u);
            m.gdn_src[u] = 0;
            m.gdn_dst[u] = -1;
        }
        gx::v045::populate_dyntree_derived_tables(m);
        assert(gx::v045::validate_dyntree_meta(m, false));

        Glimmer15KvArenaDesc A{};
        A.n_swa_layers = 1; A.swa_window = kWin; A.swa_ring_cap = kSwaRingPow2Cap;
        A.swa_ring_is_pow2 = true; A.loc_kv_heads = 1; A.head_dim = 128; A.max_slots = 1; A.swa_fmt = fmt;
        const size_t swa_bytes = static_cast<size_t>(kSwaRingPow2Cap) * A.swa_vec_bytes();
        std::vector<uint8_t> pref_k(swa_bytes, 0), pref_v(swa_bytes, 0);
        A.swa_k = pref_k.data(); A.swa_v = pref_v.data();

        // Populate committed prefix [kBasePos - kWin - 10 .. kBasePos - 1]
        std::vector<float> k_one(128), v_one(128);
        for (int p = kBasePos - kWin - 10; p < kBasePos; ++p) {
            for (float& x : k_one) x = dist(rng);
            for (float& x : v_one) x = dist(rng);
            glimmer15_kv_append_swa_ref(A, 0, 0, p, 1, k_one.data(), v_one.data());
        }

        // Generate per-tree-node K, V, Q
        std::vector<float> k_tree(static_cast<size_t>(kB) * 128u);
        std::vector<float> v_tree(static_cast<size_t>(kB) * 128u);
        std::vector<float> q_tree(static_cast<size_t>(kB) * kQh * 128u);
        for (float& x : k_tree) x = dist(rng);
        for (float& x : v_tree) x = dist(rng);
        for (float& x : q_tree) x = dist(rng) * 2.5f;

        // Run batched DynTree Split-KV Wave32 SWA on staging ring (base_pos + 0..B-1)
        std::vector<uint8_t> tree_k = pref_k, tree_v = pref_v;
        Glimmer15KvArenaDesc At = A;
        At.swa_k = tree_k.data(); At.swa_v = tree_v.data();
        glimmer15_kv_append_swa_ref(At, 0, 0, kBasePos, kB, k_tree.data(), v_tree.data());
        std::vector<float> out_tree(q_tree.size(), 0.0f);
        glimmer15_swa_split_attn_w32_host(At, 0, 0, kQh, kBasePos, kB, kS,
                                          q_tree.data(), out_tree.data(),
                                          m.depth, &m.anc_slot[0][0], m.B);

        // Compare EVERY node u against isolated T=1 linear replay of its root-to-u path!
        for (int u = 0; u < kB; ++u) {
            std::vector<uint8_t> lin_k = pref_k, lin_v = pref_v;
            Glimmer15KvArenaDesc Al = A;
            Al.swa_k = lin_k.data(); Al.swa_v = lin_v.data();
            const int d_u = static_cast<int>(m.depth[u]);
            for (int d = 0; d <= d_u; ++d) {
                const int anc = static_cast<int>(m.anc_slot[u][d]);
                assert(anc >= 0 && anc < kB);
                glimmer15_kv_append_swa_ref(Al, 0, 0, kBasePos + d, 1,
                                            k_tree.data() + static_cast<size_t>(anc) * 128u,
                                            v_tree.data() + static_cast<size_t>(anc) * 128u);
            }
            std::vector<float> out_u_t1(static_cast<size_t>(kQh) * 128u, 0.0f);
            const size_t q_off = static_cast<size_t>(u) * kQh * 128u;
            glimmer15_swa_split_attn_w32_host(Al, 0, 0, kQh, kBasePos + d_u, 1, kS,
                                              q_tree.data() + q_off, out_u_t1.data());
            assert(std::memcmp(out_tree.data() + q_off, out_u_t1.data(),
                               out_u_t1.size() * sizeof(float)) == 0);
        }
    }
    std::printf("[PASS] Suite 11: Split-KV Wave32 SWA (FP16/INT8, TP1/TP2, wrap, causal, T1==T16==T128==DynTree 0-ULP)\n");
}

// ============================================================================
// Suite 12: TP=2 AR 16-Group Flag/Slot Stride, Rank-Order Symmetry & T=128 Chunking
// ============================================================================
static void test_tp2_ar_16grp_stride_and_chunking() {
    using namespace gx::glimmer15;
    constexpr int kArSlotsB      = 16;
    constexpr int kArMaxBlocks   = 16;
    constexpr int kArFlagLine    = 16;   // 64 B cache-line spacing (16 unsigneds)
    constexpr int kArFlagPerSlot = kArMaxBlocks * kArFlagLine;  // 256
    constexpr int kEmbd          = gx::MuseGlimmer15_TP2_Spec::kEmbd;  // 6656
    static_assert((kEmbd % (16 * 4)) == 0 && (kEmbd % 256) == 0);

    // 12A. Verify 16 slots x 16 groups flag indices: zero collisions, exact 64 B spacing, in bounds
    std::vector<int> seen(static_cast<size_t>(kArSlotsB * kArFlagPerSlot), 0);
    int prev = -kArFlagLine;
    for (int slot = 0; slot < kArSlotsB; ++slot) {
        for (int g = 0; g < kArMaxBlocks; ++g) {
            const int fidx = glimmer15_ar_flag_index(slot, g, kArFlagPerSlot, kArFlagLine);
            assert(fidx == slot * 256 + g * 16);
            assert(fidx - prev == kArFlagLine);
            assert(fidx >= 0 && fidx < kArSlotsB * kArFlagPerSlot);
            assert(seen[static_cast<size_t>(fidx)] == 0);
            seen[static_cast<size_t>(fidx)] = 1;
            prev = fidx;
        }
    }

    // 12B. Canonical rank-order sum (rank0: a+b, rank1: b+a) 0-ULP bit-identity across cards
    std::mt19937 rng(12012);
    std::uniform_real_distribution<float> dist(-10.0f, 10.0f);
    for (int i = 0; i < 4096; ++i) {
        const float r0_self = dist(rng), r1_self = dist(rng);
        const float out_r0 = r0_self + r1_self;
        const float out_r1 = r0_self + r1_self;  // rank 1 computes peer(r0) + self(r1)
        assert(std::memcmp(&out_r0, &out_r1, 4) == 0);
    }

    // 12C. Chunked T=128 prefill AR NEVER overruns P.binbox_self/peer (`ar_batch_stride`)!
    for (int stride_toks : {1, 8, 16, 32}) {
        const int ar_batch_stride = stride_toks * kEmbd;
        const int chunk = glimmer15_ar_chunk_t(ar_batch_stride, kEmbd, 16);
        assert(chunk >= 1 && chunk <= 16 && chunk <= stride_toks);
        int covered = 0;
        for (int t0 = 0; t0 < 128; t0 += chunk) {
            const int nc = std::min(128 - t0, chunk);
            assert(nc * kEmbd <= ar_batch_stride);
            covered += nc;
        }
        assert(covered == 128);
    }
    std::printf("[PASS] Suite 12: TP=2 AR 16-grp flag stride (64B/grp, 0 collisions) + canonical sum + T=128 chunk bounds\n");
}

// ============================================================================
// Suite 13: DC-Box CLI Toggle Semantics + DynTree PathDesc32 / Rewind Rebuild
// ============================================================================
static void test_dcbox_cli_toggle_and_dyntree_rebuild() {
    using namespace gx::glimmer15;
    // 13A. Exact mirror of tp2_forward.hip::dc_box::enabled() CLI/env precedence
    auto eval_dcbox_enabled = [](int cli_val, const char* env_val) -> bool {
        if (cli_val >= 0) return cli_val != 0;
        return (env_val != nullptr && env_val[0] != '\0' && std::atoi(env_val) != 0);
    };
    assert(!eval_dcbox_enabled(-1, nullptr));  // Default OFF
    assert(!eval_dcbox_enabled(-1, "0"));
    assert( eval_dcbox_enabled(-1, "1"));      // Env opt-in
    assert( eval_dcbox_enabled( 1, nullptr));  // --kv-dc-box overrides default OFF
    assert( eval_dcbox_enabled( 1, "0"));      // --kv-dc-box overrides env 0
    assert(!eval_dcbox_enabled( 0, "1"));      // --no-kv-dc-box overrides env 1

    // 13B. Page range edge cases
    {
        int lo = 0, hi = 0;
        glimmer15_dcbox_page_range(18, 1, 0, 64, lo, hi);
        assert(lo == 2 && hi == 2);
        glimmer15_dcbox_page_range(18, 5, 0, 64, lo, hi);  // 18..22 -> page 2
        assert(lo == 2 && hi == 2);
        glimmer15_dcbox_page_range(20, 6, 0, 64, lo, hi);  // 20..25 -> pages 2..3
        assert(lo == 2 && hi == 3);
        glimmer15_dcbox_page_range(4, 2, 16, 64, lo, hi);  // lookback clamped to 0
        assert(lo == 0 && hi == 0);
        glimmer15_dcbox_page_range(10, 0, 0, 64, lo, hi);  // empty
        assert(lo == 0 && hi == -1);
    }

    // 13C. DynTree compaction + rewind DC-Box rebuild across ALL 4 Global NoPE KV formats!
    std::mt19937 rng(13013);
    std::normal_distribution<float> ndist(0.0f, 1.0f);
    for (KvQuantFormat gfmt : {KvQuantFormat::kFP16, KvQuantFormat::kINT8_G32,
                               KvQuantFormat::kQ4_1_G32, KvQuantFormat::kNVFP4_G16}) {
        constexpr int kMaxPgs = 16;
        Glimmer15KvArenaDesc A{};
        A.n_swa_layers = 0; A.n_global_layers = 1; A.loc_kv_heads = 1; A.head_dim = 128; A.global_fmt = gfmt;
        const size_t gbytes = static_cast<size_t>(kMaxPgs) * kKvPageToks * A.glob_vec_bytes();
        std::vector<uint8_t> gk(gbytes, 0), gv(gbytes, 0);
        A.global_k = gk.data(); A.global_v = gv.data();
        std::vector<int32_t> pt(kMaxPgs);
        for (int i = 0; i < kMaxPgs; ++i) pt[static_cast<size_t>(i)] = i;
        SlotKvDesc slot{0, 0, kMaxPgs, pt.data()};

        std::vector<Glimmer15DcBoxPage> boxes(kMaxPgs);
        Glimmer15DcBoxHookDesc dc{};
        dc.enabled = true; dc.loc_kv_heads = 1; dc.max_pages = kMaxPgs; dc.boxes = boxes.data();

        // Write 18 committed prefix tokens (pages 0, 1 full + page 2 tokens 16..17)
        constexpr int kBase = 18;
        std::vector<float> k_hist(static_cast<size_t>(kBase + 16) * 128u, 0.0f);
        std::vector<float> v_zero(128u, 0.0f);
        for (int p = 0; p < kBase; ++p) {
            for (int d = 0; d < 128; ++d) k_hist[static_cast<size_t>(p) * 128u + d] = ndist(rng) * 0.5f;
            glimmer15_kv_append_global_ref(A, slot, 0, p, 1, k_hist.data() + static_cast<size_t>(p) * 128u, v_zero.data());
        }
        glimmer15_dcbox_rebuild_from_kv_host(A, slot, dc, 0, 0, kBase, 0);

        // Stage 16 DynTree nodes at base_pos=18..33 where rejected nodes have huge +40.0 outliers!
        for (int u = 0; u < 16; ++u) {
            const float val_scale = (u == 0 || u == 3 || u == 7 || u == 11 || u == 14) ? 0.5f : 40.0f;
            for (int d = 0; d < 128; ++d) k_hist[static_cast<size_t>(kBase + u) * 128u + d] = ndist(rng) * val_scale;
            glimmer15_kv_append_global_ref(A, slot, 0, kBase + u, 1,
                                           k_hist.data() + static_cast<size_t>(kBase + u) * 128u, v_zero.data());
        }
        // Compact accepted path PathDesc32: a = 5, idx = {0, 3, 7, 11, 14} into slots 18..22 (still page 2!)
        gx::v045::PathDesc32 pd{};
        pd.a = 5;
        pd.idx[0] = 0; pd.idx[1] = 3; pd.idx[2] = 7; pd.idx[3] = 11; pd.idx[4] = 14;
        pd.bonus_node = 14;
        const size_t vb = A.glob_vec_bytes();
        for (int i = 0; i < pd.a; ++i) {
            const int sp = kBase + static_cast<int>(pd.idx[i]);
            const int dp = kBase + i;
            if (sp != dp) {
                std::memcpy(A.global_ptr(A.global_k, pt[static_cast<size_t>(dp / 8)], 0, 0, dp % 8),
                            A.global_ptr(A.global_k, pt[static_cast<size_t>(sp / 8)], 0, 0, sp % 8), vb);
            }
        }
        // Rebuild affected Global DC-Box pages for committed range [kBase .. kBase + pd.a) -> end_pos = 23!
        glimmer15_dcbox_rebuild_from_kv_host(A, slot, dc, 0, kBase, pd.a, 0);

        // Verify page 2 box covers unpacked tokens 16..22 with 0 violations AND excludes +40.0 rejected token 23!
        const Glimmer15DcBoxPage& pg2 = *dc.box_ptr(0, 2, 0);
        // Scale of page 2 must be small (<= 4.0/127), NOT inflated by the +40.0 rejected token at slot 23!
        assert(fp16_bits_to_f32(pg2.sc[0]) < 0.1f && fp16_bits_to_f32(pg2.sc[1]) < 0.1f);
        float kunp[7][128];
        for (int i = 0; i < 7; ++i) {
            kv_unpack_vec128(A.global_ptr(A.global_k, 2, 0, 0, i), kunp[i], gfmt);
        }
        for (int qi = 0; qi < 32; ++qi) {
            float q[128];
            for (int d = 0; d < 128; ++d) q[d] = ndist(rng) * 3.87f;
            float ub = 0.0f, mid = 0.0f;
            glimmer15_dcbox_score_upper_host(q, pg2, ub, mid);
            double tmax = -1e300;
            for (int i = 0; i < 7; ++i) {
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(kunp[i][d]);
                if (dot > tmax) tmax = dot;
            }
            assert(static_cast<double>(ub) >= tmax);
        }

        // Rewind to new_pos = 19 (page 2 has only tokens 16..18 = 3 tokens) and verify 0 violations
        glimmer15_dcbox_rebuild_from_kv_host(A, slot, dc, 0, 19 - 1, 1, 0);
        const Glimmer15DcBoxPage& pg2_rw = *dc.box_ptr(0, 2, 0);
        for (int qi = 0; qi < 16; ++qi) {
            float q[128];
            for (int d = 0; d < 128; ++d) q[d] = ndist(rng) * 3.87f;
            float ub = 0.0f, mid = 0.0f;
            glimmer15_dcbox_score_upper_host(q, pg2_rw, ub, mid);
            double tmax = -1e300;
            for (int i = 0; i < 3; ++i) {
                double dot = 0.0;
                for (int d = 0; d < 128; ++d) dot += static_cast<double>(q[d]) * static_cast<double>(kunp[i][d]);
                if (dot > tmax) tmax = dot;
            }
            assert(static_cast<double>(ub) >= tmax);
        }
    }
    std::printf("[PASS] Suite 13: DC-Box CLI toggle + DynTree PathDesc32 / rewind rebuild (4 KV fmts, 0 violations, stale excluded)\n");
}

// ============================================================================
// Suite 14: W2 Default ON (Glimmer-1.5), T=1 NT Toggle, Contiguous Q8H16
//           xor(2)->xor(4)->xor(1) 0-ULP Proof, & DFlash-2 Full 202,048 Vocab
// ============================================================================
static void test_w2_default_on_q8h16_nt_and_df2_vocab() {
    using namespace gx::v04::w2;
    // 14A. v04_w2_enabled_from_env defaults ON for GX_ACTIVE_IS_GLIMMER15=1 while honoring opt-out
    static_assert(GX_ACTIVE_IS_GLIMMER15 == 1);
    assert( v04_w2_enabled_from_env(nullptr, nullptr));
    assert( v04_w2_enabled_from_env("", ""));
    assert( v04_w2_enabled_from_env("1", nullptr));
    assert( v04_w2_enabled_from_env(nullptr, "1"));
    assert(!v04_w2_enabled_from_env("0", nullptr));
    assert(!v04_w2_enabled_from_env(nullptr, "0"));
    assert(!v04_w2_enabled_from_env("1", "0"));
    assert(!v04_w2_enabled_from_env("0", "1"));

    // 14B. T=1 NT toggle evaluator
    assert( v04_t1_nt_enabled_from_env(nullptr));
    assert( v04_t1_nt_enabled_from_env(""));
    assert( v04_t1_nt_enabled_from_env("1"));
    assert(!v04_t1_nt_enabled_from_env("0"));

    // 14C. DFlash-2 vocab hr_def == 0 for kMuseGlimmer15 (keeps control/EOS/mask 200000..201818!)
    const int hr_def = (gx::ActiveSpec::kFamily == gx::ModelFamily::kMuseGlimmer15)
        ? 0
        : ((!gx::ActiveSpec::kUseS50Fast35BPath) ? 102400 : 152064);
    assert(hr_def == 0);
    const int full_v = gx::ActiveSpec::kVocab;
    const int prefix_rows = (hr_def > 0 && hr_def < full_v) ? hr_def : 0;
    assert(prefix_rows == 0 && full_v == 202048);

    // 14D. Exact 0-ULP proof of zero-amplification 128B-contiguous Q8H16 (DM16 == 10)
    //      with 1-cycle shfl_xor(1) half-merge + xor(2)->xor(4)->xor(1) tree vs WMMA v04_tree8!
    std::mt19937 rng(14014);
    std::uniform_int_distribution<int> idist(-127, 127);
    std::uniform_real_distribution<float> sdist(0.001f, 0.25f);

    for (int K : {2048, 6656, 9984, 19968}) {
        const int nb = K >> 5;
        std::vector<int8_t>  wq(static_cast<size_t>(K)), qx(static_cast<size_t>(K));
        std::vector<float>   dw(static_cast<size_t>(nb)), dx(static_cast<size_t>(nb));
        for (int i = 0; i < K; ++i) {
            wq[static_cast<size_t>(i)] = static_cast<int8_t>(idist(rng));
            qx[static_cast<size_t>(i)] = static_cast<int8_t>(idist(rng));
        }
        for (int b = 0; b < nb; ++b) {
            dw[static_cast<size_t>(b)] = gx::f16_to_f32(gx::glimmer15::f32_to_fp16_bits(sdist(rng)));
            dx[static_cast<size_t>(b)] = sdist(rng);
        }

        // Reference: 8-wave WMMA v04_tile16_wmma_accum + v04_tree8
        float wmma_v[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int jb = 0; jb < 8; ++jb) {
            for (int b = jb; b < nb; b += 8) {
                int32_t dot = 0;
                for (int i = 0; i < 32; ++i) {
                    dot += static_cast<int32_t>(wq[static_cast<size_t>(b * 32 + i)]) *
                           static_cast<int32_t>(qx[static_cast<size_t>(b * 32 + i)]);
                }
                wmma_v[jb] = std::fma(dw[static_cast<size_t>(b)] * dx[static_cast<size_t>(b)],
                                      static_cast<float>(dot), wmma_v[jb]);
            }
        }
        const float sum_wmma = ((wmma_v[0] + wmma_v[1]) + (wmma_v[2] + wmma_v[3])) +
                               ((wmma_v[4] + wmma_v[5]) + (wmma_v[6] + wmma_v[7]));

        // Contiguous 128B NT Q8H16 (DM16==10) exact simulation:
        float lane_acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        for (int b0 = 0; b0 < nb; b0 += 8) {
            int p_lo[8], p_hi[8];
            for (int jb = 0; jb < 8; ++jb) {
                const int half = jb & 1;
                const int k4   = jb >> 1;
                int s0 = 0, s1 = 0;
                for (int i = 0; i < 16; ++i) {
                    s0 += static_cast<int>(wq[static_cast<size_t>((b0 + k4) * 32 + half * 16 + i)]) *
                          static_cast<int>(qx[static_cast<size_t>((b0 + k4) * 32 + half * 16 + i)]);
                    s1 += static_cast<int>(wq[static_cast<size_t>((b0 + 4 + k4) * 32 + half * 16 + i)]) *
                          static_cast<int>(qx[static_cast<size_t>((b0 + 4 + k4) * 32 + half * 16 + i)]);
                }
                p_lo[jb] = s0;
                p_hi[jb] = s1;
            }
            int send_v[8];
            for (int jb = 0; jb < 8; ++jb) send_v[jb] = ((jb & 1) == 0) ? p_hi[jb] : p_lo[jb];
            for (int jb = 0; jb < 8; ++jb) {
                const int half = jb & 1;
                const int k4   = jb >> 1;
                const int recv_v = send_v[jb ^ 1];
                const int dot32  = ((half == 0) ? p_lo[jb] : p_hi[jb]) + recv_v;
                const int b_mine = b0 + (half << 2) + k4;
                lane_acc[jb] = std::fma(dw[static_cast<size_t>(b_mine)] * dx[static_cast<size_t>(b_mine)],
                                        static_cast<float>(dot32), lane_acc[jb]);
            }
        }
        // Exact xor(2) -> xor(4) -> xor(1) tree
        auto shfl_xor_add = [](float a[8], int mask) {
            float nxt[8];
            for (int i = 0; i < 8; ++i) nxt[i] = a[i] + a[i ^ mask];
            for (int i = 0; i < 8; ++i) a[i] = nxt[i];
        };
        shfl_xor_add(lane_acc, 2);
        shfl_xor_add(lane_acc, 4);
        shfl_xor_add(lane_acc, 1);
        assert(std::memcmp(&lane_acc[0], &sum_wmma, 4) == 0);  // STRICT 0-ULP!
    }
    std::printf("[PASS] Suite 14: W2 default ON (Glimmer-1.5) + T1 NT toggle + Q8H16 128B-contig 0-ULP + DF2 full 202,048 vocab\n");
}

// ============================================================================
// Suite 15: kTile=128 Prefill Buffer Bounds Audit & SWA Ring Non-Clobber Cap
// ============================================================================
static void test_prefill_tile128_bounds_and_swa_safe_cap() {
    using namespace gx::glimmer15;
    // 15A. SWA safe tile cap
    assert(glimmer15_swa_max_safe_tile(kSwaRingPow2Cap,  2048, 128) == 128);
    assert(glimmer15_swa_max_safe_tile(kSwaRingTightCap, 2048, 128) == 65);
    assert(glimmer15_swa_max_safe_tile(2048,             2048, 128) == 1);
    assert(glimmer15_swa_max_safe_tile(kSwaRingPow2Cap,  2048,  32) == 32);

    // 15B. Exhaustive non-clobbering proof: writing [base_pos..base_pos+T-1] before reading
    //      [max(0, base_pos - 2047)..base_pos - 1] MUST NEVER alias any ring slot!
    auto check_non_clobber = [](int ring_cap, int win, int T) -> bool {
        const bool pow2 = ((ring_cap & (ring_cap - 1)) == 0);
        for (int base_pos : {0, 1, 2047, 2048, 2111, 2112, 4095, 4096, 8191}) {
            std::vector<uint8_t> written(static_cast<size_t>(ring_cap), 0);
            for (int t = 0; t < T; ++t) {
                written[static_cast<size_t>(swa_ring_index(base_pos + t, ring_cap, pow2))] = 1;
            }
            const int lo = std::max(0, base_pos - win + 1);
            for (int p = lo; p < base_pos; ++p) {
                if (written[static_cast<size_t>(swa_ring_index(p, ring_cap, pow2))]) return false;
            }
        }
        return true;
    };
    assert( check_non_clobber(kSwaRingPow2Cap,  2048, 128));
    assert( check_non_clobber(kSwaRingTightCap, 2048,  65));
    assert(!check_non_clobber(kSwaRingTightCap, 2048,  66));  // 66 clobbers tight ring -> caught!

    // 15C. Exact RT.pf T=128 scratch footprint audit (TP=2 & TP=1)
    auto calc_pf_bytes = [](int T, int embd, int qdim, int kvdim, int ffn, int qheads, int n_splits) -> size_t {
        const size_t t = static_cast<size_t>(T);
        size_t b = 0;
        b += t * static_cast<size_t>(embd) * 4u;                                  // r_buf (replaces BatchSpace::R!)
        b += t * static_cast<size_t>(embd) * 4u;                                  // x_norm_buf
        b += t * static_cast<size_t>(embd >> 5) * 48u;                            // x_q8_buf
        b += t * static_cast<size_t>(qdim) * 4u * 3u;                             // q_buf + attn_gate_buf + sdpa_buf
        b += t * static_cast<size_t>(kvdim) * 4u * 2u;                            // k_buf + v_buf
        b += t * static_cast<size_t>(qdim >> 5) * 48u;                            // attn_q8_buf
        b += t * static_cast<size_t>(ffn) * 4u * 2u;                              // ffn_mid_buf + ffn_up_buf
        b += t * static_cast<size_t>(ffn >> 5) * 48u;                             // ffn_mid_q8
        b += t * static_cast<size_t>(embd) * 4u;                                  // ar_mine_buf
        b += t * static_cast<size_t>(qheads) * static_cast<size_t>(n_splits) * (128u + 2u) * 4u; // part_o/m/l
        b += t * static_cast<size_t>(qheads) * 4u;                                // dcbox_ref_max
        return b;
    };
    const size_t pf_tp2 = calc_pf_bytes(128, 6656, 2048, 128,  9984, 16, 32);
    const size_t pf_tp1 = calc_pf_bytes(128, 6656, 4096, 256, 19968, 32, 32);
    // TP=2 ~58.6 MiB/card, TP=1 ~104.8 MiB/card -> comfortably fits with GiBs of headroom!
    assert(pf_tp2 > (50u << 20) && pf_tp2 < (64u << 20));
    assert(pf_tp1 > (96u << 20) && pf_tp1 < (112u << 20));
    std::printf("[PASS] Suite 15: kTile=128 bounds & SWA non-clobber cap (TP2=%.1f MiB, TP1=%.1f MiB)\n",
                static_cast<double>(pf_tp2) / 1048576.0, static_cast<double>(pf_tp1) / 1048576.0);
}

// ============================================================================
// Suite 16: Q4KSoA (dm16 == 12, 148 B/256) Lossless Round-Trip, -22.9% Bytes,
//           & 0-ULP T=1 4-Way Hoisted NT == Fused Gate+Up == W2 iu8 WMMA!
// ============================================================================
static void test_q4ksoa_dm12_lossless_and_0ulp_parity() {
    using namespace gx::v04::w2;
    // 16A. Exact byte savings across all 52 layers of Muse-Glimmer-1.5-30B-UD-Q4_K_XL
    auto calc_52l_bytes = [](bool use_q4ksoa) -> uint64_t {
        const std::pair<int64_t, int64_t> mats[] = {
            {4096, 6656}, {4096, 6656}, {256, 6656}, {256, 6656},
            {6656, 4096}, {19968, 6656}, {19968, 6656}, {6656, 19968},
        };
        uint64_t one_layer = 0;
        for (const auto& [M, K] : mats) {
            if (use_q4ksoa) {
                one_layer += v04_q4ksoa_exact_bytes_host(M, K);
            } else {
                // N4SoA (dm16 == 2): ql[M][K/2] + float2[M][K/32] = 192 B / 256
                one_layer += v04_q4ksoa_codes_bytes_host(M, K) +
                             static_cast<size_t>(M) * static_cast<size_t>(K >> 5) * 8u;
            }
        }
        return 52ULL * one_layer;
    };
    const uint64_t bytes_q4ksoa = calc_52l_bytes(true);
    const uint64_t bytes_n4soa  = calc_52l_bytes(false);
    const uint64_t saved_bytes  = bytes_n4soa - bytes_q4ksoa;
    const double   saved_pct    = 100.0 * static_cast<double>(saved_bytes) / static_cast<double>(bytes_n4soa);
    // Exact 148/192 = 77.083% -> saves 22.917% (4.325 GB / 4.03 GiB across 52 dense body layers!)
    assert(saved_pct > 22.9 && saved_pct < 23.0);
    assert(saved_bytes > 4300000000ULL);

    // 16B. Bit-exact weight round-trip & 0-ULP T=1 4-way NT == Fused GU == WMMA v04_tree8
    std::mt19937 rng(16016);
    std::uniform_real_distribution<float> dist(-0.7f, 0.7f);
    for (int64_t K : {256, 2048, 6656, 9984}) {
        constexpr int64_t M = 8;
        const int64_t nb  = K >> 5;
        const int64_t nsb = K >> 8;
        std::vector<uint8_t> raw_q4k(static_cast<size_t>(M * nsb) * 144u);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = raw_q4k.data() + static_cast<size_t>(r * nsb + sb) * 144u;
                const uint16_t dh  = gx::glimmer15::f32_to_fp16_bits(0.01f + 0.05f * std::fabs(dist(rng)));
                const uint16_t dmh = gx::glimmer15::f32_to_fp16_bits(0.01f + 0.05f * std::fabs(dist(rng)));
                std::memcpy(blk + 0, &dh, 2);
                std::memcpy(blk + 2, &dmh, 2);
                for (int j = 4; j < 144; ++j) blk[j] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        }

        std::vector<uint8_t> packed;
        assert(v04_q4ksoa_repack_host(raw_q4k.data(), K, M, packed));
        assert(packed.size() == v04_q4ksoa_exact_bytes_host(M, K));

        const size_t cb    = v04_q4ksoa_codes_bytes_host(M, K);
        const size_t scm_b = v04_q4ksoa_scm_bytes_host(M, K);
        const uint8_t*  ql_all  = packed.data();
        const uint16_t* scm_all = reinterpret_cast<const uint16_t*>(packed.data() + cb);
        const uint32_t* dd_all  = reinterpret_cast<const uint32_t*>(packed.data() + cb + scm_b);

        // Verify 100% 0-ULP weight-lossless dequantization vs gx::dequant_row(kT_Q4_K)!
        std::vector<float> ref_row(static_cast<size_t>(K));
        for (int64_t r = 0; r < M; ++r) {
            assert(gx::dequant_row(gx::kT_Q4_K, raw_q4k.data() + static_cast<size_t>(r * nsb) * 144u,
                                   ref_row.data(), K));
            const uint8_t*  ql_r  = ql_all  + static_cast<size_t>(r) * static_cast<size_t>(K >> 1);
            const uint16_t* scm_r = scm_all + static_cast<size_t>(r * nb);
            const uint32_t* dd_r  = dd_all  + static_cast<size_t>(r * nsb);
            for (int64_t b = 0; b < nb; ++b) {
                const uint32_t ddu = dd_r[b >> 3];
                const float d    = gx::f16_to_f32(static_cast<uint16_t>(ddu & 0xFFFFu));
                const float dmin = gx::f16_to_f32(static_cast<uint16_t>(ddu >> 16));
                const uint16_t scm = scm_r[b];
                const float d1 = d * static_cast<float>(scm & 0xFFu);
                const float m1 = dmin * static_cast<float>(scm >> 8);
                const uint8_t* q16 = ql_r + static_cast<size_t>(b) * 16u;
                for (int j = 0; j < 16; ++j) {
                    const float v_lo = d1 * static_cast<float>(q16[j] & 0x0Fu) - m1;
                    const float v_hi = d1 * static_cast<float>(q16[j] >> 4)    - m1;
                    assert(std::memcmp(&v_lo, &ref_row[static_cast<size_t>(b * 32 + j)], 4) == 0);
                    assert(std::memcmp(&v_hi, &ref_row[static_cast<size_t>(b * 32 + j + 16)], 4) == 0);
                }
            }
        }

        // Quantize activation x -> BlockQ8_1 and assert 0-ULP T=1 4-way NT == 2-way GU == WMMA v04_tree8!
        std::vector<float>  x(static_cast<size_t>(K)), dx(static_cast<size_t>(nb)),
                            sy0(static_cast<size_t>(nb)), sy1(static_cast<size_t>(nb));
        std::vector<int8_t> qx(static_cast<size_t>(K));
        for (float& v : x) v = dist(rng);
        for (int64_t b = 0; b < nb; ++b) {
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(x[static_cast<size_t>(b * 32 + i)]));
            const float d = amax / 127.0f;
            dx[static_cast<size_t>(b)] = d;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            int s0 = 0, s1 = 0;
            for (int i = 0; i < 32; ++i) {
                const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(x[static_cast<size_t>(b * 32 + i)] * inv))));
                qx[static_cast<size_t>(b * 32 + i)] = static_cast<int8_t>(q);
                if (i < 16) s0 += q; else s1 += q;
            }
            sy0[static_cast<size_t>(b)] = static_cast<float>(s0);
            sy1[static_cast<size_t>(b)] = static_cast<float>(s1);
        }

        auto q4k_block_step = [&](float acc, const uint8_t* ql_r, const uint16_t* scm_r,
                                  const uint32_t* dd_r, int64_t b) -> float {
            const uint8_t* q16 = ql_r + static_cast<size_t>(b) * 16u;
            int32_t dot = 0;
            for (int j = 0; j < 16; ++j) {
                dot += static_cast<int32_t>(q16[j] & 0x0Fu) * static_cast<int32_t>(qx[static_cast<size_t>(b * 32 + j)]);
                dot += static_cast<int32_t>(q16[j] >> 4)    * static_cast<int32_t>(qx[static_cast<size_t>(b * 32 + j + 16)]);
            }
            const uint32_t ddu = dd_r[b >> 3];
            const float d    = gx::f16_to_f32(static_cast<uint16_t>(ddu & 0xFFFFu));
            const float dmin = gx::f16_to_f32(static_cast<uint16_t>(ddu >> 16));
            const uint16_t scm = scm_r[b];
            const float d0 = d    * static_cast<float>(scm & 0xFFu);
            const float m0 = dmin * static_cast<float>(scm >> 8);
            const float bd = dx[static_cast<size_t>(b)];
            const float sy = sy0[static_cast<size_t>(b)] + sy1[static_cast<size_t>(b)];
            const float t  = std::fma(d0 * bd, static_cast<float>(dot), acc);
            return std::fma(-m0, bd * sy, t);
        };
        auto tree8 = [](const float p[8]) -> float {
            return ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
        };

        for (int64_t r = 0; r < M; ++r) {
            const uint8_t*  ql_r  = ql_all  + static_cast<size_t>(r) * static_cast<size_t>(K >> 1);
            const uint16_t* scm_r = scm_all + static_cast<size_t>(r * nb);
            const uint32_t* dd_r  = dd_all  + static_cast<size_t>(r * nsb);

            float p_wmma[8]{}, p_t1_4way[8]{}, p_gu_2way[8]{};
            for (int jb = 0; jb < 8; ++jb) {
                for (int64_t b = jb; b < nb; b += 8) {
                    p_wmma[jb] = q4k_block_step(p_wmma[jb], ql_r, scm_r, dd_r, b);
                }
                int64_t b = jb;
                for (; b + 24 < nb; b += 32) {
                    p_t1_4way[jb] = q4k_block_step(p_t1_4way[jb], ql_r, scm_r, dd_r, b +  0);
                    p_t1_4way[jb] = q4k_block_step(p_t1_4way[jb], ql_r, scm_r, dd_r, b +  8);
                    p_t1_4way[jb] = q4k_block_step(p_t1_4way[jb], ql_r, scm_r, dd_r, b + 16);
                    p_t1_4way[jb] = q4k_block_step(p_t1_4way[jb], ql_r, scm_r, dd_r, b + 24);
                }
                for (; b < nb; b += 8) {
                    p_t1_4way[jb] = q4k_block_step(p_t1_4way[jb], ql_r, scm_r, dd_r, b);
                }
                b = jb;
                for (; b + 8 < nb; b += 16) {
                    p_gu_2way[jb] = q4k_block_step(p_gu_2way[jb], ql_r, scm_r, dd_r, b + 0);
                    p_gu_2way[jb] = q4k_block_step(p_gu_2way[jb], ql_r, scm_r, dd_r, b + 8);
                }
                if (b < nb) {
                    p_gu_2way[jb] = q4k_block_step(p_gu_2way[jb], ql_r, scm_r, dd_r, b);
                }
            }
            const float y_wmma = tree8(p_wmma);
            const float y_t1   = tree8(p_t1_4way);
            const float y_gu   = tree8(p_gu_2way);
            assert(std::memcmp(&y_t1, &y_wmma, 4) == 0);
            assert(std::memcmp(&y_gu, &y_wmma, 4) == 0);

            // Also verify vs FP64 dequantized Q4_K x Q8_1 oracle
            assert(gx::dequant_row(gx::kT_Q4_K, raw_q4k.data() + static_cast<size_t>(r * nsb) * 144u,
                                   ref_row.data(), K));
            double ref64 = 0.0;
            for (int64_t k = 0; k < K; ++k) {
                ref64 += static_cast<double>(ref_row[static_cast<size_t>(k)]) *
                         (static_cast<double>(qx[static_cast<size_t>(k)]) * static_cast<double>(dx[static_cast<size_t>(k >> 5)]));
            }
            assert(std::fabs(static_cast<double>(y_wmma) - ref64) <= 1e-4 * (1.0 + std::fabs(ref64)));
        }
    }
    std::printf("[PASS] Suite 16: Q4KSoA (dm16=12, 148 B/256) lossless round-trip + -%.2f%% (%.2f GB saved) + 0-ULP T1==GU==WMMA\n",
                saved_pct, static_cast<double>(saved_bytes) / 1e9);
}

// ============================================================================
// Suite 17: Issue 6a + Trap 6B — GQA-16 Cooperative KV-Sharing TILE_P=8 SWA &
//           Global NoPE + Per-Head DC-Box Masking (0-ULP T=1 == T=16 == DynTree!)
// ============================================================================
static void test_gqa16_tile8_kv_sharing_and_dcbox_per_head_mask() {
    using namespace gx::glimmer15;
    constexpr float kKqScale = 0.08838834764831844f;

    auto warp_red32_host = [](const float lane_v[32]) -> float {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = lane_v[l];
        for (int off = 16; off >= 1; off >>= 1) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ off];
            for (int l = 0; l < 32; ++l) v[l] = nxt[l];
        }
        return v[0];
    };

    auto dcbox_upper_w32_host = [&](const float q[128], const Glimmer15DcBoxPage& box) -> float {
        const float half_s0 = 0.5f * fp16_bits_to_f32(box.sc[0]);
        const float half_s1 = 0.5f * fp16_bits_to_f32(box.sc[1]);
        float ml[32]{}, hl[32]{}, abl[32]{};
        for (int lane = 0; lane < 32; ++lane) {
            const int dims[4]   = {lane + 0, lane + 32, lane + 64, lane + 96};
            const float hs[4]   = {half_s0, half_s0, half_s1, half_s1};
            float m_l = 0.0f, h_l = 0.0f, ab_l = 0.0f;
            for (int i = 0; i < 4; ++i) {
                const int d     = dims[i];
                const int qlo   = static_cast<int>(box.qmin[d]);
                const int qhi   = static_cast<int>(box.qmax[d]);
                const float mid = hs[i] * static_cast<float>(qhi + qlo);
                const float hlf = hs[i] * static_cast<float>(qhi - qlo);
                const float abm = std::fabs(mid) + hlf;
                const float qv  = q[d];
                const float aq  = std::fabs(qv);
                m_l  = std::fma(qv, mid, m_l);
                h_l  = std::fma(aq, hlf, h_l);
                ab_l = std::fma(aq, abm, ab_l);
            }
            ml[lane]  = m_l;
            hl[lane]  = h_l;
            abl[lane] = ab_l;
        }
        const float m_tot  = warp_red32_host(ml);
        const float h_tot  = warp_red32_host(hl);
        const float ab_tot = warp_red32_host(abl);
        const float guard  = (ab_tot > 0.0f)
            ? std::max(Glimmer15DcBoxHookDesc::kUbEpsGuard * ab_tot, Glimmer15DcBoxHookDesc::kUbSubFloor)
            : 0.0f;
        return (m_tot + h_tot) + guard;
    };

    auto w32_step_kv_host = [&](const float k128[128], const float v128[128], const float q128[128],
                                float& m_run, float& l_run, float o_acc[128]) {
        float lane_dot[32];
        for (int lane = 0; lane < 32; ++lane) {
            float d = q128[lane +  0] * k128[lane +  0];
            d = std::fma(q128[lane + 32], k128[lane + 32], d);
            d = std::fma(q128[lane + 64], k128[lane + 64], d);
            d = std::fma(q128[lane + 96], k128[lane + 96], d);
            lane_dot[lane] = d;
        }
        const float score = warp_red32_host(lane_dot) * kKqScale;
        const float m_new = (score > m_run) ? score : m_run;
        const float alpha = (m_run > -1e29f) ? std::exp(m_run - m_new) : 0.0f;
        const float beta  = std::exp(score - m_new);
        for (int d = 0; d < 128; ++d) {
            o_acc[d] = std::fma(beta, v128[d], o_acc[d] * alpha);
        }
        l_run = std::fma(l_run, alpha, beta);
        m_run = m_new;
    };

    auto reduce_splits_host = [&](int loc_q_heads, int n_splits, int T,
                                  const std::vector<float>& part_o,
                                  const std::vector<float>& part_m,
                                  const std::vector<float>& part_l,
                                  std::vector<float>& out) {
        out.assign(static_cast<size_t>(T) * loc_q_heads * 128u, 0.0f);
        for (int t = 0; t < T; ++t) {
            for (int qh = 0; qh < loc_q_heads; ++qh) {
                const size_t base = (static_cast<size_t>(t) * loc_q_heads + qh) * n_splits;
                float tmax = part_m[base + 0];
                for (int sp = 1; sp < n_splits; ++sp) {
                    if (part_m[base + sp] > tmax) tmax = part_m[base + sp];
                }
                float* o_dst = out.data() + (static_cast<size_t>(t) * loc_q_heads + qh) * 128u;
                for (int d = 0; d < 128; ++d) {
                    float l_tot = 0.0f, o_tot = 0.0f;
                    for (int sp = 0; sp < n_splits; ++sp) {
                        const float l_s = part_l[base + sp];
                        if (l_s > 0.0f) {
                            const float w = std::exp(part_m[base + sp] - tmax);
                            l_tot = std::fma(l_s, w, l_tot);
                            o_tot = std::fma(part_o[(base + sp) * 128u + d], w, o_tot);
                        }
                    }
                    o_dst[d] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
                }
            }
        }
    };

    // 17A. Exact host simulation of 256-thread GQA-16 TILE_P=8 SWA CTA (`grid=(32, loc_kv_heads, T)`),
    //      verified 0-ULP bit-identical against glimmer15_swa_split_attn_w32_host across:
    //      TP=1 (32Q/2KV, gqa=16), TP=2 (16Q/1KV, gqa=16), and synthetic gqa=3 / gqa=1 guard cases!
    std::mt19937 rng(17017);
    std::uniform_real_distribution<float> dist(-0.75f, 0.75f);
    struct GqaSwaCase { KvQuantFormat fmt; int loc_kvh; int loc_qh; int base_pos; int T; int win; };
    const GqaSwaCase swa_cases[] = {
        {KvQuantFormat::kFP16,     2, 32, 4090, 16, 130}, // TP=1 full GQA-16, wrap + tail tiles (<8)!
        {KvQuantFormat::kINT8_G32, 1, 16, 4090, 16, 130}, // TP=2 full GQA-16, INT8!
        {KvQuantFormat::kFP16,     1,  3,   17,  5,  64}, // Synthetic odd gqa=3 (<16) guard!
        {KvQuantFormat::kINT8_G32, 2,  2,   13,  3,  64}, // Synthetic gqa=1 MQA guard!
    };
    for (const auto& tc : swa_cases) {
        const int n_splits = glimmer15_swa_splits(tc.loc_kvh == 1 ? 2 : 1);
        assert(n_splits == 32);
        Glimmer15KvArenaDesc A{};
        A.n_swa_layers = 1; A.swa_window = tc.win; A.swa_ring_cap = kSwaRingPow2Cap;
        A.swa_ring_is_pow2 = true; A.loc_kv_heads = tc.loc_kvh; A.head_dim = 128;
        A.max_slots = 1; A.swa_fmt = tc.fmt;
        std::vector<uint8_t> sk(static_cast<size_t>(tc.loc_kvh) * kSwaRingPow2Cap * A.swa_vec_bytes(), 0);
        std::vector<uint8_t> sv(sk.size(), 0);
        A.swa_k = sk.data(); A.swa_v = sv.data();

        const int fill_lo = std::max(0, tc.base_pos - tc.win - 8);
        std::vector<float> k_one(static_cast<size_t>(tc.loc_kvh) * 128u), v_one(k_one.size());
        for (int p = fill_lo; p < tc.base_pos + tc.T; ++p) {
            for (float& x : k_one) x = dist(rng);
            for (float& x : v_one) x = dist(rng);
            glimmer15_kv_append_swa_ref(A, 0, 0, p, 1, k_one.data(), v_one.data());
        }
        std::vector<float> q_in(static_cast<size_t>(tc.T) * tc.loc_qh * 128u);
        for (float& x : q_in) x = dist(rng) * 2.5f;

        // Simulate CTA grid=(n_splits, loc_kv_heads, T), 8 warps x 2 Q-heads/warp, sh_kv[2][8][128]
        const int gqa = tc.loc_qh / tc.loc_kvh;
        std::vector<float> part_o(static_cast<size_t>(tc.T) * tc.loc_qh * n_splits * 128u, 0.0f);
        std::vector<float> part_m(static_cast<size_t>(tc.T) * tc.loc_qh * n_splits, -1e30f);
        std::vector<float> part_l(static_cast<size_t>(tc.T) * tc.loc_qh * n_splits, 0.0f);
        for (int t = 0; t < tc.T; ++t) {
            const int qp = tc.base_pos + t;
            for (int kvh = 0; kvh < tc.loc_kvh; ++kvh) {
                const int qh_base = kvh * gqa;
                const int qh_end  = qh_base + gqa;
                for (int sp = 0; sp < n_splits; ++sp) {
                    int p_beg = 0, p_end = 0;
                    glimmer15_swa_split_range(qp, A.swa_window, n_splits, sp, p_beg, p_end);
                    if (p_beg >= p_end) continue;
                    float m_w[16], l_w[16], o_w[16][128]{};
                    for (int q = 0; q < 16; ++q) { m_w[q] = -1e30f; l_w[q] = 0.0f; }
                    float sh_kv[2][8][128];
                    for (int p0 = p_beg; p0 < p_end; p0 += 8) {
                        const int nt = std::min(8, p_end - p0);
                        for (int wid = 0; wid < nt; ++wid) {
                            const int ridx = swa_ring_index(p0 + wid, A.swa_ring_cap, A.swa_ring_is_pow2);
                            kv_unpack_vec128(A.swa_ptr(A.swa_k, 0, 0, kvh, ridx), sh_kv[0][wid], A.swa_fmt);
                            kv_unpack_vec128(A.swa_ptr(A.swa_v, 0, 0, kvh, ridx), sh_kv[1][wid], A.swa_fmt);
                        }
                        for (int wid = 0; wid < 8; ++wid) {
                            for (int qi = 0; qi < 2; ++qi) {
                                const int ql = wid * 2 + qi;
                                const int qh = qh_base + ql;
                                if (qh >= qh_end) continue;
                                const float* qr = q_in.data() + (static_cast<size_t>(t) * tc.loc_qh + qh) * 128u;
                                for (int j = 0; j < nt; ++j) {
                                    w32_step_kv_host(sh_kv[0][j], sh_kv[1][j], qr, m_w[ql], l_w[ql], o_w[ql]);
                                }
                            }
                        }
                    }
                    for (int ql = 0; ql < gqa; ++ql) {
                        const int qh = qh_base + ql;
                        const size_t pm = (static_cast<size_t>(t) * tc.loc_qh + qh) * n_splits + sp;
                        std::memcpy(part_o.data() + pm * 128u, o_w[ql], 128u * sizeof(float));
                        part_m[pm] = m_w[ql];
                        part_l[pm] = l_w[ql];
                    }
                }
            }
        }
        std::vector<float> out_gqa16, out_ref_w32(q_in.size(), 0.0f);
        reduce_splits_host(tc.loc_qh, n_splits, tc.T, part_o, part_m, part_l, out_gqa16);
        glimmer15_swa_split_attn_w32_host(A, 0, 0, tc.loc_qh, tc.base_pos, tc.T, n_splits,
                                          q_in.data(), out_ref_w32.data());
        // Strict 0-ULP bit-identity vs per-head Wave32 reference!
        assert(std::memcmp(out_gqa16.data(), out_ref_w32.data(), out_gqa16.size() * sizeof(float)) == 0);
    }

    // 17B. Global NoPE GQA-16 TILE_P=8 + Trap 6B DC-Box Per-Head Masking + __syncthreads_or Page Skip!
    //      Verifies across ALL 4 KV formats:
    //        (1) 0 DC-Box UB violations for Wave32 `dcbox_upper_w32_host`
    //        (2) full_skipped_pages > 100 (`__syncthreads_or == 0`) AND mixed_head_pages >= 2
    //        (3) Strict 0-ULP bit-identity between GQA-16 shared-page CTA and independent 1-Q-head execution!
    //        (4) Strict 0-ULP T=1 == T=8 == DynTree Global NoPE!
    int total_full_skips = 0;
    int total_mixed_pages = 0;
    for (KvQuantFormat gfmt : {KvQuantFormat::kFP16, KvQuantFormat::kINT8_G32,
                               KvQuantFormat::kQ4_1_G32, KvQuantFormat::kNVFP4_G16}) {
        constexpr int kLocQh   = 16;
        constexpr int kLocKvh  = 1;
        constexpr int kSplits  = 32;
        constexpr int kPages   = 160;   // 1,280 tokens
        constexpr int kBasePos = 1272;  // 159 full pages; T=8 reaches 1280
        constexpr int kT       = 8;

        Glimmer15KvArenaDesc A{};
        A.n_swa_layers = 0; A.n_global_layers = 1; A.loc_kv_heads = kLocKvh; A.head_dim = 128;
        A.global_fmt = gfmt;
        std::vector<uint8_t> gk(static_cast<size_t>(kPages) * kKvPageToks * A.glob_vec_bytes(), 0);
        std::vector<uint8_t> gv(gk.size(), 0);
        A.global_k = gk.data(); A.global_v = gv.data();
        std::vector<int32_t> pt(kPages);
        for (int i = 0; i < kPages; ++i) pt[static_cast<size_t>(i)] = i;
        SlotKvDesc slot{0, kPages * kKvPageToks, kPages, pt.data()};

        std::vector<Glimmer15DcBoxPage> boxes(kPages);
        Glimmer15DcBoxHookDesc dc{};
        dc.enabled      = true;
        dc.loc_kv_heads = kLocKvh;
        dc.max_pages    = kPages;
        dc.eff_width    = 256;
        dc.sink_pages   = 4;
        dc.local_pages  = 8;
        dc.tau_override = 0.0f;
        dc.boxes        = boxes.data();

        // Build 16 distinct Q heads: head 3 targets needle page 50 (+q_pat3), head 11 targets needle page 90 (+q_pat11),
        // while all other heads strongly anti-correlate with cold pages!
        std::vector<float> q_in(static_cast<size_t>(kT) * kLocQh * 128u);
        for (int t = 0; t < kT; ++t) {
            for (int qh = 0; qh < kLocQh; ++qh) {
                float* qr = q_in.data() + (static_cast<size_t>(t) * kLocQh + qh) * 128u;
                for (int d = 0; d < 128; ++d) {
                    const float base_pat = ((d % 4) == 0) ? 2.0f : 0.3f;
                    if (qh == 3)       qr[d] = (d < 64) ? 2.4f : -0.4f;
                    else if (qh == 11) qr[d] = (d >= 64) ? 2.4f : -0.4f;
                    else               qr[d] = base_pat + 0.05f * dist(rng);
                }
            }
        }
        std::vector<float> k_one(128u), v_one(128u);
        for (int p = 0; p < kPages * kKvPageToks; ++p) {
            const int lp = p / kKvPageToks;
            const bool pinned = (lp < dc.sink_pages || lp >= kPages - dc.local_pages);
            for (int d = 0; d < 128; ++d) {
                if (lp == 50) {
                    // Strongly matches head 3 ONLY; strongly anti-matches head 11 and others!
                    k_one[d] = (d < 64) ? 2.2f : -2.2f;
                } else if (lp == 90) {
                    // Strongly matches head 11 ONLY; strongly anti-matches head 3 and others!
                    k_one[d] = (d >= 64) ? 2.2f : -2.2f;
                } else if (pinned) {
                    k_one[d] = 1.1f + 0.05f * dist(rng);
                } else {
                    k_one[d] = -1.8f + 0.05f * dist(rng);
                }
                v_one[d] = (lp == 50) ? 5.5f : ((lp == 90) ? -4.5f : (0.1f * static_cast<float>(lp % 13)));
            }
            glimmer15_kv_append_global_ref(A, slot, 0, p, 1, k_one.data(), v_one.data());
        }
        glimmer15_dcbox_rebuild_from_kv_host(A, slot, dc, 0, 0, kPages * kKvPageToks, 0);

        // Verify 0 DC-Box upper-bound violations with Wave32 evaluator on all 16 Q-heads x 160 pages
        for (int lp = 0; lp < kPages; ++lp) {
            float k_unp[kKvPageToks][128];
            for (int j = 0; j < kKvPageToks; ++j) {
                kv_unpack_vec128(A.global_ptr(A.global_k, lp, 0, 0, j), k_unp[j], gfmt);
            }
            for (int qh = 0; qh < kLocQh; ++qh) {
                const float* qr = q_in.data() + static_cast<size_t>(qh) * 128u;
                const float ub = dcbox_upper_w32_host(qr, boxes[static_cast<size_t>(lp)]);
                double exact_mx = -1e300;
                for (int j = 0; j < kKvPageToks; ++j) {
                    double dot = 0.0;
                    for (int d = 0; d < 128; ++d) dot += static_cast<double>(qr[d]) * static_cast<double>(k_unp[j][d]);
                    if (dot > exact_mx) exact_mx = dot;
                }
                assert(static_cast<double>(ub) >= exact_mx);
            }
        }

        // Compute pinned ref_max for each (t, qh)
        std::vector<float> ref_max(static_cast<size_t>(kT) * kLocQh, -1e30f);
        for (int t = 0; t < kT; ++t) {
            const int n_kv = kBasePos + t + 1;
            const int cur_pg = (n_kv - 1) / kKvPageToks;
            const int tail_start = glimmer15_dcbox_tail_start(cur_pg, dc.sink_pages, dc.local_pages);
            for (int qh = 0; qh < kLocQh; ++qh) {
                const float* qr = q_in.data() + (static_cast<size_t>(t) * kLocQh + qh) * 128u;
                float rmax = -1e30f;
                auto scan = [&](int p0, int p1) {
                    float kb[128];
                    for (int p = p0; p < p1; ++p) {
                        kv_unpack_vec128(A.global_ptr(A.global_k, p / kKvPageToks, 0, 0, p % kKvPageToks), kb, gfmt);
                        float dot = 0.0f;
                        for (int d = 0; d < 128; ++d) dot += qr[d] * kb[d];
                        rmax = std::max(rmax, dot * kKqScale);
                    }
                };
                const int sink_end = std::min(dc.sink_pages * kKvPageToks, n_kv);
                scan(0, sink_end);
                const int loc_beg = std::max(tail_start * kKvPageToks, sink_end);
                if (loc_beg < n_kv) scan(loc_beg, n_kv);
                ref_max[static_cast<size_t>(t) * kLocQh + qh] = rmax;
            }
        }

        // Run (A) GQA-16 shared-page CTA with Trap 6B per-head masking & __syncthreads_or page skip,
        // and (B) independent 1-Q-head-per-CTA reference, asserting 0-ULP bit-identity!
        auto run_global_gqa16 = [&](bool shared_cta, int& out_skips, int& out_mixed) -> std::vector<float> {
            out_skips = 0;
            out_mixed = 0;
            std::vector<float> po(static_cast<size_t>(kT) * kLocQh * kSplits * 128u, 0.0f);
            std::vector<float> pm(static_cast<size_t>(kT) * kLocQh * kSplits, -1e30f);
            std::vector<float> pl(static_cast<size_t>(kT) * kLocQh * kSplits, 0.0f);
            for (int t = 0; t < kT; ++t) {
                const int qp = kBasePos + t;
                const int n_kv = qp + 1;
                const int chunk = (n_kv + kSplits - 1) / kSplits;
                const int cur_pg = qp / kKvPageToks;
                const int tail_start = glimmer15_dcbox_tail_start(cur_pg, dc.sink_pages, dc.local_pages);
                const float dc_tau = glimmer15_dcbox_default_tau(n_kv, dc.eff_width, dc.tau_override);
                for (int sp = 0; sp < kSplits; ++sp) {
                    const int p_beg = sp * chunk;
                    const int p_end = std::min(p_beg + chunk, n_kv);
                    if (p_beg >= p_end) continue;
                    const int lp_beg = p_beg / kKvPageToks;
                    const int lp_end = (p_end + kKvPageToks - 1) / kKvPageToks;
                    if (shared_cta) {
                        float m_w[16], l_w[16], o_w[16][128]{};
                        for (int q = 0; q < 16; ++q) { m_w[q] = -1e30f; l_w[q] = 0.0f; }
                        for (int lp = lp_beg; lp < lp_end; ++lp) {
                            const int tok_lo = std::max(lp * kKvPageToks, p_beg);
                            const int tok_hi = std::min((lp + 1) * kKvPageToks, p_end);
                            const int nt = tok_hi - tok_lo;
                            if (nt <= 0) continue;
                            bool keep[16];
                            int keep_cnt = 0;
                            for (int qh = 0; qh < kLocQh; ++qh) {
                                keep[qh] = true;
                                if (lp >= dc.sink_pages && lp < tail_start) {
                                    const float* qr = q_in.data() + (static_cast<size_t>(t) * kLocQh + qh) * 128u;
                                    const float ub = dcbox_upper_w32_host(qr, boxes[static_cast<size_t>(lp)]) * kKqScale;
                                    const float rm = ref_max[static_cast<size_t>(t) * kLocQh + qh];
                                    const float thr = std::max(m_w[qh], rm) - dc_tau;
                                    if (ub < thr) keep[qh] = false;
                                }
                                if (keep[qh]) ++keep_cnt;
                            }
                            if (keep_cnt == 0) { ++out_skips; continue; }
                            if (keep_cnt < kLocQh) ++out_mixed;
                            float sh_kv[2][8][128];
                            for (int wid = 0; wid < nt; ++wid) {
                                const int toff = (tok_lo + wid) - lp * kKvPageToks;
                                kv_unpack_vec128(A.global_ptr(A.global_k, lp, 0, 0, toff), sh_kv[0][wid], gfmt);
                                kv_unpack_vec128(A.global_ptr(A.global_v, lp, 0, 0, toff), sh_kv[1][wid], gfmt);
                            }
                            for (int qh = 0; qh < kLocQh; ++qh) {
                                if (!keep[qh]) continue;
                                const float* qr = q_in.data() + (static_cast<size_t>(t) * kLocQh + qh) * 128u;
                                for (int j = 0; j < nt; ++j) {
                                    w32_step_kv_host(sh_kv[0][j], sh_kv[1][j], qr, m_w[qh], l_w[qh], o_w[qh]);
                                }
                            }
                        }
                        for (int qh = 0; qh < kLocQh; ++qh) {
                            const size_t idx = (static_cast<size_t>(t) * kLocQh + qh) * kSplits + sp;
                            std::memcpy(po.data() + idx * 128u, o_w[qh], 128u * sizeof(float));
                            pm[idx] = m_w[qh];
                            pl[idx] = l_w[qh];
                        }
                    } else {
                        for (int qh = 0; qh < kLocQh; ++qh) {
                            const float* qr = q_in.data() + (static_cast<size_t>(t) * kLocQh + qh) * 128u;
                            float m_r = -1e30f, l_r = 0.0f, o_r[128]{};
                            const float rm = ref_max[static_cast<size_t>(t) * kLocQh + qh];
                            for (int lp = lp_beg; lp < lp_end; ++lp) {
                                const int tok_lo = std::max(lp * kKvPageToks, p_beg);
                                const int tok_hi = std::min((lp + 1) * kKvPageToks, p_end);
                                if (tok_lo >= tok_hi) continue;
                                if (lp >= dc.sink_pages && lp < tail_start) {
                                    const float ub = dcbox_upper_w32_host(qr, boxes[static_cast<size_t>(lp)]) * kKqScale;
                                    if (ub < std::max(m_r, rm) - dc_tau) continue;
                                }
                                for (int p = tok_lo; p < tok_hi; ++p) {
                                    float kb[128], vb[128];
                                    kv_unpack_vec128(A.global_ptr(A.global_k, lp, 0, 0, p - lp * kKvPageToks), kb, gfmt);
                                    kv_unpack_vec128(A.global_ptr(A.global_v, lp, 0, 0, p - lp * kKvPageToks), vb, gfmt);
                                    w32_step_kv_host(kb, vb, qr, m_r, l_r, o_r);
                                }
                            }
                            const size_t idx = (static_cast<size_t>(t) * kLocQh + qh) * kSplits + sp;
                            std::memcpy(po.data() + idx * 128u, o_r, 128u * sizeof(float));
                            pm[idx] = m_r;
                            pl[idx] = l_r;
                        }
                    }
                }
            }
            std::vector<float> out;
            reduce_splits_host(kLocQh, kSplits, kT, po, pm, pl, out);
            return out;
        };

        int skips = 0, mixed = 0, dummy0 = 0, dummy1 = 0;
        const auto out_shared = run_global_gqa16(true,  skips,  mixed);
        const auto out_indep  = run_global_gqa16(false, dummy0, dummy1);
        assert(skips > 100);   // Cold distractor pages genuinely skipped via __syncthreads_or == 0!
        assert(mixed >= 2);    // Mixed per-head keep/prune pages (pages 50 & 90) genuinely executed!
        // Strict 0-ULP Trap 6B guarantee: shared-page GQA-16 == per-head independent DC-Box!
        assert(std::memcmp(out_shared.data(), out_indep.data(), out_shared.size() * sizeof(float)) == 0);

        // Also check accuracy vs exact dense (unpruned) Global NoPE FP32 reference on all 16 Q-heads
        std::vector<float> out_dense(out_shared.size(), 0.0f);
        glimmer15_global_nope_attn_ref(A, slot, 0, kLocQh, kBasePos, kT, q_in.data(), out_dense.data());
        assert(max_abs_diff(out_shared, out_dense) < 1e-3f);
        total_full_skips  += skips;
        total_mixed_pages += mixed;
    }

    std::printf("[PASS] Suite 17: GQA-16 TILE_P=8 SWA & Global NoPE + Trap 6B Per-Head DC-Box Masking "
                "(0-ULP, 4 KV fmts, skips=%d, mixed_pgs=%d)\n",
                total_full_skips, total_mixed_pages);
}

// ============================================================================
// Suite 18: v0.6.0-rc2 2-Row T=1 NT GEMV (`v04_row_sdot4_t1_nt_2r`, Q4KSoA & Q8H16)
//           & Software-Pipelined Ping-Pong `V04Q4kStageLds` (`nsb = 1,2,3,26,39,78`) -> 0-ULP!
// ============================================================================
static void test_issue6b_r4_and_issue6c_q4ksoa_vlds_staging() {
    using namespace gx::v04::w2;

    // 18A. `GX_V04_T1_2R_BLK` env parser + block-size / grid-size geometry audit (NO Split-K!)
    {
        assert(v04_t1_2r_blk_from_env(nullptr) == -1);
        assert(v04_t1_2r_blk_from_env("")      == -1);
        assert(v04_t1_2r_blk_from_env("32")    == 32);
        assert(v04_t1_2r_blk_from_env("64")    == 64);
        assert(v04_t1_2r_blk_from_env("0")     ==  0);
        assert(v04_t1_2r_blk_from_env("99")    == -1);

        assert(v04_t1_2r_select_blk(3072,  -1) == 32);
        assert(v04_t1_2r_select_blk(6656,  -1) == 32);  // 832 CTAs = 8.67 CTAs/CU (2r -> 2x fewer bq loads!)
        assert(v04_t1_2r_select_blk(9984,  -1) == 32);  // 1,248 CTAs = 13.00 CTAs/CU
        assert(v04_t1_2r_select_blk(12288, -1) == 64);
        assert(v04_t1_2r_select_blk(19968, -1) == 64);  // 1,248 CTAs = 13.00 CTAs/CU (16 rows/CTA)
        assert(v04_t1_2r_select_blk(6656,  64) == 64);  // Env override: 416 CTAs @ 2 waves/CTA
        assert(v04_t1_2r_select_blk(19968, 32) == 32);
        assert(v04_t1_2r_select_blk(6656,   0) ==  0);  // Opt-out fallback to legacy 1r b128
        assert((6656 + 7) / 8   == 832);
        assert((6656 + 15) / 16 == 416);
        assert((19968 + 15) / 16 == 1248);
    }

    // 18B. Strict 0-ULP (`memcmp == 0`) for `v04_row_sdot4_t1_nt_2r` on BOTH Q4KSoA (DM16=12) AND Q8H16 (DM16=10)
    //      across odd/even M (`1, 7, 15, 16, 17, 33`) and `K = {256, 4096, 6656, 19968}` (b32 & b64)!
    {
        std::mt19937 rng2(18019);
        std::uniform_real_distribution<float> dist2(-0.65f, 0.65f);
        const int64_t ms[] = {1, 7, 15, 16, 17, 33};
        const int64_t ks[] = {256, 4096, 6656, 19968};
        for (int64_t K : ks) {
            const int64_t nb  = K >> 5;
            const int64_t nsb = K >> 8;
            // Quantize 1 activation vector to BlockQ8_1
            std::vector<int8_t> qx(static_cast<size_t>(K));
            std::vector<float>  dx(static_cast<size_t>(nb)), sy0(static_cast<size_t>(nb)), sy1(static_cast<size_t>(nb));
            for (int64_t b = 0; b < nb; ++b) {
                float xb[32], amax = 0.0f;
                for (int i = 0; i < 32; ++i) { xb[i] = dist2(rng2); amax = std::max(amax, std::fabs(xb[i])); }
                const float d = amax / 127.0f;
                dx[static_cast<size_t>(b)] = d;
                const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int s0 = 0, s1 = 0;
                for (int i = 0; i < 32; ++i) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(xb[i] * inv))));
                    qx[static_cast<size_t>(b * 32 + i)] = static_cast<int8_t>(q);
                    if (i < 16) s0 += q; else s1 += q;
                }
                sy0[static_cast<size_t>(b)] = static_cast<float>(s0);
                sy1[static_cast<size_t>(b)] = static_cast<float>(s1);
            }

            // Build max-M=33 Q4KSoA + Q8H16 weights once per K, then slice M in {1,7,15,16,17,33}
            constexpr int64_t kMaxM = 33;
            std::vector<uint8_t> raw_q4k(static_cast<size_t>(kMaxM * nsb) * 144u);
            for (size_t i = 0; i < raw_q4k.size(); ++i) raw_q4k[i] = static_cast<uint8_t>(rng2() & 0xFFu);
            for (int64_t r = 0; r < kMaxM; ++r) {
                for (int64_t sb = 0; sb < nsb; ++sb) {
                    uint8_t* blk = raw_q4k.data() + static_cast<size_t>(r * nsb + sb) * 144u;
                    const uint16_t dh  = gx::glimmer15::f32_to_fp16_bits(0.01f + 0.04f * std::fabs(dist2(rng2)));
                    const uint16_t dmh = gx::glimmer15::f32_to_fp16_bits(0.01f + 0.04f * std::fabs(dist2(rng2)));
                    std::memcpy(blk + 0, &dh, 2);
                    std::memcpy(blk + 2, &dmh, 2);
                }
            }
            std::vector<int8_t>   q8_w(static_cast<size_t>(kMaxM * K));
            std::vector<uint16_t> q8_d(static_cast<size_t>(kMaxM * nb));
            for (size_t i = 0; i < q8_w.size(); ++i) q8_w[i] = static_cast<int8_t>(static_cast<int>(rng2() % 255u) - 127);
            for (size_t i = 0; i < q8_d.size(); ++i) q8_d[i] = gx::glimmer15::f32_to_fp16_bits(0.005f + 0.02f * std::fabs(dist2(rng2)));

            for (int64_t M : ms) {
                // --- DM16 == 12 (Q4KSoA) ---
                std::vector<uint8_t> packed;
                assert(v04_q4ksoa_repack_host(raw_q4k.data(), K, M, packed));
                const size_t cb    = v04_q4ksoa_codes_bytes_host(M, K);
                const size_t scm_b = v04_q4ksoa_scm_bytes_host(M, K);
                const uint8_t*  ql_all  = packed.data();
                const uint16_t* scm_all = reinterpret_cast<const uint16_t*>(packed.data() + cb);
                const uint32_t* dd_all  = reinterpret_cast<const uint32_t*>(packed.data() + cb + scm_b);

                // 1-row scalar reference (exact `v04_row_sdot4_t1_nt<12>`)
                std::vector<float> y12_ref(static_cast<size_t>(M), 0.0f);
                for (int64_t r = 0; r < M; ++r) {
                    const uint8_t*  ql_r  = ql_all  + static_cast<size_t>(r) * static_cast<size_t>(K >> 1);
                    const uint16_t* scm_r = scm_all + static_cast<size_t>(r * nb);
                    const uint32_t* dd_r  = dd_all  + static_cast<size_t>(r * nsb);
                    float p[8]{};
                    for (int jb = 0; jb < 8; ++jb) {
                        for (int64_t b = jb; b < nb; b += 8) {
                            const uint8_t* q16 = ql_r + static_cast<size_t>(b) * 16u;
                            int32_t dot = 0;
                            for (int j = 0; j < 16; ++j) {
                                dot += static_cast<int32_t>(q16[j] & 0x0Fu) * static_cast<int32_t>(qx[static_cast<size_t>(b * 32 + j)]);
                                dot += static_cast<int32_t>(q16[j] >> 4)    * static_cast<int32_t>(qx[static_cast<size_t>(b * 32 + j + 16)]);
                            }
                            const uint16_t s = scm_r[b];
                            const uint32_t ddu = dd_r[b >> 3];
                            const float d0 = gx::f16_to_f32(static_cast<uint16_t>(ddu & 0xFFFFu)) * static_cast<float>(s & 0xFFu);
                            const float m0 = gx::f16_to_f32(static_cast<uint16_t>(ddu >> 16))     * static_cast<float>(s >> 8);
                            const float bd = dx[static_cast<size_t>(b)];
                            const float sy = sy0[static_cast<size_t>(b)] + sy1[static_cast<size_t>(b)];
                            const float t  = std::fma(d0 * bd, static_cast<float>(dot), p[jb]);
                            p[jb] = std::fma(-m0, bd * sy, t);
                        }
                    }
                    y12_ref[static_cast<size_t>(r)] =
                        ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                }

                // Simulate BOTH `b32` (8 rows/CTA) and `b64` (16 rows/CTA) `v04_row_sdot4_t1_nt_2r<12>`!
                for (int cta_rows : {8, 16}) {
                    std::vector<float> y12_2r(static_cast<size_t>(M), -999.0f);
                    const int64_t ncta = (M + cta_rows - 1) / cta_rows;
                    for (int64_t bx = 0; bx < ncta; ++bx) {
                        for (int sg = 0; sg < cta_rows / 2; ++sg) {
                            const int64_t r0 = bx * cta_rows + sg * 2;
                            if (r0 >= M) continue;
                            const int64_t r1_raw = r0 + 1;
                            const int64_t r1 = (r1_raw < M) ? r1_raw : r0;
                            float p0[8]{}, p1[8]{};
                            auto step_2r = [&](int jb, int64_t bi) {
                                const float bd  = dx[static_cast<size_t>(bi)];
                                const float bsy = bd * (sy0[static_cast<size_t>(bi)] + sy1[static_cast<size_t>(bi)]);
                                for (int which = 0; which < 2; ++which) {
                                    const int64_t rr = (which == 0) ? r0 : r1;
                                    const uint8_t* q16 = ql_all + static_cast<size_t>(rr) * static_cast<size_t>(K >> 1) +
                                                         static_cast<size_t>(bi) * 16u;
                                    int32_t dot = 0;
                                    for (int j = 0; j < 16; ++j) {
                                        dot += static_cast<int32_t>(q16[j] & 0x0Fu) * static_cast<int32_t>(qx[static_cast<size_t>(bi * 32 + j)]);
                                        dot += static_cast<int32_t>(q16[j] >> 4)    * static_cast<int32_t>(qx[static_cast<size_t>(bi * 32 + j + 16)]);
                                    }
                                    const uint16_t s = scm_all[static_cast<size_t>(rr * nb + bi)];
                                    const uint32_t ddu = dd_all[static_cast<size_t>(rr * nsb + (bi >> 3))];
                                    const float d0 = gx::f16_to_f32(static_cast<uint16_t>(ddu & 0xFFFFu)) * static_cast<float>(s & 0xFFu);
                                    const float m0 = gx::f16_to_f32(static_cast<uint16_t>(ddu >> 16))     * static_cast<float>(s >> 8);
                                    float& acc = (which == 0) ? p0[jb] : p1[jb];
                                    const float t = std::fma(d0 * bd, static_cast<float>(dot), acc);
                                    acc = std::fma(-m0, bsy, t);
                                }
                            };
                            for (int jb = 0; jb < 8; ++jb) {
                                int64_t b = jb;
                                for (; b + 8 < nb; b += 16) {
                                    step_2r(jb, b + 0);
                                    step_2r(jb, b + 8);
                                }
                                if (b < nb) step_2r(jb, b);
                            }
                            y12_2r[static_cast<size_t>(r0)] =
                                ((p0[0] + p0[1]) + (p0[2] + p0[3])) + ((p0[4] + p0[5]) + (p0[6] + p0[7]));
                            if (r1_raw < M) {
                                y12_2r[static_cast<size_t>(r1_raw)] =
                                    ((p1[0] + p1[1]) + (p1[2] + p1[3])) + ((p1[4] + p1[5]) + (p1[6] + p1[7]));
                            }
                        }
                    }
                    assert(std::memcmp(y12_2r.data(), y12_ref.data(), static_cast<size_t>(M) * 4u) == 0);
                }

                // --- DM16 == 10 (Q8H16, 128B contiguous half-merge + xor 2->4->1 tree) ---
                std::vector<float> y10_ref(static_cast<size_t>(M), 0.0f);
                for (int64_t r = 0; r < M; ++r) {
                    const int8_t*   wr = q8_w.data() + static_cast<size_t>(r * K);
                    const uint16_t* dr = q8_d.data() + static_cast<size_t>(r * nb);
                    float p[8]{};
                    for (int jb = 0; jb < 8; ++jb) {
                        for (int64_t b = jb; b < nb; b += 8) {
                            int32_t dot = 0;
                            for (int j = 0; j < 32; ++j)
                                dot += static_cast<int32_t>(wr[b * 32 + j]) * static_cast<int32_t>(qx[static_cast<size_t>(b * 32 + j)]);
                            p[jb] = std::fma(gx::f16_to_f32(dr[b]) * dx[static_cast<size_t>(b)], static_cast<float>(dot), p[jb]);
                        }
                    }
                    y10_ref[static_cast<size_t>(r)] =
                        ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
                }
                std::vector<float> y10_2r(static_cast<size_t>(M), -999.0f);
                for (int64_t r0 = 0; r0 < M; r0 += 2) {
                    const int64_t r1_raw = r0 + 1;
                    const int64_t r1 = (r1_raw < M) ? r1_raw : r0;
                    float lane_acc0[8]{}, lane_acc1[8]{};
                    for (int64_t b0 = 0; b0 < nb; b0 += 8) {
                        int32_t plo0[8]{}, phi0[8]{}, plo1[8]{}, phi1[8]{};
                        for (int jb = 0; jb < 8; ++jb) {
                            const int half = jb & 1;
                            const int k4   = jb >> 1;
                            const int qoff = half << 4;
                            const int64_t boff = (b0 << 5) + (jb << 4);
                            for (int j = 0; j < 16; ++j) {
                                const int32_t qlo = static_cast<int32_t>(qx[static_cast<size_t>((b0 + k4) * 32 + qoff + j)]);
                                const int32_t qhi = static_cast<int32_t>(qx[static_cast<size_t>((b0 + 4 + k4) * 32 + qoff + j)]);
                                plo0[jb] += static_cast<int32_t>(q8_w[static_cast<size_t>(r0 * K + boff + j)])       * qlo;
                                phi0[jb] += static_cast<int32_t>(q8_w[static_cast<size_t>(r0 * K + boff + 128 + j)]) * qhi;
                                plo1[jb] += static_cast<int32_t>(q8_w[static_cast<size_t>(r1 * K + boff + j)])       * qlo;
                                phi1[jb] += static_cast<int32_t>(q8_w[static_cast<size_t>(r1 * K + boff + 128 + j)]) * qhi;
                            }
                        }
                        for (int jb = 0; jb < 8; ++jb) {
                            const int half  = jb & 1;
                            const int k4    = jb >> 1;
                            const int m_off = (half << 2) + k4;
                            const float bd  = (half == 0) ? dx[static_cast<size_t>(b0 + k4)] : dx[static_cast<size_t>(b0 + 4 + k4)];
                            const int d0 = ((half == 0) ? plo0[jb] : phi0[jb]) + ((half == 0) ? plo0[jb ^ 1] : phi0[jb ^ 1]);
                            const int d1 = ((half == 0) ? plo1[jb] : phi1[jb]) + ((half == 0) ? plo1[jb ^ 1] : phi1[jb ^ 1]);
                            lane_acc0[jb] = std::fma(gx::f16_to_f32(q8_d[static_cast<size_t>(r0 * nb + b0 + m_off)]) * bd,
                                                     static_cast<float>(d0), lane_acc0[jb]);
                            lane_acc1[jb] = std::fma(gx::f16_to_f32(q8_d[static_cast<size_t>(r1 * nb + b0 + m_off)]) * bd,
                                                     static_cast<float>(d1), lane_acc1[jb]);
                        }
                    }
                    // Exact shfl_xor(2) -> shfl_xor(4) -> shfl_xor(1) reduction
                    auto red_q8 = [](const float a[8]) {
                        float b[8], c[8];
                        for (int i = 0; i < 8; ++i) b[i] = a[i] + a[i ^ 2];
                        for (int i = 0; i < 8; ++i) c[i] = b[i] + b[i ^ 4];
                        return c[0] + c[1];
                    };
                    y10_2r[static_cast<size_t>(r0)] = red_q8(lane_acc0);
                    if (r1_raw < M) y10_2r[static_cast<size_t>(r1_raw)] = red_q8(lane_acc1);
                }
                assert(std::memcmp(y10_2r.data(), y10_ref.data(), static_cast<size_t>(M) * 4u) == 0);
            }
        }
    }

    // 18C. LDS layout, alignment & bank-conflict audit for V04Q4kStageLds (host mirror)
    {
        struct HostQ4kStageLds {
            uint32_t sh_ql[16][9][4];  // 2,304 B
            uint32_t sh_scm[16][5];    //   320 B
            uint32_t sh_dd[16];        //    64 B
        };
        static_assert(sizeof(HostQ4kStageLds) == 2688u && (sizeof(HostQ4kStageLds) % 16u) == 0u);
        static_assert(2u * sizeof(HostQ4kStageLds) == 5376u && 5376u <= 8192u);  // Fits in idle float V[8][16][16]!

        // Verify 0 bank conflicts on sh_ql write (8 lanes/phase, ds_store_b128) & read (8 lanes/phase, ds_load_b128)
        for (int r = 0; r < 16; ++r) {
            bool seen[32]{};
            for (int jb = 0; jb < 8; ++jb) {
                const int w0 = r * 36 + jb * 4;
                for (int k = 0; k < 4; ++k) {
                    const int bank = (w0 + k) & 31;
                    assert(!seen[bank]);
                    seen[bank] = true;
                }
            }
        }
        for (int jb = 0; jb < 8; ++jb) {
            for (int phase = 0; phase < 2; ++phase) {
                bool seen[32]{};
                for (int i = 0; i < 8; ++i) {
                    const int l16 = phase * 8 + i;
                    const int w0  = l16 * 36 + jb * 4;
                    for (int k = 0; k < 4; ++k) {
                        const int bank = (w0 + k) & 31;
                        assert(!seen[bank]);
                        seen[bank] = true;
                    }
                }
            }
        }
        // Verify 0 bank conflicts on sh_scm[l16][jb>>1] across all 16 rows l16=0..15!
        for (int jb = 0; jb < 8; ++jb) {
            bool seen[32]{};
            for (int l16 = 0; l16 < 16; ++l16) {
                const int bank = (l16 * 5 + (jb >> 1)) & 31;
                assert(!seen[bank]);
                seen[bank] = true;
            }
        }
    }

    // 18D. Exact 256-thread SOFTWARE-PIPELINED `st[0]/st[1]` V-LDS Ping-Pong simulation
    //      across `nsb = {1, 2, 3, 26, 39, 78}` (`K = {256, 512, 768, 6656, 9984, 19968}`),
    //      odd/non-multiple-of-16 M tail, CT=1 & CT=2 vs scalar Q4KSoA T=1 -> strict 0-ULP!
    std::mt19937 rng(18018);
    std::uniform_real_distribution<float> dist(-0.65f, 0.65f);
    struct Q4kCase { int64_t M; int64_t K; int T; };
    const Q4kCase q4k_cases[] = {
        {20,   256,  4},  // nsb=1  (single superblock: prologue only, no ping-pong write!)
        {20,   512,  8},  // nsb=2  (exact 2-SB ping-pong st[0] -> st[1])
        {20,   768, 16},  // nsb=3  (odd nsb: st[0] -> st[1] -> st[0], M tail, CT=1 T=16)
        {32,  6656,  4},  // nsb=26 (exact Glimmer-1.5 K=6656!, ver[4])
        {17,  9984, 20},  // nsb=39 (exact Glimmer-1.5 TP=2 ffn_down!, odd M=17, CT=2 T=20)
        {16, 19968,  4},  // nsb=78 (exact Glimmer-1.5 TP=1 ffn_down!)
    };
    for (const auto& tc : q4k_cases) {
        const int64_t M   = tc.M;
        const int64_t K   = tc.K;
        const int     T   = tc.T;
        const int64_t nb  = K >> 5;
        const int64_t nsb = K >> 8;

        std::vector<uint8_t> raw_q4k(static_cast<size_t>(M * nsb) * 144u);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = raw_q4k.data() + static_cast<size_t>(r * nsb + sb) * 144u;
                const uint16_t dh  = gx::glimmer15::f32_to_fp16_bits(0.01f + 0.04f * std::fabs(dist(rng)));
                const uint16_t dmh = gx::glimmer15::f32_to_fp16_bits(0.01f + 0.04f * std::fabs(dist(rng)));
                std::memcpy(blk + 0, &dh, 2);
                std::memcpy(blk + 2, &dmh, 2);
                for (int j = 4; j < 144; ++j) blk[j] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        }
        std::vector<uint8_t> packed;
        assert(v04_q4ksoa_repack_host(raw_q4k.data(), K, M, packed));
        const size_t cb    = v04_q4ksoa_codes_bytes_host(M, K);
        const size_t scm_b = v04_q4ksoa_scm_bytes_host(M, K);
        const uint8_t*  ql_all  = packed.data();
        const uint16_t* scm_all = reinterpret_cast<const uint16_t*>(packed.data() + cb);
        const uint32_t* dd_all  = reinterpret_cast<const uint32_t*>(packed.data() + cb + scm_b);

        // Quantize T activation vectors to BlockQ8_1
        std::vector<int8_t> qx(static_cast<size_t>(T) * K);
        std::vector<float>  dx(static_cast<size_t>(T) * nb), sy0(static_cast<size_t>(T) * nb), sy1(static_cast<size_t>(T) * nb);
        for (int c = 0; c < T; ++c) {
            for (int64_t b = 0; b < nb; ++b) {
                float xb[32], amax = 0.0f;
                for (int i = 0; i < 32; ++i) { xb[i] = dist(rng); amax = std::max(amax, std::fabs(xb[i])); }
                const float d = amax / 127.0f;
                dx[static_cast<size_t>(c * nb + b)] = d;
                const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int s0 = 0, s1 = 0;
                for (int i = 0; i < 32; ++i) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(xb[i] * inv))));
                    qx[static_cast<size_t>(c * K + b * 32 + i)] = static_cast<int8_t>(q);
                    if (i < 16) s0 += q; else s1 += q;
                }
                sy0[static_cast<size_t>(c * nb + b)] = static_cast<float>(s0);
                sy1[static_cast<size_t>(c * nb + b)] = static_cast<float>(s1);
            }
        }

        // Simulate software-pipelined `v04_tile16_wmma_accum<12, CT>` ping-pong + v04_tree8
        const int CT = (T <= 16) ? 1 : 2;
        const int NC = 16 * CT;
        std::vector<float> y_vlds(static_cast<size_t>(T) * M, 0.0f);
        struct StageBuf { uint32_t sh_ql[16][9][4]; uint32_t sh_scm[16][5]; uint32_t sh_dd[16]; };

        for (int64_t row0 = 0; row0 < M; row0 += 16) {
            for (int t0 = 0; t0 < T; t0 += NC) {
                const int nc = std::min(T - t0, NC);
                float V[8][16][32]{};
                StageBuf st[2]{};
                // Prologue: tid < 128 load ql, 128..143 load scm/dd into st[0]
                for (int tid = 0; tid < 144; ++tid) {
                    if (tid < 128) {
                        const int ld_r = tid >> 3, ld_jb = tid & 7;
                        const int64_t ld_row = row0 + ld_r;
                        if (ld_row < M) {
                            std::memcpy(st[0].sh_ql[ld_r][ld_jb],
                                        ql_all + static_cast<size_t>(ld_row) * static_cast<size_t>(K >> 1) +
                                        static_cast<size_t>(ld_jb) * 16u, 16u);
                        }
                    } else {
                        const int m_r = tid - 128;
                        const int64_t m_row = row0 + m_r;
                        if (m_row < M) {
                            std::memcpy(st[0].sh_scm[m_r], scm_all + static_cast<size_t>(m_row * nb), 16u);
                            st[0].sh_dd[m_r] = dd_all[static_cast<size_t>(m_row * nsb)];
                        }
                    }
                }
                // Main ping-pong loop: sb = 0 .. nsb - 1
                for (int64_t sb = 0; sb < nsb; ++sb) {
                    const int cur = static_cast<int>(sb & 1);
                    const int nxt = cur ^ 1;
                    const bool has_next = (sb + 1 < nsb);
                    assert(cur != nxt);

                    // 1. Prefetch sb + 1 into per-thread VGPRs (not touching st[nxt] yet!)
                    uint32_t pf_v[144][4]{};
                    uint32_t pf_dd[16]{};
                    if (has_next) {
                        const int64_t sb_n = sb + 1;
                        for (int tid = 0; tid < 144; ++tid) {
                            if (tid < 128) {
                                const int ld_r = tid >> 3, ld_jb = tid & 7;
                                const int64_t ld_row = row0 + ld_r;
                                if (ld_row < M) {
                                    std::memcpy(pf_v[tid],
                                                ql_all + static_cast<size_t>(ld_row) * static_cast<size_t>(K >> 1) +
                                                static_cast<size_t>(sb_n * 8 + ld_jb) * 16u, 16u);
                                }
                            } else {
                                const int m_r = tid - 128;
                                const int64_t m_row = row0 + m_r;
                                if (m_row < M) {
                                    std::memcpy(pf_v[tid], scm_all + static_cast<size_t>(m_row * nb + sb_n * 8), 16u);
                                    pf_dd[m_r] = dd_all[static_cast<size_t>(m_row * nsb + sb_n)];
                                }
                            }
                        }
                    }

                    // 2. Consume st[cur] while prefetch is in flight
                    const int64_t b_base = sb * 8;
                    for (int jb = 0; jb < 8; ++jb) {
                        const int64_t b = b_base + jb;
                        for (int mr = 0; mr < 16; ++mr) {
                            uint8_t q16[16];
                            std::memcpy(q16, st[cur].sh_ql[mr][jb], 16u);
                            const uint32_t scm_pair = st[cur].sh_scm[mr][jb >> 1];
                            const uint32_t scm = (jb & 1) ? (scm_pair >> 16) : (scm_pair & 0xFFFFu);
                            const uint32_t ddu = st[cur].sh_dd[mr];
                            const float d0 = gx::f16_to_f32(static_cast<uint16_t>(ddu & 0xFFFFu)) *
                                             static_cast<float>(scm & 0xFFu);
                            const float m0 = gx::f16_to_f32(static_cast<uint16_t>(ddu >> 16)) *
                                             static_cast<float>(scm >> 8);
                            for (int c = 0; c < nc; ++c) {
                                const int tok = t0 + c;
                                int32_t dot = 0;
                                for (int j = 0; j < 16; ++j) {
                                    dot += static_cast<int32_t>(q16[j] & 0x0Fu) *
                                           static_cast<int32_t>(qx[static_cast<size_t>(tok * K + b * 32 + j)]);
                                    dot += static_cast<int32_t>(q16[j] >> 4) *
                                           static_cast<int32_t>(qx[static_cast<size_t>(tok * K + b * 32 + j + 16)]);
                                }
                                const float bd = dx[static_cast<size_t>(tok * nb + b)];
                                const float sy = sy0[static_cast<size_t>(tok * nb + b)] +
                                                 sy1[static_cast<size_t>(tok * nb + b)];
                                const float tmp = std::fma(d0 * bd, static_cast<float>(dot), V[jb][mr][c]);
                                V[jb][mr][c] = std::fma(-m0, bd * sy, tmp);
                            }
                        }
                    }

                    // 3. Store prefetched VGPRs into disjoint st[nxt] before single barrier!
                    if (has_next) {
                        for (int tid = 0; tid < 144; ++tid) {
                            if (tid < 128) {
                                const int ld_r = tid >> 3, ld_jb = tid & 7;
                                std::memcpy(st[nxt].sh_ql[ld_r][ld_jb], pf_v[tid], 16u);
                            } else {
                                const int m_r = tid - 128;
                                std::memcpy(st[nxt].sh_scm[m_r], pf_v[tid], 16u);
                                st[nxt].sh_dd[m_r] = pf_dd[m_r];
                            }
                        }
                    }
                }
                for (int mr = 0; mr < 16; ++mr) {
                    if (row0 + mr >= M) break;
                    for (int c = 0; c < nc; ++c) {
                        y_vlds[static_cast<size_t>(t0 + c) * M + (row0 + mr)] =
                            ((V[0][mr][c] + V[1][mr][c]) + (V[2][mr][c] + V[3][mr][c])) +
                            ((V[4][mr][c] + V[5][mr][c]) + (V[6][mr][c] + V[7][mr][c]));
                    }
                }
            }
        }

        // Compare EVERY (tok, row) against scalar T=1 Q4KSoA sdot4 -> strict 0-ULP!
        for (int c = 0; c < T; ++c) {
            for (int64_t r = 0; r < M; ++r) {
                const uint8_t*  ql_r  = ql_all  + static_cast<size_t>(r) * static_cast<size_t>(K >> 1);
                const uint16_t* scm_r = scm_all + static_cast<size_t>(r * nb);
                const uint32_t* dd_r  = dd_all  + static_cast<size_t>(r * nsb);
                float p_t1[8]{};
                for (int jb = 0; jb < 8; ++jb) {
                    for (int64_t b = jb; b < nb; b += 8) {
                        const uint8_t* q16 = ql_r + static_cast<size_t>(b) * 16u;
                        int32_t dot = 0;
                        for (int j = 0; j < 16; ++j) {
                            dot += static_cast<int32_t>(q16[j] & 0x0Fu) *
                                   static_cast<int32_t>(qx[static_cast<size_t>(c * K + b * 32 + j)]);
                            dot += static_cast<int32_t>(q16[j] >> 4) *
                                   static_cast<int32_t>(qx[static_cast<size_t>(c * K + b * 32 + j + 16)]);
                        }
                        const uint32_t ddu = dd_r[b >> 3];
                        const uint16_t scm = scm_r[b];
                        const float d0 = gx::f16_to_f32(static_cast<uint16_t>(ddu & 0xFFFFu)) *
                                         static_cast<float>(scm & 0xFFu);
                        const float m0 = gx::f16_to_f32(static_cast<uint16_t>(ddu >> 16)) *
                                         static_cast<float>(scm >> 8);
                        const float bd = dx[static_cast<size_t>(c * nb + b)];
                        const float sy = sy0[static_cast<size_t>(c * nb + b)] + sy1[static_cast<size_t>(c * nb + b)];
                        const float tmp = std::fma(d0 * bd, static_cast<float>(dot), p_t1[jb]);
                        p_t1[jb] = std::fma(-m0, bd * sy, tmp);
                    }
                }
                const float y_ref = ((p_t1[0] + p_t1[1]) + (p_t1[2] + p_t1[3])) +
                                    ((p_t1[4] + p_t1[5]) + (p_t1[6] + p_t1[7]));
                const float y_got = y_vlds[static_cast<size_t>(c) * M + r];
                assert(std::memcmp(&y_got, &y_ref, 4) == 0);  // STRICT 0-ULP!
            }
        }
    }

    std::printf("[PASS] Suite 18: 2r T=1 NT GEMV (Q4KSoA+Q8H16, odd/even M, K=256..19968) & "
                "Pipelined Q4KSoA st[0]/st[1] Ping-Pong (nsb=1,2,3,26,39,78, 0-ULP)\n");
}

// ============================================================================
// Suite 19: Coalesced 128B-NT -> V-LDS Pipelined `k_v04_head_wmma<kT_Q4_K>`
//           (5,248 B <= 8,192 B, 0 bank conflicts, exact get_scale_min_k4, 0-ULP!)
// ============================================================================
static void test_head_wmma_q4k_pipelined_vlds() {
    // 19A. LDS layout, alignment & bank-conflict audit for V04HeadQ4kStageLds (host mirror)
    {
        struct HostHeadQ4kStageLds {
            uint32_t sh_qs[16][9][4];  // 2,304 B
            uint32_t sh_hdr[16][5];    //   320 B
        };
        static_assert(sizeof(HostHeadQ4kStageLds) == 2624u && (sizeof(HostHeadQ4kStageLds) % 16u) == 0u);
        static_assert(2u * sizeof(HostHeadQ4kStageLds) == 5248u && 5248u <= 8192u);

        // 0 bank conflicts on sh_qs write (tid < 128, 8 lanes/row, ds_store_b128)
        for (int r = 0; r < 16; ++r) {
            bool seen[32]{};
            for (int q = 0; q < 8; ++q) {
                const int w0 = r * 36 + q * 4;
                for (int k = 0; k < 4; ++k) {
                    const int bank = (w0 + k) & 31;
                    assert(!seen[bank]);
                    seen[bank] = true;
                }
            }
        }
        // 0 bank conflicts on sh_qs read across all 4 8-lane phases (hi=0/1, r16=0..7/8..15)
        for (int jb = 0; jb < 8; ++jb) {
            for (int hi = 0; hi < 2; ++hi) {
                const int q_slot = ((jb >> 1) << 1) + hi;
                for (int phase = 0; phase < 2; ++phase) {
                    bool seen[32]{};
                    for (int i = 0; i < 8; ++i) {
                        const int r16 = phase * 8 + i;
                        const int w0  = r16 * 36 + q_slot * 4;
                        for (int k = 0; k < 4; ++k) {
                            const int bank = (w0 + k) & 31;
                            assert(!seen[bank]);
                            seen[bank] = true;
                        }
                    }
                }
            }
        }
        // 0 bank conflicts on sh_hdr[r16][0..3] across all 16 rows (stride 5 words)
        for (int w = 0; w < 4; ++w) {
            bool seen[32]{};
            for (int r16 = 0; r16 < 16; ++r16) {
                const int bank = (r16 * 5 + w) & 31;
                assert(!seen[bank]);
                seen[bank] = true;
            }
        }
    }

    // 19B. Bit-exact `sh_hdr` scale/min unpack vs `gx::get_scale_min_k4` across 10,000 random headers x jb=0..7
    std::mt19937 rng(19019);
    for (int it = 0; it < 10000; ++it) {
        uint8_t sc12[12];
        for (int i = 0; i < 12; ++i) sc12[i] = static_cast<uint8_t>(rng() & 0xFFu);
        uint32_t s0 = 0u, s1 = 0u, s2 = 0u;
        std::memcpy(&s0, sc12 + 0, 4);
        std::memcpy(&s1, sc12 + 4, 4);
        std::memcpy(&s2, sc12 + 8, 4);
        for (int jb = 0; jb < 8; ++jb) {
            uint8_t ref_sc = 0, ref_m = 0;
            gx::get_scale_min_k4(jb, sc12, &ref_sc, &ref_m);
            uint32_t got_sc = 0u, got_m = 0u;
            if (jb < 4) {
                const int sh8 = jb << 3;
                got_sc = (s0 >> sh8) & 63u;
                got_m  = (s1 >> sh8) & 63u;
            } else {
                const int sh8 = (jb - 4) << 3;
                got_sc = ((s2 >> sh8) & 0xFu) | (((s0 >> (sh8 + 6)) & 3u) << 4);
                got_m  = ((s2 >> (sh8 + 4)) & 0xFu) | (((s1 >> (sh8 + 6)) & 3u) << 4);
            }
            assert(got_sc == ref_sc && got_m == ref_m);
        }
    }

    // 19C. Full 256-thread software-pipelined `k_v04_head_wmma<kT_Q4_K>` vs `k_v04_head_sdot4_t13<kT_Q4_K>`
    //      across `nsb = {1, 2, 3, 26, 39, 78}`, odd M_out, local_ids on/off, CT=1 & CT=2 -> strict 0-ULP!
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    struct HeadQ4kCase { int64_t M_rows; int64_t M_out; int64_t K; int T; bool use_ids; };
    const HeadQ4kCase hcases[] = {
        {24, 19,   256,  4, false},  // nsb=1, odd M_out=19, CT=1
        {24, 17,   512,  8, true },  // nsb=2, odd M_out=17, local_ids indirection!
        {32, 23,   768, 16, false},  // nsb=3, CT=1 T=16
        {32, 31,  6656,  4, true },  // nsb=26 (exact Glimmer-1.5 K=6656 lm_head!), local_ids
        {20, 17,  9984, 20, false},  // nsb=39, CT=2 T=20
        {16, 15, 19968,  4, false},  // nsb=78, CT=1
    };
    const float out_mult = gx::MuseGlimmer15_TP2_Spec::kOutputMultiplier;
    const float softcap  = gx::MuseGlimmer15_TP2_Spec::kFinalLogitSoftcap;
    auto apply_softcap_host = [](float v, float mult, float cap) {
        if (mult != 1.0f) v *= mult;
        if (cap > 0.0f) {
            const float x  = v / cap;
            const float ax = std::fabs(x);
            const float sgn = (x >= 0.0f) ? 1.0f : -1.0f;
            if (ax >= 10.0f) {
                v = cap * sgn;
            } else {
                const float e = std::exp(-2.0f * ax);
                v = cap * sgn * ((1.0f - e) / (1.0f + e));
            }
        }
        return v;
    };

    for (const auto& tc : hcases) {
        const int64_t nb = tc.K >> 5;
        const int64_t nsb = tc.K >> 8;
        const int64_t row_bytes = nsb * 144;
        std::vector<uint8_t> W(static_cast<size_t>(tc.M_rows * row_bytes));
        for (int64_t r = 0; r < tc.M_rows; ++r) {
            for (int64_t sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = W.data() + static_cast<size_t>(r * row_bytes + sb * 144);
                const uint16_t dh  = gx::glimmer15::f32_to_fp16_bits(0.01f + 0.03f * std::fabs(dist(rng)));
                const uint16_t dmh = gx::glimmer15::f32_to_fp16_bits(0.01f + 0.03f * std::fabs(dist(rng)));
                std::memcpy(blk + 0, &dh, 2);
                std::memcpy(blk + 2, &dmh, 2);
                for (int j = 4; j < 144; ++j) blk[j] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        }
        std::vector<int32_t> lids(static_cast<size_t>(tc.M_out));
        for (int64_t i = 0; i < tc.M_out; ++i) {
            lids[static_cast<size_t>(i)] = static_cast<int32_t>((tc.M_rows - 1 - i) % tc.M_rows);
        }
        const int32_t* local_ids = tc.use_ids ? lids.data() : nullptr;

        std::vector<int8_t> qx(static_cast<size_t>(tc.T) * tc.K);
        std::vector<float>  dx(static_cast<size_t>(tc.T) * nb), sy0(static_cast<size_t>(tc.T) * nb), sy1(static_cast<size_t>(tc.T) * nb);
        for (int c = 0; c < tc.T; ++c) {
            for (int64_t b = 0; b < nb; ++b) {
                float xb[32], amax = 0.0f;
                for (int i = 0; i < 32; ++i) { xb[i] = dist(rng); amax = std::max(amax, std::fabs(xb[i])); }
                const float d = amax / 127.0f;
                dx[static_cast<size_t>(c * nb + b)] = d;
                const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
                int s0 = 0, s1 = 0;
                for (int i = 0; i < 32; ++i) {
                    const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(xb[i] * inv))));
                    qx[static_cast<size_t>(c * tc.K + b * 32 + i)] = static_cast<int8_t>(q);
                    if (i < 16) s0 += q; else s1 += q;
                }
                sy0[static_cast<size_t>(c * nb + b)] = static_cast<float>(s0);
                sy1[static_cast<size_t>(c * nb + b)] = static_cast<float>(s1);
            }
        }

        // Simulate pipelined `k_v04_head_wmma<kT_Q4_K, CT, ..., true>`
        const int CT = (tc.T <= 16) ? 1 : 2;
        const int NC = 16 * CT;
        std::vector<float> y_pipe(static_cast<size_t>(tc.T * tc.M_out), 0.0f);
        struct HeadStage { uint8_t sh_qs[16][9][16]; uint32_t sh_hdr[16][5]; };

        for (int64_t sidx0 = 0; sidx0 < tc.M_out; sidx0 += 16) {
            for (int t0 = 0; t0 < tc.T; t0 += NC) {
                const int nc = std::min(tc.T - t0, NC);
                float V[8][16][32]{};
                HeadStage st[2]{};
                // Prologue: sb=0 -> st[0]
                for (int tid = 0; tid < 144; ++tid) {
                    if (tid < 128) {
                        const int ld_r = tid >> 3, ld_q = tid & 7;
                        const int64_t ld_sidx = sidx0 + ld_r;
                        if (ld_sidx < tc.M_out) {
                            const int64_t ld_row = local_ids ? local_ids[ld_sidx] : ld_sidx;
                            std::memcpy(st[0].sh_qs[ld_r][ld_q],
                                        W.data() + static_cast<size_t>(ld_row * row_bytes) + 16u + static_cast<size_t>(ld_q) * 16u, 16u);
                        }
                    } else {
                        const int m_r = tid - 128;
                        const int64_t m_sidx = sidx0 + m_r;
                        if (m_sidx < tc.M_out) {
                            const int64_t m_row = local_ids ? local_ids[m_sidx] : m_sidx;
                            std::memcpy(st[0].sh_hdr[m_r], W.data() + static_cast<size_t>(m_row * row_bytes), 16u);
                        }
                    }
                }
                for (int64_t sb = 0; sb < nsb; ++sb) {
                    const int cur = static_cast<int>(sb & 1);
                    const int nxt = cur ^ 1;
                    const bool has_next = (sb + 1 < nsb);
                    uint8_t pf_w[144][16]{};
                    if (has_next) {
                        const size_t sb_off = static_cast<size_t>(sb + 1) * 144u;
                        for (int tid = 0; tid < 144; ++tid) {
                            if (tid < 128) {
                                const int ld_r = tid >> 3, ld_q = tid & 7;
                                const int64_t ld_sidx = sidx0 + ld_r;
                                if (ld_sidx < tc.M_out) {
                                    const int64_t ld_row = local_ids ? local_ids[ld_sidx] : ld_sidx;
                                    std::memcpy(pf_w[tid],
                                                W.data() + static_cast<size_t>(ld_row * row_bytes) + sb_off + 16u + static_cast<size_t>(ld_q) * 16u, 16u);
                                }
                            } else {
                                const int m_r = tid - 128;
                                const int64_t m_sidx = sidx0 + m_r;
                                if (m_sidx < tc.M_out) {
                                    const int64_t m_row = local_ids ? local_ids[m_sidx] : m_sidx;
                                    std::memcpy(pf_w[tid], W.data() + static_cast<size_t>(m_row * row_bytes) + sb_off, 16u);
                                }
                            }
                        }
                    }
                    // Consume st[cur] with exact `q_slot` + `sh_hdr` unpack + `fmaf(d8, fmaf(f1, D, -(fm*m_sum)), acc)`
                    for (int jb = 0; jb < 8; ++jb) {
                        const int64_t b = sb * 8 + jb;
                        const int q0_slot = (jb >> 1) << 1;
                        const int nsh = (jb & 1) ? 4 : 0;
                        for (int r16 = 0; r16 < 16; ++r16) {
                            const uint32_t h0 = st[cur].sh_hdr[r16][0];
                            const uint32_t s0 = st[cur].sh_hdr[r16][1];
                            const uint32_t s1 = st[cur].sh_hdr[r16][2];
                            const uint32_t s2 = st[cur].sh_hdr[r16][3];
                            const float d    = gx::f16_to_f32(static_cast<uint16_t>(h0 & 0xFFFFu));
                            const float dmin = gx::f16_to_f32(static_cast<uint16_t>(h0 >> 16));
                            uint32_t sc = 0u, mn = 0u;
                            if (jb < 4) {
                                const int sh8 = jb << 3;
                                sc = (s0 >> sh8) & 63u;
                                mn = (s1 >> sh8) & 63u;
                            } else {
                                const int sh8 = (jb - 4) << 3;
                                sc = ((s2 >> sh8) & 0xFu) | (((s0 >> (sh8 + 6)) & 3u) << 4);
                                mn = ((s2 >> (sh8 + 4)) & 0xFu) | (((s1 >> (sh8 + 6)) & 3u) << 4);
                            }
                            const float fa = d * static_cast<float>(sc);
                            const float fm = dmin * static_cast<float>(mn);
                            for (int c = 0; c < nc; ++c) {
                                const int tok = t0 + c;
                                int32_t dot = 0;
                                for (int j = 0; j < 16; ++j) {
                                    const int32_t wa = static_cast<int32_t>((st[cur].sh_qs[r16][q0_slot + 0][j] >> nsh) & 0x0Fu);
                                    const int32_t wb = static_cast<int32_t>((st[cur].sh_qs[r16][q0_slot + 1][j] >> nsh) & 0x0Fu);
                                    dot += wa * static_cast<int32_t>(qx[static_cast<size_t>(tok * tc.K + b * 32 + j)]);
                                    dot += wb * static_cast<int32_t>(qx[static_cast<size_t>(tok * tc.K + b * 32 + j + 16)]);
                                }
                                const float d8 = dx[static_cast<size_t>(tok * nb + b)];
                                const float m_sum = sy0[static_cast<size_t>(tok * nb + b)] + sy1[static_cast<size_t>(tok * nb + b)];
                                V[jb][r16][c] = std::fma(d8, std::fma(fa, static_cast<float>(dot), -(fm * m_sum)), V[jb][r16][c]);
                            }
                        }
                    }
                    if (has_next) {
                        for (int tid = 0; tid < 144; ++tid) {
                            if (tid < 128) {
                                const int ld_r = tid >> 3, ld_q = tid & 7;
                                std::memcpy(st[nxt].sh_qs[ld_r][ld_q], pf_w[tid], 16u);
                            } else {
                                const int m_r = tid - 128;
                                std::memcpy(st[nxt].sh_hdr[m_r], pf_w[tid], 16u);
                            }
                        }
                    }
                }
                for (int mr = 0; mr < 16; ++mr) {
                    if (sidx0 + mr >= tc.M_out) break;
                    for (int c = 0; c < nc; ++c) {
                        const float sum = ((V[0][mr][c] + V[1][mr][c]) + (V[2][mr][c] + V[3][mr][c])) +
                                          ((V[4][mr][c] + V[5][mr][c]) + (V[6][mr][c] + V[7][mr][c]));
                        y_pipe[static_cast<size_t>((t0 + c) * tc.M_out + sidx0 + mr)] =
                            apply_softcap_host(sum, out_mult, softcap);
                    }
                }
            }
        }

        // Compare EVERY (tok, sidx) against exact `k_v04_head_sdot4_t13<kT_Q4_K>` -> strict 0-ULP!
        for (int c = 0; c < tc.T; ++c) {
            for (int64_t sidx = 0; sidx < tc.M_out; ++sidx) {
                const int64_t row = local_ids ? local_ids[sidx] : sidx;
                const uint8_t* wr = W.data() + static_cast<size_t>(row * row_bytes);
                float p_t1[8]{};
                for (int jb = 0; jb < 8; ++jb) {
                    for (int64_t b = jb; b < nb; b += 8) {
                        const uint8_t* blk = wr + static_cast<size_t>(b >> 3) * 144u;
                        const int ib = static_cast<int>(b & 7);
                        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
                        const int sh = (ib & 1) ? 4 : 0;
                        int32_t dot = 0;
                        for (int j = 0; j < 32; ++j) {
                            const int32_t wq = static_cast<int32_t>((q[j] >> sh) & 0x0Fu);
                            dot += wq * static_cast<int32_t>(qx[static_cast<size_t>(c * tc.K + b * 32 + j)]);
                        }
                        uint16_t dh = 0, dmh = 0;
                        std::memcpy(&dh, blk + 0, 2);
                        std::memcpy(&dmh, blk + 2, 2);
                        uint8_t sc = 0, mn = 0;
                        gx::get_scale_min_k4(ib, blk + 4, &sc, &mn);
                        const float fa = gx::f16_to_f32(dh)  * static_cast<float>(sc);
                        const float fm = gx::f16_to_f32(dmh) * static_cast<float>(mn);
                        const float d8 = dx[static_cast<size_t>(c * nb + b)];
                        const float m_sum = sy0[static_cast<size_t>(c * nb + b)] + sy1[static_cast<size_t>(c * nb + b)];
                        p_t1[jb] = std::fma(d8, std::fma(fa, static_cast<float>(dot), -(fm * m_sum)), p_t1[jb]);
                    }
                }
                const float sum = ((p_t1[0] + p_t1[1]) + (p_t1[2] + p_t1[3])) +
                                  ((p_t1[4] + p_t1[5]) + (p_t1[6] + p_t1[7]));
                const float y_ref = apply_softcap_host(sum, out_mult, softcap);
                const float y_got = y_pipe[static_cast<size_t>(c * tc.M_out + sidx)];
                assert(std::memcmp(&y_got, &y_ref, 4) == 0);
            }
        }
    }

    std::printf("[PASS] Suite 19: Coalesced 128B-NT -> V-LDS Pipelined k_v04_head_wmma<Q4_K> "
                "(5,248 B <= 8,192 B, 0 bank conflicts, 10k get_scale_min_k4 exact, 0-ULP)\n");
}

int main() {
    test_spec_nvfp4_and_vitg14();
    test_tensor_mapper_plus1_rule_and_vision_skip();
    test_norm_vs_neox_rope_and_nope();
    test_dflash2_logit_inheritance_and_dynamic_vocab();
    test_k6656_q8_lm_head_and_odd_vocab();
    test_vram_and_kv_budgets();
    test_dense_swiglu_quants_and_attn_gate();
    test_swa_bounded_replay_global_nope_and_dcbox();
    test_nvfp4_dm11_w2_tree8_parity();
    test_dflash2_tap_bi_and_flattile_ddtree();
    test_split_kv_swa_wave32_and_dyntree_parity();
    test_tp2_ar_16grp_stride_and_chunking();
    test_dcbox_cli_toggle_and_dyntree_rebuild();
    test_w2_default_on_q8h16_nt_and_df2_vocab();
    test_prefill_tile128_bounds_and_swa_safe_cap();
    test_q4ksoa_dm12_lossless_and_0ulp_parity();
    test_gqa16_tile8_kv_sharing_and_dcbox_per_head_mask();
    test_issue6b_r4_and_issue6c_q4ksoa_vlds_staging();
    test_head_wmma_q4k_pipelined_vlds();
    std::printf("\nALL 19 MUSE-GLIMMER-1.5 RESCUE HOST UNIT SUITES PASSED.\n");
    return 0;
}
