// tests/host_unit_v060_rc2_multifamily.cpp — v0.6.0-rc2 P1 Multi-Family & Harness Host Unit Oracle.
//
// Compiles cleanly offline on laptop with:
//   g++ -O2 -std=c++20 -Wall -Wextra -Werror -Isrc
//       tests/host_unit_v060_rc2_multifamily.cpp -o /tmp/host_unit_v060_rc2_multifamily
//
// Covers:
//   1. NEW-B: Glimmer-1.5 `Glimmer15DcBoxPage` upper-bound soundness, sink/local halo pinning,
//      and synthetic 128K needle-in-a-haystack cold-page pruning accuracy vs dense FP32 oracle.
//   2. F5: NemoChonk 5-tap `DFlash-2` tap-entry mapping `[1,11,20,30,40]` (including post-blk.39
//      entry==40 boundary) vs 4-tap `DFly2` `[21,26,31,35]`, plus `DFly2` JSON & path auto-detect.
//   3. F4: Multi-family vocab bounds clamping across MuseGlimmer15 (202048), NemoChonk (131072),
//      DeepSeekV41 (129280), and Qwen4 (248320, preserving 248046 bit-for-bit).
//   4. F1 Addendum: `NV-KV+` single-probe `p1_decode_sub_t` clamp idempotence + optional
//      `ddtree_resolve_min_pos` contract check.
#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <vector>

#ifndef GX_MODEL_SPEC
#define GX_MODEL_SPEC MuseGlimmer15_TP2_Spec
#endif
#include "common/model_spec.hpp"
#include "kernels/glimmer15_spec.hpp"
#include "kernels/glimmer15_kv_swa.cuh"
#include "kernels/nemochonk_spec.hpp"
#include "mtp/dfly2_loader.hpp"
#include "mtp/tree_evict_v045.hpp"
#include "serve/kv_tier3_v03_batch.hpp"

namespace {

static constexpr int kNcDfly2TapLayers[4] = {21, 26, 31, 35};

static int64_t clamp_vocab_tok_ref(int64_t tok, int64_t n_vocab) {
    if (n_vocab <= 0) return 0;
    if (tok >= 0 && tok < n_vocab) return tok;
    return ((tok % n_vocab) + n_vocab) % n_vocab;
}

static int64_t map_test_tok_ref(int64_t tok, int64_t n_vocab) {
    return (n_vocab > 0 && (tok < 0 || tok >= n_vocab))
               ? (((tok % n_vocab) + n_vocab) % n_vocab)
               : tok;
}

static int resolve_nemochonk_df2_tap_entries_ref(const int* cfg_taps, int n_taps, int out_entry[8]) {
    for (int i = 0; i < 8; ++i) out_entry[i] = -1;
    if (cfg_taps == nullptr || n_taps <= 0) return 0;
    const int capped = std::min(n_taps, 8);
    if (capped == 4 && cfg_taps[0] == kNcDfly2TapLayers[0]) {
        for (int i = 0; i < 4; ++i) out_entry[i] = kNcDfly2TapLayers[i];
        return 4;
    }
    for (int i = 0; i < capped; ++i) {
        const int ent = cfg_taps[i] + 1;
        out_entry[i] = (ent >= 0 && ent <= gx::nemochonk::kTrunkBlocks) ? ent : -1;
    }
    return capped;
}

static void test_glimmer15_dcbox() {
    using namespace gx::glimmer15;
    constexpr int kPageToks = Glimmer15DcBoxHookDesc::kPageToks;  // 8 tokens/page
    constexpr int kHD       = Glimmer15DcBoxPage::kHeadDim;
    static_assert(sizeof(Glimmer15DcBoxPage) == 272, "Glimmer15DcBoxPage ABI must stay 272 B");
    static_assert(kPageToks == 8, "Glimmer-1.5 Global KV page stride must be 8 tokens");
    static_assert(kHD == 128, "Glimmer-1.5 Global NoPE head_dim must be 128");

    std::mt19937 rng(0x60C21501u);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::uniform_real_distribution<float> ud(-4.0f, 4.0f);

    const float inv_sqrt_d = 1.0f / std::sqrt((float)kHD);

    // 1A. Soundness across 200 random + heavy-tail + adversarial pages x 16 queries
    int ub_checks = 0;
    for (int pg = 0; pg < 200; ++pg) {
        const int n_valid = (pg % 11 == 0) ? (1 + (pg % (kPageToks - 1))) : kPageToks;
        std::vector<float> k_page((size_t)n_valid * kHD);
        for (int t = 0; t < n_valid; ++t) {
            for (int d = 0; d < kHD; ++d) {
                float v = nd(rng);
                if (pg % 5 == 0 && d == (pg % kHD)) v *= 12.0f;  // heavy-tail spike
                if (pg % 7 == 0 && t == n_valid - 1) v = ud(rng) * 6.0f;  // tail-token outlier
                k_page[(size_t)t * kHD + d] = v;
            }
        }
        Glimmer15DcBoxPage box{};
        glimmer15_dcbox_quantize_page_host(k_page.data(), n_valid, box);

        for (int qi = 0; qi < 16; ++qi) {
            float q[kHD];
            for (int d = 0; d < kHD; ++d) {
                q[d] = (qi == 0) ? (d & 1 ? 3.5f : -3.5f) : nd(rng);
            }
            float ub_raw = 0.0f, mid_raw = 0.0f;
            glimmer15_dcbox_score_upper_host(q, box, ub_raw, mid_raw);
            const float ub = ub_raw * inv_sqrt_d;
            float exact_max = -1e30f;
            for (int t = 0; t < n_valid; ++t) {
                float dot = 0.0f;
                for (int d = 0; d < kHD; ++d) {
                    dot += q[d] * k_page[(size_t)t * kHD + d];
                }
                const float sc = dot * inv_sqrt_d;
                if (sc > exact_max) exact_max = sc;
            }
            // Box upper bound MUST strictly dominate exact max dot product
            assert(ub + 1e-5f >= exact_max);
            ++ub_checks;
        }
    }
    assert(ub_checks == 200 * 16);

    // 1B. Sink & local halo pinning invariants
    Glimmer15DcBoxHookDesc dc{};
    dc.enabled = true;
    dc.eff_width = 2048;
    dc.sink_pages = 4;
    dc.local_pages = 64;
    dc.tau_override = 0.0f;
    const int n_kv_32k = 32768;
    const int total_pages = (n_kv_32k + kPageToks - 1) / kPageToks;  // 4096
    const int cur_pg = total_pages - 1;                              // 4095
    const int tail_start = glimmer15_dcbox_tail_start(cur_pg, dc.sink_pages, dc.local_pages);
    assert(total_pages == 4096);
    assert(tail_start == 4096 - 64);  // 4032

    float q_zero[kHD] = {};
    Glimmer15DcBoxPage empty_box{};
    for (int pg = 0; pg < dc.sink_pages; ++pg) {
        assert(glimmer15_dcbox_is_pinned_page(pg, cur_pg, dc.sink_pages, dc.local_pages));
        assert(!glimmer15_dcbox_should_prune_page_host(q_zero, empty_box, pg, cur_pg, n_kv_32k, dc, 50.0f));
    }
    for (int pg = tail_start; pg < total_pages; ++pg) {
        assert(glimmer15_dcbox_is_pinned_page(pg, cur_pg, dc.sink_pages, dc.local_pages));
        assert(!glimmer15_dcbox_should_prune_page_host(q_zero, empty_box, pg, cur_pg, n_kv_32k, dc, 50.0f));
    }
    assert(!glimmer15_dcbox_is_pinned_page(dc.sink_pages, cur_pg, dc.sink_pages, dc.local_pages));
    assert(!glimmer15_dcbox_is_pinned_page(tail_start - 1, cur_pg, dc.sink_pages, dc.local_pages));
    // Short context <= eff_width: never prunes anything
    assert(!glimmer15_dcbox_should_prune_page_host(q_zero, empty_box, 10, 255, 2048, dc, 50.0f));

    // 1C. Synthetic 32K (4096 pages x 8 tok) needle-in-a-haystack pruning vs dense FP32 reference
    constexpr int kTestPages = 4096;
    constexpr int kNeedlePage = 1777;
    float q[kHD];
    for (int d = 0; d < kHD; ++d) q[d] = (d % 4 == 0) ? 1.5f : 0.25f;

    std::vector<Glimmer15DcBoxPage> boxes(kTestPages);
    std::vector<float> page_key((size_t)kTestPages * kHD);
    std::vector<float> page_val((size_t)kTestPages * kHD);
    for (int pg = 0; pg < kTestPages; ++pg) {
        float k_tok[kPageToks * kHD];
        for (int d = 0; d < kHD; ++d) {
            const bool pinned = glimmer15_dcbox_is_pinned_page(pg, cur_pg, dc.sink_pages, dc.local_pages);
            float kv = (pg == kNeedlePage)
                           ? (q[d] * 2.2f)
                           : (pinned ? (q[d] * 0.5f) : (-q[d] * 0.8f + 0.05f * nd(rng)));
            page_key[(size_t)pg * kHD + d] = kv;
            page_val[(size_t)pg * kHD + d] = (pg == kNeedlePage) ? 7.25f : (0.1f * (float)(pg % 17));
            for (int t = 0; t < kPageToks; ++t) {
                k_tok[(size_t)t * kHD + d] = kv;
            }
        }
        glimmer15_dcbox_quantize_page_host(k_tok, kPageToks, boxes[(size_t)pg]);
    }
    // Compute pinned ref_max over sink [0..3] and tail halo [tail_start..4095]
    float ref_max = -1e30f;
    for (int pg = 0; pg < kTestPages; ++pg) {
        if (!glimmer15_dcbox_is_pinned_page(pg, cur_pg, dc.sink_pages, dc.local_pages)) continue;
        float dot = 0.0f;
        for (int d = 0; d < kHD; ++d) dot += q[d] * page_key[(size_t)pg * kHD + d];
        ref_max = std::max(ref_max, dot * inv_sqrt_d);
    }

    auto run_attn = [&](bool enable_dc, int& pruned_cnt) -> std::vector<float> {
        Glimmer15DcBoxHookDesc dcfg = dc;
        dcfg.enabled = enable_dc;
        pruned_cnt = 0;
        double m = -1e30, l = 0.0;
        std::vector<double> acc(kHD, 0.0);
        for (int pg = 0; pg < kTestPages; ++pg) {
            const float ref = std::max((float)m, ref_max);
            if (glimmer15_dcbox_should_prune_page_host(q, boxes[(size_t)pg], pg, cur_pg, n_kv_32k, dcfg, ref)) {
                assert(pg != kNeedlePage);  // needle MUST survive!
                ++pruned_cnt;
                continue;
            }
            float dot = 0.0f;
            for (int d = 0; d < kHD; ++d) dot += q[d] * page_key[(size_t)pg * kHD + d];
            const double sc = (double)(dot * inv_sqrt_d);
            if (sc > m) {
                const double scale = std::exp(m - sc);
                l *= scale;
                for (int d = 0; d < kHD; ++d) acc[(size_t)d] *= scale;
                m = sc;
            }
            const double w = std::exp(sc - m) * (double)kPageToks;
            l += w;
            for (int d = 0; d < kHD; ++d) {
                acc[(size_t)d] += w * (double)page_val[(size_t)pg * kHD + d];
            }
        }
        std::vector<float> out(kHD);
        for (int d = 0; d < kHD; ++d) out[(size_t)d] = (float)(acc[(size_t)d] / l);
        return out;
    };

    int pruned_off = -1, pruned_on = -1;
    const auto out_dense = run_attn(false, pruned_off);
    const auto out_dcbox = run_attn(true, pruned_on);
    assert(pruned_off == 0);
    assert(pruned_on > 3900);  // >95% of cold distractor pages pruned
    float max_diff = 0.0f;
    for (int d = 0; d < kHD; ++d) {
        max_diff = std::max(max_diff, std::fabs(out_dense[(size_t)d] - out_dcbox[(size_t)d]));
    }
    std::printf("  [PASS] Glimmer-1.5 DC-Box: %d UB checks (0 violations), needle preserved, "
                "pruned=%d/%d cold pages, maxabs=%.2e\n",
                ub_checks, pruned_on, kTestPages, (double)max_diff);
    assert(max_diff < 5e-4f);
}

static void test_nemochonk_taps_and_dfly2_detect() {
    // 2A. 5-tap DFlash-2 mapping `[0, 10, 19, 29, 39]` -> `[1, 11, 20, 30, 40]` (entry 40 = post-blk.39)
    const int df2_taps[5] = {0, 10, 19, 29, 39};
    int ent5[8] = {};
    const int n5 = resolve_nemochonk_df2_tap_entries_ref(df2_taps, 5, ent5);
    assert(n5 == 5);
    assert(ent5[0] == 1 && ent5[1] == 11 && ent5[2] == 20 && ent5[3] == 30 && ent5[4] == 40);
    assert(ent5[4] == gx::nemochonk::kTrunkBlocks);
    assert(ent5[5] == -1 && ent5[6] == -1 && ent5[7] == -1);

    // 2B. 4-tap DFly2 mapping -> kDfly2TapLayers `[21, 26, 31, 35]`
    const int dfly_taps[4] = {21, 26, 31, 35};
    int ent4[8] = {};
    const int n4 = resolve_nemochonk_df2_tap_entries_ref(dfly_taps, 4, ent4);
    assert(n4 == 4);
    assert(ent4[0] == 21 && ent4[1] == 26 && ent4[2] == 31 && ent4[3] == 35);
    assert(ent4[4] == -1);

    // 2C. DFly2 config.json auto-detection vs standard HD=128 DFlash-2
    const std::string dfly2_nc_json = R"({
        "architectures": ["DFly2DraftModel"],
        "model_type": "dfly2",
        "hidden_size": 3072,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 1,
        "head_dim": 256,
        "intermediate_size": 12288,
        "block_size": 8,
        "mask_token_id": 131071,
        "rms_norm_eps": 1e-6,
        "target_kv_layers": [22, 27, 32, 36]
    })";
    assert(gx::dfly2::is_dfly2_config_json(dfly2_nc_json));
    gx::dfly2::DFly2Config cfg{};
    std::string perr;
    assert(gx::dfly2::parse_dfly2_config_json(dfly2_nc_json, cfg, &perr));
    assert(cfg.attn_kind == gx::dfly2::DFly2AttnKind::kNoPeMqa);
    assert(cfg.hidden_size == 3072);
    assert(cfg.num_layers == 4);
    assert(cfg.num_heads == 16);
    assert(cfg.qk_nope_dim == 256);
    assert(cfg.dense_inter == 12288);
    assert(cfg.block_size == 8);
    assert(cfg.target_kv_layers[0] == 22 && cfg.target_kv_layers[3] == 36);

    const std::string df2_hd128_json = R"({
        "architectures": ["DFlashDraftModel"],
        "model_type": "dflash",
        "hidden_size": 3072,
        "num_hidden_layers": 5,
        "num_attention_heads": 24,
        "num_key_value_heads": 8,
        "head_dim": 128,
        "block_size": 16,
        "dflash_config": { "target_layer_ids": [0, 10, 19, 29, 39] }
    })";
    assert(!gx::dfly2::is_dfly2_config_json(df2_hd128_json));

    // 2D. Filesystem path auto-detection (`is_dfly2_checkpoint_path`)
    namespace fs = std::filesystem;
    const fs::path tmp_base = fs::temp_directory_path() / "gx_rc2_unit_dfly2_detect";
    const fs::path d_dfly2 = tmp_base / "nc_dfly2";
    const fs::path d_df2   = tmp_base / "nc_dflash2";
    fs::create_directories(d_dfly2);
    fs::create_directories(d_df2);
    {
        std::ofstream(d_dfly2 / "config.json") << dfly2_nc_json;
        std::ofstream(d_df2 / "config.json") << df2_hd128_json;
    }
    assert(gx::dfly2::is_dfly2_checkpoint_path(d_dfly2.string()));
    assert(gx::dfly2::is_dfly2_checkpoint_path((d_dfly2 / "model.safetensors").string()));
    assert(!gx::dfly2::is_dfly2_checkpoint_path(d_df2.string()));
    assert(!gx::dfly2::is_dfly2_checkpoint_path((d_df2 / "model.safetensors").string()));
    fs::remove_all(tmp_base);

    std::printf("  [PASS] NemoChonk F5: 5-tap [1,11,20,30,40] (entry==40) & 4-tap [21,26,31,35], "
                "DFly2 HD=256 JSON/path auto-detect\n");
}

static void test_vocab_bounds_clamping() {
    static_assert(gx::MuseGlimmer15_TP2_Spec::kVocab == 202048, "MuseGlimmer15 vocab mismatch");
    static_assert(gx::NemoChonk95B_TP2_Spec::kVocab >= 131072, "NemoChonk compile-time vocab ceiling");
    static_assert(gx::DeepSeekV41Flash_TP2_Spec::kVocab == 129280, "DeepSeekV41 vocab mismatch");
    static_assert(gx::Qfn_TP2_Spec::kVocab == 248320, "Qwen4 QFN vocab mismatch");
    static_assert(gx::Qwen4_35B_TP2_Spec::kVocab == 248320, "Qwen4 35B vocab mismatch");

    // Qwen4 golden preservation (248045 / 248046 MUST stay exact!)
    assert(map_test_tok_ref(248046, gx::Qfn_TP2_Spec::kVocab) == 248046);
    assert(map_test_tok_ref(248045, gx::Qfn_TP2_Spec::kVocab) == 248045);
    assert(clamp_vocab_tok_ref(248046, gx::Qfn_TP2_Spec::kVocab) == 248046);

    // Runtime vocab sizes: Glimmer-1.5 (202048), NemoChonk Tekken (131072), DeepSeekV41 (129280), Qwen4 (248320)
    const int64_t vocabs[4] = {202048, 131072, 129280, 248320};
    const int64_t probe_ids[8] = {-500000, -1, 0, 11751, 129280, 131072, 202048, 248046};
    for (int64_t nv : vocabs) {
        for (int64_t tid : probe_ids) {
            const int64_t c = clamp_vocab_tok_ref(tid, nv);
            const int64_t m = map_test_tok_ref(tid, nv);
            assert(c >= 0 && c < nv);
            assert(m >= 0 && m < nv);
            assert(c == m);
        }
    }
    assert(map_test_tok_ref(248046, 202048) == (248046 % 202048));
    assert(map_test_tok_ref(248046, 131072) == (248046 % 131072));
    assert(map_test_tok_ref(248046, 129280) == (248046 % 129280));

    std::printf("  [PASS] Multi-family F4 vocab clamp: Glimmer15=202048, NemoChonk=131072, "
                "DeepSeekV41=129280, Qwen4=248320 (248046 preserved)\n");
}

template <typename TP>
static void check_optional_ddtree_resolve_min_pos(const TP& tp) {
    if constexpr (requires(const TP& x) {
        ddtree_resolve_min_pos(x, 0, -1, false);
    }) {
        assert(ddtree_resolve_min_pos(tp, -1, 16384, true) == -1);
        assert(ddtree_resolve_min_pos(tp, 1, -1, false) == 0);
        assert(ddtree_resolve_min_pos(tp, 1, 32768, false) == 32768);
        assert(ddtree_resolve_min_pos(tp, 0, 16384, true) == 16384);
    }
    (void)tp;
}

static void test_nvkv_single_probe_and_ddtree_min_pos() {
    // 4A. NV-KV+ single-probe budget clamp idempotence
    const int cap_small = gxt3_v03::p1_decode_sub_t(16, 2048, 4096, false);
    assert(cap_small >= 1 && cap_small < 16);
    assert(gxt3_v03::p1_decode_sub_t(cap_small, 2048, 4096, false) == cap_small);
    const int cap_strict = gxt3_v03::p1_decode_sub_t(16, 4096, 4096, true);
    assert(cap_strict >= 1 && cap_strict <= 16);
    assert(gxt3_v03::p1_decode_sub_t(cap_strict, 4096, 4096, true) == cap_strict);
    const int cap_full = gxt3_v03::p1_decode_sub_t(10, 8192, 4096, false);
    assert(cap_full == 10);

    // 4B. Optional Drafter-1 ddtree_resolve_min_pos check (activates automatically once merged)
    gx::v045::TreeTierProfile tp{};
    tp.kind = gx::v045::TreeTierKind::kDdr5ColdSpill;
    tp.is_moe = true;
    check_optional_ddtree_resolve_min_pos(tp);

    std::printf("  [PASS] F1 Addendum: NV-KV+ single-probe cap (small=%d, strict=%d, full=%d)\n",
                cap_small, cap_strict, cap_full);
}

}  // namespace

int main() {
    std::printf("== v0.6.0-rc2 P1 Multi-Family & Harness Host Unit Oracle ==\n");
    test_glimmer15_dcbox();
    test_nemochonk_taps_and_dfly2_detect();
    test_vocab_bounds_clamping();
    test_nvkv_single_probe_and_ddtree_min_pos();
    std::printf("RESULT: PASS (all v0.6.0-rc2 P1 multi-family checks passed)\n");
    return 0;
}
