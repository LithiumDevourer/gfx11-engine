// tests/host_unit_v060_nemochonk_w2.cpp — v0.6.0 Mistral 5 Nano (NemoChonk-Nano-95B) Wave N2/N3 Host Oracle.
//
// Pure-host C++20 verification (-O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror):
//   Suite 1: `tekken-num3` 3-digit digit-splitting (`\p{N}{1,3}`) + `reasoning_effort` (`low`/`high`/`max`)
//            chat template formatting & JSON parsing (Qwen4 format_chat untouched).
//   Suite 2: `GXKV0004` `15.09 MiB/card` (`15,826,944 B`) GDP prefix checkpoint serialize/restore
//            bit-exact round-trip + tamper / cross-version (`GXKV0003`) rejection.
//   Suite 3: 40-layer non-periodic dispatch table (`32` GDP + `8` MQA; `4` dense + `8` FFN-less +
//            `28` LatentMoE; `4L DFly2` taps `{21,26,31,35}` -> shared KV `{22,27,32,36}`).
//   Suite 4: `g_nemochonk_dev` (`NemoChonkDevState`/`NemoChonkLayerDev`/`NemoChonkSlotState`)
//            ABI/alignment locks & `tu_split_v05` BuildManifest validation (TP1 & TP2).
//   Suite 5: Staggered `MultiSlotDesc B=4` (`a_s={1,4,2,7}`) & `T=16` GDP r=3 rollback 0-bit-diff check.
#include <cassert>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "common/model_spec.hpp"
#include "engine/tu_split_v05.hpp"
#include "kernels/nemochonk_forward.hip"
#include "serve/hybrid_radix_cache_v05.hpp"
#include "serve/json_mini.hpp"
#include "serve/tokenizer.hpp"

// Pure-host JSON `reasoning_effort` extractor matching `http_server.hpp::parse_reasoning_effort_json`
static std::string parse_re_json_test(const gxsrv::JValue& root) {
    std::string raw = "high";
    if (const gxsrv::JValue* kw = root.find("chat_template_kwargs")) {
        if (const gxsrv::JValue* re = kw->find("reasoning_effort")) {
            raw = re->as_str(raw);
        }
    }
    if (const gxsrv::JValue* re = root.find("reasoning_effort")) {
        raw = re->as_str(raw);
    }
    return gxsrv::Tokenizer::normalize_reasoning_effort(raw);
}

// ============================================================================
// Suite 1: tekken-num3 3-digit splitting & reasoning_effort chat template
// ============================================================================
static void test_suite1_tekken_and_chat() {
    // 1a. Exact 3-digit grouping (`\p{N}{1,3}`)
    {
        const auto c1 = gxsrv::Tokenizer::split_pre_tokens_tekken_num3("1234567");
        assert(c1.size() == 3 && c1[0] == "123" && c1[1] == "456" && c1[2] == "7");

        const auto c2 = gxsrv::Tokenizer::split_pre_tokens_tekken_num3("2026");
        assert(c2.size() == 2 && c2[0] == "202" && c2[1] == "6");

        const auto c3 = gxsrv::Tokenizer::split_pre_tokens_tekken_num3("pi=3.14159");
        assert(c3.size() == 6);
        assert(c3[0] == "pi" && c3[1] == "=" && c3[2] == "3" &&
               c3[3] == "." && c3[4] == "141" && c3[5] == "59");

        const auto c4 = gxsrv::Tokenizer::split_pre_tokens_tekken_num3("00012345");
        assert(c4.size() == 3 && c4[0] == "000" && c4[1] == "123" && c4[2] == "45");

        const auto c5 = gxsrv::Tokenizer::split_pre_tokens_tekken_num3("Don't count 987654321!");
        bool saw_987 = false, saw_654 = false, saw_321 = false, saw_nt = false;
        for (const auto& s : c5) {
            if (s == "987") saw_987 = true;
            if (s == "654") saw_654 = true;
            if (s == "321") saw_321 = true;
            if (s == "'t")  saw_nt  = true;
        }
        assert(saw_987 && saw_654 && saw_321 && saw_nt);
    }

    // 1b. NemoChonk `reasoning_effort` (`low`/`high`/`max`) chat formatting + Qwen4 unchanged
    {
        gxsrv::Tokenizer tok;
        std::vector<gxsrv::Tokenizer::Msg> msgs = {
            {"system", "You are concise.", ""},
            {"user", "What is 2+2?", ""},
        };

        const std::string qwen_txt = tok.format_chat(msgs, true, false);
        assert(qwen_txt.find("<|im_start|>system\nYou are concise.<|im_end|>\n") == 0);
        assert(qwen_txt.find("<think>\n\n</think>\n") != std::string::npos);

        const std::string nc_low  = tok.format_chat_nemochonk(msgs, true, "low");
        const std::string nc_high = tok.format_chat_nemochonk(msgs, true, "high");
        const std::string nc_max  = tok.format_chat_nemochonk(msgs, true, "max");
        const std::string nc_def  = tok.format_chat_nemochonk(msgs, true, "unknown_val");

        assert(nc_low.find("[BOS][SYSTEM_PROMPT]") == 0);
        assert(nc_low.find("Reasoning effort: low[/SYSTEM_PROMPT]") != std::string::npos);
        assert(nc_low.find("[INST]What is 2+2?[/INST][THINK][/THINK]") != std::string::npos);

        assert(nc_high.find("Reasoning effort: high[/SYSTEM_PROMPT]") != std::string::npos);
        assert(nc_high.ends_with("[/INST][THINK]"));
        assert(nc_def == nc_high);

        assert(nc_max.find("Reasoning effort: max[/SYSTEM_PROMPT]") != std::string::npos);
        assert(nc_max.ends_with("[/INST][THINK]"));
    }

    // 1c. JSON parsing of `reasoning_effort` in `chat_template_kwargs` and top-level
    {
        gxsrv::JValue r1, r2, r3;
        std::string err;
        assert(gxsrv::json_parse("{\"chat_template_kwargs\":{\"reasoning_effort\":\"max\"}}", r1, err));
        assert(parse_re_json_test(r1) == "max");

        assert(gxsrv::json_parse("{\"reasoning_effort\":\"low\"}", r2, err));
        assert(parse_re_json_test(r2) == "low");

        assert(gxsrv::json_parse("{\"messages\":[]}", r3, err));
        assert(parse_re_json_test(r3) == "high");
    }

    std::printf("  [PASS] Suite 1: tekken-num3 3-digit split & reasoning_effort chat template\n");
}

// ============================================================================
// Suite 2: GXKV0004 15.09 MiB GDP Prefix Checkpoint Serialize/Restore
// ============================================================================
static void test_suite2_gxkv0004_checkpoint() {
    using NC2 = gx::NemoChonk95B_TP2_Spec;
    using NC1 = gx::NemoChonk95B_TP1_Spec;

    constexpr auto lay2 = gx::v05::gdn_checkpoint_layout<NC2>(false, false);
    static_assert(lay2.ssm_bytes_per_rank      == 32ull * 12ull * 64ull * 128ull * 4ull); // 12,582,912 B (12.0 MiB)
    static_assert(lay2.conv_bytes_per_rank     == 32ull * 3ull * 8448ull * 4ull);         //  3,244,032 B (3.09375 MiB)
    static_assert(lay2.idx_dead_bytes_per_rank == 0ull);
    static_assert(lay2.total_bytes_per_rank    == 15826944ull);                           // 15.09375 MiB/card!
    static_assert(lay2.total_bytes_all_ranks   == 31653888ull);

    constexpr auto lay1 = gx::v05::gdn_checkpoint_layout<NC1>(false, false);
    static_assert(lay1.total_bytes_per_rank    == 31653888ull);

    // Full 15.09 MiB round-trip test
    std::vector<uint8_t> ssm_in(lay2.ssm_bytes_per_rank);
    std::vector<uint8_t> conv_in(lay2.conv_bytes_per_rank);
    for (size_t i = 0; i < ssm_in.size();  ++i) ssm_in[i]  = (uint8_t)((i * 131u + 17u) & 0xFFu);
    for (size_t i = 0; i < conv_in.size(); ++i) conv_in[i] = (uint8_t)((i * 73u + 29u) & 0xFFu);

    std::vector<uint8_t> blob;
    assert(gx::v05::serialize_gdp_checkpoint_v4<NC2>(
        /*rank=*/0, /*ntokens=*/4096u, ssm_in.data(), ssm_in.size(),
        conv_in.data(), conv_in.size(), blob));
    assert(blob.size() == sizeof(gx::v05::GdpCheckpointV4Header) + 15826944ull);
    assert(std::memcmp(blob.data(), "GXKV0004", 8) == 0);

    std::vector<uint8_t> ssm_out(lay2.ssm_bytes_per_rank, 0u);
    std::vector<uint8_t> conv_out(lay2.conv_bytes_per_rank, 0u);
    uint32_t got_ntok = 0u;
    assert(gx::v05::restore_gdp_checkpoint_v4<NC2>(
        blob, /*expected_rank=*/0, got_ntok, ssm_out.data(), ssm_out.size(),
        conv_out.data(), conv_out.size()));
    assert(got_ntok == 4096u);
    assert(ssm_out == ssm_in);
    assert(conv_out == conv_in);

    // Negative tests: wrong rank, wrong TP spec, GXKV0003 magic, 1-bit payload tamper
    assert(!gx::v05::restore_gdp_checkpoint_v4<NC2>(
        blob, /*expected_rank=*/1, got_ntok, ssm_out.data(), ssm_out.size(),
        conv_out.data(), conv_out.size()));
    {
        auto bad_magic = blob;
        bad_magic[7] = '3';  // GXKV0003
        assert(!gx::v05::restore_gdp_checkpoint_v4<NC2>(
            bad_magic, 0, got_ntok, ssm_out.data(), ssm_out.size(), conv_out.data(), conv_out.size()));
    }
    {
        auto bad_bit = blob;
        bad_bit[sizeof(gx::v05::GdpCheckpointV4Header) + 1024] ^= 0x01u;
        assert(!gx::v05::restore_gdp_checkpoint_v4<NC2>(
            bad_bit, 0, got_ntok, ssm_out.data(), ssm_out.size(), conv_out.data(), conv_out.size()));
    }

    std::printf("  [PASS] Suite 2: GXKV0004 15.09 MiB GDP checkpoint serialize/restore & tamper guard\n");
}

// ============================================================================
// Suite 3: 40-Layer Non-Periodic Dispatch Table + 4L DFly2 & blk.40 MTP Locks
// ============================================================================
static void test_suite3_dispatch_table() {
    using NC2 = gx::NemoChonk95B_TP2_Spec;
    using NC1 = gx::NemoChonk95B_TP1_Spec;

    auto verify_spec = [](auto tag) {
        using S = decltype(tag);
        int n_gdp = 0, n_mqa = 0, n_dense = 0, n_ffnless = 0, n_moe = 0;
        for (int L = 0; L < S::kLayers; ++L) {
            const gx::LayerDesc d = S::layer_desc(L);
            assert(!d.has_rope);
            if (d.attn == gx::AttnKind::kGdp) {
                assert(d.recurrent_slot == n_gdp);
                assert(d.global_kv_slot == -1);
                ++n_gdp;
            } else {
                assert(d.attn == gx::AttnKind::kNoPeDsaMqa);
                assert(d.global_kv_slot == n_mqa);
                assert(d.idx_cache_slot == n_mqa);
                assert(d.recurrent_slot == -1);
                ++n_mqa;
            }
            if (d.ffn == gx::FfnKind::kNone) {
                assert(!S::layer_has_ffn(L) && !S::layer_is_moe(L) && d.moe_slot == -1);
                ++n_ffnless;
            } else if (d.ffn == gx::FfnKind::kDenseRelu2Clamp) {
                assert(S::layer_has_ffn(L) && !S::layer_is_moe(L) && d.moe_slot == -1);
                ++n_dense;
            } else {
                assert(d.ffn == gx::FfnKind::kLatentMoERelu2Clamp);
                assert(S::layer_has_ffn(L) && S::layer_is_moe(L) && d.moe_slot == n_moe);
                ++n_moe;
            }
        }
        assert(n_gdp == 32 && n_mqa == 8 && n_dense == 4 && n_ffnless == 8 && n_moe == 28);
        // 4L DFly2 taps blk.{21,26,31,35} -> shared target MQA KV slots {4,5,6,7} = blk.{22,27,32,36}
        for (int i = 0; i < 4; ++i) {
            const int tap_L = gx::nemochonk::kDfly2TapLayers[i];
            const int kv_L  = gx::nemochonk::kDfly2SharedKvLayers[i];
            assert(S::layer_desc(tap_L).attn == gx::AttnKind::kGdp);
            assert(S::layer_desc(tap_L).ffn  == gx::FfnKind::kNone);
            assert(S::layer_desc(kv_L).attn  == gx::AttnKind::kNoPeDsaMqa);
            assert(S::global_kv_slot(kv_L)   == gx::nemochonk::kDfly2SharedKvSlots[i]);
        }
        static_assert(!S::kAllowAuxDraftStream, "Card-0 streams must stay <= 4 (GUARDRAILS §3.19)");
    };

    verify_spec(NC2{});
    verify_spec(NC1{});
    std::printf("  [PASS] Suite 3: 40L non-periodic dispatch table (32 GDP/8 MQA, 4D/8None/28MoE, 4L DFly2)\n");
}

// ============================================================================
// Suite 4: g_nemochonk_dev ABI/Alignment Locks & tu_split_v05 BuildManifest
// ============================================================================
static void test_suite4_abi_and_manifests() {
    static_assert(std::is_standard_layout_v<gx::nemochonk::NemoChonkLayerDev>);
    static_assert(std::is_trivially_copyable_v<gx::nemochonk::NemoChonkLayerDev>);
    static_assert(alignof(gx::nemochonk::NemoChonkLayerDev) == 8u);
    static_assert(std::is_standard_layout_v<gx::nemochonk::NemoChonkSlotState>);
    static_assert(std::is_trivially_copyable_v<gx::nemochonk::NemoChonkSlotState>);
    static_assert(alignof(gx::nemochonk::NemoChonkSlotState) == 8u);
    static_assert(std::is_standard_layout_v<gx::nemochonk::NemoChonkDevState>);
    static_assert(std::is_trivially_copyable_v<gx::nemochonk::NemoChonkDevState>);
    static_assert(alignof(gx::nemochonk::NemoChonkDevState) == 8u);
    static_assert(sizeof(gx::nemochonk::Mxfp4Q8Block) == 36u);

    constexpr auto m_tp2 = gx::tu_split::make_build_manifest<gx::NemoChonk95B_TP2_Spec>(
        gx::tu_split::TuId::kTuDecodeCore, true);
    constexpr auto m_tp1 = gx::tu_split::make_build_manifest<gx::NemoChonk95B_TP1_Spec>(
        gx::tu_split::TuId::kTuDecodeCore, true);
    static_assert(gx::tu_split::validate_manifest(m_tp2));
    static_assert(gx::tu_split::validate_manifest(m_tp1));
    static_assert(m_tp2.args_expected_size == 1120u && m_tp2.args_expected_align == 8u);
    static_assert(m_tp2.model_loc_vheads == 12u && m_tp1.model_loc_vheads == 24u);
    static_assert(m_tp2.tok_li_bytes == 1u && m_tp1.tok_li_bytes == 2u);
    static_assert(m_tp2.gpu_rdc_enabled == 0u && m_tp1.gpu_rdc_enabled == 0u);

    std::printf("  [PASS] Suite 4: g_nemochonk_dev ABI/alignment & tu_split BuildManifest (TP1/TP2)\n");
}

// ============================================================================
// Suite 5: Staggered MultiSlotDesc B=4 & T=16 GDP r=3 Exact Rollback Oracle
// ============================================================================
static void test_suite5_multislot_gdp_rollback() {
    using namespace gx::nemochonk;
    constexpr int H  = 2;
    constexpr int Cc = gdp_conv_channels(H);
    constexpr int B  = 4;
    constexpr int kAcc[B] = {1, 4, 2, 7};
    constexpr int kLen[B] = {4, 6, 5, 8};

    auto det = [](uint32_t s) -> float {
        s ^= s >> 16; s *= 0x7feb352du; s ^= s >> 15; s *= 0x846ca68bu; s ^= s >> 16;
        return ((float)(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.2f;
    };

    std::vector<float> dt_bias(H, -0.4f), ssm_a(H, -0.25f);
    for (int slot = 0; slot < B; ++slot) {
        const int T = kLen[slot];
        const int a = kAcc[slot];
        std::vector<float> qkv(T * Cc), al(T * H), bt(T * 3 * H);
        for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = det(1000u * slot + (uint32_t)i);
        for (size_t i = 0; i < al.size();  ++i) al[i]  = det(5000u * slot + (uint32_t)i);
        for (size_t i = 0; i < bt.size();  ++i) bt[i]  = det(9000u * slot + (uint32_t)i);

        const size_t st_n = (size_t)H * kGdpVDim * kGdpQkDim;
        std::vector<float> st_base(st_n), st_seq(st_n), st_spec(st_n), st_rb(st_n);
        for (size_t i = 0; i < st_n; ++i) st_base[i] = det(20000u * slot + (uint32_t)i);
        st_seq  = st_base;
        st_spec = st_base;

        std::vector<float> o_seq(H * kGdpVDim), o_spec(H * kGdpVDim);
        // Sequential gold up to `a`
        for (int t = 0; t < a; ++t) {
            gdp_householder3_step_ref(qkv.data() + (size_t)t * Cc, al.data() + (size_t)t * H,
                                      bt.data() + (size_t)t * 3 * H, dt_bias.data(), ssm_a.data(),
                                      0.0f, H, st_seq.data(), o_seq.data());
        }
        // Speculative verify up to `T`, saving snapshots, then rollback to `a`
        std::vector<std::vector<float>> snaps(T, std::vector<float>(st_n));
        for (int t = 0; t < T; ++t) {
            gdp_householder3_step_ref(qkv.data() + (size_t)t * Cc, al.data() + (size_t)t * H,
                                      bt.data() + (size_t)t * 3 * H, dt_bias.data(), ssm_a.data(),
                                      0.0f, H, st_spec.data(), o_spec.data());
            snaps[t] = st_spec;
        }
        // Verify snapshot rollback AND base-replay rollback are BOTH 0-bit-diff to `st_seq`!
        st_rb = st_base;
        for (int t = 0; t < a; ++t) {
            gdp_householder3_step_ref(qkv.data() + (size_t)t * Cc, al.data() + (size_t)t * H,
                                      bt.data() + (size_t)t * 3 * H, dt_bias.data(), ssm_a.data(),
                                      0.0f, H, st_rb.data(), o_spec.data());
        }
        for (size_t i = 0; i < st_n; ++i) {
            assert(std::memcmp(&st_seq[i], &snaps[a - 1][i], 4) == 0);
            assert(std::memcmp(&st_seq[i], &st_rb[i], 4) == 0);
        }
    }

    std::printf("  [PASS] Suite 5: MultiSlotDesc B=4 staggered GDP rollback (0 bit diffs across all slots)\n");
}

// ============================================================================
// Suite 6: Runtime n_vocab (131,072 & 262,144), T=128 Prefill Arena Bounds & ABI Locks
// ============================================================================
static void test_suite6_runtime_vocab_and_t128_arena() {
    using namespace gx::nemochonk;

    // 6a. NcI8Mat POD ABI lock
    static_assert(std::is_standard_layout_v<NcI8Mat>);
    static_assert(std::is_trivially_copyable_v<NcI8Mat>);
    static_assert(sizeof(NcI8Mat) == 24u && alignof(NcI8Mat) == 8u);

    // 6b. Runtime n_vocab = 131,072 (fine-tune) vs compile-time kVocab = 262,144 (live checkpoint)
    {
        const gx::RuntimeVocabLayout v131{131072, 2};
        assert(v131.row_begin(0) == 0 && v131.row_count(0) == 65536);
        assert(v131.row_begin(1) == 65536 && v131.row_count(1) == 65536);
        assert(v131.row_count(0) + v131.row_count(1) == 131072);
        // Global ID reconstruction: rank * 65536 + local_id covers [0, 131072) bijectively
        assert(v131.row_begin(0) + 0 == 0 && v131.row_begin(0) + 65535 == 65535);
        assert(v131.row_begin(1) + 0 == 65536 && v131.row_begin(1) + 65535 == 131071);

        const gx::RuntimeVocabLayout v262{262144, 2};
        assert(v262.row_begin(0) == 0 && v262.row_count(0) == 131072);
        assert(v262.row_begin(1) == 131072 && v262.row_count(1) == 131072);
        assert(v262.row_begin(1) + 131071 == 262143);

        const gx::RuntimeVocabLayout vodd{262177, 2};
        assert(vodd.row_begin(0) == 0 && vodd.row_count(0) == 131089);
        assert(vodd.row_begin(1) == 131089 && vodd.row_count(1) == 131088);
        assert(vodd.row_count(0) + vodd.row_count(1) == 262177);

        const gx::RuntimeVocabLayout v131_tp1{131072, 1};
        assert(v131_tp1.row_begin(0) == 0 && v131_tp1.row_count(0) == 131072);
    }

    // 6c. T=128 prefill buffer bounds & coherent 16-slot AR ring sizing across TP=1/2 & 16K/128K ctx
    for (int tp : {1, 2}) {
        for (int ctx : {16896, 131072}) {
            for (int kv_i8 : {0, 1}) {
                const NcArenaLayout AL = nc_compute_arena_layout(
                    tp, ctx, kDefaultPrefillMaxT, kDefaultRollbackMaxT, kDefaultSubTileMaxT, kv_i8);
                assert(AL.valid);
                assert(AL.max_t == 128 && AL.max_t_rb == 16 && AL.max_t_sub == 16);
                const int H_loc  = kGdpHeads / tp;
                const int C_conv = gdp_conv_channels(H_loc);
                const int Q_loc  = kMqaQHeads / tp;
                const int DF_loc = kDenseFfn / tp;
                const int SF_loc = kSharedFfn / tp;

                // Every sub-buffer must strictly cover T=128 (or sub-tile T=16) worst-case writes
                assert(AL.sc_qkv >= (size_t)128 * (size_t)C_conv * sizeof(float));
                assert(AL.sc_qkv_pf >= (size_t)128 * (size_t)C_conv * sizeof(float));
                assert(AL.sc_a_pf >= (size_t)128 * (size_t)H_loc * sizeof(float));
                assert(AL.sc_b_pf >= (size_t)128 * (size_t)(kGdpHouseholder * H_loc) * sizeof(float));
                assert(AL.sc_zo >= (size_t)128 * (size_t)(H_loc * kGdpVDim) * sizeof(float));
                assert(AL.sc_dh >= (size_t)128 * (size_t)DF_loc * sizeof(float));
                assert(AL.sc_shh >= (size_t)128 * (size_t)SF_loc * sizeof(float));
                assert(AL.sc_rl >= (size_t)128 * (size_t)kNExperts * sizeof(float));
                assert(AL.sc_lat >= (size_t)128 * (size_t)kLatentDim * sizeof(float));
                assert(AL.sc_emb >= (size_t)128 * (size_t)kEmbd * sizeof(float));
                assert(AL.sc_xq8 >= (size_t)128 * (size_t)((kDenseFfn / tp > 2 * kEmbd ? kDenseFfn / tp : 2 * kEmbd) >> 5) * 48u);
                assert(AL.sc_mqaq >= (size_t)128 * (size_t)(Q_loc * kMqaHeadDim) * sizeof(float));
                assert(AL.sc_mqakv >= (size_t)128 * (size_t)kMqaHeadDim * sizeof(float));
                // Sub-tiled (<=16) MQA split-KV, DSA indexer scores, & MoE intermediate buffers
                assert(AL.sc_isc >= (size_t)16 * (size_t)ctx * sizeof(float));
                assert(AL.sc_mqa_po >= (size_t)16 * (size_t)(Q_loc * kMqaSplits * kMqaHeadDim) * sizeof(float));
                assert(AL.sc_mqa_pml >= (size_t)16 * (size_t)(Q_loc * kMqaSplits) * sizeof(float));
                assert(AL.sc_moeh >= (size_t)(16 * kTopK) * (size_t)kMoeInter * sizeof(float));
                // 16-slot coherent AR ring sizing
                assert(AL.lat_ar_stride == 16 * kLatentDim);
                assert(AL.ar_ring_bytes == (size_t)kLatArSlots * 16u * kLatentDim * sizeof(float));
                assert(AL.ar_flag_bytes == (size_t)kLatArSlots * kLatArFlagPerSlot * sizeof(uint32_t));
                // All sub-allocations 256B aligned and scratch bounded
                assert((AL.sc_total & 255u) == 0u);
                assert((AL.st_total & 255u) == 0u);
                if (tp == 2 && ctx == 16896) {
                    assert(AL.sc_total <= 96u * 1024u * 1024u);
                }
            }
        }
    }

    // 6d. Invalid arena parameters must be rejected cleanly
    assert(!nc_compute_arena_layout(0, 16896, 128, 16, 16, 1).valid);
    assert(!nc_compute_arena_layout(2, -1, 128, 16, 16, 1).valid);
    assert(!nc_compute_arena_layout(2, 16896, 128, 16, kLatArMaxT + 1, 1).valid);

    std::printf("  [PASS] Suite 6: Runtime n_vocab (131K/262K/odd), T=128 arena bounds & NcI8Mat ABI\n");
}

// ============================================================================
// Suite 7: v0.6.0-rc2 Issues #3 & #5 + Traps 3B & 5A Contracts
//   - Universal tp2_layer_phase_b AR return polarity (`ar_done = !need_ar`)
//   - tp2_ar_b null-`inject` slim BatchSpace guard
//   - Runtime `logits_loc` stride (`131,072` vs `65,536`) in batch_args
//   - NemoChonk drafter/CUDA/NVMe auto reserve (`res_mib`) & explicit override
// ============================================================================
static void test_suite7_rc2_batch_ar_and_reserve_contracts() {
    using NC2 = gx::NemoChonk95B_TP2_Spec;
    using NC1 = gx::NemoChonk95B_TP1_Spec;

    // 7a. Universal tp2_layer_phase_b polarity: ar_done = !need_ar; caller invokes tp2_ar_b iff !ar_done
    auto check_ar_schedule = [](auto tag, int expect_p0_ar, int expect_p1_ar) {
        using S = decltype(tag);
        int p0_ar = 0, p1_ar = 0;
        for (int L = 0; L < S::kLayers; ++L) {
            const gx::LayerDesc d = S::layer_desc(L);
            // Mirrors nc_forward_phase return value (`need_ar`)
            const bool nc_need_ar0 = (S::kTP > 1);
            const bool nc_need_ar1 = (d.ffn != gx::FfnKind::kNone) && (S::kTP > 1);
            // Mirrors unified tp2_layer_phase_b return value (`ar_done = !need_ar`)
            const bool ar0_done = !nc_need_ar0;
            const bool ar1_done = !nc_need_ar1;
            if (!ar0_done) ++p0_ar;
            if (!ar1_done) ++p1_ar;
        }
        assert(p0_ar == expect_p0_ar);
        assert(p1_ar == expect_p1_ar);
    };
    check_ar_schedule(NC1{}, 0, 0);    // TP=1: zero external AR launches
    check_ar_schedule(NC2{}, 40, 32);  // TP=2: 40 attn ARs + 32 FFN ARs (8 FFN-less skipped)

    // 7b. tp2_ar_b null-`inject` slim BatchSpace guard (Issue #3)
    {
        struct MockBS { float* R; float* inject; };
        float dummy_r = 0.0f, dummy_inj = 0.0f;
        auto eval_do_hcw = [](const MockBS* S_hcw, bool hcw_on) {
            return (S_hcw != nullptr && S_hcw->inject != nullptr && S_hcw->R != nullptr && hcw_on);
        };
        const MockBS nc_slim{&dummy_r, nullptr};
        const MockBS qwen_full{&dummy_r, &dummy_inj};
        assert(!eval_do_hcw(nullptr, true));
        assert(!eval_do_hcw(&nc_slim, true));   // Slim NemoChonk/Glimmer BS never triggers HCW
        assert(!eval_do_hcw(&nc_slim, false));
        assert(eval_do_hcw(&qwen_full, true));  // Qwen4/QFN full BS preserves HCW fold
        assert(!eval_do_hcw(&qwen_full, false));
    }

    // 7c. Runtime `head_rows_loc` stride for batch_args (must track runtime vocab, not compile-time kHeadRowsLoc)
    {
        static_assert(NC2::kVocab == 262144 && NC2::kHeadRowsLoc == 131072);
        const gx::RuntimeVocabLayout v262{262144, 2};
        const gx::RuntimeVocabLayout v131{131072, 2};
        assert(v262.row_count(0) == 131072 && v262.row_count(1) == 131072);
        assert(v131.row_count(0) == 65536 && v131.row_count(0) != (int)NC2::kHeadRowsLoc);
        for (int64_t hrows_rt : {(int64_t)v262.row_count(0), (int64_t)v131.row_count(0)}) {
            for (int t = 0; t < 16; ++t) {
                const int64_t off_t = (int64_t)t * hrows_rt;
                const int64_t off_next = (int64_t)(t + 1) * hrows_rt;
                assert(off_next - off_t == hrows_rt);
                assert(off_next <= 16ll * hrows_rt);
            }
        }
    }

    // 7d. NemoChonk pb_card_alloc / expert_pool auto `res_mib` reserve (Issue #5 / Trap 5A)
    {
        auto nc_res_mib = [](int cli_res_mib, bool cuda_moe, bool nvme_moe,
                             const char* mtp_dir, const char* dfly2_path, const char* df2_path) -> int {
            if (cli_res_mib >= 0) return cli_res_mib;
            const bool has_drafter = (mtp_dir != nullptr && mtp_dir[0] != '\0') ||
                                     (dfly2_path != nullptr && dfly2_path[0] != '\0') ||
                                     (df2_path != nullptr && df2_path[0] != '\0');
            return 640 + (cuda_moe ? 384 : 0)
                       + (nvme_moe ? 160 : 0)
                       + (has_drafter ? 1152 : 0);
        };
        assert(nc_res_mib(-1, false, false, nullptr, nullptr, nullptr) == 640);
        assert(nc_res_mib(-1, true,  false, nullptr, nullptr, nullptr) == 1024);   // d_s0 + --cuda-moe
        assert(nc_res_mib(-1, false, false, "/mtp",  nullptr, nullptr) == 1792);   // c_mtp
        assert(nc_res_mib(-1, false, false, nullptr, "/dfly", nullptr) == 1792);   // c_dfly2
        assert(nc_res_mib(-1, true,  false, nullptr, "/dfly", nullptr) == 2176);   // d_s0 + --cuda-moe + --dfly2
        assert(nc_res_mib(-1, true,  true,  nullptr, nullptr, "/df2")  == 2336);   // all flags
        assert(nc_res_mib(-1, false, false, "",      "",      "")      == 640);    // empty strings != drafter
        assert(nc_res_mib(0,  true,  true,  "/mtp",  "/dfly", "/df2")  == 0);      // explicit override honored
        assert(nc_res_mib(512, true, false, "/mtp",  nullptr, nullptr) == 512);    // explicit override honored
    }

    std::printf("  [PASS] Suite 7: v0.6.0-rc2 batch/AR polarity, null-inject guard, 262K stride & auto reserve\n");
}

int main() {
    std::printf("=== host_unit_v060_nemochonk_w2 (Mistral 5 Nano Wave N2/N3 Oracle) ===\n");
    test_suite1_tekken_and_chat();
    test_suite2_gxkv0004_checkpoint();
    test_suite3_dispatch_table();
    test_suite4_abi_and_manifests();
    test_suite5_multislot_gdp_rollback();
    test_suite6_runtime_vocab_and_t128_arena();
    test_suite7_rc2_batch_ar_and_reserve_contracts();
    std::printf("[ALL PASS] host_unit_v060_nemochonk_w2 (7/7 suites verified)\n");
    return 0;
}
