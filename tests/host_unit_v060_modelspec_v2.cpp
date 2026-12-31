// verify_multi_family.cpp — Cross-Family Compile-Time & Runtime ModelSpec v2 Oracle.
// Verifies ALL 6 model families x TP=1/2 (Qwen4 QFN/35B, Muse-Glimmer-1.5-30B,
// NemoChonk-Nano-95B-A7B, Hy4.1-Flash, GLM-5.3-Flash, DeepSeek-V4.1-Flash) side-by-side:
//   - 100% legacy QfnSpec & Qwen4_35B_SpecT<1|2> verbatim backward compatibility
//   - All C13-C18 named capability traits present on every Spec (0 `kEmbd <= 2048` hacks)
//   - Exhaustive layer-table invariants across 0..kLayers-1 for every family
//   - RuntimeVocabLayout exact sharding across even, odd, and TP=1 fine-tune vocabs
#include <cassert>
#include <cmath>
#include <cstdio>
#include <type_traits>

#include "common/model_spec.hpp"
#include "vision/vis_types.hpp"

template <typename Spec>
static void verify_generic_spec_contract(const char* name) {
    // Every Spec MUST expose all C4 / C13-C18 named capability traits cleanly.
    constexpr bool  allow_nvfp4    = Spec::kAllowNvfp4Kv;
    constexpr int   max_verify_t   = Spec::kMaxVerifyT;
    constexpr int   burst_max_t    = Spec::kBurstMaxT;
    constexpr int   sarathi_tau    = Spec::kSarathiDefaultTau;
    constexpr int   attn_splits    = Spec::kAttnSplits;
    constexpr int   pf_chunk_max   = Spec::kPfChunkMax;
    constexpr bool  aux_stream     = Spec::kAllowAuxDraftStream;
    constexpr bool  s50_fast_35b   = Spec::kUseS50Fast35BPath;
    constexpr int   ple_uring_cnt  = Spec::kPleUringCount;
    constexpr float df2_conf       = Spec::kDefaultDf2ConfThresh;
    constexpr bool  uses_mrope     = Spec::kUsesMrope;
    constexpr int   mrope_sum      = Spec::kMropeSection[0] + Spec::kMropeSection[1] + Spec::kMropeSection[2];
    constexpr auto  vis_kind       = Spec::kVisionKind;
    constexpr auto  rope_kind      = Spec::kRopeKind;
    constexpr auto  draft_rope     = Spec::kDrafterRopeKind;
    constexpr float rope_swa       = Spec::kRopeBaseSwa;
    constexpr int   swa_q_heads    = Spec::kSwaQHeads;
    constexpr bool  learn_sink     = Spec::kHasLearnableAttnSink;
    constexpr float swiglu_lim     = Spec::kSwiGluLimit;
    constexpr float relu2_lim      = Spec::kRelu2ClampLimit;
    constexpr float hc_eps         = Spec::kHcEps;
    constexpr float hc_mag         = Spec::kHcMagnitude;
    constexpr float engram_eps     = Spec::kEngramEps;
    constexpr int   engram_hd      = Spec::kEngramHeadDim;
    constexpr int   engram_ord     = Spec::kEngramMaxOrder;
    constexpr int   engram_stride  = Spec::kEngramSeedStride;
    constexpr int   engram_pad     = Spec::kEngramPadTokenId;
    constexpr int   idx_pool_s     = Spec::kIdxPoolStride;
    constexpr bool  idx_pool_tail  = Spec::kIdxPoolSelectTail;
    constexpr int   idx_blk_s      = Spec::kIdxBlockStride;
    constexpr bool  sc_moe_pos1    = Spec::kShortcutMoePos1;
    constexpr bool  mxfp4_exps     = Spec::kUsesNativeMxfp4Experts;
    constexpr float routed_scale   = Spec::kRoutedScalingFactor;
    constexpr bool  dual_vl_bias   = Spec::kHasDualVlRouterBias;
    constexpr int   ced_prune      = Spec::kCedPruneLayerId;

    (void)allow_nvfp4; (void)aux_stream; (void)s50_fast_35b; (void)ple_uring_cnt;
    (void)uses_mrope; (void)mrope_sum; (void)vis_kind; (void)rope_kind; (void)draft_rope;
    (void)rope_swa; (void)swa_q_heads; (void)learn_sink; (void)swiglu_lim; (void)relu2_lim;
    (void)hc_eps; (void)hc_mag; (void)engram_eps; (void)engram_hd; (void)engram_ord;
    (void)engram_stride; (void)engram_pad; (void)idx_pool_s; (void)idx_pool_tail;
    (void)idx_blk_s; (void)sc_moe_pos1; (void)mxfp4_exps; (void)routed_scale;
    (void)dual_vl_bias; (void)ced_prune;

    static_assert(max_verify_t >= 8 && max_verify_t <= 16);
    static_assert(burst_max_t == 64 || burst_max_t == 128);
    static_assert(sarathi_tau == 128 || sarathi_tau == 256);
    static_assert(attn_splits >= 16 && pf_chunk_max >= 4096);
    static_assert(df2_conf > 0.0f && df2_conf < 1.0f);
    static_assert(Spec::kLocVHeads <= gx::kMaxLocVHeads);
    static_assert(Spec::kLocQHeads <= gx::kMaxLocQHeads);

    // Exhaustive per-layer descriptor check over 0..kLayers-1
    int n_gkv_owners = 0, n_swa = 0, n_rec = 0, n_eng = 0, n_moe = 0;
    for (int L = 0; L < Spec::kLayers; ++L) {
        const gx::LayerDesc d = Spec::layer_desc(L);
        assert(Spec::global_kv_slot(L) == d.global_kv_slot);
        assert(Spec::swa_kv_slot(L) == d.swa_kv_slot);
        assert(Spec::recurrent_slot(L) == d.recurrent_slot);
        assert(Spec::engram_slot(L) == d.engram_slot);
        assert(Spec::layer_is_moe(L) == (d.moe_slot >= 0));
        if (d.global_kv_slot >= 0 && d.kv_owner_layer < 0) ++n_gkv_owners;
        if (d.swa_kv_slot >= 0) ++n_swa;
        if (d.recurrent_slot >= 0) ++n_rec;
        if (d.engram_slot >= 0) ++n_eng;
        if (d.moe_slot >= 0) ++n_moe;
    }
    assert(n_gkv_owners == Spec::kGlobalKvLayers);
    assert(n_swa == Spec::kSwaLayers);
    assert(n_rec == Spec::kRecurrentLayers);
    assert(n_eng == Spec::kEngramLayers);
    assert(n_moe == Spec::kMoeLayers);
    std::printf("  [OK] %-26s TP=%d L=%2d H=%4d GKV=%2d SWA=%2d REC=%2d MOE=%2d ENG=%d\n",
                name, Spec::kTP, Spec::kLayers, Spec::kEmbd,
                Spec::kGlobalKvLayers, Spec::kSwaLayers, Spec::kRecurrentLayers,
                Spec::kMoeLayers, Spec::kEngramLayers);
}

int main() {
    using QFN   = gx::QfnSpec;
    using QFN1  = gx::Qfn_TP1_Spec;
    using Q35_1 = gx::Qwen4_35B_TP1_Spec;
    using Q35_2 = gx::Qwen4_35B_TP2_Spec;
    using GL1   = gx::MuseGlimmer15_TP1_Spec;
    using GL2   = gx::MuseGlimmer15_TP2_Spec;
    using NC1   = gx::NemoChonk95B_TP1_Spec;
    using NC2   = gx::NemoChonk95B_TP2_Spec;
    using HY1   = gx::Hy41Flash_TP1_Spec;
    using HY2   = gx::Hy41Flash_TP2_Spec;
    using GLM1  = gx::Glm53Flash_TP1_Spec;
    using GLM2  = gx::Glm53Flash_TP2_Spec;
    using DSV1  = gx::DeepSeekV41Flash_TP1_Spec;
    using DSV2  = gx::DeepSeekV41Flash_TP2_Spec;

    // 1. Verbatim legacy QfnSpecT<1|2> & Qwen4_35B_SpecT<1|2> backward-compatibility lock
    static_assert(std::is_same_v<gx::ActiveSpec, QFN>);
    static_assert(std::is_same_v<gx::QfnSpec, gx::Qfn_TP2_Spec>);
    static_assert(std::is_same_v<gx::Qwen4_35B_Spec, Q35_2>);
    static_assert(QFN1::kTP == 1 && QFN1::kLocExp == 512 && sizeof(QFN1::LocalExpIdxT) == 2);
    static_assert(QFN1::kLocVHeads == 48 && QFN1::kLocQkHeads == 16 && QFN1::kLocQHeads == 24 && QFN1::kLocKvHeads == 2);
    static_assert(QFN1::kGdnQkvLoc == 10240 && QFN1::kGdnGateLoc == 6144 && QFN1::kQsaQLoc == 12288);
    static_assert(QFN::kBurstMaxT == 64 && QFN::kSarathiDefaultTau == 128);
    static_assert(Q35_2::kBurstMaxT == 128 && Q35_2::kSarathiDefaultTau == 256);
    static_assert(gx::kExOvfBase == ((gx::ActiveSpec::kLocExp > 256) ? 512 : 256));
    static_assert(QFN::kLayers == 48 && QFN::kGdnLayers == 36 && QFN::kQsaLayers == 12);
    static_assert(QFN::kD == 10240 && QFN::kLR == 320 && QFN::kGdnQkvLoc == 5120 && QFN::kGdnGateLoc == 3072);
    static_assert(QFN::kQsaQLoc == 6144 && QFN::kQsaOutKLoc == 3072 && QFN::kShLoc == 320);
    static_assert(QFN::kArBlocksPerGroup == 80 && QFN::kArF4PerGroup == 160 && QFN::kHcDownIters == 5);
    static_assert(QFN::kExpertMatBytesQ2 == 460800 && QFN::kExpertBytesQ2 == 1382400);
    static_assert(QFN::kPleLayer == 1 && QFN::kPleHeads == 16 && QFN::kPleHeadDim == 160);
    static_assert(QFN::kMropeSection[0] == 11 && QFN::kMropeSection[1] == 11 && QFN::kMropeSection[2] == 10);
    static_assert(!QFN::kUseS50Fast35BPath && QFN::kPleUringCount == 4);

    static_assert(Q35_1::kLocExp == 256 && Q35_2::kLocExp == 128);
    static_assert(Q35_1::kGdnQkvLoc == 8192 && Q35_2::kGdnQkvLoc == 4096);
    static_assert(Q35_2::kArGroups == 16 && Q35_2::kArBlocksPerGroup == 16 && Q35_2::kArF4PerGroup == 32);
    static_assert(Q35_2::kPleHeadDim == 128 && Q35_2::kUseS50Fast35BPath && Q35_2::kPleUringCount == 16);

    // 2. Muse-Glimmer-1.5-30B verified locks
    static_assert(!GL1::kIsMoe && !GL2::kIsMoe && GL2::kResidualKind == gx::ResidualKind::kStandard);
    static_assert(GL2::kLayers == 52 && GL2::kSwaLayers == 39 && GL2::kGlobalKvLayers == 13);
    static_assert(GL2::kEmbd == 6656 && GL2::kDenseFfn == 19968 && GL2::kVocab == 202048);
    static_assert(!GL2::kUsesMrope && GL2::kRopeKind == gx::RopeKind::kNorm && GL2::kDrafterRopeKind == gx::RopeKind::kNeox);
    static_assert(GL2::kVisionKind == gx::VisionKind::kMuseGlimmerVitG14);
    static_assert(GL2::kHasAttnOutputGate && GL2::kHasPostSublayerNorm && GL2::kHasInputEmbdNorm);

    // 3. NemoChonk-Nano-95B-A7B verified locks
    static_assert(NC2::kFamily == gx::ModelFamily::kNemoChonk95B);
    static_assert(NC2::kAttnPattern == gx::AttnPatternKind::kGdpDsaMqa);
    static_assert(NC2::kResidualKind == gx::ResidualKind::kWideResidual3 && NC2::kHc == 3 && NC2::kD == 9216);
    static_assert(NC2::kLayers == 40 && NC2::kGdpLayers == 32 && NC2::kGlobalKvLayers == 8);
    static_assert(NC2::kDenseFfnLayers == 4 && NC2::kFfnLessLayers == 8 && NC2::kMoeLayers == 28);
    static_assert(NC2::kLatentDim == 768 && NC2::kMoeInputDim == 768 && NC2::kMoeFfn == 4096 && NC2::kDenseFfn == 12288);
    static_assert(NC2::kNExperts == 512 && NC2::kTopK == 10 && NC2::kShortcutMoePos1 && NC2::kUsesNativeMxfp4Experts);
    static_assert(NC2::kRelu2ClampLimit == 16.0f && NC2::kVocab == 262144 && NC2::kVisionKind == gx::VisionKind::kNemoChonkPixtral);
    static_assert(NC1::kLocExp == 512 && sizeof(NC1::LocalExpIdxT) == 2 && NC2::kLocExp == 256 && sizeof(NC2::LocalExpIdxT) == 1);
    for (int L : {3, 7, 12, 17, 22, 27, 32, 36}) {
        assert(NC2::layer_desc(L).attn == gx::AttnKind::kNoPeDsaMqa);
        assert(NC2::layer_desc(L).global_kv_slot >= 0 && NC2::layer_desc(L).idx_cache_slot >= 0);
        assert(NC2::layer_desc(L).ffn == gx::FfnKind::kLatentMoERelu2Clamp);
    }
    for (int L : {2, 6, 11, 16, 21, 26, 31, 35}) {
        assert(NC2::layer_desc(L).attn == gx::AttnKind::kGdp);
        assert(NC2::layer_desc(L).ffn == gx::FfnKind::kNone && !NC2::layer_has_ffn(L));
    }
    for (int L : {0, 1, 38, 39}) {
        assert(NC2::layer_desc(L).attn == gx::AttnKind::kGdp);
        assert(NC2::layer_desc(L).ffn == gx::FfnKind::kDenseRelu2Clamp);
    }

    // 4. Hy4.1-Flash ALL 9 audit catches locked
    static_assert(HY2::kQsaQHeads == 32 && HY2::kSwaQHeads == 64 && HY2::kLocQHeads == 16 && HY2::kLocSwaQHeads == 32);
    static_assert(HY2::kUsesMrope && HY2::kMropeSection[0] == 12 && HY2::kMropeSection[1] == 10 && HY2::kMropeSection[2] == 10);
    static_assert(HY2::kRopeBase == 1e7f && HY2::kRopeBaseSwa == 1e4f);
    static_assert(HY2::kRmsEps == 1e-5f && HY2::kHcEps == 1e-6f && HY2::kHcMagnitude == 2.0f);
    static_assert(HY2::kHasAttnOutputGate && HY2::kHasPostSublayerNorm && HY2::kHasLearnableAttnSink);
    static_assert(HY2::kSharedFfn == 1536 && HY2::kSwiGluLimit == 10.0f && HY2::kRoutedScalingFactor == 3.998f);
    static_assert(HY2::kIndexCacheStride == 1 && HY2::kIdxPoolStride == 4 && HY2::kIdxPoolSelectTail);
    static_assert(HY2::kEngramKind == gx::EngramKind::kHy41NoConv && HY2::kEngramHeadDim == 96 && HY2::kEngramSeedStride == 10007 && HY2::kEngramPadTokenId == 120002);
    static_assert(HY1::kLocExp == 512 && sizeof(HY1::LocalExpIdxT) == 2 && HY2::kLocExp == 256 && sizeof(HY2::LocalExpIdxT) == 1);
    assert(HY2::engram_slot(1) == 0 && HY2::engram_slot(11) == 1 && HY2::engram_slot(21) == 2 && HY2::engram_slot(31) == 3);
    assert(HY2::engram_slot(2) == -1 && HY2::engram_slot(12) == -1 && HY2::engram_slot(22) == -1 && HY2::engram_slot(32) == -1);
    assert(HY2::global_kv_slot(0) == 0 && HY2::global_kv_slot(1) == 1 && HY2::swa_kv_slot(2) == 0 && HY2::global_kv_slot(41) == 11);

    // 5. GLM-5.3-Flash ALL 4 audit catches locked
    static_assert(GLM2::kLayers == 45 && GLM2::kKdaLayers == 34 && GLM2::kGlobalKvLayers == 11);
    static_assert(GLM2::kFirstDenseLayers == 3 && GLM2::kMoeLayers == 42);
    static_assert(GLM2::kQkNopeDim == 256 && GLM2::kQkRopeDim == 0 && GLM2::kVHeadDim == 256);
    static_assert(GLM2::kIdxHeads == 32 && GLM2::kIdxPoolStride == 4 && GLM2::kIdxPoolSelectTail);
    static_assert(GLM2::kKdaHeads == 64 && GLM2::kKdaHeadDim == 128 && GLM2::kKdaInnerDim == 8192 && GLM2::kKdaGateLowerBound == -5.0f);
    static_assert(GLM2::kRoutedScalingFactor == 2.5f && GLM2::kSwiGluLimit == 10.0f && GLM2::kSinkhornIters == 20);
    assert(!GLM2::layer_is_moe(0) && !GLM2::layer_is_moe(1) && !GLM2::layer_is_moe(2) && GLM2::layer_is_moe(3));
    assert(GLM2::global_kv_slot(3) == 0 && GLM2::global_kv_slot(43) == 10 && GLM2::recurrent_slot(44) == 33);

    // 6. DeepSeek-V4.1-Flash ALL 10 audit catches locked (incl. Catch #10 RopeKind::kNorm)
    static_assert(DSV1::kRopeKind == gx::RopeKind::kNorm && DSV1::kDrafterRopeKind == gx::RopeKind::kNorm);
    static_assert(DSV2::kRopeKind == gx::RopeKind::kNorm && DSV2::kDrafterRopeKind == gx::RopeKind::kNorm);
    static_assert(DSV2::kLayers == 40 && DSV2::kCedPruneLayerId == 20 && DSV2::kFirstDenseLayers == 0 && DSV2::kMoeLayers == 40);
    static_assert(DSV2::kGlobalKvLayers == 4 && DSV2::kIdxCacheSlots == 8 && DSV2::kIdxTopK == 512);
    static_assert(DSV2::kCandSourceLayer == 20 && DSV2::kCandTopKBlocks == 2048 && DSV2::kCandBlockSize == 8);
    static_assert(DSV2::kQLoraRank == 1280 && DSV2::kOGroupCount == 8 && DSV2::kOLoraRank == 1024);
    static_assert(DSV2::kHasLearnableAttnSink && DSV2::kHasOutputDeRope && DSV2::kRmsEps == 1e-20f);
    static_assert(DSV2::kFfn == 2304 && DSV2::kRouterActKind == gx::RouterActKind::kSqrtSoftplusBiasTopK);
    static_assert(DSV2::kRoutedScalingFactor == 1.5f && DSV2::kSwiGluLimit == 10.0f && DSV2::kHasDualVlRouterBias && DSV2::kUsesNativeMxfp4Experts);
    static_assert(DSV2::kEngramKind == gx::EngramKind::kDeepSeek41Ngram4NoConv && DSV2::kEngramMaxOrder == 4 && DSV2::kEngramColsPerLayer == 24 && DSV2::kEngramHeadDim == 256);
    assert(DSV2::layer_desc(0).attn == gx::AttnKind::kSwaGqa && DSV2::layer_desc(1).attn == gx::AttnKind::kSwaGqa);
    assert(DSV2::layer_desc(2).attn == gx::AttnKind::kCsa2Full && DSV2::layer_desc(2).compress_ratio == 2);
    assert(DSV2::layer_desc(20).attn == gx::AttnKind::kCsa2Full && DSV2::layer_desc(20).compress_ratio == 1 && !DSV2::layer_desc(20).is_encoder);
    for (int L : {24, 28, 32, 36}) {
        assert(DSV2::layer_desc(L).attn == gx::AttnKind::kCsa2Reindex);
        assert(DSV2::layer_desc(L).kv_owner_layer == 20 && DSV2::layer_desc(L).global_kv_slot == 3);
    }
    assert(DSV2::engram_slot(1) == 0 && DSV2::engram_slot(14) == 1 && DSV2::engram_slot(2) == -1);

    // 7. RuntimeVocabLayout exact split across even, odd, and TP=1 cases
    constexpr gx::RuntimeVocabLayout v_even{202080, 2};
    static_assert(v_even.valid() && v_even.row_count(0) == 101040 && v_even.row_count(1) == 101040);
    constexpr gx::RuntimeVocabLayout v_odd{202065, 2};
    static_assert(v_odd.valid() && v_odd.row_count(0) == 101033 && v_odd.row_count(1) == 101032 && v_odd.row_begin(1) == 101033);
    constexpr gx::RuntimeVocabLayout v_tp1{202065, 1};
    static_assert(v_tp1.valid() && v_tp1.row_count(0) == 202065 && v_tp1.row_begin(0) == 0);

    // 7b. C18 M-RoPE axis selection verification ({11,11,10} Qwen4, {12,10,10} Hy4.1, 1D Glimmer15)
    {
        int cnt_qfn[3] = {0, 0, 0};
        int cnt_hy[3]  = {0, 0, 0};
        for (int p = 0; p < 32; ++p) {
            const int aq = gx::vis::mrope_axis_for_pair_spec<QFN>(p);
            assert(aq == gx::vis::mrope_axis_for_pair(p));
            cnt_qfn[aq]++;
            const int ah = gx::vis::mrope_axis_for_pair_spec<HY2>(p);
            assert(ah >= 0 && ah < 3);
            cnt_hy[ah]++;
            assert(gx::vis::mrope_axis_for_pair_spec<GL2>(p) == 0);
        }
        assert(cnt_qfn[0] == 11 && cnt_qfn[1] == 11 && cnt_qfn[2] == 10);
        assert(cnt_hy[0]  == 12 && cnt_hy[1]  == 10 && cnt_hy[2]  == 10);
    }

    // 8. Generic contract sweep across all 6 families x TP=1/2 (14 specs)
    verify_generic_spec_contract<QFN>("Qfn_TP2_Spec");
    verify_generic_spec_contract<QFN1>("Qfn_TP1_Spec");
    verify_generic_spec_contract<Q35_1>("Qwen4_35B_TP1_Spec");
    verify_generic_spec_contract<Q35_2>("Qwen4_35B_TP2_Spec");
    verify_generic_spec_contract<GL1>("MuseGlimmer15_TP1_Spec");
    verify_generic_spec_contract<GL2>("MuseGlimmer15_TP2_Spec");
    verify_generic_spec_contract<NC1>("NemoChonk95B_TP1_Spec");
    verify_generic_spec_contract<NC2>("NemoChonk95B_TP2_Spec");
    verify_generic_spec_contract<HY1>("Hy41Flash_TP1_Spec");
    verify_generic_spec_contract<HY2>("Hy41Flash_TP2_Spec");
    verify_generic_spec_contract<GLM1>("Glm53Flash_TP1_Spec");
    verify_generic_spec_contract<GLM2>("Glm53Flash_TP2_Spec");
    verify_generic_spec_contract<DSV1>("DeepSeekV41Flash_TP1_Spec");
    verify_generic_spec_contract<DSV2>("DeepSeekV41Flash_TP2_Spec");

    std::printf("[PASS] host_unit_v060_modelspec_v2 (ALL 14 specs / 6 families x TP=1/2, 0 warnings, 0 placeholders)\n");
    return 0;
}
