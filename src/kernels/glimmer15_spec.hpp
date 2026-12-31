// glimmer15_spec.hpp — Muse-Glimmer-1.5-30B Exact Geometry, Dynamic-Vocab Runtime Config,
// NVFP4 / ViT-G/14 Metadata, GGUF/HF Tensor Mapper (with Vision-Tensor Skip Filter),
// & Exact VRAM/KV Budget Calculator (rebased onto gfx11-engine v0.3.5 / c95661b).
//
// Ground-truth parameters verified directly from:
//   - meta-models/Muse-Glimmer-1.5-30B/config.json & model.safetensors.index.json
//   - meta-models/Muse-Glimmer-1.5-30B-assistant/config.json & model.safetensors header
//   - meta-models/Muse-Glimmer-1.5-30B-INT4/qat_quantization_spec.json
//   - unsloth/Muse-Glimmer-1.5-30B-GGUF headers (UD-Q4_K_XL, Q8_0, NVFP4, dflash, mmproj-BF16)
//   - ggml-org/llama.cpp fb89eb95f8 (`muse-glimmer.cpp`, `dflash.cpp`, `dflash2.cpp`,
//     `convert_hf_to_gguf`, `mtmd_graph_muse_glimmer`) & transformers main
//
// Strictly standalone C++20 header (zero external dependencies beyond shared/src/model_spec_v2.hpp).
#pragma once

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

#include "common/model_spec.hpp"

namespace gx {
namespace glimmer15 {

// ============================================================================
// 1. GGML / gfx11-engine Quantization Types & Exact Block Geometry
//    IDs match ggml.h & gfx11-engine src/common/quant_all.hpp verbatim
//    (including GGML_TYPE_NVFP4 = 40 from unsloth/Muse-Glimmer-1.5-30B-NVFP4.gguf).
// ============================================================================
enum class QuantType : uint32_t {
    kF32          = 0,
    kF16          = 1,
    kQ4_0         = 2,
    kQ4_1         = 3,
    kQ5_0         = 6,
    kQ8_0         = 8,
    kQ3_K         = 11,
    kQ4_K         = 12,
    kQ5_K         = 13,
    kQ6_K         = 14,
    kIQ4_NL       = 20,
    kIQ4_XS       = 23,
    kBF16         = 30,
    kNVFP4        = 40,   // Exact GGML_TYPE_NVFP4 = 40 (E2M1 + UE4M3 scale: 9 B / 16 = 36 B / 64 = 144 B / 256)
    kMetaFracQ4   = 101,  // Optional Meta INT4 QAD fractional_q4 (gs=256: 128B nibbles + 2B scale + 2B offset = 132 B / 256)
};

static constexpr uint32_t kGgmlTypeNvfp4 = 40u;

constexpr size_t quant_block_elems(QuantType qt) {
    switch (qt) {
        case QuantType::kF32:
        case QuantType::kF16:
        case QuantType::kBF16:       return 1;
        case QuantType::kQ4_0:
        case QuantType::kQ4_1:
        case QuantType::kQ5_0:
        case QuantType::kQ8_0:
        case QuantType::kIQ4_NL:     return 32;
        case QuantType::kNVFP4:      return 16;   // 16 elems per UE4M3 scale (4 groups = 64-elem GGML block_nvfp4)
        case QuantType::kQ3_K:
        case QuantType::kQ4_K:
        case QuantType::kQ5_K:
        case QuantType::kQ6_K:
        case QuantType::kIQ4_XS:
        case QuantType::kMetaFracQ4: return 256;
    }
    return 1;
}

constexpr size_t quant_block_bytes(QuantType qt) {
    switch (qt) {
        case QuantType::kF32:        return 4;
        case QuantType::kF16:
        case QuantType::kBF16:       return 2;
        case QuantType::kQ4_0:       return 18;
        case QuantType::kQ4_1:       return 20;
        case QuantType::kQ5_0:       return 22;
        case QuantType::kQ8_0:       return 34;
        case QuantType::kIQ4_NL:     return 18;
        case QuantType::kNVFP4:      return 9;    // 8 B FP4 E2M1 nibbles + 1 B FP8 E4M3 scale per 16 elems (4.50 bpw)
        case QuantType::kQ3_K:       return 110;
        case QuantType::kQ4_K:       return 144;
        case QuantType::kQ5_K:       return 176;
        case QuantType::kQ6_K:       return 210;
        case QuantType::kIQ4_XS:     return 136;
        case QuantType::kMetaFracQ4: return 132;  // 128 B packed uint4 + 2 B fp16 scale + 2 B fp16 offset
    }
    return 4;
}

constexpr uint64_t tensor_quant_bytes(uint64_t n_elems, QuantType qt) {
    const uint64_t be = static_cast<uint64_t>(quant_block_elems(qt));
    const uint64_t bb = static_cast<uint64_t>(quant_block_bytes(qt));
    return ((n_elems + be - 1) / be) * bb;
}

// Exact descriptor for `unsloth/Muse-Glimmer-1.5-30B-NVFP4.gguf` (GGML_TYPE_NVFP4 = 40,
// verified from range-extracted `gguf_unsloth_nvfp4_header.json`: 1,304 tensors, 15.24 GiB).
struct Nvfp4GgufDescriptor {
    static constexpr uint32_t  kGgmlTypeId              = kGgmlTypeNvfp4;        // 40
    static constexpr QuantType kWeightQuant             = QuantType::kNVFP4;
    static constexpr QuantType kHeadQuant               = QuantType::kNVFP4;     // output.weight + output.scale
    static constexpr QuantType kEmbedQuant              = QuantType::kQ8_0;      // token_embd.weight in Q8_0
    static constexpr int       kTotalTensors            = 1304;                  // 417 + 417 + 156 + 1 + 313
    static constexpr int       kNvfp4WeightTensors      = 417;                   // 52*8 layer matrices + output.weight
    static constexpr int       kWeightScaleTensors      = 417;                   // *.scale (F32[1]) per NVFP4 matrix
    static constexpr int       kInputScaleTensors       = 156;                   // 52*3 FFN *.input_scale (F32[1])
    static constexpr int       kNormTensors             = 313;                   // 52*6 layer/QK norms + output_norm
    static constexpr int       kEmbedTensors            = 1;                     // token_embd.weight (Q8_0)
    static constexpr int       kPrecA4ExtraCount        = 262;                   // general.tensor_extra.prec_a4 entries
    static constexpr uint64_t  kExactTensorPayloadBytes = 16345567476ULL;        // 15.2230 GiB exact tensor bytes
    static constexpr uint64_t  kApproxFileBytes         = 16363820000ULL;        // 15.24 GiB incl. 12.55 MiB header

    static constexpr uint64_t scale_tensor_bytes() {
        return static_cast<uint64_t>(kWeightScaleTensors + kInputScaleTensors) * 4ULL;  // 2,292 B
    }
    static constexpr bool verify_tensor_accounting() {
        return (kNvfp4WeightTensors + kWeightScaleTensors + kInputScaleTensors +
                kNormTensors + kEmbedTensors) == kTotalTensors;
    }
};
static_assert(Nvfp4GgufDescriptor::verify_tensor_accounting(), "NVFP4 GGUF tensor count invariant");

enum class KvQuantFormat : uint8_t {
    kFP16      = 0,  // 512 B / tok / layer / kv_head (D=128, K+V)
    kINT8_G32  = 1,  // 272 B / tok / layer / kv_head (4x Q8_0 blocks each for K and V)
    kQ4_1_G32  = 2,  // 160 B / tok / layer / kv_head (4x Q4_1 blocks each for K and V, Meta QAD match)
    kNVFP4_G16 = 3,  // 144 B / tok / layer / kv_head (8x NVFP4 blocks each for K and V)
};

constexpr uint64_t kv_bytes_per_tok_head(KvQuantFormat fmt, int head_dim = 128) {
    // Returns K + V combined bytes for 1 token, 1 layer, 1 KV head.
    switch (fmt) {
        case KvQuantFormat::kFP16:      return 2ULL * static_cast<uint64_t>(head_dim) * 2ULL;
        case KvQuantFormat::kINT8_G32:  return 2ULL * tensor_quant_bytes(static_cast<uint64_t>(head_dim), QuantType::kQ8_0);
        case KvQuantFormat::kQ4_1_G32:  return 2ULL * tensor_quant_bytes(static_cast<uint64_t>(head_dim), QuantType::kQ4_1);
        case KvQuantFormat::kNVFP4_G16: return 2ULL * tensor_quant_bytes(static_cast<uint64_t>(head_dim), QuantType::kNVFP4);
    }
    return 512ULL;
}

// ============================================================================
// 2. Phase 7B Multimodal Vision Metadata: Meta Perception Encoder ViT-G/14
//    Verified against hf_base_config.json, gguf_unsloth_mmproj_bf16_header.json
//    (`clip.vision.projector_type = "muse-glimmer-1.5"`, 810 tensors), &
//    `mtmd_graph_muse_glimmer` (`llamacpp_mtmd_muse-glimmer.cpp`).
//    Text-only Phase 7A skips all vision prefixes cleanly (`0 B` VRAM).
// ============================================================================
struct MuseGlimmerVitG14Meta {
    static constexpr VisionKind kVisionKind            = VisionKind::kMuseGlimmerVitG14;
    static constexpr const char* kProjectorType        = "muse-glimmer-1.5";
    static constexpr int        kLayers                = 50;
    static constexpr int        kHiddenSize            = 1536;
    static constexpr int        kIntermediateSize      = 8960;
    static constexpr int        kNumHeads              = 16;
    static constexpr int        kHeadDim               = 96;      // 1536 / 16
    static constexpr int        kPatchSize             = 14;
    static constexpr int        kMergeSize             = 2;       // 2x2 pixel-shuffle spatial merge
    static constexpr int        kPosEmbHeight          = 32;
    static constexpr int        kPosEmbWidth           = 32;
    static constexpr int        kPosEmbTokens          = 1024;    // 32 x 32 learned pos_emb grid
    static constexpr int        kNominalImageSize      = 896;     // 32 * 14 * 2
    static constexpr int        kWindowSparseFactor    = 4;       // 4:1 sparse block-diagonal window attn
    static constexpr int        kPatchTemporal         = 2;       // pt=2 Conv3d temporal merge (.0/.1 slabs)
    static constexpr int        kVideoCompressionRatio = 4;       // 2x2 spatial avg pool on video frames
    static constexpr float      kRopeTheta2D           = 10000.0f;
    static constexpr float      kLayerNormEps          = 1e-5f;
    static constexpr bool       kUseGeluErf            = true;    // Exact GELU_ERF
    static constexpr bool       kBf16MatmulAccum       = true;    // GGML_PREC_BF16 per llama.cpp #35195
    static constexpr bool       kUseIjPosEncoding      = true;    // Muse-Glimmer 1.5 ij pos_emb
    // 3-layer projector MLP: pixel-shuffle 6144 -> 4096 (GELU_ERF) -> 4096 (GELU_ERF) -> 6656
    static constexpr int        kMlpInDim              = 6144;    // 1536 * 2 * 2
    static constexpr int        kMlpHidden1Dim         = 4096;
    static constexpr int        kMlpHidden2Dim         = 4096;
    static constexpr int        kMlpOutDim             = 6656;    // Matches MuseGlimmer15SpecT::kEmbd
    static constexpr int        kImageTokenId          = 200092;
    static constexpr int        kVideoTokenId          = 200091;
    static constexpr int        kMmprojTotalTensors    = 810;     // 807 v.* + 3 mm.*
    static constexpr bool       kUsesMrope             = false;   // Text backbone stays 1D NORM RoPE / NoPE!

    // Global full-attention layers inside ViT-G/14: every 4th ((L+1)%4==0) PLUS final layer L=49
    // (13 global + 37 window = 50L, exact match to hf_base_config.json & mtmd_graph_muse_glimmer:91).
    static constexpr bool is_global_layer(int L) {
        return (L >= 0 && L < kLayers) && ((L == kLayers - 1) || (((L + 1) % kWindowSparseFactor) == 0));
    }

    static constexpr int global_layer_count() {
        int c = 0;
        for (int L = 0; L < kLayers; ++L) if (is_global_layer(L)) ++c;
        return c;
    }

    static constexpr int window_layer_count() {
        return kLayers - global_layer_count();
    }
};
static_assert(MuseGlimmerVitG14Meta::global_layer_count() == 13 &&
              MuseGlimmerVitG14Meta::window_layer_count() == 37,
              "ViT-G/14 4:1 window/global schedule invariant");
static_assert(!MuseGlimmerVitG14Meta::kUsesMrope && !MuseGlimmer15_TP2_Spec::kUsesMrope,
              "Muse-Glimmer-1.5 text backbone must NEVER use M-RoPE");

// ============================================================================
// 3. Runtime Configuration, DFlash-2 Logit Inheritance & Fine-Tune Contract
// ============================================================================
struct DFlash2LogitTransform {
    float output_multiplier   = MuseGlimmer15_TP2_Spec::kOutputMultiplier;   // 0.19611613513818404f
    float final_logit_softcap = MuseGlimmer15_TP2_Spec::kFinalLogitSoftcap;  // 20.0f
    bool  dflash_softcap_post = false;                                       // false = pre-selector softcap
    bool  inherited_from_target = true;
};

struct DFlash2Config {
    static constexpr RopeKind kRopeKind = RopeKind::kNeox;  // DFlash-2 assistant uses NEOX rotate_half RoPE!

    bool enabled                        = false;
    int  n_layers                       = 5;
    int  n_embd                         = 6656;
    int  n_ffn                          = 19968;
    int  n_q_heads                      = 32;
    int  n_kv_heads                     = 8;
    int  head_dim                       = 128;
    int  sliding_window                 = 2048;
    int  block_size                     = 16;
    int  mask_token_id                  = 201818;
    int  conv_kernel_size               = 2;
    int  conv_group_size                = 16;
    int  selector_rank                  = 256;
    int  selector_top_k                 = 16;
    int  n_vocab                        = 202048;       // Checked against target model runtime n_vocab!
    bool host_selector_tables           = true;         // Keep 200.6 MiB prev/next codebooks in host RAM
    // Upstream audit catches #1 & #3 (V035_REFRESH_AUDIT.md §3):
    //   - MuseGlimmerAssistantModel does NOT unpermute Q/K, so DFlash-2 GGUFs use NEOX (rotate_half)
    //     RoPE on all 5 layers even while target MuseGlimmer15 uses NORM consecutive-pair RoPE on SWA!
    //   - Both Unsloth & Meta DFlash-2 GGUFs omit `dflash.logit_scale`, `dflash.final_logit_softcapping`,
    //     and `dflash.selector_softcap_after_correction`. Our engine MUST inherit target output_multiplier
    //     and softcap=20.0 (`dflash_softcap_post = false` = pre-selector softcap).
    bool  rope_is_neox                  = true;
    bool  inherit_target_logit_transform = true;
    float output_multiplier             = MuseGlimmer15_TP2_Spec::kOutputMultiplier;   // 0.19611613513818404f
    float final_logit_softcap           = MuseGlimmer15_TP2_Spec::kFinalLogitSoftcap;  // 20.0f
    bool  dflash_softcap_post           = false;        // false = pre-selector softcap; true = post-correction
    bool  enable_p0_prewarm             = true;         // v0.3.0 P0 prewarm of DFlash-2 graphs & ngram before decode
    QuantType weight_quant              = QuantType::kQ4_K;
    // Exact 0-based post-layer output tap indices from meta-models/Muse-Glimmer-1.5-30B-assistant/config.json.
    // Equivalent to GGUF `dflash.target_layers = [2, 14, 26, 38, 50]` (pre-layer input indices = tap + 1)!
    std::array<int, 5> target_output_layers = {1, 13, 25, 37, 49};

    constexpr int gguf_input_tap_layer(int idx) const {
        return target_output_layers[static_cast<size_t>(idx)] + 1;
    }

    // Resolve effective draft logit transform feeding DFlash-2 candidate_selector.
    // When stock GGUFs omit scale/softcap KV keys and `inherit_target_logit_transform == true`,
    // inherits exact target `output_multiplier` (0.19611613513818404f) and `softcap` (20.0f).
    constexpr DFlash2LogitTransform resolve_logit_transform(
        float target_output_multiplier,
        float target_final_logit_softcap,
        bool  gguf_has_logit_scale   = false,
        float gguf_logit_scale       = 0.0f,
        bool  gguf_has_softcap       = false,
        float gguf_softcap           = 0.0f,
        bool  gguf_has_softcap_post  = false,
        bool  gguf_softcap_post      = false) const
    {
        DFlash2LogitTransform t{};
        t.dflash_softcap_post = gguf_has_softcap_post ? gguf_softcap_post : dflash_softcap_post;
        if (gguf_has_logit_scale) {
            t.output_multiplier = gguf_logit_scale;
            t.inherited_from_target = false;
        } else if (inherit_target_logit_transform) {
            t.output_multiplier = target_output_multiplier;
            t.inherited_from_target = true;
        } else {
            t.output_multiplier = output_multiplier;
            t.inherited_from_target = false;
        }
        if (gguf_has_softcap) {
            t.final_logit_softcap = gguf_softcap;
        } else if (inherit_target_logit_transform) {
            t.final_logit_softcap = target_final_logit_softcap;
        } else {
            t.final_logit_softcap = final_logit_softcap;
        }
        return t;
    }
};

struct Glimmer15RuntimeConfig {
    int   tp                      = 2;
    int   n_layers                = MuseGlimmer15_TP2_Spec::kLayers;         // 52
    int   n_embd                  = MuseGlimmer15_TP2_Spec::kEmbd;           // 6656
    int   n_ffn                   = MuseGlimmer15_TP2_Spec::kDenseFfn;       // 19968
    int   n_q_heads               = MuseGlimmer15_TP2_Spec::kQsaQHeads;      // 32
    int   n_kv_heads              = MuseGlimmer15_TP2_Spec::kQsaKvHeads;     // 2
    int   head_dim                = MuseGlimmer15_TP2_Spec::kQsaHeadDim;     // 128
    int   swa_window              = MuseGlimmer15_TP2_Spec::kSwaWindow;      // 2048
    int   swa_ring_cap            = MuseGlimmer15_TP2_Spec::kSwaRingCap;     // 4096 (or 2112 tight)
    int   max_ctx                 = MuseGlimmer15_TP2_Spec::kMaxPositionEmbd;// 1048576
    // RUNTIME-DRIVEN vocabulary size (loaded from GGUF metadata / output.weight rows;
    // supports drop-in community fine-tunes with resized token_embd & lm_head!).
    int   n_vocab                 = MuseGlimmer15_TP2_Spec::kVocab;          // 202048 base default
    float rms_norm_eps            = MuseGlimmer15_TP2_Spec::kRmsEps;         // 1e-5
    float post_norm_eps           = MuseGlimmer15_TP2_Spec::kPostNormEps;    // 1e-8
    float rope_theta_swa          = MuseGlimmer15_TP2_Spec::kRopeBase;       // 500000.0
    float qk_scale_factor         = MuseGlimmer15_TP2_Spec::kQkScaleFactor;  // 3.87
    float output_multiplier       = MuseGlimmer15_TP2_Spec::kOutputMultiplier; // 0.19611613513818404
    float final_logit_softcap     = MuseGlimmer15_TP2_Spec::kFinalLogitSoftcap; // 20.0
    RopeKind target_swa_rope_kind    = RopeKind::kNorm;  // Target SWA uses consecutive-pair NORM RoPE
    RopeKind target_global_rope_kind = RopeKind::kNoPe;  // Target Global layers (L%4==3) are NoPE
    bool     uses_mrope              = false;            // Text backbone NEVER uses M-RoPE
    // Sampling defaults from generation_config.json
    int   bos_token_id            = 200000;
    int   eos_token_id_0          = 200001;
    int   eos_token_id_1          = 200008;  // <|eot|>
    int   pad_token_id            = 200018;
    float default_temp            = 1.0f;
    float default_top_p           = 0.95f;
    int   default_top_k           = 64;
    // Storage & runtime switches
    bool  host_staged_embed       = true;    // Keep token_embd in host RAM (13.3 KB/tok lookup, saves 0.7-1.3 GiB/card)
    // CRITICAL (V035_REFRESH_AUDIT.md §3 #2): `norms_have_plus1_offset` applies STRICTLY to the
    // 4 per-layer `*layernorm.weight` tensors (`kAttnNorm`, `kAttnPostNorm`, `kFfnNorm`, `kFfnPostNorm`)
    // when reading raw HF safetensors — NEVER to `output_norm.weight` (`model.language_model.norm.weight`),
    // which ALWAYS uses shift 0.0! GGUF folds +1 at conversion time so GGUF sets this to false.
    bool  norms_have_plus1_offset = false;
    bool  has_chat_template       = true;    // Honored dynamically from GGUF `tokenizer.chat_template`
    bool  dc_box_enabled          = false;   // Opt-in v0.3.0 P3 DC-Box on the 13 Global NoPE layers
    DFlash2Config drafter{};

    // Layer schedule: defaults to official 3:1 SWA/Global NoPE (`L % 4 == 3` global).
    std::array<bool, 52> layer_is_global = []() {
        std::array<bool, 52> a{};
        for (int L = 0; L < 52; ++L) a[static_cast<size_t>(L)] = ((L % 4) == 3);
        return a;
    }();

    constexpr RuntimeVocabLayout vocab_layout() const {
        return RuntimeVocabLayout{n_vocab, tp};
    }

    constexpr int global_layer_count() const {
        int c = 0;
        for (int L = 0; L < n_layers; ++L) if (layer_is_global[static_cast<size_t>(L)]) ++c;
        return c;
    }

    constexpr int swa_layer_count() const {
        return n_layers - global_layer_count();
    }

    constexpr DFlash2LogitTransform effective_drafter_logit_transform(
        bool  gguf_has_logit_scale  = false,
        float gguf_logit_scale      = 0.0f,
        bool  gguf_has_softcap      = false,
        float gguf_softcap          = 0.0f,
        bool  gguf_has_softcap_post = false,
        bool  gguf_softcap_post     = false) const
    {
        return drafter.resolve_logit_transform(
            output_multiplier, final_logit_softcap,
            gguf_has_logit_scale, gguf_logit_scale,
            gguf_has_softcap, gguf_softcap,
            gguf_has_softcap_post, gguf_softcap_post);
    }
};

struct FinetuneCompatReport {
    bool ok                    = false;
    bool vocab_resized         = false;
    bool dflash2_usable        = false;
    bool fell_back_to_spec0    = false;
    int  rank0_vocab_rows      = 0;
    int  rank1_vocab_rows      = 0;
    const char* diagnostic     = "ok";
};

constexpr FinetuneCompatReport validate_finetune_compat(
    const Glimmer15RuntimeConfig& cfg,
    int embd_rows,
    int lm_head_rows)
{
    FinetuneCompatReport rep{};
    if (cfg.tp != 1 && cfg.tp != 2) {
        rep.diagnostic = "unsupported tp (must be 1 or 2)";
        return rep;
    }
    if (embd_rows <= 0 || lm_head_rows <= 0 || embd_rows != lm_head_rows) {
        rep.diagnostic = "token_embd and lm_head vocab rows mismatch";
        return rep;
    }
    if (cfg.n_vocab != embd_rows) {
        rep.diagnostic = "runtime n_vocab does not match tensor row count";
        return rep;
    }
    const RuntimeVocabLayout vl = cfg.vocab_layout();
    if (!vl.valid()) {
        rep.diagnostic = "invalid RuntimeVocabLayout";
        return rep;
    }
    rep.rank0_vocab_rows = vl.row_count(0);
    rep.rank1_vocab_rows = (cfg.tp == 2) ? vl.row_count(1) : 0;
    if (rep.rank0_vocab_rows + rep.rank1_vocab_rows != cfg.n_vocab) {
        rep.diagnostic = "TP vocab split conservation failed";
        return rep;
    }
    rep.vocab_resized = (cfg.n_vocab != MuseGlimmer15_TP2_Spec::kVocab);
    if (cfg.drafter.enabled) {
        if (!cfg.drafter.rope_is_neox) {
            rep.diagnostic = "DFlash-2 drafter MUST use NEOX RoPE (rope_is_neox == true)";
            return rep;
        }
        if (cfg.drafter.n_vocab == cfg.n_vocab && cfg.drafter.n_embd == cfg.n_embd) {
            rep.dflash2_usable = true;
            rep.diagnostic = "ok (dflash2 active)";
        } else {
            // Community fine-tune with resized vocab: cleanly fall back to --spec 0!
            rep.dflash2_usable = false;
            rep.fell_back_to_spec0 = true;
            rep.diagnostic = "vocab resized vs base dflash2; clean fallback to --spec 0";
        }
    } else {
        rep.dflash2_usable = false;
        rep.diagnostic = "ok (--spec 0 pure dense)";
    }
    rep.ok = true;
    return rep;
}

// ============================================================================
// 4. GGUF & HF Tensor Name Mapper with Clean Vision-Tensor Skip Filter,
//    Strict Per-Layer +1.0 Norm Offset Rule, & NVFP4 .scale/.input_scale Support
// ============================================================================
enum class TensorRole : uint8_t {
    kUnknown      = 0,
    kIgnoreVision = 1,  // ViT-G/14 perception encoder / adapter / projector (0 B in text-only bring-up)
    kTokenEmbd    = 2,
    kOutputNorm   = 3,  // ALWAYS shift 0.0 (NEVER +1.0 offset, even in raw HF safetensors!)
    kLmHead       = 4,
    kAttnNorm     = 5,  // Per-layer *layernorm.weight (+1.0 in raw HF safetensors; 0.0 in GGUF)
    kAttnPostNorm = 6,  // Per-layer *layernorm.weight (+1.0 in raw HF safetensors; 0.0 in GGUF)
    kAttnQ        = 7,
    kAttnK        = 8,
    kAttnV        = 9,
    kAttnGate     = 10, // Gated attention sigmoid projection [4096, 6656]
    kAttnO        = 11,
    kAttnQNorm    = 12, // Synthesized in GGUF (all 3.87); absent in raw HF safetensors
    kAttnKNorm    = 13, // Synthesized in GGUF (all 1.00); absent in raw HF safetensors
    kFfnNorm      = 14, // Per-layer *layernorm.weight (+1.0 in raw HF safetensors; 0.0 in GGUF)
    kFfnPostNorm  = 15, // Per-layer *layernorm.weight (+1.0 in raw HF safetensors; 0.0 in GGUF)
    kFfnGate      = 16,
    kFfnUp        = 17,
    kFfnDown      = 18,
};

enum class TensorAuxKind : uint8_t {
    kWeight          = 0,  // Primary weight tensor (`*.weight`)
    kNvfp4Scale      = 1,  // NVFP4 tensor-level F32[1] weight scale (`*.scale`)
    kNvfp4InputScale = 2,  // NVFP4 F32[1] activation input scale (`*.input_scale`, FFN only)
};

enum class ShardingPolicy : uint8_t {
    kIgnored          = 0,
    kReplicated       = 1,  // Full copy on every TP rank (norms, small vectors, NVFP4 scalar scales)
    kRowSplitTp       = 2,  // Split output rows [N/TP, K] (Q, K, V, attn_gate, ffn_gate, ffn_up)
    kColSplitTp       = 3,  // Split input cols  [N, K/TP] -> requires TP AR (attn_o, ffn_down)
    kVocabRowSplitTp  = 4,  // Split runtime n_vocab rows via RuntimeVocabLayout (lm_head)
    kHostOrReplicated = 5,  // token_embd: host-staged LUT (default) or replicated VRAM
};

// Strictly restricts +1.0 centered RMSNorm offset to ONLY the 4 per-layer `*layernorm.weight`
// tensors (NEVER `output_norm.weight`, `attn_q_norm`, or `attn_k_norm`!).
constexpr bool is_per_layer_centered_norm(TensorRole role) {
    return role == TensorRole::kAttnNorm     ||
           role == TensorRole::kAttnPostNorm ||
           role == TensorRole::kFfnNorm      ||
           role == TensorRole::kFfnPostNorm;
}

constexpr float norm_weight_shift(TensorRole role, bool norms_have_plus1_offset) {
    return (norms_have_plus1_offset && is_per_layer_centered_norm(role)) ? 1.0f : 0.0f;
}

struct MappedTensorInfo {
    TensorRole     role               = TensorRole::kUnknown;
    TensorAuxKind  aux_kind           = TensorAuxKind::kWeight;
    ShardingPolicy sharding           = ShardingPolicy::kIgnored;
    int            layer              = -1;     // 0..51 for per-layer tensors, -1 for global/ignored
    bool           from_hf_name       = false;  // true if raw HF safetensors name
    bool           needs_plus1_offset = false;  // true ONLY for the 4 HF per-layer *layernorm.weight tensors!
    bool           requires_ar        = false;  // true for attn_o.weight and ffn_down.weight
};

namespace detail {

constexpr bool starts_with(std::string_view s, std::string_view pfx) {
    return s.size() >= pfx.size() && s.substr(0, pfx.size()) == pfx;
}

constexpr bool ends_with(std::string_view s, std::string_view sfx) {
    return s.size() >= sfx.size() && s.substr(s.size() - sfx.size()) == sfx;
}

inline bool parse_nonneg_int(std::string_view s, int& out) {
    if (s.empty()) return false;
    int v = 0;
    for (char c : s) {
        if (c < '0' || c > '9') return false;
        v = v * 10 + (c - '0');
        if (v > 10000) return false;
    }
    out = v;
    return true;
}

}  // namespace detail

// Clean vision-prefix skip filter for Phase 7A text-only bring-up (`0 B` VRAM for ViT-G/14).
constexpr bool is_vision_tensor_prefix(std::string_view name) {
    return detail::starts_with(name, "model.vision_tower.")      ||
           detail::starts_with(name, "model.vision_adapter.")    ||
           detail::starts_with(name, "model.vision_projection.") ||
           detail::starts_with(name, "vision_tower.")            ||
           detail::starts_with(name, "vision_adapter.")          ||
           detail::starts_with(name, "vision_projection.")       ||
           detail::starts_with(name, "v.")                       ||
           detail::starts_with(name, "mm.")                      ||
           detail::starts_with(name, "vision.");
}

// Maps BOTH GGUF tensor names (`blk.{L}.*`, `token_embd.weight`, `output.weight`, NVFP4 `*.scale`
// / `*.input_scale`) AND raw Hugging Face safetensors names (`model.language_model.layers.{L}.*`,
// `lm_head.weight`), while cleanly filtering out all ViT-G/14 perception-encoder vision tensors.
inline MappedTensorInfo resolve_tensor_name(std::string_view name) {
    MappedTensorInfo m{};

    // 1. Vision / multimodal ignore filter (both HF and GGUF mmproj / merged prefixes)
    if (is_vision_tensor_prefix(name)) {
        m.role     = TensorRole::kIgnoreVision;
        m.sharding = ShardingPolicy::kIgnored;
        return m;
    }

    // 2. Non-layer global tensors (GGUF, NVFP4 auxiliary scales, & HF)
    if (name == "token_embd.weight") {
        m.role = TensorRole::kTokenEmbd; m.sharding = ShardingPolicy::kHostOrReplicated; return m;
    }
    if (name == "model.language_model.embed_tokens.weight" || name == "model.embed_tokens.weight") {
        m.role = TensorRole::kTokenEmbd; m.sharding = ShardingPolicy::kHostOrReplicated; m.from_hf_name = true; return m;
    }
    if (name == "output_norm.weight") {
        // NEVER +1.0 offset!
        m.role = TensorRole::kOutputNorm; m.sharding = ShardingPolicy::kReplicated; m.needs_plus1_offset = false; return m;
    }
    if (name == "model.language_model.norm.weight" || name == "model.norm.weight") {
        // CRITICAL: Even in raw HF safetensors, final norm (`MuseGlimmerRMSNorm`) has shift 0.0!
        m.role = TensorRole::kOutputNorm; m.sharding = ShardingPolicy::kReplicated;
        m.from_hf_name = true; m.needs_plus1_offset = false; return m;
    }
    if (name == "output.weight") {
        m.role = TensorRole::kLmHead; m.sharding = ShardingPolicy::kVocabRowSplitTp; return m;
    }
    if (name == "output.scale") {
        m.role = TensorRole::kLmHead; m.aux_kind = TensorAuxKind::kNvfp4Scale; m.sharding = ShardingPolicy::kReplicated; return m;
    }
    if (name == "output.input_scale") {
        m.role = TensorRole::kLmHead; m.aux_kind = TensorAuxKind::kNvfp4InputScale; m.sharding = ShardingPolicy::kReplicated; return m;
    }
    if (name == "lm_head.weight") {
        m.role = TensorRole::kLmHead; m.sharding = ShardingPolicy::kVocabRowSplitTp; m.from_hf_name = true; return m;
    }

    // 3. GGUF per-layer tensors: `blk.<L>.<stem>.<weight|scale|input_scale>`
    if (detail::starts_with(name, "blk.")) {
        const std::string_view rest = name.substr(4);
        const size_t dot = rest.find('.');
        int L = -1;
        if (dot == std::string_view::npos || !detail::parse_nonneg_int(rest.substr(0, dot), L)) {
            return m;
        }
        const std::string_view suf = rest.substr(dot + 1);
        m.layer = L;
        m.from_hf_name = false;
        m.needs_plus1_offset = false;  // GGUF folds +1 into the 4 per-layer norms at conversion time

        TensorAuxKind aux = TensorAuxKind::kWeight;
        std::string_view stem{};
        if (detail::ends_with(suf, ".weight")) {
            aux = TensorAuxKind::kWeight;
            stem = suf.substr(0, suf.size() - 7);
        } else if (detail::ends_with(suf, ".input_scale")) {
            aux = TensorAuxKind::kNvfp4InputScale;
            stem = suf.substr(0, suf.size() - 12);
        } else if (detail::ends_with(suf, ".scale")) {
            aux = TensorAuxKind::kNvfp4Scale;
            stem = suf.substr(0, suf.size() - 6);
        } else {
            return m;
        }
        m.aux_kind = aux;

        if      (stem == "attn_norm")           { m.role = TensorRole::kAttnNorm;     m.sharding = ShardingPolicy::kReplicated; }
        else if (stem == "post_attention_norm") { m.role = TensorRole::kAttnPostNorm; m.sharding = ShardingPolicy::kReplicated; }
        else if (stem == "attn_q")              { m.role = TensorRole::kAttnQ;        m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (stem == "attn_k")              { m.role = TensorRole::kAttnK;        m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (stem == "attn_v")              { m.role = TensorRole::kAttnV;        m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (stem == "attn_gate")           { m.role = TensorRole::kAttnGate;     m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (stem == "attn_output")         { m.role = TensorRole::kAttnO;        m.sharding = ShardingPolicy::kColSplitTp; m.requires_ar = (aux == TensorAuxKind::kWeight); }
        else if (stem == "attn_q_norm")         { m.role = TensorRole::kAttnQNorm;    m.sharding = ShardingPolicy::kReplicated; }
        else if (stem == "attn_k_norm")         { m.role = TensorRole::kAttnKNorm;    m.sharding = ShardingPolicy::kReplicated; }
        else if (stem == "ffn_norm")            { m.role = TensorRole::kFfnNorm;      m.sharding = ShardingPolicy::kReplicated; }
        else if (stem == "post_ffw_norm")       { m.role = TensorRole::kFfnPostNorm;  m.sharding = ShardingPolicy::kReplicated; }
        else if (stem == "ffn_gate")            { m.role = TensorRole::kFfnGate;      m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (stem == "ffn_up")              { m.role = TensorRole::kFfnUp;        m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (stem == "ffn_down")            { m.role = TensorRole::kFfnDown;      m.sharding = ShardingPolicy::kColSplitTp; m.requires_ar = (aux == TensorAuxKind::kWeight); }

        if (m.role != TensorRole::kUnknown && aux != TensorAuxKind::kWeight) {
            // Scalar F32[1] NVFP4 scales are replicated across TP ranks.
            m.sharding = ShardingPolicy::kReplicated;
        }
        return m;
    }

    // 4. HF safetensors per-layer tensors: `model.language_model.layers.<L>.<suffix>` (or `model.layers.<L>.<suffix>`)
    std::string_view hf_rest{};
    if (detail::starts_with(name, "model.language_model.layers.")) {
        hf_rest = name.substr(28);
    } else if (detail::starts_with(name, "model.layers.")) {
        hf_rest = name.substr(13);
    }
    if (!hf_rest.empty()) {
        const size_t dot = hf_rest.find('.');
        int L = -1;
        if (dot == std::string_view::npos || !detail::parse_nonneg_int(hf_rest.substr(0, dot), L)) {
            return m;
        }
        const std::string_view suf = hf_rest.substr(dot + 1);
        m.layer = L;
        m.from_hf_name = true;

        if      (suf == "input_layernorm.weight")              { m.role = TensorRole::kAttnNorm;     m.sharding = ShardingPolicy::kReplicated; m.needs_plus1_offset = true; }
        else if (suf == "post_attention_layernorm.weight")     { m.role = TensorRole::kAttnPostNorm; m.sharding = ShardingPolicy::kReplicated; m.needs_plus1_offset = true; }
        else if (suf == "self_attn.q_proj.weight")             { m.role = TensorRole::kAttnQ;        m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (suf == "self_attn.k_proj.weight")             { m.role = TensorRole::kAttnK;        m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (suf == "self_attn.v_proj.weight")             { m.role = TensorRole::kAttnV;        m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (suf == "self_attn.gate_proj.weight")          { m.role = TensorRole::kAttnGate;     m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (suf == "self_attn.o_proj.weight")             { m.role = TensorRole::kAttnO;        m.sharding = ShardingPolicy::kColSplitTp; m.requires_ar = true; }
        else if (suf == "pre_feedforward_layernorm.weight")    { m.role = TensorRole::kFfnNorm;      m.sharding = ShardingPolicy::kReplicated; m.needs_plus1_offset = true; }
        else if (suf == "post_feedforward_layernorm.weight")   { m.role = TensorRole::kFfnPostNorm;  m.sharding = ShardingPolicy::kReplicated; m.needs_plus1_offset = true; }
        else if (suf == "mlp.gate_proj.weight")                { m.role = TensorRole::kFfnGate;      m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (suf == "mlp.up_proj.weight")                  { m.role = TensorRole::kFfnUp;        m.sharding = ShardingPolicy::kRowSplitTp; }
        else if (suf == "mlp.down_proj.weight")                { m.role = TensorRole::kFfnDown;      m.sharding = ShardingPolicy::kColSplitTp; m.requires_ar = true; }
        return m;
    }

    return m;
}

// ============================================================================
// 5. Exact VRAM & KV Cache Budget Calculator (TP=1 / TP=2, 4K..1M, B=1..8)
//    Supports Q4_K, Q6_K, Q8_0, IQ4_XS, and NVFP4 (GGML_TYPE_NVFP4 = 40).
// ============================================================================
struct MemoryBudgetRequest {
    QuantType     body_quant       = QuantType::kQ4_K;
    QuantType     head_quant       = QuantType::kQ6_K;
    QuantType     embed_quant      = QuantType::kQ4_K;
    KvQuantFormat swa_kv_fmt       = KvQuantFormat::kFP16;      // Meta QAD keeps SWA FP16
    KvQuantFormat global_kv_fmt    = KvQuantFormat::kINT8_G32;  // FP16 / INT8 / Q4_1 / NVFP4
    int           ctx_per_slot     = 131072;                    // Global KV length per concurrent slot
    int           batch_slots      = 1;                         // Concurrent continuous-batching slots (B=1..8)
    uint64_t      card_vram_bytes  = 25701081088ULL;            // 23.936 GiB usable per RX 7900 XTX
    uint64_t      runtime_ovh_bytes = 912680550ULL;             // ~870 MiB (ROCm ctx + OwnDispatch + >=256 MiB PF scratch)
};

struct MemoryBudgetReport {
    uint64_t total_text_params         = 0;
    uint64_t card0_layer_weight_bytes  = 0;
    uint64_t card0_lm_head_bytes       = 0;
    uint64_t card0_embed_vram_bytes    = 0;
    uint64_t card0_norm_bytes          = 0;
    uint64_t card0_nvfp4_scale_bytes   = 0;
    uint64_t card0_swa_kv_bytes        = 0;
    uint64_t card0_global_kv_bytes     = 0;
    uint64_t card0_dc_box_bytes        = 0;  // Optional v0.3.0 P3 DC-Box (13 Global NoPE layers, 272 B/page)
    uint64_t card0_drafter_bytes       = 0;
    uint64_t card0_drafter_kv_bytes    = 0;
    uint64_t card0_total_bytes         = 0;
    uint64_t card1_total_bytes         = 0;
    uint64_t active_decode_read_card   = 0;  // Bytes streamed from GDDR6 per card on B=1 T=1 step
    int64_t  card0_free_bytes          = 0;
    bool     fits_in_vram              = false;
};

constexpr MemoryBudgetReport estimate_memory_budget(
    const Glimmer15RuntimeConfig& cfg,
    const MemoryBudgetRequest& req)
{
    MemoryBudgetReport r{};
    const uint64_t H   = static_cast<uint64_t>(cfg.n_embd);
    const uint64_t F   = static_cast<uint64_t>(cfg.n_ffn);
    const uint64_t QD  = static_cast<uint64_t>(cfg.n_q_heads * cfg.head_dim);
    const uint64_t KVD = static_cast<uint64_t>(cfg.n_kv_heads * cfg.head_dim);
    const uint64_t V   = static_cast<uint64_t>(cfg.n_vocab);
    const uint64_t NL  = static_cast<uint64_t>(cfg.n_layers);
    const uint64_t TP  = static_cast<uint64_t>(cfg.tp);

    // Exact per-layer matrix params: Q(4096) + K(256) + V(256) + Gate(4096) + O(4096) + 3*FFN(19968)
    const uint64_t attn_params_layer = (QD + 2ULL * KVD + QD + QD) * H;
    const uint64_t ffn_params_layer  = 3ULL * F * H;
    const uint64_t mat_params_layer  = attn_params_layer + ffn_params_layer;
    const uint64_t norm_params_total = NL * (4ULL * H + 2ULL * static_cast<uint64_t>(cfg.head_dim)) + H;
    r.total_text_params = NL * mat_params_layer + 2ULL * V * H + norm_params_total;

    // Per-card sharded layer weights (TP=1 or TP=2)
    const uint64_t layer_bytes_all = NL * tensor_quant_bytes(mat_params_layer, req.body_quant);
    r.card0_layer_weight_bytes     = layer_bytes_all / TP;

    // Dynamic n_vocab lm_head sharded via RuntimeVocabLayout
    const RuntimeVocabLayout vl = cfg.vocab_layout();
    r.card0_lm_head_bytes       = tensor_quant_bytes(static_cast<uint64_t>(vl.row_count(0)) * H, req.head_quant);
    const uint64_t c1_head_b    = (cfg.tp == 2)
                                ? tensor_quant_bytes(static_cast<uint64_t>(vl.row_count(1)) * H, req.head_quant)
                                : 0ULL;

    // Token embeddings: host-staged LUT (0 B VRAM) or replicated VRAM
    r.card0_embed_vram_bytes = cfg.host_staged_embed ? 0ULL : tensor_quant_bytes(V * H, req.embed_quant);
    r.card0_norm_bytes       = norm_params_total * 4ULL;  // FP32 replicated on each card
    if (req.body_quant == QuantType::kNVFP4) {
        r.card0_nvfp4_scale_bytes = Nvfp4GgufDescriptor::scale_tensor_bytes();  // 2,292 B replicated
    }

    // KV Cache per card
    const uint64_t loc_kv_heads = static_cast<uint64_t>(cfg.n_kv_heads / cfg.tp);
    const uint64_t n_swa        = static_cast<uint64_t>(cfg.swa_layer_count());
    const uint64_t n_glob       = static_cast<uint64_t>(cfg.global_layer_count());
    const uint64_t B            = static_cast<uint64_t>(req.batch_slots > 0 ? req.batch_slots : 1);

    r.card0_swa_kv_bytes = B * n_swa * static_cast<uint64_t>(cfg.swa_ring_cap) * loc_kv_heads
                         * kv_bytes_per_tok_head(req.swa_kv_fmt, cfg.head_dim);
    r.card0_global_kv_bytes = B * n_glob * static_cast<uint64_t>(req.ctx_per_slot) * loc_kv_heads
                            * kv_bytes_per_tok_head(req.global_kv_fmt, cfg.head_dim);

    // Optional v0.3.0 P3 DC-Box on the 13 Global NoPE layers (272 B per 8-token page for HD=128)
    if (cfg.dc_box_enabled) {
        const uint64_t pages_per_slot = (static_cast<uint64_t>(req.ctx_per_slot) + 7ULL) / 8ULL;
        r.card0_dc_box_bytes = B * n_glob * pages_per_slot * loc_kv_heads * 272ULL;
    }

    // Optional DFlash-2 Drafter (Card 0 only, 0 B on Card 1)
    if (cfg.drafter.enabled) {
        const auto& df = cfg.drafter;
        const uint64_t dH   = static_cast<uint64_t>(df.n_embd);
        const uint64_t dF   = static_cast<uint64_t>(df.n_ffn);
        const uint64_t dQD  = static_cast<uint64_t>(df.n_q_heads * df.head_dim);
        const uint64_t dKVD = static_cast<uint64_t>(df.n_kv_heads * df.head_dim);
        const uint64_t dConvProj = 2ULL * static_cast<uint64_t>(df.conv_kernel_size)
                                 * static_cast<uint64_t>(df.n_embd / df.conv_group_size);
        const uint64_t fc_params = dH * (5ULL * dH);
        const uint64_t per_dlayer_mat = (2ULL * dQD + 2ULL * dKVD + 3ULL * dF + 2ULL * dConvProj) * dH;
        const uint64_t sel_hidden_p   = static_cast<uint64_t>(df.selector_rank) * dH;
        const uint64_t sel_cb_p       = 2ULL * static_cast<uint64_t>(df.n_vocab) * static_cast<uint64_t>(df.selector_rank);
        const uint64_t conv_base_norm_b = static_cast<uint64_t>(df.n_layers) * (4ULL * dH * 2ULL + 2ULL * dH * 4ULL) + 2ULL * dH * 4ULL;

        uint64_t df_vram = tensor_quant_bytes(fc_params + static_cast<uint64_t>(df.n_layers) * per_dlayer_mat, df.weight_quant)
                         + tensor_quant_bytes(sel_hidden_p, QuantType::kBF16)
                         + conv_base_norm_b;
        if (!df.host_selector_tables) {
            df_vram += tensor_quant_bytes(sel_cb_p, QuantType::kBF16);
        }
        r.card0_drafter_bytes = df_vram;
        // 5 drafter layers x 8 KV heads x 2048 sliding window x 128 x 2 (K+V) x 2 B (FP16) = 40.0 MiB/slot
        r.card0_drafter_kv_bytes = B * static_cast<uint64_t>(df.n_layers) * static_cast<uint64_t>(df.sliding_window)
                                 * static_cast<uint64_t>(df.n_kv_heads)
                                 * kv_bytes_per_tok_head(KvQuantFormat::kFP16, df.head_dim);
    }

    r.card0_total_bytes = r.card0_layer_weight_bytes + r.card0_lm_head_bytes + r.card0_embed_vram_bytes
                        + r.card0_norm_bytes + r.card0_nvfp4_scale_bytes
                        + r.card0_swa_kv_bytes + r.card0_global_kv_bytes + r.card0_dc_box_bytes
                        + r.card0_drafter_bytes + r.card0_drafter_kv_bytes + req.runtime_ovh_bytes;
    if (cfg.tp == 2) {
        r.card1_total_bytes = r.card0_layer_weight_bytes + c1_head_b + r.card0_embed_vram_bytes
                            + r.card0_norm_bytes + r.card0_nvfp4_scale_bytes
                            + r.card0_swa_kv_bytes + r.card0_global_kv_bytes + r.card0_dc_box_bytes
                            + req.runtime_ovh_bytes;
    } else {
        r.card1_total_bytes = 0ULL;
    }

    r.active_decode_read_card = r.card0_layer_weight_bytes + r.card0_lm_head_bytes
                              + r.card0_norm_bytes + r.card0_nvfp4_scale_bytes;
    r.card0_free_bytes = static_cast<int64_t>(req.card_vram_bytes) - static_cast<int64_t>(r.card0_total_bytes);
    r.fits_in_vram = (r.card0_total_bytes <= req.card_vram_bytes) &&
                     (cfg.tp == 1 || r.card1_total_bytes <= req.card_vram_bytes);
    return r;
}

}  // namespace glimmer15
}  // namespace gx
