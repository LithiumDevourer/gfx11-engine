// dfly2_loader.hpp — Unified DFly2 / DFly2.1 / DFlash-2 / MTP / DSpark Config Presets,
// ModelSpec v2 Validation, Exact HF & GGUF Schema v2 Tensor Manifests, VRAM Estimator,
// & Minimal Zero-Dep JSON Config Parser.
//
// Supports ALL 6 upcoming/active gfx11-engine drafter families with ZERO weight duplication:
//   - Muse-Glimmer-1.5-30B            : 5L DFlash-2 (NEOX RoPE, inherits target out_mult/softcap=20, 81 GGUF tensors)
//   - NemoChonk-Nano-95B              : 4L dense NoPE MQA DFly2 (`sharar-project`, blk.{22,27,32,36}, mask=999) + blk.40 MTP (29 tensors)
//   - Hy4.1-Flash                     : 5L dense DFly2.1 (`hy_v4_next_dfly` GGUF schema v2, 96 tensors, `dfly_confidence [3200,1]`)
//                                       + AngelSlim 3L LatentMoE DFly2-B6 ([33,37,41], B=6)
//   - GLM-5.3-Flash                   : AngelSlim 3L NoPE MoE DFly2-B6 (128/3+1, [35,39,43], B=6, mask=154821) + blk.45 MTP
//   - DeepSeek-V4.1-Flash-1214        : 3L SWA-128 MXFP4 MoE DSpark (`general.architecture=dflash`, 78 tensors, markov=256, `conf_proj [5376,1]`)
//                                       + AngelSlim 3L CSA2 MoE DFly2-B6 ([28,32,36], B=6, N=128)
//
// Strictly local Phase 7 prep header (pure LF, -Wall -Wextra -Werror clean under g++ & clang++).
#pragma once

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "draft_interface.hpp"

namespace gx {
namespace dfly2 {

static constexpr int kMaxDraftLayers = 8;
static constexpr int kMaxDraftBlock  = 16;

enum class DFly2Variant : uint8_t {
    kDFly2_B6_MoE   = 0,  // AngelSlim 3-layer MoE DFly2-B6 (B=6, attentive hidden correction)
    kDFly21_Dense   = 1,  // Hy4.1-Flash built-in 5-layer dense DFly2.1 (hy_v4_next_dfly v2, B=8, logit correction)
    kDFly2_DenseMqa = 2,  // NemoChonk-95B 4-layer dense NoPE MQA DFly2 (sharar-project, mask=999)
};

enum class DFly2TensorFormat : uint8_t {
    kHfSafetensors = 0,   // HF checkpoint tensor names (`model.dfly_layers.*` / `model.layers.*`)
    kGgufV2        = 1,   // GGUF schema v2 (`hy_v4_next_dfly`: `blk.{i}.*`, `dfly_fusion_*`, `dfly_correction_*`, `dfly_confidence.*`)
};

enum class DFly2MtpFusion : uint8_t {
    kNone    = 0,
    kSlot0   = 1,  // DFly2-B6 / NemoChonk DFly2: inject fused last-layer hidden state into anchor slot 0 via `gate`
    kFuse012 = 2,  // Hy4.1 DFly2.1: inject into slots 0, 1, 2 via `gate`, `gate1`, `gate2`
};

enum class DFly2MtpGateAct : uint8_t {
    kLinear = 0,   // h_s += gate * u_0   (gate starts at 0)
    kTanh   = 1,   // h_s += tanh(gate) * u_0
};

enum class DFly2CorrectionKind : uint8_t {
    kNone            = 0,
    kAttentiveHidden = 1,  // arXiv:2611.34776 Eq. 11: SwiGLU + W_c^O[Attn_ctx + g_k * Attn_blk]
    kLogitCorrection = 2,  // Hy4.1 DFly2.1: low-rank SwiGLU -> down[3072,128] -> out[128,V] + conf[3200,1]
    kSwiGluHidden    = 3,  // NemoChonk DFly2: SwiGLU hidden correction (attentive_correction=false) + conf[3072,1]
};

enum class DFly2MlpKind : uint8_t {
    kDenseSwiGlu = 0,
    kStandardMoE = 1,
    kLatentMoE   = 2,
};

enum class DFly2AttnKind : uint8_t {
    kMlaRope    = 0,  // MLA with RoPE (Hy4.1-Flash)
    kMlaNoPe    = 1,  // NoPE MLA (GLM-5.3-Flash, qk_rope_dim == 0)
    kCsa2Latent = 2,  // CSA2 compressed latent + 128-token near-window (DeepSeek-V4.1-Flash)
    kNoPeMqa    = 3,  // NoPE split K/V MQA 16Q/1KV D=256 (NemoChonk-Nano-95B DFly2)
};

// ============================================================================
// 1. Unified DFly2 / DFly2.1 Configuration
// ============================================================================
struct DFly2Config {
    DFly2Variant        variant         = DFly2Variant::kDFly2_B6_MoE;
    ModelFamily         family          = ModelFamily::kHy41Flash;
    DFly2MlpKind        mlp_kind        = DFly2MlpKind::kLatentMoE;
    DFly2AttnKind       attn_kind       = DFly2AttnKind::kMlaRope;
    DFly2MtpFusion      mtp_fusion      = DFly2MtpFusion::kSlot0;
    DFly2MtpGateAct     mtp_gate_act    = DFly2MtpGateAct::kLinear;
    DFly2CorrectionKind correction_kind = DFly2CorrectionKind::kAttentiveHidden;
    RopeKind            rope_kind       = RopeKind::kNorm;

    int   num_layers              = 3;
    int   block_size              = 6;       // 1 anchor + (block_size - 1) draft slots
    int   hidden_size             = 3072;
    int   vocab_size              = 120832;
    int   mask_token_id           = 120009;
    float rms_norm_eps            = 1e-5f;
    float swiglu_limit            = 10.0f;

    // Attention geometry (all trained drafter projections; KV read directly from target)
    int   num_heads               = 32;
    int   num_kv_heads            = 1;
    int   q_lora_rank             = 1024;    // 0 => direct q_proj without LoRA bottleneck
    int   kv_lora_rank            = 512;     // 0 for non-MLA split MQA (kNoPeMqa)
    int   qk_nope_dim             = 192;
    int   qk_rope_dim             = 64;      // 0 for NoPE (GLM-5.3, NemoChonk)
    int   v_head_dim              = 256;
    int   o_lora_rank             = 0;       // 1024 on DeepSeek-V4.1 factored wo_a/wo_b
    float rope_theta              = 1e7f;
    bool  gated_mla               = true;
    bool  learnable_sink          = true;
    bool  attn_post_proj_norm     = true;
    bool  causal_block            = false;   // true: slot s attends to block [0..s], false: bidirectional [0..B-1]

    // FFN / MoE geometry
    int   dense_inter             = 9216;    // Used when mlp_kind == kDenseSwiGlu
    int   moe_inter               = 1536;    // Routed expert intermediate size
    int   routed_expert_hidden    = 1536;    // LatentMoE dim (0 => hidden_size)
    int   shared_inter            = 1536;    // Shared expert intermediate size
    int   num_experts             = 128;     // Routed experts per draft layer
    int   num_experts_per_tok     = 3;       // Active routed experts per token
    int   num_shared_experts      = 1;
    float routed_scaling_factor   = 1.0f;
    bool  router_use_sigmoid      = true;
    bool  router_norm_topk        = true;
    bool  has_combine_norm        = false;

    // Zero-KV paired target layer map (`target_kv_layers[i]` & `target_index_layers[i]`)
    int   target_kv_layers[kMaxDraftLayers]    = {33, 37, 41, -1, -1, -1, -1, -1};
    int   target_index_layers[kMaxDraftLayers] = {33, 37, 41, -1, -1, -1, -1, -1};
    int   target_index_topk       = 2048;
    int   target_index_pool_stride = 1;      // 1 = token top-k, 4 = Hy4.1/GLM-5.3 IndexPool stride
    int   near_window_size        = 0;       // 0 for Hy4.1/GLM-5.3/NemoChonk, 128 for DS-V4.1

    // Intra-block correction & confidence head config
    int   corr_inter_size         = 3072;
    int   corr_source_layer       = -1;      // -1 => last draft layer (num_layers - 1)
    bool  corr_block_keys         = true;
    int   corr_max_block_slots    = 16;
    int   logit_corr_rank         = 128;     // Used by Hy4.1 DFly2.1 kLogitCorrection
    bool  logit_corr_vocab_out    = false;   // true in hy_v4_next_dfly v2 (`dfly_correction_out [128, V]`)
    bool  has_confidence_head     = false;
    bool  conf_with_lc            = false;   // true in hy_v4_next_dfly v2 (`dfly_confidence [H + 128, 1] = [3200, 1]`)

    // Shared frozen target weights (0 B duplication)
    bool  shares_target_embed     = true;
    bool  shares_target_lm_head   = true;
    bool  sample_from_anchor      = false;

    inline int max_draft_tokens() const noexcept {
        return (block_size > 1) ? (block_size - 1) : 0;
    }
    inline int resolved_corr_layer() const noexcept {
        if (corr_source_layer >= 0 && corr_source_layer < num_layers) return corr_source_layer;
        return std::max(0, num_layers - 1);
    }
    inline int q_head_dim() const noexcept { return qk_nope_dim + qk_rope_dim; }
    inline int kv_cell_dim() const noexcept {
        return (attn_kind == DFly2AttnKind::kNoPeMqa)
                   ? (qk_nope_dim + v_head_dim)
                   : (kv_lora_rank + qk_rope_dim);
    }
    inline int conf_input_dim() const noexcept {
        return hidden_size + (conf_with_lc ? logit_corr_rank : 0);
    }
    inline int moe_in_dim() const noexcept {
        return (mlp_kind == DFly2MlpKind::kLatentMoE && routed_expert_hidden > 0)
                   ? routed_expert_hidden
                   : hidden_size;
    }
};

// ============================================================================
// 2. Ground-Truth Preset Builders (Matched 1:1 to Verified HF / GGUF Headers)
// ============================================================================
// 2A. Tencent Hy4.1-Flash Built-In DFly2.1 (`hy_v4_next_dfly` schema v2, 96 tensors, 5L dense, B=8)
static inline DFly2Config make_hy41_dfly21_config() {
    DFly2Config c{};
    c.variant                 = DFly2Variant::kDFly21_Dense;
    c.family                  = ModelFamily::kHy41Flash;
    c.mlp_kind                = DFly2MlpKind::kDenseSwiGlu;
    c.attn_kind               = DFly2AttnKind::kMlaRope;
    c.mtp_fusion              = DFly2MtpFusion::kFuse012;
    c.mtp_gate_act            = DFly2MtpGateAct::kLinear;
    c.correction_kind         = DFly2CorrectionKind::kLogitCorrection;
    c.rope_kind               = RopeKind::kNorm;  // norm_adjacent
    c.num_layers              = 5;
    c.block_size              = 8;  // 1 anchor + 7 draft slots (dfly_correction_scale [7])
    c.hidden_size             = Hy41FlashSpecT<2>::kEmbd;  // 3072
    c.vocab_size              = Hy41FlashSpecT<2>::kVocab; // 120832
    c.mask_token_id           = 120009;
    c.rms_norm_eps            = 1e-5f;
    c.swiglu_limit            = 0.0f; // Dense drafter MLP unclamped
    c.num_heads               = 32;
    c.num_kv_heads            = 1;
    c.q_lora_rank             = 1024;
    c.kv_lora_rank            = 512;
    c.qk_nope_dim             = 192;
    c.qk_rope_dim             = 64;
    c.v_head_dim              = 256;
    c.rope_theta              = 1e7f;
    c.gated_mla               = true;
    c.learnable_sink          = true;
    c.attn_post_proj_norm     = true;
    c.causal_block            = true;
    c.dense_inter             = 9216;
    c.num_experts             = 0;
    c.num_experts_per_tok     = 0;
    c.num_shared_experts      = 0;
    const int paired[5]       = {25, 29, 33, 37, 41};
    for (int i = 0; i < 5; ++i) {
        c.target_kv_layers[i]    = paired[i];
        c.target_index_layers[i] = paired[i];
    }
    c.target_index_topk        = 2048;
    c.target_index_pool_stride = 4;
    c.near_window_size         = 0;
    c.corr_inter_size          = 3072;
    c.corr_source_layer        = -1;
    c.logit_corr_rank          = 128;
    c.logit_corr_vocab_out     = true;  // dfly_correction_out [128, 120832]
    c.has_confidence_head      = true;
    c.conf_with_lc             = true;  // dfly_confidence [3200, 1] = [3072 + 128, 1]
    c.sample_from_anchor       = true;
    return c;
}

// 2B. AngelSlim/Hy4-flash-DFly2-B6 (3L LatentMoE 128E, paired [33,37,41], B=6, N=0)
static inline DFly2Config make_hy4_dfly2_b6_config() {
    DFly2Config c{};
    c.variant                 = DFly2Variant::kDFly2_B6_MoE;
    c.family                  = ModelFamily::kHy41Flash;
    c.mlp_kind                = DFly2MlpKind::kLatentMoE;
    c.attn_kind               = DFly2AttnKind::kMlaRope;
    c.mtp_fusion              = DFly2MtpFusion::kSlot0;
    c.mtp_gate_act            = DFly2MtpGateAct::kLinear;
    c.correction_kind         = DFly2CorrectionKind::kAttentiveHidden;
    c.rope_kind               = RopeKind::kNorm;
    c.num_layers              = 3;
    c.block_size              = 6;
    c.hidden_size             = Hy41FlashSpecT<2>::kEmbd;  // 3072
    c.vocab_size              = Hy41FlashSpecT<2>::kVocab; // 120832
    c.mask_token_id           = 120009;
    c.rms_norm_eps            = 1e-5f;
    c.swiglu_limit            = 10.0f;
    c.num_heads               = 32;
    c.num_kv_heads            = 1;
    c.q_lora_rank             = 1024;
    c.kv_lora_rank            = 512;
    c.qk_nope_dim             = 192;
    c.qk_rope_dim             = 64;
    c.v_head_dim              = 256;
    c.rope_theta              = 1e7f;
    c.gated_mla               = true;
    c.learnable_sink          = true;
    c.attn_post_proj_norm     = true;
    c.causal_block            = false;
    c.moe_inter               = 1536;
    c.routed_expert_hidden    = 1536;
    c.shared_inter            = 1536;
    c.num_experts             = 128;
    c.num_experts_per_tok     = 3;
    c.num_shared_experts      = 1;
    c.routed_scaling_factor   = 3.998f;
    c.has_combine_norm        = true;
    const int paired[3]       = {33, 37, 41};
    for (int i = 0; i < 3; ++i) {
        c.target_kv_layers[i]    = paired[i];
        c.target_index_layers[i] = paired[i];
    }
    c.target_index_topk        = 2048;
    c.target_index_pool_stride = 4;
    c.near_window_size         = 0;
    c.corr_inter_size          = 3072;
    c.corr_source_layer        = -1;
    c.corr_block_keys          = true;
    c.corr_max_block_slots     = 16;
    return c;
}

// 2C. NemoChonk-Nano-95B 4L Dense DFly2 (`sharar-project/NemoChonk-Nano-95B-A7B-DFly2`)
//     4L dense (inter=9216), 16Q/1KV D=256 NoPE MQA sharing target KV & indexers from blk.{22,27,32,36},
//     mask_token_id=999, slot0 fusion, SwiGLU hidden correction (3072, attentive=false), confidence head!
static inline DFly2Config make_nemochonk95b_dfly2_config() {
    DFly2Config c{};
    c.variant                 = DFly2Variant::kDFly2_DenseMqa;
    c.family                  = ModelFamily::kNemoChonk95B;
    c.mlp_kind                = DFly2MlpKind::kDenseSwiGlu;
    c.attn_kind               = DFly2AttnKind::kNoPeMqa;
    c.mtp_fusion              = DFly2MtpFusion::kSlot0;
    c.mtp_gate_act            = DFly2MtpGateAct::kLinear;
    c.correction_kind         = DFly2CorrectionKind::kSwiGluHidden;
    c.rope_kind               = RopeKind::kNoPe;
    c.num_layers              = 4;
    c.block_size              = 6;  // 1 anchor + 5 draft slots (configurable)
    c.hidden_size             = NemoChonk95BSpecT<2>::kEmbd;  // 3072
    c.vocab_size              = NemoChonk95BSpecT<2>::kVocab; // 262144
    c.mask_token_id           = 999;
    c.rms_norm_eps            = 1e-5f;
    c.swiglu_limit            = 0.0f;
    c.num_heads               = 16;
    c.num_kv_heads            = 1;
    c.q_lora_rank             = 0;
    c.kv_lora_rank            = 0;
    c.qk_nope_dim             = 256;
    c.qk_rope_dim             = 0;
    c.v_head_dim              = 256;
    c.rope_theta              = 0.0f;
    c.gated_mla               = false;
    c.learnable_sink          = false;
    c.attn_post_proj_norm     = false;
    c.causal_block            = true;
    c.dense_inter             = 9216;
    c.num_experts             = 0;
    c.num_experts_per_tok     = 0;
    c.num_shared_experts      = 0;
    const int paired[4]       = {22, 27, 32, 36};
    for (int i = 0; i < 4; ++i) {
        c.target_kv_layers[i]    = paired[i];
        c.target_index_layers[i] = paired[i];
    }
    c.target_index_topk        = 2048;
    c.target_index_pool_stride = 1;
    c.near_window_size         = 0;
    c.corr_inter_size          = 3072;
    c.corr_source_layer        = -1;
    c.corr_block_keys          = false;
    c.corr_max_block_slots     = 16;
    c.logit_corr_rank          = 0;
    c.logit_corr_vocab_out     = false;
    c.has_confidence_head      = true;
    c.conf_with_lc             = false;  // confidence_head [3072, 1]
    c.sample_from_anchor       = false;
    return c;
}

// 2D. AngelSlim/GLM-5.3-Flash-DFly2-B6 (3L NoPE MoE 128/3+1, paired [35,39,43], B=6, mask=154821)
static inline DFly2Config make_glm53_dfly2_b6_config() {
    DFly2Config c{};
    c.variant                 = DFly2Variant::kDFly2_B6_MoE;
    c.family                  = ModelFamily::kGlm53Flash;
    c.mlp_kind                = DFly2MlpKind::kStandardMoE;
    c.attn_kind               = DFly2AttnKind::kMlaNoPe;
    c.mtp_fusion              = DFly2MtpFusion::kSlot0;
    c.mtp_gate_act            = DFly2MtpGateAct::kLinear;
    c.correction_kind         = DFly2CorrectionKind::kAttentiveHidden;
    c.rope_kind               = RopeKind::kNoPe;
    c.num_layers              = 3;
    c.block_size              = 6;
    c.hidden_size             = Glm53FlashSpecT<2>::kEmbd;  // 4096
    c.vocab_size              = Glm53FlashSpecT<2>::kVocab; // 154880
    c.mask_token_id           = 154821;
    c.rms_norm_eps            = 1e-5f;
    c.swiglu_limit            = 10.0f;
    c.num_heads               = 64;
    c.num_kv_heads            = 1;
    c.q_lora_rank             = 1536;
    c.kv_lora_rank            = 512;
    c.qk_nope_dim             = 256;
    c.qk_rope_dim             = 0;   // NoPE MLA!
    c.v_head_dim              = 256;
    c.gated_mla               = false;
    c.learnable_sink          = false;
    c.attn_post_proj_norm     = false;
    c.causal_block            = true;
    c.moe_inter               = 2048;
    c.routed_expert_hidden    = 0;
    c.shared_inter            = 2048;
    c.num_experts             = 128;
    c.num_experts_per_tok     = 3;
    c.num_shared_experts      = 1;
    c.routed_scaling_factor   = 2.5f;
    const int paired[3]       = {35, 39, 43};
    for (int i = 0; i < 3; ++i) {
        c.target_kv_layers[i]    = paired[i];
        c.target_index_layers[i] = paired[i];
    }
    c.target_index_topk        = 2048;
    c.target_index_pool_stride = 4;  // index_kpool = 4
    c.near_window_size         = 0;
    c.corr_inter_size          = 4096;
    c.corr_source_layer        = -1;
    c.corr_block_keys          = true;
    c.corr_max_block_slots     = 16;
    return c;
}

// 2E. AngelSlim/DS-V4.1-Flash-DFly2-B6 (3L CSA2 MoE 128/3+1, paired [28,32,36], B=6, N=128)
static inline DFly2Config make_dsv41_dfly2_b6_config() {
    DFly2Config c{};
    c.variant                 = DFly2Variant::kDFly2_B6_MoE;
    c.family                  = ModelFamily::kDeepSeekV41Flash;
    c.mlp_kind                = DFly2MlpKind::kStandardMoE;
    c.attn_kind               = DFly2AttnKind::kCsa2Latent;
    c.mtp_fusion              = DFly2MtpFusion::kSlot0;
    c.mtp_gate_act            = DFly2MtpGateAct::kLinear;
    c.correction_kind         = DFly2CorrectionKind::kAttentiveHidden;
    c.rope_kind               = RopeKind::kNeox;
    c.num_layers              = 3;
    c.block_size              = 6;
    c.hidden_size             = DeepSeekV41FlashSpecT<2>::kEmbd;  // 5120
    c.vocab_size              = DeepSeekV41FlashSpecT<2>::kVocab; // 129280
    c.mask_token_id           = 128799;
    c.rms_norm_eps            = 1e-20f;
    c.swiglu_limit            = 10.0f;
    c.num_heads               = 64;
    c.num_kv_heads            = 1;
    c.q_lora_rank             = 1280;
    c.kv_lora_rank            = 448;    // 512 head_dim = 448 latent + 64 rope
    c.qk_nope_dim             = 448;
    c.qk_rope_dim             = 64;
    c.v_head_dim              = 512;
    c.o_lora_rank             = 1024;   // Factored wo_a / wo_b
    c.rope_theta              = 160000.0f;
    c.gated_mla               = false;
    c.learnable_sink          = true;
    c.attn_post_proj_norm     = false;
    c.causal_block            = false;
    c.moe_inter               = 2304;
    c.routed_expert_hidden    = 0;
    c.shared_inter            = 2304;
    c.num_experts             = 128;
    c.num_experts_per_tok     = 3;
    c.num_shared_experts      = 1;
    c.routed_scaling_factor   = 1.5f;
    const int paired[3]       = {28, 32, 36};
    for (int i = 0; i < 3; ++i) {
        c.target_kv_layers[i]    = paired[i];
        c.target_index_layers[i] = paired[i];
    }
    c.target_index_topk        = 512;
    c.target_index_pool_stride = 1;
    c.near_window_size         = 128;  // Trailing 128-token SWA near-window!
    c.corr_inter_size          = 5120;
    c.corr_source_layer        = -1;
    c.corr_block_keys          = true;
    c.corr_max_block_slots     = 16;
    return c;
}

// ============================================================================
// 3. Compile-Time & Runtime Validation Against ModelSpec v2
// ============================================================================
template <typename Spec>
static inline bool validate_dfly2_config_against_spec(const DFly2Config& c, std::string* err = nullptr) {
    auto fail = [&](const std::string& msg) {
        if (err) *err = msg;
        return false;
    };
    if (c.family != Spec::kFamily) return fail("DFly2Config::family does not match Spec::kFamily");
    if (c.hidden_size != Spec::kEmbd) return fail("DFly2Config::hidden_size != Spec::kEmbd");
    if (c.vocab_size != Spec::kVocab) return fail("DFly2Config::vocab_size != Spec::kVocab");
    if (c.num_layers < 1 || c.num_layers > kMaxDraftLayers) return fail("invalid num_layers");
    if (c.block_size < 2 || c.block_size > kMaxDraftBlock) return fail("invalid block_size");
    if (!c.shares_target_embed || !c.shares_target_lm_head) {
        return fail("DFly2/DFly2.1 must share frozen target embed & lm_head (0 duplication)");
    }
    if (c.near_window_size < 0) return fail("negative near_window_size");
    if (c.near_window_size > 0 && Spec::kSwaWindow > 0 && c.near_window_size > Spec::kSwaWindow) {
        return fail("near_window_size exceeds target Spec::kSwaWindow");
    }
    for (int i = 0; i < c.num_layers; ++i) {
        const int kvL  = c.target_kv_layers[i];
        const int idxL = c.target_index_layers[i];
        if (kvL < 0 || kvL >= Spec::kLayers) return fail("target_kv_layers[i] out of range");
        if (idxL < 0 || idxL >= Spec::kLayers) return fail("target_index_layers[i] out of range");
        const LayerDesc dkv  = Spec::layer_desc(kvL);
        const LayerDesc didx = Spec::layer_desc(idxL);
        if (dkv.global_kv_slot < 0) return fail("paired target_kv_layer has no global_kv_slot");
        if (didx.idx_cache_slot < 0) return fail("paired target_index_layer has no idx_cache_slot");
    }
    return true;
}

// ============================================================================
// 4. Exact Checkpoint Tensor-Name Mapping (HF Safetensors & GGUF Schema v2)
// ============================================================================
struct DFly2LayerTensorNames {
    std::string input_norm;
    std::string post_attn_norm;
    std::string q_a_proj;
    std::string q_a_norm;
    std::string q_b_proj;
    std::string kv_a_proj;
    std::string kv_a_norm;
    std::string kv_b_proj;
    std::string k_b_proj;            // GGUF v2 split attn_k_b.weight
    std::string v_b_proj;            // GGUF v2 split attn_v_b.weight
    std::string q_proj;              // Direct MQA q_proj (NemoChonk DFly2)
    std::string k_proj;              // Direct MQA k_proj (NemoChonk DFly2)
    std::string v_proj;              // Direct MQA v_proj (NemoChonk DFly2)
    std::string o_proj;
    std::string o_proj_b;            // DS-V4.1 wo_b (empty if non-factored)
    std::string linear_gate;         // Hy4 gated MLA (attn_gate.weight)
    std::string post_proj_norm;      // Hy4 post_attention_norm.weight / post_proj_norm
    std::string attn_sink;           // attn_sinks.weight / learnable_sink_param / attn_sink
    std::string dense_gate_proj;
    std::string dense_up_proj;
    std::string dense_down_proj;
    std::string moe_router_w;
    std::string moe_router_bias;
    std::string moe_latent_down;
    std::string moe_latent_up;
    std::string moe_experts_pattern; // Pattern with `{E}` or stacked tensor name
    std::string moe_shared_gate;
    std::string moe_shared_up;
    std::string moe_shared_down;
    std::string moe_combine_norm;
};

struct DFly2TensorManifest {
    DFly2TensorFormat format = DFly2TensorFormat::kHfSafetensors;
    std::string mtp_enorm;
    std::string mtp_hnorm;
    std::string mtp_eh_proj;
    std::string mtp_gate;
    std::string mtp_gate1;
    std::string mtp_gate2;
    std::string final_norm;
    std::string corr_hidden_norm;
    std::string corr_embed_norm;
    std::string corr_gate_proj;
    std::string corr_up_proj;
    std::string corr_down_proj;
    std::string corr_out_proj;     // W_c^O or dfly_correction_out.weight
    std::string corr_slot_scale;   // dfly_correction_scale.weight / slot_scale
    std::string corr_attn_q_in;
    std::string corr_attn_kv_in;
    std::string corr_attn_block_gate;
    std::string corr_attn_block_gate_bias;
    std::string corr_attn_block_rel_bias;
    std::string corr_attn_block_sink;
    std::string conf_head_w;
    std::string conf_head_b;
    std::vector<DFly2LayerTensorNames> layers;

    // Exact non-empty tensor count (verifies 96 tensors for hy_v4_next_dfly GGUF schema v2!)
    size_t count_non_empty_tensors() const noexcept {
        auto cnt = [](const std::string& s) -> size_t { return s.empty() ? 0u : 1u; };
        size_t n = cnt(mtp_enorm) + cnt(mtp_hnorm) + cnt(mtp_eh_proj) + cnt(mtp_gate) +
                   cnt(mtp_gate1) + cnt(mtp_gate2) + cnt(final_norm) + cnt(corr_hidden_norm) +
                   cnt(corr_embed_norm) + cnt(corr_gate_proj) + cnt(corr_up_proj) +
                   cnt(corr_down_proj) + cnt(corr_out_proj) + cnt(corr_slot_scale) +
                   cnt(corr_attn_q_in) + cnt(corr_attn_kv_in) + cnt(corr_attn_block_gate) +
                   cnt(corr_attn_block_gate_bias) + cnt(corr_attn_block_rel_bias) +
                   cnt(corr_attn_block_sink) + cnt(conf_head_w) + cnt(conf_head_b);
        for (const auto& ln : layers) {
            n += cnt(ln.input_norm) + cnt(ln.post_attn_norm) + cnt(ln.q_a_proj) + cnt(ln.q_a_norm) +
                 cnt(ln.q_b_proj) + cnt(ln.kv_a_proj) + cnt(ln.kv_a_norm) + cnt(ln.kv_b_proj) +
                 cnt(ln.k_b_proj) + cnt(ln.v_b_proj) + cnt(ln.q_proj) + cnt(ln.k_proj) + cnt(ln.v_proj) +
                 cnt(ln.o_proj) + cnt(ln.o_proj_b) + cnt(ln.linear_gate) + cnt(ln.post_proj_norm) +
                 cnt(ln.attn_sink) + cnt(ln.dense_gate_proj) + cnt(ln.dense_up_proj) +
                 cnt(ln.dense_down_proj) + cnt(ln.moe_router_w) + cnt(ln.moe_router_bias) +
                 cnt(ln.moe_latent_down) + cnt(ln.moe_latent_up) + cnt(ln.moe_experts_pattern) +
                 cnt(ln.moe_shared_gate) + cnt(ln.moe_shared_up) + cnt(ln.moe_shared_down) +
                 cnt(ln.moe_combine_norm);
        }
        return n;
    }
};

static inline DFly2TensorManifest resolve_dfly2_tensor_names(
    const DFly2Config& c,
    DFly2TensorFormat fmt = DFly2TensorFormat::kHfSafetensors)
{
    DFly2TensorManifest m{};
    m.format = fmt;
    const bool is_dfly21 = (c.variant == DFly2Variant::kDFly21_Dense);
    const bool is_ds41   = (c.family == ModelFamily::kDeepSeekV41Flash);
    const bool is_glm53  = (c.family == ModelFamily::kGlm53Flash);
    const bool is_nemo   = (c.family == ModelFamily::kNemoChonk95B);

    // Exact `hy_v4_next_dfly` GGUF schema v2 (`96` tensors, verified from gguf_istadas_dfly_q8_header.json!)
    if (fmt == DFly2TensorFormat::kGgufV2 && is_dfly21) {
        m.mtp_eh_proj      = "dfly_fusion_eh.weight";
        m.mtp_enorm        = "dfly_fusion_enorm.weight";
        m.mtp_hnorm        = "dfly_fusion_hnorm.weight";
        m.mtp_gate         = "dfly_fusion_gate.weight";
        m.mtp_gate1        = "dfly_fusion_gate1.weight";
        m.mtp_gate2        = "dfly_fusion_gate2.weight";
        m.final_norm       = "output_norm.weight";
        m.corr_hidden_norm = "dfly_correction_hnorm.weight";
        m.corr_embed_norm  = "dfly_correction_enorm.weight";
        m.corr_gate_proj   = "dfly_correction_gate.weight";
        m.corr_up_proj     = "dfly_correction_up.weight";
        m.corr_down_proj   = "dfly_correction_down.weight";
        m.corr_out_proj    = "dfly_correction_out.weight";
        m.corr_slot_scale  = "dfly_correction_scale.weight";
        m.conf_head_w      = "dfly_confidence.weight";
        m.conf_head_b      = "dfly_confidence.bias";
        m.layers.resize(static_cast<size_t>(c.num_layers));
        for (int i = 0; i < c.num_layers; ++i) {
            const std::string p = "blk." + std::to_string(i);
            DFly2LayerTensorNames& ln = m.layers[static_cast<size_t>(i)];
            ln.input_norm      = p + ".attn_norm.weight";
            ln.q_a_proj        = p + ".attn_q_a.weight";
            ln.q_a_norm        = p + ".attn_q_a_norm.weight";
            ln.q_b_proj        = p + ".attn_q_b.weight";
            ln.kv_a_proj       = p + ".attn_kv_a_mqa.weight";
            ln.kv_a_norm       = p + ".attn_kv_a_norm.weight";
            ln.k_b_proj        = p + ".attn_k_b.weight";
            ln.v_b_proj        = p + ".attn_v_b.weight";
            ln.attn_sink       = p + ".attn_sinks.weight";
            ln.linear_gate     = p + ".attn_gate.weight";
            ln.o_proj          = p + ".attn_output.weight";
            ln.post_proj_norm  = p + ".post_attention_norm.weight";
            ln.post_attn_norm  = p + ".ffn_norm.weight";
            ln.dense_gate_proj = p + ".ffn_gate.weight";
            ln.dense_up_proj   = p + ".ffn_up.weight";
            ln.dense_down_proj = p + ".ffn_down.weight";
        }
        return m;
    }

    const std::string root = is_dfly21 ? "model.dfly_layers" : "model";
    m.mtp_enorm   = root + ".mtp_fusion.enorm.weight";
    m.mtp_hnorm   = root + ".mtp_fusion.hnorm.weight";
    m.mtp_eh_proj = root + ".mtp_fusion.eh_proj.weight";
    m.mtp_gate    = root + ".mtp_fusion.gate";
    if (c.mtp_fusion == DFly2MtpFusion::kFuse012) {
        m.mtp_gate1 = root + ".mtp_fusion.gate1";
        m.mtp_gate2 = root + ".mtp_fusion.gate2";
    }
    m.final_norm = is_dfly21 ? "model.dfly_layers.final_norm.weight"
                             : (is_nemo ? "final_norm.weight"
                                        : ((is_glm53 || is_ds41) ? "model.final_norm.weight"
                                                                 : "model.norm.weight"));

    if (c.correction_kind == DFly2CorrectionKind::kAttentiveHidden) {
        m.corr_hidden_norm          = "model.hidden_correction.hidden_norm.weight";
        m.corr_embed_norm           = "model.hidden_correction.embed_norm.weight";
        m.corr_gate_proj            = "model.hidden_correction.gate_proj.weight";
        m.corr_up_proj              = "model.hidden_correction.up_proj.weight";
        m.corr_down_proj            = "model.hidden_correction.down_proj.weight";
        m.corr_out_proj             = is_ds41 ? "model.hidden_correction.attention.wo_b.weight"
                                              : "model.hidden_correction.attention.o_proj.weight";
        m.corr_attn_q_in            = "model.hidden_correction.attention.q_in.weight";
        m.corr_attn_kv_in           = "model.hidden_correction.attention.kv_in.weight";
        m.corr_attn_block_gate      = "model.hidden_correction.attention.block_gate.weight";
        m.corr_attn_block_gate_bias = "model.hidden_correction.attention.block_gate_bias";
        m.corr_attn_block_rel_bias  = "model.hidden_correction.attention.block_rel_bias";
        m.corr_attn_block_sink      = "model.hidden_correction.attention.block_sink";
    } else if (c.correction_kind == DFly2CorrectionKind::kSwiGluHidden) {
        m.corr_hidden_norm = "model.hidden_correction.hidden_norm.weight";
        m.corr_embed_norm  = "model.hidden_correction.embed_norm.weight";
        m.corr_gate_proj   = "model.hidden_correction.gate_proj.weight";
        m.corr_up_proj     = "model.hidden_correction.up_proj.weight";
        m.corr_down_proj   = "model.hidden_correction.down_proj.weight";
    } else if (c.correction_kind == DFly2CorrectionKind::kLogitCorrection) {
        m.corr_hidden_norm = "model.dfly_layers.logit_correction.hidden_norm.weight";
        m.corr_embed_norm  = "model.dfly_layers.logit_correction.embed_norm.weight";
        m.corr_gate_proj   = "model.dfly_layers.logit_correction.gate_proj.weight";
        m.corr_up_proj     = "model.dfly_layers.logit_correction.up_proj.weight";
        m.corr_down_proj   = "model.dfly_layers.logit_correction.down_proj.weight";
        m.corr_out_proj    = "model.dfly_layers.logit_correction.out_proj.weight";
        m.corr_slot_scale  = "model.dfly_layers.logit_correction.slot_scale";
    }
    if (c.has_confidence_head) {
        m.conf_head_w = root + ".confidence_head.proj.weight";
        m.conf_head_b = root + ".confidence_head.proj.bias";
    }

    m.layers.resize(static_cast<size_t>(c.num_layers));
    for (int i = 0; i < c.num_layers; ++i) {
        const std::string p = is_dfly21 ? ("model.dfly_layers." + std::to_string(i))
                                        : ("model.layers." + std::to_string(i));
        DFly2LayerTensorNames& ln = m.layers[static_cast<size_t>(i)];
        if (is_ds41) {
            ln.input_norm      = p + ".attn_norm.weight";
            ln.post_attn_norm  = p + ".ffn_norm.weight";
            ln.q_a_proj        = p + ".attn.wq_a.weight";
            ln.q_a_norm        = p + ".attn.q_norm.weight";
            ln.q_b_proj        = p + ".attn.wq_b.weight";
            ln.kv_a_proj       = p + ".attn.wkv.weight";
            ln.kv_a_norm       = p + ".attn.kv_norm.weight";
            ln.o_proj          = p + ".attn.wo_a.weight";
            ln.o_proj_b        = p + ".attn.wo_b.weight";
            ln.attn_sink       = p + ".attn.attn_sink";
            ln.moe_router_w    = p + ".ffn.gate.weight";
            ln.moe_router_bias = p + ".ffn.gate.bias";
            ln.moe_experts_pattern = p + ".ffn.experts.{E}.{w1,w2,w3}.weight";
            ln.moe_shared_gate = p + ".ffn.shared_experts.w1.weight";
            ln.moe_shared_up   = p + ".ffn.shared_experts.w3.weight";
            ln.moe_shared_down = p + ".ffn.shared_experts.w2.weight";
        } else if (is_nemo || c.attn_kind == DFly2AttnKind::kNoPeMqa) {
            ln.input_norm      = p + ".input_layernorm.weight";
            ln.post_attn_norm  = p + ".post_attention_layernorm.weight";
            ln.q_proj          = p + ".self_attn.q_proj.weight";
            ln.k_proj          = p + ".self_attn.k_proj.weight";
            ln.v_proj          = p + ".self_attn.v_proj.weight";
            ln.o_proj          = p + ".self_attn.o_proj.weight";
            ln.dense_gate_proj = p + ".mlp.gate_proj.weight";
            ln.dense_up_proj   = p + ".mlp.up_proj.weight";
            ln.dense_down_proj = p + ".mlp.down_proj.weight";
        } else {
            ln.input_norm      = p + ".input_layernorm.weight";
            ln.post_attn_norm  = p + ".post_attention_layernorm.weight";
            ln.q_a_proj        = p + ".self_attn.q_a_proj.weight";
            ln.q_a_norm        = p + ".self_attn.q_a_layernorm.weight";
            ln.q_b_proj        = p + ".self_attn.q_b_proj.weight";
            ln.kv_a_proj       = p + ".self_attn.kv_a_proj_with_mqa.weight";
            ln.kv_a_norm       = p + ".self_attn.kv_a_layernorm.weight";
            ln.kv_b_proj       = p + ".self_attn.kv_b_proj.weight";
            ln.o_proj          = p + ".self_attn.o_proj.weight";
            if (c.gated_mla) ln.linear_gate = p + ".self_attn.linear_gate.weight";
            if (c.attn_post_proj_norm) ln.post_proj_norm = p + ".self_attn.post_proj_norm.weight";
            if (c.learnable_sink) ln.attn_sink = p + ".self_attn.learnable_sink_param";

            if (c.mlp_kind == DFly2MlpKind::kDenseSwiGlu) {
                ln.dense_gate_proj = p + ".mlp.gate_proj.weight";
                ln.dense_up_proj   = p + ".mlp.up_proj.weight";
                ln.dense_down_proj = p + ".mlp.down_proj.weight";
            } else if (c.mlp_kind == DFly2MlpKind::kLatentMoE) {
                ln.moe_router_w        = p + ".mlp.gate.weight";
                ln.moe_router_bias     = p + ".mlp.expert_bias";
                ln.moe_latent_down     = p + ".mlp.routed_expert_down_proj.weight";
                ln.moe_latent_up       = p + ".mlp.routed_expert_up_proj.weight";
                ln.moe_experts_pattern = p + ".mlp.experts.{gate_up_proj,down_proj}";
                ln.moe_shared_gate     = p + ".mlp.shared_experts.gate_proj.weight";
                ln.moe_shared_up       = p + ".mlp.shared_experts.up_proj.weight";
                ln.moe_shared_down     = p + ".mlp.shared_experts.down_proj.weight";
                ln.moe_combine_norm    = p + ".mlp.combine_output_norm.weight";
            } else {
                ln.moe_router_w        = p + ".mlp.gate.weight";
                ln.moe_router_bias     = p + ".mlp.gate.e_score_correction_bias";
                ln.moe_experts_pattern = p + ".mlp.experts.{E}.{gate,up,down}_proj.weight";
                ln.moe_shared_gate     = p + ".mlp.shared_experts.gate_proj.weight";
                ln.moe_shared_up       = p + ".mlp.shared_experts.up_proj.weight";
                ln.moe_shared_down     = p + ".mlp.shared_experts.down_proj.weight";
            }
        }
    }
    return m;
}

// Companion GGUF tensor manifests for Muse-Glimmer-1.5 DFlash-2 (81 tensors),
// DeepSeek-V4.1 DSpark (78 tensors), and NemoChonk/GLM-5.3 NextN MTP blocks!
struct AuxiliaryDrafterManifest {
    std::string              gguf_arch;
    std::vector<std::string> tensors;
};

static inline AuxiliaryDrafterManifest resolve_dflash2_gguf_tensor_names(const gx::draft::DFlash2Config& c) {
    AuxiliaryDrafterManifest m{};
    m.gguf_arch = c.gguf_arch;
    m.tensors.push_back("fc.weight");
    m.tensors.push_back("enc.output_norm.weight");
    m.tensors.push_back("output_norm.weight");
    if (c.selector_rank > 0) {
        m.tensors.push_back("selector_hidden.weight");
        m.tensors.push_back("selector_predecessor.weight");
        m.tensors.push_back("selector_successor.weight");
    }
    for (int i = 0; i < c.num_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        m.tensors.push_back(p + "attn_norm.weight");
        m.tensors.push_back(p + "attn_q.weight");
        m.tensors.push_back(p + "attn_k.weight");
        m.tensors.push_back(p + "attn_v.weight");
        m.tensors.push_back(p + "attn_output.weight");
        m.tensors.push_back(p + "attn_q_norm.weight");
        m.tensors.push_back(p + "attn_k_norm.weight");
        m.tensors.push_back(p + "ffn_norm.weight");
        m.tensors.push_back(p + "ffn_gate.weight");
        m.tensors.push_back(p + "ffn_up.weight");
        m.tensors.push_back(p + "ffn_down.weight");
        if (c.conv_kernel_size > 0) {
            m.tensors.push_back(p + "attn_conv_base");
            m.tensors.push_back(p + "attn_conv_proj.weight");
            m.tensors.push_back(p + "ffn_conv_base");
            m.tensors.push_back(p + "ffn_conv_proj.weight");
        }
    }
    return m; // 6 global + 5 * 15 per-layer = exact 81 tensors for Muse-Glimmer-1.5 DFlash-2!
}

static inline AuxiliaryDrafterManifest resolve_dspark_gguf_tensor_names(const gx::draft::DSparkConfig& c) {
    AuxiliaryDrafterManifest m{};
    m.gguf_arch = c.gguf_arch; // "dflash"
    m.tensors.push_back("fc.weight");
    m.tensors.push_back("enc.output_norm.weight");
    m.tensors.push_back("output_norm.weight");
    m.tensors.push_back("markov_w1.weight");
    m.tensors.push_back("markov_w2.weight");
    if (c.has_confidence_head) {
        m.tensors.push_back("conf_proj.weight");
    }
    for (int i = 0; i < c.num_layers; ++i) {
        const std::string p = "blk." + std::to_string(i) + ".";
        // 24 per-layer tensors matching dspark.cpp:133-161 (3*24 + 6 = 78 exact tensors!)
        const char* names[24] = {
            "attn_norm.weight", "attn_sinks.weight", "attn_q_a.weight", "attn_q_a_norm.weight",
            "attn_q_b.weight", "attn_kv.weight", "attn_kv_a_norm.weight",
            "attn_output_a.weight", "attn_output_b.weight",
            "hc_attn_fn.weight", "hc_attn_base.weight", "hc_attn_scale.weight",
            "hc_ffn_fn.weight", "hc_ffn_base.weight", "hc_ffn_scale.weight",
            "ffn_gate_inp.weight", "exp_probs_b.bias", "ffn_norm.weight",
            "ffn_gate_exps.weight", "ffn_down_exps.weight", "ffn_up_exps.weight",
            "ffn_gate_shexp.weight", "ffn_down_shexp.weight", "ffn_up_shexp.weight",
        };
        for (const char* nm : names) m.tensors.push_back(p + nm);
    }
    return m; // Exact 78 tensors matching gguf_header_dspark_q8_0.json!
}

static inline AuxiliaryDrafterManifest resolve_mtp_gguf_tensor_names(const gx::draft::MtpSingleLayerConfig& c) {
    AuxiliaryDrafterManifest m{};
    m.gguf_arch = c.gguf_arch;
    const std::string p = "blk." + std::to_string(c.mtp_block_id) + ".";
    m.tensors.push_back(p + "nextn.eh_proj.weight");
    m.tensors.push_back(p + "nextn.enorm.weight");
    m.tensors.push_back(p + "nextn.hnorm.weight");
    m.tensors.push_back(p + "nextn.shared_head_norm.weight");
    m.tensors.push_back(p + "attn_norm.weight");
    m.tensors.push_back(p + "ffn_norm.weight");
    if (c.family == ModelFamily::kNemoChonk95B) {
        const char* extra[23] = {
            "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
            "indexer.q_norm.weight", "indexer.q_norm.bias", "indexer.k_norm.weight", "indexer.k_norm.bias",
            "indexer.attn_q_b.weight", "indexer.attn_k.weight", "indexer.proj.weight",
            "ffn_pre_exp_norm.weight", "ffn_gate_inp.weight", "exp_probs_b.bias",
            "ffn_latent_down.weight", "ffn_latent_up.weight", "ffn_routed_norm.weight",
            "ffn_up_exps.weight", "ffn_down_exps.weight",
            "ffn_up_shexp.weight", "ffn_down_shexp.weight",
            "token_embd.weight", "output.weight",
        };
        for (const char* nm : extra) {
            if (std::strncmp(nm, "token_", 6) == 0 || std::strncmp(nm, "output.", 7) == 0)
                m.tensors.push_back(nm);
            else
                m.tensors.push_back(p + nm);
        }
    } else {
        const char* extra[24] = {
            "attn_q_a.weight", "attn_q_a_norm.weight", "attn_q_b.weight",
            "attn_kv_a_mqa.weight", "attn_kv_a_norm.weight", "attn_k_b.weight", "attn_v_b.weight",
            "attn_output.weight", "indexer.attn_q_b.weight", "indexer.attn_k.weight",
            "indexer.k_norm.weight", "indexer.k_norm.bias", "indexer.proj.weight",
            "indexer_compressor_gate.weight", "indexer_compressor_ape",
            "ffn_gate_inp.weight", "exp_probs_b.bias",
            "ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight",
            "ffn_gate_shexp.weight", "ffn_up_shexp.weight", "ffn_down_shexp.weight",
            "output_norm.weight",
        };
        for (const char* nm : extra) {
            if (std::strcmp(nm, "output_norm.weight") == 0)
                m.tensors.push_back(nm);
            else
                m.tensors.push_back(p + nm);
        }
    }
    return m;
}

// ============================================================================
// 5. Card 0 VRAM Budget Estimator (Proves 0 B Drafter KV & 0 B Embed/Head Dup)
// ============================================================================
struct DFly2VramBudget {
    size_t dense_weight_bytes   = 0;
    size_t moe_weight_bytes     = 0;
    size_t total_weight_bytes   = 0;
    size_t scratch_bytes        = 0;
    size_t kv_cache_bytes       = 0;  // Always 0 for DFly2 & DFly2.1!
    size_t dup_embed_head_bytes = 0;  // Always 0 (shared frozen target embed & lm_head)!
};

static inline DFly2VramBudget estimate_dfly2_vram_budget(const DFly2Config& c, double bits_per_weight = 4.5) {
    DFly2VramBudget b{};
    const double H   = static_cast<double>(c.hidden_size);
    const double NH  = static_cast<double>(c.num_heads);
    const double NKV = static_cast<double>(std::max(1, c.num_kv_heads));
    const double QL  = (c.q_lora_rank > 0) ? static_cast<double>(c.q_lora_rank) : H;
    const double KVL = static_cast<double>(c.kv_lora_rank);
    const double QHD = static_cast<double>(c.q_head_dim());
    const double QN  = static_cast<double>(c.qk_nope_dim);
    const double QR  = static_cast<double>(c.qk_rope_dim);
    const double VD  = static_cast<double>(c.v_head_dim);

    double dense_params = 0.0;
    double moe_params   = 0.0;

    if (c.mtp_fusion != DFly2MtpFusion::kNone) dense_params += 2.0 * H * H;

    for (int i = 0; i < c.num_layers; ++i) {
        double attn_p = 0.0;
        if (c.attn_kind == DFly2AttnKind::kNoPeMqa) {
            attn_p = H * NH * QHD + H * NKV * (QHD + VD) + NH * VD * H;
        } else {
            attn_p = (c.q_lora_rank > 0 ? (H * QL + QL * NH * QHD) : (H * NH * QHD)) +
                     H * (KVL + QR) +
                     KVL * NH * (QN + VD) +
                     (c.o_lora_rank > 0 ? (NH * VD * c.o_lora_rank + c.o_lora_rank * H) : (NH * VD * H)) +
                     (c.gated_mla ? (H * NH * VD) : 0.0);
        }
        dense_params += attn_p;
        if (c.mlp_kind == DFly2MlpKind::kDenseSwiGlu) {
            dense_params += 3.0 * H * static_cast<double>(c.dense_inter);
        } else {
            const double min_d = static_cast<double>(c.moe_in_dim());
            if (c.mlp_kind == DFly2MlpKind::kLatentMoE) dense_params += 2.0 * H * min_d;
            dense_params += H * static_cast<double>(c.num_experts);
            dense_params += 3.0 * H * static_cast<double>(c.shared_inter) * static_cast<double>(c.num_shared_experts);
            moe_params   += 3.0 * min_d * static_cast<double>(c.moe_inter) * static_cast<double>(c.num_experts);
        }
    }

    if (c.correction_kind == DFly2CorrectionKind::kAttentiveHidden) {
        const double ci = static_cast<double>(c.corr_inter_size);
        dense_params += 2.0 * (2.0 * H * ci) + H * ci;
        dense_params += (2.0 * H * QL + QL * NH * QHD) + 2.0 * H * (KVL + QR) +
                        KVL * NH * (QN + VD) + NH * VD * H + 2.0 * H * NH;
    } else if (c.correction_kind == DFly2CorrectionKind::kSwiGluHidden) {
        const double ci = static_cast<double>(c.corr_inter_size);
        dense_params += 2.0 * (2.0 * H * ci) + H * ci;
    } else if (c.correction_kind == DFly2CorrectionKind::kLogitCorrection) {
        const double ci = static_cast<double>(c.corr_inter_size);
        const double rk = static_cast<double>(c.logit_corr_rank);
        const double out_dim = c.logit_corr_vocab_out ? static_cast<double>(c.vocab_size) : H;
        dense_params += 2.0 * (2.0 * H * ci) + rk * ci + out_dim * rk;
    }
    if (c.has_confidence_head) {
        dense_params += static_cast<double>(c.conf_input_dim()) + 1.0;
    }

    const double bpe = bits_per_weight / 8.0;
    b.dense_weight_bytes   = static_cast<size_t>(dense_params * bpe);
    b.moe_weight_bytes     = static_cast<size_t>(moe_params * bpe);
    b.total_weight_bytes   = b.dense_weight_bytes + b.moe_weight_bytes;
    b.scratch_bytes        = static_cast<size_t>(c.block_size) * static_cast<size_t>(c.hidden_size) * 4u * 8u +
                             static_cast<size_t>(c.num_layers) * static_cast<size_t>(c.target_index_topk + c.near_window_size) * 4u +
                             static_cast<size_t>(c.corr_max_block_slots) * static_cast<size_t>(c.kv_cell_dim()) * 4u;
    b.kv_cache_bytes       = 0u;
    b.dup_embed_head_bytes = 0u;
    return b;
}

// ============================================================================
// 6. Minimal Zero-Dep `config.json` Parser (All DFly2 / DFly2.1 Families)
// ============================================================================
namespace detail {

static inline bool json_find_int(const std::string& js, const char* key, int& out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = js.find(pat);
    if (p == std::string::npos) return false;
    const size_t col = js.find(':', p + pat.size());
    if (col == std::string::npos) return false;
    size_t i = col + 1;
    while (i < js.size() && std::isspace(static_cast<unsigned char>(js[i]))) ++i;
    if (i >= js.size() || (js[i] != '-' && !std::isdigit(static_cast<unsigned char>(js[i])))) return false;
    char* endp = nullptr;
    const long v = std::strtol(js.c_str() + i, &endp, 10);
    if (endp == js.c_str() + i) return false;
    out = static_cast<int>(v);
    return true;
}

static inline bool json_find_bool(const std::string& js, const char* key, bool& out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = js.find(pat);
    if (p == std::string::npos) return false;
    const size_t col = js.find(':', p + pat.size());
    if (col == std::string::npos) return false;
    size_t i = col + 1;
    while (i < js.size() && std::isspace(static_cast<unsigned char>(js[i]))) ++i;
    if (js.compare(i, 4, "true") == 0) { out = true; return true; }
    if (js.compare(i, 5, "false") == 0) { out = false; return true; }
    return false;
}

static inline bool json_find_str(const std::string& js, const char* key, std::string& out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = js.find(pat);
    if (p == std::string::npos) return false;
    const size_t col = js.find(':', p + pat.size());
    if (col == std::string::npos) return false;
    size_t i = col + 1;
    while (i < js.size() && std::isspace(static_cast<unsigned char>(js[i]))) ++i;
    if (i >= js.size() || js[i] != '"') return false;
    const size_t q2 = js.find('"', i + 1);
    if (q2 == std::string::npos) return false;
    out = js.substr(i + 1, q2 - i - 1);
    return true;
}

static inline bool json_find_double(const std::string& js, const char* key, double& out) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = js.find(pat);
    if (p == std::string::npos) return false;
    const size_t col = js.find(':', p + pat.size());
    if (col == std::string::npos) return false;
    size_t i = col + 1;
    while (i < js.size() && std::isspace(static_cast<unsigned char>(js[i]))) ++i;
    if (i >= js.size()) return false;
    char* endp = nullptr;
    const double v = std::strtod(js.c_str() + i, &endp);
    if (endp == js.c_str() + i) return false;
    out = v;
    return true;
}

static inline bool json_find_int_array(const std::string& js, const char* key, int* out, int max_n, int& out_n) {
    const std::string pat = std::string("\"") + key + "\"";
    const size_t p = js.find(pat);
    if (p == std::string::npos) return false;
    const size_t lb = js.find('[', p + pat.size());
    const size_t rb = (lb != std::string::npos) ? js.find(']', lb) : std::string::npos;
    if (lb == std::string::npos || rb == std::string::npos) return false;
    out_n = 0;
    size_t i = lb + 1;
    while (i < rb && out_n < max_n) {
        while (i < rb && (std::isspace(static_cast<unsigned char>(js[i])) || js[i] == ',')) ++i;
        if (i >= rb) break;
        char* endp = nullptr;
        const long v = std::strtol(js.c_str() + i, &endp, 10);
        if (endp == js.c_str() + i) break;
        out[out_n++] = static_cast<int>(v);
        i = static_cast<size_t>(endp - js.c_str());
    }
    return out_n > 0;
}

}  // namespace detail

// v0.6.0-rc2 (F5): Auto-detect DFly2 / DFly2.1 checkpoints from config.json content or path.
// Matches explicit `"model_type": "dfly2"` / `"dfly"` / DFly2 architectures OR `"head_dim": 256`
// (while rejecting standard HD=128 DFlash-2 checkpoints).
static inline bool is_dfly2_config_json(const std::string& js) {
    std::string mtype;
    if (detail::json_find_str(js, "model_type", mtype)) {
        std::string lo = mtype;
        for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (lo == "dfly2" || lo == "dfly" || lo == "dfly2_draft" || lo == "hy_v4_next_dfly" ||
            lo.find("dfly") != std::string::npos) {
            return true;
        }
    }
    if (js.find("DFly2DraftModel") != std::string::npos ||
        js.find("mistral5_mqa") != std::string::npos ||
        js.find("HY4DFlyDraftModel") != std::string::npos ||
        js.find("DFlyGlm53DraftModel") != std::string::npos ||
        js.find("DFlyDeepseekV41DraftModel") != std::string::npos ||
        js.find("\"dfly_num_hidden_layers\"") != std::string::npos ||
        js.find("\"dfly_target_kv_layers\"") != std::string::npos) {
        return true;
    }
    int hd = 0;
    if (detail::json_find_int(js, "head_dim", hd) && hd == 256) {
        return true;
    }
    return false;
}

static inline std::string resolve_dfly2_config_path(const std::string& path) {
    if (path.empty()) return "";
    auto file_exists = [](const std::string& p) -> bool {
        FILE* f = std::fopen(p.c_str(), "rb");
        if (!f) return false;
        std::fclose(f);
        return true;
    };
    if (path.size() >= 5 && path.compare(path.size() - 5, 5, ".json") == 0 && file_exists(path)) {
        return path;
    }
    // Try directory candidates first (`path/config.json`, `path/dfly2_config.json`)
    std::string dir = path;
    while (dir.size() > 1 && dir.back() == '/') dir.pop_back();
    if (file_exists(dir + "/config.json")) return dir + "/config.json";
    if (file_exists(dir + "/dfly2_config.json")) return dir + "/dfly2_config.json";
    // Otherwise treat `path` as a weight file inside a directory
    const size_t sl = dir.find_last_of('/');
    const std::string parent = (sl == std::string::npos) ? std::string(".") : dir.substr(0, sl);
    if (file_exists(parent + "/config.json")) return parent + "/config.json";
    if (file_exists(parent + "/dfly2_config.json")) return parent + "/dfly2_config.json";
    return "";
}

static inline bool is_dfly2_checkpoint_path(const std::string& path) {
    const std::string cpath = resolve_dfly2_config_path(path);
    if (cpath.empty()) return false;
    FILE* f = std::fopen(cpath.c_str(), "rb");
    if (!f) return false;
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || sz > (16 << 20)) {
        std::fclose(f);
        return false;
    }
    std::string js(static_cast<size_t>(sz), '\0');
    const size_t nr = std::fread(&js[0], 1, static_cast<size_t>(sz), f);
    std::fclose(f);
    if (nr != static_cast<size_t>(sz)) return false;
    return is_dfly2_config_json(js);
}

static inline bool parse_dfly2_config_json(const std::string& js, DFly2Config& out, std::string* err = nullptr) {
    std::string mtype;
    const bool has_mtype = detail::json_find_str(js, "model_type", mtype);
    int parsed_hd = 0;
    const bool has_hd    = detail::json_find_int(js, "head_dim", parsed_hd) && (parsed_hd > 0);
    const bool has_hd256 = has_hd && (parsed_hd == 256);

    if (js.find("HYV4FlashForConditionalGeneration") != std::string::npos ||
        js.find("\"dfly_num_hidden_layers\"") != std::string::npos) {
        out = make_hy41_dfly21_config();
    } else if (js.find("mistral5_mqa") != std::string::npos ||
               js.find("DFly2DraftModel") != std::string::npos ||
               (has_mtype && (mtype == "dfly2" || mtype == "dfly" || mtype == "dfly2_draft")) ||
               has_hd256) {
        out = make_nemochonk95b_dfly2_config();
    } else if (js.find("DFlyGlm53DraftModel") != std::string::npos) {
        out = make_glm53_dfly2_b6_config();
    } else if (js.find("DFlyDeepseekV41DraftModel") != std::string::npos) {
        out = make_dsv41_dfly2_b6_config();
    } else if (js.find("HY4DFlyDraftModel") != std::string::npos) {
        out = make_hy4_dfly2_b6_config();
    } else {
        if (err) *err = "Unrecognized DFly2/DFly2.1 architecture in config.json";
        return false;
    }

    (void)detail::json_find_int(js, "dfly_num_hidden_layers", out.num_layers);
    if (out.variant != DFly2Variant::kDFly21_Dense) {
        (void)detail::json_find_int(js, "num_hidden_layers", out.num_layers);
    }
    (void)detail::json_find_int(js, "block_size", out.block_size);
    (void)detail::json_find_int(js, "dfly_block_size", out.block_size);
    (void)detail::json_find_int(js, "hidden_size", out.hidden_size);
    (void)detail::json_find_int(js, "vocab_size", out.vocab_size);
    (void)detail::json_find_int(js, "mask_token_id", out.mask_token_id);
    (void)detail::json_find_int(js, "dfly_mask_token_id", out.mask_token_id);
    (void)detail::json_find_int(js, "num_attention_heads", out.num_heads);
    (void)detail::json_find_int(js, "num_key_value_heads", out.num_kv_heads);
    if (out.mlp_kind == DFly2MlpKind::kDenseSwiGlu) {
        (void)detail::json_find_int(js, "intermediate_size", out.dense_inter);
    }
    if (out.attn_kind == DFly2AttnKind::kNoPeMqa && has_hd) {
        out.qk_nope_dim = parsed_hd;
        out.v_head_dim  = parsed_hd;
        out.qk_rope_dim = 0;
    }
    double eps_d = 0.0;
    if (detail::json_find_double(js, "rms_norm_eps", eps_d) && eps_d > 0.0) {
        out.rms_norm_eps = static_cast<float>(eps_d);
    }
    (void)detail::json_find_int(js, "target_index_topk", out.target_index_topk);
    (void)detail::json_find_int(js, "index_topk", out.target_index_topk);
    (void)detail::json_find_int(js, "dfly_target_index_topk", out.target_index_topk);
    (void)detail::json_find_int(js, "hidden_correction_intermediate_size", out.corr_inter_size);
    (void)detail::json_find_int(js, "corr_inter_size", out.corr_inter_size);
    (void)detail::json_find_int(js, "dfly_correction_inter_size", out.corr_inter_size);
    (void)detail::json_find_int(js, "dfly_logit_correction_rank", out.logit_corr_rank);
    if (out.family == ModelFamily::kDeepSeekV41Flash) {
        (void)detail::json_find_int(js, "sliding_window", out.near_window_size);
    }
    std::string mtp_fus_s;
    if (detail::json_find_str(js, "mtp_fusion", mtp_fus_s)) {
        std::string lo = mtp_fus_s;
        for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (lo == "none" || lo == "off" || lo == "false")      out.mtp_fusion = DFly2MtpFusion::kNone;
        else if (lo == "slot0")                                out.mtp_fusion = DFly2MtpFusion::kSlot0;
        else if (lo == "fuse012" || lo == "slot012")           out.mtp_fusion = DFly2MtpFusion::kFuse012;
    }
    std::string gate_act_s;
    if (detail::json_find_str(js, "mtp_gate_act", gate_act_s) ||
        detail::json_find_str(js, "mtp_fusion_gate_act", gate_act_s)) {
        std::string lo = gate_act_s;
        for (char& ch : lo) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (lo == "tanh")        out.mtp_gate_act = DFly2MtpGateAct::kTanh;
        else if (lo == "linear") out.mtp_gate_act = DFly2MtpGateAct::kLinear;
    }
    bool causal_b = out.causal_block;
    if (detail::json_find_bool(js, "causal_block", causal_b) ||
        detail::json_find_bool(js, "is_causal", causal_b) ||
        detail::json_find_bool(js, "attention_causal", causal_b)) {
        out.causal_block = causal_b;
    }
    bool sfa_b = out.sample_from_anchor;
    if (detail::json_find_bool(js, "sample_from_anchor", sfa_b) ||
        detail::json_find_bool(js, "dfly_sample_from_anchor", sfa_b)) {
        out.sample_from_anchor = sfa_b;
    }
    int n_kv = 0;
    if (detail::json_find_int_array(js, "dfly_target_kv_layers", out.target_kv_layers, kMaxDraftLayers, n_kv) ||
        detail::json_find_int_array(js, "target_kv_layers", out.target_kv_layers, kMaxDraftLayers, n_kv)) {
        out.num_layers = std::min(out.num_layers, n_kv);
        for (int i = 0; i < out.num_layers; ++i) out.target_index_layers[i] = out.target_kv_layers[i];
    }
    int n_idx = 0;
    (void)(detail::json_find_int_array(js, "dfly_target_index_layer", out.target_index_layers, kMaxDraftLayers, n_idx) ||
           detail::json_find_int_array(js, "target_index_layers", out.target_index_layers, kMaxDraftLayers, n_idx) ||
           detail::json_find_int_array(js, "target_index_layer", out.target_index_layers, kMaxDraftLayers, n_idx));
    bool has_hc = false, has_conf = false, conf_lc = false;
    if (detail::json_find_bool(js, "enable_hidden_correction", has_hc)) {
        if (!has_hc) {
            out.correction_kind = DFly2CorrectionKind::kNone;
        } else {
            bool att_corr = (out.correction_kind == DFly2CorrectionKind::kAttentiveHidden);
            if (detail::json_find_bool(js, "attentive_correction", att_corr)) {
                out.correction_kind = att_corr ? DFly2CorrectionKind::kAttentiveHidden
                                               : DFly2CorrectionKind::kSwiGluHidden;
            } else if (out.correction_kind == DFly2CorrectionKind::kNone) {
                out.correction_kind = (out.attn_kind == DFly2AttnKind::kNoPeMqa)
                                          ? DFly2CorrectionKind::kSwiGluHidden
                                          : DFly2CorrectionKind::kAttentiveHidden;
            }
        }
    }
    if (detail::json_find_bool(js, "enable_confidence_head", has_conf) ||
        detail::json_find_bool(js, "dfly_enable_confidence_head", has_conf)) {
        out.has_confidence_head = has_conf;
    }
    if (detail::json_find_bool(js, "dfly_confidence_head_with_lc", conf_lc)) {
        out.conf_with_lc = conf_lc;
    }
    return true;
}

// ============================================================================
// 7. Non-Owning FP32 Weight Views Consumed by `DFly2Runtime`
// ============================================================================
struct DFly2MtpFusionWeights {
    const float* enorm   = nullptr;  // [H]
    const float* hnorm   = nullptr;  // [H]
    const float* eh_proj = nullptr;  // [H, 2*H]
    const float* gate    = nullptr;  // [H] (slot 0, zero-initialized)
    const float* gate1   = nullptr;  // [H] (optional slot 1 for fuse012)
    const float* gate2   = nullptr;  // [H] (optional slot 2 for fuse012)
};

struct DFly2LayerWeights {
    const float* input_norm     = nullptr; // [H]
    const float* post_attn_norm = nullptr; // [H]

    // Absorbed MLA attention weights (Hy4.1 / GLM-5.3 / DS-V4.1)
    const float* q_a_proj       = nullptr; // [q_lora, H] (if q_lora > 0)
    const float* q_a_norm       = nullptr; // [q_lora]    (if q_lora > 0)
    const float* q_b_proj       = nullptr; // [NH * (qk_nope + qk_rope), q_in_dim]
    const float* kv_a_proj      = nullptr; // [kv_lora + qk_rope, H]
    const float* kv_a_norm      = nullptr; // [kv_lora]
    const float* w_uk           = nullptr; // [NH, qk_nope, kv_lora]
    const float* w_uv           = nullptr; // [NH, v_head, kv_lora]

    // Direct split K/V MQA attention weights (NemoChonk-95B kNoPeMqa: 16Q/1KV D=256)
    const float* q_proj         = nullptr; // [NH * qk_nope, H]
    const float* k_proj         = nullptr; // [qk_nope, H]
    const float* v_proj         = nullptr; // [v_head, H]

    const float* o_proj         = nullptr; // [H, NH * v_head]
    const float* linear_gate    = nullptr; // Optional [NH * v_head, H] (Hy4 gated MLA)
    const float* post_proj_norm = nullptr; // Optional [H]
    const float* attn_sink      = nullptr; // Optional [NH]

    // Dense SwiGLU MLP (when mlp_kind == kDenseSwiGlu)
    const float* dense_gate     = nullptr; // [dense_inter, H]
    const float* dense_up       = nullptr; // [dense_inter, H]
    const float* dense_down     = nullptr; // [H, dense_inter]

    // MoE / LatentMoE (when mlp_kind == kStandardMoE or kLatentMoE)
    const float* router_w       = nullptr; // [num_experts, H]
    const float* router_bias    = nullptr; // Optional [num_experts]
    const float* latent_down    = nullptr; // [routed_hidden, H] (kLatentMoE)
    const float* latent_up      = nullptr; // [H, routed_hidden] (kLatentMoE)
    const float* exp_gate       = nullptr; // [num_experts, moe_inter, moe_in_dim]
    const float* exp_up         = nullptr; // [num_experts, moe_inter, moe_in_dim]
    const float* exp_down       = nullptr; // [num_experts, moe_in_dim, moe_inter]
    const float* sh_gate        = nullptr; // [shared_inter, H]
    const float* sh_up          = nullptr; // [shared_inter, H]
    const float* sh_down        = nullptr; // [H, shared_inter]
    const float* combine_norm   = nullptr; // Optional [H]
};

struct DFly2HiddenCorrWeights {
    const float* hidden_norm     = nullptr; // [H]
    const float* embed_norm      = nullptr; // [H]
    // Inherited SwiGLU branch over z_k = [Norm(h_k); Norm(Emb(y_{k-1}))] (dim = 2*H)
    const float* gate_proj       = nullptr; // [corr_inter, 2*H]
    const float* up_proj         = nullptr; // [corr_inter, 2*H]
    const float* down_proj       = nullptr; // [H, corr_inter]
    // Attentive correction branch (Eq. 11; nullptr when correction_kind == kSwiGluHidden)
    const float* q_in            = nullptr; // [q_lora, 2*H] (or [NH * q_head_dim, 2*H])
    const float* q_a_norm        = nullptr; // [q_lora]
    const float* q_b_proj        = nullptr; // [NH * q_head_dim, q_lora]
    const float* kv_in           = nullptr; // [kv_lora + qk_rope, 2*H]
    const float* kv_a_norm       = nullptr; // [kv_lora]
    const float* w_uk            = nullptr; // [NH, qk_nope, kv_lora]
    const float* w_uv            = nullptr; // [NH, v_head, kv_lora]
    const float* block_gate      = nullptr; // [NH, 2*H]
    const float* block_gate_bias = nullptr; // [NH, max_block_slots]
    const float* block_rel_bias  = nullptr; // [NH, max_block_slots]
    const float* block_sink      = nullptr; // Optional [NH]
    const float* ctx_sink        = nullptr; // Optional [NH]
    const float* o_proj          = nullptr; // W_c^O: [H, NH * v_head] (zero-initialized!)
    // Optional confidence head (NemoChonk DFly2: [H])
    const float* conf_w          = nullptr;
    float        conf_b          = 0.0f;
};

struct DFly2LogitCorrWeights {
    const float* hidden_norm = nullptr; // [H]
    const float* embed_norm  = nullptr; // [H]
    const float* gate_proj   = nullptr; // [corr_inter, 2*H]
    const float* up_proj     = nullptr; // [corr_inter, 2*H]
    const float* down_proj   = nullptr; // [logit_corr_rank, corr_inter]
    // When cfg.logit_corr_vocab_out == true (hy_v4_next_dfly v2): out_proj is [V, logit_corr_rank]
    // (additive logit delta); when false: out_proj is [H, logit_corr_rank] (hidden delta).
    const float* out_proj    = nullptr;
    const float* slot_scale  = nullptr; // [max_block_slots] (dims [7] in hy_v4_next_dfly v2)
    // When cfg.conf_with_lc == true (hy_v4_next_dfly v2): conf_w is [H + logit_corr_rank] = [3200]!
    // When false: conf_w is [H].
    const float* conf_w      = nullptr;
    float        conf_b      = 0.0f;
};

struct DFly2Weights {
    DFly2MtpFusionWeights  mtp_fusion{};
    DFly2LayerWeights      layers[kMaxDraftLayers]{};
    const float*           final_norm = nullptr; // [H]
    DFly2HiddenCorrWeights hidden_corr{};
    DFly2LogitCorrWeights  logit_corr{};
};

}  // namespace dfly2
}  // namespace gx
