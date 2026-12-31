// nemochonk_spec.hpp — Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) Exact Architecture
// Descriptor, GGUF Tensor Inventory (`1,048` Trunk + `29` MTP), Pixtral `mmproj` (`277`) Skip
// Filter, `MXFP4` Byte Math, VRAM/KV Budget Calculator, & `tekken-num3` / `reasoning_effort` Config.
//
// Ground-truth verified directly against:
//   - `mistralai/NemoChonk-Nano-95B-A7B-Preview` (`params.json`, `README.md`)
//   - `mistral/Mistral5-NemoChonk-Preview` (`vllm/mistral_large5/nvidia/*.py`)
//   - `ggml-org/llama.cpp@master` (`src/models/nemochonk.cpp`, `src/llama-arch.cpp`)
//   - `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` headers (`UD-Q4_K_XL`, `mtp_q8_0`, `mmproj_bf16`)
//   - `sharar-project/NemoChonk-Nano-95B-A7B-DFly2` (`dfly2_config.json`)
//
// Standalone C++20 header wrapping locked `shared/src/model_spec_v2.hpp` (`gx::NemoChonk95BSpecT<TP>`).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <string>
#include <string_view>
#include <vector>

#include "common/model_spec.hpp"
#include "kernels/mxfp4_rdna3.cuh"

namespace gx {
namespace nemochonk {

// ============================================================================
// 1. Canonical ModelSpec Aliases & Architecture Constants
// ============================================================================
using SpecTP2 = gx::NemoChonk95BSpecT<2>;
using SpecTP1 = gx::NemoChonk95BSpecT<1>;

static constexpr std::string_view kGgufArchName        = "nemochonk";
static constexpr std::string_view kOfficialModelName   = "NemoChonk-Nano-95B-A7B-Preview";
static constexpr std::string_view kTokenizerModel      = "gpt2";
static constexpr std::string_view kTokenizerPre        = "tekken-num3";
static constexpr std::string_view kRouterBiasSpace     = "score";

// Official 72-sublayer Megatron pattern from `params.json:100`:
//   'M' = GDP linear attention (32)
//   '*' = NoPE DSA MQA attention (8)
//   '-' = Dense clamped squared-ReLU FFN (4)
//   'E' = Latent Shortcut MoE 512/10+1 (28)
// Fuses into 40 GGUF trunk blocks (`blk.0..39`): 4 `M-`, 8 `M` (FFN-less), 8 `*E`, 20 `ME`.
static constexpr std::string_view kHybridLayerPattern72 =
    "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-";
static_assert(kHybridLayerPattern72.size() == 72, "params.json n_layers must be 72 sublayers");

// Verified exact tensor counts (matching GGUF headers to the single tensor):
//   Trunk (`split.tensors.count` in `UD-Q4_K_XL-00002-of-00002.gguf`): 1,048 tensors
//   MTP   (`n_tensors` in `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf`): 29 tensors
//   Vision (`n_tensors` in `mmproj-BF16.gguf`, `general.architecture=clip`, `pixtral`): 277 tensors
static constexpr int kTrunkBlocks             = SpecTP2::kLayers;          // 40
static constexpr int kMtpBlockIndex           = 40;                        // blk.40
static constexpr int kTotalBlocksWithMtp      = kTrunkBlocks + 1;          // 41
static constexpr int kExpectedTrunkTensors    = 1048;
static constexpr int kExpectedMtpTensors      = 29;
static constexpr int kPixtralMmprojTensors    = 277;

// ============================================================================
// 2. Exact Block-Role Queries (40 Trunk Blocks + `blk.40` MTP)
// ============================================================================
enum class BlockRole : uint8_t {
    kGdpDenseFfn  = 0,  // "M-" : blk.{0, 1, 38, 39}                  (4 blocks)
    kGdpFfnLess   = 1,  // "M"  : blk.{2, 6, 11, 16, 21, 26, 31, 35} (8 blocks)
    kMqaLatentMoE = 2,  // "*E" : blk.{3, 7, 12, 17, 22, 27, 32, 36} (8 blocks)
    kGdpLatentMoE = 3,  // "ME" : remaining 20 trunk blocks           (20 blocks)
    kMtpMqaMoE    = 4,  // "MTP": blk.40 (separate MTP GGUF)          (1 block)
};

constexpr bool is_mqa(int L) {
    if (L == kMtpBlockIndex) return true;
    if (L < 0 || L >= kTrunkBlocks) return false;
    return SpecTP2::is_mqa_layer(L);
}

constexpr bool is_gdp(int L) {
    if (L < 0 || L >= kTrunkBlocks) return false;
    return !SpecTP2::is_mqa_layer(L);
}

constexpr bool is_dense(int L) {
    if (L < 0 || L >= kTrunkBlocks) return false;
    return SpecTP2::is_dense_ffn_layer(L);
}

constexpr bool is_ffnless(int L) {
    if (L < 0 || L >= kTrunkBlocks) return false;
    return SpecTP2::is_ffn_less_layer(L);
}

constexpr bool is_moe(int L) {
    if (L == kMtpBlockIndex) return true;
    if (L < 0 || L >= kTrunkBlocks) return false;
    return SpecTP2::layer_is_moe(L);
}

constexpr bool has_ffn(int L) {
    if (L == kMtpBlockIndex) return true;
    if (L < 0 || L >= kTrunkBlocks) return false;
    return SpecTP2::layer_has_ffn(L);
}

constexpr bool is_mtp_block(int L) {
    return L == kMtpBlockIndex;
}

constexpr bool has_shortcut_moe(int L) {
    // Trunk MoE blocks (28) always have `hc_moe_read` + `ffn_pre_exp_norm`;
    // MTP `blk.40` (`params.json:86` `shortcut_moe = true`) has `ffn_pre_exp_norm` (no wide residual).
    return is_moe(L);
}

constexpr BlockRole block_role(int L) {
    if (L == kMtpBlockIndex) return BlockRole::kMtpMqaMoE;
    if (is_dense(L))         return BlockRole::kGdpDenseFfn;
    if (is_ffnless(L))       return BlockRole::kGdpFfnLess;
    if (is_mqa(L))           return BlockRole::kMqaLatentMoE;
    return BlockRole::kGdpLatentMoE;
}

constexpr std::string_view block_role_tag(int L) {
    switch (block_role(L)) {
        case BlockRole::kGdpDenseFfn:  return "M-";
        case BlockRole::kGdpFfnLess:   return "M";
        case BlockRole::kMqaLatentMoE: return "*E";
        case BlockRole::kGdpLatentMoE: return "ME";
        case BlockRole::kMtpMqaMoE:    return "MTP";
    }
    return "?";
}

// Compile-time parser of `kHybridLayerPattern72` proving 1:1 equivalence with `NemoChonk95BSpecT`.
struct ParsedPatternSummary {
    int n_blocks    = 0;
    int n_gdp       = 0;
    int n_mqa       = 0;
    int n_dense     = 0;
    int n_ffnless   = 0;
    int n_moe       = 0;
    std::array<BlockRole, kTrunkBlocks> roles{};
    bool valid      = false;
};

constexpr ParsedPatternSummary parse_hybrid_pattern_72() {
    ParsedPatternSummary s{};
    size_t i = 0;
    while (i < kHybridLayerPattern72.size()) {
        if (s.n_blocks >= kTrunkBlocks) return s;
        const char mixer = kHybridLayerPattern72[i++];
        const bool mqa   = (mixer == '*');
        if (mixer != 'M' && mixer != '*') return s;
        if (mqa) ++s.n_mqa; else ++s.n_gdp;

        BlockRole role = BlockRole::kGdpFfnLess;
        if (i < kHybridLayerPattern72.size() &&
            (kHybridLayerPattern72[i] == '-' || kHybridLayerPattern72[i] == 'E')) {
            const char ffn = kHybridLayerPattern72[i++];
            if (ffn == '-') {
                if (mqa) return s;  // NemoChonk never pairs MQA with dense FFN
                role = BlockRole::kGdpDenseFfn;
                ++s.n_dense;
            } else {
                role = mqa ? BlockRole::kMqaLatentMoE : BlockRole::kGdpLatentMoE;
                ++s.n_moe;
            }
        } else {
            if (mqa) return s;  // NemoChonk never has FFN-less MQA
            role = BlockRole::kGdpFfnLess;
            ++s.n_ffnless;
        }
        s.roles[static_cast<size_t>(s.n_blocks++)] = role;
    }
    if (s.n_blocks != kTrunkBlocks) return s;
    for (int L = 0; L < kTrunkBlocks; ++L) {
        if (s.roles[static_cast<size_t>(L)] != block_role(L)) return s;
    }
    s.valid = (s.n_gdp == 32 && s.n_mqa == 8 && s.n_dense == 4 && s.n_ffnless == 8 && s.n_moe == 28);
    return s;
}

static constexpr ParsedPatternSummary kVerifiedPattern = parse_hybrid_pattern_72();
static_assert(kVerifiedPattern.valid, "params.json 72-sublayer pattern mismatch vs NemoChonk95BSpecT");

// Exact dense slot helpers (matching `model_spec_v2.hpp` layer table)
constexpr int global_kv_slot(int L) {
    return (L >= 0 && L < kTrunkBlocks) ? SpecTP2::global_kv_slot(L) : -1;
}
constexpr int recurrent_slot(int L) {
    return (L >= 0 && L < kTrunkBlocks) ? SpecTP2::recurrent_slot(L) : -1;
}
constexpr int moe_slot(int L) {
    return (L >= 0 && L < kTrunkBlocks) ? static_cast<int>(SpecTP2::layer_desc(L).moe_slot) : -1;
}

// ============================================================================
// 3. Exact GGUF Metadata Key Names (`nemochonk.cpp:5-41`, `gguf_header_ud_q4_k_xl_s1.json`)
// ============================================================================
struct GgufMetadataKeys {
    static constexpr std::string_view kArch              = "general.architecture";
    static constexpr std::string_view kBlockCount        = "nemochonk.block_count";
    static constexpr std::string_view kContextLength     = "nemochonk.context_length";
    static constexpr std::string_view kEmbeddingLength   = "nemochonk.embedding_length";
    static constexpr std::string_view kFeedForwardLength = "nemochonk.feed_forward_length";
    static constexpr std::string_view kHeadCount         = "nemochonk.attention.head_count";
    static constexpr std::string_view kHeadCountKv       = "nemochonk.attention.head_count_kv";
    static constexpr std::string_view kKeyLength         = "nemochonk.attention.key_length";
    static constexpr std::string_view kValueLength       = "nemochonk.attention.value_length";
    static constexpr std::string_view kRmsEps            = "nemochonk.attention.layer_norm_rms_epsilon";
    static constexpr std::string_view kLayerNormEps      = "nemochonk.attention.layer_norm_epsilon";
    static constexpr std::string_view kIdxHeadCount      = "nemochonk.attention.indexer.head_count";
    static constexpr std::string_view kIdxKeyLength      = "nemochonk.attention.indexer.key_length";
    static constexpr std::string_view kIdxTopK           = "nemochonk.attention.indexer.top_k";
    static constexpr std::string_view kSsmConvKernel     = "nemochonk.ssm.conv_kernel";
    static constexpr std::string_view kSsmGroupCount     = "nemochonk.ssm.group_count";
    static constexpr std::string_view kSsmStateSize      = "nemochonk.ssm.state_size";
    static constexpr std::string_view kSsmTimeStepRank   = "nemochonk.ssm.time_step_rank";
    static constexpr std::string_view kSsmInnerSize      = "nemochonk.ssm.inner_size";
    static constexpr std::string_view kHcCount           = "nemochonk.hyper_connection.count";
    static constexpr std::string_view kExpertCount       = "nemochonk.expert_count";
    static constexpr std::string_view kExpertUsedCount   = "nemochonk.expert_used_count";
    static constexpr std::string_view kExpertSharedCount = "nemochonk.expert_shared_count";
    static constexpr std::string_view kMoeLatentSize     = "nemochonk.moe_latent_size";
    static constexpr std::string_view kExpertFfnLength   = "nemochonk.expert_feed_forward_length";
    static constexpr std::string_view kExpertWeightScale = "nemochonk.expert_weights_scale";
    static constexpr std::string_view kExpertWeightNorm  = "nemochonk.expert_weights_norm";
    static constexpr std::string_view kExpertGatingFunc  = "nemochonk.expert_gating_func";
    static constexpr std::string_view kRouterBiasSpace   = "nemochonk.router_bias_space";
    static constexpr std::string_view kNextnPredictLayers = "nemochonk.nextn_predict_layers";
};

// ============================================================================
// 4. Exact GGUF Tensor Name Table (`nemochonk.cpp:89-185`, `gguf_header_ud_q4_k_xl_s2.json`)
// ============================================================================
enum class TensorQuantHint : uint8_t {
    kF32   = 0,   // GGML_TYPE_F32   (norms, router, biases, wide-res, conv1d, ssm_a/dt)
    kQ8_0  = 8,   // GGML_TYPE_Q8_0  (non-routed linear projections in UD-Q4_K_XL)
    kMXFP4 = 39,  // GGML_TYPE_MXFP4 (native 4-bit routed experts ffn_{up,down}_exps)
    kBF16  = 30,  // GGML_TYPE_BF16  (non-routed projections in UD-Q8_K_XL / mmproj)
};

struct TensorEntry {
    std::string     name;
    int64_t         ne[4];      // GGML column-major dims {ne0, ne1, ne2, ne3}
    TensorQuantHint default_qt; // Typical quant in Unsloth UD-Q4_K_XL
    int             block_idx;  // -1 for global, 0..39 trunk, 40 MTP
};

inline std::string fmt_blk_tensor(int L, std::string_view suffix) {
    char buf[96];
    std::snprintf(buf, sizeof(buf), "blk.%d.%.*s", L,
                  static_cast<int>(suffix.size()), suffix.data());
    return std::string(buf);
}

// Emits the exact 1,048 trunk GGUF tensors matching `nemochonk.cpp:89-185` and
// `gguf_header_ud_q4_k_xl_s2.json` verbatim.
inline std::vector<TensorEntry> build_trunk_tensor_table(int n_vocab = SpecTP2::kVocab) {
    constexpr int64_t H   = SpecTP2::kEmbd;          // 3072
    constexpr int64_t V   = SpecTP2::kGdpInnerDim;   // 1536
    constexpr int64_t S   = SpecTP2::kHc;            // 3
    constexpr int64_t LD  = SpecTP2::kLatentDim;     // 768
    constexpr int64_t EF  = SpecTP2::kMoeFfn;        // 4096
    constexpr int64_t DF  = SpecTP2::kDenseFfn;      // 12288
    constexpr int64_t E   = SpecTP2::kNExperts;      // 512
    constexpr int64_t GH  = SpecTP2::kGdpHeads;      // 24
    constexpr int64_t GR  = SpecTP2::kGdpHouseholder;// 3
    constexpr int64_t GK  = SpecTP2::kGdpConvKernel; // 4
    constexpr int64_t GC  = SpecTP2::kGdpConvDim;    // 16896
    constexpr int64_t GD  = SpecTP2::kGdpQkHeadDim * GH; // 3072
    constexpr int64_t MQ  = SpecTP2::kQsaQHeads * SpecTP2::kQsaHeadDim; // 4096
    constexpr int64_t MKV = SpecTP2::kQsaKvHeads * SpecTP2::kQsaHeadDim;// 256
    constexpr int64_t IH  = SpecTP2::kIdxHeads;      // 4
    constexpr int64_t ID  = SpecTP2::kIdxDim;        // 128

    std::vector<TensorEntry> out;
    out.reserve(kExpectedTrunkTensors);

    // 4 Global tensors
    out.push_back({"token_embd.weight",   {H, n_vocab, 1, 1}, TensorQuantHint::kQ8_0, -1});
    out.push_back({"output.weight",       {H, n_vocab, 1, 1}, TensorQuantHint::kQ8_0, -1});
    out.push_back({"output_norm.weight",  {H, 1, 1, 1},       TensorQuantHint::kF32,  -1});
    out.push_back({"hc_head_read.weight", {S, 1, 1, 1},       TensorQuantHint::kF32,  -1});

    for (int L = 0; L < kTrunkBlocks; ++L) {
        // Common pre-attention norm + 3-stream static WideResidual (all 40 trunk blocks)
        out.push_back({fmt_blk_tensor(L, "attn_norm.weight"),     {H, 1, 1, 1}, TensorQuantHint::kF32, L});
        out.push_back({fmt_blk_tensor(L, "hc_attn_read.weight"),  {S, 1, 1, 1}, TensorQuantHint::kF32, L});
        out.push_back({fmt_blk_tensor(L, "hc_attn_write.weight"), {S, 1, 1, 1}, TensorQuantHint::kF32, L});
        out.push_back({fmt_blk_tensor(L, "hc_attn_mix.weight"),   {S, S, 1, 1}, TensorQuantHint::kF32, L});

        if (is_gdp(L)) {
            // 11 GDP tensors (`nemochonk.cpp:124-134`, verified `blk.37..39` in s2.json)
            out.push_back({fmt_blk_tensor(L, "attn_q.weight"),      {H, GD, 1, 1},    TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "attn_k.weight"),      {H, GD * GR, 1, 1}, TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "attn_v.weight"),      {H, V * GR, 1, 1},  TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "attn_output.weight"), {V, H, 1, 1},     TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "attn_gate.weight"),   {H, V, 1, 1},     TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "ssm_conv1d.weight"),  {GK, GC, 1, 1},   TensorQuantHint::kF32,  L});
            out.push_back({fmt_blk_tensor(L, "ssm_alpha.weight"),   {H, GH, 1, 1},    TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "ssm_beta.weight"),    {H, GH * GR, 1, 1}, TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "ssm_a.weight"),       {GH, 1, 1, 1},    TensorQuantHint::kF32,  L});
            out.push_back({fmt_blk_tensor(L, "ssm_dt.bias"),        {GH, 1, 1, 1},    TensorQuantHint::kF32,  L});
            out.push_back({fmt_blk_tensor(L, "ssm_norm.weight"),    {V, 1, 1, 1},     TensorQuantHint::kF32,  L});
        } else {
            // 11 NoPE DSA MQA tensors (`nemochonk.cpp:139-150`, verified `blk.36` in s2.json)
            out.push_back({fmt_blk_tensor(L, "attn_q.weight"),           {H, MQ, 1, 1},     TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "attn_k.weight"),           {H, MKV, 1, 1},    TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "attn_v.weight"),           {H, MKV, 1, 1},    TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "attn_output.weight"),      {MQ, H, 1, 1},     TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "indexer.q_norm.weight"),   {H, 1, 1, 1},      TensorQuantHint::kF32,  L});
            out.push_back({fmt_blk_tensor(L, "indexer.q_norm.bias"),     {H, 1, 1, 1},      TensorQuantHint::kF32,  L});
            out.push_back({fmt_blk_tensor(L, "indexer.k_norm.weight"),   {ID, 1, 1, 1},     TensorQuantHint::kF32,  L});
            out.push_back({fmt_blk_tensor(L, "indexer.k_norm.bias"),     {ID, 1, 1, 1},     TensorQuantHint::kF32,  L});
            out.push_back({fmt_blk_tensor(L, "indexer.attn_q_b.weight"), {H, ID * IH, 1, 1}, TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "indexer.attn_k.weight"),   {H, ID, 1, 1},     TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "indexer.proj.weight"),     {H, IH, 1, 1},     TensorQuantHint::kF32,  L});
        }

        if (is_ffnless(L)) continue;

        // Common FFN norm + WideResidual (32 FFN blocks)
        out.push_back({fmt_blk_tensor(L, "ffn_norm.weight"),     {H, 1, 1, 1}, TensorQuantHint::kF32, L});
        out.push_back({fmt_blk_tensor(L, "hc_ffn_read.weight"),  {S, 1, 1, 1}, TensorQuantHint::kF32, L});
        out.push_back({fmt_blk_tensor(L, "hc_ffn_write.weight"), {S, 1, 1, 1}, TensorQuantHint::kF32, L});
        out.push_back({fmt_blk_tensor(L, "hc_ffn_mix.weight"),   {S, S, 1, 1}, TensorQuantHint::kF32, L});

        if (is_dense(L)) {
            // 2 Dense non-gated clamped-ReLU^2 FFN tensors (NO ffn_gate!)
            out.push_back({fmt_blk_tensor(L, "ffn_up.weight"),   {H, DF, 1, 1}, TensorQuantHint::kQ8_0, L});
            out.push_back({fmt_blk_tensor(L, "ffn_down.weight"), {DF, H, 1, 1}, TensorQuantHint::kQ8_0, L});
        } else {
            // 11 Latent Shortcut MoE tensors (`nemochonk.cpp:171-183`, NO gate_exps / gate_shexp!)
            out.push_back({fmt_blk_tensor(L, "hc_moe_read.weight"),      {S, 1, 1, 1},    TensorQuantHint::kF32,   L});
            out.push_back({fmt_blk_tensor(L, "ffn_pre_exp_norm.weight"), {H, 1, 1, 1},    TensorQuantHint::kF32,   L});
            out.push_back({fmt_blk_tensor(L, "ffn_gate_inp.weight"),     {H, E, 1, 1},    TensorQuantHint::kF32,   L});
            out.push_back({fmt_blk_tensor(L, "exp_probs_b.bias"),        {E, 1, 1, 1},    TensorQuantHint::kF32,   L});
            out.push_back({fmt_blk_tensor(L, "ffn_latent_down.weight"),  {H, LD, 1, 1},   TensorQuantHint::kQ8_0,  L});
            out.push_back({fmt_blk_tensor(L, "ffn_latent_up.weight"),    {LD, H, 1, 1},   TensorQuantHint::kQ8_0,  L});
            out.push_back({fmt_blk_tensor(L, "ffn_routed_norm.weight"),  {LD, 1, 1, 1},   TensorQuantHint::kF32,   L});
            out.push_back({fmt_blk_tensor(L, "ffn_up_exps.weight"),      {LD, EF, E, 1},  TensorQuantHint::kMXFP4, L});
            out.push_back({fmt_blk_tensor(L, "ffn_down_exps.weight"),    {EF, LD, E, 1},  TensorQuantHint::kMXFP4, L});
            out.push_back({fmt_blk_tensor(L, "ffn_up_shexp.weight"),     {H, EF, 1, 1},   TensorQuantHint::kQ8_0,  L});
            out.push_back({fmt_blk_tensor(L, "ffn_down_shexp.weight"),   {EF, H, 1, 1},   TensorQuantHint::kQ8_0,  L});
        }
    }
    return out;
}

// Emits the exact 29 tensors of `mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf` (`blk.40` + shared emb/head).
inline std::vector<TensorEntry> build_mtp_tensor_table(int n_vocab = SpecTP2::kVocab) {
    constexpr int64_t H   = SpecTP2::kEmbd;
    constexpr int64_t LD  = SpecTP2::kLatentDim;
    constexpr int64_t EF  = SpecTP2::kMoeFfn;
    constexpr int64_t E   = SpecTP2::kNExperts;
    constexpr int64_t MQ  = SpecTP2::kQsaQHeads * SpecTP2::kQsaHeadDim;
    constexpr int64_t MKV = SpecTP2::kQsaKvHeads * SpecTP2::kQsaHeadDim;
    constexpr int64_t IH  = SpecTP2::kIdxHeads;
    constexpr int64_t ID  = SpecTP2::kIdxDim;
    constexpr int     L   = kMtpBlockIndex;

    std::vector<TensorEntry> out;
    out.reserve(kExpectedMtpTensors);

    // 2 Global shared embedding/output tensors carried in standalone MTP GGUF
    out.push_back({"token_embd.weight", {H, n_vocab, 1, 1}, TensorQuantHint::kQ8_0, -1});
    out.push_back({"output.weight",     {H, n_vocab, 1, 1}, TensorQuantHint::kQ8_0, -1});

    // 4 NextN projection & norm tensors (`nemochonk.cpp:107-110`)
    out.push_back({fmt_blk_tensor(L, "nextn.eh_proj.weight"),          {2 * H, H, 1, 1}, TensorQuantHint::kQ8_0, L});
    out.push_back({fmt_blk_tensor(L, "nextn.enorm.weight"),            {H, 1, 1, 1},     TensorQuantHint::kF32,  L});
    out.push_back({fmt_blk_tensor(L, "nextn.hnorm.weight"),            {H, 1, 1, 1},     TensorQuantHint::kF32,  L});
    out.push_back({fmt_blk_tensor(L, "nextn.shared_head_norm.weight"), {H, 1, 1, 1},     TensorQuantHint::kF32,  L});

    // 1 attn_norm + 11 NoPE DSA MQA tensors
    out.push_back({fmt_blk_tensor(L, "attn_norm.weight"),        {H, 1, 1, 1},      TensorQuantHint::kF32,  L});
    out.push_back({fmt_blk_tensor(L, "attn_q.weight"),           {H, MQ, 1, 1},     TensorQuantHint::kQ8_0, L});
    out.push_back({fmt_blk_tensor(L, "attn_k.weight"),           {H, MKV, 1, 1},    TensorQuantHint::kQ8_0, L});
    out.push_back({fmt_blk_tensor(L, "attn_v.weight"),           {H, MKV, 1, 1},    TensorQuantHint::kQ8_0, L});
    out.push_back({fmt_blk_tensor(L, "attn_output.weight"),      {MQ, H, 1, 1},     TensorQuantHint::kQ8_0, L});
    out.push_back({fmt_blk_tensor(L, "indexer.q_norm.weight"),   {H, 1, 1, 1},      TensorQuantHint::kF32,  L});
    out.push_back({fmt_blk_tensor(L, "indexer.q_norm.bias"),     {H, 1, 1, 1},      TensorQuantHint::kF32,  L});
    out.push_back({fmt_blk_tensor(L, "indexer.k_norm.weight"),   {ID, 1, 1, 1},     TensorQuantHint::kF32,  L});
    out.push_back({fmt_blk_tensor(L, "indexer.k_norm.bias"),     {ID, 1, 1, 1},     TensorQuantHint::kF32,  L});
    out.push_back({fmt_blk_tensor(L, "indexer.attn_q_b.weight"), {H, ID * IH, 1, 1}, TensorQuantHint::kQ8_0, L});
    out.push_back({fmt_blk_tensor(L, "indexer.attn_k.weight"),   {H, ID, 1, 1},     TensorQuantHint::kQ8_0, L});
    out.push_back({fmt_blk_tensor(L, "indexer.proj.weight"),     {H, IH, 1, 1},     TensorQuantHint::kF32,  L});

    // 1 ffn_norm + 10 LatentMoE tensors (MTP uses single residual stream -> no hc_* tensors!)
    out.push_back({fmt_blk_tensor(L, "ffn_norm.weight"),         {H, 1, 1, 1},   TensorQuantHint::kF32,   L});
    out.push_back({fmt_blk_tensor(L, "ffn_pre_exp_norm.weight"), {H, 1, 1, 1},   TensorQuantHint::kF32,   L});
    out.push_back({fmt_blk_tensor(L, "ffn_gate_inp.weight"),     {H, E, 1, 1},   TensorQuantHint::kF32,   L});
    out.push_back({fmt_blk_tensor(L, "exp_probs_b.bias"),        {E, 1, 1, 1},   TensorQuantHint::kF32,   L});
    out.push_back({fmt_blk_tensor(L, "ffn_latent_down.weight"),  {H, LD, 1, 1},  TensorQuantHint::kQ8_0,  L});
    out.push_back({fmt_blk_tensor(L, "ffn_latent_up.weight"),    {LD, H, 1, 1},  TensorQuantHint::kQ8_0,  L});
    out.push_back({fmt_blk_tensor(L, "ffn_routed_norm.weight"),  {LD, 1, 1, 1},  TensorQuantHint::kF32,   L});
    out.push_back({fmt_blk_tensor(L, "ffn_up_exps.weight"),      {LD, EF, E, 1}, TensorQuantHint::kMXFP4, L});
    out.push_back({fmt_blk_tensor(L, "ffn_down_exps.weight"),    {EF, LD, E, 1}, TensorQuantHint::kMXFP4, L});
    out.push_back({fmt_blk_tensor(L, "ffn_up_shexp.weight"),     {H, EF, 1, 1},  TensorQuantHint::kQ8_0,  L});
    out.push_back({fmt_blk_tensor(L, "ffn_down_shexp.weight"),   {EF, H, 1, 1},  TensorQuantHint::kQ8_0,  L});

    return out;
}

// ============================================================================
// 5. Pixtral `mmproj` (`277` Tensors) Skip Filter & Vision Descriptor
// ============================================================================
struct PixtralVisionConfig {
    int   n_layers              = 30;
    int   hidden_size           = 2048;
    int   intermediate_size     = 6144;
    int   n_heads               = 16;
    int   patch_size            = 14;
    int   max_image_size        = 1540;
    int   spatial_merge_size    = 2;
    int   projection_dim        = 3072;
    float rope_theta            = 10000.0f;
    float norm_eps              = 1e-5f;
    int   image_token_id        = 10;
    int   image_break_token_id  = 12;
    int   image_end_token_id    = 13;
    int   mmproj_tensor_count   = kPixtralMmprojTensors;  // 277 in mmproj-BF16.gguf
};

constexpr bool starts_with(std::string_view s, std::string_view pfx) {
    return s.size() >= pfx.size() && s.substr(0, pfx.size()) == pfx;
}

constexpr bool contains_sv(std::string_view s, std::string_view needle) {
    return s.find(needle) != std::string_view::npos;
}

// Cleanly skips all 277 GGUF Pixtral `mmproj` tensors (`v.*`, `mm.*`) and HF safetensors
// vision/fake-quantizer prefixes (`model.py:125-130,278-281`) during text-only bring-up.
constexpr bool is_vision_or_skip_tensor(std::string_view name) {
    return starts_with(name, "v.") ||
           starts_with(name, "mm.") ||
           starts_with(name, "vision.") ||
           starts_with(name, "model.vision_") ||
           starts_with(name, "mm_embeddings.vision_encoder.") ||
           starts_with(name, "mm_embeddings.patch_merger.") ||
           starts_with(name, "mm_embeddings.pre_mm_projector_norm.") ||
           starts_with(name, "mm_embeddings.vision_language_projection.") ||
           contains_sv(name, ".image_tokens_fake_quantizer");
}

// ============================================================================
// 6. Exact Native `MXFP4` Expert Byte Math, Recurrent State & KV Footprint
// ============================================================================
static constexpr uint64_t kMxfp4UpRowBytes =
    (static_cast<uint64_t>(SpecTP2::kLatentDim) / gx::mxfp4::kBlockElems) * gx::mxfp4::kBlockBytes;  // 24 * 17 = 408 B
static constexpr uint64_t kMxfp4UpExpBytes =
    static_cast<uint64_t>(SpecTP2::kMoeFfn) * kMxfp4UpRowBytes;                                       // 4096 * 408 = 1,671,168 B
static constexpr uint64_t kMxfp4DownRowBytes =
    (static_cast<uint64_t>(SpecTP2::kMoeFfn) / gx::mxfp4::kBlockElems) * gx::mxfp4::kBlockBytes;     // 128 * 17 = 2,176 B
static constexpr uint64_t kMxfp4DownExpBytes =
    static_cast<uint64_t>(SpecTP2::kLatentDim) * kMxfp4DownRowBytes;                                  // 768 * 2176 = 1,671,168 B
// Non-gated 2-matrix expert (`up + down`, NO `gate` -> 33% smaller than SwiGLU!)
static constexpr uint64_t kMxfp4ExpertBytes =
    kMxfp4UpExpBytes + kMxfp4DownExpBytes;                                                            // 3,342,336 B (3.1875 MiB)
static constexpr uint64_t kMxfp4LayerExpertsBytes =
    static_cast<uint64_t>(SpecTP2::kNExperts) * kMxfp4ExpertBytes;                                    // 1,711,276,032 B (1.59375 GiB)
static constexpr uint64_t kMxfp4TrunkExpertsBytes =
    static_cast<uint64_t>(SpecTP2::kMoeLayers) * kMxfp4LayerExpertsBytes;                             // 47,915,728,896 B (44.625 GiB)
static constexpr uint64_t kMxfp4ActiveReadBytesPerTok =
    static_cast<uint64_t>(SpecTP2::kMoeLayers) * SpecTP2::kTopK * kMxfp4ExpertBytes;                  // 935,854,080 B (~0.872 GiB!)

static_assert(kMxfp4UpRowBytes == 408ULL && kMxfp4DownRowBytes == 2176ULL);
static_assert(kMxfp4ExpertBytes == 3342336ULL);
static_assert(kMxfp4TrunkExpertsBytes == 47915728896ULL);

// GDP recurrent & conv1d state footprints (`32` GDP layers, `24` heads, `[64, 128]` FP32)
static constexpr uint64_t kGdpStateBytesPerLayerTotal =
    static_cast<uint64_t>(SpecTP2::kGdpHeads) * SpecTP2::kGdpVHeadDim * SpecTP2::kGdpQkHeadDim * 4ULL; // 786,432 B (768 KiB)
static constexpr uint64_t kGdpStateBytesAllLayersTotal =
    static_cast<uint64_t>(SpecTP2::kGdpLayers) * kGdpStateBytesPerLayerTotal;                          // 25,165,824 B (24.0 MiB)
static constexpr uint64_t kGdpConvBytesAllLayersTotal =
    static_cast<uint64_t>(SpecTP2::kGdpLayers) * (SpecTP2::kGdpConvKernel - 1) *
    SpecTP2::kGdpConvDim * 4ULL;                                                                       // 6,488,064 B (~6.19 MiB)

static_assert(kGdpStateBytesPerLayerTotal == 786432ULL);
static_assert(kGdpStateBytesAllLayersTotal == 25165824ULL);  // Exact 24 MiB (12 MiB/card TP=2 -> 12.5% of 96 MiB MALL!)

// Global NoPE DSA MQA KV cache footprints (`8` layers, `1` replicated KV head/card, `D=256`, K+V)
enum class MqaKvMode : uint8_t {
    kFP16  = 0,  // 2 * 256 * 2 B = 1,024 B/tok/layer -> 8.00 KiB/tok across all 8 layers
    kINT8  = 1,  // 2 * 256 * 1 B =   512 B/tok/layer -> 4.00 KiB/tok across all 8 layers (payload)
    kNVFP4 = 2,  // 2 * (128 + 16) =  288 B/tok/layer -> 2.25 KiB/tok across all 8 layers (E2M1+UE4M3 g16)
};

constexpr uint64_t kv_bytes_per_tok_per_layer(MqaKvMode mode) {
    switch (mode) {
        case MqaKvMode::kFP16:  return 1024ULL;
        case MqaKvMode::kINT8:  return 512ULL;
        case MqaKvMode::kNVFP4: return 288ULL;
    }
    return 512ULL;
}

constexpr uint64_t kv_bytes_per_tok_all_layers(MqaKvMode mode) {
    return static_cast<uint64_t>(SpecTP2::kGlobalKvLayers) * kv_bytes_per_tok_per_layer(mode);
}

// Note: MQA has 1 KV head replicated per rank, so per-card KV size equals total logical KV size.
constexpr uint64_t kv_bytes_for_context_per_card(MqaKvMode mode, uint64_t seq_len) {
    return kv_bytes_per_tok_all_layers(mode) * seq_len;
}

// Exact rig VRAM fitment planner (Dual 7900 XTX 48 GiB [~44.0 GiB net] + optional RTX 4070 Ti 12 GiB [~11.0 GiB net])
struct RigFitBudget {
    double pack_gib              = 0.0;
    double dual_xtx_net_gib      = 44.0;
    double rtx_4070ti_net_gib    = 11.0;
    double xtx_placed_gib        = 0.0;
    double cuda_4070ti_gib       = 0.0;
    double ddr5_spill_gib        = 0.0;
    bool   fits_100pct_gpu       = false;
    bool   fits_dual_xtx_only    = false;
};

constexpr RigFitBudget compute_rig_fit(double pack_gib, bool use_4070ti,
                                       double dual_xtx_net_gib = 44.0,
                                       double rtx_4070ti_net_gib = 11.0) {
    RigFitBudget b{};
    b.pack_gib           = pack_gib;
    b.dual_xtx_net_gib   = dual_xtx_net_gib;
    b.rtx_4070ti_net_gib = use_4070ti ? rtx_4070ti_net_gib : 0.0;
    b.xtx_placed_gib     = (pack_gib <= dual_xtx_net_gib) ? pack_gib : dual_xtx_net_gib;
    double rem           = pack_gib - b.xtx_placed_gib;
    b.cuda_4070ti_gib    = (rem <= b.rtx_4070ti_net_gib) ? rem : b.rtx_4070ti_net_gib;
    rem                 -= b.cuda_4070ti_gib;
    b.ddr5_spill_gib     = (rem > 0.0) ? rem : 0.0;
    b.fits_dual_xtx_only = (pack_gib <= dual_xtx_net_gib);
    b.fits_100pct_gpu    = (b.ddr5_spill_gib == 0.0);
    return b;
}

// Verified Unsloth GGUF pack sizes (`unsloth__NemoChonk-Nano-95B-A7B-Preview-GGUF__sizes.json`)
static constexpr double kSizeUdIq2XxsGiB = 24.9222;  // 26,760,020,512 B
static constexpr double kSizeUdQ2KXlGiB  = 35.6937;  // 38,325,811,744 B
static constexpr double kSizeUdIq3XxsGiB = 38.5569;  // 41,400,149,536 B (100% Dual XTX!)
static constexpr double kSizeUdQ3KXlGiB  = 46.4787;  // 49,906,151,968 B
static constexpr double kSizeUdQ4KXlGiB  = 49.7166;  // 53,382,844,864 B (Native MXFP4, 100% Dual XTX + 4070 Ti!)
static constexpr double kSizeUdQ8KXlGiB  = 54.0402;  // 58,024,759,744 B (Native MXFP4 + BF16, 100% Dual XTX + 4070 Ti!)
static constexpr double kSizeMtpQ8_0GiB  = 3.2880;   //  3,530,492,736 B
static constexpr double kSizeMtpBf16GiB  = 4.7619;   //  5,113,063,712 B

// ============================================================================
// 7. Tokenizer (`tekken-num3`), `reasoning_effort`, Drafter (`DFly2` / MTP) & Runtime Config
// ============================================================================
enum class ReasoningEffort : uint8_t {
    kLow  = 0,  // Fastest responses, simple/well-defined tasks
    kHigh = 1,  // Default (`hf_official/README.md:88,102`)
    kMax  = 2,  // Maximum reasoning depth for frontier coding/agentic tasks
};

constexpr std::string_view reasoning_effort_str(ReasoningEffort e) {
    switch (e) {
        case ReasoningEffort::kLow:  return "low";
        case ReasoningEffort::kHigh: return "high";
        case ReasoningEffort::kMax:  return "max";
    }
    return "high";
}

constexpr bool parse_reasoning_effort(std::string_view s, ReasoningEffort& out) {
    if (s == "low")  { out = ReasoningEffort::kLow;  return true; }
    if (s == "high") { out = ReasoningEffort::kHigh; return true; }
    if (s == "max")  { out = ReasoningEffort::kMax;  return true; }
    return false;
}

// Community 4L DFly2 drafter (`sharar-project/NemoChonk-Nano-95B-A7B-DFly2/dfly2_config.json`)
struct DFly2Config {
    bool enabled                        = false;
    int  n_layers                       = 4;
    int  hidden_size                    = 3072;
    int  intermediate_size              = 9216;
    int  n_q_heads                      = 16;
    int  n_kv_heads                     = 1;
    int  head_dim                       = 256;
    int  vocab_size                     = 262144;
    int  mask_token_id                  = 999;
    int  target_index_topk              = 2048;
    bool enable_hidden_correction       = true;
    int  hidden_correction_inter        = 3072;
    bool enable_confidence_head         = true;
    std::array<int, 4> target_layer_ids = {21, 26, 31, 35}; // Hidden taps (4 GDP blocks before MQA!)
    std::array<int, 4> target_kv_layers = {22, 27, 32, 36}; // Shared target NoPE MQA KV & indexer slots
};

// Official 1-layer NextN MTP drafter (`params.json:77-98`, `nemochonk.cpp:283-308`)
struct MtpConfig {
    bool enabled      = false;
    int  n_layers     = 1;
    int  depth        = 3;
    int  block_idx    = kMtpBlockIndex;  // 40
    bool is_moe       = true;
    bool shortcut_moe = true;
    bool is_nope      = true;
    int  idx_topk     = 2048;
};

struct NemoChonkRuntimeConfig {
    int             tp               = 2;
    int             n_vocab          = SpecTP2::kVocab;       // Runtime-driven from GGUF for fine-tunes!
    int             max_ctx          = SpecTP2::kMaxPositionEmbd;
    MqaKvMode       kv_mode          = MqaKvMode::kINT8;      // 4 KiB/tok default (2.25 KiB/tok NVFP4 opt)
    ReasoningEffort reasoning_effort = ReasoningEffort::kHigh;
    // Recommended sampling defaults (`hf_official/README.md:112`)
    float           default_temp     = 1.0f;
    float           default_top_p    = 1.0f;
    float           default_min_p    = 0.005f;
    // Tokenizer / chat template contract
    bool            use_tekken_num3  = true;
    bool            honor_gguf_jinja = true;
    bool            skip_mmproj      = true;
    bool            use_4070ti_moe   = true;                  // Tier-2 CuMoePool for 100% GPU UD-Q4_K_XL
    DFly2Config     dfly2{};
    MtpConfig       mtp{};

    constexpr gx::RuntimeVocabLayout vocab_layout() const {
        return gx::RuntimeVocabLayout{n_vocab, tp};
    }

    // Drafter vocab safety guard (`MULTI_FAMILY_SPEC.md §3.4`)
    constexpr bool drafter_vocab_compatible(int drafter_vocab) const {
        return drafter_vocab == n_vocab;
    }
};

}  // namespace nemochonk
}  // namespace gx
