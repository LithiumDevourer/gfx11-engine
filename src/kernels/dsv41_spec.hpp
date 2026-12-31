// dsv41_spec.hpp — DeepSeek-V4.1-Flash-1214 Exact Descriptor, GGUF Tensor Inventory
// (`deepseek41` 1,043 tensors + `dspark` 78 tensors + `deepseek41v` 298-tensor skip filter),
// Engram Constants, & Rig Tier/KV Budget Calculator.
//
// Ground-truth parameters verified directly from:
//   - deepseek-ai/DeepSeek-V4.1-Flash-1214 (`hf_official/config.json`, `inference/{config.json,model.py,engram.py}`)
//   - ggml-org/llama.cpp (`deepseek41.cpp`, `deepseek4.cpp`, `dspark.cpp`, `llama-model.cpp:3500,3644`)
//   - vllm-project/vllm (`vllm/{attention.py,compressor.py,common/rope.py,amd/dspark.py}`)
//   - unsloth/DeepSeek-V4.1-Flash-1214-GGUF range-parsed headers (`gguf_header_ud_q4_k_xl_s1.json`,
//     `gguf_tensors_ud_q4_k_xl_all.json`, `gguf_header_dspark_q8_0.json`, `gguf_header_mmproj_bf16.json`)
//
// CRITICAL UPSTREAM AUDIT CATCH #10 (RESOLVED in `shared/src/model_spec_v2.hpp:1589-1590`):
//   All four upstream implementations (`hf_official/inference/model.py:392-406`,
//   `transformers/modeling_deepseek_v4.py:239-255`, `llama-model.cpp:3500,3644`, and
//   `vllm/common/rope.py:51` `is_neox_style=False`) use **NORM (consecutive adjacent pairs)**
//   RoPE on BOTH the `deepseek41` target backbone AND the `dspark` (`dflash`) drafter!
//   `shared/src/model_spec_v2.hpp` (`DeepSeekV41FlashSpecT`) is now locked to `RopeKind::kNorm`
//   for both `kRopeKind` and `kDrafterRopeKind`, and `Dsv41SpecT<TP>` asserts this directly.
//
// Strictly standalone C++20 header (zero external deps beyond `shared/src/model_spec_v2.hpp`).
#pragma once

#include <array>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string_view>

#include "common/model_spec.hpp"

namespace gx {
namespace dsv41 {

// ============================================================================
// 1. GGML Quantization Types Used Across DeepSeek-V4.1-Flash GGUFs
// ============================================================================
enum class QuantType : uint32_t {
    kF32    = 0,
    kF16    = 1,
    kQ4_0   = 2,
    kQ4_1   = 3,
    kQ5_0   = 6,
    kQ8_0   = 8,
    kQ2_K   = 10,
    kQ3_K   = 11,
    kQ4_K   = 12,
    kQ5_K   = 13,
    kQ6_K   = 14,
    kIQ2_XXS = 16,
    kIQ2_XS = 17,
    kIQ3_XXS = 18,
    kIQ1_S  = 19,
    kIQ4_NL = 20,
    kIQ3_S  = 21,
    kIQ4_XS = 23,
    kIQ1_M  = 29,
    kBF16   = 30,
    kMXFP4  = 39,  // Native GGML_TYPE_MXFP4 (17 B / 32 weights = 4.25 bpw)
    kMXFP8  = 41,  // Standalone Unsloth Engram MXFP8 (33 B / 32 weights)
};

constexpr size_t quant_block_elems(QuantType qt) {
    switch (qt) {
        case QuantType::kF32:
        case QuantType::kF16:
        case QuantType::kBF16:    return 1;
        case QuantType::kQ4_0:
        case QuantType::kQ4_1:
        case QuantType::kQ5_0:
        case QuantType::kQ8_0:
        case QuantType::kIQ4_NL:
        case QuantType::kMXFP4:
        case QuantType::kMXFP8:   return 32;
        case QuantType::kQ2_K:
        case QuantType::kQ3_K:
        case QuantType::kQ4_K:
        case QuantType::kQ5_K:
        case QuantType::kQ6_K:
        case QuantType::kIQ2_XXS:
        case QuantType::kIQ2_XS:
        case QuantType::kIQ3_XXS:
        case QuantType::kIQ1_S:
        case QuantType::kIQ3_S:
        case QuantType::kIQ4_XS:
        case QuantType::kIQ1_M:   return 256;
    }
    return 1;
}

constexpr size_t quant_block_bytes(QuantType qt) {
    switch (qt) {
        case QuantType::kF32:     return 4;
        case QuantType::kF16:
        case QuantType::kBF16:    return 2;
        case QuantType::kQ4_0:    return 18;
        case QuantType::kQ4_1:    return 20;
        case QuantType::kQ5_0:    return 22;
        case QuantType::kQ8_0:    return 34;
        case QuantType::kQ2_K:    return 84;
        case QuantType::kQ3_K:    return 110;
        case QuantType::kQ4_K:    return 144;
        case QuantType::kQ5_K:    return 176;
        case QuantType::kQ6_K:    return 210;
        case QuantType::kIQ2_XXS: return 66;
        case QuantType::kIQ2_XS:  return 74;
        case QuantType::kIQ3_XXS: return 98;
        case QuantType::kIQ1_S:   return 50;
        case QuantType::kIQ4_NL:  return 18;
        case QuantType::kIQ3_S:   return 110;
        case QuantType::kIQ4_XS:  return 136;
        case QuantType::kIQ1_M:   return 56;
        case QuantType::kMXFP4:   return 17;
        case QuantType::kMXFP8:   return 33;
    }
    return 4;
}

constexpr uint64_t tensor_quant_bytes(uint64_t n_elems, QuantType qt) {
    const uint64_t be = static_cast<uint64_t>(quant_block_elems(qt));
    const uint64_t bb = static_cast<uint64_t>(quant_block_bytes(qt));
    return ((n_elems + be - 1ULL) / be) * bb;
}

// ============================================================================
// 2. Compile-Time Wrapper Over `gx::DeepSeekV41FlashSpecT<TP>`
// ============================================================================
template <int TP = 2>
struct Dsv41SpecT {
    using Base = gx::DeepSeekV41FlashSpecT<TP>;

    // Forward all canonical Base geometry & invariants
    static constexpr int kTP                     = Base::kTP;
    static constexpr int kLayers                 = Base::kLayers;                 // 40
    static constexpr int kEncoderLayers          = Base::kEncoderLayers;          // 20 (L0..19)
    static constexpr int kDecoderLayers          = Base::kDecoderLayers;          // 20 (L20..39)
    static constexpr int kCedPruneLayerId        = Base::kCedPruneLayerId;        // 20
    static constexpr int kGlobalKvOwners         = Base::kGlobalKvLayers;         // 4: [2, 8, 14, 20]
    static constexpr int kIdxOwners              = Base::kIdxCacheSlots;          // 8: [2, 8, 14, 20, 24, 28, 32, 36]
    static constexpr int kSwaLayers              = Base::kSwaLayers;              // 40
    static constexpr int kSwaWindow              = Base::kSwaWindow;              // 128
    static constexpr int kSwaRingCap             = Base::kSwaRingCap;             // 256
    static constexpr int kEngramLayers           = Base::kEngramLayers;           // 2: [1, 14]
    static constexpr int kFirstDenseLayers       = Base::kFirstDenseLayers;       // 0 (ALL 40 MoE!)
    static constexpr int kMoeLayers              = Base::kMoeLayers;              // 40
    static constexpr int kEmbd                   = Base::kEmbd;                   // 5120
    static constexpr int kHc                     = Base::kHc;                     // 4
    static constexpr int kD                      = Base::kD;                      // 20480
    static constexpr int kHcMixDim               = (2 + kHc) * kHc;               // 24
    static constexpr int kSinkhornIters          = Base::kSinkhornIters;          // 20
    static constexpr int kVocab                  = Base::kVocab;                  // 129280
    static constexpr int kMaxCtx                 = Base::kMaxPositionEmbd;        // 1048576

    // Exact Attention / CSA2 / Indexer geometry
    static constexpr int kQHeads                 = Base::kQsaQHeads;              // 64
    static constexpr int kLocQHeads              = Base::kLocQHeads;              // 32 (TP2) / 64 (TP1)
    static constexpr int kKvHeads                = Base::kQsaKvHeads;             // 1 (K == V)
    static constexpr int kHeadDim                = Base::kQsaHeadDim;             // 512
    static constexpr int kNopeDim                = Base::kQkNopeDim;              // 448
    static constexpr int kRopeDim                = Base::kQkRopeDim;              // 64
    static constexpr int kQLoraRank              = Base::kQLoraRank;              // 1280
    static constexpr int kOGroupCount            = Base::kOGroupCount;            // 8
    static constexpr int kLocOGroups             = kOGroupCount / kTP;            // 4 (TP2) / 8 (TP1)
    static constexpr int kHeadsPerOGroup         = kQHeads / kOGroupCount;        // 8
    static constexpr int kOGroupInDim            = kHeadsPerOGroup * kHeadDim;    // 4096
    static constexpr int kOLoraRank              = Base::kOLoraRank;              // 1024
    static constexpr int kOLoraConcatDim         = kOGroupCount * kOLoraRank;     // 8192
    static constexpr int kIdxHeads               = Base::kIdxHeads;               // 32
    static constexpr int kIdxDim                 = Base::kIdxDim;                 // 128
    static constexpr int kIdxTopK                = Base::kIdxTopK;                // 512
    static constexpr int kCandSourceLayer        = Base::kCandSourceLayer;        // 20
    static constexpr int kCandTopKBlocks         = Base::kCandTopKBlocks;         // 2048
    static constexpr int kCandBlockSize          = Base::kCandBlockSize;          // 8
    static constexpr int kCandMaxPositions       = kCandTopKBlocks * kCandBlockSize; // 16384

    // Exact Norms, RoPE, YaRN (Audit Catch #10 RESOLVED: verified NORM adjacent pairs!)
    static constexpr gx::RopeKind kVerifiedRopeKind        = Base::kRopeKind;
    static constexpr gx::RopeKind kVerifiedDrafterRopeKind = Base::kDrafterRopeKind;
    static_assert(Base::kRopeKind == gx::RopeKind::kNorm &&
                  Base::kDrafterRopeKind == gx::RopeKind::kNorm,
                  "Audit Catch #10: DeepSeek-V4.1 target & DSpark must both use RopeKind::kNorm");
    static constexpr float kRmsEps               = Base::kRmsEps;                 // 1e-20f
    static constexpr float kHcEps                = Base::kHcEps;                  // 1e-6f
    static constexpr float kHcPostScale          = Base::kHcMagnitude;            // 2.0f
    static constexpr float kRopeThetaSwa         = Base::kRopeBaseSwa;            // 10000.0f
    static constexpr float kRopeThetaComp        = Base::kRopeBase;               // 160000.0f
    static constexpr float kYarnFactor           = Base::kYarnFactor;             // 16.0f
    static constexpr int   kYarnOrigCtx          = Base::kYarnOrigCtx;            // 65536
    static constexpr float kYarnBetaFast         = Base::kYarnBetaFast;           // 32.0f
    static constexpr float kYarnBetaSlow         = Base::kYarnBetaSlow;           // 1.0f

    // Exact MoE (all 40 layers, native MXFP4, sqrtsoftplus, dual VL bias)
    static constexpr int   kNExperts             = Base::kNExperts;               // 384
    static constexpr int   kLocExp               = Base::kLocExp;                 // 192 (TP2) / 384 (TP1)
    static constexpr int   kTopK                 = Base::kTopK;                   // 6
    static constexpr int   kFfn                  = Base::kFfn;                    // 2304
    static constexpr int   kSharedFfn            = Base::kSharedFfn;              // 2304
    static constexpr float kRoutedScale          = Base::kRoutedScalingFactor;    // 1.5f
    static constexpr float kSwiGluLimit          = Base::kSwiGluLimit;            // 10.0f
    static constexpr int   kImageTokenId         = 129264;                        // <|deepseek_image|>
    static constexpr int   kBosTokenId           = 0;
    static constexpr int   kEosTokenId           = 1;
    static constexpr int   kPadTokenId           = 2;

    // Exact Engram (196.6B across [1, 14], 2/3/4-gram, 24 cols/layer, NO conv1d)
    static constexpr int   kEngramMaxNgram       = Base::kEngramMaxOrder;         // 4
    static constexpr int   kEngramNgramOrders    = kEngramMaxNgram - 1;           // 3 (2, 3, 4-gram)
    static constexpr int   kEngramHeadsPerNgram  = Base::kEngramHashHeads;        // 8
    static constexpr int   kEngramColsPerLayer   = Base::kEngramColsPerLayer;     // 24
    static constexpr int   kEngramTotalCols      = kEngramLayers * kEngramColsPerLayer; // 48
    static constexpr int   kEngramHeadDim        = Base::kEngramHeadDim;          // 256
    static constexpr int   kEngramConcatDim      = kEngramColsPerLayer * kEngramHeadDim; // 6144
    static constexpr int   kEngramKvOutDim       = (kHc + 1) * kEmbd;             // 25600
    static constexpr int   kEngramCompressedVocab = Base::kEngramCompressedVocab; // 99092
    static constexpr int   kEngramPadTokenId     = Base::kEngramPadTokenId;       // 2
    static constexpr float kEngramGateClampMin   = 1e-6f;
    static constexpr int64_t kEngramLayer0Rows   = 384006168LL;
    static constexpr int64_t kEngramLayer1Rows   = 384016682LL;
    static constexpr int64_t kEngramTotalRows    = kEngramLayer0Rows + kEngramLayer1Rows; // 768,022,850

    // Exact Global KV FP4 row sizes (`arXiv:2609.19969` 890 B/tok!)
    //   - Compressed KV (D=512, G=16 E2M1 + UE4M3): 256 B nibbles + 32 B scales = 288 B/row
    //   - Indexer K     (D=128, G=32 E2M1 + UE8M0):  64 B nibbles +  4 B scales =  68 B/row
    //   - Total/row = 356 B; 3 enc owners @ ratio=2 (1.5) + 1 dec owner @ ratio=1 (1.0) = 2.5 rows/tok
    //   - 2.5 * 356 B = 890 B/tok EXACTLY!
    static constexpr int kFp4CompKvRowBytes      = 288;
    static constexpr int kFp4IdxKRowBytes        = 68;
    static constexpr int kFp4TotalRowBytes       = kFp4CompKvRowBytes + kFp4IdxKRowBytes; // 356
    static constexpr int kFp4GlobalKvBytesPerTok = (5 * kFp4TotalRowBytes) / 2;   // 890 B/tok
    static constexpr int kInt8CompKvRowBytes     = 512;
    static constexpr int kInt8IdxKRowBytes       = 128;
    static constexpr int kInt8GlobalKvBytesPerTok = (5 * (kInt8CompKvRowBytes + kInt8IdxKRowBytes)) / 2; // 1600 B/tok

    // Exact GGUF tensor inventory totals
    static constexpr int kBackboneTotalTensors   = 1043;
    static constexpr int kDsparkTotalTensors     = 78;
    static constexpr int kVisionMmprojTensors    = 298;

    static constexpr std::array<int, 4> kKvOwnerLayers   = {2, 8, 14, 20};
    static constexpr std::array<int, 8> kIdxOwnerLayers  = {2, 8, 14, 20, 24, 28, 32, 36};
    static constexpr std::array<int, 2> kEngramLayerIds  = {1, 14};
    static constexpr std::array<int, 3> kDsparkTargetIds = {37, 38, 39};

    // Exact verified `gguf_header_ud_q4_k_xl_s1.json` Engram hash constants
    static constexpr std::array<uint64_t, 8> kOfficialEngramMultipliers = {
        76632096046245ULL,  4839876093313ULL, 35959672319349ULL, 73987337458391ULL,
        67716810739261ULL, 51510806800915ULL, 30921347202721ULL, 82619226485591ULL,
    };

    static constexpr std::array<uint32_t, 48> kOfficialEngramPrimes = {
        // Layer 0 (blk.1): 24 primes (2-gram [0..7], 3-gram [8..15], 4-gram [16..23])
        16000057u, 16000079u, 16000081u, 16000097u, 16000121u, 16000129u, 16000133u, 16000183u,
        16000189u, 16000207u, 16000211u, 16000253u, 16000277u, 16000289u, 16000307u, 16000321u,
        16000339u, 16000381u, 16000393u, 16000399u, 16000403u, 16000409u, 16000447u, 16000463u,
        // Layer 1 (blk.14): 24 primes
        16000477u, 16000487u, 16000499u, 16000507u, 16000511u, 16000573u, 16000609u, 16000627u,
        16000667u, 16000669u, 16000693u, 16000697u, 16000711u, 16000729u, 16000759u, 16000769u,
        16000781u, 16000799u, 16000813u, 16000819u, 16000841u, 16000877u, 16000879u, 16000889u,
    };

    static constexpr std::array<uint32_t, 48> kOfficialEngramOffsets = []() {
        std::array<uint32_t, 48> offs{};
        uint64_t acc = 0;
        for (size_t i = 0; i < 48; ++i) {
            offs[i] = static_cast<uint32_t>(acc);
            acc += kOfficialEngramPrimes[i];
        }
        return offs;
    }();

    static constexpr uint8_t compress_ratio(int L) {
        if (L < 0 || L >= kLayers) return 0;
        return Base::kLayerTable[static_cast<size_t>(L)].compress_ratio;
    }
    static constexpr bool is_pure_swa(int L) { return L == 0 || L == 1; }
    static constexpr bool is_kv_owner(int L) { return Base::is_kv_owner(L); }
    static constexpr bool is_idx_owner(int L) { return Base::is_idx_owner(L); }
    static constexpr bool is_engram_layer(int L) { return L == 1 || L == 14; }
    static constexpr bool is_cand_source(int L) { return L == kCandSourceLayer; }
    static constexpr bool uses_cand_filter(int L) {
        return L > kCandSourceLayer && is_idx_owner(L); // [24, 28, 32, 36]
    }
    static constexpr int kv_owner_of(int L) {
        if (L < 2 || L >= kLayers) return -1;
        const auto d = Base::kLayerTable[static_cast<size_t>(L)];
        return (d.kv_owner_layer < 0) ? L : static_cast<int>(d.kv_owner_layer);
    }
    static constexpr int idx_owner_of(int L) {
        if (L < 2 || L >= kLayers) return -1;
        int own = 2;
        for (int s : kIdxOwnerLayers) {
            if (s <= L) own = s;
        }
        return own;
    }

    static constexpr int expected_block_tensor_count(int L) {
        if (L < 0 || L >= kLayers) return 0;
        int n = 25; // Base block: 9 attn + 6 mHC + 10 MoE
        if (is_engram_layer(L)) n += 2;
        if (is_kv_owner(L)) {
            n += (compress_ratio(L) > 1) ? 7 : 6; // L2,8,14 (+7 incl. comp_gate); L20 (+6 no gate)
        } else if (is_idx_owner(L)) {
            n += 2; // L24,28,32,36: indexer.{attn_q_b, proj}
        }
        return n;
    }

    static constexpr int verify_total_backbone_tensors() {
        int tot = 4; // token_embd, output, output_norm, per_layer_token_embd
        for (int L = 0; L < kLayers; ++L) tot += expected_block_tensor_count(L);
        return tot;
    }

    static_assert(verify_total_backbone_tensors() == kBackboneTotalTensors,
                  "DeepSeek-V4.1 backbone must have exactly 1,043 GGUF tensors");
    static_assert(kOfficialEngramOffsets[24] == static_cast<uint32_t>(kEngramLayer0Rows),
                  "Engram layer-0 offset must equal 384,006,168");
    static_assert(static_cast<int64_t>(kOfficialEngramOffsets[47]) + kOfficialEngramPrimes[47] == kEngramTotalRows,
                  "Engram total rows must equal 768,022,850");
    static_assert(kFp4GlobalKvBytesPerTok == 890, "CSA2 FP4 global KV must be exactly 890 B/tok");
};

using Dsv41_TP1_Spec = Dsv41SpecT<1>;
using Dsv41_TP2_Spec = Dsv41SpecT<2>;

// ============================================================================
// 3. DSpark (`dflash`, 78 tensors) & DeepSeek-V4.1V (`mmproj`, 298 tensors) Descriptors
// ============================================================================
struct DsparkSpec {
    static constexpr const char* kGgufArch       = "dflash";
    static constexpr int   kLayers               = 3;       // blk.0..2 (SWA-128, ratio=0)
    static constexpr int   kEmbd                 = 5120;
    static constexpr int   kHc                   = 4;
    static constexpr int   kQHeads               = 64;
    static constexpr int   kKvHeads              = 1;
    static constexpr int   kHeadDim              = 512;
    static constexpr int   kRopeDim              = 64;
    static constexpr int   kQLoraRank            = 1280;
    static constexpr int   kOGroupCount          = 8;
    static constexpr int   kOLoraRank            = 1024;
    static constexpr int   kSwaWindow            = 128;     // +1 anchor slack in llama.cpp -> 129
    static constexpr int   kNExperts             = 128;     // MXFP4 routed
    static constexpr int   kTopK                 = 3;
    static constexpr int   kSharedExperts        = 1;
    static constexpr int   kFfn                  = 2304;
    static constexpr float kRoutedScale          = 1.5f;
    static constexpr float kSwiGluLimit          = 10.0f;
    static constexpr float kRmsEps               = 1e-20f;
    static constexpr float kHcEps                = 1e-6f;
    static constexpr int   kSinkhornIters        = 20;
    static constexpr bool  kSinglePassMhc        = true;    // No hc_head!
    static constexpr int   kBlockSize            = 5;
    static constexpr int   kNoiseTokenId         = 128799;
    static constexpr int   kMarkovRank           = 256;
    static constexpr int   kConfProjInDim        = kEmbd + kMarkovRank; // 5376
    static constexpr int   kFcInDim              = 3 * kEmbd;           // 15360 (layers 37,38,39)
    static constexpr bool  kSampleFromAnchor     = true;
    static constexpr bool  kHasConfidenceHead    = true;
    static constexpr bool  kBorrowsTargetEmbd    = true;
    static constexpr bool  kBorrowsTargetLmHead  = true;
    static constexpr gx::RopeKind kRopeKind      = gx::RopeKind::kNorm;
    static constexpr std::array<int, 3> kTargetLayers = {37, 38, 39};

    static constexpr int kBaseTensorsPerLayer    = 24;      // Base 25 minus exp_probs_b_vl
    static constexpr int kGlobalTensors          = 6;       // fc, hidden_norm, output_norm, markov_w1, markov_w2, conf_proj
    static constexpr int kTotalTensors           = kLayers * kBaseTensorsPerLayer + kGlobalTensors; // 78

    static_assert(kTotalTensors == 78, "DSpark GGUF must have exactly 78 tensors");
};

struct VisionMmprojSkipDesc {
    static constexpr const char* kGgufArch       = "clip";
    static constexpr const char* kProjectorType  = "deepseek41v";
    static constexpr int   kLayers               = 32;
    static constexpr int   kHiddenSize           = 1024;
    static constexpr int   kInterSize            = 2816;
    static constexpr int   kHeads                = 16;
    static constexpr int   kPatchSize            = 14;
    static constexpr int   kDownsampleRatio      = 3;
    static constexpr int   kMaxImageTokens       = 1024;
    static constexpr int   kImageTokenId         = 129264;
    static constexpr int   kGlobalTensors        = 10;      // mm.{1,2}.{w,b}, v.{post_ln,patch_embd.{w,b},image_newline,token_embd.img_{start,end}}
    static constexpr int   kTensorsPerLayer      = 9;       // v.blk.{0..31}.{attn_{qkv,out}.{w,b}, ffn_{gate,up,down}.w, ln{1,2}.w}
    static constexpr int   kTotalTensors         = kGlobalTensors + kLayers * kTensorsPerLayer; // 298

    static_assert(kTotalTensors == 298, "deepseek41v mmproj must have exactly 298 tensors");
};

// ============================================================================
// 4. Tensor Name Classifiers (Backbone 1,043 / DSpark 78 / Vision Skip 298)
// ============================================================================
enum class TensorRole : uint8_t {
    kUnknown            = 0,
    kGlobalEmbd         = 1,   // token_embd.weight
    kGlobalLmHead       = 2,   // output.weight
    kGlobalOutNorm      = 3,   // output_norm.weight
    kGlobalEngramTable  = 4,   // per_layer_token_embd.weight (100% lazy NVMe io_uring!)
    kAttnBase           = 5,   // attn_norm, sinks, q_a, q_a_norm, q_b, kv, kv_a_norm, out_a, out_b
    kMhcSinglePass      = 6,   // hc_{attn,ffn}_{fn,base,scale}
    kMoeRouter          = 7,   // ffn_norm, ffn_gate_inp, exp_probs_b, exp_probs_b_vl
    kMoeRoutedExps      = 8,   // ffn_{gate,up,down}_exps (native MXFP4, Tier-1..4!)
    kMoeSharedExp       = 9,   // ffn_{gate,up,down}_shexp (pinned VRAM)
    kEngramProj         = 10,  // engram_kv, engram_gate (blk.1, blk.14)
    kCsa2Compressor     = 11,  // attn_compressor_{kv,gate,norm} (blk.2,8,14,20)
    kCsa2IndexerK       = 12,  // indexer.{attn_k, k_norm} (blk.2,8,14,20)
    kCsa2IndexerQ       = 13,  // indexer.{attn_q_b, proj} (blk.2,8,14,20,24,28,32,36)
    kDsparkHead         = 14,  // fc, hidden_norm, markov_w1, markov_w2, conf_proj
    kVisionSkip         = 15,  // v.*, mm.*, vision_tower.*, aligner.* (skipped in text bring-up)
};

enum class ResidencyTier : uint8_t {
    kPinnedVram  = 0,  // Always-on 8.53 GiB base (~4.4 GiB/card on TP=2)
    kTieredMoe   = 1,  // Ostinato Dual XTX -> 4070 Ti -> DDR5 -> T710 Tier-4 NVMe
    kLazyNvme    = 2,  // 100% T710 io_uring lazy lookup (0 B VRAM, 0 B pinned DDR5)
    kSkip        = 3,  // Ignored at load time (vision mmproj / optional drafter)
};

struct TensorClassification {
    TensorRole    role  = TensorRole::kUnknown;
    ResidencyTier tier  = ResidencyTier::kSkip;
    int           layer = -1;
    bool          valid = false;
};

namespace detail_parse {

constexpr bool starts_with(std::string_view s, std::string_view p) {
    return s.size() >= p.size() && s.substr(0, p.size()) == p;
}

constexpr bool parse_blk_prefix(std::string_view name, int& out_layer, std::string_view& out_suffix) {
    if (!starts_with(name, "blk.")) return false;
    size_t pos = 4;
    if (pos >= name.size() || name[pos] < '0' || name[pos] > '9') return false;
    int L = 0;
    while (pos < name.size() && name[pos] >= '0' && name[pos] <= '9') {
        L = L * 10 + (name[pos] - '0');
        ++pos;
    }
    if (pos >= name.size() || name[pos] != '.') return false;
    out_layer  = L;
    out_suffix = name.substr(pos + 1);
    return true;
}

}  // namespace detail_parse

constexpr bool is_vision_tensor_to_skip(std::string_view name) {
    return detail_parse::starts_with(name, "v.") ||
           detail_parse::starts_with(name, "mm.") ||
           detail_parse::starts_with(name, "vision.") ||
           detail_parse::starts_with(name, "vision_tower.") ||
           detail_parse::starts_with(name, "aligner.") ||
           name == "image_start" || name == "image_end" || name == "image_newline";
}

constexpr TensorClassification classify_dsv41_tensor(std::string_view name) {
    if (is_vision_tensor_to_skip(name)) {
        return {TensorRole::kVisionSkip, ResidencyTier::kSkip, -1, true};
    }
    if (name == "token_embd.weight") {
        return {TensorRole::kGlobalEmbd, ResidencyTier::kPinnedVram, -1, true};
    }
    if (name == "output.weight") {
        return {TensorRole::kGlobalLmHead, ResidencyTier::kPinnedVram, -1, true};
    }
    if (name == "output_norm.weight") {
        return {TensorRole::kGlobalOutNorm, ResidencyTier::kPinnedVram, -1, true};
    }
    if (name == "per_layer_token_embd.weight") {
        return {TensorRole::kGlobalEngramTable, ResidencyTier::kLazyNvme, -1, true};
    }

    int L = -1;
    std::string_view suf{};
    if (!detail_parse::parse_blk_prefix(name, L, suf) || L < 0 || L >= Dsv41_TP2_Spec::kLayers) {
        return {};
    }

    // Base Attention (9 tensors on all 40 layers)
    if (suf == "attn_norm.weight" || suf == "attn_sinks.weight" ||
        suf == "attn_q_a.weight"  || suf == "attn_q_a_norm.weight" ||
        suf == "attn_q_b.weight"  || suf == "attn_kv.weight" ||
        suf == "attn_kv_a_norm.weight" ||
        suf == "attn_output_a.weight" || suf == "attn_output_b.weight") {
        return {TensorRole::kAttnBase, ResidencyTier::kPinnedVram, L, true};
    }

    // Single-Pass mHC (6 tensors on all 40 layers)
    if (suf == "hc_attn_fn.weight" || suf == "hc_attn_base.weight" || suf == "hc_attn_scale.weight" ||
        suf == "hc_ffn_fn.weight"  || suf == "hc_ffn_base.weight"  || suf == "hc_ffn_scale.weight") {
        return {TensorRole::kMhcSinglePass, ResidencyTier::kPinnedVram, L, true};
    }

    // MoE Router & Norm (4 tensors on all 40 layers)
    if (suf == "ffn_norm.weight" || suf == "ffn_gate_inp.weight" ||
        suf == "exp_probs_b.bias" || suf == "exp_probs_b_vl.bias") {
        return {TensorRole::kMoeRouter, ResidencyTier::kPinnedVram, L, true};
    }

    // MoE Routed Experts (3 MXFP4 tensors on all 40 layers -> Tiered Ostinato + T710 Tier-4)
    if (suf == "ffn_gate_exps.weight" || suf == "ffn_up_exps.weight" || suf == "ffn_down_exps.weight") {
        return {TensorRole::kMoeRoutedExps, ResidencyTier::kTieredMoe, L, true};
    }

    // MoE Shared Expert (3 Q8_0 tensors on all 40 layers -> Pinned VRAM)
    if (suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight" || suf == "ffn_down_shexp.weight") {
        return {TensorRole::kMoeSharedExp, ResidencyTier::kPinnedVram, L, true};
    }

    // Engram projections (blk.1, blk.14 only)
    if (suf == "engram_kv.weight" || suf == "engram_gate.weight") {
        const bool ok = Dsv41_TP2_Spec::is_engram_layer(L);
        return {TensorRole::kEngramProj, ResidencyTier::kPinnedVram, L, ok};
    }

    // CSA2 Compressor (blk.2, 8, 14, 20; gate on blk.2, 8, 14 ONLY!)
    if (suf == "attn_compressor_kv.weight" || suf == "attn_compressor_norm.weight") {
        const bool ok = Dsv41_TP2_Spec::is_kv_owner(L);
        return {TensorRole::kCsa2Compressor, ResidencyTier::kPinnedVram, L, ok};
    }
    if (suf == "attn_compressor_gate.weight") {
        const bool ok = Dsv41_TP2_Spec::is_kv_owner(L) && Dsv41_TP2_Spec::compress_ratio(L) > 1;
        return {TensorRole::kCsa2Compressor, ResidencyTier::kPinnedVram, L, ok};
    }

    // Indexer K (blk.2, 8, 14, 20 only)
    if (suf == "indexer.attn_k.weight" || suf == "indexer.k_norm.weight") {
        const bool ok = Dsv41_TP2_Spec::is_kv_owner(L);
        return {TensorRole::kCsa2IndexerK, ResidencyTier::kPinnedVram, L, ok};
    }

    // Indexer Q & weights proj (blk.2, 8, 14, 20, 24, 28, 32, 36)
    if (suf == "indexer.attn_q_b.weight" || suf == "indexer.proj.weight") {
        const bool ok = Dsv41_TP2_Spec::is_idx_owner(L);
        return {TensorRole::kCsa2IndexerQ, ResidencyTier::kPinnedVram, L, ok};
    }

    return {};
}

constexpr TensorClassification classify_dspark_tensor(std::string_view name) {
    if (name == "fc.weight" || name == "hidden_norm.weight" || name == "output_norm.weight" ||
        name == "markov_w1.weight" || name == "markov_w2.weight" || name == "markov_w2.bias" ||
        name == "conf_proj.weight" || name == "conf_proj.bias") {
        return {TensorRole::kDsparkHead, ResidencyTier::kPinnedVram, -1, true};
    }
    int L = -1;
    std::string_view suf{};
    if (!detail_parse::parse_blk_prefix(name, L, suf) || L < 0 || L >= DsparkSpec::kLayers) {
        return {};
    }
    if (suf == "exp_probs_b_vl.bias") {
        return {}; // DSpark drafts text only: no VL bias!
    }
    if (suf == "attn_norm.weight" || suf == "attn_sinks.weight" ||
        suf == "attn_q_a.weight"  || suf == "attn_q_a_norm.weight" ||
        suf == "attn_q_b.weight"  || suf == "attn_kv.weight" ||
        suf == "attn_kv_a_norm.weight" ||
        suf == "attn_output_a.weight" || suf == "attn_output_b.weight") {
        return {TensorRole::kAttnBase, ResidencyTier::kPinnedVram, L, true};
    }
    if (suf == "hc_attn_fn.weight" || suf == "hc_attn_base.weight" || suf == "hc_attn_scale.weight" ||
        suf == "hc_ffn_fn.weight"  || suf == "hc_ffn_base.weight"  || suf == "hc_ffn_scale.weight") {
        return {TensorRole::kMhcSinglePass, ResidencyTier::kPinnedVram, L, true};
    }
    if (suf == "ffn_norm.weight" || suf == "ffn_gate_inp.weight" || suf == "exp_probs_b.bias") {
        return {TensorRole::kMoeRouter, ResidencyTier::kPinnedVram, L, true};
    }
    if (suf == "ffn_gate_exps.weight" || suf == "ffn_up_exps.weight" || suf == "ffn_down_exps.weight") {
        return {TensorRole::kMoeRoutedExps, ResidencyTier::kTieredMoe, L, true};
    }
    if (suf == "ffn_gate_shexp.weight" || suf == "ffn_up_shexp.weight" || suf == "ffn_down_shexp.weight") {
        return {TensorRole::kMoeSharedExp, ResidencyTier::kPinnedVram, L, true};
    }
    return {};
}

// ============================================================================
// 5. Exact Rig Fitment, Storage & KV Budget Calculator
// ============================================================================
struct Dsv41MemoryBudget {
    uint64_t pinned_base_bytes      = 0;
    uint64_t routed_moe_bytes       = 0;
    uint64_t backbone_total_bytes   = 0;
    uint64_t engram_disk_bytes      = 0;
    uint64_t engram_per_tok_bytes   = 0;
    uint64_t swa_ring_bytes         = 0;  // 10.0 MiB fixed FP16 (0 B persisted to SSD!)
    uint64_t global_kv_bytes        = 0;  // 890 B/tok FP4 or 1600 B/tok INT8
    uint64_t tier4_nvme_moe_bytes   = 0;
    double   t4_frac                = 0.0;
    bool     nv_w4_auto_on          = false;
};

constexpr Dsv41MemoryBudget compute_dsv41_budget(
    QuantType routed_exp_qt,
    QuantType engram_qt,
    int       ctx_len,
    bool      fp4_global_kv     = true,
    uint64_t  dual_xtx_budget   = 44ULL * 1024ULL * 1024ULL * 1024ULL,
    uint64_t  cuda_sidecar_b    = 11ULL * 1024ULL * 1024ULL * 1024ULL,
    uint64_t  ddr5_tier3_b      = 54ULL * 1024ULL * 1024ULL * 1024ULL)
{
    Dsv41MemoryBudget b{};
    // Pinned always-on non-routed backbone in UD-Q4_K_XL (Q8_0 linear + F32 norms/router/mHC):
    //   embed/lm_head (2 * 129280 * 5120 Q8_0) = 1.31 GiB
    //   40L attn/norms (5.03) + shared_exps (1.40) + engram_proj (0.31) + router (0.29) + mHC (0.15) + idx (0.04)
    const uint64_t embd_head = 2ULL * tensor_quant_bytes(129280ULL * 5120ULL, QuantType::kQ8_0) + 5120ULL * 4ULL;
    const uint64_t attn_base_per_l =
        tensor_quant_bytes(5120ULL * 1280ULL, QuantType::kQ8_0) +
        tensor_quant_bytes(1280ULL * 32768ULL, QuantType::kQ8_0) +
        tensor_quant_bytes(5120ULL * 512ULL, QuantType::kQ8_0) +
        tensor_quant_bytes(4096ULL * 8192ULL, QuantType::kQ8_0) +
        tensor_quant_bytes(8192ULL * 5120ULL, QuantType::kQ8_0) +
        (5120ULL + 64ULL + 1280ULL + 512ULL) * 4ULL;
    const uint64_t shexp_per_l = 3ULL * tensor_quant_bytes(5120ULL * 2304ULL, QuantType::kQ8_0);
    const uint64_t mhc_per_l   = 2ULL * (20480ULL * 24ULL + 24ULL + 3ULL) * 4ULL;
    const uint64_t rtr_per_l   = (5120ULL + 5120ULL * 384ULL + 2ULL * 384ULL) * 4ULL;
    const uint64_t engram_proj = 2ULL * (tensor_quant_bytes(6144ULL * 25600ULL, QuantType::kQ8_0) + 5120ULL * 4ULL * 4ULL);
    const uint64_t comp_idx =
        4ULL * (tensor_quant_bytes(5120ULL * 512ULL, QuantType::kQ8_0) + 512ULL * 4ULL +
                tensor_quant_bytes(512ULL * 128ULL, QuantType::kQ8_0) + 128ULL * 4ULL) +
        3ULL * tensor_quant_bytes(5120ULL * 512ULL, QuantType::kQ8_0) +
        8ULL * (tensor_quant_bytes(1280ULL * 4096ULL, QuantType::kQ8_0) +
                tensor_quant_bytes(5120ULL * 32ULL, QuantType::kQ8_0));

    b.pinned_base_bytes = embd_head + 40ULL * (attn_base_per_l + shexp_per_l + mhc_per_l + rtr_per_l) +
                          engram_proj + comp_idx;

    const uint64_t one_exp_bytes = 3ULL * tensor_quant_bytes(5120ULL * 2304ULL, routed_exp_qt);
    b.routed_moe_bytes           = 40ULL * 384ULL * one_exp_bytes;
    b.backbone_total_bytes       = b.pinned_base_bytes + b.routed_moe_bytes;

    const uint64_t engram_row_bytes = tensor_quant_bytes(256ULL, engram_qt);
    b.engram_disk_bytes             = static_cast<uint64_t>(Dsv41_TP2_Spec::kEngramTotalRows) * engram_row_bytes;
    b.engram_per_tok_bytes          = static_cast<uint64_t>(Dsv41_TP2_Spec::kEngramTotalCols) * engram_row_bytes;

    // 40 layers x 256 ring slots x 512 dim x 2 B FP16 = 10,485,760 B = 10.0 MiB exact!
    b.swa_ring_bytes = 40ULL * 256ULL * 512ULL * 2ULL;
    const uint64_t kv_bpt = fp4_global_kv
        ? static_cast<uint64_t>(Dsv41_TP2_Spec::kFp4GlobalKvBytesPerTok)
        : static_cast<uint64_t>(Dsv41_TP2_Spec::kInt8GlobalKvBytesPerTok);
    b.global_kv_bytes = static_cast<uint64_t>(ctx_len > 0 ? ctx_len : 0) * kv_bpt;

    const uint64_t xtx_exp_cap = (dual_xtx_budget > b.pinned_base_bytes)
        ? (dual_xtx_budget - b.pinned_base_bytes) : 0ULL;
    const uint64_t fast_exp_cap = xtx_exp_cap + cuda_sidecar_b + ddr5_tier3_b;
    b.tier4_nvme_moe_bytes = (b.routed_moe_bytes > fast_exp_cap) ? (b.routed_moe_bytes - fast_exp_cap) : 0ULL;
    b.t4_frac = (b.routed_moe_bytes > 0)
        ? static_cast<double>(b.tier4_nvme_moe_bytes) / static_cast<double>(b.routed_moe_bytes)
        : 0.0;
    b.nv_w4_auto_on = (b.t4_frac >= 0.30);
    return b;
}

// ============================================================================
// 6. Runtime Configuration & Dynamic-Vocab Compatibility Validation
// ============================================================================
struct Dsv41RuntimeConfig {
    int  tp                  = 2;
    int  n_vocab             = Dsv41_TP2_Spec::kVocab;
    int  max_ctx             = Dsv41_TP2_Spec::kMaxCtx;
    bool fp4_global_kv       = true;
    bool ced_prune_enabled   = true;
    bool dspark_enabled      = true;
    int  dspark_n_vocab      = Dsv41_TP2_Spec::kVocab;
    bool engram_lazy_iouring = true;

    constexpr gx::RuntimeVocabLayout vocab_layout() const {
        return gx::RuntimeVocabLayout{n_vocab, tp};
    }
};

struct Dsv41CompatReport {
    bool        ok               = false;
    bool        dspark_usable    = false;
    int         rank0_vocab_rows = 0;
    int         rank1_vocab_rows = 0;
    const char* diagnostic       = "ok";
};

constexpr Dsv41CompatReport validate_dsv41_runtime_config(
    const Dsv41RuntimeConfig& cfg,
    int embd_rows,
    int lm_head_rows)
{
    Dsv41CompatReport r{};
    if (cfg.tp != 1 && cfg.tp != 2) {
        r.diagnostic = "unsupported tp (must be 1 or 2)";
        return r;
    }
    if (embd_rows <= 0 || embd_rows != lm_head_rows || embd_rows != cfg.n_vocab) {
        r.diagnostic = "vocab row mismatch between GGUF metadata, token_embd, and output";
        return r;
    }
    const auto vl = cfg.vocab_layout();
    if (!vl.valid()) {
        r.diagnostic = "invalid RuntimeVocabLayout";
        return r;
    }
    r.rank0_vocab_rows = vl.row_count(0);
    r.rank1_vocab_rows = (cfg.tp == 2) ? vl.row_count(1) : 0;
    if (r.rank0_vocab_rows + r.rank1_vocab_rows != cfg.n_vocab) {
        r.diagnostic = "TP vocab split conservation failed";
        return r;
    }
    r.dspark_usable = cfg.dspark_enabled && (cfg.dspark_n_vocab == cfg.n_vocab);
    r.ok            = true;
    r.diagnostic    = r.dspark_usable ? "ok (dspark active)" : "ok (spec=0 fallback)";
    return r;
}

}  // namespace dsv41
}  // namespace gx
