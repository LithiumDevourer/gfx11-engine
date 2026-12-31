// src/common/model_spec.hpp — Compile-time multi-family ModelSpec v2 contract for gfx11-engine v0.6.0+.
//
// Rebased onto v0.5.5 (HEAD e5a6ece). Preserves 100% verbatim backward compatibility with all 4
// Qwen4 specs (`QfnSpecT<1|2>` / `QfnSpec` / `Qfn_TP2_Spec` / `Qfn_TP1_Spec`,
// `Qwen4_35B_SpecT<1|2>` / `Qwen4_35B_TP1_Spec` / `Qwen4_35B_TP2_Spec` / `Qwen4_35B_Spec`,
// `kExOvfBase`, bit-identical ISA, `SPILL_SUM <= 82`, `sizeof(gx::tp2::Args) == 1120`) while locking
// verified compile-time specs (ZERO placeholders) for ALL FIVE upcoming gfx11-engine model families:
//   1. QfnSpecT<TP> / Qwen4_35B_SpecT<TP> — Qwen3.8-Flash-Next (48L, TP=1/2) & Qwen4-35B-A3B (40L, TP=1/2) [baseline]
//   2. MuseGlimmer15SpecT<TP>         — Meta Muse-Glimmer-1.5-30B (52L dense, 39 SWA-2048 NORM RoPE + 13 Global NoPE, DFlash-2 NEOX)
//   3. NemoChonk95BSpecT<TP>          — Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview (40L: 32 GDP r=3 + 8 NoPE DSA MQA, WideResidual3, 28 LatentMoE MXFP4 relu2-clamp + 4 dense + 8 FFN-less, DFly2 + blk.40 MTP)
//   4. Hy41FlashSpecT<TP>             — Tencent Hy4.1-Flash (42L: 12 Sparse MLA 32H + 30 SWA-512 MLA 64H, iHC, LatentMoE 512/16+1, Engram [1,11,21,31] no-conv, kpool=4, DFly2.1)
//   5. Glm53FlashSpecT<TP>            — Z.ai GLM-5.3-Flash (45L + 1 MTP: 34 KDA 64H x 128 + 11 NoPE MLA/DSA D=256 kpool=4, Sinkhorn-20 mHC, 3 dense + 42 MoE 288/8+1, DFly2-B6)
//   6. DeepSeekV41FlashSpecT<TP>      — DeepSeek-V4.1-Flash-1214 (40L CED prune@L20: L0..1 SWA-128, 4 KV owners [2,8,14,20], 8 idx owners, Single-Pass mHC, 40 MoE 384/6+1 MXFP4 sqrtsoftplus, Engram [1,14] 4-gram no-conv, DSpark)
//
// Zero runtime dispatch overhead: every kernel branches exclusively on `if constexpr (Spec::...)`.
// Select at compile time via `-DGX_MODEL_SPEC=<SpecType> -DGX_MODEL_TP=<1|2>`.
#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <type_traits>
#include <vector>

#if defined(__linux__) || defined(__unix__)
#include <unistd.h>
#if !defined(__HIP_DEVICE_COMPILE__)
#include <pthread.h>
#include <sched.h>
#endif
#endif
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#endif

namespace gx {

// ============================================================================
// Orthogonal Multi-Family Architecture Taxonomies (v0.3.5 + C13-C18)
// ============================================================================
enum class ModelFamily : int {
    kQwen4            = 0,
    kHy41Flash        = 1,
    kGlm53Flash       = 2,
    kDeepSeekV41Flash = 3,
    kMuseGlimmer15    = 4,
    kNemoChonk95B     = 5,
};

enum class AttnPatternKind : int {
    kGdnQsa3to1            = 0,  // Qwen4: 3x GDN + 1x QSA repeating (L % 4 == 3)
    kMlaSparse2ThenSwa3to1 = 1,  // Hy4.1-Flash: 2x Sparse MLA (32H) upfront + 10x [3x SWA-512 (64H) + 1x Sparse (32H)]
    kSwaGlobal3to1         = 2,  // Muse-Glimmer-1.5: 13x [3x SWA-2048 NORM RoPE + 1x Global NoPE] (L % 4 == 3)
    kKdaMla3to1            = 3,  // GLM-5.3-Flash: 34x KDA (64H x 128) + 11x NoPE MLA/DSA (L = 3,7..43)
    kCedCsa2Swa            = 4,  // DeepSeek-V4.1-Flash: L0..1 SWA-128, L2..19 enc ratio=2, L20..39 dec ratio=1, prune@20
    kGdpDsaMqa             = 5,  // NemoChonk-95B: 32x GDP (r=3) + 8x NoPE DSA MQA ({3,7,12,17,22,27,32,36})
};

enum class ResidualKind : int {
    kStandard       = 0,  // Classic 1-stream residual x + F(x) (Muse-Glimmer-1.5 w/ post-norm eps=1e-8)
    kQwen4LowRankHC = 1,  // Qwen4 4-stream low-rank gated HC (hc_down/hc_up/hc_inject, kLR)
    kIdentityIHC    = 2,  // Hy4.1-Flash 4-stream iHC (H_res = I, +hc_eps, learned hc_head collapse)
    kManifoldMHC    = 3,  // GLM-5.3-Flash 4-stream mHC (Sinkhorn-20 Birkhoff H_res, mean collapse)
    kSinglePassMHC  = 4,  // DeepSeek-V4.1-Flash 1-sublayer lagged Single-Pass mHC (no hc_head)
    kWideResidual3  = 5,  // NemoChonk-95B 3-stream static wide residual (read/write/mix + moe_read + head_read)
};

enum class AttnKind : int {
    kGdn         = 0,  // Qwen4 Gated DeltaNet linear recurrence
    kQsa         = 1,  // Qwen4 Sparse Attention (GQA + block-4 ReLU indexer)
    kMlaSwa      = 2,  // Hy4.1-Flash MLA with bounded Sliding Window (64H SWA-512, theta=1e4)
    kMlaSparse   = 3,  // Hy4.1-Flash (32H, theta=1e7) / GLM-5.3 (64H NoPE) MLA with kpool=4 DSA indexer
    kKda         = 4,  // GLM-5.3-Flash Kimi Delta Attention linear recurrence (64H x 128, gate_lower=-5.0)
    kCsa2Full    = 5,  // DeepSeek-V4.1 CSA2 Full (owns global KV + runs indexer: L=2,8,14,20)
    kCsa2Reindex = 6,  // DeepSeek-V4.1 CSA2 Reindex (shares KV, runs own indexer: L=24,28,32,36)
    kCsa2Reuse   = 7,  // DeepSeek-V4.1 CSA2 Reuse (shares both global KV and top-k indices)
    kSwaGqa      = 8,  // Pure bounded SWA Attention (Muse-Glimmer-1.5 SWA-2048, DS-V4.1 L0/L1 SWA-128)
    kGlobalGqa   = 9,  // Dense full-context GQA Attention without sparse indexer (Muse-Glimmer-1.5 Global NoPE)
    kGdp         = 10, // NemoChonk-95B 3-Householder Gated Delta Product (24H, dk=128, dv=64, r=3, conv=4)
    kNoPeDsaMqa  = 11, // NemoChonk-95B NoPE MQA (16Q/1KV D=256) + 4x128 top-2048 DSA indexer
};

enum class KvLayoutKind : int {
    kSplitGqa       = 0,  // Separate K & V tensors per kv_head (Qwen4 QSA, Muse-Glimmer-1.5, NemoChonk MQA)
    kMlaLatent      = 1,  // Unified compressed latent c_kv[kv_lora_rank] + optional k_pe[qk_rope_dim]
    kCsa2Compressed = 2,  // DeepSeek-V4.1 native FP4 CSA2 compressed global KV (K == V, 890 B/tok total)
};

enum class FfnKind : int {
    kDenseSwiGlu         = 0,  // Dense SwiGLU FFN (Muse-Glimmer-1.5, Hy4.1 L0, GLM-5.3 L0..2)
    kStandardMoE         = 1,  // Routed SwiGLU experts in kEmbd space + shared expert (Qwen4, GLM-5.3, DS-V4.1)
    kLatentMoE           = 2,  // Hy4.1-Flash: SwiGLU LatentMoE (down 3072->1536 -> MoE -> up + shared)
    kNone                = 3,  // FFN-less block (8 GDP-only blocks in NemoChonk-95B: {2,6,11,16,21,26,31,35})
    kDenseRelu2Clamp     = 4,  // NemoChonk-95B dense FFN: non-gated relu(16*tanh(x/16))^2 (up + down only)
    kLatentMoERelu2Clamp = 5,  // NemoChonk-95B LatentMoE: non-gated relu(16*tanh(x/16))^2 + shortcut_moe_pos1
};

enum class MemoryAugKind : int {
    kNone     = 0,
    kQwen4Ple = 1,  // Qwen4 single-layer per-layer token embedding (shard 2)
    kEngram   = 2,  // Multi-layer deterministic n-gram hash table (Hy4.1 63.5B, DS-V4.1 196.6B)
};

enum class EngramKind : int {
    kNone                   = 0,
    kHy41NoConv             = 1,  // Hy4.1-Flash: 2/3-gram (16 cols, head_dim=96, eps=FLT_EPSILON, seed_stride=10007, no conv1d)
    kDeepSeek41Ngram4NoConv = 2,  // DeepSeek-V4.1: 2/3/4-gram (24 cols, head_dim=256, compressed vocab 99092, no conv1d)
};

enum class DrafterKind : int {
    kNone    = 0,
    kMtp     = 1,  // Built-in single-layer NextN MTP (NemoChonk blk.40, GLM-5.3 blk.45, Qwen4)
    kDFlash2 = 2,  // DFlash-2 (Qwen4 & Muse-Glimmer-1.5 5L NEOX RoPE + conv + selector)
    kDFly21  = 3,  // Hy4.1-Flash 5L dense KV+IndexCache sharing drafter (~0.85B, hy_v4_next_dfly v2)
    kDFly2   = 4,  // DFly2 (NemoChonk 4L dense MQA, GLM-5.3 3L MoE B6, Hy4/DS-V4.1 AngelSlim B6)
    kDSpark  = 5,  // DeepSeek-V4.1-Flash 3L SWA-128 MXFP4 MoE + Markov rank-256 + conf head
};

enum class IndexRole : uint8_t {
    kNone            = 0,  // No global sparse indexer (GDN, KDA, GDP, pure SWA, dense Global GQA)
    kFullOwner       = 1,  // Runs indexer, writes IndexCacheSlot[idx_cache_slot]
    kSharedConsumer  = 2,  // Skips indexer, reads IndexCacheSlot[idx_cache_slot]
    kDrafterConsumer = 3,  // Drafter reusing target backbone's IndexCacheSlot
};

enum class RouterActKind : int {
    kSoftmaxTopK          = 0,  // Softmax over router logits -> top-k (Qwen4)
    kSigmoidBiasTopK      = 1,  // Sigmoid + bias -> top-k, normalized * routed_scale (NemoChonk, Hy4.1, GLM-5.3)
    kSqrtSoftplusBiasTopK = 2,  // DeepSeek-V4.1-Flash: sqrt(softplus(x)) + bias -> top-k, routed_scale=1.5
};

enum class VisionKind : int {
    kNone              = 0,
    kQwen4Vit          = 1,  // Qwen4 ViT (27L, 1152, 16H, patch=16, merge=2, pos_grid=48)
    kMuseGlimmerVitG14 = 2,  // Meta Perception Encoder ViT-G/14 (50L, 1536, 16H, patch=14, merge=2, pt=2)
    kNemoChonkPixtral  = 3,  // Pixtral ViT (30L, 2048, 16H, patch=14, merge=2, max_image=1540)
    kHy41Siglip2       = 4,  // Hy4.1 SigLIP2 ViT (27L, 1152, patch=16, rmsnorm_mlp_adapter)
    kGlm5V             = 5,  // GLM-5V ViT (24L, 1024, 16H, patch=14, merge=2, pt=2)
    kDeepSeek41V       = 6,  // DeepSeek-V4.1V ViT (32L, 1024, 16H, patch=14, downsample=3)
};

enum class RopeKind : int {
    kNeox = 0,  // Split-half rotate_half RoPE (Qwen4, Muse-Glimmer DFlash-2 drafter)
    kNorm = 1,  // Consecutive-pair interleaved NORM RoPE (Muse-Glimmer-1.5 target SWA, Hy4.1 text, DS-V4.1 target & DSpark)
    kNoPe = 2,  // No positional embedding (NemoChonk MQA, GLM-5.3 MLA, Muse-Glimmer Global)
};

// Static per-layer metadata (stored in constexpr std::array<LayerDesc, kLayers>)
struct LayerDesc {
    AttnKind  attn           = AttnKind::kQsa;
    FfnKind   ffn            = FfnKind::kStandardMoE;
    IndexRole index_role     = IndexRole::kNone;
    int8_t    global_kv_slot = -1;  // Dense index into CardPager / global KV [0..kGlobalKvLayers-1], or -1
    int8_t    swa_kv_slot    = -1;  // Dense index into bounded SWA ring [0..kSwaLayers-1], or -1
    int8_t    recurrent_slot = -1;  // Dense index into GDN/KDA/GDP state [0..kRecurrentLayers-1], or -1
    int8_t    engram_slot    = -1;  // Dense index into Engram layers [0..kEngramLayers-1], or -1
    int8_t    moe_slot       = -1;  // Dense index into MoE layers [0..kMoeLayers-1], or -1
    int8_t    idx_cache_slot = -1;  // IndexCache slot written (Owner) or read (Consumer), or -1
    int8_t    kv_owner_layer = -1;  // Upstream layer owning shared KV (CSA2 Reindex/Reuse), -1 = self
    bool      is_encoder     = false;
    bool      has_rope       = true;
    uint8_t   compress_ratio = 0;   // 0 = uncompressed / SWA, 1 = CSA2 1x decoder, 2 = CSA2 2x encoder
};

// Runtime-driven vocabulary sharding helper (mandatory for drop-in community fine-tunes
// that resize embed_tokens / lm_head rows, e.g. +32 extra special tokens or odd vocab counts).
struct RuntimeVocabLayout {
    int n_vocab = 0;  // Actual vocab row count read from GGUF metadata / output.weight
    int tp      = 1;  // Active tensor-parallel world size (1 or 2)

    constexpr bool valid() const { return n_vocab > 0 && (tp == 1 || tp == 2); }
    constexpr int row_begin(int rank) const {
        if (tp <= 1 || rank <= 0) return 0;
        return (n_vocab + 1) / 2;
    }
    constexpr int row_count(int rank) const {
        if (tp <= 1) return n_vocab;
        const int r0 = (n_vocab + 1) / 2;
        return (rank == 0) ? r0 : (n_vocab - r0);
    }
    constexpr int max_local_rows() const {
        return (tp <= 1) ? n_vocab : ((n_vocab + 1) / 2);
    }
};

// Compile-time validation helpers shared by all Specs
namespace detail {

template <size_t N>
constexpr int count_global_kv(const std::array<LayerDesc, N>& t) {
    int mx = -1;
    for (size_t i = 0; i < N; ++i)
        if (t[i].global_kv_slot > mx) mx = t[i].global_kv_slot;
    return mx + 1;
}

template <size_t N>
constexpr int count_global_kv_owners(const std::array<LayerDesc, N>& t) {
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (t[i].global_kv_slot >= 0 && t[i].kv_owner_layer < 0) ++n;
    return n;
}

template <size_t N>
constexpr int count_idx_owners(const std::array<LayerDesc, N>& t) {
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (t[i].index_role == IndexRole::kFullOwner) ++n;
    return n;
}

template <size_t N>
constexpr int count_swa(const std::array<LayerDesc, N>& t) {
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (t[i].swa_kv_slot >= 0) ++n;
    return n;
}

template <size_t N>
constexpr int count_recurrent(const std::array<LayerDesc, N>& t) {
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (t[i].recurrent_slot >= 0) ++n;
    return n;
}

template <size_t N>
constexpr int count_engram(const std::array<LayerDesc, N>& t) {
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (t[i].engram_slot >= 0) ++n;
    return n;
}

template <size_t N>
constexpr int count_moe(const std::array<LayerDesc, N>& t) {
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (t[i].moe_slot >= 0) ++n;
    return n;
}

template <size_t N>
constexpr int count_ffn_kind(const std::array<LayerDesc, N>& t, FfnKind k) {
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (t[i].ffn == k) ++n;
    return n;
}

template <size_t N>
constexpr int count_attn_kind(const std::array<LayerDesc, N>& t, AttnKind k) {
    int n = 0;
    for (size_t i = 0; i < N; ++i)
        if (t[i].attn == k) ++n;
    return n;
}

template <size_t N>
constexpr bool validate_index_cache_deps(const std::array<LayerDesc, N>& t) {
    bool owner_seen[64] = {};
    for (size_t i = 0; i < N; ++i) {
        const LayerDesc& d = t[i];
        if (d.index_role == IndexRole::kFullOwner) {
            if (d.idx_cache_slot < 0 || d.idx_cache_slot >= 64) return false;
            owner_seen[d.idx_cache_slot] = true;
        } else if (d.index_role == IndexRole::kSharedConsumer) {
            if (d.idx_cache_slot < 0 || d.idx_cache_slot >= 64) return false;
            if (!owner_seen[d.idx_cache_slot]) return false;
        }
    }
    return true;
}

template <size_t N>
constexpr bool validate_kv_owner_deps(const std::array<LayerDesc, N>& t) {
    for (size_t i = 0; i < N; ++i) {
        const LayerDesc& d = t[i];
        if (d.kv_owner_layer >= 0) {
            if (d.kv_owner_layer >= (int)i) return false;
            const LayerDesc& own = t[(size_t)d.kv_owner_layer];
            if (own.kv_owner_layer >= 0) return false;
            if (own.global_kv_slot < 0 || own.global_kv_slot != d.global_kv_slot) return false;
            if (own.compress_ratio != d.compress_ratio) return false;
        }
    }
    return true;
}

constexpr int next_pow2_ge(int v) {
    int p = 1;
    while (p < v) p <<= 1;
    return p;
}

}  // namespace detail

// ============================================================================
// 1. Qwen3.8-Flash-Next (QfnSpecT<TP>) — 100% Legacy-Identical TP=1 / TP=2 Spec
//    (QfnSpec = Qfn_TP2_Spec = QfnSpecT<2>; Qfn_TP1_Spec = QfnSpecT<1>)
// ============================================================================
template <int TP = 2>
struct QfnSpecT {
    static_assert(TP == 1 || TP == 2, "QfnSpecT supports TP=1 or TP=2");
    // Orthogonal taxonomy traits
    static constexpr ModelFamily     kFamily        = ModelFamily::kQwen4;
    static constexpr AttnPatternKind kAttnPattern   = AttnPatternKind::kGdnQsa3to1;
    static constexpr ResidualKind    kResidualKind  = ResidualKind::kQwen4LowRankHC;
    static constexpr KvLayoutKind    kKvLayoutKind  = KvLayoutKind::kSplitGqa;
    static constexpr MemoryAugKind   kMemoryAugKind = MemoryAugKind::kQwen4Ple;
    static constexpr EngramKind      kEngramKind    = EngramKind::kNone;
    static constexpr DrafterKind     kDrafterKind   = DrafterKind::kDFlash2;
    static constexpr RouterActKind   kRouterActKind = RouterActKind::kSoftmaxTopK;
    static constexpr VisionKind      kVisionKind    = VisionKind::kQwen4Vit;
    static constexpr RopeKind        kRopeKind      = RopeKind::kNeox;
    static constexpr RopeKind        kDrafterRopeKind = RopeKind::kNeox;

    // Legacy Layer stack (verbatim from src/common/model_spec.hpp)
    static constexpr int kLayers        = 48;
    static constexpr int kGdnLayers     = 36;
    static constexpr int kQsaLayers     = 12;
    static constexpr int kQsaInterval   = 4;     // QSA on (L % kQsaInterval) == (kQsaInterval - 1)

    // Multi-family layer counts
    static constexpr int  kGlobalKvLayers   = 12;
    static constexpr int  kSwaLayers        = 0;
    static constexpr int  kSwaWindow        = 0;
    static constexpr int  kSwaRingCap       = 0;
    static constexpr bool kSwaBoundedReplay = false;
    static constexpr int  kRecurrentLayers  = 36;
    static constexpr int  kEngramLayers     = 0;
    static constexpr int  kFirstDenseLayers = 0;
    static constexpr int  kMoeLayers        = 48;
    static constexpr int  kCedPruneLayerId  = -1;

    // Legacy Residual / Hyper-Connections (verbatim)
    static constexpr int   kEmbd        = 2560;
    static constexpr int   kHc          = 4;
    static constexpr int   kD           = kEmbd * kHc;  // 10240
    static constexpr int   kLR          = 320;
    static constexpr float kRmsEps      = 1e-6f;
    static constexpr float kPostNormEps = 1e-6f;
    static constexpr float kIdxNormEps  = 1e-6f;
    static constexpr float kHcEps       = 0.0f;
    static constexpr float kHcMagnitude = 0.0f;
    static constexpr float kRopeBase    = 1e7f;
    static constexpr float kRopeBaseSwa = 0.0f;
    static constexpr int   kRopeDim     = 64;
    static constexpr bool  kUsesMrope   = true;
    static constexpr int   kMropeSection[3] = {11, 11, 10};

    // Feature booleans & transforms
    static constexpr bool  kHasGdn               = true;
    static constexpr bool  kHasPle               = true;
    static constexpr bool  kHasQsaIndexer        = true;
    static constexpr bool  kHasAttnOutputGate    = false;
    static constexpr bool  kHasPostSublayerNorm  = false;
    static constexpr bool  kHasInputEmbdNorm     = false;
    static constexpr bool  kHasLearnableAttnSink = false;
    static constexpr bool  kHasDynamicVocab      = false;
    static constexpr float kQkScaleFactor        = 1.0f;
    static constexpr float kOutputMultiplier     = 1.0f;
    static constexpr float kFinalLogitSoftcap    = 0.0f;

    // Legacy MoE / FFN (verbatim) + multi-family MoE traits
    static constexpr bool  kIsMoe                  = true;
    static constexpr bool  kHasLatentMoE           = false;
    static constexpr bool  kHasSharedExpert        = true;
    static constexpr bool  kShortcutMoePos1        = false;
    static constexpr bool  kUsesNativeMxfp4Experts = false;
    static constexpr bool  kHasDualVlRouterBias    = false;
    static constexpr int   kMoeInputDim            = kEmbd;  // 2560
    static constexpr int   kLatentDim              = 0;
    static constexpr int   kFfn                    = 640;
    static constexpr int   kMoeFfn                 = 640;
    static constexpr int   kSharedFfn              = 640;
    static constexpr int   kDenseFfn               = 0;
    static constexpr int   kNExperts               = 512;
    static constexpr int   kTopK                   = 10;
    static constexpr float kSwiGluLimit            = 0.0f;
    static constexpr float kRelu2ClampLimit        = 0.0f;
    static constexpr float kRoutedScalingFactor    = 1.0f;

    // Legacy Gated DeltaNet (GDN)
    static constexpr int kGdnVHeads     = 48;
    static constexpr int kGdnQkHeads    = 16;
    static constexpr int kGdnHeadDim    = 128;

    // Legacy QSA Sparse Attention + Block-4 Indexer
    static constexpr int  kQsaQHeads         = 24;
    static constexpr int  kSwaQHeads         = 0;
    static constexpr int  kQsaKvHeads        = 2;
    static constexpr int  kQsaHeadDim        = 256;
    static constexpr int  kQLoraRank         = 0;
    static constexpr int  kKvLoraRank        = 0;
    static constexpr int  kQkNopeDim         = 192;
    static constexpr int  kQkRopeDim         = 64;
    static constexpr int  kVHeadDim          = 256;
    static constexpr int  kIdxHeads          = 4;
    static constexpr int  kIdxDim            = 128;
    static constexpr int  kIdxWidth          = 2051;
    static constexpr int  kIdxTopK           = 2048;
    static constexpr int  kIdxCacheSlots     = 12;
    static constexpr int  kIdxPoolStride     = 1;
    static constexpr bool kIdxPoolSelectTail = false;
    static constexpr int  kIdxBlockStride    = 4;

    // Legacy PLE n-gram memory injection + Engram traits (inactive)
    static constexpr int   kPleLayer        = 1;
    static constexpr int   kPleHeads        = 16;
    static constexpr int   kPleHeadDim      = 160;
    static constexpr float kEngramEps       = 0.0f;
    static constexpr int   kEngramHeadDim   = 0;
    static constexpr int   kEngramMaxOrder  = 0;
    static constexpr int   kEngramSeedStride = 0;
    static constexpr int   kEngramPadTokenId = -1;

    // Legacy Vocabulary & Parallelism
    static constexpr int kVocab         = 248320;
    static constexpr int kTP            = TP;

    // Named v0.3.5..v0.5.5 capability traits (eliminates all C4 `kEmbd <= 2048` sites)
    static constexpr bool  kAllowNvfp4Kv        = false;
    static constexpr int   kDefaultKvMode       = 1;      // 1=int8, 2=nvfp4
    static constexpr int   kMaxVerifyT          = 8;
    static constexpr int   kBurstMaxT           = 64;
    static constexpr int   kSarathiDefaultTau   = 128;
    static constexpr int   kAttnSplits          = 16;
    static constexpr int   kPfChunkMax          = 4096;
    static constexpr bool  kAllowAuxDraftStream = false;  // GUARDRAILS §3.19: <= 4 Card-0 streams
    static constexpr bool  kUseS50Fast35BPath   = false;
    static constexpr int   kPleUringCount       = 4;
    static constexpr float kDefaultDf2ConfThresh = 0.48f;

    // ---- Derived per-rank / kernel tiling geometry (100% verbatim v0.5.5 QfnSpecT<TP>) ----
    static constexpr int kLocExp           = kIsMoe ? (kNExperts / kTP) : 0;              // 256 (TP2) / 512 (TP1)
    static constexpr int kLocVHeads        = kGdnVHeads / kTP;                            // 24  (TP2) / 48  (TP1)
    static constexpr int kLocQkHeads       = kGdnQkHeads / kTP;                           // 8   (TP2) / 16  (TP1)
    static constexpr int kLocQHeads        = kQsaQHeads / kTP;                            // 12  (TP2) / 24  (TP1)
    static constexpr int kLocKvHeads       = kQsaKvHeads / kTP;                           // 1   (TP2) / 2   (TP1)
    static constexpr int kGqaRatio         = kQsaQHeads / kQsaKvHeads;                    // 12
    static constexpr int kGdnVPerQk        = kGdnVHeads / kGdnQkHeads;                    // 3
    static constexpr int kGdnQkvLoc        = (2 * kLocQkHeads + kLocVHeads) * kGdnHeadDim;// 5120 / 10240
    static constexpr int kGdnGateLoc       = kLocVHeads * kGdnHeadDim;                    // 3072 / 6144
    static constexpr int kQsaQLoc          = kLocQHeads * (2 * kQsaHeadDim);              // 6144 / 12288
    static constexpr int kQsaOutKLoc       = kLocQHeads * kQsaHeadDim;                    // 3072 / 6144
    static constexpr int kShLoc            = kFfn / kTP;                                  // 320  / 640
    static constexpr int kHeadRowsLoc      = kVocab / kTP;                                // 124160 / 248320

    static constexpr int kArBlocks         = kEmbd / 8;                                   // 320
    static constexpr int kArGroups         = 4;
    static constexpr int kArBlocksPerGroup = kArBlocks / kArGroups;                       // 80
    static constexpr int kArF4PerGroup     = (kEmbd / 4) / kArGroups;                     // 160
    static constexpr int kFfnSubBlocks     = kFfn / 32;                                   // 20
    static constexpr int kEmbdSubBlocks    = kEmbd / 32;                                  // 80
    static constexpr int kDSubBlocks       = kD / 32;                                     // 320
    static constexpr int kLrSubBlocks      = kLR / 32;                                    // 10
    static constexpr int kHcDownBlocksPerW = kDSubBlocks / 8;                             // 40
    static constexpr int kHcDownIters      = kHcDownBlocksPerW / 8;                       // 5
    static constexpr int kHcRmsIters       = kEmbd / 256;                                 // 10
    static constexpr int kGdnAbIters4      = kEmbd / 512;                                 // 5
    static constexpr int kGdnStateSplits   = kGdnHeadDim / 32;                            // 4
    static constexpr int kExpertMatBytesQ2 = kFfn * (kEmbd / 4 + (kEmbd / 64) * 2);       // 460800
    static constexpr int kExpertBytesQ2    = 3 * kExpertMatBytesQ2;                       // 1382400
    static constexpr int kMaxCold          = (kMaxVerifyT * kTopK < kLocExp) ? (kMaxVerifyT * kTopK) : kLocExp;
    using LocalExpIdxT = std::conditional_t<(kLocExp <= 256), uint8_t, uint16_t>;

    static constexpr std::array<LayerDesc, kLayers> kLayerTable = []() {
        std::array<LayerDesc, kLayers> t{};
        int8_t gkv = 0, rec = 0;
        for (int L = 0; L < kLayers; ++L) {
            const bool is_qsa = ((L % kQsaInterval) == (kQsaInterval - 1));
            LayerDesc d{};
            d.attn           = is_qsa ? AttnKind::kQsa : AttnKind::kGdn;
            d.ffn            = FfnKind::kStandardMoE;
            d.index_role     = is_qsa ? IndexRole::kFullOwner : IndexRole::kNone;
            d.global_kv_slot = is_qsa ? gkv : (int8_t)-1;
            d.idx_cache_slot = is_qsa ? gkv++ : (int8_t)-1;
            d.swa_kv_slot    = -1;
            d.recurrent_slot = is_qsa ? (int8_t)-1 : rec++;
            d.engram_slot    = -1;
            d.moe_slot       = (int8_t)L;
            d.kv_owner_layer = -1;
            d.is_encoder     = false;
            d.has_rope       = true;
            d.compress_ratio = 0;
            t[(size_t)L]     = d;
        }
        return t;
    }();
    static constexpr LayerDesc layer_desc(int L) { return kLayerTable[(size_t)L]; }
    static constexpr int  global_kv_slot(int L)  { return kLayerTable[(size_t)L].global_kv_slot; }
    static constexpr int  swa_kv_slot(int L)     { return kLayerTable[(size_t)L].swa_kv_slot; }
    static constexpr int  recurrent_slot(int L)  { return kLayerTable[(size_t)L].recurrent_slot; }
    static constexpr int  engram_slot(int L)     { return kLayerTable[(size_t)L].engram_slot; }
    static constexpr bool layer_is_moe(int L)    { return kLayerTable[(size_t)L].moe_slot >= 0; }

    static_assert(kLayers == kGdnLayers + kQsaLayers, "QfnSpecT layer count mismatch");
    static_assert(kEmbd % 512 == 0 && kD % 256 == 0 && kLR % 32 == 0, "QfnSpecT alignment");
    static_assert(kLrSubBlocks <= 16, "QfnSpecT kLrSubBlocks must fit 16-lane half-warp");
    static_assert(kFfn % 32 == 0 && kFfn % kTP == 0 && kVocab % kTP == 0, "QfnSpecT FFN/vocab alignment");
    static_assert(kNExperts % kTP == 0 && kLocExp <= 512, "QfnSpecT MoE TP split");
    static_assert(kGdnVHeads % kTP == 0 && kGdnQkHeads % kTP == 0, "QfnSpecT GDN TP split");
    static_assert(kQsaQHeads % kTP == 0 && kQsaKvHeads % kTP == 0, "QfnSpecT QSA TP split");
    static_assert(kLocVHeads <= 64 && kLocQHeads <= 64, "QfnSpecT per-rank head ceiling");
    static_assert(kArBlocks % kArGroups == 0, "QfnSpecT AR group split");
    static_assert(kMropeSection[0] + kMropeSection[1] + kMropeSection[2] == kRopeDim / 2);
    static_assert(detail::count_global_kv(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_recurrent(kLayerTable) == kRecurrentLayers);
    static_assert(detail::count_moe(kLayerTable) == kMoeLayers);
    static_assert(detail::validate_index_cache_deps(kLayerTable));
};

using QfnSpec      = QfnSpecT<2>;
using Qfn_TP2_Spec = QfnSpecT<2>;
using Qfn_TP1_Spec = QfnSpecT<1>;

// ============================================================================
// 2. Qwen4-35B-A3B (TP=1 or TP=2) — 100% Legacy-Identical Spec
// ============================================================================
template <int TP = 2>
struct Qwen4_35B_SpecT {
    static_assert(TP == 1 || TP == 2, "Qwen4_35B_SpecT supports TP=1 or TP=2");

    // Orthogonal taxonomy traits
    static constexpr ModelFamily     kFamily        = ModelFamily::kQwen4;
    static constexpr AttnPatternKind kAttnPattern   = AttnPatternKind::kGdnQsa3to1;
    static constexpr ResidualKind    kResidualKind  = ResidualKind::kQwen4LowRankHC;
    static constexpr KvLayoutKind    kKvLayoutKind  = KvLayoutKind::kSplitGqa;
    static constexpr MemoryAugKind   kMemoryAugKind = MemoryAugKind::kQwen4Ple;
    static constexpr EngramKind      kEngramKind    = EngramKind::kNone;
    static constexpr DrafterKind     kDrafterKind   = DrafterKind::kDFlash2;
    static constexpr RouterActKind   kRouterActKind = RouterActKind::kSoftmaxTopK;
    static constexpr VisionKind      kVisionKind    = VisionKind::kQwen4Vit;
    static constexpr RopeKind        kRopeKind      = RopeKind::kNeox;
    static constexpr RopeKind        kDrafterRopeKind = RopeKind::kNeox;

    // Legacy Layer stack (verbatim)
    static constexpr int kLayers        = 40;
    static constexpr int kGdnLayers     = 30;
    static constexpr int kQsaLayers     = 10;
    static constexpr int kQsaInterval   = 4;

    static constexpr int  kGlobalKvLayers   = 10;
    static constexpr int  kSwaLayers        = 0;
    static constexpr int  kSwaWindow        = 0;
    static constexpr int  kSwaRingCap       = 0;
    static constexpr bool kSwaBoundedReplay = false;
    static constexpr int  kRecurrentLayers  = 30;
    static constexpr int  kEngramLayers     = 0;
    static constexpr int  kFirstDenseLayers = 0;
    static constexpr int  kMoeLayers        = 40;
    static constexpr int  kCedPruneLayerId  = -1;

    // Legacy Residual / Hyper-Connections (verbatim)
    static constexpr int   kEmbd        = 2048;
    static constexpr int   kHc          = 4;
    static constexpr int   kD           = kEmbd * kHc;  // 8192
    static constexpr int   kLR          = 256;
    static constexpr float kRmsEps      = 1e-6f;
    static constexpr float kPostNormEps = 1e-6f;
    static constexpr float kIdxNormEps  = 1e-6f;
    static constexpr float kHcEps       = 0.0f;
    static constexpr float kHcMagnitude = 0.0f;
    static constexpr float kRopeBase    = 1e7f;
    static constexpr float kRopeBaseSwa = 0.0f;
    static constexpr int   kRopeDim     = 64;
    static constexpr bool  kUsesMrope   = true;
    static constexpr int   kMropeSection[3] = {11, 11, 10};

    // Feature booleans & transforms
    static constexpr bool  kHasGdn               = true;
    static constexpr bool  kHasPle               = true;
    static constexpr bool  kHasQsaIndexer        = true;
    static constexpr bool  kHasAttnOutputGate    = false;
    static constexpr bool  kHasPostSublayerNorm  = false;
    static constexpr bool  kHasInputEmbdNorm     = false;
    static constexpr bool  kHasLearnableAttnSink = false;
    static constexpr bool  kHasDynamicVocab      = false;
    static constexpr float kQkScaleFactor        = 1.0f;
    static constexpr float kOutputMultiplier     = 1.0f;
    static constexpr float kFinalLogitSoftcap    = 0.0f;

    // Legacy MoE / FFN (verbatim)
    static constexpr bool  kIsMoe                  = true;
    static constexpr bool  kHasLatentMoE           = false;
    static constexpr bool  kHasSharedExpert        = true;
    static constexpr bool  kShortcutMoePos1        = false;
    static constexpr bool  kUsesNativeMxfp4Experts = false;
    static constexpr bool  kHasDualVlRouterBias    = false;
    static constexpr int   kMoeInputDim            = kEmbd;
    static constexpr int   kLatentDim              = 0;
    static constexpr int   kFfn                    = 512;
    static constexpr int   kMoeFfn                 = 512;
    static constexpr int   kSharedFfn              = 512;
    static constexpr int   kDenseFfn               = 0;
    static constexpr int   kNExperts               = 256;
    static constexpr int   kTopK                   = 8;
    static constexpr float kSwiGluLimit            = 0.0f;
    static constexpr float kRelu2ClampLimit        = 0.0f;
    static constexpr float kRoutedScalingFactor    = 1.0f;

    // Legacy Gated DeltaNet (GDN)
    static constexpr int kGdnVHeads     = 32;
    static constexpr int kGdnQkHeads    = 16;
    static constexpr int kGdnHeadDim    = 128;

    // Legacy QSA Sparse Attention + Block-4 Indexer
    static constexpr int  kQsaQHeads         = 16;
    static constexpr int  kSwaQHeads         = 0;
    static constexpr int  kQsaKvHeads        = 2;
    static constexpr int  kQsaHeadDim        = 256;
    static constexpr int  kQLoraRank         = 0;
    static constexpr int  kKvLoraRank        = 0;
    static constexpr int  kQkNopeDim         = 192;
    static constexpr int  kQkRopeDim         = 64;
    static constexpr int  kVHeadDim          = 256;
    static constexpr int  kIdxHeads          = 4;
    static constexpr int  kIdxDim            = 128;
    static constexpr int  kIdxWidth          = 2051;
    static constexpr int  kIdxTopK           = 2048;
    static constexpr int  kIdxCacheSlots     = 10;
    static constexpr int  kIdxPoolStride     = 1;
    static constexpr bool kIdxPoolSelectTail = false;
    static constexpr int  kIdxBlockStride    = 4;

    // Legacy PLE n-gram memory injection + Engram traits (inactive)
    static constexpr int   kPleLayer        = 1;
    static constexpr int   kPleHeads        = 16;
    static constexpr int   kPleHeadDim      = 128;
    static constexpr float kEngramEps       = 0.0f;
    static constexpr int   kEngramHeadDim   = 0;
    static constexpr int   kEngramMaxOrder  = 0;
    static constexpr int   kEngramSeedStride = 0;
    static constexpr int   kEngramPadTokenId = -1;

    // Legacy Vocabulary & Parallelism
    static constexpr int kVocab         = 248320;
    static constexpr int kTP            = TP;

    // Named v0.3.5..v0.5.5 capability traits
    static constexpr bool  kAllowNvfp4Kv        = true;
    static constexpr int   kDefaultKvMode       = 2;      // native NVFP4 KV
    static constexpr int   kMaxVerifyT          = 16;
    static constexpr int   kBurstMaxT           = 128;
    static constexpr int   kSarathiDefaultTau   = 256;
    static constexpr int   kAttnSplits          = 32;
    static constexpr int   kPfChunkMax          = 8192;
    static constexpr bool  kAllowAuxDraftStream = true;
    static constexpr bool  kUseS50Fast35BPath   = true;
    static constexpr int   kPleUringCount       = 16;
    static constexpr float kDefaultDf2ConfThresh = 0.38f;

    // ---- Derived per-rank / kernel tiling geometry (100% verbatim legacy Qwen4_35B_SpecT) ----
    static constexpr int kLocExp           = kIsMoe ? (kNExperts / kTP) : 0;              // 128 (TP2) / 256 (TP1)
    static constexpr int kLocVHeads        = kGdnVHeads / kTP;                            // 16  (TP2) / 32  (TP1)
    static constexpr int kLocQkHeads       = kGdnQkHeads / kTP;                           // 8   (TP2) / 16  (TP1)
    static constexpr int kLocQHeads        = kQsaQHeads / kTP;                            // 8   (TP2) / 16  (TP1)
    static constexpr int kLocKvHeads       = kQsaKvHeads / kTP;                           // 1   (TP2) / 2   (TP1)
    static constexpr int kGqaRatio         = kQsaQHeads / kQsaKvHeads;                    // 8
    static constexpr int kGdnVPerQk        = kGdnVHeads / kGdnQkHeads;                    // 2
    static constexpr int kGdnQkvLoc        = (2 * kLocQkHeads + kLocVHeads) * kGdnHeadDim;// 4096 / 8192
    static constexpr int kGdnGateLoc       = kLocVHeads * kGdnHeadDim;                    // 2048 / 4096
    static constexpr int kQsaQLoc          = kLocQHeads * (2 * kQsaHeadDim);              // 4096 / 8192
    static constexpr int kQsaOutKLoc       = kLocQHeads * kQsaHeadDim;                    // 2048 / 4096
    static constexpr int kShLoc            = kFfn / kTP;                                  // 256  / 512
    static constexpr int kHeadRowsLoc      = kVocab / kTP;                                // 124160 / 248320

    static constexpr int kArBlocks         = kEmbd / 8;                                   // 256
    static constexpr int kArGroups         = 16;  // §50.1: 16 groups x 16 blks x 32 float4 (1 warp/grp)
    static constexpr int kArBlocksPerGroup = kArBlocks / kArGroups;                       // 16
    static constexpr int kArF4PerGroup     = (kEmbd / 4) / kArGroups;                     // 32
    static constexpr int kFfnSubBlocks     = kFfn / 32;                                   // 16
    static constexpr int kEmbdSubBlocks    = kEmbd / 32;                                  // 64
    static constexpr int kDSubBlocks       = kD / 32;                                     // 256
    static constexpr int kLrSubBlocks      = kLR / 32;                                    // 8
    static constexpr int kHcDownBlocksPerW = kDSubBlocks / 8;                             // 32
    static constexpr int kHcDownIters      = kHcDownBlocksPerW / 8;                       // 4
    static constexpr int kHcRmsIters       = kEmbd / 256;                                 // 8
    static constexpr int kGdnAbIters4      = kEmbd / 512;                                 // 4
    static constexpr int kGdnStateSplits   = kGdnHeadDim / 32;                            // 4
    static constexpr int kExpertMatBytesQ2 = kFfn * (kEmbd / 4 + (kEmbd / 64) * 2);
    static constexpr int kExpertBytesQ2    = 3 * kExpertMatBytesQ2;
    static constexpr int kMaxCold          = (kMaxVerifyT * kTopK < kLocExp) ? (kMaxVerifyT * kTopK) : kLocExp;
    using LocalExpIdxT = std::conditional_t<(kLocExp <= 256), uint8_t, uint16_t>;

    static constexpr std::array<LayerDesc, kLayers> kLayerTable = []() {
        std::array<LayerDesc, kLayers> t{};
        int8_t gkv = 0, rec = 0;
        for (int L = 0; L < kLayers; ++L) {
            const bool is_qsa = ((L % kQsaInterval) == (kQsaInterval - 1));
            LayerDesc d{};
            d.attn           = is_qsa ? AttnKind::kQsa : AttnKind::kGdn;
            d.ffn            = FfnKind::kStandardMoE;
            d.index_role     = is_qsa ? IndexRole::kFullOwner : IndexRole::kNone;
            d.global_kv_slot = is_qsa ? gkv : (int8_t)-1;
            d.idx_cache_slot = is_qsa ? gkv++ : (int8_t)-1;
            d.swa_kv_slot    = -1;
            d.recurrent_slot = is_qsa ? (int8_t)-1 : rec++;
            d.engram_slot    = -1;
            d.moe_slot       = (int8_t)L;
            d.kv_owner_layer = -1;
            d.is_encoder     = false;
            d.has_rope       = true;
            d.compress_ratio = 0;
            t[(size_t)L]     = d;
        }
        return t;
    }();
    static constexpr LayerDesc layer_desc(int L) { return kLayerTable[(size_t)L]; }
    static constexpr int  global_kv_slot(int L)  { return kLayerTable[(size_t)L].global_kv_slot; }
    static constexpr int  swa_kv_slot(int L)     { return kLayerTable[(size_t)L].swa_kv_slot; }
    static constexpr int  recurrent_slot(int L)  { return kLayerTable[(size_t)L].recurrent_slot; }
    static constexpr int  engram_slot(int L)     { return kLayerTable[(size_t)L].engram_slot; }
    static constexpr bool layer_is_moe(int L)    { return kLayerTable[(size_t)L].moe_slot >= 0; }

    static_assert(kLayers == kGdnLayers + kQsaLayers, "Qwen4_35B layer count mismatch");
    static_assert(kEmbd % 512 == 0 && kD % 256 == 0 && kLR % 32 == 0, "Qwen4_35B alignment");
    static_assert(kLrSubBlocks <= 16, "Qwen4_35B kLrSubBlocks must fit 16-lane half-warp");
    static_assert(kFfn % 32 == 0 && kVocab % kTP == 0, "Qwen4_35B FFN/vocab alignment");
    static_assert(kGdnVHeads % kTP == 0 && kGdnQkHeads % kTP == 0, "Qwen4_35B GDN TP split");
    static_assert(kQsaQHeads % kTP == 0 && kQsaKvHeads % kTP == 0, "Qwen4_35B QSA TP split");
    static_assert(kArBlocks % kArGroups == 0, "Qwen4_35B AR group split");
    static_assert(kMropeSection[0] + kMropeSection[1] + kMropeSection[2] == kRopeDim / 2);
    static_assert(detail::count_global_kv(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_recurrent(kLayerTable) == kRecurrentLayers);
    static_assert(detail::count_moe(kLayerTable) == kMoeLayers);
    static_assert(detail::validate_index_cache_deps(kLayerTable));
};

// ============================================================================
// 3. Meta Muse-Glimmer-1.5-30B (Priority 1A: 27.855B Dense Text + 1.8B ViT-G/14)
//    52L = 39 SWA-2048 NORM RoPE (500k) + 13 Global NoPE, 32Q/2KV HD=128,
//    gated attn, dual-eps (1e-5 / 1e-8), out_mult=0.196116135, softcap=20,
//    DFlash-2 drafter (NEOX RoPE, inherits target logit transform) + --spec 0.
// ============================================================================
template <int TP = 2>
struct MuseGlimmer15SpecT {
    static_assert(TP == 1 || TP == 2, "MuseGlimmer15SpecT supports TP=1 or TP=2");

    static constexpr ModelFamily     kFamily          = ModelFamily::kMuseGlimmer15;
    static constexpr AttnPatternKind kAttnPattern     = AttnPatternKind::kSwaGlobal3to1;
    static constexpr ResidualKind    kResidualKind    = ResidualKind::kStandard;
    static constexpr KvLayoutKind    kKvLayoutKind    = KvLayoutKind::kSplitGqa;
    static constexpr MemoryAugKind   kMemoryAugKind   = MemoryAugKind::kNone;
    static constexpr EngramKind      kEngramKind      = EngramKind::kNone;
    static constexpr DrafterKind     kDrafterKind     = DrafterKind::kDFlash2;
    static constexpr RouterActKind   kRouterActKind   = RouterActKind::kSoftmaxTopK;
    static constexpr VisionKind      kVisionKind      = VisionKind::kMuseGlimmerVitG14;
    static constexpr RopeKind        kRopeKind        = RopeKind::kNorm;  // Target SWA uses NORM RoPE
    static constexpr RopeKind        kDrafterRopeKind = RopeKind::kNeox;  // DFlash-2 assistant uses NEOX RoPE!

    // Dense capability gates
    static constexpr bool kIsMoe                  = false;
    static constexpr bool kHasLatentMoE           = false;
    static constexpr bool kHasSharedExpert        = false;
    static constexpr bool kShortcutMoePos1        = false;
    static constexpr bool kUsesNativeMxfp4Experts = false;
    static constexpr bool kHasDualVlRouterBias    = false;
    static constexpr bool kHasGdn                 = false;
    static constexpr bool kHasPle                 = false;
    static constexpr bool kHasQsaIndexer          = false;
    static constexpr bool kHasAttnOutputGate      = true;   // sigmoid(W_attn_gate @ attn_inp) * sdpa_out
    static constexpr bool kHasPostSublayerNorm    = true;   // post_attention_norm & post_ffw_norm (eps=1e-8)
    static constexpr bool kHasInputEmbdNorm       = true;   // parameterless RMSNorm on embed_tokens[tok]
    static constexpr bool kHasLearnableAttnSink   = false;
    static constexpr bool kHasDynamicVocab        = true;   // runtime n_vocab from GGUF for drop-in fine-tunes

    // 52L = 13 x [3x SWA-2048 NORM RoPE + 1x Global NoPE] -> 39 SWA + 13 Global
    static constexpr int  kLayers           = 52;
    static constexpr int  kGdnLayers        = 0;
    static constexpr int  kQsaLayers        = 13;
    static constexpr int  kQsaInterval      = 4;
    static constexpr int  kGlobalKvLayers   = 13;   // L = 3,7,11,15,19,23,27,31,35,39,43,47,51
    static constexpr int  kSwaLayers        = 39;   // L % 4 != 3
    static constexpr int  kSwaWindow        = 2048;
    static constexpr int  kSwaRingCap       = detail::next_pow2_ge(kSwaWindow + 64); // 4096
    static constexpr bool kSwaBoundedReplay = true;
    static constexpr int  kRecurrentLayers  = 0;
    static constexpr int  kEngramLayers     = 0;
    static constexpr int  kFirstDenseLayers = 52;
    static constexpr int  kMoeLayers        = 0;
    static constexpr int  kCedPruneLayerId  = -1;

    // Residual, Norms & Transforms
    static constexpr int   kEmbd              = 6656;                  // 26 * 256 == 13 * 512
    static constexpr int   kHc                = 1;
    static constexpr int   kD                 = kEmbd;
    static constexpr int   kLR                = 0;
    static constexpr float kRmsEps            = 1e-5f;                 // pre-norm, QK-norm, final output_norm
    static constexpr float kPostNormEps       = 1e-8f;                 // post_attention_norm, post_ffw_norm
    static constexpr float kIdxNormEps        = 1e-5f;
    static constexpr float kHcEps             = 0.0f;
    static constexpr float kHcMagnitude       = 0.0f;
    static constexpr float kRopeBase          = 500000.0f;             // SWA RoPE base; Global layers NoPE
    static constexpr float kRopeBaseSwa       = 500000.0f;
    static constexpr int   kRopeDim           = 128;
    static constexpr bool  kUsesMrope         = false;
    static constexpr int   kMropeSection[3]   = {0, 0, 0};
    static constexpr float kQkScaleFactor     = 3.87f;                 // Parameterless QK-norm Q scale
    static constexpr float kOutputMultiplier  = 0.19611613513818404f;  // 1 / sqrt(26)
    static constexpr float kFinalLogitSoftcap = 20.0f;                 // 20 * tanh(logit / 20)

    // Dense SwiGLU FFN
    static constexpr int   kMoeInputDim         = 0;
    static constexpr int   kLatentDim           = 0;
    static constexpr int   kFfn                 = 19968;               // 3 * 6656 == 78 * 256
    static constexpr int   kMoeFfn              = 0;
    static constexpr int   kSharedFfn           = 0;
    static constexpr int   kDenseFfn            = 19968;
    static constexpr int   kNExperts            = 0;
    static constexpr int   kTopK                = 0;
    static constexpr float kSwiGluLimit         = 0.0f;
    static constexpr float kRelu2ClampLimit     = 0.0f;
    static constexpr float kRoutedScalingFactor = 1.0f;

    // GQA Attention (32 Q / 2 KV, head_dim = 128, GQA 16:1)
    static constexpr int kQsaQHeads  = 32;
    static constexpr int kSwaQHeads  = 32;
    static constexpr int kQsaKvHeads = 2;
    static constexpr int kQsaHeadDim = 128;
    static constexpr int kQLoraRank  = 0;
    static constexpr int kKvLoraRank = 0;
    static constexpr int kQkNopeDim  = 128;
    static constexpr int kQkRopeDim  = 128;
    static constexpr int kVHeadDim   = 128;

    // No sparse indexer or Engram
    static constexpr int   kIdxHeads          = 0;
    static constexpr int   kIdxDim            = 0;
    static constexpr int   kIdxWidth          = 0;
    static constexpr int   kIdxTopK           = 0;
    static constexpr int   kIdxCacheSlots     = 0;
    static constexpr int   kIdxPoolStride     = 0;
    static constexpr bool  kIdxPoolSelectTail = false;
    static constexpr int   kIdxBlockStride    = 0;
    static constexpr float kEngramEps         = 0.0f;
    static constexpr int   kEngramHeadDim     = 0;
    static constexpr int   kEngramMaxOrder    = 0;
    static constexpr int   kEngramSeedStride  = 0;
    static constexpr int   kEngramPadTokenId  = -1;

    // Vocab & context (runtime loader overrides via RuntimeVocabLayout for fine-tunes)
    static constexpr int kVocab           = 202048;
    static constexpr int kMaxPositionEmbd = 1048576;
    static constexpr int kTP              = TP;

    // Official 5L DFlash-2 Drafter (NEOX RoPE, inherits target out_mult & softcap=20)
    static constexpr int kDrafterLayers       = 5;
    static constexpr int kDrafterBlockSize    = 16;
    static constexpr int kDrafterMaskTokenId  = 201818;
    static constexpr int kDrafterConvKernel   = 2;
    static constexpr int kDrafterConvGroup    = 16;
    static constexpr int kDrafterSelectorRank = 256;
    static constexpr int kDrafterSelectorTopK = 16;

    // Named v0.3.5..v0.5.5 capability traits
    static constexpr bool  kAllowNvfp4Kv        = true;
    static constexpr int   kDefaultKvMode       = 1;     // Global layers: 0=fp16, 1=int8, 2=nvfp4
    static constexpr int   kDefaultSwaKvMode    = 0;     // SWA layers: FP16
    static constexpr int   kMaxVerifyT          = 16;    // Matches DFlash-2 block_size=16
    static constexpr int   kBurstMaxT           = 128;
    static constexpr int   kSarathiDefaultTau   = 256;
    static constexpr int   kAttnSplits          = 32;
    static constexpr int   kPfChunkMax          = 8192;
    static constexpr bool  kAllowAuxDraftStream = false; // GUARDRAILS §3.19
    static constexpr bool  kUseS50Fast35BPath   = false;
    static constexpr int   kPleUringCount       = 0;
    static constexpr float kDefaultDf2ConfThresh = 0.42f;

    // Derived per-rank geometry
    static constexpr int kLocExp           = 0;
    static constexpr int kGdnVHeads        = 0;
    static constexpr int kGdnQkHeads       = 0;
    static constexpr int kGdnHeadDim       = 0;
    static constexpr int kLocVHeads        = 0;
    static constexpr int kLocQkHeads       = 0;
    static constexpr int kGdnVPerQk        = 1;
    static constexpr int kGdnQkvLoc        = 0;
    static constexpr int kGdnGateLoc       = 0;
    static constexpr int kGdnStateSplits   = 0;
    static constexpr int kPleLayer         = -1;
    static constexpr int kPleHeads         = 0;
    static constexpr int kPleHeadDim       = 0;
    static constexpr int kLocQHeads        = kQsaQHeads / kTP;
    static constexpr int kLocKvHeads       = kQsaKvHeads / kTP;
    static constexpr int kGqaRatio         = kQsaQHeads / kQsaKvHeads;
    static constexpr int kLocQDim          = kLocQHeads * kQsaHeadDim;
    static constexpr int kLocKvDim         = kLocKvHeads * kQsaHeadDim;
    static constexpr int kLocGateDim       = kLocQDim;
    static constexpr int kLocQkvgRows      = kLocQDim + 2 * kLocKvDim + kLocGateDim;
    static constexpr int kQsaQLoc          = kLocQDim;
    static constexpr int kQsaOutKLoc       = kLocQDim;
    static constexpr int kLocDenseFfn      = kDenseFfn / kTP;
    static constexpr int kShLoc            = kLocDenseFfn;
    static constexpr int kHeadRowsLoc      = kVocab / kTP;
    static constexpr int kArBlocks         = kEmbd / 8;
    static constexpr int kArGroups         = 16;
    static constexpr int kArBlocksPerGroup = kArBlocks / kArGroups;
    static constexpr int kArF4PerGroup     = (kEmbd / 4) / kArGroups;
    static constexpr int kFfnSubBlocks     = kFfn / 32;
    static constexpr int kEmbdSubBlocks    = kEmbd / 32;
    static constexpr int kDSubBlocks       = kD / 32;
    static constexpr int kLrSubBlocks      = 0;
    static constexpr int kHcDownBlocksPerW = 0;
    static constexpr int kHcDownIters      = 0;
    static constexpr int kHcRmsIters       = kEmbd / 256;
    static constexpr int kGdnAbIters4      = 0;
    static constexpr int kExpertMatBytesQ2 = 0;
    static constexpr int kExpertBytesQ2    = 0;
    static constexpr int kMaxCold          = 0;
    using LocalExpIdxT = uint8_t;

    static constexpr std::array<LayerDesc, kLayers> kLayerTable = []() {
        std::array<LayerDesc, kLayers> t{};
        int8_t gkv = 0, swa = 0;
        for (int L = 0; L < kLayers; ++L) {
            const bool is_global = ((L % kQsaInterval) == (kQsaInterval - 1));
            LayerDesc d{};
            d.attn           = is_global ? AttnKind::kGlobalGqa : AttnKind::kSwaGqa;
            d.ffn            = FfnKind::kDenseSwiGlu;
            d.index_role     = IndexRole::kNone;
            d.global_kv_slot = is_global ? gkv++ : (int8_t)-1;
            d.swa_kv_slot    = is_global ? (int8_t)-1 : swa++;
            d.recurrent_slot = -1;
            d.engram_slot    = -1;
            d.moe_slot       = -1;
            d.idx_cache_slot = -1;
            d.kv_owner_layer = -1;
            d.is_encoder     = false;
            d.has_rope       = !is_global; // NORM RoPE (500k) on SWA, NoPE on Global
            d.compress_ratio = 0;
            t[(size_t)L]     = d;
        }
        return t;
    }();
    static constexpr LayerDesc layer_desc(int L) { return kLayerTable[(size_t)L]; }
    static constexpr int  global_kv_slot(int L)  { return kLayerTable[(size_t)L].global_kv_slot; }
    static constexpr int  swa_kv_slot(int L)     { return kLayerTable[(size_t)L].swa_kv_slot; }
    static constexpr int  recurrent_slot(int)    { return -1; }
    static constexpr int  engram_slot(int)       { return -1; }
    static constexpr bool layer_is_moe(int)      { return false; }

    static_assert(kEmbd % 512 == 0 && kLocDenseFfn % 256 == 0, "Glimmer 1.5 vector & superblock alignment");
    static_assert(kQsaQHeads % kTP == 0 && kQsaKvHeads % kTP == 0 && kDenseFfn % kTP == 0, "Glimmer 1.5 TP split");
    static_assert(kArBlocks % kArGroups == 0, "Glimmer 1.5 AR group split");
    static_assert(kRopeKind == RopeKind::kNorm && kDrafterRopeKind == RopeKind::kNeox);
    static_assert(detail::count_global_kv(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_swa(kLayerTable) == kSwaLayers);
    static_assert(detail::count_recurrent(kLayerTable) == 0);
    static_assert(detail::count_engram(kLayerTable) == 0);
    static_assert(detail::count_moe(kLayerTable) == 0);
    static_assert(detail::validate_index_cache_deps(kLayerTable));
};

// ============================================================================
// 4. Mistral 5 Nano / NemoChonk-Nano-95B-A7B-Preview (Priority 1B: 95.2B / 6.7B active)
//    40 trunk blocks (+1 MTP blk.40): 32 GDP (24H, dk=128, dv=64, r=3, conv=4) +
//    8 NoPE DSA MQA ({3,7,12,17,22,27,32,36}, 16Q/1KV D=256, 4x128 top-2048);
//    4 dense relu2-clamp ({0,1,38,39}, 12288) + 8 FFN-less ({2,6,11,16,21,26,31,35}) +
//    28 LatentMoE (512/10+1, latent=768, inter=4096, routed_scale=3.16, relu2_clamp=16.0,
//    shortcut_moe_pos1=true, native MXFP4); 3-stream WideResidual.
//    49.72 GiB UD-Q4_K_XL fits 100% in Dual 7900 XTX + RTX 4070 Ti (0 DDR5/NVMe spill!).
// ============================================================================
template <int TP = 2>
struct NemoChonk95BSpecT {
    static_assert(TP == 1 || TP == 2, "NemoChonk95BSpecT supports TP=1 or TP=2");

    static constexpr ModelFamily     kFamily          = ModelFamily::kNemoChonk95B;
    static constexpr AttnPatternKind kAttnPattern     = AttnPatternKind::kGdpDsaMqa;
    static constexpr ResidualKind    kResidualKind    = ResidualKind::kWideResidual3;
    static constexpr KvLayoutKind    kKvLayoutKind    = KvLayoutKind::kSplitGqa;
    static constexpr MemoryAugKind   kMemoryAugKind   = MemoryAugKind::kNone;
    static constexpr EngramKind      kEngramKind      = EngramKind::kNone;
    static constexpr DrafterKind     kDrafterKind     = DrafterKind::kDFly2;  // 4L DFly2 + blk.40 MTP
    static constexpr RouterActKind   kRouterActKind   = RouterActKind::kSigmoidBiasTopK;
    static constexpr VisionKind      kVisionKind      = VisionKind::kNemoChonkPixtral;
    static constexpr RopeKind        kRopeKind        = RopeKind::kNoPe;
    static constexpr RopeKind        kDrafterRopeKind = RopeKind::kNoPe;

    // Layer stack (40 GGUF trunk blocks; 72 Megatron sublayers; +1 MTP blk.40)
    static constexpr int  kLayers           = 40;
    static constexpr int  kMtpLayers        = 1;
    static constexpr int  kGdnLayers        = 0;
    static constexpr int  kGdpLayers        = 32;
    static constexpr int  kQsaLayers        = 8;
    static constexpr int  kGlobalKvLayers   = 8;    // {3,7,12,17,22,27,32,36}
    static constexpr int  kSwaLayers        = 0;
    static constexpr int  kSwaWindow        = 0;
    static constexpr int  kSwaRingCap       = 0;
    static constexpr bool kSwaBoundedReplay = false;
    static constexpr int  kRecurrentLayers  = 32;   // 32 GDP layers
    static constexpr int  kEngramLayers     = 0;
    static constexpr int  kFirstDenseLayers = 2;    // L=0,1 (plus trailing dense L=38,39 -> 4 total)
    static constexpr int  kLastDenseLayers  = 2;    // L=38,39
    static constexpr int  kDenseFfnLayers   = 4;    // {0,1,38,39}
    static constexpr int  kFfnLessLayers    = 8;    // {2,6,11,16,21,26,31,35}
    static constexpr int  kMoeLayers        = 28;
    static constexpr int  kCedPruneLayerId  = -1;

    // Residual / 3-stream static WideResidual
    static constexpr int   kEmbd              = 3072; // 12 * 256 == 6 * 512
    static constexpr int   kHc                = 3;
    static constexpr int   kD                 = kEmbd * kHc; // 9216
    static constexpr int   kLR                = 0;
    static constexpr float kRmsEps            = 1e-5f;
    static constexpr float kPostNormEps       = 1e-5f;
    static constexpr float kIdxNormEps        = 1e-6f; // Indexer LayerNorm + GDP L2 norm
    static constexpr float kHcEps             = 0.0f;
    static constexpr float kHcMagnitude       = 0.0f;
    static constexpr float kRopeBase          = 0.0f;  // Global MQA is NoPE
    static constexpr float kRopeBaseSwa       = 0.0f;
    static constexpr int   kRopeDim           = 0;
    static constexpr bool  kUsesMrope         = false;
    static constexpr int   kMropeSection[3]   = {0, 0, 0};

    // Feature booleans & transforms
    static constexpr bool  kHasGdn               = false;
    static constexpr bool  kHasPle               = false;
    static constexpr bool  kHasQsaIndexer        = true;
    static constexpr bool  kHasAttnOutputGate    = false;
    static constexpr bool  kHasPostSublayerNorm  = false;
    static constexpr bool  kHasInputEmbdNorm     = false;
    static constexpr bool  kHasLearnableAttnSink = false;
    static constexpr bool  kHasDynamicVocab      = true;
    static constexpr float kQkScaleFactor        = 1.0f;
    static constexpr float kOutputMultiplier     = 1.0f;
    static constexpr float kFinalLogitSoftcap    = 0.0f;

    // Latent Shortcut MoE (28L: 512/10+1, latent=768, inter=4096, non-gated relu2 clamp=16.0, native MXFP4)
    static constexpr bool  kIsMoe                  = true;
    static constexpr bool  kHasLatentMoE           = true;
    static constexpr bool  kHasLatentRmsNorm       = true;  // ffn_routed_norm [768]
    static constexpr bool  kHasSharedExpert        = true;
    static constexpr bool  kShortcutMoePos1        = true;  // Pre-attention hc_moe_read + ffn_pre_exp_norm!
    static constexpr bool  kUsesNativeMxfp4Experts = true;  // GGML_TYPE_MXFP4 = 39
    static constexpr bool  kHasDualVlRouterBias    = false;
    static constexpr int   kLatentDim              = 768;
    static constexpr int   kMoeInputDim            = kLatentDim; // 768
    static constexpr int   kFfn                    = 4096;
    static constexpr int   kMoeFfn                 = 4096;
    static constexpr int   kSharedFfn              = 4096;
    static constexpr int   kDenseFfn               = 12288;
    static constexpr int   kNExperts               = 512;
    static constexpr int   kTopK                   = 10;
    static constexpr float kSwiGluLimit            = 0.0f;
    static constexpr float kRelu2ClampLimit        = 16.0f; // relu(16 * tanh(x / 16))^2
    static constexpr float kRoutedScalingFactor    = 3.16f;

    // GDP Linear Attention (32 layers: 3-Householder Gated Delta Product)
    static constexpr int kGdpHeads       = 24;
    static constexpr int kGdpQkHeadDim   = 128;
    static constexpr int kGdpVHeadDim    = 64;
    static constexpr int kGdpInnerDim    = 1536;  // 24 * 64
    static constexpr int kGdpHouseholder = 3;
    static constexpr int kGdpConvKernel  = 4;
    static constexpr int kGdpConvDim     = 16896; // Q(3072) + K(9216) + V(4608)

    // NoPE DSA MQA Attention (8 layers: 16Q / 1KV, D=256, 4x128 top-2048 indexer)
    static constexpr int  kQsaQHeads         = 16;
    static constexpr int  kSwaQHeads         = 0;
    static constexpr int  kQsaKvHeads        = 1;     // MQA replicated across TP ranks
    static constexpr int  kQsaHeadDim        = 256;
    static constexpr int  kQLoraRank         = 0;
    static constexpr int  kKvLoraRank        = 0;
    static constexpr int  kQkNopeDim         = 256;
    static constexpr int  kQkRopeDim         = 0;
    static constexpr int  kVHeadDim          = 256;
    static constexpr int  kIdxHeads          = 4;
    static constexpr int  kIdxDim            = 128;
    static constexpr int  kIdxWidth          = 2048;
    static constexpr int  kIdxTopK           = 2048;
    static constexpr int  kIdxCacheSlots     = 8;
    static constexpr int  kIdxPoolStride     = 1;
    static constexpr bool kIdxPoolSelectTail = false;
    static constexpr int  kIdxBlockStride    = 1;

    // Engram (inactive)
    static constexpr float kEngramEps        = 0.0f;
    static constexpr int   kEngramHeadDim    = 0;
    static constexpr int   kEngramMaxOrder   = 0;
    static constexpr int   kEngramSeedStride = 0;
    static constexpr int   kEngramPadTokenId = -1;

    // Drafter (4L DFly2 sharing blk.{22,27,32,36}, mask=999; + blk.40 MTP depth=3)
    static constexpr int kDrafterLayers      = 4;
    static constexpr int kDrafterMaskTokenId = 999;

    // Vocab & context
    static constexpr int kVocab           = 262144;
    static constexpr int kMaxPositionEmbd = 1048576;
    static constexpr int kTP              = TP;

    // Named v0.3.5..v0.5.5 capability traits
    static constexpr bool  kAllowNvfp4Kv        = true;
    static constexpr int   kDefaultKvMode       = 1;     // INT8 MQA = 4 KiB/tok across all 8L
    static constexpr int   kMaxVerifyT          = 16;
    static constexpr int   kBurstMaxT           = 128;
    static constexpr int   kSarathiDefaultTau   = 128;
    static constexpr int   kAttnSplits          = 16;
    static constexpr int   kPfChunkMax          = 4096;
    static constexpr bool  kAllowAuxDraftStream = false; // GUARDRAILS §3.19
    static constexpr bool  kUseS50Fast35BPath   = false;
    static constexpr int  kPleUringCount       = 0;
    static constexpr int  kPleLayer            = -1;
    static constexpr int  kQsaInterval         = 0;
    static constexpr float kDefaultDf2ConfThresh = 0.42f;

    // Derived per-rank geometry
    static constexpr int kLocExp           = kNExperts / kTP;        // 256 (TP2) / 512 (TP1)
    static constexpr int kLocVHeads        = 0;
    static constexpr int kLocGdpHeads      = kGdpHeads / kTP;        // 12  (TP2) / 24  (TP1)
    static constexpr int kLocQkHeads       = kLocGdpHeads;           // compat alias for recurrent heads
    static constexpr int kGdnQkHeads       = kGdpHeads;              // compat alias (GDP uses kGdpHeads)
    static constexpr int kGdnVHeads        = kGdpHeads;
    static constexpr int kGdnHeadDim       = kGdpQkHeadDim;          // 128
    static constexpr int kGdnVPerQk        = 1;
    static constexpr int kLocQHeads        = kQsaQHeads / kTP;       // 8   (TP2) / 16  (TP1)
    static constexpr int kLocKvHeads       = 1;                      // Replicated MQA KV head
    static constexpr int kGqaRatio         = kLocQHeads / kLocKvHeads; // 8 (TP2) / 16 (TP1)
    static constexpr int kGdnQkvLoc        = kGdpConvDim / kTP;      // 8448 (TP2) / 16896 (TP1)
    static constexpr int kGdnGateLoc       = kLocGdpHeads * kGdpVHeadDim; // 768 (TP2) / 1536 (TP1)
    static constexpr int kQsaQLoc          = kLocQHeads * kQsaHeadDim;    // 2048 (TP2) / 4096 (TP1)
    static constexpr int kQsaOutKLoc       = kLocQHeads * kQsaHeadDim;    // 2048 (TP2) / 4096 (TP1)
    static constexpr int kShLoc            = kSharedFfn / kTP;            // 2048 (TP2) / 4096 (TP1)
    static constexpr int kHeadRowsLoc      = kVocab / kTP;           // 131072 (TP2)
    static constexpr int kArBlocks         = kEmbd / 8;              // 384
    static constexpr int kArGroups         = 8;
    static constexpr int kArBlocksPerGroup = kArBlocks / kArGroups;  // 48
    static constexpr int kArF4PerGroup     = (kEmbd / 4) / kArGroups;// 96
    static constexpr int kLatentArBlocks   = kLatentDim / 8;         // 96 (4x smaller AR payload!)
    static constexpr int kFfnSubBlocks     = kFfn / 32;              // 128
    static constexpr int kEmbdSubBlocks    = kEmbd / 32;             // 96
    static constexpr int kDSubBlocks       = kD / 32;                // 288
    static constexpr int kLrSubBlocks      = 0;
    static constexpr int kHcDownBlocksPerW = kDSubBlocks / 8;        // 36
    static constexpr int kHcDownIters      = 0;
    static constexpr int kHcRmsIters       = kEmbd / 256;            // 12
    static constexpr int kGdnAbIters4      = kEmbd / 512;            // 6
    static constexpr int kGdnStateSplits   = kGdpVHeadDim / 32;      // 2
    static constexpr int kExpertMatBytesQ2 = kFfn * (kMoeInputDim / 4 + (kMoeInputDim / 64) * 2);
    static constexpr int kExpertBytesQ2    = 2 * kExpertMatBytesQ2;
    static constexpr int kMaxCold          = (kMaxVerifyT * kTopK < kLocExp) ? (kMaxVerifyT * kTopK) : kLocExp;
    using LocalExpIdxT = std::conditional_t<(kLocExp <= 256), uint8_t, uint16_t>;

    static constexpr bool is_mqa_layer(int L) {
        return L == 3 || L == 7 || L == 12 || L == 17 || L == 22 || L == 27 || L == 32 || L == 36;
    }
    static constexpr bool is_dense_ffn_layer(int L) {
        return L == 0 || L == 1 || L == 38 || L == 39;
    }
    static constexpr bool is_ffn_less_layer(int L) {
        return L == 2 || L == 6 || L == 11 || L == 16 || L == 21 || L == 26 || L == 31 || L == 35;
    }

    static constexpr std::array<LayerDesc, kLayers> kLayerTable = []() {
        std::array<LayerDesc, kLayers> t{};
        int8_t gkv = 0, rec = 0, moe = 0;
        for (int L = 0; L < kLayers; ++L) {
            const bool mqa      = is_mqa_layer(L);
            const bool dense    = is_dense_ffn_layer(L);
            const bool ffn_none = is_ffn_less_layer(L);
            LayerDesc d{};
            d.attn           = mqa ? AttnKind::kNoPeDsaMqa : AttnKind::kGdp;
            d.ffn            = dense ? FfnKind::kDenseRelu2Clamp
                                     : (ffn_none ? FfnKind::kNone : FfnKind::kLatentMoERelu2Clamp);
            d.index_role     = mqa ? IndexRole::kFullOwner : IndexRole::kNone;
            d.global_kv_slot = mqa ? gkv : (int8_t)-1;
            d.idx_cache_slot = mqa ? gkv++ : (int8_t)-1;
            d.swa_kv_slot    = -1;
            d.recurrent_slot = mqa ? (int8_t)-1 : rec++;
            d.engram_slot    = -1;
            d.moe_slot       = (!dense && !ffn_none) ? moe++ : (int8_t)-1;
            d.kv_owner_layer = -1;
            d.is_encoder     = false;
            d.has_rope       = false; // GDP has no RoPE; MQA is NoPE
            d.compress_ratio = 0;
            t[(size_t)L]     = d;
        }
        return t;
    }();
    static constexpr LayerDesc layer_desc(int L) { return kLayerTable[(size_t)L]; }
    static constexpr int  global_kv_slot(int L)  { return kLayerTable[(size_t)L].global_kv_slot; }
    static constexpr int  swa_kv_slot(int)       { return -1; }
    static constexpr int  recurrent_slot(int L)  { return kLayerTable[(size_t)L].recurrent_slot; }
    static constexpr int  engram_slot(int)       { return -1; }
    static constexpr bool layer_is_moe(int L)    { return kLayerTable[(size_t)L].moe_slot >= 0; }
    static constexpr bool layer_has_ffn(int L)   { return kLayerTable[(size_t)L].ffn != FfnKind::kNone; }

    static_assert(kEmbd % 512 == 0 && kLatentDim % 256 == 0, "NemoChonk vector/quant alignment");
    static_assert(kVocab % kTP == 0 && kQsaQHeads % kTP == 0 && kGdpHeads % kTP == 0 && kNExperts % kTP == 0);
    static_assert(kArBlocks % kArGroups == 0);
    static_assert(detail::count_global_kv(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_recurrent(kLayerTable) == kRecurrentLayers);
    static_assert(detail::count_swa(kLayerTable) == 0);
    static_assert(detail::count_engram(kLayerTable) == 0);
    static_assert(detail::count_moe(kLayerTable) == kMoeLayers);
    static_assert(detail::count_ffn_kind(kLayerTable, FfnKind::kNone) == kFfnLessLayers);
    static_assert(detail::count_ffn_kind(kLayerTable, FfnKind::kDenseRelu2Clamp) == kDenseFfnLayers);
    static_assert(detail::count_ffn_kind(kLayerTable, FfnKind::kLatentMoERelu2Clamp) == kMoeLayers);
    static_assert(detail::count_attn_kind(kLayerTable, AttnKind::kGdp) == kGdpLayers);
    static_assert(detail::count_attn_kind(kLayerTable, AttnKind::kNoPeDsaMqa) == kGlobalKvLayers);
    static_assert(detail::validate_index_cache_deps(kLayerTable));
};

// ============================================================================
// 5. Tencent Hy4.1-Flash (Priority 1C: 220B = 155.5B backbone + 63.5B Engram, ~12B active)
//    42L = 12 Sparse MLA (32H, theta=1e7) + 30 SWA-512 MLA (64H, theta=1e4),
//    M-RoPE [12,10,10], gated MLA + learnable sinks + sandwich norms (eps=1e-5),
//    iHC (hc_eps=1e-6, mag=2.0, learned hc_head), L0 dense 13824 + 41 LatentMoE
//    (512/16+1, latent=1536, inter=1536, shared=1536, routed_scale=3.998, swiglu_limit=10.0),
//    kpool=4 gated key compressor (511 history + 1 tail), Engram [1,11,21,31] no-conv, DFly2.1.
// ============================================================================
template <int TP = 2>
struct Hy41FlashSpecT {
    static_assert(TP == 1 || TP == 2, "Hy41FlashSpecT supports TP=1 or TP=2");

    static constexpr ModelFamily     kFamily          = ModelFamily::kHy41Flash;
    static constexpr AttnPatternKind kAttnPattern     = AttnPatternKind::kMlaSparse2ThenSwa3to1;
    static constexpr ResidualKind    kResidualKind    = ResidualKind::kIdentityIHC;
    static constexpr KvLayoutKind    kKvLayoutKind    = KvLayoutKind::kMlaLatent;
    static constexpr MemoryAugKind   kMemoryAugKind   = MemoryAugKind::kEngram;
    static constexpr EngramKind      kEngramKind      = EngramKind::kHy41NoConv;
    static constexpr DrafterKind     kDrafterKind     = DrafterKind::kDFly21;
    static constexpr RouterActKind   kRouterActKind   = RouterActKind::kSigmoidBiasTopK;
    static constexpr VisionKind      kVisionKind      = VisionKind::kHy41Siglip2;
    static constexpr RopeKind        kRopeKind        = RopeKind::kNorm;
    static constexpr RopeKind        kDrafterRopeKind = RopeKind::kNorm;

    // Feature booleans & transforms (ALL 9 audit catches applied!)
    static constexpr bool  kHasGdn               = false;
    static constexpr bool  kHasPle               = false;
    static constexpr bool  kHasQsaIndexer        = true;
    static constexpr bool  kHasAttnOutputGate    = true;   // gated_mla = true (elementwise)
    static constexpr bool  kHasPostSublayerNorm  = true;   // sandwich_norm = true (post_attention_norm & post_ffw_norm)
    static constexpr bool  kHasInputEmbdNorm     = false;
    static constexpr bool  kHasLearnableAttnSink = true;   // learnable_sink = true (attn_sinks [n_head_l])
    static constexpr bool  kHasDynamicVocab      = true;
    static constexpr float kQkScaleFactor        = 1.0f;
    static constexpr float kOutputMultiplier     = 1.0f;
    static constexpr float kFinalLogitSoftcap    = 0.0f;

    // 42L = 2x Sparse MLA upfront + 10x [3x SWA-512 MLA + 1x Sparse MLA] = 12 Sparse + 30 SWA
    static constexpr int  kLayers           = 42;
    static constexpr int  kGdnLayers        = 0;
    static constexpr int  kQsaLayers        = 12;
    static constexpr int  kGlobalKvLayers   = 12;   // Sparse MLA layers at [0,1,5,9,13,17,21,25,29,33,37,41]
    static constexpr int  kSwaLayers        = 30;
    static constexpr int  kSwaWindow        = 512;
    static constexpr int  kSwaRingCap       = detail::next_pow2_ge(kSwaWindow + 64); // 1024
    static constexpr bool kSwaBoundedReplay = true;
    static constexpr int  kRecurrentLayers  = 0;
    static constexpr int  kEngramLayers     = 4;    // 0-based [1, 11, 21, 31]!
    static constexpr int  kFirstDenseLayers = 1;    // L0 dense 13824; L1..41 LatentMoE
    static constexpr int  kMoeLayers        = 41;
    static constexpr int  kCedPruneLayerId  = -1;

    // Residual / 4-stream iHC & Dual RoPE + M-RoPE
    static constexpr int   kEmbd            = 3072;
    static constexpr int   kHc              = 4;
    static constexpr int   kD               = kEmbd * kHc;  // 12288
    static constexpr int   kLR              = 0;
    static constexpr float kRmsEps          = 1e-5f;        // rms_norm_eps = 1e-5 (all pre/post/MLA/output/HC-flat norms)
    static constexpr float kPostNormEps     = 1e-5f;
    static constexpr float kIdxNormEps      = 1e-5f;
    static constexpr float kHcEps           = 1e-6f;        // additive floor on hc_pre / hc_post / hc_head
    static constexpr float kHcMagnitude     = 2.0f;         // post = 2.0 * sigmoid(...) + 1e-6
    static constexpr float kRopeBase        = 1e7f;         // Sparse MLA rope_theta = 10,000,000
    static constexpr float kRopeBaseSwa     = 1e4f;         // SWA-512 MLA rope_theta = 10,000
    static constexpr int   kRopeDim         = 64;
    static constexpr bool  kUsesMrope       = true;
    static constexpr int   kMropeSection[3] = {12, 10, 10}; // 12 + 10 + 10 = 32 pairs = n_rot / 2

    // LatentMoE (512/16+1, latent=1536, inter=1536, shared=1536, routed_scale=3.998, swiglu_limit=10.0)
    static constexpr bool  kIsMoe                  = true;
    static constexpr bool  kHasLatentMoE           = true;
    static constexpr bool  kHasSharedExpert        = true;
    static constexpr bool  kShortcutMoePos1        = false;
    static constexpr bool  kUsesNativeMxfp4Experts = false;
    static constexpr bool  kHasDualVlRouterBias    = false;
    static constexpr int   kLatentDim              = 1536;
    static constexpr int   kMoeInputDim            = kLatentDim; // 1536
    static constexpr int   kFfn                    = 1536;
    static constexpr int   kMoeFfn                 = 1536;
    static constexpr int   kSharedFfn              = 1536;       // 1 x moe_intermediate_size (1536)
    static constexpr int   kDenseFfn               = 13824;      // L0 dense intermediate_size
    static constexpr int   kNExperts               = 512;
    static constexpr int   kTopK                   = 16;
    static constexpr float kSwiGluLimit            = 10.0f;      // Routed experts ONLY (not L0 dense or shared)
    static constexpr float kRelu2ClampLimit        = 0.0f;
    static constexpr float kRoutedScalingFactor    = 3.998f;

    // MLA (32H Sparse vs 64H SWA!) + Gated Key-Pooling IndexPool (kpool=4)
    static constexpr int  kQsaQHeads         = 32;   // 12 Sparse MLA layers
    static constexpr int  kSwaQHeads         = 64;   // 30 SWA-512 MLA layers (2x wider!)
    static constexpr int  kQsaKvHeads        = 1;    // Compressed MLA latent (replicated per rank)
    static constexpr int  kQsaHeadDim        = 256;  // 192 nope + 64 rope
    static constexpr int  kQLoraRank         = 1024;
    static constexpr int  kKvLoraRank        = 512;
    static constexpr int  kQkNopeDim         = 192;
    static constexpr int  kQkRopeDim         = 64;
    static constexpr int  kVHeadDim          = 256;
    static constexpr int  kMlaKvCellDims     = kKvLoraRank + kQkRopeDim; // 576 dims/tok/layer

    static constexpr int  kIdxHeads          = 16;
    static constexpr int  kIdxDim            = 128;
    static constexpr int  kIdxCacheCellDims  = 256;  // Packed (iv[128], ig[128]) in indexer cache
    static constexpr int  kIdxTopK           = 2048; // 512 pools x 4 tokens
    static constexpr int  kIdxGroupTopK      = 512;  // 511 history pools + 1 active tail pool
    static constexpr int  kIdxWidth          = 2048;
    static constexpr int  kIndexCacheStride  = 1;    // All 12 sparse layers are FullOwners
    static constexpr int  kIdxCacheSlots     = 12;
    static constexpr int  kIdxPoolStride     = 4;    // Gated key pooling kpool=4
    static constexpr bool kIdxPoolSelectTail = true; // 511 top history pools + 1 tail pool
    static constexpr int  kIdxBlockStride    = 4;

    // Engram conditional memory (63.5B across 0-based [1, 11, 21, 31], ZERO ShortConv!)
    static constexpr float kEngramEps          = 1.1920929e-7f; // FLT_EPSILON (HY_V4_FLASH_ENGRAM_EPS)
    static constexpr int   kEngramHeadDim      = 96;
    static constexpr int   kEngramMaxOrder     = 3;             // bigram (2) + trigram (3) -> 16 cols
    static constexpr int   kEngramHashHeads    = 8;
    static constexpr int   kEngramColsPerLayer = 16;            // 2 * 8 = 16 cols (1536 concat dim)
    static constexpr int   kEngramSeedStride   = 10007;
    static constexpr int   kEngramPadTokenId   = 120002;
    static constexpr int   kEngramConvKernel   = 0;             // No ShortConv in Hy4.1-Flash!
    static constexpr int   kEngramConvDilation = 0;

    // Built-in DFly2.1 5L dense drafter (hy_v4_next_dfly schema v2, 96 tensors)
    static constexpr int kDrafterLayers      = 5;
    static constexpr int kDrafterBlockSize   = 8;
    static constexpr int kDrafterMaskTokenId = 120009;

    // Vocab & context
    static constexpr int kVocab           = 120832;
    static constexpr int kMaxPositionEmbd = 1048576;
    static constexpr int kTP              = TP;

    // Named v0.3.5..v0.5.5 capability traits
    static constexpr bool  kAllowNvfp4Kv        = true;
    static constexpr int   kDefaultKvMode       = 1;     // INT8 MLA
    static constexpr int   kMaxVerifyT          = 16;    // kMoeInputDim=1536 -> 192 KiB ring @ T=16
    static constexpr int   kBurstMaxT           = 128;
    static constexpr int   kSarathiDefaultTau   = 128;
    static constexpr int   kAttnSplits          = 16;
    static constexpr int   kPfChunkMax          = 4096;
    static constexpr bool  kAllowAuxDraftStream = false; // GUARDRAILS §3.19
    static constexpr bool  kUseS50Fast35BPath   = false;
    static constexpr int   kPleUringCount       = 4;     // Async Engram io_uring prefetch
    static constexpr float kDefaultDf2ConfThresh = 0.45f;

    // Derived per-rank geometry
    static constexpr int kLocExp           = kNExperts / kTP;        // 256 (TP2) / 512 (TP1)
    static constexpr int kGdnVHeads        = 0;
    static constexpr int kGdnQkHeads       = 0;
    static constexpr int kGdnHeadDim       = 0;
    static constexpr int kLocVHeads        = 0;
    static constexpr int kLocQkHeads       = 0;
    static constexpr int kGdnVPerQk        = 1;
    static constexpr int kGdnQkvLoc        = 0;
    static constexpr int kGdnGateLoc       = 0;
    static constexpr int kGdnStateSplits   = 0;
    static constexpr int kPleLayer         = -1;
    static constexpr int kPleHeads         = 0;
    static constexpr int kPleHeadDim       = 0;
    static constexpr int kLocQHeads        = kQsaQHeads / kTP;       // 16  (TP2) / 32  (TP1) sparse
    static constexpr int kLocSwaQHeads     = kSwaQHeads / kTP;       // 32  (TP2) / 64  (TP1) SWA
    static constexpr int kLocKvHeads       = 1;                      // Replicated MLA latent
    static constexpr int kGqaRatio         = kQsaQHeads / kQsaKvHeads;
    static constexpr int kQsaQLoc          = kLocQHeads * kQsaHeadDim;
    static constexpr int kQsaOutKLoc       = kLocQHeads * kVHeadDim;
    static constexpr int kShLoc            = kSharedFfn / kTP;
    static constexpr int kHeadRowsLoc      = kVocab / kTP;           // 60416 (TP2)
    static constexpr int kArBlocks         = kEmbd / 8;              // 384
    static constexpr int kArGroups         = 8;                      // 48 blocks/group
    static constexpr int kArBlocksPerGroup = kArBlocks / kArGroups;
    static constexpr int kArF4PerGroup     = (kEmbd / 4) / kArGroups;
    static constexpr int kFfnSubBlocks     = kFfn / 32;
    static constexpr int kEmbdSubBlocks    = kEmbd / 32;
    static constexpr int kDSubBlocks       = kD / 32;
    static constexpr int kLrSubBlocks      = 0;
    static constexpr int kHcDownBlocksPerW = 0;
    static constexpr int kHcDownIters      = 0;
    static constexpr int kHcRmsIters       = kEmbd / 256;
    static constexpr int kGdnAbIters4      = 0;
    static constexpr int kExpertMatBytesQ2 = (kMoeInputDim / 64) * 18 * kMoeFfn;
    static constexpr int kExpertBytesQ2    = 3 * kExpertMatBytesQ2;
    static constexpr int kLatentArBlocks   = kLatentDim / 8;         // 192 (50% AR payload!)
    static constexpr int kMaxCold          = (kMaxVerifyT * kTopK < kLocExp) ? (kMaxVerifyT * kTopK) : kLocExp;
    using LocalExpIdxT = std::conditional_t<(kLocExp <= 256), uint8_t, uint16_t>;

    static constexpr bool is_sparse_layer(int L) {
        return (L == 0) || (L == 1) || ((L >= 2) && (((L - 2) % 4) == 3));
    }

    static constexpr int q_heads_of(int L) {
        return is_sparse_layer(L) ? kQsaQHeads : kSwaQHeads;
    }

    static constexpr int8_t engram_slot_of(int L) {
        // 0-based [1, 11, 21, 31] -> slots 0, 1, 2, 3 (hf_config engram_layer_ids [2,12,22,32] is 1-based!)
        if (L == 1)  return 0;
        if (L == 11) return 1;
        if (L == 21) return 2;
        if (L == 31) return 3;
        return -1;
    }

    static constexpr std::array<LayerDesc, kLayers> kLayerTable = []() {
        std::array<LayerDesc, kLayers> t{};
        int8_t gkv = 0, swa = 0, moe = 0;
        for (int L = 0; L < kLayers; ++L) {
            const bool sparse  = is_sparse_layer(L);
            const int8_t eslot = engram_slot_of(L);
            LayerDesc d{};
            d.attn           = sparse ? AttnKind::kMlaSparse : AttnKind::kMlaSwa;
            d.ffn            = (L < kFirstDenseLayers) ? FfnKind::kDenseSwiGlu : FfnKind::kLatentMoE;
            d.index_role     = sparse ? IndexRole::kFullOwner : IndexRole::kNone;
            d.global_kv_slot = sparse ? gkv : (int8_t)-1;
            d.idx_cache_slot = sparse ? gkv++ : (int8_t)-1;
            d.swa_kv_slot    = sparse ? (int8_t)-1 : swa++;
            d.recurrent_slot = -1;
            d.engram_slot    = eslot;
            d.moe_slot       = (L < kFirstDenseLayers) ? (int8_t)-1 : moe++;
            d.kv_owner_layer = -1;
            d.is_encoder     = false;
            d.has_rope       = true;
            d.compress_ratio = 0;
            t[(size_t)L]     = d;
        }
        return t;
    }();
    static constexpr LayerDesc layer_desc(int L) { return kLayerTable[(size_t)L]; }
    static constexpr int  global_kv_slot(int L)  { return kLayerTable[(size_t)L].global_kv_slot; }
    static constexpr int  swa_kv_slot(int L)     { return kLayerTable[(size_t)L].swa_kv_slot; }
    static constexpr int  recurrent_slot(int)    { return -1; }
    static constexpr int  engram_slot(int L)     { return kLayerTable[(size_t)L].engram_slot; }
    static constexpr bool layer_is_moe(int L)    { return kLayerTable[(size_t)L].moe_slot >= 0; }

    static_assert(kEmbd % 512 == 0 && kMoeInputDim % 256 == 0, "Hy4.1 vector/quant alignment");
    static_assert(kVocab % kTP == 0 && kQsaQHeads % kTP == 0 && kSwaQHeads % kTP == 0 && kNExperts % kTP == 0);
    static_assert(kMropeSection[0] + kMropeSection[1] + kMropeSection[2] == kRopeDim / 2);
    static_assert(engram_slot_of(1) == 0 && engram_slot_of(11) == 1 && engram_slot_of(21) == 2 && engram_slot_of(31) == 3);
    static_assert(engram_slot_of(2) == -1 && engram_slot_of(32) == -1);
    static_assert(q_heads_of(0) == 32 && q_heads_of(1) == 32 && q_heads_of(2) == 64 && q_heads_of(41) == 32);
    static_assert(detail::count_global_kv(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_idx_owners(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_swa(kLayerTable) == kSwaLayers);
    static_assert(detail::count_engram(kLayerTable) == kEngramLayers);
    static_assert(detail::count_moe(kLayerTable) == kMoeLayers);
    static_assert(detail::validate_index_cache_deps(kLayerTable));
};

// ============================================================================
// 6. Z.ai GLM-5.3-Flash (Priority 2: 320B / 18B active, 45L + 1 MTP blk.45)
//    34 KDA (64H x 128, d_inner=8192, gate_lower=-5.0, rank-128 f/g) +
//    11 NoPE MLA/DSA (L=3,7..43, q_lora=1536, kv_lora=512, D_qk=256, D_v=256,
//    idx 32x128 kpool=4); 3 dense L0..2 (12288) + 42 MoE (288/8+1, inter=2048,
//    routed_scale=2.5, swiglu_limit=10.0); 4-stream Sinkhorn-20 mHC; DFly2-B6 + blk.45 MTP.
// ============================================================================
template <int TP = 2>
struct Glm53FlashSpecT {
    static_assert(TP == 1 || TP == 2, "Glm53FlashSpecT supports TP=1 or TP=2");

    static constexpr ModelFamily     kFamily          = ModelFamily::kGlm53Flash;
    static constexpr AttnPatternKind kAttnPattern     = AttnPatternKind::kKdaMla3to1;
    static constexpr ResidualKind    kResidualKind    = ResidualKind::kManifoldMHC;
    static constexpr KvLayoutKind    kKvLayoutKind    = KvLayoutKind::kMlaLatent;
    static constexpr MemoryAugKind   kMemoryAugKind   = MemoryAugKind::kNone;
    static constexpr EngramKind      kEngramKind      = EngramKind::kNone;
    static constexpr DrafterKind     kDrafterKind     = DrafterKind::kDFly2;  // DFly2-B6 + blk.45 MTP
    static constexpr RouterActKind   kRouterActKind   = RouterActKind::kSigmoidBiasTopK;
    static constexpr VisionKind      kVisionKind      = VisionKind::kGlm5V;
    static constexpr RopeKind        kRopeKind        = RopeKind::kNoPe;
    static constexpr RopeKind        kDrafterRopeKind = RopeKind::kNoPe;

    // Feature booleans & transforms
    static constexpr bool  kHasGdn               = false;
    static constexpr bool  kHasPle               = false;
    static constexpr bool  kHasQsaIndexer        = true;
    static constexpr bool  kHasAttnOutputGate    = false;
    static constexpr bool  kHasPostSublayerNorm  = false;
    static constexpr bool  kHasInputEmbdNorm     = false;
    static constexpr bool  kHasLearnableAttnSink = false;
    static constexpr bool  kHasDynamicVocab      = true;
    static constexpr float kQkScaleFactor        = 1.0f;
    static constexpr float kOutputMultiplier     = 1.0f;
    static constexpr float kFinalLogitSoftcap    = 0.0f;

    // Layer stack (45 trunk + 1 MTP blk.45)
    static constexpr int  kLayers           = 45;
    static constexpr int  kMtpLayers        = 1;
    static constexpr int  kGdnLayers        = 0;
    static constexpr int  kKdaLayers        = 34;
    static constexpr int  kQsaLayers        = 11;
    static constexpr int  kGlobalKvLayers   = 11;   // NoPE MLA/DSA at L = 3,7,11,...,43
    static constexpr int  kSwaLayers        = 0;
    static constexpr int  kSwaWindow        = 0;
    static constexpr int  kSwaRingCap       = 0;
    static constexpr bool kSwaBoundedReplay = false;
    static constexpr int  kRecurrentLayers  = 34;   // 34 KDA layers
    static constexpr int  kEngramLayers     = 0;
    static constexpr int  kFirstDenseLayers = 3;    // L = 0, 1, 2 dense 12288!
    static constexpr int  kMoeLayers        = kLayers - kFirstDenseLayers; // 42 MoE layers (L = 3..44)
    static constexpr int  kCedPruneLayerId  = -1;

    // Residual / 4-stream Sinkhorn-20 mHC
    static constexpr int   kEmbd            = 4096;
    static constexpr int   kHc              = 4;
    static constexpr int   kD               = kEmbd * kHc;  // 16384
    static constexpr int   kLR              = 0;
    static constexpr int   kSinkhornIters   = 20;
    static constexpr float kRmsEps          = 1e-5f;
    static constexpr float kPostNormEps     = 1e-5f;
    static constexpr float kIdxNormEps      = 1e-6f;        // k_norm LayerNorm + KDA L2 eps
    static constexpr float kHcEps           = 1e-6f;
    static constexpr float kHcMagnitude     = 2.0f;
    static constexpr float kRopeBase        = 0.0f;         // NoPE MLA (indexer uses interleaved RoPE)
    static constexpr float kRopeBaseSwa     = 0.0f;
    static constexpr int   kRopeDim         = 0;
    static constexpr bool  kUsesMrope       = false;
    static constexpr int   kMropeSection[3] = {0, 0, 0};

    // MoE (42L: 288/8+1, inter=2048, routed_scale=2.5, swiglu_limit=10.0 across dense+routed+shared)
    static constexpr bool  kIsMoe                  = true;
    static constexpr bool  kHasLatentMoE           = false;
    static constexpr bool  kHasSharedExpert        = true;
    static constexpr bool  kShortcutMoePos1        = false;
    static constexpr bool  kUsesNativeMxfp4Experts = false;
    static constexpr bool  kHasDualVlRouterBias    = false;
    static constexpr int   kMoeInputDim            = kEmbd; // 4096
    static constexpr int   kLatentDim              = 0;
    static constexpr int   kFfn                    = 2048;
    static constexpr int   kMoeFfn                 = 2048;
    static constexpr int   kSharedFfn              = 2048;
    static constexpr int   kDenseFfn               = 12288;
    static constexpr int   kNExperts               = 288;
    static constexpr int   kTopK                   = 8;
    static constexpr float kSwiGluLimit            = 10.0f;
    static constexpr float kRelu2ClampLimit        = 0.0f;
    static constexpr float kRoutedScalingFactor    = 2.5f;

    // KDA Linear Attention (34 layers: 64H x 128, d_inner=8192, gate_lower=-5.0, rank-128 f/g)
    static constexpr int   kKdaHeads          = 64;
    static constexpr int   kKdaHeadDim        = 128;
    static constexpr int   kKdaInnerDim       = 8192;
    static constexpr int   kKdaConvKernel     = 4;
    static constexpr int   kKdaGateRank       = 128;
    static constexpr float kKdaGateLowerBound = -5.0f;

    // NoPE MLA (11 layers: 64Q, q_lora=1536, kv_lora=512, D_qk=256, D_v=256) + kpool=4 DSA (32x128)
    static constexpr int  kQsaQHeads         = 64;
    static constexpr int  kSwaQHeads         = 0;
    static constexpr int  kQsaKvHeads        = 1;
    static constexpr int  kQsaHeadDim        = 256; // D_qk = 256 (NoPE)
    static constexpr int  kQLoraRank         = 1536;
    static constexpr int  kKvLoraRank        = 512;
    static constexpr int  kQkNopeDim         = 256; // ALL 4 catches fixed (was 128)!
    static constexpr int  kQkRopeDim         = 0;
    static constexpr int  kVHeadDim          = 256; // ALL 4 catches fixed (was 128)!
    static constexpr int  kMlaKvCellDims     = kKvLoraRank; // 512 K-only latent!

    static constexpr int  kIdxHeads          = 32;  // Fixed from 16 -> 32!
    static constexpr int  kIdxDim            = 128;
    static constexpr int  kIdxCacheCellDims  = 256; // (ik[128], ig[128])
    static constexpr int  kIdxTopK           = 2048;
    static constexpr int  kIdxGroupTopK      = 512; // 512 pools x 4 + tail <= 3
    static constexpr int  kIdxWidth          = 2048;
    static constexpr int  kIdxCacheSlots     = 11;
    static constexpr int  kIdxPoolStride     = 4;   // Learned gate+APE kpool=4!
    static constexpr bool kIdxPoolSelectTail = true;
    static constexpr int  kIdxBlockStride    = 4;

    // Engram (inactive)
    static constexpr float kEngramEps        = 0.0f;
    static constexpr int   kEngramHeadDim    = 0;
    static constexpr int   kEngramMaxOrder   = 0;
    static constexpr int   kEngramSeedStride = 0;
    static constexpr int   kEngramPadTokenId = -1;

    // Drafter (DFly2-B6 3L MoE 128/3+1, L={35,39,43}, mask=154821; + blk.45 MTP)
    static constexpr int kDrafterLayers      = 3;
    static constexpr int kDrafterBlockSize   = 6;
    static constexpr int kDrafterMaskTokenId = 154821;

    // Vocab & context
    static constexpr int kVocab           = 154880;
    static constexpr int kMaxPositionEmbd = 1048576;
    static constexpr int kTP              = TP;

    // Named v0.3.5..v0.5.5 capability traits
    static constexpr bool  kAllowNvfp4Kv        = true;
    static constexpr int   kDefaultKvMode       = 1;
    static constexpr int   kMaxVerifyT          = 8;
    static constexpr int   kBurstMaxT           = 64;
    static constexpr int   kSarathiDefaultTau   = 128;
    static constexpr int   kAttnSplits          = 16;
    static constexpr int   kPfChunkMax          = 4096;
    static constexpr bool  kAllowAuxDraftStream = false; // GUARDRAILS §3.19
    static constexpr bool  kUseS50Fast35BPath   = false;
    static constexpr int   kPleUringCount       = 0;
    static constexpr float kDefaultDf2ConfThresh = 0.45f;

    // Derived per-rank geometry
    static constexpr int kLocExp           = kNExperts / kTP;        // 144 (TP2) / 288 (TP1)
    static constexpr int kLocVHeads        = 0;
    static constexpr int kLocKdaHeads      = kKdaHeads / kTP;        // 32  (TP2) / 64  (TP1)
    static constexpr int kLocQHeads        = kQsaQHeads / kTP;       // 32  (TP2) / 64  (TP1)
    static constexpr int kLocKvHeads       = 1;
    static constexpr int kHeadRowsLoc      = kVocab / kTP;           // 77440 (TP2)
    static constexpr int kArBlocks         = kEmbd / 8;              // 512
    static constexpr int kArGroups         = 16;
    static constexpr int kArBlocksPerGroup = kArBlocks / kArGroups;  // 32
    static constexpr int kMaxCold          = (kMaxVerifyT * kTopK < kLocExp) ? (kMaxVerifyT * kTopK) : kLocExp;
    using LocalExpIdxT = std::conditional_t<(kLocExp <= 256), uint8_t, uint16_t>;

    static constexpr bool is_mla_layer(int L) {
        return (L >= 3) && ((L % 4) == 3) && (L < 44);
    }

    static constexpr std::array<LayerDesc, kLayers> kLayerTable = []() {
        std::array<LayerDesc, kLayers> t{};
        int8_t gkv = 0, rec = 0, moe = 0;
        for (int L = 0; L < kLayers; ++L) {
            const bool mla = is_mla_layer(L);
            LayerDesc d{};
            d.attn           = mla ? AttnKind::kMlaSparse : AttnKind::kKda;
            d.ffn            = (L < kFirstDenseLayers) ? FfnKind::kDenseSwiGlu : FfnKind::kStandardMoE;
            d.index_role     = mla ? IndexRole::kFullOwner : IndexRole::kNone;
            d.global_kv_slot = mla ? gkv : (int8_t)-1;
            d.idx_cache_slot = mla ? gkv++ : (int8_t)-1;
            d.swa_kv_slot    = -1;
            d.recurrent_slot = mla ? (int8_t)-1 : rec++;
            d.engram_slot    = -1;
            d.moe_slot       = (L < kFirstDenseLayers) ? (int8_t)-1 : moe++;
            d.kv_owner_layer = -1;
            d.is_encoder     = false;
            d.has_rope       = false; // KDA has no RoPE; MLA is NoPE (indexer handles its own interleaved RoPE)
            d.compress_ratio = 0;
            t[(size_t)L]     = d;
        }
        return t;
    }();
    static constexpr LayerDesc layer_desc(int L) { return kLayerTable[(size_t)L]; }
    static constexpr int  global_kv_slot(int L)  { return kLayerTable[(size_t)L].global_kv_slot; }
    static constexpr int  swa_kv_slot(int)       { return -1; }
    static constexpr int  recurrent_slot(int L)  { return kLayerTable[(size_t)L].recurrent_slot; }
    static constexpr int  engram_slot(int)       { return -1; }
    static constexpr bool layer_is_moe(int L)    { return kLayerTable[(size_t)L].moe_slot >= 0; }

    static_assert(kEmbd % 512 == 0 && kVocab % kTP == 0 && kNExperts % kTP == 0 && kQsaQHeads % kTP == 0 && kKdaHeads % kTP == 0);
    static_assert(kFirstDenseLayers == 3 && kMoeLayers == 42);
    static_assert(kQkNopeDim == 256 && kVHeadDim == 256 && kIdxHeads == 32 && kIdxPoolStride == 4);
    static_assert(detail::count_global_kv(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_idx_owners(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_recurrent(kLayerTable) == kRecurrentLayers);
    static_assert(detail::count_moe(kLayerTable) == kMoeLayers);
    static_assert(detail::count_ffn_kind(kLayerTable, FfnKind::kDenseSwiGlu) == kFirstDenseLayers);
    static_assert(detail::validate_index_cache_deps(kLayerTable));
};

// ============================================================================
// 7. DeepSeek-V4.1-Flash-1214 (Priority 3: 748B = 552B backbone + 196.6B Engram, 8B PF / 16B dec)
//    40L CED (prune @ L20): L0..1 pure SWA-128 (ratio=0), L2..19 enc ratio=2, L20..39 dec ratio=1;
//    4 global KV owners [2,8,14,20] (3 enc 2x + 1 dec 1x = 890 B/tok FP4 global KV);
//    8 index owners [2,8,14,20,24,28,32,36] (32x128, topk=512 + L20 2048x8 block filter);
//    64Q/1KV D=512, q_lora=1280, o_groups=8 x o_lora=1024, attn_sinks, derope, YaRN 16x/160k;
//    rms_norm_eps=1e-20; 0 dense + 40 MoE (384/6+1, inter=2304, sqrtsoftplus, scale=1.5,
//    swiglu_limit=10.0, dual VL bias, native MXFP4); Single-Pass mHC; Engram [1,14] 4-gram no-conv; DSpark.
// ============================================================================
template <int TP = 2>
struct DeepSeekV41FlashSpecT {
    static_assert(TP == 1 || TP == 2, "DeepSeekV41FlashSpecT supports TP=1 or TP=2");

    static constexpr ModelFamily     kFamily          = ModelFamily::kDeepSeekV41Flash;
    static constexpr AttnPatternKind kAttnPattern     = AttnPatternKind::kCedCsa2Swa;
    static constexpr ResidualKind    kResidualKind    = ResidualKind::kSinglePassMHC;
    static constexpr KvLayoutKind    kKvLayoutKind    = KvLayoutKind::kCsa2Compressed;
    static constexpr MemoryAugKind   kMemoryAugKind   = MemoryAugKind::kEngram;
    static constexpr EngramKind      kEngramKind      = EngramKind::kDeepSeek41Ngram4NoConv;
    static constexpr DrafterKind     kDrafterKind     = DrafterKind::kDSpark;
    static constexpr RouterActKind   kRouterActKind   = RouterActKind::kSqrtSoftplusBiasTopK;
    static constexpr VisionKind      kVisionKind      = VisionKind::kDeepSeek41V;
    static constexpr RopeKind        kRopeKind        = RopeKind::kNorm;  // Audit Catch #10: NORM adjacent pairs (4/4 upstream verified)
    static constexpr RopeKind        kDrafterRopeKind = RopeKind::kNorm;  // Audit Catch #10: DSpark also uses NORM adjacent pairs

    // Feature booleans & transforms (ALL 10 audit catches applied!)
    static constexpr bool  kHasGdn               = false;
    static constexpr bool  kHasPle               = false;
    static constexpr bool  kHasQsaIndexer        = true;
    static constexpr bool  kHasAttnOutputGate    = false;
    static constexpr bool  kHasPostSublayerNorm  = false;
    static constexpr bool  kHasInputEmbdNorm     = false;
    static constexpr bool  kHasLearnableAttnSink = true;   // attn_sinks [64]
    static constexpr bool  kHasOutputDeRope      = true;   // inverse RoPE (derope) on attention output
    static constexpr bool  kHasDynamicVocab      = true;
    static constexpr float kQkScaleFactor        = 1.0f;
    static constexpr float kOutputMultiplier     = 1.0f;
    static constexpr float kFinalLogitSoftcap    = 0.0f;

    // Layer stack (40L CED: L0..19 encoder, L20..39 decoder; prune after L20!)
    static constexpr int  kLayers           = 40;
    static constexpr int  kEncoderLayers    = 20;
    static constexpr int  kDecoderLayers    = 20;
    static constexpr int  kCedPruneLayerId  = 20;   // Prune tokens outside trailing SWA(128) after L20!
    static constexpr int  kGdnLayers        = 0;
    static constexpr int  kQsaLayers        = 4;    // 4 global KV owners [2, 8, 14, 20]
    static constexpr int  kGlobalKvLayers   = 4;    // [2, 8, 14] ratio=2 enc + [20] ratio=1 dec!
    static constexpr int  kSwaLayers        = 40;   // L0..1 pure SWA-128 + L2..39 hybrid CSA2/SWA-128
    static constexpr int  kSwaWindow        = 128;
    static constexpr int  kSwaRingCap       = detail::next_pow2_ge(kSwaWindow + 64); // 256
    static constexpr bool kSwaBoundedReplay = true; // 0 B SWA persisted to SSD
    static constexpr int  kRecurrentLayers  = 0;
    static constexpr int  kEngramLayers     = 2;    // [1, 14] (196.6B total)
    static constexpr int  kFirstDenseLayers = 0;    // ALL 40 layers are MoE!
    static constexpr int  kMoeLayers        = 40;

    // Residual / Single-Pass mHC & RoPE / YaRN (1e-20 rms_norm_eps!)
    static constexpr int   kEmbd            = 5120;
    static constexpr int   kHc              = 4;
    static constexpr int   kD               = kEmbd * kHc;  // 20480
    static constexpr int   kLR              = 0;
    static constexpr int   kSinkhornIters   = 20;
    static constexpr float kRmsEps          = 1e-20f;       // Verified config.json rms_norm_eps = 1e-20!
    static constexpr float kPostNormEps     = 1e-20f;
    static constexpr float kIdxNormEps      = 1e-20f;
    static constexpr float kHcEps           = 1e-6f;
    static constexpr float kHcMagnitude     = 2.0f;
    static constexpr float kRopeBase        = 160000.0f;    // Compressed CSA2 compress_rope_theta = 160k + YaRN 16x
    static constexpr float kRopeBaseSwa     = 10000.0f;     // Raw SWA rope_theta = 10k (unscaled)
    static constexpr int   kRopeDim         = 64;
    static constexpr float kYarnFactor      = 16.0f;
    static constexpr int   kYarnOrigCtx     = 65536;
    static constexpr float kYarnBetaFast    = 32.0f;
    static constexpr float kYarnBetaSlow    = 1.0f;
    static constexpr bool  kUsesMrope       = false;
    static constexpr int   kMropeSection[3] = {0, 0, 0};

    // MoE (40L: 384/6+1, inter=2304, sqrtsoftplus, routed_scale=1.5, swiglu_limit=10.0, dual VL bias, native MXFP4)
    static constexpr bool  kIsMoe                  = true;
    static constexpr bool  kHasLatentMoE           = false;
    static constexpr bool  kHasSharedExpert        = true;
    static constexpr bool  kShortcutMoePos1        = false;
    static constexpr bool  kUsesNativeMxfp4Experts = true;  // Native MXFP4 routed experts!
    static constexpr bool  kHasDualVlRouterBias    = true;  // exp_probs_b + exp_probs_b_vl
    static constexpr int   kMoeInputDim            = kEmbd; // 5120
    static constexpr int   kLatentDim              = 0;
    static constexpr int   kFfn                    = 2304;  // Fixed from 2048 -> 2304!
    static constexpr int   kMoeFfn                 = 2304;
    static constexpr int   kSharedFfn              = 2304;
    static constexpr int   kDenseFfn               = 0;
    static constexpr int   kNExperts               = 384;
    static constexpr int   kTopK                   = 6;
    static constexpr float kSwiGluLimit            = 10.0f;
    static constexpr float kRelu2ClampLimit        = 0.0f;
    static constexpr float kRoutedScalingFactor    = 1.5f;

    // CSA2 Attention (64Q / 1KV, D=512, q_lora=1280, o_groups=8 x o_lora=1024, sinks, derope)
    static constexpr int  kQsaQHeads         = 64;
    static constexpr int  kSwaQHeads         = 64;
    static constexpr int  kQsaKvHeads        = 1;
    static constexpr int  kQsaHeadDim        = 512;
    static constexpr int  kQLoraRank         = 1280;
    static constexpr int  kKvLoraRank        = 512;  // Unified K == V 512-dim head
    static constexpr int  kQkNopeDim         = 448;
    static constexpr int  kQkRopeDim         = 64;
    static constexpr int  kVHeadDim          = 512;
    static constexpr int  kOGroupCount       = 8;
    static constexpr int  kOLoraRank         = 1024;

    // 8 Index Owners ([2,8,14,20,24,28,32,36], 32x128, topk=512 + L20 2048x8 candidate block filter!)
    static constexpr int  kIdxHeads          = 32;
    static constexpr int  kIdxDim            = 128;
    static constexpr int  kIdxTopK           = 512;  // Fixed from 2048 -> 512!
    static constexpr int  kIdxWidth          = 512;
    static constexpr int  kIdxCacheSlots     = 8;    // 8 index owners!
    static constexpr int  kIdxPoolStride     = 1;
    static constexpr bool kIdxPoolSelectTail = false;
    static constexpr int  kIdxBlockStride    = 8;    // L20 candidate block size = 8
    static constexpr int  kCandSourceLayer   = 20;
    static constexpr int  kCandTopKBlocks    = 2048; // 2048 x 8 = 16,384 compressed positions
    static constexpr int  kCandBlockSize     = 8;

    // Engram conditional memory (196.6B across [1, 14], 2/3/4-gram = 24 cols, head_dim=256, NO conv1d!)
    static constexpr float kEngramEps             = 1e-20f;
    static constexpr int   kEngramHeadDim         = 256;
    static constexpr int   kEngramMaxOrder        = 4;      // 2, 3, 4-gram!
    static constexpr int   kEngramHashHeads       = 8;
    static constexpr int   kEngramColsPerLayer    = 24;     // 3 * 8 = 24 cols (6144 concat dim)
    static constexpr int   kEngramCompressedVocab = 99092;
    static constexpr int   kEngramSeedStride      = 0;      // Explicit per-layer uint64 multipliers in GGUF
    static constexpr int   kEngramPadTokenId      = 2;
    static constexpr int   kEngramConvKernel      = 0;      // NO conv1d in DeepSeek-V4.1-Flash!
    static constexpr int   kEngramConvDilation    = 0;

    // Built-in DSpark drafter (3L SWA-128 128/3 MXFP4 MoE, B=5, noise=128799, markov=256)
    static constexpr int kDrafterLayers      = 3;
    static constexpr int kDrafterBlockSize   = 5;
    static constexpr int kDrafterMaskTokenId = 128799;

    // Vocab & context
    static constexpr int kVocab           = 129280;
    static constexpr int kMaxPositionEmbd = 1048576;
    static constexpr int kTP              = TP;

    // Named v0.3.5..v0.5.5 capability traits (native FP4 global KV even with kEmbd == 5120!)
    static constexpr bool  kAllowNvfp4Kv        = true;
    static constexpr int   kDefaultKvMode       = 2;     // Native FP4 global KV (890 B/tok)
    static constexpr int   kMaxVerifyT          = 8;
    static constexpr int   kBurstMaxT           = 64;
    static constexpr int   kSarathiDefaultTau   = 128;
    static constexpr int   kAttnSplits          = 16;
    static constexpr int   kPfChunkMax          = 4096;
    static constexpr bool  kAllowAuxDraftStream = false; // GUARDRAILS §3.19
    static constexpr bool  kUseS50Fast35BPath   = false;
    static constexpr int   kPleUringCount       = 4;     // Async Engram io_uring prefetch
    static constexpr int   kPleLayer            = -1;
    static constexpr int   kQsaInterval         = 0;
    static constexpr float kDefaultDf2ConfThresh = 0.45f;

    // Derived per-rank geometry
    static constexpr int kLocExp           = kNExperts / kTP;        // 192 (TP2) / 384 (TP1)
    static constexpr int kLocVHeads        = 0;
    static constexpr int kLocQkHeads       = 1;                      // compat non-zero stub (kHasGdn == false)
    static constexpr int kGdnQkHeads       = 1;
    static constexpr int kGdnVHeads        = 1;
    static constexpr int kGdnHeadDim       = 128;
    static constexpr int kGdnVPerQk        = 1;
    static constexpr int kLocQHeads        = kQsaQHeads / kTP;       // 32  (TP2) / 64  (TP1)
    static constexpr int kLocKvHeads       = 1;
    static constexpr int kGqaRatio         = kLocQHeads / kLocKvHeads; // 32 (TP2) / 64 (TP1)
    static constexpr int kGdnQkvLoc        = 128;                    // compat non-zero stub (kHasGdn == false)
    static constexpr int kGdnGateLoc       = 128;                    // compat non-zero stub (kHasGdn == false)
    static constexpr int kQsaQLoc          = kLocQHeads * kQsaHeadDim; // 16384 (TP2) / 32768 (TP1)
    static constexpr int kQsaOutKLoc       = kLocQHeads * kQsaHeadDim; // 16384 (TP2) / 32768 (TP1)
    static constexpr int kShLoc            = kSharedFfn / kTP;       // 1152 (TP2) / 2304 (TP1)
    static constexpr int kHeadRowsLoc      = kVocab / kTP;           // 64640 (TP2)
    static constexpr int kArBlocks         = kEmbd / 8;              // 640
    static constexpr int kArGroups         = 16;
    static constexpr int kArBlocksPerGroup = kArBlocks / kArGroups;  // 40
    static constexpr int kArF4PerGroup     = (kEmbd / 4) / kArGroups;// 80
    static constexpr int kFfnSubBlocks     = kFfn / 32;              // 72
    static constexpr int kEmbdSubBlocks    = kEmbd / 32;             // 160
    static constexpr int kDSubBlocks       = kD / 32;                // 640
    static constexpr int kLrSubBlocks      = 0;
    static constexpr int kHcDownBlocksPerW = kDSubBlocks / 8;        // 80
    static constexpr int kHcDownIters      = 0;
    static constexpr int kHcRmsIters       = kEmbd / 256;            // 20
    static constexpr int kGdnAbIters4      = kEmbd / 512;            // 10
    static constexpr int kGdnStateSplits   = 1;
    static constexpr int kExpertMatBytesQ2 = kFfn * (kMoeInputDim / 4 + (kMoeInputDim / 64) * 2);
    static constexpr int kExpertBytesQ2    = 2 * kExpertMatBytesQ2;
    static constexpr int kMaxCold          = (kMaxVerifyT * kTopK < kLocExp) ? (kMaxVerifyT * kTopK) : kLocExp;
    using LocalExpIdxT = std::conditional_t<(kLocExp <= 256), uint8_t, uint16_t>;

    static constexpr bool is_kv_owner(int L) {
        return L == 2 || L == 8 || L == 14 || L == 20;
    }
    static constexpr bool is_idx_owner(int L) {
        return L == 2 || L == 8 || L == 14 || L == 20 || L == 24 || L == 28 || L == 32 || L == 36;
    }
    static constexpr int8_t engram_slot_of(int L) {
        if (L == 1)  return 0;
        if (L == 14) return 1;
        return -1;
    }

    static constexpr std::array<LayerDesc, kLayers> kLayerTable = []() {
        // Exact schedule verified from deepseek-ai/DeepSeek-V4.1-Flash-1214 config.json & deepseek41.cpp:31-66:
        //   L0..1  : pure SWA-128 (compress_ratio=0)
        //   L2..19 : encoder (compress_ratio=2), KV+Idx owners at [2, 8, 14]
        //   L20..39: decoder (compress_ratio=1), KV+Idx+Cand owner at [20], Reindex owners at [24, 28, 32, 36]
        std::array<LayerDesc, kLayers> t{};
        int8_t gkv = 0, ic = 0;
        int8_t cur_kv_slot = -1, cur_kv_owner = -1, cur_ic_slot = -1;
        for (int L = 0; L < kLayers; ++L) {
            LayerDesc d{};
            d.is_encoder     = (L < kEncoderLayers);
            d.ffn            = FfnKind::kStandardMoE; // ALL 40 layers are MoE!
            d.swa_kv_slot    = (int8_t)L;
            d.recurrent_slot = -1;
            d.engram_slot    = engram_slot_of(L);
            d.moe_slot       = (int8_t)L;
            d.has_rope       = true;
            if (L < 2) {
                d.attn           = AttnKind::kSwaGqa;
                d.index_role     = IndexRole::kNone;
                d.global_kv_slot = -1;
                d.idx_cache_slot = -1;
                d.kv_owner_layer = -1;
                d.compress_ratio = 0;
            } else {
                d.compress_ratio = (L < kEncoderLayers) ? (uint8_t)2 : (uint8_t)1;
                const bool kv_own  = is_kv_owner(L);
                const bool idx_own = is_idx_owner(L);
                if (kv_own) {
                    d.attn           = AttnKind::kCsa2Full;
                    d.index_role     = IndexRole::kFullOwner;
                    cur_kv_slot      = gkv++;
                    cur_kv_owner     = (int8_t)L;
                    cur_ic_slot      = ic++;
                    d.global_kv_slot = cur_kv_slot;
                    d.kv_owner_layer = -1; // self-owner
                    d.idx_cache_slot = cur_ic_slot;
                } else if (idx_own) {
                    d.attn           = AttnKind::kCsa2Reindex;
                    d.index_role     = IndexRole::kFullOwner;
                    cur_ic_slot      = ic++;
                    d.global_kv_slot = cur_kv_slot;
                    d.kv_owner_layer = cur_kv_owner;
                    d.idx_cache_slot = cur_ic_slot;
                } else {
                    d.attn           = AttnKind::kCsa2Reuse;
                    d.index_role     = IndexRole::kSharedConsumer;
                    d.global_kv_slot = cur_kv_slot;
                    d.kv_owner_layer = cur_kv_owner;
                    d.idx_cache_slot = cur_ic_slot;
                }
            }
            t[(size_t)L] = d;
        }
        return t;
    }();
    static constexpr LayerDesc layer_desc(int L) { return kLayerTable[(size_t)L]; }
    static constexpr int  global_kv_slot(int L)  { return kLayerTable[(size_t)L].global_kv_slot; }
    static constexpr int  swa_kv_slot(int L)     { return kLayerTable[(size_t)L].swa_kv_slot; }
    static constexpr int  recurrent_slot(int)    { return -1; }
    static constexpr int  engram_slot(int L)     { return kLayerTable[(size_t)L].engram_slot; }
    static constexpr bool layer_is_moe(int L)    { return kLayerTable[(size_t)L].moe_slot >= 0; }

    static_assert(kEmbd % 512 == 0 && kVocab % kTP == 0 && kNExperts % kTP == 0 && kQsaQHeads % kTP == 0);
    static_assert(kRopeKind == RopeKind::kNorm && kDrafterRopeKind == RopeKind::kNorm);
    static_assert(kFirstDenseLayers == 0 && kMoeLayers == 40 && kFfn == 2304);
    static_assert(kGlobalKvLayers == 4 && kIdxCacheSlots == 8 && kIdxTopK == 512);
    static_assert(detail::count_global_kv(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_global_kv_owners(kLayerTable) == kGlobalKvLayers);
    static_assert(detail::count_idx_owners(kLayerTable) == kIdxCacheSlots);
    static_assert(detail::count_attn_kind(kLayerTable, AttnKind::kSwaGqa) == 2);
    static_assert(detail::count_attn_kind(kLayerTable, AttnKind::kCsa2Full) == 4);
    static_assert(detail::count_attn_kind(kLayerTable, AttnKind::kCsa2Reindex) == 4);
    static_assert(detail::count_attn_kind(kLayerTable, AttnKind::kCsa2Reuse) == 30);
    static_assert(detail::count_swa(kLayerTable) == kSwaLayers);
    static_assert(detail::count_engram(kLayerTable) == kEngramLayers);
    static_assert(detail::count_moe(kLayerTable) == kMoeLayers);
    static_assert(detail::validate_index_cache_deps(kLayerTable));
    static_assert(detail::validate_kv_owner_deps(kLayerTable));
};

// ============================================================================
// Compile-Time Spec Selection & Legacy Aliases (100% src/common/model_spec.hpp compat)
// ============================================================================
#ifndef GX_MODEL_TP
#define GX_MODEL_TP 2
#endif

using Qwen4_35B_TP1_Spec        = Qwen4_35B_SpecT<1>;
using Qwen4_35B_TP2_Spec        = Qwen4_35B_SpecT<2>;
using Qwen4_35B_Spec            = Qwen4_35B_SpecT<GX_MODEL_TP>;
using MuseGlimmer15_TP1_Spec    = MuseGlimmer15SpecT<1>;
using MuseGlimmer15_TP2_Spec    = MuseGlimmer15SpecT<2>;
using NemoChonk95B_TP1_Spec     = NemoChonk95BSpecT<1>;
using NemoChonk95B_TP2_Spec     = NemoChonk95BSpecT<2>;
using Hy41Flash_TP1_Spec        = Hy41FlashSpecT<1>;
using Hy41Flash_TP2_Spec        = Hy41FlashSpecT<2>;
using Glm53Flash_TP1_Spec       = Glm53FlashSpecT<1>;
using Glm53Flash_TP2_Spec       = Glm53FlashSpecT<2>;
using DeepSeekV41Flash_TP1_Spec = DeepSeekV41FlashSpecT<1>;
using DeepSeekV41Flash_TP2_Spec = DeepSeekV41FlashSpecT<2>;

#ifndef GX_MODEL_SPEC
#define GX_MODEL_SPEC QfnSpec
#endif

using ActiveSpec = GX_MODEL_SPEC;

// Compile-time family detector for dead-kernel exclusion (zero MoE/GDN/HC/PLE bloat on dense specs)
#define GX_SPEC_CAT2_(a, b) a##b
#define GX_SPEC_CAT_(a, b)  GX_SPEC_CAT2_(a, b)
#define GX_SPEC_IS_GLIMMER15_MuseGlimmer15_TP2_Spec 1
#define GX_SPEC_IS_GLIMMER15_MuseGlimmer15_TP1_Spec 1
#define GX_ACTIVE_IS_GLIMMER15 GX_SPEC_CAT_(GX_SPEC_IS_GLIMMER15_, GX_MODEL_SPEC)
#define GX_SPEC_IS_HY41_Hy41Flash_TP2_Spec 1
#define GX_SPEC_IS_HY41_Hy41Flash_TP1_Spec 1
#define GX_ACTIVE_IS_HY41 GX_SPEC_CAT_(GX_SPEC_IS_HY41_, GX_MODEL_SPEC)

// Compile-time upper bounds for device-global per-head completion counters so templated
// kernels can be instantiated for any Spec (including TP=1 64-head SWA/KDA/MLA specs).
static constexpr int kMaxLocVHeads = 64;
static constexpr int kMaxLocQHeads = 64;
static_assert(ActiveSpec::kLocVHeads <= kMaxLocVHeads, "ActiveSpec::kLocVHeads exceeds kMaxLocVHeads");
static_assert(ActiveSpec::kLocQHeads <= kMaxLocQHeads, "ActiveSpec::kLocQHeads exceeds kMaxLocQHeads");

// Overflow-VRAM sentinel base for LayerAddr::ex_loc[li]: 256 when kLocExp <= 256 (100% bit-identical
// ISA on Qfn_TP2_Spec / Qwen4_35B), 512 when kLocExp > 256 (Qfn_TP1_Spec / 512E TP=1) so base
// slots 0..kLocExp-1 never collide with borrowed overflow slots.
static constexpr int kExOvfBase = (ActiveSpec::kLocExp > 256) ? 512 : 256;
static_assert(ActiveSpec::kLocExp <= kExOvfBase, "ActiveSpec::kLocExp must fit below kExOvfBase");

// ============================================================================
// Portable Host CPU Topology, Pinning & RDNA3 CU Helpers (verbatim v0.3.5)
// ============================================================================
inline std::atomic<int>& cli_threads_storage() {
    static std::atomic<int> v{0};
    return v;
}

inline void set_cli_threads(int n) {
    cli_threads_storage().store(n > 0 ? n : 0, std::memory_order_relaxed);
}

inline int cli_threads() {
    return cli_threads_storage().load(std::memory_order_relaxed);
}

inline int host_logical_cpus() {
    static const int n = []() {
        int c = 0;
#if defined(_SC_NPROCESSORS_ONLN)
        long sc = ::sysconf(_SC_NPROCESSORS_ONLN);
        if (sc > 0 && sc <= 4096) c = (int)sc;
#endif
        if (c <= 0) c = (int)std::thread::hardware_concurrency();
        return (c > 0) ? c : 4;
    }();
    return n;
}

inline const std::vector<int>& host_phys_core_cpus() {
    static const std::vector<int> cpus = []() {
        std::vector<int> c_out;
#if defined(__linux__)
        for (int c = 0; c < 4096; ++c) {
            char path[160];
            std::snprintf(path, sizeof(path),
                          "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c);
            FILE* f = std::fopen(path, "r");
            if (!f) {
                if (c > 0) break;
                continue;
            }
            char buf[256] = {0};
            if (!std::fgets(buf, sizeof(buf), f)) buf[0] = 0;
            std::fclose(f);
            int mn = 1 << 30;
            for (char* p = buf; *p;) {
                while (*p && (*p < '0' || *p > '9')) ++p;
                if (!*p) break;
                const int v = std::atoi(p);
                if (v < mn) mn = v;
                while (*p >= '0' && *p <= '9') ++p;
            }
            if (mn != c) continue;
            c_out.push_back(c);
            if (c_out.size() >= 256) break;
        }
#endif
        if (c_out.empty()) {
            const int hc = host_logical_cpus();
            const int np = (hc >= 2) ? (hc / 2) : hc;
            for (int c = 0; c < np; ++c) c_out.push_back(c);
        }
        return c_out;
    }();
    return cpus;
}

inline int host_physical_cores() {
    const int n = (int)host_phys_core_cpus().size();
    return (n > 0) ? n : 1;
}

inline int default_host_threads() {
    const int ov = cli_threads();
    if (ov > 0) return ov;
    int nt = host_physical_cores();
    if (nt < 1) nt = 1;
    if (nt > 64) nt = 64;
    return nt;
}

inline std::atomic<int>& cli_cpu_moe_skip_core0_storage() {
    static std::atomic<int> v{-1};  // -1 = unset, 0 = false, 1 = true
    return v;
}

inline void set_cli_cpu_moe_skip_core0(bool enable) {
    cli_cpu_moe_skip_core0_storage().store(enable ? 1 : 0, std::memory_order_relaxed);
}

inline bool cpu_moe_skip_core0_enabled() {
    const int cv = cli_cpu_moe_skip_core0_storage().load(std::memory_order_relaxed);
    if (cv >= 0) return cv != 0;
    const char* e = std::getenv("GX_CPU_MOE_SKIP_CORE0");
    if (e && *e) return std::atoi(e) != 0;
    return false;
}

inline std::vector<int> parse_cpu_list_spec(const char* spec, int max_cpus) {
    std::vector<int> out;
    if (!spec || !*spec || max_cpus <= 0) return out;
    auto push_unique = [&](int c) {
        if (c < 0 || c >= max_cpus) return;
        if (std::find(out.begin(), out.end(), c) == out.end()) out.push_back(c);
    };
    const char* p = spec;
    while (*p) {
        while (*p == ' ' || *p == ',' || *p == '\t') ++p;
        if (!*p) break;
        if (*p < '0' || *p > '9') {
            while (*p && *p != ',') ++p;
            continue;
        }
        char* end1 = nullptr;
        const long a = std::strtol(p, &end1, 10);
        p = end1;
        while (*p == ' ' || *p == '\t') ++p;
        if (*p == '-') {
            ++p;
            while (*p == ' ' || *p == '\t') ++p;
            if (*p >= '0' && *p <= '9') {
                char* end2 = nullptr;
                const long b = std::strtol(p, &end2, 10);
                p = end2;
                if (a <= b) {
                    for (long c = a; c <= b && out.size() < 256; ++c) push_unique((int)c);
                } else {
                    for (long c = a; c >= b && out.size() < 256; --c) push_unique((int)c);
                }
            }
        } else {
            push_unique((int)a);
        }
        while (*p && *p != ',') ++p;
    }
    return out;
}

inline std::vector<int> host_cpu_moe_cores() {
    const int max_cpus = host_logical_cpus();
    if (const char* ev = std::getenv("GX_CPU_MOE_CORES")) {
        if (*ev) {
            std::vector<int> custom = parse_cpu_list_spec(ev, max_cpus);
            if (!custom.empty()) return custom;
        }
    }
    const std::vector<int>& phys = host_phys_core_cpus();
    if (cpu_moe_skip_core0_enabled() && phys.size() >= 4) {
        std::vector<int> sub;
        sub.reserve(phys.size() - 1);
        for (size_t i = 1; i < phys.size(); ++i) sub.push_back(phys[i]);
        if (!sub.empty()) return sub;
    }
    return phys;
}

inline int host_core0_cpu() {
    const std::vector<int>& phys = host_phys_core_cpus();
    return phys.empty() ? 0 : phys[0];
}

inline bool cpu_moe_core0_is_isolated() {
    const std::vector<int>& phys = host_phys_core_cpus();
    if (phys.size() < 4) return false;
    const int c0 = phys[0];
    const std::vector<int> moe_cores = host_cpu_moe_cores();
    return std::find(moe_cores.begin(), moe_cores.end(), c0) == moe_cores.end();
}

inline int host_aux_service_cpu() {
    const int c0 = host_core0_cpu();
    if (cpu_moe_core0_is_isolated()) return c0;
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    char path[160];
    std::snprintf(path, sizeof(path),
                  "/sys/devices/system/cpu/cpu%d/topology/thread_siblings_list", c0);
    if (FILE* f = std::fopen(path, "r")) {
        char buf[256] = {0};
        if (std::fgets(buf, sizeof(buf), f)) {
            const std::vector<int> sibs = parse_cpu_list_spec(buf, host_logical_cpus());
            const std::vector<int> moe_cores = host_cpu_moe_cores();
            for (int sc : sibs) {
                if (sc != c0 &&
                    std::find(moe_cores.begin(), moe_cores.end(), sc) == moe_cores.end()) {
                    std::fclose(f);
                    return sc;
                }
            }
        }
        std::fclose(f);
    }
#endif
    return c0;
}

inline void pin_thread_to_cpu(int cpu_id) {
#if defined(__linux__) && !defined(__HIP_DEVICE_COMPILE__)
    const char* np = std::getenv("GX_CPU_NO_PIN");
    if (np && np[0] == '1') return;
    if (cpu_id < 0 || cpu_id >= CPU_SETSIZE) return;
    cpu_set_t cs;
    CPU_ZERO(&cs);
    CPU_SET(cpu_id, &cs);
    (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
#else
    (void)cpu_id;
#endif
}

inline void pin_aux_thread_if_isolated() {
    if (cpu_moe_core0_is_isolated()) pin_thread_to_cpu(host_core0_cpu());
}

inline void pin_session_writer_thread() {
    pin_thread_to_cpu(host_aux_service_cpu());
}

#if defined(__HIPCC__)
inline int rdna3_cu_count(int dev = -1) {
    static std::atomic<int> cache[16] = {};
    if (dev < 0) {
        if (hipGetDevice(&dev) != hipSuccess || dev < 0) dev = 0;
    }
    if (dev >= 0 && dev < 16) {
        const int c = cache[dev].load(std::memory_order_relaxed);
        if (c > 0) return c;
    }
    int mp = 0;
    if (hipDeviceGetAttribute(&mp, hipDeviceAttributeMultiprocessorCount, dev) != hipSuccess ||
        mp <= 0) {
        mp = 48;
    }
    int cu = (mp <= 64) ? (mp * 2) : mp;
    if (cu < 16) cu = 16;
    if (dev >= 0 && dev < 16) cache[dev].store(cu, std::memory_order_relaxed);
    return cu;
}
#endif

}  // namespace gx
