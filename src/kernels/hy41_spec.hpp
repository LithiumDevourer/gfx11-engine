// hy41_spec.hpp — Hy4.1-Flash ("hy_v4_flash") Runtime Descriptors, Per-Layer Shapes & Card Runtime.
//
// Strictly outside `gx::tp2::Args` (preserving `sizeof(gx::tp2::Args) == 1120 && alignof == 8`!).
// Ground truth (`tencent/Hy4.1-flash`, `llama.cpp` `hy-v4-flash.cpp`, `v060_hy41_blueprint.md`):
//   - 42L = 12 Sparse MLA (32H, theta=1e7, kpool=4 511+1 pools) + 30 SWA-512 MLA (64H, theta=1e4, ring_cap=1024)
//   - Both Sparse & SWA MLA carry elementwise `attn_gate`, learnable `attn_sinks`, and sandwich norms (`1e-5f`)
//   - 4-stream `iHC` (`H_res = I_4`, `hc_eps = 1e-6f`, `mag = 2.0f`) + dynamic `hc_head` collapse
//   - L0 Dense SwiGLU (`13824`, UNCLAMPED) + L1..41 `LatentMoE` (`E=512, k=16+1`, `latent=1536`,
//     `routed_scale = 3.998f`, routed-only `swiglu_limit = 10.0f`, shared `1536` UNCLAMPED!)
//   - 4x No-Conv Engram at 0-based `[1, 11, 21, 31]` (`660,006,416` rows, default `IQ4_NL` 54 B/row,
//     lazy `io_uring` `O_DIRECT`, `0 B` GPU-pinned cold RAM)
//   - Built-in `hy_v4_next_dfly` v2 `DFly2.1` 5L dense drafter (`B=8`, Card-0 only, 0 B drafter KV,
//     sharing Sparse MLA layers `[25, 29, 33, 37, 41]`, `DICE DIFF == 0`)
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>

#include "common/model_spec.hpp"
#include "kernels/hc4_residual.cuh"
#include "kernels/swa_indexcache_attn.cuh"
#include "kernels/latent_moe_routing.cuh"
#include "loader/engram_store.hpp"

namespace gx {
namespace hy41 {

static constexpr int      kLayers             = 42;
static constexpr int      kGlobalKvLayers     = 12;
static constexpr int      kSwaLayers          = 30;
static constexpr int      kEngramLayers       = 4;
static constexpr int      kMoeLayers          = 41;
static constexpr int      kEmbd               = 3072;
static constexpr int      kHc                 = 4;
static constexpr int      kFlatHcDim          = kEmbd * kHc; // 12288
static constexpr int      kQLoraRank          = 1024;
static constexpr int      kKvLoraRank         = 512;
static constexpr int      kQkNopeDim          = 192;
static constexpr int      kQkRopeDim          = 64;
static constexpr int      kQHeadDim           = 256; // 192 + 64
static constexpr int      kVHeadDim           = 256;
static constexpr int      kMlaKvCellDims      = 576; // 512 + 64
static constexpr int      kSparseQHeads       = 32;
static constexpr int      kSwaQHeads          = 64;
static constexpr int      kSwaWindow          = 512;
static constexpr int      kSwaRingCap         = 1024;
static constexpr int      kIdxHeads           = 16;
static constexpr int      kIdxDim             = 128;
static constexpr int      kIdxPoolStride      = 4;
static constexpr int      kIdxGroupTopK       = 512; // 511 history + 1 active tail pool
static constexpr int      kIdxTopK            = 2048;
static constexpr int      kLatentDim          = 1536;
static constexpr int      kMoeFfn             = 1536;
static constexpr int      kSharedFfn          = 1536;
static constexpr int      kDenseFfn           = 13824;
static constexpr int      kNExperts           = 512;
static constexpr int      kTopK               = 16;
static constexpr int      kVocab              = 120832;
static constexpr int      kMaxVerifyT         = 16;
static constexpr int      kDFly21Layers       = 5;
static constexpr int      kDFly21BlockSize    = 8;
static constexpr int      kDFly21MaskTokenId  = 120009;
static constexpr float    kRmsEps             = 1e-5f;
static constexpr float    kHcEps              = 1e-6f;
static constexpr float    kHcMagnitude        = 2.0f;
static constexpr float    kEngramEps          = 1.1920929e-7f;
static constexpr float    kRopeBaseSparse     = 1e7f;
static constexpr float    kRopeBaseSwa        = 1e4f;
static constexpr float    kRoutedScale        = 3.998f;
static constexpr float    kSwiGluLimit        = 10.0f;

static constexpr int kSparseLayerIds[kGlobalKvLayers] = {
    0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41
};
static constexpr int kEngramLayerIds[kEngramLayers] = {1, 11, 21, 31};
static constexpr int kDFly21TargetLayers[kDFly21Layers] = {25, 29, 33, 37, 41};
static constexpr int kDFly21TargetKvSlots[kDFly21Layers] = {7, 8, 9, 10, 11};

// Per-layer derived geometry (indexed by `Spec::q_heads_of(L)` / `Spec::global_kv_slot(L)`).
struct Hy41LayerShape {
    int   layer           = 0;
    bool  is_sparse       = false;
    bool  is_moe          = false;
    int   global_kv_slot  = -1;
    int   swa_kv_slot     = -1;
    int   engram_slot     = -1;
    int   moe_slot        = -1;
    int   q_heads         = 32;
    int   loc_q_heads     = 16;
    float rope_theta      = kRopeBaseSparse;
    float swiglu_limit    = 0.0f; // 10.0f ONLY for routed experts (L>=1); 0.0f for dense L0 & shared
};

template <typename Spec>
constexpr Hy41LayerShape hy41_layer_shape(int L) {
    Hy41LayerShape s{};
    s.layer          = L;
    s.is_sparse      = (Spec::global_kv_slot(L) >= 0);
    s.is_moe         = Spec::layer_is_moe(L);
    s.global_kv_slot = Spec::global_kv_slot(L);
    s.swa_kv_slot    = Spec::swa_kv_slot(L);
    s.engram_slot    = Spec::engram_slot(L);
    s.moe_slot       = Spec::layer_desc(L).moe_slot;
    s.q_heads        = Spec::q_heads_of(L);
    s.loc_q_heads    = s.q_heads / Spec::kTP;
    s.rope_theta     = s.is_sparse ? Spec::kRopeBase : Spec::kRopeBaseSwa;
    s.swiglu_limit   = s.is_moe ? Spec::kSwiGluLimit : 0.0f;
    return s;
}

// Constant SWA-512 MLA KV VRAM budget per card (invariant up to 1M context):
//   FP16: 30 * 1 * 1024 * 576 * 2 B = 35,389,440 B = 33.75 MiB
//   FP32: 30 * 1 * 1024 * 576 * 4 B = 70,778,880 B = 67.50 MiB
//   INT8: 30 * 1 * 1024 * (576 + 16) B = 18,186,240 B = 17.34 MiB
static constexpr size_t hy41_swa_ring_vram_bytes(size_t elem_bytes = 2) {
    return (size_t)kSwaLayers * (size_t)kSwaRingCap * (size_t)kMlaKvCellDims * elem_bytes;
}

// Exact total table bytes of `per_layer_token_embd.weight [96, 660006416]` for any supported quant.
static constexpr uint64_t hy41_engram_table_bytes(engram::EngramRowQuant q) {
    return engram::kHy41EngramTotalRows * (uint64_t)engram::engram_row_bytes(engram::kHy41EngramHeadDim, q);
}

// Lightweight device matrix handle (raw quantized or FP32 tensor in VRAM).
struct Hy41MatDev {
    const void* ptr       = nullptr;
    uint32_t    ggml_type = 0;  // gx::kT_F32, kT_BF16, kT_Q8_0, kT_IQ4_XS, kT_IQ4_NL, etc.
    int32_t     rows      = 0;  // M (output dim)
    int32_t     cols      = 0;  // K (input dim)

    constexpr bool valid() const { return ptr != nullptr && rows > 0 && cols > 0; }
};

// Device pointers for ONE Hy4.1-Flash transformer layer (0..41), per TP rank.
struct Hy41LayerDev {
    Hy41LayerShape shape{};

    // 4-stream iHC (`hc_{attn,ffn}_{fn[12288,8], base[8], scale[2]}`)
    Hy41MatDev   hc_attn_fn{};      // [8, 12288]
    const float* hc_attn_base  = nullptr; // [8] (0..3 pre, 4..7 post)
    const float* hc_attn_scale = nullptr; // [2] (0 pre, 1 post)
    Hy41MatDev   hc_ffn_fn{};       // [8, 12288]
    const float* hc_ffn_base   = nullptr; // [8]
    const float* hc_ffn_scale  = nullptr; // [2]

    // MLA (32H Sparse -> 16H/card TP=2; 64H SWA -> 32H/card TP=2)
    const float* attn_norm      = nullptr; // [3072] F32
    Hy41MatDev   wq_a{};                   // [1024, 3072] repl
    const float* wq_a_norm      = nullptr; // [1024] F32
    Hy41MatDev   wq_b{};                   // [loc_q_heads * 256, 1024] head-split
    Hy41MatDev   wkv_a{};                  // [576, 3072] repl
    const float* wkv_a_norm     = nullptr; // [512] F32
    Hy41MatDev   wk_b{};                   // [loc_q_heads * 512, 192] head-split (absorbed K)
    Hy41MatDev   wv_b{};                   // [loc_q_heads * 256, 512] head-split (absorbed V)
    Hy41MatDev   attn_gate{};              // [loc_q_heads * 256, 3072] head-split
    const float* attn_sinks     = nullptr; // [loc_q_heads] F32
    Hy41MatDev   wo{};                     // [3072, loc_q_heads * 256] K-split -> AR
    const float* post_attn_norm = nullptr; // [3072] F32

    // Gated kpool=4 Indexer (12 Sparse layers only; replicated on both ranks)
    Hy41MatDev   idx_wk{};                 // [128, 3072]
    const float* idx_k_norm     = nullptr; // [128] F32
    Hy41MatDev   idx_wq_b{};               // [2048, 1024] (16 * 128)
    Hy41MatDev   idx_proj{};               // [16, 3072]
    Hy41MatDev   comp_val{};               // [128, 128]
    Hy41MatDev   comp_gate{};              // [128, 128]
    const float* comp_ape       = nullptr; // [4, 128] F32
    const float* comp_norm      = nullptr; // [128] F32

    // FFN pre/post norms
    const float* ffn_norm       = nullptr; // [3072] F32
    const float* post_ffw_norm  = nullptr; // [3072] F32

    // L=0 Dense FFN (13824 -> 6912/card TP=2, UNCLAMPED SwiGLU!)
    Hy41MatDev   dense_gate{};             // [loc_dense_ffn, 3072]
    Hy41MatDev   dense_up{};               // [loc_dense_ffn, 3072]
    Hy41MatDev   dense_down{};             // [3072, loc_dense_ffn] K-split -> AR

    // L=1..41 LatentMoE (E=512, k=16+1, latent=1536, routed swiglu_limit=10.0f, shared 1536 UNCLAMPED!)
    Hy41MatDev   router_w{};               // [512, 3072] repl
    const float* exp_bias       = nullptr; // [512] F32 repl
    Hy41MatDev   routed_down{};            // [1536, 3072] repl
    Hy41MatDev   routed_up{};              // [3072, 1536] repl
    Hy41MatDev   sh_gate{};                // [1536, 3072] repl (unclamped!)
    Hy41MatDev   sh_up{};                  // [1536, 3072] repl (unclamped!)
    Hy41MatDev   sh_down{};                // [3072, 1536] repl (unclamped!)

    // Tier-1 VRAM routed expert tensors (256 local experts/card TP=2; [1536, 1536] each)
    const void*     ex_gate_base = nullptr;
    const void*     ex_up_base   = nullptr;
    const void*     ex_down_base = nullptr;
    uint32_t        ex_gate_type = 0;
    uint32_t        ex_up_type   = 0;
    uint32_t        ex_down_type = 0;
    size_t          ex_gate_stride = 0;
    size_t          ex_up_stride   = 0;
    size_t          ex_down_stride = 0;
    const uint16_t* ex_map       = nullptr; // [512] Ostinato EP2 map
    const int32_t*  ex_loc       = nullptr; // [kLocExp] >=0 VRAM slot, <0 (~host_slot) Tier-2/3

    // 4x No-Conv Engram Fusion Weights (0-based layers [1, 11, 21, 31], replicated)
    const float* engram_lookup_norm = nullptr; // [16, 96] F32
    Hy41MatDev   engram_kv{};                  // [15360, 1536] (5 * 3072)
    const float* engram_kv_b        = nullptr; // [5, 3072] F32
    const float* engram_gate        = nullptr; // [4, 3072] F32
    const float* engram_pre_gamma   = nullptr; // [3072] F32
    const float* engram_hc_scale    = nullptr; // [4, 3072] F32
};

// Per-card runtime state for Hy4.1-Flash — strictly OUTSIDE `gx::tp2::Args`!
struct Hy41CardRuntime {
    bool initialized = false;
    int  rank        = 0;
    int  tp          = 2;
    int  max_ctx     = 0;
    int  max_t       = kMaxVerifyT;
    int  cur_pos     = 0;
    uint64_t step_id = 0;

    RuntimeVocabLayout vocab_layout{};

    // Model-global weights (device)
    Hy41MatDev   token_embd{};                // [vocab, 3072]
    Hy41MatDev   output_w{};                  // [loc_vocab, 3072]
    const float* output_norm      = nullptr;  // [3072] F32
    const float* output_hc_fn     = nullptr;  // [4, 12288] F32
    const float* output_hc_base   = nullptr;  // [4] F32
    float        output_hc_scale  = 1.0f;

    // 42 layer descriptors
    Hy41LayerDev lay[kLayers]{};

    // Bounded SWA-512 ring KV (30 layers x 1024 x 576, constant VRAM up to 1M ctx)
    swa_ic::SwaRingKvDesc swa_kv{};

    // Global Sparse MLA KV (12 layers x max_ctx x 576)
    float* global_mla_kv = nullptr;

    // kpool=4 Indexer caches (12 Sparse layers)
    swa_ic::KPoolKeyCacheDesc kpool_desc[kGlobalKvLayers]{};
    float*                    kpool_packed_all = nullptr; // [12][max_ctx][256]
    float*                    kpool_pooled_all = nullptr; // [12][max_ctx/4][128]
    swa_ic::IndexCacheEntry*  idx_entries_dev  = nullptr; // [12 * kMaxVerifyT]
    swa_ic::IndexCacheTable   idx_table{};

    // Device scratch activations (sized for max_t <= 16)
    float*   d_X_hc         = nullptr; // [max_t][4][3072]
    float*   d_x_sub        = nullptr; // [max_t][3072]
    float*   d_hc_raw       = nullptr; // [max_t][8]
    hc4::Hc4Coeffs* d_hc_c  = nullptr; // [max_t]
    float*   d_q_a          = nullptr; // [max_t][1024]
    float*   d_q_b          = nullptr; // [max_t][64*256] (sized for worst-case 64H SWA)
    float*   d_q_abs        = nullptr; // [max_t][64*576]
    float*   d_kv_a         = nullptr; // [max_t][576]
    float*   d_o_lat        = nullptr; // [max_t][64*512]
    float*   d_sdpa_out     = nullptr; // [max_t][64*256]
    float*   d_attn_gate    = nullptr; // [max_t][64*256]
    float*   d_wo_out       = nullptr; // [max_t][3072]
    float*   d_idx_q        = nullptr; // [max_t][16*128]
    float*   d_idx_k        = nullptr; // [max_t][128]
    float*   d_idx_iv       = nullptr; // [max_t][128]
    float*   d_idx_ig       = nullptr; // [max_t][128]
    float*   d_idx_w        = nullptr; // [max_t][16]
    float*   d_idx_scores   = nullptr; // [max_t][max_ctx/4]
    float*   d_z_in         = nullptr; // [max_t][1536]
    float*   d_z_routed     = nullptr; // [max_t][1536]
    float*   d_router_lg    = nullptr; // [max_t][512]
    int32_t* d_sel_ids      = nullptr; // [max_t][16]
    float*   d_sel_w        = nullptr; // [max_t][16]
    int32_t* d_hot_ucount   = nullptr; // [1]
    int32_t* d_hot_li       = nullptr; // [256]
    uint32_t* d_hot_mask    = nullptr; // [256]
    float*   d_hot_w        = nullptr; // [256 * 16]
    uint32_t* d_pending_ep  = nullptr; // [1]
    float*   d_dense_g      = nullptr; // [max_t][13824]
    float*   d_dense_u      = nullptr; // [max_t][13824]
    float*   d_sh_g         = nullptr; // [max_t][1536]
    float*   d_sh_u         = nullptr; // [max_t][1536]
    float*   d_y_shared     = nullptr; // [max_t][3072]
    float*   d_y_ffn        = nullptr; // [max_t][3072]
    float*   d_head_x       = nullptr; // [max_t][3072]
    float*   d_ar_peer      = nullptr; // peer card AR staging pointer (P2P)
    float*   d_ar_local     = nullptr; // [max_t][3072]

    // Engram device staging buffers (tiny: max_t * 1536 * 4 = 96 KiB, 0 B pinned cold table!)
    float*   d_engram_rows  = nullptr; // [max_t][1536]
    float*   d_engram_valid = nullptr; // [max_t][16]
    float*   d_engram_r     = nullptr; // [max_t][1536]
    float*   d_engram_kv    = nullptr; // [max_t][5 * 3072]

    // Optional Tier-2/3 cold MoE ring (LatentDim = 1536)
    latent_moe::LatentColdRing<kLatentDim, kTopK, kLayers>* cold_ring = nullptr;

    // Host Engram store handle (shared across both ranks; lazy O_DIRECT io_uring, 0 B pinned!)
    void* engram_store_host = nullptr;

    // Built-in DFly2.1 Card-0 drafter state (0 B on Card 1, 0 B drafter KV!)
    bool     dfly21_loaded        = false;
    int      dfly21_block_size    = kDFly21BlockSize;
    int      dfly21_mask_token_id = kDFly21MaskTokenId;
    float    dfly21_conf_thresh   = 0.45f;
    uint64_t dfly21_draft_steps   = 0;
    uint64_t dfly21_accept_toks   = 0;
    uint64_t dfly21_rollbacks     = 0;
};

// Host-side per-card runtime storage strictly outside `gx::tp2::Args`!
inline Hy41CardRuntime& hy41_card_rt(int rank) {
    static Hy41CardRuntime g_rt[2];
    return g_rt[(rank & 1)];
}

// Compile-time invariants matching `Hy41FlashSpecT<2>` and `Hy41FlashSpecT<1>`.
template <typename Spec>
constexpr bool hy41_validate_spec() {
    static_assert(Spec::kFamily == ModelFamily::kHy41Flash, "Expected Hy41Flash spec");
    static_assert(Spec::kLayers == kLayers && Spec::kGlobalKvLayers == kGlobalKvLayers &&
                  Spec::kSwaLayers == kSwaLayers && Spec::kEngramLayers == kEngramLayers);
    static_assert(Spec::kQsaQHeads == kSparseQHeads && Spec::kSwaQHeads == kSwaQHeads);
    static_assert(Spec::kEmbd == kEmbd && Spec::kMoeInputDim == kLatentDim &&
                  Spec::kMoeFfn == kMoeFfn && Spec::kSharedFfn == kSharedFfn &&
                  Spec::kDenseFfn == kDenseFfn);
    static_assert(Spec::kNExperts == kNExperts && Spec::kTopK == kTopK);
    static_assert(Spec::kSwiGluLimit == kSwiGluLimit && Spec::kRoutedScalingFactor == kRoutedScale);
    static_assert(Spec::kFirstDenseLayers == 1 && Spec::kMoeLayers == kMoeLayers);
    static_assert(!Spec::layer_is_moe(0) && Spec::layer_is_moe(1) && Spec::layer_is_moe(41));
    static_assert(Spec::q_heads_of(0) == 32 && Spec::q_heads_of(1) == 32 &&
                  Spec::q_heads_of(2) == 64 && Spec::q_heads_of(41) == 32);
    static_assert(Spec::engram_slot(1) == 0 && Spec::engram_slot(11) == 1 &&
                  Spec::engram_slot(21) == 2 && Spec::engram_slot(31) == 3);
    static_assert(Spec::kAllowAuxDraftStream == false && Spec::kPleUringCount == 4);
    return true;
}

}  // namespace hy41
}  // namespace gx
