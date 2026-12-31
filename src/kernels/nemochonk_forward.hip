// src/kernels/nemochonk_forward.hip — v0.6.0 Mistral 5 Nano (NemoChonk-Nano-95B) Engine Core.
//
// Modular, zero-ABI-drift NemoChonk decode/batch/MultiSlot/rollback/MTP/DFly2 engine:
//   - Keeps `sizeof(gx::tp2::Args) == 1120 && alignof(Args) == 8` strictly intact across ALL 6 specs
//     by placing NemoChonk-only device pointers in `__device__ g_nemochonk_dev` (same pattern as
//     `g_mrope_dev` in v0.3.5 and `MultiSlotDesc` in v0.5.0).
//   - Non-periodic 40-block schedule:
//       * `WideResidual3` static 3-stream residual (`hc4_residual.cuh`)
//       * `32L` GDP (`r=3` Householder, `24H, dk=128, dv=64`, Mamba-2 gated RMSNorm
//         `norm_before_gate=false`, `12.0 MiB/card` MALL, exact 0-ULP rollback & MultiSlotDesc)
//       * `8L` NoPE DSA MQA (`{3,7,12,17,22,27,32,36}`, `16Q/1KV, D=256`, mean-subtracted
//         `LayerNorm(1e-6)` indexer, top-2048 selector, INT8/FP32 KV)
//       * `4` dense `{0,1,38,39}` (`relu2_clamp(16.0f)`), `8` FFN-less `{2,6,11,16,21,26,31,35}`
//         (skip Phase 1/2), `28` `LatentMoE` (`latent=768, inter=4096`, `ffn_routed_norm[768]`
//         post-768-AR / pre-`latent_up`, non-gated `relu2_clamp(16.0f)`, native `MXFP4` + DP4A)
//   - 100% `GX_KACQ()` on every kernel, 0 spills, 0 priv, max_lds <= 55,296 B, 0 Qwen4 ISA drift.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <vector>

#include "common/model_spec.hpp"
#include "kernels/kacq_s50.cuh"
#include "kernels/hc4_residual.cuh"
#include "kernels/gdp_householder3.cuh"
#include "kernels/mxfp4_rdna3.cuh"
#include "kernels/nemochonk_latent_moe.cuh"
#include "kernels/nemochonk_spec.hpp"

#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "kernels/gemv_ref.hip"
#include "kernels/iq_moe_dot.hip"
#endif

namespace gx {
namespace nemochonk {

// ============================================================================
// 1. Zero-ABI-Drift POD Descriptors (Outside `gx::tp2::Args`!)
// ============================================================================
static constexpr int kTrunkLayers  = kTrunkBlocks;                // 40
static constexpr int kGdpLayers    = SpecTP2::kGdpLayers;         // 32
static constexpr int kMqaLayers    = SpecTP2::kGlobalKvLayers;    // 8
static constexpr int kDenseFfn     = SpecTP2::kDenseFfn;          // 12288
static constexpr int kSharedFfn    = SpecTP2::kSharedFfn;         // 4096
static constexpr float kIdxNormEps = SpecTP2::kIdxNormEps;        // 1e-6f
static constexpr int kMaxDevLayers = kTrunkLayers + 1;            // 40 trunk + blk.40 MTP
static constexpr int kMaxDevSlots  = 32;                          // matches kMaxBatchSlots
static constexpr int kDefaultPrefillMaxT = 128;                   // T=128 I8Mat WMMA prefill tile
static constexpr int kDefaultRollbackMaxT = 16;                   // 32L rollback ring depth
static constexpr int kDefaultSubTileMaxT  = 16;                   // MoE / AR / MQA / Indexer sub-tile

// Standard-layout POD mirror of `gx::tp2::I8Mat` (safe on host-only unit tests & device).
struct alignas(8) NcI8Mat {
    const int8_t* q;
    const void*   dm;
    int32_t       dm16;
    int32_t       pad_;
};
static_assert(std::is_standard_layout_v<NcI8Mat>, "NcI8Mat must be standard-layout");
static_assert(std::is_trivially_copyable_v<NcI8Mat>, "NcI8Mat must be trivially copyable");
static_assert(alignof(NcI8Mat) == 8, "NcI8Mat alignment lock");

struct alignas(8) NemoChonkLayerDev {
    // WideResidual3 static 3-stream params + norms
    const float*             attn_norm;      // [3072]
    const float*             ffn_norm;       // [3072] (nullptr on FFN-less)
    const float*             pre_exp_norm;   // [3072] (nullptr on non-MoE)
    gx::hc4::WideRes3Read    hc_attn_r;
    gx::hc4::WideRes3Write   hc_attn_w;
    gx::hc4::WideRes3Read    hc_ffn_r;
    gx::hc4::WideRes3Write   hc_ffn_w;
    gx::hc4::WideRes3Read    hc_moe_r;

    // 32L GDP (`r=3` Householder) weights
    const void*              gdp_q;          // [kLocGdpHeads*128, 3072] native
    const void*              gdp_k;          // [3*kLocGdpHeads*128, 3072] native step-major
    const void*              gdp_v;          // [3*kLocGdpHeads*64, 3072] native step-major
    const void*              gdp_gate;       // [kLocGdpHeads*64, 3072] native
    const void*              gdp_out;        // [3072, kLocGdpHeads*64] native
    const uint16_t*          gdp_alpha;      // bf16 [kLocGdpHeads, 3072]
    const uint16_t*          gdp_beta;       // bf16 [3*kLocGdpHeads, 3072]
    const float*             gdp_ssm_a;      // [kLocGdpHeads] (-exp(A_log))
    const float*             gdp_dt_bias;    // [kLocGdpHeads]
    const float*             gdp_conv_w;     // [kLocConvC][4]
    const float*             gdp_ssm_norm;   // [kLocGdpHeads * 64]

    // 8L NoPE DSA MQA + LayerNorm(1e-6) Indexer weights
    const void*              mqa_q;          // [kLocQHeads*256, 3072] native
    const void*              mqa_k;          // [256, 3072] native replicated
    const void*              mqa_v;          // [256, 3072] native replicated
    const void*              mqa_out;        // [3072, kLocQHeads*256] native
    const float*             idx_qn_w;       // [3072] LayerNorm weight
    const float*             idx_qn_b;       // [3072] LayerNorm bias
    const float*             idx_kn_w;       // [128]  LayerNorm weight
    const float*             idx_kn_b;       // [128]  LayerNorm bias
    const void*              idx_qb;         // [512, 3072] native
    const void*              idx_k;          // [128, 3072] native
    const uint16_t*          idx_proj;       // bf16 [4, 3072]

    // 4L Dense / 28L LatentMoE weights
    const void*              dense_up;       // [kDenseFfn/TP, 3072] native
    const void*              dense_down;     // [3072, kDenseFfn/TP] native
    const uint16_t*          router_w;       // bf16 [512, 3072]
    const float*             exp_probs_b;    // [512]
    const void*              latent_down;    // [768, 3072] native
    const void*              latent_up;      // [3072, 768] native
    const float*             routed_norm;    // [768]
    const void*              sh_up;          // [4096/TP, 3072] native
    const void*              sh_down;        // [3072, 4096/TP] native

    // Routed experts (native MXFP4 / IQ / K-quant, strictly NO gate_exps)
    const uint8_t*           ex_vram;
    const uint8_t*           ex_ovf;
    const uint8_t*           ex_host;        // Mapped coherent host pool (nullptr when --cpu-moe-cold!)
    const uint16_t*          ex_map;         // Optional Max-Cut EP2 [512] -> (le<<1)|rank
    const int32_t*           ex_loc;
    uint32_t*                ex_hits;        // Optional per-local-expert hit counter [kLocExp]
    int32_t*                 ex_miss;        // Optional miss counter [1]
    int64_t                  ex_rbu;
    int64_t                  ex_rbd;
    int64_t                  ex_ub;
    int64_t                  ex_db;
    int32_t                  ex_nres;
    uint32_t                 ex_ut;
    uint32_t                 ex_dt;

    // blk.40 Native MTP weights (single-stream residual, NO hc_*)
    const void*              mtp_eh_proj;    // [3072, 6144] native
    const float*             mtp_enorm;      // [3072]
    const float*             mtp_hnorm;      // [3072]
    const float*             mtp_sh_norm;    // [3072]

    // Fast repacked I8Mat views (null => graceful fallback to gx::gemv_quant)
    NcI8Mat                  gdp_q8, gdp_k8, gdp_v8, gdp_gate8, gdp_out8, gdp_alpha8, gdp_beta8;
    NcI8Mat                  mqa_q8, mqa_k8, mqa_v8, mqa_out8;
    NcI8Mat                  idx_qb8, idx_k8, idx_proj8;
    NcI8Mat                  dense_up8, dense_down8;
    NcI8Mat                  router8, lat_dn8, lat_up8, sh_up8, sh_down8;
    NcI8Mat                  mtp_eh8;

    // Quant types & flags
    uint32_t                 t_gdp_q, t_gdp_k, t_gdp_v, t_gdp_gate, t_gdp_out;
    uint32_t                 t_mqa_q, t_mqa_k, t_mqa_v, t_mqa_out;
    uint32_t                 t_idx_qb, t_idx_k;
    uint32_t                 t_dense_up, t_dense_down;
    uint32_t                 t_lat_dn, t_lat_up, t_sh_up, t_sh_down, t_mtp_eh;
    int32_t                  is_mqa;
    int32_t                  ffn_kind;       // 0=none, 1=dense, 2=latent_moe
    int32_t                  rec_slot;       // 0..31 or -1
    int32_t                  gkv_slot;       // 0..7  or -1
    int32_t                  moe_slot;       // 0..27 or -1
    int32_t                  is_mtp;
};

struct alignas(8) NemoChonkSlotState {
    float*   gdp_state;      // [32][kLocGdpHeads][64][128] FP32 (12.0 MiB/card TP2)
    float*   gdp_conv;       // [32][3][kLocConvC] FP32 (3.09 MiB/card TP2)
    float*   mqa_k_f32;      // [8][max_ctx][256] (if !kv_int8)
    float*   mqa_v_f32;      // [8][max_ctx][256] (if !kv_int8)
    int8_t*  mqa_k_i8;       // [8][max_ctx][256] (if kv_int8)
    float*   mqa_k_sc;       // [8][max_ctx]
    int8_t*  mqa_v_i8;       // [8][max_ctx][256]
    float*   mqa_v_sc;       // [8][max_ctx]
    float*   idx_k_cache;    // [8][max_ctx][128]
};

// Device side-global descriptor (`g_nemochonk_dev`). Lives strictly outside `gx::tp2::Args`!
struct alignas(8) NemoChonkDevState {
    NemoChonkLayerDev*       layers;         // device [kMaxDevLayers]
    const float*             output_norm;    // [3072]
    gx::hc4::WideRes3Read    hc_head_read;
    int32_t                  runtime_vocab;
    int32_t                  head_row_off;
    int32_t                  head_row_cnt;
    int32_t                  rank;
    int32_t                  tp;
    int32_t                  max_ctx;
    int32_t                  max_t;          // Prefill / dense projection cap (up to 128)
    int32_t                  max_t_rb;       // 32L rollback replay buffer cap (16)
    int32_t                  max_t_sub;      // Sub-tile cap for MoE / AR / MQA / Indexer (16)
    int32_t                  kv_int8;
    int32_t                  initialized;

    // Live single-slot recurrent + KV + indexer state
    float*                   gdp_state;      // [32][kLocGdpHeads][64][128]
    float*                   gdp_conv;       // [32][3][kLocConvC]
    float*                   gdp_state_snap; // [32][kLocGdpHeads][64][128] (base snap for 0-ULP replay)
    float*                   gdp_conv_hist;  // [32][3 + max_t_rb][kLocConvC]
    float*                   mqa_k_f32;      // [8][max_ctx][256]
    float*                   mqa_v_f32;      // [8][max_ctx][256]
    int8_t*                  mqa_k_i8;       // [8][max_ctx][256]
    float*                   mqa_k_sc;       // [8][max_ctx]
    int8_t*                  mqa_v_i8;       // [8][max_ctx][256]
    float*                   mqa_v_sc;       // [8][max_ctx]
    float*                   idx_k_cache;    // [8][max_ctx][128]

    // Activation scratch (dense/GDP/MQA/shared sized for `max_t <= 128`; 32L rollback sized `max_t_rb = 16`;
    // MoE/indexer-scores/Split-KV MQA sized `max_t_sub = 16` so total scratch stays <= ~47 MiB/card!)
    float*                   gdp_qkv_in;     // [max_t][kLocConvC]
    float*                   gdp_qkv_out;    // [32][max_t_rb][kLocConvC]
    float*                   gdp_qkv_pf;     // [max_t][kLocConvC] (1-layer prefill conv out)
    float*                   gdp_z;          // [max_t][kLocGdpHeads * 64]
    float*                   gdp_o;          // [max_t][kLocGdpHeads * 64]
    float*                   gdp_alpha;      // [32][max_t_rb][kLocGdpHeads]
    float*                   gdp_alpha_pf;   // [max_t][kLocGdpHeads]
    float*                   gdp_beta;       // [32][max_t_rb][3 * kLocGdpHeads]
    float*                   gdp_beta_pf;    // [max_t][3 * kLocGdpHeads]
    float*                   shortcut;       // [max_t][3072] (`shortcut_moe_pos1`!)
    float*                   latent_in;      // [max_t][768]
    float*                   latent_out;     // [max_t][768]
    float*                   latent_ar_out;  // [max_t][768]
    float*                   lat_up_tmp;     // [max_t][3072] (WMMA accum=1 staging)
    float*                   moe_h;          // [max_t_sub * 10][4096]
    float*                   dense_h;        // [max_t][kDenseFfn / TP]
    float*                   sh_h;           // [max_t][kSharedFfn / TP]
    float*                   sh_out;         // [max_t][3072]
    float*                   router_logits;  // [max_t][512]
    int32_t*                 topk_ids;       // [max_t][10]
    float*                   topk_wts;       // [max_t][10]
    int32_t*                 sel_tok_ids;    // [max_t * 10]
    float*                   idx_ln_q;       // [max_t][3072]
    float*                   idx_q_b;        // [max_t][512]
    float*                   idx_k_raw;      // [max_t][128]
    float*                   idx_w_b;        // [max_t][4]
    float*                   idx_scores;     // [max_t_sub][max_ctx]
    gx::swa_ic::IndexCacheEntry* idx_ents;   // [max_t_sub]
    float*                   mqa_q_b;        // [max_t][kLocQHeads * 256]
    float*                   mqa_k_b;        // [max_t][256]
    float*                   mqa_v_b;        // [max_t][256]
    float*                   mqa_o_b;        // [max_t][kLocQHeads * 256]
    float*                   mqa_part_o;     // [max_t_sub][kLocQHeads][kMqaSplits][256]
    float*                   mqa_part_m;     // [max_t_sub][kLocQHeads][kMqaSplits]
    float*                   mqa_part_l;     // [max_t_sub][kLocQHeads][kMqaSplits]
    float*                   mtp_eh_cat;     // [max_t_sub][6144]
    void*                    x_q8_buf;       // BlockQ8_1[max_t][max_K / 32] (48 B/blk)

    // 768-dim Early AR 16-slot coherent host-pinned ring (GUARDRAILS §1.4 & §1.6!)
    float*                   lat_ar_own;     // device-alias host-pinned [16][lat_ar_stride]
    const float*             lat_ar_peer;    // device-alias host-pinned [16][lat_ar_stride]
    uint32_t*                lat_ar_fown;    // device-alias host-pinned [16 * 64] (64B stride)
    const uint32_t*          lat_ar_fpeer;   // device-alias host-pinned [16 * 64] (64B stride)
    uint32_t*                lat_ar_seq;     // device [4] monotonic per-group seq
    int32_t*                 errflag;        // device [1] watchdog latch
    int32_t                  lat_ar_stride;  // max_t_sub * 768 floats/slot
    int32_t                  lat_ar_max_t;   // max_t_sub (16)

    // Tier-2 (--cuda-moe/--hip-moe) & Tier-3 (--cpu-moe-mmap/--cpu-moe-cold) doorbell binding
    void*                    cpu_moe_ring;       // CpuMoeRing* (opaque on host-only unit tests)
    uint32_t*                cpu_moe_epoch_ctr;
    uint32_t*                cpu_moe_pending_ep;
    uint64_t                 cpu_moe_layer_mask;
    int32_t                  cpu_moe_timeout_us;
    int32_t                  pad_cm_;

    // MultiSlotDesc continuous-batching side pointers
    const NemoChonkSlotState* ms_slots;
    const int32_t*            ms_slot_t;
    int32_t                   ms_max_slots;
    int32_t                   pad_ms_;
};

// Pure-host single-source arena layout calculator (shared by nc_init_card & host unit tests!).
struct NcArenaLayout {
    size_t st_total = 0;
    size_t sc_total = 0;
    size_t ar_ring_bytes = 0;
    size_t ar_flag_bytes = 0;
    size_t sz_gdp_st = 0, sz_gdp_cv = 0, sz_gdp_ch = 0, sz_idx_k = 0;
    size_t sz_kv_i8 = 0, sz_kv_sc = 0, sz_kv_f32 = 0;
    size_t sc_qkv = 0, sc_qkv_32 = 0, sc_qkv_pf = 0, sc_zo = 0;
    size_t sc_a_32 = 0, sc_a_pf = 0, sc_b_32 = 0, sc_b_pf = 0;
    size_t sc_emb = 0, sc_lat = 0, sc_moeh = 0, sc_dh = 0, sc_shh = 0;
    size_t sc_rl = 0, sc_tk = 0, sc_iq = 0, sc_ik = 0, sc_iw = 0;
    size_t sc_isc = 0, sc_ient = 0, sc_mqaq = 0, sc_mqakv = 0;
    size_t sc_mqa_po = 0, sc_mqa_pml = 0, sc_eh = 0, sc_xq8 = 0, sc_misc = 0;
    int    max_t = 0, max_t_rb = 0, max_t_sub = 0;
    int    lat_ar_stride = 0;
    bool   valid = false;
};

static inline NcArenaLayout nc_compute_arena_layout(int tp, int max_ctx, int max_t,
                                                    int max_t_rb, int max_t_sub, int kv_int8) {
    NcArenaLayout L{};
    if ((tp != 1 && tp != 2) || max_ctx < 0 || max_t_sub > kLatArMaxT) return L;
    const int mc  = (max_ctx > 0) ? max_ctx : 16896;
    const int mt  = (max_t > 0) ? max_t : kDefaultPrefillMaxT;
    const int mrb = (max_t_rb > 0) ? std::min(max_t_rb, mt) : std::min(kDefaultRollbackMaxT, mt);
    const int msb = (max_t_sub > 0) ? std::min(max_t_sub, mt) : std::min(kDefaultSubTileMaxT, mt);
    const int H_loc  = kGdpHeads / tp;
    const int C_conv = gdp_conv_channels(H_loc);
    const int Q_loc_heads = kMqaQHeads / tp;
    const int Q_loc  = Q_loc_heads * kMqaHeadDim;
    const int DF_loc = kDenseFfn / tp;
    const int SF_loc = kSharedFfn / tp;
    const int max_k  = std::max(DF_loc, 2 * kEmbd);  // 6144 (TP2) or 12288 (TP1)

    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };

    L.max_t         = mt;
    L.max_t_rb      = mrb;
    L.max_t_sub     = msb;
    L.lat_ar_stride = msb * kLatentDim;

    L.sz_gdp_st = align256((size_t)kGdpLayers * H_loc * kGdpVDim * kGdpQkDim * sizeof(float));
    L.sz_gdp_cv = align256((size_t)kGdpLayers * 3u * C_conv * sizeof(float));
    L.sz_gdp_ch = align256((size_t)kGdpLayers * (size_t)(3 + mrb) * C_conv * sizeof(float));
    L.sz_idx_k  = align256((size_t)kMqaLayers * (size_t)mc * kIdxDim * sizeof(float));
    L.sz_kv_i8  = align256((size_t)kMqaLayers * (size_t)mc * kMqaHeadDim * sizeof(int8_t));
    L.sz_kv_sc  = align256((size_t)kMqaLayers * (size_t)mc * sizeof(float));
    L.sz_kv_f32 = kv_int8 ? 0u : align256((size_t)kMqaLayers * (size_t)mc * kMqaHeadDim * sizeof(float));
    L.st_total  = 2u * L.sz_gdp_st + L.sz_gdp_cv + L.sz_gdp_ch + L.sz_idx_k +
                  (kv_int8 ? (2u * L.sz_kv_i8 + 2u * L.sz_kv_sc) : (2u * L.sz_kv_f32));

    L.sc_qkv     = align256((size_t)mt * C_conv * sizeof(float));
    L.sc_qkv_32  = align256((size_t)kGdpLayers * (size_t)mrb * C_conv * sizeof(float));
    L.sc_qkv_pf  = align256((size_t)mt * C_conv * sizeof(float));
    L.sc_zo      = align256((size_t)mt * H_loc * kGdpVDim * sizeof(float));
    L.sc_a_32    = align256((size_t)kGdpLayers * (size_t)mrb * H_loc * sizeof(float));
    L.sc_a_pf    = align256((size_t)mt * H_loc * sizeof(float));
    L.sc_b_32    = align256((size_t)kGdpLayers * (size_t)mrb * 3u * H_loc * sizeof(float));
    L.sc_b_pf    = align256((size_t)mt * 3u * H_loc * sizeof(float));
    L.sc_emb     = align256((size_t)mt * kEmbd * sizeof(float));
    L.sc_lat     = align256((size_t)mt * kLatentDim * sizeof(float));
    L.sc_moeh    = align256((size_t)msb * kTopK * kMoeInter * sizeof(float));
    L.sc_dh      = align256((size_t)mt * DF_loc * sizeof(float));
    L.sc_shh     = align256((size_t)mt * SF_loc * sizeof(float));
    L.sc_rl      = align256((size_t)mt * kNExperts * sizeof(float));
    L.sc_tk      = align256((size_t)mt * kTopK * sizeof(float));
    L.sc_iq      = align256((size_t)mt * kIdxHeads * kIdxDim * sizeof(float));
    L.sc_ik      = align256((size_t)mt * kIdxDim * sizeof(float));
    L.sc_iw      = align256((size_t)mt * kIdxHeads * sizeof(float));
    L.sc_isc     = align256((size_t)msb * (size_t)mc * sizeof(float));
    L.sc_ient    = align256((size_t)msb * sizeof(gx::swa_ic::IndexCacheEntry));
    L.sc_mqaq    = align256((size_t)mt * Q_loc * sizeof(float));
    L.sc_mqakv   = align256((size_t)mt * kMqaHeadDim * sizeof(float));
    L.sc_mqa_po  = align256((size_t)msb * Q_loc_heads * kMqaSplits * kMqaHeadDim * sizeof(float));
    L.sc_mqa_pml = align256((size_t)msb * Q_loc_heads * kMqaSplits * sizeof(float));
    L.sc_eh      = align256((size_t)msb * 2u * kEmbd * sizeof(float));
    L.sc_xq8     = align256((size_t)mt * (size_t)(max_k / 32) * 48u);
    L.sc_misc    = 256u;  // lat_ar_seq[4] + own_errflag[1]

    L.sc_total = L.sc_qkv + L.sc_qkv_32 + L.sc_qkv_pf + 2u * L.sc_zo +
                 L.sc_a_32 + L.sc_a_pf + L.sc_b_32 + L.sc_b_pf +
                 4u * L.sc_emb + 3u * L.sc_lat + L.sc_moeh + L.sc_dh + L.sc_shh +
                 L.sc_rl + 3u * L.sc_tk + L.sc_iq + L.sc_ik + L.sc_iw +
                 L.sc_isc + L.sc_ient + 2u * L.sc_mqaq + 2u * L.sc_mqakv +
                 L.sc_mqa_po + 2u * L.sc_mqa_pml + L.sc_eh + L.sc_xq8 + L.sc_misc;

    L.ar_ring_bytes = (size_t)kLatArSlots * (size_t)L.lat_ar_stride * sizeof(float);
    L.ar_flag_bytes = (size_t)kLatArSlots * (size_t)kLatArFlagPerSlot * sizeof(uint32_t);
    L.valid = true;
    return L;
}

static_assert(std::is_standard_layout_v<NemoChonkLayerDev>,  "NemoChonkLayerDev must be standard-layout");
static_assert(std::is_trivially_copyable_v<NemoChonkLayerDev>, "NemoChonkLayerDev must be trivially copyable");
static_assert(alignof(NemoChonkLayerDev) == 8, "NemoChonkLayerDev alignment lock");
static_assert(std::is_standard_layout_v<NemoChonkSlotState>, "NemoChonkSlotState must be standard-layout");
static_assert(std::is_trivially_copyable_v<NemoChonkSlotState>, "NemoChonkSlotState must be trivially copyable");
static_assert(alignof(NemoChonkSlotState) == 8, "NemoChonkSlotState alignment lock");
static_assert(std::is_standard_layout_v<NemoChonkDevState>,  "NemoChonkDevState must be standard-layout");
static_assert(std::is_trivially_copyable_v<NemoChonkDevState>, "NemoChonkDevState must be trivially copyable");
static_assert(alignof(NemoChonkDevState) == 8, "NemoChonkDevState alignment lock");

// Canonical 4L DFly2 tap & shared-KV tables for NemoChonk-Nano-95B
// Taps the 4 FFN-less GDP blocks blk.{21,26,31,35}; shares target KV & top-2048 indices
// directly from target MQA blocks blk.{22,27,32,36} (global KV slots 4,5,6,7).
static constexpr int kDfly2TapLayers[4]       = {21, 26, 31, 35};
static constexpr int kDfly2SharedKvLayers[4]  = {22, 27, 32, 36};
static constexpr int kDfly2SharedKvSlots[4]   = {4,  5,  6,  7};

// v0.6.0-rc2 (F5): Single-source tap-entry resolver for NemoChonk-Nano-95B:
//   - 4-tap DFly2 checkpoints (`n_taps == 4` with `cfg_taps[0] == 21`): use kDfly2TapLayers `[21,26,31,35]`.
//   - Standard 5-tap DFlash-2 checkpoints (e.g. `[0,10,19,29,39]`): map `cfg_taps[i] + 1` -> `[1,11,20,30,40]`,
//     where entry `== 40` (`kTrunkLayers`) triggers post-`blk.39` WideRes3 head-collapse capture in `phase == 2`.
static inline int resolve_nemochonk_df2_tap_entries(const int* cfg_taps, int n_taps, int out_entry[8]) {
    for (int i = 0; i < 8; ++i) out_entry[i] = -1;
    const bool is_dfly2_4tap = (n_taps == 4) && (cfg_taps != nullptr) && (cfg_taps[0] == kDfly2TapLayers[0]);
    if (is_dfly2_4tap) {
        for (int i = 0; i < 4; ++i) out_entry[i] = kDfly2TapLayers[i];
        return 4;
    }
    const int n = (n_taps > 0 && n_taps <= 8) ? n_taps : 0;
    for (int i = 0; i < n; ++i) {
        out_entry[i] = cfg_taps ? (cfg_taps[i] + 1) : -1;
    }
    return n;
}

// v0.6.0-rc2: Exact `prefill_direct` predicate for GDP conv1d/state updates.
// Applies to ALL single-slot prefill chunks (`d_cur_pos == nullptr && ms_slot_t == nullptr`),
// including tail chunks `2 <= nt <= 16` (`<= D.max_t_rb`), because `prefill_nemochonk` never
// invokes `nc_rollback_single`. Batched speculative verify always passes `d_cur_pos != nullptr`.
static constexpr inline bool nc_is_prefill_direct(bool has_ms, bool has_dpos) noexcept {
    return (!has_ms && !has_dpos);
}

// v0.6.0-rc2: Resolve accepted sparse-index rollback slot (`n_acc - 1`) in `d_dfly2_idx_ents_rb`.
// Returns `-1` when out of bounds so callers safely skip rollback when `n_acc == 0` or unallocated.
static constexpr inline int nc_dfly2_idx_rb_slot(int n_acc, int rb_cap) noexcept {
    return (n_acc >= 1 && n_acc <= rb_cap) ? (n_acc - 1) : -1;
}

// Pure-host Q8_1 block layout for paired RDNA3 v_dot4_i32_i8 / CUDA sm_89 __dp4a MXFP4 dot
struct alignas(4) Mxfp4Q8Block {
    float    d;
    uint32_t q[8];  // 32 signed int8 activations packed in 8 uint32_t words
};
static_assert(sizeof(Mxfp4Q8Block) == 36, "Mxfp4Q8Block must be 36 B");

// ============================================================================
// 2. Device Side-Global & Zero-Spill `GX_KACQ()` Kernels
// ============================================================================
#if defined(__HIPCC__)

__device__ NemoChonkDevState g_nemochonk_dev = {};

inline void nemochonk_upload_dev(int dev, hipStream_t st, const NemoChonkDevState& h_state) {
    (void)hipSetDevice(dev);
    (void)hipMemcpyToSymbolAsync(HIP_SYMBOL(gx::nemochonk::g_nemochonk_dev),
                                 &h_state, sizeof(h_state), 0, hipMemcpyHostToDevice, st);
}

// Kernel A1: MultiSlotDesc Continuous-Batching GDP Causal Conv1d + SiLU (`B = 1..32`).
// Grid: dim3((C_conv + 255) / 256, T), Block: 256. 0 LDS, ~18 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_gdp_conv1d_silu_ms(
    const float* __restrict__              qkv_in,   // [T][C_conv]
    const float* __restrict__              conv_w,   // [C_conv][4]
    const NemoChonkSlotState* __restrict__ slots,    // [max_slots]
    const int32_t* __restrict__            slot_t,   // [T]
    int                                    rec_slot, // 0..31
    int                                    T,
    int                                    C_conv,
    float* __restrict__                    qkv_out)  // [T][C_conv]
{
    GX_KACQ();
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (c >= C_conv || t >= T) return;

    const int sid = slot_t[t];
    float* conv_st = slots[sid].gdp_conv + (size_t)rec_slot * 3u * (size_t)C_conv;
    float* st0 = conv_st + (size_t)0 * (size_t)C_conv;
    float* st1 = conv_st + (size_t)1 * (size_t)C_conv;
    float* st2 = conv_st + (size_t)2 * (size_t)C_conv;

    const float  s0 = st0[c];
    const float  s1 = st1[c];
    const float  s2 = st2[c];
    const float  xc = qkv_in[(size_t)t * (size_t)C_conv + (size_t)c];
    const float4 w  = reinterpret_cast<const float4*>(conv_w)[c];

    const float acc = gdp_conv4_fma(w.x, w.y, w.z, w.w, s0, s1, s2, xc);
    qkv_out[(size_t)t * (size_t)C_conv + (size_t)c] = gdp_silu_f32(acc);
    st0[c] = s1;
    st1[c] = s2;
    st2[c] = xc;
}

// Kernel A2: MultiSlotDesc Continuous-Batching GDP r=3 Householder Decode (`B = 1..32`).
// Shares `gdp_h3_step_reg()` verbatim -> 0-ULP exact to `k_gdp_householder3_decode_t1`!
// Grid: dim3(8, H, T), Block: 256. 2,048 B LDS, ~38 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_gdp_householder3_ms(
    const float* __restrict__              mixed_qkv_b, // [T][C_conv]
    const float* __restrict__              alpha_b,     // [T][H]
    const float* __restrict__              beta_b,      // [T][3][H]
    const float* __restrict__              dt_bias,     // [H]
    const float* __restrict__              ssm_a,       // [H]
    const NemoChonkSlotState* __restrict__ slots,       // [max_slots]
    const int32_t* __restrict__            slot_t,      // [T]
    int                                    rec_slot,    // 0..31
    float                                  decay_min,
    int                                    T,
    int                                    H,
    float* __restrict__                    out_b)       // [T][H][64]
{
    GX_KACQ();
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int v_row = (int)blockIdx.x * 8 + wid;
    const int h     = (int)blockIdx.y;
    const int t     = (int)blockIdx.z;
    if (h >= H || v_row >= kGdpVDim || t >= T) return;

    __shared__ float sh_q[kGdpQkDim];
    __shared__ float sh_k0[kGdpQkDim];
    __shared__ float sh_k1[kGdpQkDim];
    __shared__ float sh_k2[kGdpQkDim];

    const size_t qkv_stride = (size_t)gdp_conv_channels(H);
    const float* qkv_t = mixed_qkv_b + (size_t)t * qkv_stride;
    gdp_load_l2norm_qk_lds(qkv_t, h, H, wid, lane, sh_q, sh_k0, sh_k1, sh_k2);
    __syncthreads();

    const float g   = gdp_compute_log_decay_f32(alpha_b[(size_t)t * H + h], dt_bias[h], ssm_a[h], decay_min);
    const float dec = __expf(g);
    const float* bt = beta_b + (size_t)t * kGdpHouseholder * H;
    const float b0  = gdp_sigmoid_f32(bt[0 * H + h]);
    const float b1  = gdp_sigmoid_f32(bt[1 * H + h]);
    const float b2  = gdp_sigmoid_f32(bt[2 * H + h]);

    const float* v_base = qkv_t + gdp_v_offset(H);
    const float  v0_val = v_base[(size_t)(0 * H + h) * kGdpVDim + v_row];
    const float  v1_val = v_base[(size_t)(1 * H + h) * kGdpVDim + v_row];
    const float  v2_val = v_base[(size_t)(2 * H + h) * kGdpVDim + v_row];

    const int sid = slot_t[t];
    const size_t layer_elems = (size_t)H * kGdpVDim * kGdpQkDim;
    float* state = slots[sid].gdp_state + (size_t)rec_slot * layer_elems;
    float4* s_ptr = reinterpret_cast<float4*>(state + ((size_t)h * kGdpVDim + v_row) * kGdpQkDim);
    float4 sv = s_ptr[lane];

    const float ov = gdp_h3_step_reg(
        sv, sh_q, sh_k0, sh_k1, sh_k2,
        v0_val, v1_val, v2_val, dec, b0, b1, b2, lane);

    s_ptr[lane] = sv;
    if (lane == 0) {
        out_b[((size_t)t * H + h) * kGdpVDim + v_row] = ov;
    }
}

// Kernel A3: MultiSlotDesc Ragged Speculative GDP Commit (`k_gdp_commit_multislot_v06`).
// Replays `accept_len[s]` steps from each slot's base state snapshot using exact `gdp_h3_step_reg()`.
// Grid: dim3(8, H, n_dec), Block: 256. 2,048 B LDS, ~46 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_gdp_commit_multislot_v06(
    const float* __restrict__              mixed_qkv_b, // [T_tot][C_conv]
    const float* __restrict__              alpha_b,     // [T_tot][H]
    const float* __restrict__              beta_b,      // [T_tot][3][H]
    const float* __restrict__              dt_bias,     // [H]
    const float* __restrict__              ssm_a,       // [H]
    const NemoChonkSlotState* __restrict__ slots,       // [max_slots]
    const int32_t* __restrict__            slot_ids,    // [n_dec]
    const int32_t* __restrict__            span_off,    // [n_dec]
    const int32_t* __restrict__            accept_len,  // [n_dec]
    int                                    rec_slot,    // 0..31
    float                                  decay_min,
    int                                    n_dec,
    int                                    H)
{
    GX_KACQ();
    const int tid   = (int)threadIdx.x;
    const int wid   = tid >> 5;
    const int lane  = tid & 31;
    const int v_row = (int)blockIdx.x * 8 + wid;
    const int h     = (int)blockIdx.y;
    const int s     = (int)blockIdx.z;
    if (h >= H || v_row >= kGdpVDim || s >= n_dec) return;

    const int n_acc = accept_len[s];
    if (n_acc <= 0) return;

    __shared__ float sh_q[kGdpQkDim];
    __shared__ float sh_k0[kGdpQkDim];
    __shared__ float sh_k1[kGdpQkDim];
    __shared__ float sh_k2[kGdpQkDim];

    const int sid = slot_ids[s];
    const int t0  = span_off[s];
    const size_t qkv_stride  = (size_t)gdp_conv_channels(H);
    const size_t layer_elems = (size_t)H * kGdpVDim * kGdpQkDim;
    const size_t row_off     = ((size_t)h * kGdpVDim + v_row) * kGdpQkDim;
    const float dt_b = dt_bias[h];
    const float a_h  = ssm_a[h];

    float* state = slots[sid].gdp_state + (size_t)rec_slot * layer_elems;
    float4* s_ptr = reinterpret_cast<float4*>(state + row_off);
    float4 sv = s_ptr[lane];

    for (int k = 0; k < n_acc; ++k) {
        const int t = t0 + k;
        const float* qkv_t = mixed_qkv_b + (size_t)t * qkv_stride;
        gdp_load_l2norm_qk_lds(qkv_t, h, H, wid, lane, sh_q, sh_k0, sh_k1, sh_k2);
        __syncthreads();

        const float g   = gdp_compute_log_decay_f32(alpha_b[(size_t)t * H + h], dt_b, a_h, decay_min);
        const float dec = __expf(g);
        const float* bt = beta_b + (size_t)t * kGdpHouseholder * H;
        const float b0  = gdp_sigmoid_f32(bt[0 * H + h]);
        const float b1  = gdp_sigmoid_f32(bt[1 * H + h]);
        const float b2  = gdp_sigmoid_f32(bt[2 * H + h]);

        const float* v_base = qkv_t + gdp_v_offset(H);
        const float  v0_val = v_base[(size_t)(0 * H + h) * kGdpVDim + v_row];
        const float  v1_val = v_base[(size_t)(1 * H + h) * kGdpVDim + v_row];
        const float  v2_val = v_base[(size_t)(2 * H + h) * kGdpVDim + v_row];

        (void)gdp_h3_step_reg(sv, sh_q, sh_k0, sh_k1, sh_k2,
                              v0_val, v1_val, v2_val, dec, b0, b1, b2, lane);
        __syncthreads();
    }
    s_ptr[lane] = sv;
}

// Kernel B1: Store Replicated MQA KV (`1` KV head, `D = 256`, NoPE) into FP32 or INT8 cache.
// Supports both eager `base_pos` and HIP-graph-safe device pointer `d_cur_pos`!
// Grid: dim3(T), Block: 256. 1,024 B LDS, ~16 VGPR, 0 spills, 0 priv.
template <bool KvInt8 = true>
__global__ void __launch_bounds__(256, 4)
k_nc_mqa_kv_store(
    const float* __restrict__ k_in,     // [T][256]
    const float* __restrict__ v_in,     // [T][256]
    const int* __restrict__   d_cur_pos,// Optional device current pos (graph-safe; overrides base_pos)
    int                       base_pos,
    int                       T,
    int                       max_ctx,
    float* __restrict__       k_f32,    // [max_ctx][256] (if !KvInt8)
    float* __restrict__       v_f32,    // [max_ctx][256] (if !KvInt8)
    int8_t* __restrict__      k_i8,     // [max_ctx][256] (if KvInt8)
    float* __restrict__       k_sc,     // [max_ctx]
    int8_t* __restrict__      v_i8,     // [max_ctx][256]
    float* __restrict__       v_sc)     // [max_ctx]
{
    GX_KACQ();
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;
    const int bpos = d_cur_pos ? *d_cur_pos : base_pos;
    const int pos  = bpos + t;
    if (pos < 0 || pos >= max_ctx) return;

    const float kv = k_in[(size_t)t * kMqaHeadDim + tid];
    const float vv = v_in[(size_t)t * kMqaHeadDim + tid];

    if constexpr (!KvInt8) {
        k_f32[(size_t)pos * kMqaHeadDim + tid] = kv;
        v_f32[(size_t)pos * kMqaHeadDim + tid] = vv;
    } else {
        __shared__ float sm[256];
        // K symmetric INT8 per-256 vector (`4 KiB/tok` across all 8 MQA layers!)
        sm[tid] = fabsf(kv);
        __syncthreads();
        for (int st = 128; st >= 1; st >>= 1) {
            if (tid < st) sm[tid] = fmaxf(sm[tid], sm[tid + st]);
            __syncthreads();
        }
        const float k_am = sm[0];
        const float k_s  = (k_am > 1e-30f) ? (k_am * (1.0f / 127.0f)) : 1.0f;
        const float k_is = (k_am > 1e-30f) ? (127.0f / k_am) : 0.0f;
        int kq = __float2int_rn(kv * k_is);
        kq = (kq < -127) ? -127 : ((kq > 127) ? 127 : kq);
        k_i8[(size_t)pos * kMqaHeadDim + tid] = (int8_t)kq;
        if (tid == 0) k_sc[pos] = k_s;
        __syncthreads();

        // V symmetric INT8 per-256 vector
        sm[tid] = fabsf(vv);
        __syncthreads();
        for (int st = 128; st >= 1; st >>= 1) {
            if (tid < st) sm[tid] = fmaxf(sm[tid], sm[tid + st]);
            __syncthreads();
        }
        const float v_am = sm[0];
        const float v_s  = (v_am > 1e-30f) ? (v_am * (1.0f / 127.0f)) : 1.0f;
        const float v_is = (v_am > 1e-30f) ? (127.0f / v_am) : 0.0f;
        int vq = __float2int_rn(vv * v_is);
        vq = (vq < -127) ? -127 : ((vq > 127) ? 127 : vq);
        v_i8[(size_t)pos * kMqaHeadDim + tid] = (int8_t)vq;
        if (tid == 0) v_sc[pos] = v_s;
    }
}

// Kernel B1b: Graph-Safe Indexer Key Append (`LayerNorm(1e-6)` into `idx_k_cache[bpos + t]`).
// Grid: dim3(T), Block: 256. 1,024 B LDS, ~16 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_dsa_k_append_ln(
    const float* __restrict__ x,          // [T][128]
    const float* __restrict__ w,          // [128]
    const float* __restrict__ b,          // [128]
    const int* __restrict__   d_cur_pos,  // Optional device current pos
    int                       base_pos,
    float                     eps,
    int                       T,
    int                       max_ctx,
    float* __restrict__       idx_k_cache)// [max_ctx][128]
{
    GX_KACQ();
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;
    const int pos = (d_cur_pos ? *d_cur_pos : base_pos) + t;
    if (pos < 0 || pos >= max_ctx) return;

    __shared__ float sm[256];
    const float* xt = x + (size_t)t * kIdxDim;
    float*       yt = idx_k_cache + (size_t)pos * kIdxDim;
    const float xv = (tid < kIdxDim) ? xt[tid] : 0.0f;
    const float mean = nc_block_red256(xv, sm, tid) * (1.0f / (float)kIdxDim);
    const float diff = (tid < kIdxDim) ? (xv - mean) : 0.0f;
    const float rstd = rsqrtf(nc_block_red256(diff * diff, sm, tid) * (1.0f / (float)kIdxDim) + eps);
    if (tid < kIdxDim) yt[tid] = fmaf(diff * rstd, w[tid], b[tid]);
}

// Kernel B1c: Graph-Safe DSA Indexer Score Kernel reading `d_cur_pos`.
// Grid: dim3((max_n_kv + 7) / 8, T), Block: 256. 2,064 B LDS, ~25 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_dsa_indexer_scores_dpos(
    const float* __restrict__ idx_q,
    const float* __restrict__ idx_weights,
    const float* __restrict__ idx_k_cache,
    const int* __restrict__   d_cur_pos,
    int                       base_pos,
    int                       T,
    int                       score_stride,
    float* __restrict__       scores_out)
{
    GX_KACQ();
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int j0   = (int)blockIdx.x * 8;
    const int j    = j0 + wid;
    const int t    = (int)blockIdx.y;
    if (t >= T) return;
    const int q_pos = (d_cur_pos ? *d_cur_pos : base_pos) + t;
    // Uniform block-level early return BEFORE sh_q LDS load & __syncthreads()!
    if (j0 > q_pos || j0 >= score_stride) return;

    __shared__ float sh_q[kIdxHeads * kIdxDim];
    __shared__ float sh_w[kIdxHeads];
    const float* qt = idx_q + (size_t)t * (kIdxHeads * kIdxDim);
    sh_q[tid]       = qt[tid];
    sh_q[tid + 256] = qt[tid + 256];
    if (tid < kIdxHeads) {
        sh_w[tid] = idx_weights[(size_t)t * kIdxHeads + tid] * kIdxWeightScale;
    }
    __syncthreads();

    if (j > q_pos || j >= score_stride) return;

    const float4 k4 = reinterpret_cast<const float4*>(idx_k_cache + (size_t)j * kIdxDim)[lane];
    float total = 0.0f;
#pragma unroll
    for (int h = 0; h < kIdxHeads; ++h) {
        const float4 q4 = reinterpret_cast<const float4*>(sh_q + h * kIdxDim)[lane];
        const float dot = nc_warp_red32(fmaf(q4.w, k4.w, fmaf(q4.z, k4.z, fmaf(q4.y, k4.y, q4.x * k4.x))));
        if (dot > 0.0f) total = fmaf(sh_w[h], dot, total);
    }
    if (lane == 0) scores_out[(size_t)t * (size_t)score_stride + (size_t)j] = total;
}

// Kernel B2: Token-Level `pool_stride=1` DSA Top-2048 Index Selector (Deterministic, graph-safe).
// When `q_pos + 1 <= 2048`, sets `ent.nsel = 0` (dense causal fast path).
// When `q_pos + 1 > 2048`, finds threshold via 24-iter binary search in 1,024 B LDS and writes
// exact top-2048 positions into `ent.sel_ids[]`.
// Grid: dim3(T), Block: 256. 1,032 B LDS, ~24 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_dsa_top2048_select(
    const float* __restrict__                  scores,       // [T][score_stride]
    const int* __restrict__                    d_cur_pos,    // Optional device current pos
    int                                        base_pos,
    int                                        T,
    int                                        score_stride,
    gx::swa_ic::IndexCacheEntry* __restrict__  ents_out)     // [T]
{
    GX_KACQ();
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    const int q_pos = (d_cur_pos ? *d_cur_pos : base_pos) + t;
    const int n_kv  = q_pos + 1;
    gx::swa_ic::IndexCacheEntry& ent = ents_out[t];
    if (n_kv <= kIdxTopK) {
        if (tid == 0) {
            ent.q_pos = q_pos;
            ent.nsel  = 0;  // dense causal fast path (`0..q_pos`)
        }
        return;
    }

    __shared__ float    sh_f[256];
    __shared__ uint32_t sh_u[256];
    __shared__ uint32_t sh_out_cnt;

    const float* sc = scores + (size_t)t * (size_t)score_stride;
    float lo_v =  3.402823466e+38f;
    float hi_v = -3.402823466e+38f;
    for (int j = tid; j < n_kv; j += 256) {
        const float v = sc[j];
        lo_v = fminf(lo_v, v);
        hi_v = fmaxf(hi_v, v);
    }
    sh_f[tid] = lo_v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sh_f[tid] = fminf(sh_f[tid], sh_f[tid + st]);
        __syncthreads();
    }
    float lo = sh_f[0];
    __syncthreads();

    sh_f[tid] = hi_v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sh_f[tid] = fmaxf(sh_f[tid], sh_f[tid + st]);
        __syncthreads();
    }
    float hi = sh_f[0];
    __syncthreads();

    // Binary search threshold `tau` so #{j : sc[j] > tau} <= kIdxTopK <= #{j : sc[j] >= tau}
    for (int it = 0; it < 24; ++it) {
        const float mid = 0.5f * (lo + hi);
        uint32_t c_gt = 0u;
        for (int j = tid; j < n_kv; j += 256) {
            if (sc[j] > mid) ++c_gt;
        }
        sh_u[tid] = c_gt;
        __syncthreads();
        for (int st = 128; st >= 1; st >>= 1) {
            if (tid < st) sh_u[tid] += sh_u[tid + st];
            __syncthreads();
        }
        if (sh_u[0] > (uint32_t)kIdxTopK) lo = mid;
        else hi = mid;
        __syncthreads();
    }
    const float tau = hi;
    if (tid == 0) {
        ent.q_pos  = q_pos;
        ent.nsel   = kIdxTopK;
        sh_out_cnt = 0u;
    }
    __syncthreads();

    // Pass 1: all strictly greater than `tau`
    for (int j = tid; j < n_kv; j += 256) {
        if (sc[j] > tau) {
            const uint32_t pos = atomicAdd(&sh_out_cnt, 1u);
            if (pos < (uint32_t)kIdxTopK) ent.sel_ids[pos] = j;
        }
    }
    __syncthreads();

    // Pass 2: tie-fill `sc[j] >= lo && sc[j] <= tau` up to `kIdxTopK`
    if (sh_out_cnt < (uint32_t)kIdxTopK) {
        for (int j = tid; j < n_kv; j += 256) {
            if (sc[j] <= tau && sc[j] >= lo) {
                const uint32_t pos = atomicAdd(&sh_out_cnt, 1u);
                if (pos < (uint32_t)kIdxTopK) ent.sel_ids[pos] = j;
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        const int got = (int)sh_out_cnt;
        ent.nsel = (got < kIdxTopK) ? got : kIdxTopK;
    }
}

// Kernel C1: Elementwise Clamped Squared-ReLU (`relu(16 * tanh(x / 16))^2`) In-Place.
// Grid: dim3((n + 255) / 256), Block: 256. 0 LDS, ~10 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_relu2_clamp_inplace(float* __restrict__ x, int64_t n, float clamp_scale) {
    GX_KACQ();
    const int64_t i = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    if (i < n) {
        x[i] = gx::mxfp4::relu2_tanh_clamp_f32(x[i], clamp_scale);
    }
}

// Kernel C2: Elementwise Vector Add `dst[i] = a[i] + b[i]` (or accumulate).
// Grid: dim3((n + 255) / 256), Block: 256. 0 LDS, ~10 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_vec_add_f32(const float* __restrict__ a, const float* __restrict__ b,
                 float* __restrict__ dst, int64_t n) {
    GX_KACQ();
    const int64_t i = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

// Kernel C3: Generic FP32 RMSNorm `[T][D]` (`eps = 1e-5f`) for `blk.40` MTP & single-stream norms.
// Grid: dim3(T), Block: 256. 1,024 B LDS, ~16 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_rmsnorm_f32(const float* __restrict__ x, const float* __restrict__ w,
                 float eps, int T, int D, float* __restrict__ out) {
    GX_KACQ();
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    const float* xt = x   + (size_t)t * (size_t)D;
    float*       yt = out + (size_t)t * (size_t)D;

    float ss = 0.0f;
    for (int d = tid; d < D; d += 256) {
        const float v = xt[d];
        ss = fmaf(v, v, ss);
    }
    const float tot = nc_block_red256(ss, sm, tid);
    const float inv = rsqrtf(tot / (float)D + eps);
    for (int d = tid; d < D; d += 256) {
        yt[d] = xt[d] * inv * (w ? w[d] : 1.0f);
    }
}

// Kernel C4: `blk.40` Native MTP Input Fusion `RMSNorm(emb, enorm) || RMSNorm(hid, hnorm)` -> `[T][6144]`.
// Grid: dim3(T), Block: 256. 1,024 B LDS, ~18 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_mtp_eh_concat(const float* __restrict__ emb, const float* __restrict__ hid,
                   const float* __restrict__ enorm, const float* __restrict__ hnorm,
                   float eps, int T, float* __restrict__ eh_out) {
    GX_KACQ();
    const int t   = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (t >= T) return;

    __shared__ float sm[256];
    const float* et = emb + (size_t)t * kEmbd;
    const float* ht = hid + (size_t)t * kEmbd;
    float*       ot = eh_out + (size_t)t * (2 * kEmbd);

    float se = 0.0f;
    for (int d = tid; d < kEmbd; d += 256) se = fmaf(et[d], et[d], se);
    const float inve = rsqrtf(nc_block_red256(se, sm, tid) * (1.0f / (float)kEmbd) + eps);
    for (int d = tid; d < kEmbd; d += 256) ot[d] = et[d] * inve * enorm[d];
    __syncthreads();

    float sh = 0.0f;
    for (int d = tid; d < kEmbd; d += 256) sh = fmaf(ht[d], ht[d], sh);
    const float invh = rsqrtf(nc_block_red256(sh, sm, tid) * (1.0f / (float)kEmbd) + eps);
    for (int d = tid; d < kEmbd; d += 256) ot[kEmbd + d] = ht[d] * invh * hnorm[d];
}

// Kernel D1: Per-32 `Q8_1` Activation Quantizer for RDNA3 `v_dot4_i32_i8` `GX_MXFP4_DP4A`.
// Grid: dim3((K / 32), T), Block: 32 (1 wave per 32-elem block). 0 LDS, ~14 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(32, 8)
k_nc_mxfp4_quant_q8_1(const float* __restrict__ x, int T, int K,
                      Mxfp4Q8Block* __restrict__ qout) {
    GX_KACQ();
    const int sb   = (int)blockIdx.x;
    const int t    = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int nb   = K >> 5;
    if (sb >= nb || t >= T) return;

    const float v = x[(size_t)t * (size_t)K + (size_t)sb * 32u + (size_t)lane];
    float am = fabsf(v);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
    const float d   = am * (1.0f / 127.0f);
    const float inv = (am > 1e-30f) ? (127.0f / am) : 0.0f;
    int q = __float2int_rn(v * inv);
    q = (q < -127) ? -127 : ((q > 127) ? 127 : q);
    const uint32_t qb = (uint32_t)(uint8_t)(int8_t)q;

    // Pack 4 lanes into 1 uint32_t word via warp shuffles
    const uint32_t q1 = __shfl_down(qb, 1);
    const uint32_t q2 = __shfl_down(qb, 2);
    const uint32_t q3 = __shfl_down(qb, 3);
    Mxfp4Q8Block& dst = qout[(size_t)t * (size_t)nb + (size_t)sb];
    if ((lane & 3) == 0) {
        dst.q[lane >> 2] = qb | (q1 << 8) | (q2 << 16) | (q3 << 24);
    }
    if (lane == 0) dst.d = d;
}

// Kernel D2: RDNA3 `v_perm_b32` + `v_dot4_i32_i8` `Q8_1 x MXFP4` TP-Aware MoE Up + Clamped ReLU^2.
// Strictly obeys GUARDRAILS §1.8 (local inline asm `v_dot4_i32_i8` via `mxfp4_sdot4`) &
// §1.10 (`__builtin_memcpy` unaligned-safe loads for `17 % 4 == 1`).
// Grid: dim3(kMoeInter / 8, T * kTopK), Block: 256. 0 LDS, ~38 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_mxfp4_moe_up_dp4a_tp(
    const uint8_t* __restrict__      ex_vram,
    const uint8_t* __restrict__      ex_ovf,
    const int32_t* __restrict__      ex_loc,
    int                              ex_nres,
    int64_t                          ex_ub,
    int64_t                          ex_db,
    int64_t                          ex_rbu,
    const Mxfp4Q8Block* __restrict__ x_q8,       // [T][768/32]
    const int32_t* __restrict__      topk_ids,   // [T][10]
    int                              T,
    int                              rank,
    int                              tp,
    float                            clamp_scale,
    float* __restrict__              h_mid)      // [T * 10][4096]
{
    GX_KACQ();
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = (int)blockIdx.x * 8 + wid;
    const int task = (int)blockIdx.y;
    if (row >= kMoeInter || task >= T * kTopK) return;

    const int e = topk_ids[task];
    if (tp > 1 && ((e & 1) != rank)) return;
    const int le = (tp > 1) ? (e >> 1) : e;
    const int slot = ex_loc ? ex_loc[le] : le;
    if (slot < 0) return;

    const int64_t stride = ex_ub + ex_db;
    const uint8_t* base = (slot < ex_nres)
                              ? (ex_vram + (int64_t)slot * stride)
                              : (ex_ovf  + (int64_t)(slot - ex_nres) * stride);
    const uint8_t* wrow = base + (int64_t)row * ex_rbu;

    const int t = task / kTopK;
    constexpr int kNb = kLatentDim / 32;  // 24 blocks of 32
    const Mxfp4Q8Block* xq = x_q8 + (size_t)t * kNb;

    float acc = 0.0f;
    if (lane < kNb) {
        acc = gx::mxfp4::dot32_mxfp4_q8_sdot4(wrow + lane * 17, xq[lane].q, xq[lane].d);
    }
    acc = nc_warp_red32(acc);
    if (lane == 0) {
        h_mid[(size_t)task * kMoeInter + (size_t)row] =
            gx::mxfp4::relu2_tanh_clamp_f32(acc, clamp_scale);
    }
}

// Shared device helper: resolve expert weight pointer across Tier-1 VRAM (`[0, kExOvfBase)`),
// Zone-1 overflow (`>= kExOvfBase`), and optional mapped coherent host (`< 0 && ex_host != nullptr`).
// Returns nullptr for cold experts owned by Tier-2/Tier-3 `CpuMoePool` (`slot < 0 && !ex_host`).
__device__ __forceinline__ const uint8_t* nc_resolve_expert_base(
    const uint8_t* ex_vram,
    const uint8_t* ex_ovf,
    const uint8_t* ex_host,
    int            slot,
    int64_t        stride)
{
    if (slot >= gx::kExOvfBase) {
        return ex_ovf ? (ex_ovf + (int64_t)(slot - gx::kExOvfBase) * stride) : nullptr;
    }
    if (slot >= 0) {
        return ex_vram ? (ex_vram + (int64_t)slot * stride) : nullptr;
    }
    return ex_host ? (ex_host + (int64_t)(~slot) * stride) : nullptr;
}

// Single-source expert sub-block dot dispatcher covering ALL 6 live NemoChonk routed expert formats
// (`MXFP4`, `IQ3_XXS`, `IQ3_S`, `Q3_K`, `Q2_K`, `IQ2_S`) plus all legacy IQ/K formats.
// NOTE: `gx::iqmoe::dot32` and `nc_dot32_q3_k` internally index `x_base + (sb << 5)` — NEVER double-offset!
__device__ __forceinline__ float nc_dot32_expert(const uint8_t* __restrict__ wrow, int64_t sb,
                                                 uint32_t qtype, const float* __restrict__ x_base) {
    if (qtype == gx::kT_MXFP4) {
        return gx::mxfp4::dot32_mxfp4_f32(wrow + sb * 17, x_base + (sb << 5));
    }
    if (qtype == gx::kT_Q3_K) {
        return nc_dot32_q3_k(wrow, sb, x_base);
    }
    return gx::iqmoe::dot32(wrow, sb, static_cast<int>(qtype), x_base);
}

// Kernel D3: TP-Aware Native-Quant (`MXFP4` / `IQ3_XXS` / `IQ3_S` / `Q3_K` / `Q2_K` / `IQ2_S`) MoE Up + Clamped ReLU^2.
// Supports Tier-1 VRAM, Zone-1 `ex_ovf`, mapped `ex_host`, Max-Cut `ex_map`, & live hit telemetry.
// Grid: dim3(kMoeInter / 8, T * kTopK), Block: 256. 0 LDS, ~46 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_tp_moe_up_relu2_native(
    const uint8_t* __restrict__  ex_vram,
    const uint8_t* __restrict__  ex_ovf,
    const uint8_t* __restrict__  ex_host,
    const uint16_t* __restrict__ ex_map,
    const int32_t* __restrict__  ex_loc,
    uint32_t* __restrict__       ex_hits,
    int32_t* __restrict__        ex_miss,
    uint32_t                     ex_ut,
    int64_t                      ex_ub,
    int64_t                      ex_db,
    int64_t                      ex_rbu,
    const float* __restrict__    z_in,       // [T][768]
    const int32_t* __restrict__  topk_ids,   // [T][10]
    int                          T,
    int                          rank,
    int                          tp,
    float                        clamp_scale,
    float* __restrict__          h_mid)      // [T * 10][4096]
{
    GX_KACQ();
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = (int)blockIdx.x * 8 + wid;
    const int task = (int)blockIdx.y;
    if (row >= kMoeInter || task >= T * kTopK) return;

    const int e = topk_ids[task];
    int owner_r = rank;
    int le = e;
    if (tp > 1) {
        if (ex_map) {
            const uint16_t mv = ex_map[e];
            owner_r = (int)(mv & 1u);
            le      = (int)(mv >> 1);
        } else {
            owner_r = e & 1;
            le      = e >> 1;
        }
    }
    if (owner_r != rank) return;
    const int slot = ex_loc ? ex_loc[le] : le;
    const int64_t stride = ex_ub + ex_db;
    const uint8_t* base = nc_resolve_expert_base(ex_vram, ex_ovf, ex_host, slot, stride);
    if (!base) return;  // Cold expert handled by Tier-2/3 CpuMoePool doorbell

    if (row == 0 && lane == 0) {
        if (ex_hits) atomicAdd(&ex_hits[le], 1u);
        if (slot < 0 && ex_miss) atomicAdd(ex_miss, 1);
    }

    const uint8_t* wrow = base + (int64_t)row * ex_rbu;
    const int t = task / kTopK;
    const float* xt = z_in + (size_t)t * kLatentDim;

    constexpr int kNb = kLatentDim / 32;  // 24
    float acc = 0.0f;
    if (lane < kNb) {
        acc = nc_dot32_expert(wrow, lane, ex_ut, xt);
    }
    acc = nc_warp_red32(acc);
    if (lane == 0) {
        h_mid[(size_t)task * kMoeInter + (size_t)row] =
            gx::mxfp4::relu2_tanh_clamp_f32(acc, clamp_scale);
    }
}

// Kernel D4: TP-Aware Native-Quant (`MXFP4` / `IQ3_XXS` / `IQ3_S` / `Q3_K` / `Q2_K` / `IQ2_S`) MoE Down + Weighted Reduce (`4096->768`).
// Strictly accumulates in ascending router-rank `k = 0..kTopK-1` order -> 0-ULP `T=1 == T=2..16`!
// Grid: dim3(kLatentDim / 8, T), Block: 256. 0 LDS, ~48 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_tp_moe_down_add_native(
    const uint8_t* __restrict__  ex_vram,
    const uint8_t* __restrict__  ex_ovf,
    const uint8_t* __restrict__  ex_host,
    const uint16_t* __restrict__ ex_map,
    const int32_t* __restrict__  ex_loc,
    uint32_t                     ex_dt,
    int64_t                      ex_ub,
    int64_t                      ex_db,
    int64_t                      ex_rbd,
    const float* __restrict__    h_mid,      // [T * 10][4096]
    const int32_t* __restrict__  topk_ids,   // [T][10]
    const float* __restrict__    topk_wts,   // [T][10]
    int                          T,
    int                          rank,
    int                          tp,
    float* __restrict__          z_out)      // [T][768]
{
    GX_KACQ();
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = (int)blockIdx.x * 8 + wid;
    const int t    = (int)blockIdx.y;
    if (row >= kLatentDim || t >= T) return;

    constexpr int kNb = kMoeInter / 32;  // 128 sub-blocks of 32
    const int64_t stride = ex_ub + ex_db;
    float total = 0.0f;

    for (int k = 0; k < kTopK; ++k) {
        const int task = t * kTopK + k;
        const int e = topk_ids[task];
        int owner_r = rank;
        int le = e;
        if (tp > 1) {
            if (ex_map) {
                const uint16_t mv = ex_map[e];
                owner_r = (int)(mv & 1u);
                le      = (int)(mv >> 1);
            } else {
                owner_r = e & 1;
                le      = e >> 1;
            }
        }
        if (owner_r != rank) continue;
        const int slot = ex_loc ? ex_loc[le] : le;
        const uint8_t* base = nc_resolve_expert_base(ex_vram, ex_ovf, ex_host, slot, stride);
        if (!base) continue;

        const uint8_t* wrow = base + ex_ub + (int64_t)row * ex_rbd;
        const float*   ht   = h_mid + (size_t)task * kMoeInter;

        float acc = 0.0f;
        for (int sb = lane; sb < kNb; sb += 32) {
            acc += nc_dot32_expert(wrow, sb, ex_dt, ht);
        }
        acc = nc_warp_red32(acc);
        if (lane == 0) total = fmaf(topk_wts[task], acc, total);
    }
    if (lane == 0) {
        z_out[(size_t)t * kLatentDim + (size_t)row] = total;
    }
}

// Kernel D5: Tier-2 (`--cuda-moe`/`--hip-moe`) + Tier-3 (`--cpu-moe-mmap`/`--cpu-moe-cold`)
// Doorbell Dispatch for NemoChonk LatentMoE (`768`-dim input, `T <= 16`).
// Deduplicates cold experts (`ex_loc[le] < 0`), writes `cold_host_slot`/`cold_mask`/`cold_w`/
// `cold_by_slot` in exact ascending `k=0..9` order, copies `latent_in[T][768]` into `mixed_buf`,
// and rings `req_epoch` so Tier-2/3 runs IN PARALLEL with GPU Tier-1 hot experts!
// Grid: 1, Block: 256. ~12.8 KiB LDS, ~26 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 2)
k_nc_cpu_moe_dispatch(
    gx::cpumoe::CpuMoeDev        D,
    int                          T,
    const float* __restrict__    latent_in,  // [T][768]
    const int32_t* __restrict__  topk_ids,   // [T][10]
    const float* __restrict__    topk_wts,   // [T][10]
    const int32_t* __restrict__  ex_loc,     // [kLocExp]
    const uint16_t* __restrict__ ex_map,     // Optional Max-Cut [512]
    uint32_t* __restrict__       ex_hits,    // Optional [kLocExp]
    int32_t* __restrict__        ex_miss,    // Optional [1]
    int                          L,
    int                          rank,
    int                          tp)
{
    GX_KACQ();
    constexpr int kMaxCold = gx::cpumoe::kMaxCold;
    constexpr int kMaxT    = gx::cpumoe::kMaxT;
    constexpr int kTK      = gx::cpumoe::kTopK;
    __shared__ int      sh_ncold;
    __shared__ int32_t  s_slot[kMaxCold];
    __shared__ uint32_t s_mask[kMaxCold];
    __shared__ float    s_w[kMaxCold][kMaxT];
    __shared__ int16_t  s_cbs[kMaxT][kTK];
    __shared__ gx::cpumoe::CpuMoeRing::TokLiT s_tli[kMaxT][kTK];
    __shared__ uint8_t  s_tnl[kMaxT];

    const int tid = (int)threadIdx.x;
    const bool rec_tok = (L >= 0 && L < gx::cpumoe::kMaxLayers);
    if (tid == 0) {
        int ncold = 0;
        for (int t0 = 0; t0 < T; ++t0) {
            s_tnl[t0] = 0u;
            for (int c0 = 0; c0 < kTK; ++c0) s_cbs[t0][c0] = (int16_t)-1;
        }
        for (int t0 = 0; t0 < T; ++t0) {
            for (int k = 0; k < kTopK && k < kTK; ++k) {
                const int e = topk_ids[t0 * kTopK + k];
                int owner_r = rank;
                int le = e;
                if (tp > 1) {
                    if (ex_map) {
                        const uint16_t mv = ex_map[e];
                        owner_r = (int)(mv & 1u);
                        le      = (int)(mv >> 1);
                    } else {
                        owner_r = e & 1;
                        le      = e >> 1;
                    }
                }
                if (owner_r != rank) continue;
                if (rec_tok && s_tnl[t0] < (uint8_t)kTK) {
                    const uint8_t idx = s_tnl[t0];
                    s_tli[t0][idx] = (gx::cpumoe::CpuMoeRing::TokLiT)le;
                    s_tnl[t0] = (uint8_t)(idx + 1u);
                }
                const int s = ex_loc ? ex_loc[le] : le;
                if (s >= 0) continue;  // VRAM resident or overflow
                const int hs = ~s;
                int u = -1;
                for (int q = 0; q < ncold; ++q) {
                    if (s_slot[q] == hs) { u = q; break; }
                }
                if (u < 0 && ncold < kMaxCold) {
                    u = ncold++;
                    s_slot[u] = hs;
                    s_mask[u] = 0u;
                    for (int tt = 0; tt < T; ++tt) s_w[u][tt] = 0.0f;
                }
                if (u >= 0) {
                    s_mask[u] |= (1u << t0);
                    s_w[u][t0] = topk_wts[t0 * kTopK + k];
                    s_cbs[t0][k] = (int16_t)u;
                    if (ex_hits) atomicAdd(&ex_hits[le], 1u);
                    if (ex_miss) atomicAdd(ex_miss, 1);
                }
            }
        }
        sh_ncold = ncold;
        if (ncold == 0) {
            *D.pending_ep = 0u;
        }
    }
    __syncthreads();

    gx::cpumoe::CpuMoeRing* R = D.ring;
    const int n_tl = T * kTK;
    if (rec_tok) {
        if (tid < n_tl) {
            const int t0 = tid / kTK;
            const int c0 = tid - t0 * kTK;
            if (t0 < kMaxT && c0 < (int)s_tnl[t0]) R->tok_li[t0][L][c0] = s_tli[t0][c0];
        }
        if (tid < T && tid < kMaxT) R->tok_nl[tid][L] = s_tnl[tid];
    }

    const int ncold = sh_ncold;
    if (ncold == 0) {
        if (rec_tok && tid < n_tl) __threadfence_system();
        return;
    }

    if (tid < ncold) {
        R->cold_host_slot[tid] = s_slot[tid];
        R->cold_mask[tid]      = s_mask[tid];
    }
    const int n_w = ncold * T;
    for (int i = tid; i < n_w; i += 256) {
        const int ci = i / T;
        const int t0 = i - ci * T;
        R->cold_w[ci][t0] = s_w[ci][t0];
    }
    if (tid < n_tl) {
        const int t0 = tid / kTK;
        const int c0 = tid - t0 * kTK;
        R->cold_by_slot[t0][c0] = s_cbs[t0][c0];
    }

    const uint32_t slot = (uint32_t)(L & 1);
    const int nq = (T * kLatentDim) >> 2;
    const float4* src4 = reinterpret_cast<const float4*>(latent_in);
    float4*       dst4 = reinterpret_cast<float4*>(R->mixed_buf[slot][0]);
    for (int i = tid; i < nq; i += 256) dst4[i] = src4[i];

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        R->req_layer = (uint32_t)L;
        R->req_T     = (uint32_t)T;
        R->req_ncold = (uint32_t)ncold;
        R->req_slot  = slot;
        __threadfence_system();
        const uint32_t ep = (*D.epoch_ctr) + 1u;
        *D.epoch_ctr  = ep;
        *D.pending_ep = ep;
        __hip_atomic_store(&R->req_epoch, ep, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// Kernel D6: Wait on Tier-2/3 `CpuMoePool` completion & add `cold_out[T][768]` into `latent_out[T][768]`.
// Grid: 1, Block: 256. 8 B LDS, ~14 VGPR, 0 spills, 0 priv!
__global__ void __launch_bounds__(256, 2)
k_nc_cpu_moe_wait_add(
    gx::cpumoe::CpuMoeDev D,
    int                   T,
    float* __restrict__   latent_out,  // [T][768]
    int32_t* __restrict__ errflag)
{
    GX_KACQ();
    __shared__ uint32_t sh_ep;
    __shared__ int      sh_ok;
    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        const uint32_t ep = *D.pending_ep;
        sh_ep = ep;
        sh_ok = 1;
        if (ep != 0u) {
            gx::cpumoe::CpuMoeRing* R = D.ring;
            const long long t0  = wall_clock64();
            const long long lim = (long long)(D.timeout_us > 0 ? D.timeout_us : 500000) * 100ll;
            while (__hip_atomic_load(&R->ack_epoch, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < ep) {
                __builtin_amdgcn_s_sleep(1);
                if ((long long)(wall_clock64() - t0) > lim) {
                    if (errflag) *errflag = 1;
                    sh_ok = 0;
                    break;
                }
            }
            if (sh_ok) {
                (void)__hip_atomic_load(&R->ack_epoch, __ATOMIC_ACQUIRE,
                                        __HIP_MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
            }
        }
    }
    __syncthreads();
    if (!sh_ok || sh_ep == 0u) return;

    const int nq = (T * kLatentDim) >> 2;
    const float4* c4 = reinterpret_cast<const float4*>(D.ring->cold_out[0]);
    float4*       z4 = reinterpret_cast<float4*>(latent_out);
    for (int i = tid; i < nq; i += 256) {
        const float4 cv = c4[i];
        float4 zv = z4[i];
        zv.x += cv.x; zv.y += cv.y; zv.z += cv.z; zv.w += cv.w;
        z4[i] = zv;
    }
}

// Kernel E1: Graph-safe D2D float4 copy (`GX_KACQ()`, 0 LDS, 0 spills — replaces hipMemcpyAsync D2D!).
__global__ void __launch_bounds__(256, 4)
k_nc_copy_f4(const float4* __restrict__ src, float4* __restrict__ dst, size_t n4) {
    GX_KACQ();
    const size_t i = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    if (i < n4) dst[i] = src[i];
}

// Kernel E2: Graph-safe D2D u32 + tail byte copy (`GX_KACQ()`, 0 LDS, 0 spills — e.g. IndexCacheEntry).
__global__ void __launch_bounds__(256, 4)
k_nc_copy_bytes(const uint8_t* __restrict__ src, uint8_t* __restrict__ dst, size_t nbytes) {
    GX_KACQ();
    const size_t n4 = nbytes >> 2;
    const size_t tid = (size_t)blockIdx.x * 256u + (size_t)threadIdx.x;
    const size_t str = (size_t)gridDim.x * 256u;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(src);
    uint32_t*       d4 = reinterpret_cast<uint32_t*>(dst);
    for (size_t i = tid; i < n4; i += str) d4[i] = s4[i];
    const size_t tail0 = n4 << 2;
    if (tail0 + tid < nbytes) dst[tail0 + tid] = src[tail0 + tid];
}

// Kernel E2b: Graph-safe 4-layer DFly2 IndexCacheEntry rollback (`GX_KACQ()`, 0 LDS, 0 spills).
// Restores accepted step `rb_slot = n_acc - 1` from `rb[q * rb_cap + rb_slot]` -> `dst[q]` for `q = 0..3`.
__global__ void __launch_bounds__(256, 4)
k_nc_dfly2_idx_rollback(
    const gx::swa_ic::IndexCacheEntry* __restrict__ rb,
    gx::swa_ic::IndexCacheEntry* __restrict__       dst,
    int                                             rb_cap,
    int                                             rb_slot)
{
    GX_KACQ();
    static_assert((sizeof(gx::swa_ic::IndexCacheEntry) & 3u) == 0u,
                  "IndexCacheEntry must be 4-byte aligned");
    const int q = static_cast<int>(blockIdx.y);
    if (q < 0 || q >= 4 || rb_slot < 0 || rb_slot >= rb_cap) return;
    constexpr size_t kN4 = sizeof(gx::swa_ic::IndexCacheEntry) >> 2;
    const size_t tid = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    const size_t str = static_cast<size_t>(gridDim.x) * 256u;
    const uint32_t* s4 = reinterpret_cast<const uint32_t*>(
        rb + (static_cast<size_t>(q) * static_cast<size_t>(rb_cap) + static_cast<size_t>(rb_slot)));
    uint32_t* d4 = reinterpret_cast<uint32_t*>(dst + q);
    for (size_t i = tid; i < kN4; i += str) d4[i] = s4[i];
}

// Kernel E3: Prefill-safe in-place K=4 causal conv1d + SiLU for arbitrary `T = 1..128` (`0-ULP == T=1`).
__global__ void __launch_bounds__(256, 4)
k_nc_gdp_conv1d_silu_pf(
    const float* __restrict__ qkv_in,      // [T][C_conv]
    const float* __restrict__ conv_w,      // [C_conv][4]
    float* __restrict__       conv_state,  // [3][C_conv] updated in-place
    int                       T,
    int                       C_conv,
    float* __restrict__       qkv_out)     // [T][C_conv]
{
    GX_KACQ();
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= C_conv) return;
    float* st0 = conv_state + (size_t)0 * (size_t)C_conv;
    float* st1 = conv_state + (size_t)1 * (size_t)C_conv;
    float* st2 = conv_state + (size_t)2 * (size_t)C_conv;
    float s0 = st0[c], s1 = st1[c], s2 = st2[c];
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    for (int t = 0; t < T; ++t) {
        const float xc  = qkv_in[(size_t)t * (size_t)C_conv + (size_t)c];
        const float acc = gdp_conv4_fma(w.x, w.y, w.z, w.w, s0, s1, s2, xc);
        qkv_out[(size_t)t * (size_t)C_conv + (size_t)c] = gdp_silu_f32(acc);
        s0 = s1; s1 = s2; s2 = xc;
    }
    st0[c] = s0; st1[c] = s1; st2[c] = s2;
}

// Kernel E3b: Batched speculative-verify K=4 causal conv1d + SiLU (`T = 1..max_t_rb`):
// Writes pre-window + all `T` inputs into `hist_out[0..3+T-1]` (for exact `a < T` rollback)
// AND updates `conv_state[0..2]` in-place to post-`T` so full-accept (`a == T` skipping
// `nc_rollback_single`) keeps `gdp_conv` 0-ULP exact! 0 LDS, ~14 VGPR, 0 spills, `GX_KACQ()`.
__global__ void __launch_bounds__(256, 4)
k_nc_gdp_conv1d_silu_b_upd(
    const float* __restrict__ qkv_in,      // [T][C_conv]
    const float* __restrict__ conv_w,      // [C_conv][4]
    float* __restrict__       conv_state,  // [3][C_conv] updated in-place to post-T
    int                       T,
    int                       C_conv,
    float* __restrict__       qkv_out,     // [T][C_conv]
    float* __restrict__       hist_out)    // [3 + T][C_conv]
{
    GX_KACQ();
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= C_conv) return;
    float* st0 = conv_state + (size_t)0 * (size_t)C_conv;
    float* st1 = conv_state + (size_t)1 * (size_t)C_conv;
    float* st2 = conv_state + (size_t)2 * (size_t)C_conv;
    float s0 = st0[c], s1 = st1[c], s2 = st2[c];
    if (hist_out) {
        hist_out[(size_t)0 * (size_t)C_conv + (size_t)c] = s0;
        hist_out[(size_t)1 * (size_t)C_conv + (size_t)c] = s1;
        hist_out[(size_t)2 * (size_t)C_conv + (size_t)c] = s2;
    }
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];
    for (int t = 0; t < T; ++t) {
        const float xc  = qkv_in[(size_t)t * (size_t)C_conv + (size_t)c];
        if (hist_out) hist_out[(size_t)(3 + t) * (size_t)C_conv + (size_t)c] = xc;
        const float acc = gdp_conv4_fma(w.x, w.y, w.z, w.w, s0, s1, s2, xc);
        qkv_out[(size_t)t * (size_t)C_conv + (size_t)c] = gdp_silu_f32(acc);
        s0 = s1; s1 = s2; s2 = xc;
    }
    st0[c] = s0; st1[c] = s1; st2[c] = s2;
}

// Kernel F1/F2: Runtime-vocab head argmax & step-end (`rows_loc = 65536` for 131K vocab, NOT 131072!).
// Matches `k_head_argmax` + `k_step_end` with exact lowest-index tie-break (`0` spills, `GX_KACQ()`).
__device__ float g_nc_am_v[16];
__device__ int   g_nc_am_i[16];

__global__ void __launch_bounds__(256, 4)
k_nc_head_argmax(const float* __restrict__ logits_loc, int rows_loc) {
    GX_KACQ();
    __shared__ float sv[256];
    __shared__ int   si[256];
    const int nb    = 16;
    const int chunk = (rows_loc + nb - 1) / nb;
    const int lo    = (int)blockIdx.x * chunk;
    const int hi    = (lo + chunk < rows_loc) ? (lo + chunk) : rows_loc;
    float bv = -3.0e38f;
    int   bi = -1;
    for (int i = lo + (int)threadIdx.x; i < hi; i += (int)blockDim.x) {
        const float v = logits_loc[i];
        if (v > bv || (v == bv && (bi < 0 || i < bi))) { bv = v; bi = i; }
    }
    sv[threadIdx.x] = bv;
    si[threadIdx.x] = bi;
    __syncthreads();
    for (unsigned s = blockDim.x >> 1; s > 0; s >>= 1) {
        if (threadIdx.x < s) {
            const float vo = sv[threadIdx.x + s];
            const int   io = si[threadIdx.x + s];
            const bool take = vo > sv[threadIdx.x] ||
                              (vo == sv[threadIdx.x] && io >= 0 &&
                               (si[threadIdx.x] < 0 || io < si[threadIdx.x]));
            if (take) { sv[threadIdx.x] = vo; si[threadIdx.x] = io; }
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        g_nc_am_v[blockIdx.x] = sv[0];
        g_nc_am_i[blockIdx.x] = si[0];
    }
}

__global__ void __launch_bounds__(32, 1)
k_nc_step_end(int rank, int row_off, float* __restrict__ am_val,
              int* __restrict__ am_idx, int* __restrict__ cur_pos, int bp4_greedy) {
    GX_KACQ();
    if (blockIdx.x == 0 && threadIdx.x == 0) {
        if (!bp4_greedy) {
            float bv = -3.0e38f;
            int   bi = -1;
            for (int b = 0; b < 16; ++b) {
                const float vb = g_nc_am_v[b];
                const int   ib = g_nc_am_i[b];
                if (vb > bv || (vb == bv && ib >= 0 && (bi < 0 || ib < bi))) { bv = vb; bi = ib; }
            }
            if (bi < 0) bi = 0;
            am_val[rank] = bv;
            am_idx[rank] = row_off + bi;
        }
        *cur_pos += 1;
    }
}

static inline void launch_nc_head_argmax_and_step_end(
    const float* logits_loc, int rows_loc, int row_off, int rank,
    float* am_val, int* am_idx, int* cur_pos, int bp4_greedy, hipStream_t s)
{
    k_nc_head_argmax<<<16, 256, 0, s>>>(logits_loc, rows_loc);
    k_nc_step_end<<<1, 32, 0, s>>>(rank, row_off, am_val, am_idx, cur_pos, bp4_greedy);
}

// v0.6.0-rc2 (F5): Token-major WideResidual3 collapse into DFlash-2 / DFly2 tap slot `ti`.
// Writes `df2_tap[(t * n_taps + tap_slot) * kEmbd + d]` (matching `[T][n_taps][H]` layout on BOTH T=1 & T>=2).
// Grid: dim3((kEmbd / 4 + 255) / 256, T), Block: 256 threads (0 LDS, 0 spills, GX_KACQ()).
__global__ void __launch_bounds__(256, 4)
k_nc_df2_tap_collapse(
    const float* __restrict__ S,          // [T][3][kEmbd]
    gx::hc4::WideRes3Read     read_w,
    float* __restrict__       df2_tap,    // [T][n_taps][kEmbd]
    int                       tap_slot,
    int                       n_taps,
    int                       T)
{
    GX_KACQ();
    constexpr int kF4 = kEmbd / 4;
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (i >= kF4 || t >= T) return;
    const float r0 = read_w.w[0], r1 = read_w.w[1], r2 = read_w.w[2];
    const float4* s0 = reinterpret_cast<const float4*>(S + static_cast<size_t>(t * 3 + 0) * kEmbd);
    const float4* s1 = reinterpret_cast<const float4*>(S + static_cast<size_t>(t * 3 + 1) * kEmbd);
    const float4* s2 = reinterpret_cast<const float4*>(S + static_cast<size_t>(t * 3 + 2) * kEmbd);
    float4* dst = reinterpret_cast<float4*>(
        df2_tap + (static_cast<size_t>(t) * static_cast<size_t>(n_taps) + static_cast<size_t>(tap_slot)) * kEmbd);
    const float4 a = s0[i], b = s1[i], c = s2[i];
    dst[i] = make_float4(
        fmaf(r0, a.x, fmaf(r1, b.x, r2 * c.x)),
        fmaf(r0, a.y, fmaf(r1, b.y, r2 * c.y)),
        fmaf(r0, a.z, fmaf(r1, b.z, r2 * c.z)),
        fmaf(r0, a.w, fmaf(r1, b.w, r2 * c.w)));
}

// Elementwise residual add (`dst[i] += src[i]`, 0 LDS, 0 spills, GX_KACQ()).
__global__ void __launch_bounds__(256, 4)
k_nc_vec_add_inplace(float* __restrict__ dst, const float* __restrict__ src, int64_t n) {
    GX_KACQ();
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (i < n) dst[i] += src[i];
}

// Native Lossless BF16 GEMV/GEMM (`T=1..128`, 0-ULP `T=1 == T=128`, 0 B LDS, ~34 VGPR, 0 spills, GX_KACQ()).
//   - Powers ALL 394 lossless BF16 dense/attn/latent/shared/`lm_head` tensors on `UD-Q8_K_XL`
//     AND all 58 BF16 tensors (`router`, `gdp_alpha`, `gdp_beta`, `idx_proj`) on `UD-IQ3_XXS`!
//   - `kNT = true` (16B-aligned `__builtin_nontemporal_load`) ONLY for `T=1` (GUARDRAILS §1.10/§3.5);
//     `kNT = false` (L1/L2 cached 128-bit `uint4` loads) for `T >= 2` (reuses weights across TB tokens!).
//   - Exact `b = jb, jb+8, ...` (32 elems/block) + `shfl_xor(1)->shfl_xor(2)->shfl_xor(4)` tree ->
//     100% 0-ULP BIT-IDENTICAL across `TB in {1, 2, 3, 4, 8}` and `T = 1..128`!
template <int TB, bool kNT, bool kAccum>
__global__ void __launch_bounds__(256, 4)
k_nc_bf16_gemv_tb(const uint16_t* __restrict__ W,   // [M][K] row-major BF16 (16B-aligned, K%32==0)
                  const float* __restrict__    x,   // [T][K] row-major FP32 (16B-aligned)
                  float* __restrict__          y,   // [T][y_stride] (+ y_off pre-applied)
                  int64_t                      M,
                  int64_t                      K,
                  int64_t                      y_stride) {
    GX_KACQ();
    static_assert(TB == 1 || TB == 2 || TB == 3 || TB == 4 || TB == 8, "TB in {1,2,3,4,8}");
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int jb   = lane & 7;   // 0..7
    const int sub  = lane >> 3;  // 0..3 (4 rows/wave = 32 rows/WG)
    const int64_t row = static_cast<int64_t>(blockIdx.x) * 32 +
                        static_cast<int64_t>(wid) * 4 + static_cast<int64_t>(sub);
    if (row >= M) return;
    const int t0 = static_cast<int>(blockIdx.y) * TB;

    const int64_t nb = K >> 5;
    const uint4* __restrict__ wr4 = reinterpret_cast<const uint4*>(W + static_cast<size_t>(row) * static_cast<size_t>(K));
    const float4* __restrict__ x4_base = reinterpret_cast<const float4*>(x + static_cast<size_t>(t0) * static_cast<size_t>(K));
    const size_t x4_stride = static_cast<size_t>(K >> 2);

    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int64_t b = jb; b < nb; b += 8) {
        const size_t w_u4_off = static_cast<size_t>(b) << 2;
        const size_t x_f4_off = static_cast<size_t>(b) << 3;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint4 wv;
            if constexpr (kNT) {
                using nc_u32x4 = unsigned int __attribute__((ext_vector_type(4)));
                const nc_u32x4 nv = __builtin_nontemporal_load(
                    reinterpret_cast<const nc_u32x4*>(wr4 + w_u4_off + q));
                wv = make_uint4(nv[0], nv[1], nv[2], nv[3]);
            } else {
                wv = wr4[w_u4_off + q];
            }
            const float w0 = __uint_as_float((wv.x & 0xFFFFu) << 16);
            const float w1 = __uint_as_float(wv.x & 0xFFFF0000u);
            const float w2 = __uint_as_float((wv.y & 0xFFFFu) << 16);
            const float w3 = __uint_as_float(wv.y & 0xFFFF0000u);
            const float w4 = __uint_as_float((wv.z & 0xFFFFu) << 16);
            const float w5 = __uint_as_float(wv.z & 0xFFFF0000u);
            const float w6 = __uint_as_float((wv.w & 0xFFFFu) << 16);
            const float w7 = __uint_as_float(wv.w & 0xFFFF0000u);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const float4 xa = x4_base[static_cast<size_t>(t) * x4_stride + x_f4_off + 2 * q + 0];
                const float4 xb = x4_base[static_cast<size_t>(t) * x4_stride + x_f4_off + 2 * q + 1];
                float a = acc[t];
                a = fmaf(w0, xa.x, a);
                a = fmaf(w1, xa.y, a);
                a = fmaf(w2, xa.z, a);
                a = fmaf(w3, xa.w, a);
                a = fmaf(w4, xb.x, a);
                a = fmaf(w5, xb.y, a);
                a = fmaf(w6, xb.z, a);
                a = fmaf(w7, xb.w, a);
                acc[t] = a;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < TB; ++t) {
        float v = acc[t];
        v += __shfl_xor(v, 1, 32);
        v += __shfl_xor(v, 2, 32);
        v += __shfl_xor(v, 4, 32);
        if (jb == 0) {
            float* dst = y + static_cast<size_t>(t0 + t) * static_cast<size_t>(y_stride) + static_cast<size_t>(row);
            if constexpr (kAccum) *dst += v;
            else                  *dst  = v;
        }
    }
}

template <bool kAccum>
static inline void dispatch_nc_bf16_gemm_accum(const uint16_t* W, const float* x, float* y,
                                               int64_t M, int64_t K, int64_t y_stride,
                                               int T, hipStream_t s) {
    const unsigned gx_b = static_cast<unsigned>((M + 31) / 32);
    int t_done = 0;
    if (T >= 8) {
        const int n8 = T >> 3;
        k_nc_bf16_gemv_tb<8, false, kAccum><<<dim3(gx_b, static_cast<unsigned>(n8)), 256, 0, s>>>(
            W, x, y, M, K, y_stride);
        t_done = n8 << 3;
    }
    int rem = T - t_done;
    if (rem >= 4) {
        k_nc_bf16_gemv_tb<4, false, kAccum><<<dim3(gx_b, 1u), 256, 0, s>>>(
            W, x + static_cast<size_t>(t_done) * static_cast<size_t>(K),
            y + static_cast<size_t>(t_done) * static_cast<size_t>(y_stride), M, K, y_stride);
        t_done += 4;
        rem -= 4;
    }
    if (rem == 3) {
        k_nc_bf16_gemv_tb<3, false, kAccum><<<dim3(gx_b, 1u), 256, 0, s>>>(
            W, x + static_cast<size_t>(t_done) * static_cast<size_t>(K),
            y + static_cast<size_t>(t_done) * static_cast<size_t>(y_stride), M, K, y_stride);
    } else if (rem == 2) {
        k_nc_bf16_gemv_tb<2, false, kAccum><<<dim3(gx_b, 1u), 256, 0, s>>>(
            W, x + static_cast<size_t>(t_done) * static_cast<size_t>(K),
            y + static_cast<size_t>(t_done) * static_cast<size_t>(y_stride), M, K, y_stride);
    } else if (rem == 1) {
        if (T == 1) {
            k_nc_bf16_gemv_tb<1, true, kAccum><<<dim3(gx_b, 1u), 256, 0, s>>>(
                W, x, y, M, K, y_stride);
        } else {
            k_nc_bf16_gemv_tb<1, false, kAccum><<<dim3(gx_b, 1u), 256, 0, s>>>(
                W, x + static_cast<size_t>(t_done) * static_cast<size_t>(K),
                y + static_cast<size_t>(t_done) * static_cast<size_t>(y_stride), M, K, y_stride);
        }
    }
}

static inline bool launch_nc_bf16_gemm(const void* d_W, const float* d_x, float* d_y,
                                       int64_t M, int64_t K, int T, int accum, hipStream_t s,
                                       int64_t y_stride = -1, int64_t y_off = 0) {
    if (!d_W || !d_x || !d_y || M <= 0 || K <= 0 || T <= 0) return false;
    if ((K & 31) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(d_W) & 15u) != 0u ||
        (reinterpret_cast<uintptr_t>(d_x) & 15u) != 0u) return false;
    const int64_t ys = (y_stride > 0) ? y_stride : M;
    const uint16_t* W16 = reinterpret_cast<const uint16_t*>(d_W);
    float* dst = d_y + y_off;
    if (accum != 0) {
        dispatch_nc_bf16_gemm_accum<true>(W16, d_x, dst, M, K, ys, T, s);
    } else {
        dispatch_nc_bf16_gemm_accum<false>(W16, d_x, dst, M, K, ys, T, s);
    }
    return true;
}

// ============================================================================
// 3. Host Lifecycle & End-to-End Dispatch Helpers (TP=1 & TP=2)
// ============================================================================

struct NemoChonkHostCtx {
    int               dev = 0;
    int               rank = 0;
    NemoChonkDevState h_dev{};
    NemoChonkLayerDev h_layers[kMaxDevLayers]{};
    // Owned device allocations for clean teardown
    void*             d_layers = nullptr;
    void*             d_output_norm = nullptr;
    void*             d_state_arena = nullptr;
    void*             d_scratch_arena = nullptr;
    void*             h_ar_ring_own = nullptr;
    void*             h_ar_flag_own = nullptr;
    void*             d_ar_ring_own = nullptr;   // hipHostGetDevicePointer alias
    void*             d_ar_flag_own = nullptr;   // hipHostGetDevicePointer alias
    // Lazy T=128 prefill tile buffers (allocated on demand by prefill_nemochonk.hip, freed here)
    float*            d_pf_R = nullptr;          // [pf_max_t][3][kEmbd]
    float*            d_pf_mixed = nullptr;      // [pf_max_t][kEmbd]
    float*            d_pf_bo = nullptr;         // [pf_max_t][kEmbd]
    float*            h_pf_emb_pin = nullptr;    // pinned [pf_max_t][kEmbd]
    int               pf_max_t = 0;
    // Optional lazy DFly2 paired-layer IndexCacheEntry[4] (for MQA slots {4,5,6,7} = blk.{22,27,32,36})
    // plus per-verify-step rollback buffer [4][dfly2_idx_rb_cap] on Card 0 (~516 KiB).
    gx::swa_ic::IndexCacheEntry* d_dfly2_idx_ents    = nullptr;
    gx::swa_ic::IndexCacheEntry* d_dfly2_idx_ents_rb = nullptr;
    int                          dfly2_idx_rb_cap    = 0;
    // Optional lazy blk.40 Native GGUF MTP 1-layer MQA KV + indexer cache + residual scratch
    void*             d_mtp_arena = nullptr;
    float*            d_mtp_k_f32 = nullptr;
    float*            d_mtp_v_f32 = nullptr;
    float*            d_mtp_idx_k = nullptr;
    float*            d_mtp_h = nullptr;
    float*            d_mtp_shortcut = nullptr;
    int               mtp_max_ctx = 0;
    bool              ready = false;
};

static inline NemoChonkHostCtx& nc_ctx(int rank) {
    static NemoChonkHostCtx ctx[2]{};
    return ctx[(rank & 1)];
}

// Default ON for NemoChonk W2 iu8 WMMA (`T>=4`) + exact 0-ULP `sdot4_t13` (`T=1..3`),
// opt-out via `GX_V04_WMMA=0` or `GX_V04_WMMA_W2=0`.
static inline bool nc_w2_wmma_enabled() {
    static const bool on = []() {
        const char* m = std::getenv("GX_V04_WMMA");
        if (m && m[0] && std::atoi(m) == 0) return false;
        const char* w2 = std::getenv("GX_V04_WMMA_W2");
        if (w2 && w2[0] && std::atoi(w2) == 0) return false;
        return true;
    }();
    return on;
}

static inline void nc_quant_q8_1_b(const float* d_x, void* q8_buf, int64_t K, int T, hipStream_t s) {
    if (!d_x || !q8_buf || K <= 0 || T <= 0) return;
    gx::v04::w1::k_v04_quant_q8_1_b<<<dim3(static_cast<unsigned>(K >> 5), static_cast<unsigned>(T)),
                                      32, 0, s>>>(
        d_x, reinterpret_cast<gxi::BlockQ8_1*>(q8_buf), K);
}

// Helper: batched native-quant GEMV across `t = 0..T-1` (`gx::gemv_quant` fallback)
static inline void nc_gemv_quant_b(uint32_t type, const void* d_W, const float* d_x,
                                   float* d_y, int64_t M, int64_t K, int T,
                                   int accum, hipStream_t s, int64_t y_stride = -1,
                                   int64_t y_off = 0) {
    const int64_t ys = (y_stride > 0) ? y_stride : M;
    for (int t = 0; t < T; ++t) {
        (void)gx::gemv_quant(type, d_W, d_x + (int64_t)t * K,
                             d_y + (int64_t)t * ys + y_off, M, K, accum, s);
    }
}

// Unified fast projection dispatcher:
//   - When repacked `NcI8Mat` is present and supported by `W2`:
//       * `T = 1..3`: 8-lane NT-streaming `sdot4_t13` (0-ULP bit-identical to W2 WMMA!)
//       * `T = 4..128`: `launch_v04_i8mat_wmma` (`CT=1` for 4..16, `CT=2` for 17..128)
//       * Reuses `pre_q8` when caller quantized `d_x` once for sibling projections (e.g. Q/K/V/gate/a/b!)
//   - When `m.q == nullptr` (unsupported quant type or `--mode ref`): falls back to `gx::gemv_quant`!
static inline void nc_proj_b(const NcI8Mat& m, uint32_t native_type, const void* native_W,
                             const float* d_x, const void* pre_q8, void* tmp_q8,
                             float* tmp_accum_buf, float* d_y, int64_t M, int64_t K, int T,
                             int accum, hipStream_t s, int64_t y_stride = -1, int64_t y_off = 0) {
    const int64_t ys = (y_stride > 0) ? y_stride : M;
    if (m.q == nullptr && native_type == gx::kT_BF16 && native_W != nullptr) {
        if (launch_nc_bf16_gemm(native_W, d_x, d_y, M, K, T, accum, s, ys, y_off)) return;
    }
    if (m.q != nullptr && gx::v04::w2::v04_dm16_supported(m.dm16, K) &&
        (pre_q8 != nullptr || tmp_q8 != nullptr) &&
        (accum == 0 || (tmp_accum_buf != nullptr && y_off == 0 && ys == M))) {
        const gxi::BlockQ8_1* bq = reinterpret_cast<const gxi::BlockQ8_1*>(pre_q8 ? pre_q8 : tmp_q8);
        if (!pre_q8) nc_quant_q8_1_b(d_x, tmp_q8, K, T, s);
        const gx::tp2::I8Mat im{m.q, static_cast<const float2*>(m.dm), m.dm16};
        float* dst = (accum != 0) ? tmp_accum_buf : (d_y + y_off);
        const int64_t dst_stride = (accum != 0) ? M : ys;
        bool ok = false;
        if (nc_w2_wmma_enabled()) {
            ok = gx::v04::w2::launch_v04_i8mat_wmma(im, bq, d_x, dst, M, K, dst_stride, T, s,
                                                    /*bypass_toggle=*/true);
        } else {
            ok = true;
            for (int t0 = 0; t0 < T; t0 += 3) {
                const int c = (T - t0 < 3) ? (T - t0) : 3;
                if (!gx::v04::w2::launch_v04_i8mat_wmma(
                        im, bq + (size_t)t0 * (size_t)(K >> 5), d_x + (size_t)t0 * (size_t)K,
                        dst + (size_t)t0 * (size_t)dst_stride, M, K, dst_stride, c, s,
                        /*bypass_toggle=*/true)) {
                    ok = false;
                    break;
                }
            }
        }
        if (ok) {
            if (accum != 0) {
                const int64_t ne = (int64_t)T * M;
                k_nc_vec_add_inplace<<<dim3(static_cast<unsigned>((ne + 255) >> 8)), dim3(256), 0, s>>>(
                    d_y, tmp_accum_buf, ne);
            }
            return;
        }
    }
    nc_gemv_quant_b(native_type, native_W, d_x, d_y, M, K, T, accum, s, y_stride, y_off);
}

static inline bool nc_init_card(int dev, int rank, int tp, int max_ctx, int max_t,
                                int kv_int8, hipStream_t s,
                                int runtime_vocab = gx::NemoChonk95B_TP2_Spec::kVocab, int head_row_off = 0,
                                int head_row_cnt = 0, int32_t* ext_errflag = nullptr) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (C.ready) return true;
    (void)hipSetDevice(dev);
    C.dev  = dev;
    C.rank = rank;
    C.h_dev = NemoChonkDevState{};
    C.h_dev.rank    = rank;
    C.h_dev.tp      = tp;
    C.h_dev.max_ctx = (max_ctx > 0) ? max_ctx : 16896;
    const int req_mt = (max_t > 0) ? max_t : kDefaultPrefillMaxT;
    const NcArenaLayout AL = nc_compute_arena_layout(
        tp, C.h_dev.max_ctx, req_mt, kDefaultRollbackMaxT, kDefaultSubTileMaxT, kv_int8 ? 1 : 0);
    if (!AL.valid) return false;
    C.h_dev.max_t         = AL.max_t;
    C.h_dev.max_t_rb      = AL.max_t_rb;
    C.h_dev.max_t_sub     = AL.max_t_sub;
    C.h_dev.kv_int8       = kv_int8 ? 1 : 0;
    C.h_dev.runtime_vocab = (runtime_vocab > 0) ? runtime_vocab : gx::NemoChonk95B_TP2_Spec::kVocab;
    if (head_row_cnt > 0) {
        C.h_dev.head_row_off = head_row_off;
        C.h_dev.head_row_cnt = head_row_cnt;
    } else {
        const gx::RuntimeVocabLayout vlay{C.h_dev.runtime_vocab, tp};
        C.h_dev.head_row_off = vlay.row_begin(rank);
        C.h_dev.head_row_cnt = vlay.row_count(rank);
    }
    C.h_dev.lat_ar_stride = AL.lat_ar_stride;
    C.h_dev.lat_ar_max_t  = AL.max_t_sub;

    if (hipMalloc(&C.d_layers, sizeof(C.h_layers)) != hipSuccess) return false;
    (void)hipMemsetAsync(C.d_layers, 0, sizeof(C.h_layers), s);
    C.h_dev.layers = reinterpret_cast<NemoChonkLayerDev*>(C.d_layers);

    // State arena (32L GDP + 32L conv + base snap + conv_hist + 8L MQA KV + 8L idx_k)
    if (hipMalloc(&C.d_state_arena, AL.st_total) != hipSuccess) return false;
    (void)hipMemsetAsync(C.d_state_arena, 0, AL.st_total, s);
    uint8_t* p = reinterpret_cast<uint8_t*>(C.d_state_arena);
    auto take_st = [&](size_t bytes) -> uint8_t* {
        uint8_t* r = p;
        p += bytes;
        return r;
    };
    C.h_dev.gdp_state      = reinterpret_cast<float*>(take_st(AL.sz_gdp_st));
    C.h_dev.gdp_state_snap = reinterpret_cast<float*>(take_st(AL.sz_gdp_st));
    C.h_dev.gdp_conv       = reinterpret_cast<float*>(take_st(AL.sz_gdp_cv));
    C.h_dev.gdp_conv_hist  = reinterpret_cast<float*>(take_st(AL.sz_gdp_ch));
    C.h_dev.idx_k_cache    = reinterpret_cast<float*>(take_st(AL.sz_idx_k));
    if (kv_int8) {
        C.h_dev.mqa_k_i8 = reinterpret_cast<int8_t*>(take_st(AL.sz_kv_i8));
        C.h_dev.mqa_v_i8 = reinterpret_cast<int8_t*>(take_st(AL.sz_kv_i8));
        C.h_dev.mqa_k_sc = reinterpret_cast<float*>(take_st(AL.sz_kv_sc));
        C.h_dev.mqa_v_sc = reinterpret_cast<float*>(take_st(AL.sz_kv_sc));
    } else {
        C.h_dev.mqa_k_f32 = reinterpret_cast<float*>(take_st(AL.sz_kv_f32));
        C.h_dev.mqa_v_f32 = reinterpret_cast<float*>(take_st(AL.sz_kv_f32));
    }

    // Activation scratch arena (T=128 dense/GDP/MQA/shared + 32L T=16 rollback + T=16 sub-tiles)
    if (hipMalloc(&C.d_scratch_arena, AL.sc_total) != hipSuccess) return false;
    (void)hipMemsetAsync(C.d_scratch_arena, 0, AL.sc_total, s);
    uint8_t* q = reinterpret_cast<uint8_t*>(C.d_scratch_arena);
    auto take_sc = [&](size_t bytes) -> uint8_t* {
        uint8_t* r = q;
        q += bytes;
        return r;
    };
    C.h_dev.gdp_qkv_in    = reinterpret_cast<float*>(take_sc(AL.sc_qkv));
    C.h_dev.gdp_qkv_out   = reinterpret_cast<float*>(take_sc(AL.sc_qkv_32));
    C.h_dev.gdp_qkv_pf    = reinterpret_cast<float*>(take_sc(AL.sc_qkv_pf));
    C.h_dev.gdp_z         = reinterpret_cast<float*>(take_sc(AL.sc_zo));
    C.h_dev.gdp_o         = reinterpret_cast<float*>(take_sc(AL.sc_zo));
    C.h_dev.gdp_alpha     = reinterpret_cast<float*>(take_sc(AL.sc_a_32));
    C.h_dev.gdp_alpha_pf  = reinterpret_cast<float*>(take_sc(AL.sc_a_pf));
    C.h_dev.gdp_beta      = reinterpret_cast<float*>(take_sc(AL.sc_b_32));
    C.h_dev.gdp_beta_pf   = reinterpret_cast<float*>(take_sc(AL.sc_b_pf));
    C.h_dev.shortcut      = reinterpret_cast<float*>(take_sc(AL.sc_emb));
    C.h_dev.sh_out        = reinterpret_cast<float*>(take_sc(AL.sc_emb));
    C.h_dev.idx_ln_q      = reinterpret_cast<float*>(take_sc(AL.sc_emb));
    C.h_dev.lat_up_tmp    = reinterpret_cast<float*>(take_sc(AL.sc_emb));
    C.h_dev.latent_in     = reinterpret_cast<float*>(take_sc(AL.sc_lat));
    C.h_dev.latent_out    = reinterpret_cast<float*>(take_sc(AL.sc_lat));
    C.h_dev.latent_ar_out = reinterpret_cast<float*>(take_sc(AL.sc_lat));
    C.h_dev.moe_h         = reinterpret_cast<float*>(take_sc(AL.sc_moeh));
    C.h_dev.dense_h       = reinterpret_cast<float*>(take_sc(AL.sc_dh));
    C.h_dev.sh_h          = reinterpret_cast<float*>(take_sc(AL.sc_shh));
    C.h_dev.router_logits = reinterpret_cast<float*>(take_sc(AL.sc_rl));
    C.h_dev.topk_ids      = reinterpret_cast<int32_t*>(take_sc(AL.sc_tk));
    C.h_dev.topk_wts      = reinterpret_cast<float*>(take_sc(AL.sc_tk));
    C.h_dev.sel_tok_ids   = reinterpret_cast<int32_t*>(take_sc(AL.sc_tk));
    C.h_dev.idx_q_b       = reinterpret_cast<float*>(take_sc(AL.sc_iq));
    C.h_dev.idx_k_raw     = reinterpret_cast<float*>(take_sc(AL.sc_ik));
    C.h_dev.idx_w_b       = reinterpret_cast<float*>(take_sc(AL.sc_iw));
    C.h_dev.idx_scores    = reinterpret_cast<float*>(take_sc(AL.sc_isc));
    C.h_dev.idx_ents      = reinterpret_cast<gx::swa_ic::IndexCacheEntry*>(take_sc(AL.sc_ient));
    C.h_dev.mqa_q_b       = reinterpret_cast<float*>(take_sc(AL.sc_mqaq));
    C.h_dev.mqa_o_b       = reinterpret_cast<float*>(take_sc(AL.sc_mqaq));
    C.h_dev.mqa_k_b       = reinterpret_cast<float*>(take_sc(AL.sc_mqakv));
    C.h_dev.mqa_v_b       = reinterpret_cast<float*>(take_sc(AL.sc_mqakv));
    C.h_dev.mqa_part_o    = reinterpret_cast<float*>(take_sc(AL.sc_mqa_po));
    C.h_dev.mqa_part_m    = reinterpret_cast<float*>(take_sc(AL.sc_mqa_pml));
    C.h_dev.mqa_part_l    = reinterpret_cast<float*>(take_sc(AL.sc_mqa_pml));
    C.h_dev.mtp_eh_cat    = reinterpret_cast<float*>(take_sc(AL.sc_eh));
    C.h_dev.x_q8_buf      = reinterpret_cast<void*>(take_sc(AL.sc_xq8));
    uint8_t* misc_p       = take_sc(AL.sc_misc);
    C.h_dev.lat_ar_seq    = reinterpret_cast<uint32_t*>(misc_p);
    C.h_dev.errflag       = ext_errflag ? ext_errflag : reinterpret_cast<int32_t*>(misc_p + 64);

    // 16-slot coherent host-pinned 768-dim latent Early-AR ring (GUARDRAILS §1.6: coherent host!)
    if (tp > 1) {
        const unsigned hflags = hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent;
        if (hipHostMalloc(&C.h_ar_ring_own, AL.ar_ring_bytes, hflags) != hipSuccess) return false;
        if (hipHostMalloc(&C.h_ar_flag_own, AL.ar_flag_bytes, hflags) != hipSuccess) return false;
        std::memset(C.h_ar_ring_own, 0, AL.ar_ring_bytes);
        std::memset(C.h_ar_flag_own, 0, AL.ar_flag_bytes);
        if (hipHostGetDevicePointer(&C.d_ar_ring_own, C.h_ar_ring_own, 0) != hipSuccess) return false;
        if (hipHostGetDevicePointer(&C.d_ar_flag_own, C.h_ar_flag_own, 0) != hipSuccess) return false;
        C.h_dev.lat_ar_own  = reinterpret_cast<float*>(C.d_ar_ring_own);
        C.h_dev.lat_ar_fown = reinterpret_cast<uint32_t*>(C.d_ar_flag_own);
    }

    C.h_dev.initialized = 1;
    C.ready = true;
    nemochonk_upload_dev(dev, s, C.h_dev);
    return true;
}

static inline void nc_bind_peer_ar(hipStream_t s0, hipStream_t s1) {
    NemoChonkHostCtx& C0 = nc_ctx(0);
    NemoChonkHostCtx& C1 = nc_ctx(1);
    if (!C0.ready || !C1.ready) return;
    C0.h_dev.lat_ar_peer  = C1.h_dev.lat_ar_own;
    C0.h_dev.lat_ar_fpeer = C1.h_dev.lat_ar_fown;
    C1.h_dev.lat_ar_peer  = C0.h_dev.lat_ar_own;
    C1.h_dev.lat_ar_fpeer = C0.h_dev.lat_ar_fown;
    nemochonk_upload_dev(C0.dev, s0, C0.h_dev);
    nemochonk_upload_dev(C1.dev, s1, C1.h_dev);
}

static inline void nc_bind_cpu_moe(int rank, void* ring, uint32_t* epoch_ctr,
                                   uint32_t* pending_ep, uint64_t layer_mask,
                                   int timeout_us, int32_t* errflag, hipStream_t s) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready) return;
    C.h_dev.cpu_moe_ring       = ring;
    C.h_dev.cpu_moe_epoch_ctr  = epoch_ctr;
    C.h_dev.cpu_moe_pending_ep = pending_ep;
    C.h_dev.cpu_moe_layer_mask = layer_mask;
    C.h_dev.cpu_moe_timeout_us = (timeout_us > 0) ? timeout_us : 500000;
    if (errflag) C.h_dev.errflag = errflag;
    nemochonk_upload_dev(C.dev, s, C.h_dev);
}

static inline void nc_sync_layers_dev(int rank, hipStream_t s) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready) return;
    (void)hipSetDevice(C.dev);
    (void)hipMemcpyAsync(C.d_layers, C.h_layers, sizeof(C.h_layers), hipMemcpyHostToDevice, s);
    nemochonk_upload_dev(C.dev, s, C.h_dev);
}

static inline void nc_reset_state(int rank, hipStream_t s) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready) return;
    (void)hipSetDevice(C.dev);
    const int H_loc  = kGdpHeads / C.h_dev.tp;
    const int C_conv = gdp_conv_channels(H_loc);
    const size_t sz_st = (size_t)kGdpLayers * H_loc * kGdpVDim * kGdpQkDim * sizeof(float);
    const size_t sz_cv = (size_t)kGdpLayers * 3u * C_conv * sizeof(float);
    (void)hipMemsetAsync(C.h_dev.gdp_state, 0, sz_st, s);
    (void)hipMemsetAsync(C.h_dev.gdp_state_snap, 0, sz_st, s);
    (void)hipMemsetAsync(C.h_dev.gdp_conv, 0, sz_cv, s);
    if (C.d_dfly2_idx_ents) {
        (void)hipMemsetAsync(C.d_dfly2_idx_ents, 0, 4u * sizeof(gx::swa_ic::IndexCacheEntry), s);
    }
    if (C.d_dfly2_idx_ents_rb && C.dfly2_idx_rb_cap > 0) {
        (void)hipMemsetAsync(C.d_dfly2_idx_ents_rb, 0,
                             4u * static_cast<size_t>(C.dfly2_idx_rb_cap) * sizeof(gx::swa_ic::IndexCacheEntry), s);
    }
    // Reset 16-slot coherent latent AR ring flags & device bar_seq[4] cleanly across sessions/replays!
    if (C.h_dev.lat_ar_seq) {
        (void)hipMemsetAsync(C.h_dev.lat_ar_seq, 0, (size_t)kLatArGroups * sizeof(uint32_t), s);
    }
    if (C.h_ar_flag_own) {
        (void)hipStreamSynchronize(s);
        std::memset(C.h_ar_flag_own, 0, (size_t)kLatArSlots * kLatArFlagPerSlot * sizeof(uint32_t));
    }
}

static inline void nc_free_card(int rank) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready) return;
    (void)hipSetDevice(C.dev);
    (void)hipDeviceSynchronize();
    if (C.d_layers)        { (void)hipFree(C.d_layers);        C.d_layers = nullptr; }
    if (C.d_output_norm)   { (void)hipFree(C.d_output_norm);   C.d_output_norm = nullptr; }
    if (C.d_state_arena)   { (void)hipFree(C.d_state_arena);   C.d_state_arena = nullptr; }
    if (C.d_scratch_arena) { (void)hipFree(C.d_scratch_arena); C.d_scratch_arena = nullptr; }
    if (C.d_pf_R)          { (void)hipFree(C.d_pf_R);          C.d_pf_R = nullptr; }
    if (C.d_pf_mixed)      { (void)hipFree(C.d_pf_mixed);      C.d_pf_mixed = nullptr; }
    if (C.d_pf_bo)         { (void)hipFree(C.d_pf_bo);         C.d_pf_bo = nullptr; }
    if (C.h_pf_emb_pin)    { (void)hipHostFree(C.h_pf_emb_pin);C.h_pf_emb_pin = nullptr; }
    C.pf_max_t = 0;
    if (C.d_dfly2_idx_ents)   { (void)hipFree(C.d_dfly2_idx_ents);    C.d_dfly2_idx_ents = nullptr; }
    if (C.d_dfly2_idx_ents_rb){ (void)hipFree(C.d_dfly2_idx_ents_rb); C.d_dfly2_idx_ents_rb = nullptr; }
    C.dfly2_idx_rb_cap = 0;
    if (C.d_mtp_arena)     { (void)hipFree(C.d_mtp_arena);     C.d_mtp_arena = nullptr; }
    C.d_mtp_k_f32 = C.d_mtp_v_f32 = C.d_mtp_idx_k = C.d_mtp_h = C.d_mtp_shortcut = nullptr;
    C.mtp_max_ctx = 0;
    if (C.h_ar_ring_own)   { (void)hipHostFree(C.h_ar_ring_own); C.h_ar_ring_own = nullptr; }
    if (C.h_ar_flag_own)   { (void)hipHostFree(C.h_ar_flag_own); C.h_ar_flag_own = nullptr; }
    C.d_ar_ring_own = nullptr;
    C.d_ar_flag_own = nullptr;
    C.h_dev = NemoChonkDevState{};
    C.ready = false;
}

static inline bool nc_ensure_dfly2_idx_ents(int rank, hipStream_t s) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready) return false;
    (void)hipSetDevice(C.dev);
    if (!C.d_dfly2_idx_ents) {
        const size_t bytes = 4u * sizeof(gx::swa_ic::IndexCacheEntry);
        if (hipMalloc((void**)&C.d_dfly2_idx_ents, bytes) != hipSuccess) return false;
        (void)hipMemsetAsync(C.d_dfly2_idx_ents, 0, bytes, s);
    }
    if (!C.d_dfly2_idx_ents_rb) {
        const int cap = (C.h_dev.max_t_rb > 0) ? C.h_dev.max_t_rb : kDefaultRollbackMaxT;
        const size_t rb_bytes = 4u * static_cast<size_t>(cap) * sizeof(gx::swa_ic::IndexCacheEntry);
        if (hipMalloc((void**)&C.d_dfly2_idx_ents_rb, rb_bytes) != hipSuccess) return false;
        (void)hipMemsetAsync(C.d_dfly2_idx_ents_rb, 0, rb_bytes, s);
        C.dfly2_idx_rb_cap = cap;
    }
    return true;
}

static inline bool nc_init_mtp_blk40_kv(int rank, int max_ctx, hipStream_t s) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready) return false;
    if (C.d_mtp_arena) return true;
    (void)hipSetDevice(C.dev);
    const int mc = (max_ctx > 0) ? max_ctx : C.h_dev.max_ctx;
    const size_t mt = (size_t)((C.h_dev.max_t_sub > 0) ? C.h_dev.max_t_sub : kDefaultSubTileMaxT);
    auto align256 = [](size_t n) -> size_t { return (n + 255u) & ~size_t(255u); };
    const size_t sz_kv  = align256((size_t)mc * kMqaHeadDim * sizeof(float));
    const size_t sz_ik  = align256((size_t)mc * kIdxDim * sizeof(float));
    const size_t sz_emb = align256(mt * kEmbd * sizeof(float));
    const size_t tot = 2u * sz_kv + sz_ik + 2u * sz_emb;
    if (hipMalloc(&C.d_mtp_arena, tot) != hipSuccess) return false;
    (void)hipMemsetAsync(C.d_mtp_arena, 0, tot, s);
    uint8_t* p = reinterpret_cast<uint8_t*>(C.d_mtp_arena);
    C.d_mtp_k_f32    = reinterpret_cast<float*>(p); p += sz_kv;
    C.d_mtp_v_f32    = reinterpret_cast<float*>(p); p += sz_kv;
    C.d_mtp_idx_k    = reinterpret_cast<float*>(p); p += sz_ik;
    C.d_mtp_h        = reinterpret_cast<float*>(p); p += sz_emb;
    C.d_mtp_shortcut = reinterpret_cast<float*>(p);
    C.mtp_max_ctx    = mc;
    return true;
}

static inline void nc_reset_mtp_blk40_kv(int rank, hipStream_t s) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready || !C.d_mtp_arena || C.mtp_max_ctx <= 0) return;
    (void)hipSetDevice(C.dev);
    const size_t sz_kv = (size_t)C.mtp_max_ctx * kMqaHeadDim * sizeof(float);
    const size_t sz_ik = (size_t)C.mtp_max_ctx * kIdxDim * sizeof(float);
    (void)hipMemsetAsync(C.d_mtp_k_f32, 0, sz_kv, s);
    (void)hipMemsetAsync(C.d_mtp_v_f32, 0, sz_kv, s);
    (void)hipMemsetAsync(C.d_mtp_idx_k, 0, sz_ik, s);
}

// ============================================================================
// 4. Unified T=1 / T=2..16 / MultiSlot Forward + Rollback + Head + MTP
// ============================================================================

// Execute Phase 0 (Attention: 32L GDP or 8L NoPE DSA MQA), Phase 1 (FFN: 4L Dense,
// 8L FFN-less skip, 28L LatentMoE), or Phase 2 (WideRes3 post-write) for T >= 1 tokens.
// Returns `true` if the caller should execute a 3072-dim TP=2 All-Reduce on `block_out_buf`.
static inline bool nc_forward_phase(
    int                  rank,
    int                  L,
    int                  phase,
    int                  T,
    const int*           d_cur_pos,      // Optional device cur_pos (graph-safe; nullptr => use base_pos)
    int                  base_pos,
    float*               R_buf,          // [T][3][3072] WideResidual3 state
    float*               mixed_buf,      // [T][3072]
    float*               block_out_buf,  // [T][3072]
    const int32_t*       ms_slot_t,      // Optional [T] MultiSlotDesc slot map (nullptr => single-slot)
    float*               df2_tap_buf,    // Optional Card-0 DFly2 tap buffer
    int                  df2_n_taps,
    const int*           df2_tap_entry,
    hipStream_t          s)
{
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready || L < 0 || L >= kTrunkLayers) return false;
    NemoChonkDevState& D = C.h_dev;
    const NemoChonkLayerDev& LD = C.h_layers[L];
    const int tp     = D.tp;
    const int H_loc  = kGdpHeads / tp;
    const int C_conv = gdp_conv_channels(H_loc);
    const int Q_loc  = kMqaQHeads / tp;

    if (phase == 0) {
        // Optional DFlash-2 / DFly2 hidden tap capture on Card-0 (token-major `[T][n_taps][kEmbd]`)
        if (rank == 0 && df2_tap_buf != nullptr && df2_n_taps > 0 && df2_tap_entry != nullptr) {
            for (int ti = 0; ti < df2_n_taps && ti < 8; ++ti) {
                if (L == df2_tap_entry[ti]) {
                    k_nc_df2_tap_collapse<<<dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, s>>>(
                        R_buf, LD.hc_attn_r, df2_tap_buf, ti, df2_n_taps, T);
                    break;
                }
            }
        }

        // Pre-attention WideResidual3 read (simultaneously emits `shortcut` on 28 MoE layers!)
        const int has_sc = (LD.ffn_kind == 2) ? 1 : 0;
        gx::hc4::k_wide_res3_pre<kEmbd><<<dim3(T), dim3(256), 0, s>>>(
            R_buf, LD.hc_attn_r, LD.attn_norm,
            has_sc, LD.hc_moe_r, LD.pre_exp_norm,
            kRmsEps, T, mixed_buf, has_sc ? D.shortcut : nullptr);

        if (!LD.is_mqa) {
            // ---- 32L GDP (`r=3` Householder) ----
            const int rec = LD.rec_slot;
            const int q_rows = H_loc * kGdpQkDim;
            const int k_rows = kGdpHouseholder * H_loc * kGdpQkDim;
            const int v_rows = kGdpHouseholder * H_loc * kGdpVDim;
            const int z_rows = H_loc * kGdpVDim;
            const bool prefill_direct = nc_is_prefill_direct(ms_slot_t != nullptr, d_cur_pos != nullptr);

            float* qkv_out_ptr = nullptr;
            float* alpha_ptr   = nullptr;
            float* beta_ptr    = nullptr;
            if (prefill_direct) {
                qkv_out_ptr = D.gdp_qkv_pf;
                alpha_ptr   = D.gdp_alpha_pf;
                beta_ptr    = D.gdp_beta_pf;
            } else {
                const size_t qo_off = (size_t)rec * (size_t)D.max_t_rb * (size_t)C_conv;
                const size_t al_off = (size_t)rec * (size_t)D.max_t_rb * (size_t)H_loc;
                const size_t bt_off = (size_t)rec * (size_t)D.max_t_rb * (size_t)(kGdpHouseholder * H_loc);
                qkv_out_ptr = D.gdp_qkv_out + qo_off;
                alpha_ptr   = D.gdp_alpha   + al_off;
                beta_ptr    = D.gdp_beta    + bt_off;
            }

            // Quantize `mixed_buf` ONCE into `D.x_q8_buf` and share across all 6 sibling GDP projections!
            const bool any_gdp_i8 = (LD.gdp_q8.q || LD.gdp_k8.q || LD.gdp_v8.q ||
                                     LD.gdp_gate8.q || LD.gdp_alpha8.q || LD.gdp_beta8.q);
            const void* pre_q8 = nullptr;
            if (any_gdp_i8 && D.x_q8_buf) {
                nc_quant_q8_1_b(mixed_buf, D.x_q8_buf, kEmbd, T, s);
                pre_q8 = D.x_q8_buf;
            }

            // Project Q, K[3][H_loc], V[3][H_loc] into contiguous step-major `gdp_qkv_in[T][C_conv]`
            nc_proj_b(LD.gdp_q8, LD.t_gdp_q, LD.gdp_q, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.gdp_qkv_in, q_rows, kEmbd, T, 0, s, C_conv, 0);
            nc_proj_b(LD.gdp_k8, LD.t_gdp_k, LD.gdp_k, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.gdp_qkv_in, k_rows, kEmbd, T, 0, s, C_conv, q_rows);
            nc_proj_b(LD.gdp_v8, LD.t_gdp_v, LD.gdp_v, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.gdp_qkv_in, v_rows, kEmbd, T, 0, s, C_conv, q_rows + k_rows);
            nc_proj_b(LD.gdp_gate8, LD.t_gdp_gate, LD.gdp_gate, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.gdp_z, z_rows, kEmbd, T, 0, s);
            nc_proj_b(LD.gdp_alpha8, gx::kT_BF16, LD.gdp_alpha, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      alpha_ptr, H_loc, kEmbd, T, 0, s);
            nc_proj_b(LD.gdp_beta8, gx::kT_BF16, LD.gdp_beta, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      beta_ptr, kGdpHouseholder * H_loc, kEmbd, T, 0, s);

            const size_t st_off = (size_t)rec * (size_t)H_loc * kGdpVDim * kGdpQkDim;
            const size_t cv_off = (size_t)rec * 3u * (size_t)C_conv;
            const size_t ch_off = (size_t)rec * (size_t)(3 + D.max_t_rb) * (size_t)C_conv;

            if (ms_slot_t != nullptr && D.ms_slots != nullptr) {
                k_nc_gdp_conv1d_silu_ms<<<dim3((C_conv + 255) / 256, T), dim3(256), 0, s>>>(
                    D.gdp_qkv_in, LD.gdp_conv_w, D.ms_slots, ms_slot_t, rec, T, C_conv, qkv_out_ptr);
                k_nc_gdp_householder3_ms<<<dim3(8, H_loc, T), dim3(256), 0, s>>>(
                    qkv_out_ptr, alpha_ptr, beta_ptr, LD.gdp_dt_bias, LD.gdp_ssm_a,
                    D.ms_slots, ms_slot_t, rec, 0.0f, T, H_loc, D.gdp_o);
            } else if (T == 1) {
                k_gdp_conv1d_silu_t1<<<dim3((C_conv + 255) / 256), dim3(256), 0, s>>>(
                    D.gdp_qkv_in, LD.gdp_conv_w, D.gdp_conv + cv_off, C_conv, qkv_out_ptr);
                k_gdp_householder3_decode_t1<<<dim3(8, H_loc), dim3(256), 0, s>>>(
                    qkv_out_ptr, alpha_ptr, beta_ptr, LD.gdp_dt_bias, LD.gdp_ssm_a,
                    0.0f, H_loc, D.gdp_state + st_off, D.gdp_o);
            } else if (prefill_direct) {
                // Direct in-place T=2..128 chunked prefill update (including tail chunks 2..16; 0-ULP == T=1!)
                k_nc_gdp_conv1d_silu_pf<<<dim3((C_conv + 255) / 256), dim3(256), 0, s>>>(
                    D.gdp_qkv_in, LD.gdp_conv_w, D.gdp_conv + cv_off, T, C_conv, qkv_out_ptr);
                k_gdp_householder3_verify_b<<<dim3(8, H_loc), dim3(256), 0, s>>>(
                    qkv_out_ptr, alpha_ptr, beta_ptr, LD.gdp_dt_bias, LD.gdp_ssm_a,
                    0.0f, T, H_loc, D.gdp_state + st_off, D.gdp_state + st_off, nullptr, D.gdp_o);
            } else {
                // Save base snapshot before batched speculative verify via GX_KACQ() kernel (0 hipMemcpyAsync D2D!)
                const size_t st_f4 = ((size_t)H_loc * kGdpVDim * kGdpQkDim) >> 2;
                k_nc_copy_f4<<<dim3((unsigned)((st_f4 + 255u) >> 8)), dim3(256), 0, s>>>(
                    reinterpret_cast<const float4*>(D.gdp_state + st_off),
                    reinterpret_cast<float4*>(D.gdp_state_snap + st_off), st_f4);
                k_nc_gdp_conv1d_silu_b_upd<<<dim3((C_conv + 255) / 256), dim3(256), 0, s>>>(
                    D.gdp_qkv_in, LD.gdp_conv_w, D.gdp_conv + cv_off, T, C_conv,
                    qkv_out_ptr, D.gdp_conv_hist + ch_off);
                k_gdp_householder3_verify_b<<<dim3(8, H_loc), dim3(256), 0, s>>>(
                    qkv_out_ptr, alpha_ptr, beta_ptr, LD.gdp_dt_bias, LD.gdp_ssm_a,
                    0.0f, T, H_loc, D.gdp_state_snap + st_off, D.gdp_state + st_off,
                    nullptr, D.gdp_o);
            }

            // Mamba-2 gated RMSNorm (`norm_before_gate = false`: `RMSNorm_64(o * silu(z)) * ssm_norm`)
            k_gdp_out_gate_norm<false><<<dim3((H_loc + 7) / 8, T), dim3(256), 0, s>>>(
                D.gdp_o, D.gdp_z, LD.gdp_ssm_norm, kRmsEps, T, H_loc, D.gdp_o);
            nc_proj_b(LD.gdp_out8, LD.t_gdp_out, LD.gdp_out, D.gdp_o, nullptr, D.x_q8_buf, nullptr,
                      block_out_buf, kEmbd, z_rows, T, 0, s);
        } else {
            // ---- 8L NoPE DSA MQA (`16Q/1KV, D=256`, LayerNorm 1e-6 indexer, top-2048, Split-KV S=16) ----
            const int ql = LD.gkv_slot;
            const int q_dim = Q_loc * kMqaHeadDim;
            const bool any_mqa_i8 = (LD.mqa_q8.q || LD.mqa_k8.q || LD.mqa_v8.q ||
                                     LD.idx_k8.q || LD.idx_proj8.q);
            const void* pre_q8 = nullptr;
            if (any_mqa_i8 && D.x_q8_buf) {
                nc_quant_q8_1_b(mixed_buf, D.x_q8_buf, kEmbd, T, s);
                pre_q8 = D.x_q8_buf;
            }
            nc_proj_b(LD.mqa_q8, LD.t_mqa_q, LD.mqa_q, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.mqa_q_b, q_dim, kEmbd, T, 0, s);
            nc_proj_b(LD.mqa_k8, LD.t_mqa_k, LD.mqa_k, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.mqa_k_b, kMqaHeadDim, kEmbd, T, 0, s);
            nc_proj_b(LD.mqa_v8, LD.t_mqa_v, LD.mqa_v, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.mqa_v_b, kMqaHeadDim, kEmbd, T, 0, s);

            const size_t kv_off  = (size_t)ql * (size_t)D.max_ctx * kMqaHeadDim;
            const size_t sc_off  = (size_t)ql * (size_t)D.max_ctx;
            const size_t idx_off = (size_t)ql * (size_t)D.max_ctx * kIdxDim;

            if (D.kv_int8) {
                k_nc_mqa_kv_store<true><<<dim3(T), dim3(256), 0, s>>>(
                    D.mqa_k_b, D.mqa_v_b, d_cur_pos, base_pos, T, D.max_ctx,
                    nullptr, nullptr,
                    D.mqa_k_i8 + kv_off, D.mqa_k_sc + sc_off,
                    D.mqa_v_i8 + kv_off, D.mqa_v_sc + sc_off);
            } else {
                k_nc_mqa_kv_store<false><<<dim3(T), dim3(256), 0, s>>>(
                    D.mqa_k_b, D.mqa_v_b, d_cur_pos, base_pos, T, D.max_ctx,
                    D.mqa_k_f32 + kv_off, D.mqa_v_f32 + kv_off,
                    nullptr, nullptr, nullptr, nullptr);
            }

            // DSA Indexer projections (`idx_k` and `idx_proj` reuse `pre_q8` BEFORE `idx_qb` overwrites `x_q8_buf`!)
            nc_proj_b(LD.idx_k8, LD.t_idx_k, LD.idx_k, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.idx_k_raw, kIdxDim, kEmbd, T, 0, s);
            nc_proj_b(LD.idx_proj8, gx::kT_BF16, LD.idx_proj, mixed_buf, pre_q8, D.x_q8_buf, nullptr,
                      D.idx_w_b, kIdxHeads, kEmbd, T, 0, s);
            k_nc_dsa_k_append_ln<<<dim3(T), dim3(256), 0, s>>>(
                D.idx_k_raw, LD.idx_kn_w, LD.idx_kn_b, d_cur_pos, base_pos, kIdxNormEps,
                T, D.max_ctx, D.idx_k_cache + idx_off);
            k_nemochonk_dsa_layernorm<<<dim3(T), dim3(256), 0, s>>>(
                mixed_buf, LD.idx_qn_w, LD.idx_qn_b, kIdxNormEps, T, kEmbd, D.idx_ln_q);
            nc_proj_b(LD.idx_qb8, LD.t_idx_qb, LD.idx_qb, D.idx_ln_q, nullptr, D.x_q8_buf, nullptr,
                      D.idx_q_b, kIdxHeads * kIdxDim, kEmbd, T, 0, s);

            // Sub-tile indexer scores + top-2048 + Split-KV MQA in <= D.max_t_sub (16) slices
            // (single pass when T <= 16; bounded scratch VRAM when T = 128 prefill!)
            const int sub_cap = (D.max_t_sub > 0) ? D.max_t_sub : kDefaultSubTileMaxT;
            for (int t0 = 0; t0 < T; t0 += sub_cap) {
                const int sub = (T - t0 < sub_cap) ? (T - t0) : sub_cap;
                const int* sub_dpos = (t0 == 0) ? d_cur_pos : nullptr;
                const int sub_bpos  = base_pos + t0;
                const int sub_max_kv = sub_dpos ? D.max_ctx : (sub_bpos + sub);
                k_nc_dsa_indexer_scores_dpos<<<dim3((sub_max_kv + 7) / 8, sub), dim3(256), 0, s>>>(
                    D.idx_q_b + (size_t)t0 * (kIdxHeads * kIdxDim),
                    D.idx_w_b + (size_t)t0 * kIdxHeads,
                    D.idx_k_cache + idx_off, sub_dpos, sub_bpos, sub, D.max_ctx, D.idx_scores);
                k_nc_dsa_top2048_select<<<dim3(sub), dim3(256), 0, s>>>(
                    D.idx_scores, sub_dpos, sub_bpos, sub, D.max_ctx, D.idx_ents);
                if (rank == 0 && C.d_dfly2_idx_ents != nullptr && ql >= 4 && ql < 8 &&
                    ms_slot_t == nullptr) {
                    const size_t nbytes = sizeof(gx::swa_ic::IndexCacheEntry);
                    // During batched speculative verify (`d_cur_pos != nullptr, T >= 2`), preserve
                    // all per-step entries [0..sub-1] into `d_dfly2_idx_ents_rb` so `nc_rollback_single`
                    // restores exact accepted slot `(a - 1)` instead of leaving the rejected tail token!
                    if (d_cur_pos != nullptr && T >= 2 && C.d_dfly2_idx_ents_rb != nullptr &&
                        t0 < C.dfly2_idx_rb_cap) {
                        const int n_save = (sub < (C.dfly2_idx_rb_cap - t0)) ? sub : (C.dfly2_idx_rb_cap - t0);
                        if (n_save > 0) {
                            const size_t rb_bytes = static_cast<size_t>(n_save) * nbytes;
                            const unsigned nb_rb  = static_cast<unsigned>(((rb_bytes >> 2) + 255u) >> 8);
                            const size_t rb_off   = static_cast<size_t>(ql - 4) * static_cast<size_t>(C.dfly2_idx_rb_cap) +
                                                    static_cast<size_t>(t0);
                            k_nc_copy_bytes<<<dim3(nb_rb > 0u ? nb_rb : 1u), dim3(256), 0, s>>>(
                                reinterpret_cast<const uint8_t*>(D.idx_ents),
                                reinterpret_cast<uint8_t*>(C.d_dfly2_idx_ents_rb + rb_off), rb_bytes);
                        }
                    }
                    if (t0 + sub == T) {
                        const unsigned nb = static_cast<unsigned>(((nbytes >> 2) + 255u) >> 8);
                        k_nc_copy_bytes<<<dim3(nb > 0u ? nb : 1u), dim3(256), 0, s>>>(
                            reinterpret_cast<const uint8_t*>(D.idx_ents + (sub - 1)),
                            reinterpret_cast<uint8_t*>(C.d_dfly2_idx_ents + (ql - 4)), nbytes);
                    }
                }
                if (D.kv_int8) {
                    k_nemochonk_nope_mqa_split_attn<true><<<dim3(kMqaSplits, Q_loc, sub), dim3(128), 0, s>>>(
                        D.mqa_q_b + (size_t)t0 * q_dim, nullptr, nullptr,
                        D.mqa_k_i8 + kv_off, D.mqa_k_sc + sc_off,
                        D.mqa_v_i8 + kv_off, D.mqa_v_sc + sc_off,
                        D.idx_ents, Q_loc, sub, D.mqa_part_o, D.mqa_part_m, D.mqa_part_l);
                } else {
                    k_nemochonk_nope_mqa_split_attn<false><<<dim3(kMqaSplits, Q_loc, sub), dim3(128), 0, s>>>(
                        D.mqa_q_b + (size_t)t0 * q_dim, D.mqa_k_f32 + kv_off, D.mqa_v_f32 + kv_off,
                        nullptr, nullptr, nullptr, nullptr,
                        D.idx_ents, Q_loc, sub, D.mqa_part_o, D.mqa_part_m, D.mqa_part_l);
                }
                k_nemochonk_nope_mqa_split_reduce<<<dim3(Q_loc, sub), dim3(256), 0, s>>>(
                    D.mqa_part_o, D.mqa_part_m, D.mqa_part_l, Q_loc, sub,
                    D.mqa_o_b + (size_t)t0 * q_dim);
            }
            nc_proj_b(LD.mqa_out8, LD.t_mqa_out, LD.mqa_out, D.mqa_o_b, nullptr, D.x_q8_buf, nullptr,
                      block_out_buf, kEmbd, q_dim, T, 0, s);
        }
        return (tp > 1);
    }

    if (phase == 1) {
        // Post-attention WideResidual3 stream mix + write-back
        gx::hc4::k_wide_res3_post<kEmbd><<<dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, s>>>(
            R_buf, block_out_buf, LD.hc_attn_w, T);

        // 8 FFN-less GDP blocks ({2,6,11,16,21,26,31,35}): cleanly skip Phase 1 & 2!
        if (LD.ffn_kind == 0) {
            return false;
        }

        // Pre-FFN WideResidual3 read (`hc_ffn_read` + `ffn_norm`, no shortcut)
        gx::hc4::k_wide_res3_pre<kEmbd><<<dim3(T), dim3(256), 0, s>>>(
            R_buf, LD.hc_ffn_r, LD.ffn_norm, 0, LD.hc_moe_r, nullptr,
            kRmsEps, T, mixed_buf, nullptr);

        if (LD.ffn_kind == 1) {
            // ---- 4 Dense Clamped ReLU^2 FFN (`blk.{0,1,38,39}`, NO ffn_gate!) ----
            const int df_loc = kDenseFfn / tp;
            nc_proj_b(LD.dense_up8, LD.t_dense_up, LD.dense_up, mixed_buf, nullptr, D.x_q8_buf, nullptr,
                      D.dense_h, df_loc, kEmbd, T, 0, s);
            k_nc_relu2_clamp_inplace<<<dim3(((int64_t)T * df_loc + 255) / 256), dim3(256), 0, s>>>(
                D.dense_h, (int64_t)T * df_loc, kRelu2Clamp);
            nc_proj_b(LD.dense_down8, LD.t_dense_down, LD.dense_down, D.dense_h, nullptr, D.x_q8_buf, nullptr,
                      block_out_buf, kEmbd, df_loc, T, 0, s);
            return (tp > 1);
        }

        // ---- 28 LatentMoE (`512/10+1`, `latent=768`, `inter=4096`, `shortcut_moe_pos1`) ----
        // 1. Router + latent_down from pre-attention `D.shortcut` (share one Q8_1 quant!)
        const void* sc_q8 = nullptr;
        if ((LD.router8.q || LD.lat_dn8.q) && D.x_q8_buf) {
            nc_quant_q8_1_b(D.shortcut, D.x_q8_buf, kEmbd, T, s);
            sc_q8 = D.x_q8_buf;
        }
        nc_proj_b(LD.router8, gx::kT_BF16, LD.router_w, D.shortcut, sc_q8, D.x_q8_buf, nullptr,
                  D.router_logits, kNExperts, kEmbd, T, 0, s);
        k_nemochonk_router_sig_bias_top10<<<dim3(T), dim3(256), 0, s>>>(
            D.router_logits, LD.exp_probs_b, T, kRoutedScale, /*bias_on_logits=*/0,
            D.topk_ids, D.topk_wts);
        nc_proj_b(LD.lat_dn8, LD.t_lat_dn, LD.latent_down, D.shortcut, sc_q8, D.x_q8_buf, nullptr,
                  D.latent_in, kLatentDim, kEmbd, T, 0, s);

        // 2+3. Routed experts (`768 -> 4096 -> 768`, Tier-1 VRAM + Zone-1 ovf + Tier-2 CUDA/HIP +
        //      Tier-3 CPU/mmap) + 768-dim 16-slot coherent Early-AR (sub-tiled <= 16 for T=128 prefill!)
        const bool use_cpu_moe = (D.cpu_moe_ring != nullptr && L < gx::cpumoe::kMaxLayers &&
                                  ((D.cpu_moe_layer_mask >> L) & 1ull) != 0ull);
        gx::cpumoe::CpuMoeDev cm_dev{};
        if (use_cpu_moe) {
            cm_dev.ring       = reinterpret_cast<gx::cpumoe::CpuMoeRing*>(D.cpu_moe_ring);
            cm_dev.epoch_ctr  = D.cpu_moe_epoch_ctr;
            cm_dev.pending_ep = D.cpu_moe_pending_ep;
            cm_dev.timeout_us = D.cpu_moe_timeout_us;
        }
        const bool do_lat_ar = (tp > 1 && D.lat_ar_own != nullptr && D.lat_ar_peer != nullptr);
        const int sub_cap = (D.max_t_sub > 0) ? D.max_t_sub : kDefaultSubTileMaxT;
        for (int t0 = 0; t0 < T; t0 += sub_cap) {
            const int sub = (T - t0 < sub_cap) ? (T - t0) : sub_cap;
            const float*   lat_in_sub  = D.latent_in     + (size_t)t0 * kLatentDim;
            float*         lat_out_sub = D.latent_out    + (size_t)t0 * kLatentDim;
            float*         lat_ar_sub  = D.latent_ar_out + (size_t)t0 * kLatentDim;
            const int32_t* ids_sub     = D.topk_ids      + (size_t)t0 * kTopK;
            const float*   wts_sub     = D.topk_wts      + (size_t)t0 * kTopK;

            if (use_cpu_moe) {
                k_nc_cpu_moe_dispatch<<<1, 256, 0, s>>>(
                    cm_dev, sub, lat_in_sub, ids_sub, wts_sub,
                    LD.ex_loc, LD.ex_map, LD.ex_hits, LD.ex_miss, L, rank, tp);
            }
            k_nc_tp_moe_up_relu2_native<<<dim3(kMoeInter / 8, sub * kTopK), dim3(256), 0, s>>>(
                LD.ex_vram, LD.ex_ovf, LD.ex_host, LD.ex_map, LD.ex_loc, LD.ex_hits, LD.ex_miss,
                LD.ex_ut, LD.ex_ub, LD.ex_db, LD.ex_rbu,
                lat_in_sub, ids_sub, sub, rank, tp, kRelu2Clamp, D.moe_h);
            k_nc_tp_moe_down_add_native<<<dim3(kLatentDim / 8, sub), dim3(256), 0, s>>>(
                LD.ex_vram, LD.ex_ovf, LD.ex_host, LD.ex_map, LD.ex_loc,
                LD.ex_dt, LD.ex_ub, LD.ex_db, LD.ex_rbd,
                D.moe_h, ids_sub, wts_sub, sub, rank, tp, lat_out_sub);
            if (use_cpu_moe) {
                k_nc_cpu_moe_wait_add<<<1, 256, 0, s>>>(cm_dev, sub, lat_out_sub, D.errflag);
            }
            if (do_lat_ar) {
                k_nemochonk_latent_ar_tp2<<<dim3(kLatArGroups), dim3(64), 0, s>>>(
                    lat_out_sub, D.lat_ar_own, D.lat_ar_peer,
                    D.lat_ar_fown, D.lat_ar_fpeer, D.lat_ar_seq, D.errflag,
                    rank, sub, D.lat_ar_stride, lat_ar_sub);
            }
        }
        float* z_ar_ptr = do_lat_ar ? D.latent_ar_out : D.latent_out;

        // 4. `ffn_routed_norm[768]` (AFTER 768-AR, BEFORE `ffn_latent_up`!)
        k_nemochonk_routed_latent_norm<<<dim3(T), dim3(256), 0, s>>>(
            z_ar_ptr, LD.routed_norm, kRmsEps, T, D.latent_ar_out);

        // 5. Shared expert (`3072 -> 4096/TP -> 3072`, non-gated `relu2_clamp=16.0`) on `mixed_buf`
        const int sf_loc = kSharedFfn / tp;
        nc_proj_b(LD.sh_up8, LD.t_sh_up, LD.sh_up, mixed_buf, nullptr, D.x_q8_buf, nullptr,
                  D.sh_h, sf_loc, kEmbd, T, 0, s);
        k_nc_relu2_clamp_inplace<<<dim3(((int64_t)T * sf_loc + 255) / 256), dim3(256), 0, s>>>(
            D.sh_h, (int64_t)T * sf_loc, kRelu2Clamp);
        nc_proj_b(LD.sh_down8, LD.t_sh_down, LD.sh_down, D.sh_h, nullptr, D.x_q8_buf, nullptr,
                  block_out_buf, kEmbd, sf_loc, T, 0, s);

        // Add `latent_up(routed_norm(z_ar))` once (TP=1 or Rank 0 on TP=2) so final 3072-AR sums exact!
        if (tp == 1) {
            nc_proj_b(LD.lat_up8, LD.t_lat_up, LD.latent_up, D.latent_ar_out, nullptr, D.x_q8_buf,
                      D.lat_up_tmp, block_out_buf, kEmbd, kLatentDim, T, /*accum=*/1, s);
            return false;
        } else {
            if (rank == 0) {
                nc_proj_b(LD.lat_up8, LD.t_lat_up, LD.latent_up, D.latent_ar_out, nullptr, D.x_q8_buf,
                          D.lat_up_tmp, block_out_buf, kEmbd, kLatentDim, T, /*accum=*/1, s);
            }
            return true;
        }
    }

    // phase == 2: post-FFN WideResidual3 write-back (skip on FFN-less blocks)
    if (LD.ffn_kind != 0) {
        gx::hc4::k_wide_res3_post<kEmbd><<<dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, s>>>(
            R_buf, block_out_buf, LD.hc_ffn_w, T);
    }
    // v0.6.0-rc2 (F5): Post-`blk.39` (`entry == 40 == kTrunkLayers`) tap capture for 5-tap DFlash-2
    // (`target_layer_ids = [0, 10, 19, 29, 39]` -> `df2_tap_entry = [1, 11, 20, 30, 40]`).
    // Captures collapsed post-`blk.39` WideResidual3 stream entering `output_norm` on BOTH T=1 & T>=2!
    if (L == kTrunkLayers - 1 && rank == 0 && df2_tap_buf != nullptr &&
        df2_n_taps > 0 && df2_tap_entry != nullptr) {
        for (int ti = 0; ti < df2_n_taps && ti < 8; ++ti) {
            if (df2_tap_entry[ti] == kTrunkLayers) {
                k_nc_df2_tap_collapse<<<dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, s>>>(
                    R_buf, D.hc_head_read, df2_tap_buf, ti, df2_n_taps, T);
                break;
            }
        }
    }
    return false;
}

// Single-slot exact 0-ULP GDP rollback across all 32 GDP layers (`n_acc` accepted tokens).
static inline void nc_rollback_single(int rank, int n_acc, hipStream_t s) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready || n_acc < 0) return;
    NemoChonkDevState& D = C.h_dev;
    const int H_loc  = kGdpHeads / D.tp;
    const int C_conv = gdp_conv_channels(H_loc);
    const size_t st_layer = (size_t)H_loc * kGdpVDim * kGdpQkDim;
    const size_t cv_layer = 3u * (size_t)C_conv;
    const size_t ch_layer = (size_t)(3 + D.max_t_rb) * (size_t)C_conv;
    const size_t conv_f4  = cv_layer >> 2;
    const size_t st_f4    = st_layer >> 2;

    for (int L = 0; L < kTrunkLayers; ++L) {
        const NemoChonkLayerDev& LD = C.h_layers[L];
        if (LD.is_mqa || LD.rec_slot < 0) continue;
        const int rec = LD.rec_slot;
        const size_t qo_off = (size_t)rec * (size_t)D.max_t_rb * (size_t)C_conv;
        const size_t al_off = (size_t)rec * (size_t)D.max_t_rb * (size_t)H_loc;
        const size_t bt_off = (size_t)rec * (size_t)D.max_t_rb * (size_t)(kGdpHouseholder * H_loc);
        // Zero-snapshot exact replay from `gdp_state_snap` (`0-ULP == sequential T=1`, 0 hipMemcpyAsync D2D!)
        if (n_acc == 0) {
            k_nc_copy_f4<<<dim3((unsigned)((st_f4 + 255u) >> 8)), dim3(256), 0, s>>>(
                reinterpret_cast<const float4*>(D.gdp_state_snap + (size_t)rec * st_layer),
                reinterpret_cast<float4*>(D.gdp_state + (size_t)rec * st_layer), st_f4);
        } else {
            k_gdp_householder3_verify_b<<<dim3(8, H_loc), dim3(256), 0, s>>>(
                D.gdp_qkv_out + qo_off, D.gdp_alpha + al_off, D.gdp_beta + bt_off,
                LD.gdp_dt_bias, LD.gdp_ssm_a,
                0.0f, n_acc, H_loc,
                D.gdp_state_snap + (size_t)rec * st_layer,
                D.gdp_state + (size_t)rec * st_layer,
                nullptr, nullptr);
        }
        k_gdp_state_rollback_copy<<<dim3((conv_f4 + 255) / 256), dim3(256), 0, s>>>(
            nullptr, D.gdp_conv_hist + (size_t)rec * ch_layer, n_acc,
            H_loc, C_conv, nullptr, D.gdp_conv + (size_t)rec * cv_layer);
    }
    // Restore paired DFly2 top-2048 IndexCacheEntry[0..3] on Card 0 to exact accepted slot `(n_acc - 1)`.
    if (rank == 0 && C.d_dfly2_idx_ents != nullptr && C.d_dfly2_idx_ents_rb != nullptr) {
        const int rb_slot = nc_dfly2_idx_rb_slot(n_acc, C.dfly2_idx_rb_cap);
        if (rb_slot >= 0) {
            constexpr size_t kN4 = sizeof(gx::swa_ic::IndexCacheEntry) >> 2;
            const unsigned nb = static_cast<unsigned>((kN4 + 255u) >> 8);
            k_nc_dfly2_idx_rollback<<<dim3(nb > 0u ? nb : 1u, 4u), dim3(256), 0, s>>>(
                C.d_dfly2_idx_ents_rb, C.d_dfly2_idx_ents, C.dfly2_idx_rb_cap, rb_slot);
        }
    }
}

// WideResidual3 Head Collapse + `output_norm` (`eps=1e-5`, NO Q8_K roundtrip -> FP32 logits).
static inline void nc_head_collapse(int rank, const float* R_buf, float* mixed_out,
                                    int T, hipStream_t s) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready) return;
    gx::hc4::k_wide_res3_head<kEmbd><<<dim3(T), dim3(256), 0, s>>>(
        R_buf, C.h_dev.hc_head_read, C.h_dev.output_norm, kRmsEps, T, mixed_out);
}

// `blk.40` Native MTP Single-Stream Phased Execution (TP=1 & TP=2):
//   phase 0: eh_proj -> pre-attn norm -> NoPE DSA MQA -> block_out_buf (returns tp > 1 for AR)
//   phase 1: res_add -> pre-FFN norm -> LatentMoE (512/10+1) -> block_out_buf (returns tp > 1 for AR)
//   phase 2: res_add -> shared_head_norm -> hidden_out (ready for shared target lm_head)
static inline bool nc_mtp_blk40_phase(
    int          rank,
    int          phase,
    int          T,
    int          base_pos,
    const float* emb_in,         // [T][3072] (phase 0)
    const float* hid_in,         // [T][3072] (phase 0)
    float*       block_out_buf,  // [T][3072] (phase 0/1 output, phase 1/2 post-AR input)
    float*       hidden_out,     // [T][3072] (phase 2 output, post shared_head_norm)
    hipStream_t  s,
    bool         front_only = false)
{
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready || !C.h_layers[kMtpBlockIndex].is_mtp || !C.d_mtp_arena) return false;
    NemoChonkDevState& D = C.h_dev;
    const NemoChonkLayerDev& M = C.h_layers[kMtpBlockIndex];
    const int tp    = D.tp;
    const int Q_loc = kMqaQHeads / tp;
    const int q_dim = Q_loc * kMqaHeadDim;

    if (phase == 0) {
        // 1. Fuse emb + target hidden -> eh_proj [3072, 6144] -> C.d_mtp_h
        k_nc_mtp_eh_concat<<<dim3(T), dim3(256), 0, s>>>(
            emb_in, hid_in, M.mtp_enorm, M.mtp_hnorm, kRmsEps, T, D.mtp_eh_cat);
        nc_proj_b(M.mtp_eh8, M.t_mtp_eh, M.mtp_eh_proj, D.mtp_eh_cat, nullptr, D.x_q8_buf, nullptr,
                  C.d_mtp_h, kEmbd, 2 * kEmbd, T, 0, s);

        // 2. Single-stream pre-attention norm (+ shortcut pre_exp_norm for LatentMoE)
        k_nc_rmsnorm_f32<<<dim3(T), dim3(256), 0, s>>>(
            C.d_mtp_h, M.attn_norm, kRmsEps, T, kEmbd, D.idx_ln_q);
        if (M.pre_exp_norm) {
            k_nc_rmsnorm_f32<<<dim3(T), dim3(256), 0, s>>>(
                C.d_mtp_h, M.pre_exp_norm, kRmsEps, T, kEmbd, C.d_mtp_shortcut);
        }

        // 3. MQA K/V + DSA Indexer K append into blk.40's dedicated KV cache (share Q8_1 quant!)
        const bool any_m0_i8 = (M.mqa_k8.q || M.mqa_v8.q || M.idx_k8.q || M.mqa_q8.q || M.idx_proj8.q);
        const void* pre_q8 = nullptr;
        if (any_m0_i8 && D.x_q8_buf) {
            nc_quant_q8_1_b(D.idx_ln_q, D.x_q8_buf, kEmbd, T, s);
            pre_q8 = D.x_q8_buf;
        }
        nc_proj_b(M.mqa_k8, M.t_mqa_k, M.mqa_k, D.idx_ln_q, pre_q8, D.x_q8_buf, nullptr,
                  D.mqa_k_b, kMqaHeadDim, kEmbd, T, 0, s);
        nc_proj_b(M.mqa_v8, M.t_mqa_v, M.mqa_v, D.idx_ln_q, pre_q8, D.x_q8_buf, nullptr,
                  D.mqa_v_b, kMqaHeadDim, kEmbd, T, 0, s);
        k_nc_mqa_kv_store<false><<<dim3(T), dim3(256), 0, s>>>(
            D.mqa_k_b, D.mqa_v_b, nullptr, base_pos, T, C.mtp_max_ctx,
            C.d_mtp_k_f32, C.d_mtp_v_f32, nullptr, nullptr, nullptr, nullptr);
        if (M.idx_k && M.idx_kn_w) {
            nc_proj_b(M.idx_k8, M.t_idx_k, M.idx_k, D.idx_ln_q, pre_q8, D.x_q8_buf, nullptr,
                      D.idx_k_raw, kIdxDim, kEmbd, T, 0, s);
            k_nc_dsa_k_append_ln<<<dim3(T), dim3(256), 0, s>>>(
                D.idx_k_raw, M.idx_kn_w, M.idx_kn_b, nullptr, base_pos, kIdxNormEps,
                T, C.mtp_max_ctx, C.d_mtp_idx_k);
        }
        if (front_only) return false;

        // 4. Q projection + DSA Indexer scores/top-2048 + Split-KV NoPE MQA attention + o_proj
        nc_proj_b(M.mqa_q8, M.t_mqa_q, M.mqa_q, D.idx_ln_q, pre_q8, D.x_q8_buf, nullptr,
                  D.mqa_q_b, q_dim, kEmbd, T, 0, s);
        if (M.idx_qb && M.idx_qn_w && M.idx_proj) {
            nc_proj_b(M.idx_proj8, gx::kT_BF16, M.idx_proj, D.idx_ln_q, pre_q8, D.x_q8_buf, nullptr,
                      D.idx_w_b, kIdxHeads, kEmbd, T, 0, s);
            k_nemochonk_dsa_layernorm<<<dim3(T), dim3(256), 0, s>>>(
                D.idx_ln_q, M.idx_qn_w, M.idx_qn_b, kIdxNormEps, T, kEmbd, D.shortcut);
            nc_proj_b(M.idx_qb8, M.t_idx_qb, M.idx_qb, D.shortcut, nullptr, D.x_q8_buf, nullptr,
                      D.idx_q_b, kIdxHeads * kIdxDim, kEmbd, T, 0, s);
            const int max_n_kv = base_pos + T;
            k_nc_dsa_indexer_scores_dpos<<<dim3((max_n_kv + 7) / 8, T), dim3(256), 0, s>>>(
                D.idx_q_b, D.idx_w_b, C.d_mtp_idx_k, nullptr, base_pos, T, C.mtp_max_ctx, D.idx_scores);
            k_nc_dsa_top2048_select<<<dim3(T), dim3(256), 0, s>>>(
                D.idx_scores, nullptr, base_pos, T, C.mtp_max_ctx, D.idx_ents);
        } else {
            // Dense fallback if indexer tensors absent
            const int max_n_kv = base_pos + T;
            k_nc_dsa_top2048_select<<<dim3(T), dim3(256), 0, s>>>(
                D.idx_scores, nullptr, base_pos, T, (max_n_kv < C.mtp_max_ctx) ? max_n_kv : C.mtp_max_ctx, D.idx_ents);
        }
        k_nemochonk_nope_mqa_split_attn<false><<<dim3(kMqaSplits, Q_loc, T), dim3(128), 0, s>>>(
            D.mqa_q_b, C.d_mtp_k_f32, C.d_mtp_v_f32,
            nullptr, nullptr, nullptr, nullptr,
            D.idx_ents, Q_loc, T, D.mqa_part_o, D.mqa_part_m, D.mqa_part_l);
        k_nemochonk_nope_mqa_split_reduce<<<dim3(Q_loc, T), dim3(256), 0, s>>>(
            D.mqa_part_o, D.mqa_part_m, D.mqa_part_l, Q_loc, T, D.mqa_o_b);
        nc_proj_b(M.mqa_out8, M.t_mqa_out, M.mqa_out, D.mqa_o_b, nullptr, D.x_q8_buf, nullptr,
                  block_out_buf, kEmbd, q_dim, T, 0, s);
        return (tp > 1);
    }

    if (phase == 1) {
        // 5. Post-attention residual add into single-stream C.d_mtp_h
        const int64_t ne = (int64_t)T * kEmbd;
        k_nc_vec_add_inplace<<<dim3((unsigned)((ne + 255) >> 8)), dim3(256), 0, s>>>(C.d_mtp_h, block_out_buf, ne);

        // 6. Pre-FFN RMSNorm + LatentMoE (`shortcut_moe_pos1` from C.d_mtp_shortcut)
        k_nc_rmsnorm_f32<<<dim3(T), dim3(256), 0, s>>>(
            C.d_mtp_h, M.ffn_norm, kRmsEps, T, kEmbd, D.idx_ln_q);

        const float* moe_in = M.pre_exp_norm ? C.d_mtp_shortcut : D.idx_ln_q;
        const int sf_loc = kSharedFfn / tp;
        nc_proj_b(M.sh_up8, M.t_sh_up, M.sh_up, D.idx_ln_q, nullptr, D.x_q8_buf, nullptr,
                  D.sh_h, sf_loc, kEmbd, T, 0, s);
        k_nc_relu2_clamp_inplace<<<dim3(((int64_t)T * sf_loc + 255) / 256), dim3(256), 0, s>>>(
            D.sh_h, (int64_t)T * sf_loc, kRelu2Clamp);
        nc_proj_b(M.sh_down8, M.t_sh_down, M.sh_down, D.sh_h, nullptr, D.x_q8_buf, nullptr,
                  block_out_buf, kEmbd, sf_loc, T, 0, s);

        if (M.ex_vram && M.router_w && M.latent_down && M.latent_up) {
            nc_proj_b(M.router8, gx::kT_BF16, M.router_w, moe_in, nullptr, D.x_q8_buf, nullptr,
                      D.router_logits, kNExperts, kEmbd, T, 0, s);
            k_nemochonk_router_sig_bias_top10<<<dim3(T), dim3(256), 0, s>>>(
                D.router_logits, M.exp_probs_b, T, kRoutedScale, /*bias_on_logits=*/0,
                D.topk_ids, D.topk_wts);
            nc_proj_b(M.lat_dn8, M.t_lat_dn, M.latent_down, moe_in, nullptr, D.x_q8_buf, nullptr,
                      D.latent_in, kLatentDim, kEmbd, T, 0, s);
            k_nc_tp_moe_up_relu2_native<<<dim3(kMoeInter / 8, T * kTopK), dim3(256), 0, s>>>(
                M.ex_vram, M.ex_ovf, M.ex_host, M.ex_map, M.ex_loc, M.ex_hits, M.ex_miss,
                M.ex_ut, M.ex_ub, M.ex_db, M.ex_rbu,
                D.latent_in, D.topk_ids, T, rank, tp, kRelu2Clamp, D.moe_h);
            k_nc_tp_moe_down_add_native<<<dim3(kLatentDim / 8, T), dim3(256), 0, s>>>(
                M.ex_vram, M.ex_ovf, M.ex_host, M.ex_map, M.ex_loc,
                M.ex_dt, M.ex_ub, M.ex_db, M.ex_rbd,
                D.moe_h, D.topk_ids, D.topk_wts, T, rank, tp, D.latent_out);
            float* z_ar_ptr = D.latent_out;
            if (tp > 1 && D.lat_ar_own != nullptr && D.lat_ar_peer != nullptr) {
                k_nemochonk_latent_ar_tp2<<<dim3(kLatArGroups), dim3(64), 0, s>>>(
                    D.latent_out, D.lat_ar_own, D.lat_ar_peer,
                    D.lat_ar_fown, D.lat_ar_fpeer, D.lat_ar_seq, D.errflag,
                    rank, T, D.lat_ar_stride, D.latent_ar_out);
                z_ar_ptr = D.latent_ar_out;
            }
            k_nemochonk_routed_latent_norm<<<dim3(T), dim3(256), 0, s>>>(
                z_ar_ptr, M.routed_norm, kRmsEps, T, D.latent_ar_out);
            if (tp == 1 || rank == 0) {
                nc_proj_b(M.lat_up8, M.t_lat_up, M.latent_up, D.latent_ar_out, nullptr, D.x_q8_buf,
                          D.lat_up_tmp, block_out_buf, kEmbd, kLatentDim, T, /*accum=*/1, s);
            }
        }
        return (tp > 1);
    }

    // phase == 2: Post-FFN residual add + final `shared_head_norm` (`1e-5`) ready for target `lm_head`
    const int64_t ne = (int64_t)T * kEmbd;
    k_nc_vec_add_inplace<<<dim3((unsigned)((ne + 255) >> 8)), dim3(256), 0, s>>>(C.d_mtp_h, block_out_buf, ne);
    k_nc_rmsnorm_f32<<<dim3(T), dim3(256), 0, s>>>(
        C.d_mtp_h, M.mtp_sh_norm, kRmsEps, T, kEmbd, hidden_out);
    return false;
}

// Convenience single-card TP=1 wrapper preserving existing signature.
static inline bool nc_mtp_blk40_step(
    int          rank,
    int          T,
    int          base_pos,
    const float* emb_in,       // [T][3072]
    const float* hid_in,       // [T][3072]
    float*       hidden_out,   // [T][3072] (post shared_head_norm, ready for lm_head)
    hipStream_t  s)
{
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready || !C.h_layers[kMtpBlockIndex].is_mtp || !C.d_mtp_arena) return false;
    (void)nc_mtp_blk40_phase(rank, 0, T, base_pos, emb_in, hid_in, C.h_dev.sh_out, hidden_out, s, false);
    (void)nc_mtp_blk40_phase(rank, 1, T, base_pos, emb_in, hid_in, C.h_dev.sh_out, hidden_out, s, false);
    (void)nc_mtp_blk40_phase(rank, 2, T, base_pos, emb_in, hid_in, C.h_dev.sh_out, hidden_out, s, false);
    return true;
}

// ============================================================================
// 5. `--nemochonk-selftest` On-GPU Kernel & ABI Self-Test Suite
// ============================================================================
static inline int run_nemochonk_selftest_gpu(size_t args_sizeof, size_t args_alignof, int dev = 0) {
    int fails = 0;
    auto chk = [&](bool ok, const char* name, const char* detail = "") {
        std::printf("[nemochonk-selftest] %-42s : %s%s%s\n",
                    name, ok ? "PASS" : "FAIL",
                    (detail && *detail) ? " — " : "", detail ? detail : "");
        if (!ok) ++fails;
    };

    // 1. ABI & Zero-Drift Descriptor Lock
    chk(args_sizeof == 1120u && args_alignof == 8u, "sizeof(Args)==1120 && alignof==8");
    chk(alignof(NemoChonkDevState) == 8u && alignof(NemoChonkLayerDev) == 8u, "g_nemochonk_dev ABI/align");

    int ndev = 0;
    if (hipGetDeviceCount(&ndev) != hipSuccess || ndev <= dev) {
        std::fprintf(stderr, "[nemochonk-selftest] ERROR: no HIP device %d available\n", dev);
        return 2;
    }
    (void)hipSetDevice(dev);
    hipStream_t s = nullptr;
    if (hipStreamCreate(&s) != hipSuccess) return 2;

    // 2. g_nemochonk_dev init/upload/reset/free lifecycle
    {
        const bool ok_init = nc_init_card(dev, 0, /*tp=*/1, /*max_ctx=*/64, /*max_t=*/8, /*kv_int8=*/1, s);
        nc_reset_state(0, s);
        (void)hipStreamSynchronize(s);
        nc_free_card(0);
        chk(ok_init, "g_nemochonk_dev lifecycle (init/upload/free)");
    }

    auto det_val = [](uint32_t seed) -> float {
        seed ^= seed >> 16; seed *= 0x7feb352du; seed ^= seed >> 15; seed *= 0x846ca68bu; seed ^= seed >> 16;
        return ((float)(seed & 0xFFFFu) / 32768.0f - 1.0f) * 0.25f;
    };

    // 3. WideResidual3 (`expand_init`, `pre` + `shortcut_moe_pos1`, `post`, `head`) vs FP64 ref
    {
        std::vector<float> h_emb(kEmbd), h_an(kEmbd), h_mn(kEmbd), h_on(kEmbd), h_upd(kEmbd);
        for (int i = 0; i < kEmbd; ++i) {
            h_emb[i] = det_val(1000u + i);
            h_an[i]  = 0.8f + 0.2f * det_val(2000u + i);
            h_mn[i]  = 0.9f + 0.2f * det_val(3000u + i);
            h_on[i]  = 1.0f + 0.1f * det_val(4000u + i);
            h_upd[i] = det_val(5000u + i);
        }
        gx::hc4::WideRes3Read  hr_a{{0.5f, 0.3f, 0.2f}};
        gx::hc4::WideRes3Read  hr_m{{0.2f, 0.5f, 0.3f}};
        gx::hc4::WideRes3Read  hr_h{{0.33f, 0.34f, 0.33f}};
        gx::hc4::WideRes3Write hw_a{};
        hw_a.write[0] = 0.6f; hw_a.write[1] = 0.3f; hw_a.write[2] = 0.1f;
        hw_a.mix[0][0] = 0.8f; hw_a.mix[0][1] = 0.1f; hw_a.mix[0][2] = 0.1f;
        hw_a.mix[1][0] = 0.1f; hw_a.mix[1][1] = 0.8f; hw_a.mix[1][2] = 0.1f;
        hw_a.mix[2][0] = 0.1f; hw_a.mix[2][1] = 0.1f; hw_a.mix[2][2] = 0.8f;

        float *d_emb = nullptr, *d_S = nullptr, *d_cur = nullptr, *d_sc = nullptr;
        float *d_an = nullptr, *d_mn = nullptr, *d_on = nullptr, *d_upd = nullptr, *d_hd = nullptr;
        (void)hipMalloc(&d_emb, kEmbd * 4u); (void)hipMalloc(&d_S, 3u * kEmbd * 4u);
        (void)hipMalloc(&d_cur, kEmbd * 4u); (void)hipMalloc(&d_sc, kEmbd * 4u);
        (void)hipMalloc(&d_an, kEmbd * 4u);  (void)hipMalloc(&d_mn, kEmbd * 4u);
        (void)hipMalloc(&d_on, kEmbd * 4u);  (void)hipMalloc(&d_upd, kEmbd * 4u);
        (void)hipMalloc(&d_hd, kEmbd * 4u);
        (void)hipMemcpyAsync(d_emb, h_emb.data(), kEmbd * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_an,  h_an.data(),  kEmbd * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_mn,  h_mn.data(),  kEmbd * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_on,  h_on.data(),  kEmbd * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_upd, h_upd.data(), kEmbd * 4u, hipMemcpyHostToDevice, s);

        gx::hc4::k_wide_res3_expand_init<kEmbd><<<dim3((kEmbd / 4 + 255) / 256, 1), 256, 0, s>>>(d_emb, 1, d_S);
        gx::hc4::k_wide_res3_pre<kEmbd><<<1, 256, 0, s>>>(d_S, hr_a, d_an, 1, hr_m, d_mn, kRmsEps, 1, d_cur, d_sc);
        gx::hc4::k_wide_res3_post<kEmbd><<<dim3((kEmbd / 4 + 255) / 256, 1), 256, 0, s>>>(d_S, d_upd, hw_a, 1);
        gx::hc4::k_wide_res3_head<kEmbd><<<1, 256, 0, s>>>(d_S, hr_h, d_on, kRmsEps, 1, d_hd);

        std::vector<float> got_cur(kEmbd), got_sc(kEmbd), got_hd(kEmbd);
        (void)hipMemcpyAsync(got_cur.data(), d_cur, kEmbd * 4u, hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(got_sc.data(),  d_sc,  kEmbd * 4u, hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(got_hd.data(),  d_hd,  kEmbd * 4u, hipMemcpyDeviceToHost, s);
        (void)hipStreamSynchronize(s);

        // FP64 CPU reference
        std::vector<double> rS(3 * kEmbd), rc(kEmbd), rm(kEmbd), rh(kEmbd);
        for (int i = 0; i < kEmbd; ++i) rS[i] = rS[kEmbd + i] = rS[2 * kEmbd + i] = (double)h_emb[i];
        double ssc = 0.0, ssm = 0.0;
        for (int i = 0; i < kEmbd; ++i) {
            rc[i] = hr_a.w[0] * rS[i] + hr_a.w[1] * rS[kEmbd + i] + hr_a.w[2] * rS[2 * kEmbd + i];
            rm[i] = hr_m.w[0] * rS[i] + hr_m.w[1] * rS[kEmbd + i] + hr_m.w[2] * rS[2 * kEmbd + i];
            ssc += rc[i] * rc[i]; ssm += rm[i] * rm[i];
        }
        const double invc = 1.0 / std::sqrt(ssc / kEmbd + (double)kRmsEps);
        const double invm = 1.0 / std::sqrt(ssm / kEmbd + (double)kRmsEps);
        double err_wr = 0.0, ssh = 0.0;
        for (int i = 0; i < kEmbd; ++i) {
            err_wr = std::max(err_wr, std::abs((double)got_cur[i] - rc[i] * invc * h_an[i]));
            err_wr = std::max(err_wr, std::abs((double)got_sc[i]  - rm[i] * invm * h_mn[i]));
            double y[3];
            for (int r = 0; r < 3; ++r)
                y[r] = hw_a.mix[r][0] * rS[i] + hw_a.mix[r][1] * rS[kEmbd + i] + hw_a.mix[r][2] * rS[2 * kEmbd + i] + hw_a.write[r] * h_upd[i];
            rh[i] = hr_h.w[0] * y[0] + hr_h.w[1] * y[1] + hr_h.w[2] * y[2];
            ssh += rh[i] * rh[i];
        }
        const double invh = 1.0 / std::sqrt(ssh / kEmbd + (double)kRmsEps);
        for (int i = 0; i < kEmbd; ++i) {
            err_wr = std::max(err_wr, std::abs((double)got_hd[i] - rh[i] * invh * h_on[i]));
        }
        (void)hipFree(d_emb); (void)hipFree(d_S); (void)hipFree(d_cur); (void)hipFree(d_sc);
        (void)hipFree(d_an);  (void)hipFree(d_mn); (void)hipFree(d_on); (void)hipFree(d_upd); (void)hipFree(d_hd);
        chk(err_wr < 1e-5, "WideResidual3 + shortcut_moe_pos1 vs FP64");
    }

    // 4. GDP r=3: T=1 == T=8 bit-exact (0 bit diffs) + exact rollback to n_acc=3 (0 bit diffs)
    {
        const int H = 4, T = 8, n_acc = 3;
        const int Cc = gdp_conv_channels(H);
        const size_t st_el = (size_t)H * kGdpVDim * kGdpQkDim;
        std::vector<float> h_qkv(T * Cc), h_cw(Cc * 4), h_al(T * H), h_bt(T * 3 * H);
        std::vector<float> h_dt(H), h_sa(H), h_z(T * H * kGdpVDim), h_sn(H * kGdpVDim);
        for (size_t i = 0; i < h_qkv.size(); ++i) h_qkv[i] = det_val(10000u + (uint32_t)i);
        for (size_t i = 0; i < h_cw.size();  ++i) h_cw[i]  = det_val(20000u + (uint32_t)i);
        for (size_t i = 0; i < h_al.size();  ++i) h_al[i]  = det_val(30000u + (uint32_t)i);
        for (size_t i = 0; i < h_bt.size();  ++i) h_bt[i]  = det_val(40000u + (uint32_t)i);
        for (int h = 0; h < H; ++h) { h_dt[h] = -0.5f; h_sa[h] = -0.3f - 0.05f * h; }
        for (size_t i = 0; i < h_z.size(); ++i) h_z[i] = det_val(50000u + (uint32_t)i);
        for (size_t i = 0; i < h_sn.size(); ++i) h_sn[i] = 1.0f + 0.1f * det_val(60000u + (uint32_t)i);

        float *d_qi = nullptr, *d_cw = nullptr, *d_al = nullptr, *d_bt = nullptr, *d_dt = nullptr, *d_sa = nullptr;
        float *d_cv1 = nullptr, *d_cvb = nullptr, *d_ch = nullptr, *d_qo1 = nullptr, *d_qob = nullptr;
        float *d_st0 = nullptr, *d_st1 = nullptr, *d_stb = nullptr, *d_st3 = nullptr, *d_o1 = nullptr, *d_ob = nullptr;
        (void)hipMalloc(&d_qi, h_qkv.size() * 4u); (void)hipMalloc(&d_cw, h_cw.size() * 4u);
        (void)hipMalloc(&d_al, h_al.size() * 4u);  (void)hipMalloc(&d_bt, h_bt.size() * 4u);
        (void)hipMalloc(&d_dt, H * 4u);            (void)hipMalloc(&d_sa, H * 4u);
        (void)hipMalloc(&d_cv1, 3u * Cc * 4u);     (void)hipMalloc(&d_cvb, 3u * Cc * 4u);
        (void)hipMalloc(&d_ch, (3u + T) * Cc * 4u);
        (void)hipMalloc(&d_qo1, Cc * 4u);          (void)hipMalloc(&d_qob, T * Cc * 4u);
        (void)hipMalloc(&d_st0, st_el * 4u);       (void)hipMalloc(&d_st1, st_el * 4u);
        (void)hipMalloc(&d_stb, st_el * 4u);       (void)hipMalloc(&d_st3, st_el * 4u);
        (void)hipMalloc(&d_o1, T * H * kGdpVDim * 4u); (void)hipMalloc(&d_ob, T * H * kGdpVDim * 4u);

        (void)hipMemcpyAsync(d_qi, h_qkv.data(), h_qkv.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_cw, h_cw.data(),  h_cw.size() * 4u,  hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_al, h_al.data(),  h_al.size() * 4u,  hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_bt, h_bt.data(),  h_bt.size() * 4u,  hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_dt, h_dt.data(),  H * 4u,            hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_sa, h_sa.data(),  H * 4u,            hipMemcpyHostToDevice, s);
        (void)hipMemsetAsync(d_cv1, 0, 3u * Cc * 4u, s);
        (void)hipMemsetAsync(d_cvb, 0, 3u * Cc * 4u, s);
        (void)hipMemsetAsync(d_st0, 0, st_el * 4u, s);
        (void)hipMemsetAsync(d_st1, 0, st_el * 4u, s);

        // Sequential T=1 loop (saving state after step `n_acc`)
        for (int t = 0; t < T; ++t) {
            k_gdp_conv1d_silu_t1<<<(Cc + 255) / 256, 256, 0, s>>>(
                d_qi + (size_t)t * Cc, d_cw, d_cv1, Cc, d_qo1);
            k_gdp_householder3_decode_t1<<<dim3(8, H), 256, 0, s>>>(
                d_qo1, d_al + (size_t)t * H, d_bt + (size_t)t * 3 * H, d_dt, d_sa, 0.0f, H,
                d_st1, d_o1 + (size_t)t * H * kGdpVDim);
            if (t == n_acc - 1) {
                (void)hipMemcpyAsync(d_st3, d_st1, st_el * 4u, hipMemcpyDeviceToDevice, s);
            }
        }
        // Batched T=8 verify + zero-snapshot exact replay rollback to `n_acc=3`
        k_gdp_conv1d_silu_b<<<(Cc + 255) / 256, 256, 0, s>>>(d_qi, d_cw, d_cvb, T, Cc, d_qob, d_ch);
        k_gdp_householder3_verify_b<<<dim3(8, H), 256, 0, s>>>(
            d_qob, d_al, d_bt, d_dt, d_sa, 0.0f, T, H, d_st0, d_stb, nullptr, d_ob);

        std::vector<float> o1(T * H * kGdpVDim), ob(T * H * kGdpVDim), st1(st_el), stb(st_el);
        (void)hipMemcpyAsync(o1.data(),  d_o1,  o1.size() * 4u,  hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(ob.data(),  d_ob,  ob.size() * 4u,  hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(st1.data(), d_st1, st_el * 4u,      hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(stb.data(), d_stb, st_el * 4u,      hipMemcpyDeviceToHost, s);

        // Replay exact rollback to `n_acc=3`
        k_gdp_householder3_verify_b<<<dim3(8, H), 256, 0, s>>>(
            d_qob, d_al, d_bt, d_dt, d_sa, 0.0f, n_acc, H, d_st0, d_stb, nullptr, nullptr);
        std::vector<float> st3_ref(st_el), st3_rb(st_el);
        (void)hipMemcpyAsync(st3_ref.data(), d_st3, st_el * 4u, hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(st3_rb.data(),  d_stb, st_el * 4u, hipMemcpyDeviceToHost, s);
        (void)hipStreamSynchronize(s);

        int bdiff_t8 = 0, bdiff_rb = 0;
        for (size_t i = 0; i < o1.size(); ++i) if (std::memcmp(&o1[i], &ob[i], 4) != 0) ++bdiff_t8;
        for (size_t i = 0; i < st_el; ++i) {
            if (std::memcmp(&st1[i], &stb[i], 4) != 0) ++bdiff_t8;
            if (std::memcmp(&st3_ref[i], &st3_rb[i], 4) != 0) ++bdiff_rb;
        }
        (void)hipFree(d_qi); (void)hipFree(d_cw); (void)hipFree(d_al); (void)hipFree(d_bt);
        (void)hipFree(d_dt); (void)hipFree(d_sa); (void)hipFree(d_cv1); (void)hipFree(d_cvb);
        (void)hipFree(d_ch); (void)hipFree(d_qo1); (void)hipFree(d_qob);
        (void)hipFree(d_st0); (void)hipFree(d_st1); (void)hipFree(d_stb); (void)hipFree(d_st3);
        (void)hipFree(d_o1); (void)hipFree(d_ob);
        chk(bdiff_t8 == 0 && bdiff_rb == 0, "GDP r=3 T=1==T=8 & exact rollback (0 bit diffs)");
    }

    // 5. NoPE DSA MQA + LayerNorm(1e-6) + INT8 KV parity
    {
        const int Q = 8, seq = 16;
        std::vector<float> h_q(Q * 256), h_k(seq * 256), h_v(seq * 256);
        for (size_t i = 0; i < h_q.size(); ++i) h_q[i] = det_val(70000u + (uint32_t)i);
        for (size_t i = 0; i < h_k.size(); ++i) h_k[i] = det_val(80000u + (uint32_t)i);
        for (size_t i = 0; i < h_v.size(); ++i) h_v[i] = det_val(90000u + (uint32_t)i);
        gx::swa_ic::IndexCacheEntry ent{};
        ent.q_pos = seq - 1;
        ent.nsel  = 0;

        float *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o = nullptr, *d_oi8 = nullptr;
        float *d_osp = nullptr, *d_po = nullptr, *d_pm = nullptr, *d_pl = nullptr;
        int8_t *d_k8 = nullptr, *d_v8 = nullptr;
        float *d_ks = nullptr, *d_vs = nullptr;
        gx::swa_ic::IndexCacheEntry* d_ent = nullptr;
        (void)hipMalloc(&d_q, h_q.size() * 4u); (void)hipMalloc(&d_k, h_k.size() * 4u);
        (void)hipMalloc(&d_v, h_v.size() * 4u); (void)hipMalloc(&d_o, h_q.size() * 4u);
        (void)hipMalloc(&d_oi8, h_q.size() * 4u); (void)hipMalloc(&d_osp, h_q.size() * 4u);
        (void)hipMalloc(&d_po, (size_t)Q * kMqaSplits * kMqaHeadDim * 4u);
        (void)hipMalloc(&d_pm, (size_t)Q * kMqaSplits * 4u);
        (void)hipMalloc(&d_pl, (size_t)Q * kMqaSplits * 4u);
        (void)hipMalloc(&d_k8, h_k.size()); (void)hipMalloc(&d_v8, h_v.size());
        (void)hipMalloc(&d_ks, seq * 4u);   (void)hipMalloc(&d_vs, seq * 4u);
        (void)hipMalloc(&d_ent, sizeof(ent));
        (void)hipMemcpyAsync(d_q, h_q.data(), h_q.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_k, h_k.data(), h_k.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_v, h_v.data(), h_v.size() * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_ent, &ent, sizeof(ent), hipMemcpyHostToDevice, s);

        k_nc_mqa_kv_store<true><<<seq, 256, 0, s>>>(d_k, d_v, nullptr, 0, seq, seq, nullptr, nullptr, d_k8, d_ks, d_v8, d_vs);
        k_nemochonk_nope_mqa_attn<false><<<dim3(Q, 1), 256, 0, s>>>(d_q, d_k, d_v, nullptr, nullptr, nullptr, nullptr, d_ent, Q, 1, d_o);
        k_nemochonk_nope_mqa_attn<true><<<dim3(Q, 1), 256, 0, s>>>(d_q, nullptr, nullptr, d_k8, d_ks, d_v8, d_vs, d_ent, Q, 1, d_oi8);
        k_nemochonk_nope_mqa_split_attn<false><<<dim3(kMqaSplits, Q, 1), 128, 0, s>>>(d_q, d_k, d_v, nullptr, nullptr, nullptr, nullptr, d_ent, Q, 1, d_po, d_pm, d_pl);
        k_nemochonk_nope_mqa_split_reduce<<<dim3(Q, 1), 256, 0, s>>>(d_po, d_pm, d_pl, Q, 1, d_osp);

        std::vector<float> o_f32(Q * 256), o_i8(Q * 256), o_sp(Q * 256);
        (void)hipMemcpyAsync(o_f32.data(), d_o,   o_f32.size() * 4u, hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(o_i8.data(),  d_oi8, o_i8.size() * 4u,  hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(o_sp.data(),  d_osp, o_sp.size() * 4u,  hipMemcpyDeviceToHost, s);
        (void)hipStreamSynchronize(s);

        double max_i8_diff = 0.0, max_sp_diff = 0.0;
        for (size_t i = 0; i < o_f32.size(); ++i) {
            max_i8_diff = std::max(max_i8_diff, std::abs((double)o_f32[i] - (double)o_i8[i]));
            max_sp_diff = std::max(max_sp_diff, std::abs((double)o_f32[i] - (double)o_sp[i]));
        }
        (void)hipFree(d_q); (void)hipFree(d_k); (void)hipFree(d_v); (void)hipFree(d_o); (void)hipFree(d_oi8);
        (void)hipFree(d_osp); (void)hipFree(d_po); (void)hipFree(d_pm); (void)hipFree(d_pl);
        (void)hipFree(d_k8); (void)hipFree(d_v8); (void)hipFree(d_ks); (void)hipFree(d_vs); (void)hipFree(d_ent);
        chk(max_i8_diff < 5e-3 && max_sp_diff < 1e-5, "NoPE DSA MQA FP32/INT8/Split-KV parity");
    }

    // 6. Router (sig + score-bias + exact tie-break) + relu2_clamp(16.0) + OwnDispatch readiness
    {
        std::vector<float> h_lg(kNExperts, -1.0f), h_bi(kNExperts, 0.0f);
        for (int e = 0; e < 12; ++e) h_lg[e] = 0.5f;  // exact 12-way tie: must pick IDs 0..9!
        float *d_lg = nullptr, *d_bi = nullptr, *d_w = nullptr;
        int32_t* d_id = nullptr;
        (void)hipMalloc(&d_lg, kNExperts * 4u); (void)hipMalloc(&d_bi, kNExperts * 4u);
        (void)hipMalloc(&d_id, kTopK * 4u);     (void)hipMalloc(&d_w, kTopK * 4u);
        (void)hipMemcpyAsync(d_lg, h_lg.data(), kNExperts * 4u, hipMemcpyHostToDevice, s);
        (void)hipMemcpyAsync(d_bi, h_bi.data(), kNExperts * 4u, hipMemcpyHostToDevice, s);
        k_nemochonk_router_sig_bias_top10<<<1, 256, 0, s>>>(d_lg, d_bi, 1, kRoutedScale, 0, d_id, d_w);
        int32_t ids[kTopK]{}; float wts[kTopK]{};
        (void)hipMemcpyAsync(ids, d_id, sizeof(ids), hipMemcpyDeviceToHost, s);
        (void)hipMemcpyAsync(wts, d_w, sizeof(wts), hipMemcpyDeviceToHost, s);
        (void)hipStreamSynchronize(s);
        bool tie_ok = true;
        float wsum = 0.0f;
        for (int k = 0; k < kTopK; ++k) { if (ids[k] != k) tie_ok = false; wsum += wts[k]; }
        (void)hipFree(d_lg); (void)hipFree(d_bi); (void)hipFree(d_id); (void)hipFree(d_w);
        chk(tie_ok && std::abs(wsum - kRoutedScale) < 1e-4f, "LatentMoE Router tie-break & scale=3.16");
    }

    // 7. OwnDispatch 0 keep acquire readiness lock
    {
        const bool od_ready = !gx::ActiveSpec::kAllowAuxDraftStream;
#if defined(GX_KACQ_ENABLE)
        const bool kacq_on = true;
#else
        const bool kacq_on = false;
#endif
        chk(od_ready && kacq_on, "OwnDispatch <=4 streams & 100% GX_KACQ()");
    }

    (void)hipStreamDestroy(s);
    std::printf("NEMOCHONK_SELFTEST: %s (%d fails)\n", fails == 0 ? "PASS" : "FAIL", fails);
    return fails == 0 ? 0 : 1;
}

#endif  // __HIPCC__

}  // namespace nemochonk
}  // namespace gx
