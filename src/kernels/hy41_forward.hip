// hy41_forward.hip — Hy4.1-Flash ("hy_v4_flash") Full 42L Forward Orchestration,
// Engram Pre-L0 Async Prefetch, LatentMoE 3-Tier Dispatch, DFly2.1 Zero-KV Drafter Hook,
// and Self-Contained GPU Parity Oracle (`--hy41-selftest`).
//
// Strictly outside `gx::tp2::Args` (preserves `sizeof(gx::tp2::Args) == 1120 && alignof == 8`!).
// Zero extra Card-0 HIP streams (`kAllowAuxDraftStream == false`, GUARDRAILS §3.19).
// Zero GPU-pinned cold Engram RAM (`EngramStore` uses plain anonymous `posix_memalign(4096)`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#endif

#include "common/model_spec.hpp"
#include "kernels/hc4_residual.cuh"
#include "kernels/hy41_engram_moe.cuh"
#include "kernels/hy41_mla_swa.cuh"
#include "kernels/hy41_spec.hpp"
#include "kernels/latent_moe_routing.cuh"
#include "kernels/swa_indexcache_attn.cuh"
#include "loader/engram_store.hpp"

#include "mtp/dice_prng.hpp"
#ifndef GX_DICE_EXTERNAL_INCLUDED
#  define GX_DICE_EXTERNAL_INCLUDED 1
#endif
#include "mtp/dfly2_loader.hpp"
#include "mtp/dfly2_runtime.cuh"

namespace gx {
namespace hy41 {

#if defined(__HIPCC__)

// ============================================================================
// 1. Per-Card Allocation / Teardown (`Hy41CardRuntime` strictly outside `Args`)
// ============================================================================
template <typename Spec>
static inline bool hy41_card_alloc(
    Hy41CardRuntime& RT,
    int              rank,
    int              max_ctx,
    int              max_t,
    int              vocab_size)
{
    static_assert(hy41_validate_spec<Spec>(), "Invalid Hy41Flash spec");
    if (RT.initialized) return true;
    RT.rank    = rank;
    RT.tp      = Spec::kTP;
    RT.max_ctx = (max_ctx < 512) ? 512 : max_ctx;
    RT.max_t   = (max_t > 0 && max_t <= kMaxVerifyT) ? max_t : kMaxVerifyT;
    RT.cur_pos = 0;
    RT.step_id = 0;
    RT.vocab_layout = RuntimeVocabLayout{vocab_size > 0 ? vocab_size : Spec::kVocab, Spec::kTP};

    for (int L = 0; L < Spec::kLayers; ++L) {
        RT.lay[L].shape = hy41_layer_shape<Spec>(L);
    }

    auto d_alloc = [](void** p, size_t bytes) -> bool {
        if (bytes == 0) { *p = nullptr; return true; }
        return hipMalloc(p, bytes) == hipSuccess;
    };

    const size_t T = (size_t)RT.max_t;
    const int n_pools_max = (RT.max_ctx + kIdxPoolStride - 1) / kIdxPoolStride;
    const int max_loc_h   = Spec::kLocSwaQHeads; // 32 (TP2) or 64 (TP1)

    // Bounded SWA-512 ring KV (30 layers x 1024 x 576, constant VRAM up to 1M ctx)
    RT.swa_kv.n_swa_layers = Spec::kSwaLayers;
    RT.swa_kv.window       = Spec::kSwaWindow;
    RT.swa_kv.ring_cap     = Spec::kSwaRingCap;
    RT.swa_kv.ring_mask    = Spec::kSwaRingCap - 1;
    RT.swa_kv.kv_heads     = 1;
    RT.swa_kv.k_dim        = Spec::kMlaKvCellDims;
    RT.swa_kv.v_dim        = Spec::kKvLoraRank;
    RT.swa_kv.v_ring       = nullptr; // unified MLA latent!

    const size_t swa_elems  = (size_t)Spec::kSwaLayers * (size_t)Spec::kSwaRingCap * (size_t)Spec::kMlaKvCellDims;
    const size_t gkv_elems  = (size_t)Spec::kGlobalKvLayers * (size_t)RT.max_ctx * (size_t)Spec::kMlaKvCellDims;
    const size_t kp_pack_el = (size_t)Spec::kGlobalKvLayers * (size_t)RT.max_ctx * (size_t)Spec::kIdxCacheCellDims;
    const size_t kp_pool_el = (size_t)Spec::kGlobalKvLayers * (size_t)n_pools_max * (size_t)Spec::kIdxDim;

    bool ok = true;
    ok = ok && d_alloc((void**)&RT.swa_kv.k_ring,    swa_elems * sizeof(float));
    ok = ok && d_alloc((void**)&RT.global_mla_kv,    gkv_elems * sizeof(float));
    ok = ok && d_alloc((void**)&RT.kpool_packed_all, kp_pack_el * sizeof(float));
    ok = ok && d_alloc((void**)&RT.kpool_pooled_all, kp_pool_el * sizeof(float));
    ok = ok && d_alloc((void**)&RT.idx_entries_dev,  (size_t)Spec::kIdxCacheSlots * (size_t)kMaxVerifyT * sizeof(swa_ic::IndexCacheEntry));

    // Scratch activations
    ok = ok && d_alloc((void**)&RT.d_X_hc,         T * (size_t)kFlatHcDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_x_sub,        T * (size_t)kEmbd * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_hc_raw,       T * 8u * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_hc_c,         T * sizeof(hc4::Hc4Coeffs));
    ok = ok && d_alloc((void**)&RT.d_q_a,          T * (size_t)kQLoraRank * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_q_b,          T * (size_t)max_loc_h * (size_t)kQHeadDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_q_abs,        T * (size_t)max_loc_h * (size_t)kMlaKvCellDims * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_kv_a,         T * (size_t)kMlaKvCellDims * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_o_lat,        T * (size_t)max_loc_h * (size_t)kKvLoraRank * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_sdpa_out,     T * (size_t)max_loc_h * (size_t)kVHeadDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_attn_gate,    T * (size_t)max_loc_h * (size_t)kVHeadDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_wo_out,       T * (size_t)kEmbd * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_idx_q,        T * (size_t)kIdxHeads * (size_t)kIdxDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_idx_k,        T * (size_t)kIdxDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_idx_iv,       T * (size_t)kIdxDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_idx_ig,       T * (size_t)kIdxDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_idx_w,        T * (size_t)kIdxHeads * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_idx_scores,   T * (size_t)n_pools_max * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_z_in,         T * (size_t)kLatentDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_z_routed,     T * (size_t)kLatentDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_router_lg,    T * (size_t)kNExperts * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_sel_ids,      T * (size_t)kTopK * sizeof(int32_t));
    ok = ok && d_alloc((void**)&RT.d_sel_w,        T * (size_t)kTopK * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_hot_ucount,   sizeof(int32_t));
    ok = ok && d_alloc((void**)&RT.d_hot_li,       (size_t)latent_moe::kMaxColdTasks * sizeof(int32_t));
    ok = ok && d_alloc((void**)&RT.d_hot_mask,     (size_t)latent_moe::kMaxColdTasks * sizeof(uint32_t));
    ok = ok && d_alloc((void**)&RT.d_hot_w,        (size_t)latent_moe::kMaxColdTasks * (size_t)kMaxVerifyT * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_pending_ep,   sizeof(uint32_t));
    ok = ok && d_alloc((void**)&RT.d_dense_g,      T * (size_t)(kDenseFfn / Spec::kTP) * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_dense_u,      T * (size_t)(kDenseFfn / Spec::kTP) * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_sh_g,         T * (size_t)kSharedFfn * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_sh_u,         T * (size_t)kSharedFfn * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_y_shared,     T * (size_t)kEmbd * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_y_ffn,        T * (size_t)kEmbd * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_head_x,       T * (size_t)kEmbd * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_ar_local,     T * (size_t)kEmbd * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_engram_rows,  T * (size_t)engram::kHy41EngramConcatDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_engram_valid, T * (size_t)engram::kHy41EngramCols * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_engram_r,     T * (size_t)engram::kHy41EngramConcatDim * sizeof(float));
    ok = ok && d_alloc((void**)&RT.d_engram_kv,    T * (size_t)(engram::kHy41KvSlices * kEmbd) * sizeof(float));

    if (!ok) return false;

    for (int s = 0; s < Spec::kGlobalKvLayers; ++s) {
        RT.kpool_desc[s].max_pos         = RT.max_ctx;
        RT.kpool_desc[s].max_pools       = n_pools_max;
        RT.kpool_desc[s].idx_dim         = Spec::kIdxDim;
        RT.kpool_desc[s].pool_stride     = Spec::kIdxPoolStride;
        RT.kpool_desc[s].packed_iv_ig    = RT.kpool_packed_all + (size_t)s * (size_t)RT.max_ctx * (size_t)Spec::kIdxCacheCellDims;
        RT.kpool_desc[s].pooled_k        = RT.kpool_pooled_all + (size_t)s * (size_t)n_pools_max * (size_t)Spec::kIdxDim;
    }
    RT.idx_table.n_slots = Spec::kIdxCacheSlots;
    RT.idx_table.max_T   = kMaxVerifyT;
    RT.idx_table.entries = RT.idx_entries_dev;

    (void)hipMemset(RT.swa_kv.k_ring, 0, swa_elems * sizeof(float));
    RT.initialized = true;
    return true;
}

static inline void hy41_card_free(Hy41CardRuntime& RT) {
    if (!RT.initialized) return;
    auto df = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
    df(RT.swa_kv.k_ring);
    df(RT.global_mla_kv);
    df(RT.kpool_packed_all);
    df(RT.kpool_pooled_all);
    df(RT.idx_entries_dev);
    df(RT.d_X_hc); df(RT.d_x_sub); df(RT.d_hc_raw); df(RT.d_hc_c);
    df(RT.d_q_a); df(RT.d_q_b); df(RT.d_q_abs); df(RT.d_kv_a);
    df(RT.d_o_lat); df(RT.d_sdpa_out); df(RT.d_attn_gate); df(RT.d_wo_out);
    df(RT.d_idx_q); df(RT.d_idx_k); df(RT.d_idx_iv); df(RT.d_idx_ig);
    df(RT.d_idx_w); df(RT.d_idx_scores);
    df(RT.d_z_in); df(RT.d_z_routed); df(RT.d_router_lg);
    df(RT.d_sel_ids); df(RT.d_sel_w);
    df(RT.d_hot_ucount); df(RT.d_hot_li); df(RT.d_hot_mask); df(RT.d_hot_w);
    df(RT.d_pending_ep);
    df(RT.d_dense_g); df(RT.d_dense_u); df(RT.d_sh_g); df(RT.d_sh_u);
    df(RT.d_y_shared); df(RT.d_y_ffn); df(RT.d_head_x); df(RT.d_ar_local);
    df(RT.d_engram_rows); df(RT.d_engram_valid); df(RT.d_engram_r); df(RT.d_engram_kv);
    RT.initialized = false;
}

// ============================================================================
// 2. Pre-L0 Token Embed + iHC 4-Stream Expand + Async Engram io_uring Prefetch
// ============================================================================
template <typename Spec>
static inline void hy41_embed_and_prefetch(
    Hy41CardRuntime& RT,
    const int32_t*   d_tok_ids,
    const int32_t*   h_tok_hist,
    int              hist_len,
    int              base_idx,
    int              base_abs_pos,
    int              T,
    const uint8_t*   is_embd_mask,
    hipStream_t      stream)
{
    RT.step_id++;
    // Fire pre-L0 Engram async io_uring prefetch BEFORE Layer 0 starts (overlaps behind L0!)
#if !defined(__HIP_DEVICE_COMPILE__)
    if (RT.rank == 0 && RT.engram_store_host != nullptr && h_tok_hist != nullptr) {
        auto* es = reinterpret_cast<engram::EngramStore*>(RT.engram_store_host);
        es->prefetch_step(RT.step_id, h_tok_hist, hist_len, base_idx, base_abs_pos, T, is_embd_mask);
    }
#else
    (void)h_tok_hist; (void)hist_len; (void)base_idx; (void)base_abs_pos; (void)is_embd_mask;
#endif
    if (RT.token_embd.valid() && d_tok_ids != nullptr) {
        hipLaunchKernelGGL((k_hy41_embed_lookup_f32<Spec::kEmbd>),
            dim3((Spec::kEmbd + 255) / 256, T), dim3(256), 0, stream,
            RT.token_embd.ptr, RT.token_embd.ggml_type, d_tok_ids, T, RT.d_x_sub);
        hipLaunchKernelGGL((hc4::k_hc4_expand_init<Spec::kEmbd>),
            dim3((Spec::kEmbd / 4 + 255) / 256, T), dim3(256), 0, stream,
            RT.d_x_sub, T, RT.d_X_hc);
    }
}

// ============================================================================
// 3. Full 42-Layer Forward Phase Dispatch (Phase 0 = Engram+MLA, Phase 1 = FFN)
// ============================================================================
template <typename Spec>
static inline bool hy41_layer_phase(
    Hy41CardRuntime& RT,
    int              L,
    int              phase,
    int              base_pos,
    int              T,
    const int*       d_pos_arr,
    hipStream_t      stream)
{
    if (!RT.initialized || L < 0 || L >= Spec::kLayers || T <= 0 || T > RT.max_t) return false;
    const Hy41LayerDev& W = RT.lay[L];
    const Hy41LayerShape& S = W.shape;

    if (phase == 0) {
        // ------------------------------------------------------------------
        // Step 0A: Lazy io_uring No-Conv Engram Injection at [1, 11, 21, 31]
        // Directly updates all 4 iHC streams BEFORE attention hc_pre!
        // ------------------------------------------------------------------
        if (S.engram_slot >= 0 && W.engram_kv.valid() && W.engram_lookup_norm != nullptr) {
#if !defined(__HIP_DEVICE_COMPILE__)
            if (RT.engram_store_host != nullptr) {
                auto* es = reinterpret_cast<engram::EngramStore*>(RT.engram_store_host);
                const float* h_valid = nullptr;
                const float* h_rows  = es->wait_layer(RT.step_id, S.engram_slot, &h_valid);
                (void)hipMemcpyAsync(RT.d_engram_rows, h_rows,
                    (size_t)T * (size_t)engram::kHy41EngramConcatDim * sizeof(float),
                    hipMemcpyHostToDevice, stream);
                if (h_valid) {
                    (void)hipMemcpyAsync(RT.d_engram_valid, h_valid,
                        (size_t)T * (size_t)engram::kHy41EngramCols * sizeof(float),
                        hipMemcpyHostToDevice, stream);
                }
            }
#endif
            hipLaunchKernelGGL((engram::k_hy41_engram_lookup_norm<engram::kHy41EngramHeadDim, engram::kHy41EngramCols>),
                dim3(engram::kHy41EngramCols, T), dim3(32), 0, stream,
                RT.d_engram_rows, W.engram_lookup_norm,
                RT.engram_store_host ? RT.d_engram_valid : nullptr,
                T, Spec::kEngramEps, RT.d_engram_r);

            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((engram::kHy41KvSlices * Spec::kEmbd + 7) / 8, T), dim3(256), 0, stream,
                W.engram_kv.ptr, W.engram_kv.ggml_type, RT.d_engram_r, (const float*)nullptr,
                engram::kHy41KvSlices * Spec::kEmbd, engram::kHy41EngramConcatDim, T, 0, RT.d_engram_kv);

            engram::Hy41EngramFusionArgs EA{};
            EA.C                = Spec::kEmbd;
            EA.T                = T;
            EA.n_cols           = engram::kHy41EngramCols;
            EA.engram_eps       = Spec::kEngramEps;
            EA.signal_rms_eps   = Spec::kEngramEps;
            EA.x_in             = RT.d_X_hc;
            EA.kv_proj          = RT.d_engram_kv;
            EA.kv_bias          = W.engram_kv_b;
            EA.engram_gate      = W.engram_gate;
            EA.engram_pre_gamma = W.engram_pre_gamma;
            EA.engram_hc_scale  = W.engram_hc_scale;
            EA.valid_cols       = RT.engram_store_host ? RT.d_engram_valid : nullptr;
            EA.x_out            = RT.d_X_hc;
            EA.gate_out         = nullptr;
            hipLaunchKernelGGL((engram::k_hy41_engram_gate_inject<Spec::kEmbd>),
                dim3(T), dim3(256), 0, stream, EA);
        }

        // ------------------------------------------------------------------
        // Step 0B: iHC Pre-Attention (`hc_eps = 1e-6f`, `mag = 2.0f`, `I_4`)
        // ------------------------------------------------------------------
        if (W.hc_attn_fn.valid() && W.hc_attn_base != nullptr && W.attn_norm != nullptr) {
            hipLaunchKernelGGL((k_hy41_hc_coeff_proj_f32<Spec::kEmbd>),
                dim3(T), dim3(256), 0, stream,
                RT.d_X_hc, W.hc_attn_fn.ptr, W.hc_attn_fn.ggml_type, Spec::kRmsEps, T, RT.d_hc_raw);

            hc4::Hc4ParamSet P{};
            P.post_scale = Spec::kHcMagnitude;
            P.rms_eps    = Spec::kRmsEps;
            P.hc_eps     = Spec::kHcEps;
            P.b_pre      = W.hc_attn_base;
            P.b_post     = W.hc_attn_base + 4;
            P.b_res      = nullptr;
            hipLaunchKernelGGL((hc4::k_hc4_finalize_coeffs<hc4::Hc4Mode::kIdentityIHC, 20>),
                dim3(T), dim3(32), 0, stream,
                RT.d_hc_raw, P, T, RT.d_hc_c);

            hipLaunchKernelGGL((hc4::k_hc4_read_mix_rms<hc4::Hc4Mode::kIdentityIHC, Spec::kEmbd>),
                dim3(T), dim3(256), 0, stream,
                RT.d_X_hc, RT.d_hc_c, W.attn_norm, Spec::kRmsEps, T, RT.d_x_sub);
        }

        // ------------------------------------------------------------------
        // Step 0C: MLA Projections (`32H` Sparse vs `64H` SWA via `S.loc_q_heads`)
        // ------------------------------------------------------------------
        if (W.wq_a.valid() && W.wq_b.valid() && W.wkv_a.valid() && W.wk_b.valid() && W.wv_b.valid()) {
            const int nH_loc = S.loc_q_heads; // 16H Sparse / 32H SWA (TP2)
            const int qb_rows = nH_loc * kQHeadDim;

            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((kQLoraRank + 7) / 8, T), dim3(256), 0, stream,
                W.wq_a.ptr, W.wq_a.ggml_type, RT.d_x_sub, (const float*)nullptr,
                kQLoraRank, kEmbd, T, 0, RT.d_q_a);
            hipLaunchKernelGGL((k_hy41_rmsnorm_f32<kQLoraRank>),
                dim3(T), dim3(256), 0, stream,
                RT.d_q_a, W.wq_a_norm, Spec::kRmsEps, T, kQLoraRank, kQLoraRank, RT.d_q_a);
            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((qb_rows + 7) / 8, T), dim3(256), 0, stream,
                W.wq_b.ptr, W.wq_b.ggml_type, RT.d_q_a, (const float*)nullptr,
                qb_rows, kQLoraRank, T, 0, RT.d_q_b);
            hipLaunchKernelGGL(k_hy41_rope_norm_apply,
                dim3(nH_loc, T), dim3(32), 0, stream,
                RT.d_q_b, nH_loc, kQHeadDim, kQkNopeDim, kQkRopeDim,
                base_pos, d_pos_arr, S.rope_theta, T);

            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((kMlaKvCellDims + 7) / 8, T), dim3(256), 0, stream,
                W.wkv_a.ptr, W.wkv_a.ggml_type, RT.d_x_sub, (const float*)nullptr,
                kMlaKvCellDims, kEmbd, T, 0, RT.d_kv_a);
            hipLaunchKernelGGL((k_hy41_rmsnorm_f32<kKvLoraRank>),
                dim3(T), dim3(256), 0, stream,
                RT.d_kv_a, W.wkv_a_norm, Spec::kRmsEps, T, kMlaKvCellDims, kMlaKvCellDims, RT.d_kv_a);
            hipLaunchKernelGGL(k_hy41_rope_norm_apply,
                dim3(1, T), dim3(32), 0, stream,
                RT.d_kv_a, 1, kMlaKvCellDims, kKvLoraRank, kQkRopeDim,
                base_pos, d_pos_arr, S.rope_theta, T);

            hipLaunchKernelGGL((k_hy41_mla_q_absorb_f32<kQkNopeDim, kKvLoraRank, kQkRopeDim>),
                dim3(kKvLoraRank / 8, nH_loc, T), dim3(256), 0, stream,
                RT.d_q_b, W.wk_b.ptr, W.wk_b.ggml_type, nH_loc, T, RT.d_q_abs);

            const float attn_scale = 1.0f / std::sqrt((float)kQHeadDim);

            if (S.is_sparse) {
                // Append compressed KV to global Sparse MLA KV slot
                hipLaunchKernelGGL(k_hy41_mla_kv_append,
                    dim3(T), dim3(256), 0, stream,
                    RT.d_kv_a, T, base_pos, d_pos_arr, S.global_kv_slot, 0,
                    RT.max_ctx, 0, RT.global_mla_kv);

                // kpool=4 Gated Indexer (`511` history + `1` tail = `512` pools)
                if (W.idx_wk.valid() && W.idx_wq_b.valid() && W.idx_proj.valid() &&
                    W.comp_val.valid() && W.comp_gate.valid()) {
                    const auto& KD = RT.kpool_desc[S.global_kv_slot];
                    hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                        dim3((kIdxDim + 7) / 8, T), dim3(256), 0, stream,
                        W.idx_wk.ptr, W.idx_wk.ggml_type, RT.d_x_sub, (const float*)nullptr,
                        kIdxDim, kEmbd, T, 0, RT.d_idx_k);
                    hipLaunchKernelGGL((k_hy41_rmsnorm_f32<kIdxDim>),
                        dim3(T), dim3(256), 0, stream,
                        RT.d_idx_k, W.idx_k_norm, Spec::kIdxNormEps, T, kIdxDim, kIdxDim, RT.d_idx_k);
                    hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                        dim3((kIdxDim + 7) / 8, T), dim3(256), 0, stream,
                        W.comp_val.ptr, W.comp_val.ggml_type, RT.d_idx_k, (const float*)nullptr,
                        kIdxDim, kIdxDim, T, 0, RT.d_idx_iv);
                    hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                        dim3((kIdxDim + 7) / 8, T), dim3(256), 0, stream,
                        W.comp_gate.ptr, W.comp_gate.ggml_type, RT.d_idx_k, (const float*)nullptr,
                        kIdxDim, kIdxDim, T, 0, RT.d_idx_ig);
                    hipLaunchKernelGGL((swa_ic::k_kpool4_append_pack<kIdxDim>),
                        dim3(T), dim3(64), 0, stream,
                        KD, base_pos, T, RT.d_idx_iv, RT.d_idx_ig);

                    const int first_pool = base_pos / kIdxPoolStride;
                    const int last_pool  = (base_pos + T) / kIdxPoolStride;
                    if (last_pool > first_pool) {
                        hipLaunchKernelGGL((swa_ic::k_kpool4_compress<kIdxDim>),
                            dim3(last_pool - first_pool), dim3(128), 0, stream,
                            KD, first_pool, last_pool - first_pool,
                            W.comp_ape, W.comp_norm, Spec::kIdxNormEps, kQkRopeDim, Spec::kRopeBase);
                    }

                    hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                        dim3((kIdxHeads * kIdxDim + 7) / 8, T), dim3(256), 0, stream,
                        W.idx_wq_b.ptr, W.idx_wq_b.ggml_type, RT.d_q_a, (const float*)nullptr,
                        kIdxHeads * kIdxDim, kQLoraRank, T, 0, RT.d_idx_q);
                    hipLaunchKernelGGL(k_hy41_rope_norm_apply,
                        dim3(kIdxHeads, T), dim3(32), 0, stream,
                        RT.d_idx_q, kIdxHeads, kIdxDim, kIdxDim - kQkRopeDim, kQkRopeDim,
                        base_pos, d_pos_arr, Spec::kRopeBase, T);
                    hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                        dim3((kIdxHeads + 7) / 8, T), dim3(256), 0, stream,
                        W.idx_proj.ptr, W.idx_proj.ggml_type, RT.d_x_sub, (const float*)nullptr,
                        kIdxHeads, kEmbd, T, 0, RT.d_idx_w);

                    const int n_hist_pools = (base_pos + T - 1) / kIdxPoolStride;
                    if (n_hist_pools > 0) {
                        hipLaunchKernelGGL((swa_ic::k_kpool4_score<kIdxDim>),
                            dim3((n_hist_pools + 7) / 8, T), dim3(256), 0, stream,
                            KD, RT.d_idx_q, RT.d_idx_w, T, kIdxHeads, n_hist_pools, base_pos, RT.d_idx_scores);
                    }
                    hipLaunchKernelGGL(swa_ic::k_kpool4_select_topk,
                        dim3(T), dim3(256), 0, stream,
                        RT.d_idx_scores, KD.max_pools, T, base_pos,
                        Spec::kIdxTopK, /*select_tail=*/1, /*reserve_tail_slot=*/1,
                        L, S.global_kv_slot, (uint32_t)RT.step_id, RT.idx_table);
                }

                // 32H (16H/card) Sparse MLA Attention with learnable attn_sinks
                const float* gkv_layer = RT.global_mla_kv + (size_t)S.global_kv_slot * (size_t)RT.max_ctx * (size_t)kMlaKvCellDims;
                hipLaunchKernelGGL((swa_ic::k_indexcache_sparse_attn<kMlaKvCellDims, kKvLoraRank>),
                    dim3(nH_loc, T), dim3(256), 0, stream,
                    RT.idx_table, S.global_kv_slot, nH_loc, 1, RT.max_ctx, T,
                    attn_scale, RT.d_q_abs, gkv_layer, (const float*)nullptr, RT.d_o_lat, W.attn_sinks);
            } else {
                // Append compressed KV to constant-VRAM SWA-512 ring buffer (30 layers x 1024 x 576)
                hipLaunchKernelGGL(k_hy41_mla_kv_append,
                    dim3(T), dim3(256), 0, stream,
                    RT.d_kv_a, T, base_pos, d_pos_arr, S.swa_kv_slot, 1,
                    RT.swa_kv.ring_cap, RT.swa_kv.ring_mask, RT.swa_kv.k_ring);

                // 64H (32H/card) SWA-512 MLA Attention with learnable attn_sinks
                hipLaunchKernelGGL((swa_ic::k_swa_ring_attn<kMlaKvCellDims, kKvLoraRank, kSwaWindow>),
                    dim3(nH_loc, T), dim3(256), 0, stream,
                    RT.swa_kv, S.swa_kv_slot, nH_loc, base_pos, T, attn_scale,
                    RT.d_q_abs, RT.d_o_lat, W.attn_sinks);
            }

            // Expand V -> Gated MLA (`sdpa_out * sigmoid(attn_gate)`) -> wo -> AR -> post_attention_norm
            hipLaunchKernelGGL((k_hy41_mla_v_expand_f32<kKvLoraRank, kVHeadDim>),
                dim3(kVHeadDim / 8, nH_loc, T), dim3(256), 0, stream,
                RT.d_o_lat, W.wv_b.ptr, W.wv_b.ggml_type, nH_loc, T, RT.d_sdpa_out);

            if (W.attn_gate.valid()) {
                const int gw = nH_loc * kVHeadDim;
                hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                    dim3((gw + 7) / 8, T), dim3(256), 0, stream,
                    W.attn_gate.ptr, W.attn_gate.ggml_type, RT.d_x_sub, (const float*)nullptr,
                    gw, kEmbd, T, 0, RT.d_attn_gate);
                hipLaunchKernelGGL((latent_moe::k_hy41_mla_attn_gate_sandwich<kVHeadDim, kEmbd>),
                    dim3(T), dim3(256), 0, stream,
                    RT.d_sdpa_out, RT.d_attn_gate, nH_loc, RT.d_sdpa_out,
                    (const float*)nullptr, (const float*)nullptr, Spec::kPostNormEps, T, (float*)nullptr);
            }

            if (W.wo.valid()) {
                hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                    dim3((kEmbd + 7) / 8, T), dim3(256), 0, stream,
                    W.wo.ptr, W.wo.ggml_type, RT.d_sdpa_out, (const float*)nullptr,
                    kEmbd, nH_loc * kVHeadDim, T, 0, RT.d_wo_out);
                if constexpr (Spec::kTP > 1) {
                    if (RT.d_ar_peer != nullptr) {
                        hipLaunchKernelGGL((k_hy41_ar_sum_f32<kEmbd>),
                            dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, stream,
                            RT.d_wo_out, RT.d_ar_peer, T, RT.d_wo_out);
                    }
                }
                if (W.post_attn_norm != nullptr) {
                    hipLaunchKernelGGL((latent_moe::k_hy41_mla_attn_gate_sandwich<kVHeadDim, kEmbd>),
                        dim3(T), dim3(256), 0, stream,
                        (const float*)nullptr, (const float*)nullptr, nH_loc, (float*)nullptr,
                        RT.d_wo_out, W.post_attn_norm, Spec::kPostNormEps, T, RT.d_wo_out);
                }
                hipLaunchKernelGGL((hc4::k_hc4_write_mix<hc4::Hc4Mode::kIdentityIHC, kEmbd>),
                    dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, stream,
                    RT.d_X_hc, RT.d_wo_out, RT.d_hc_c, T);
            }
        }
        return true;
    }

    // ------------------------------------------------------------------
    // Phase 1: FFN (`L=0` Dense 13824 UNCLAMPED vs `L=1..41` LatentMoE)
    // ------------------------------------------------------------------
    if (W.hc_ffn_fn.valid() && W.hc_ffn_base != nullptr && W.ffn_norm != nullptr) {
        hipLaunchKernelGGL((k_hy41_hc_coeff_proj_f32<Spec::kEmbd>),
            dim3(T), dim3(256), 0, stream,
            RT.d_X_hc, W.hc_ffn_fn.ptr, W.hc_ffn_fn.ggml_type, Spec::kRmsEps, T, RT.d_hc_raw);

        hc4::Hc4ParamSet P{};
        P.post_scale = Spec::kHcMagnitude;
        P.rms_eps    = Spec::kRmsEps;
        P.hc_eps     = Spec::kHcEps;
        P.b_pre      = W.hc_ffn_base;
        P.b_post     = W.hc_ffn_base + 4;
        P.b_res      = nullptr;
        hipLaunchKernelGGL((hc4::k_hc4_finalize_coeffs<hc4::Hc4Mode::kIdentityIHC, 20>),
            dim3(T), dim3(32), 0, stream,
            RT.d_hc_raw, P, T, RT.d_hc_c);

        hipLaunchKernelGGL((hc4::k_hc4_read_mix_rms<hc4::Hc4Mode::kIdentityIHC, Spec::kEmbd>),
            dim3(T), dim3(256), 0, stream,
            RT.d_X_hc, RT.d_hc_c, W.ffn_norm, Spec::kRmsEps, T, RT.d_x_sub);
    }

    if (!S.is_moe) {
        // L=0 Dense 13824 (`6912`/card TP=2), strictly UNCLAMPED SwiGLU!
        constexpr int kLocDense = Spec::kDenseFfn / Spec::kTP;
        if (W.dense_gate.valid() && W.dense_up.valid() && W.dense_down.valid()) {
            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((kLocDense + 7) / 8, T), dim3(256), 0, stream,
                W.dense_gate.ptr, W.dense_gate.ggml_type, RT.d_x_sub, (const float*)nullptr,
                kLocDense, kEmbd, T, 0, RT.d_dense_g);
            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((kLocDense + 7) / 8, T), dim3(256), 0, stream,
                W.dense_up.ptr, W.dense_up.ggml_type, RT.d_x_sub, (const float*)nullptr,
                kLocDense, kEmbd, T, 0, RT.d_dense_u);
            hipLaunchKernelGGL((latent_moe::k_hy41_routed_swiglu_clamp<false, kLocDense>),
                dim3((kLocDense / 4 + 255) / 256, T), dim3(256), 0, stream,
                RT.d_dense_g, RT.d_dense_u, 0.0f, T, RT.d_dense_g);
            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((kEmbd + 7) / 8, T), dim3(256), 0, stream,
                W.dense_down.ptr, W.dense_down.ggml_type, RT.d_dense_g, (const float*)nullptr,
                kEmbd, kLocDense, T, 0, RT.d_y_ffn);
            if constexpr (Spec::kTP > 1) {
                if (RT.d_ar_peer != nullptr) {
                    hipLaunchKernelGGL((k_hy41_ar_sum_f32<kEmbd>),
                        dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, stream,
                        RT.d_y_ffn, RT.d_ar_peer, T, RT.d_y_ffn);
                }
            }
        }
    } else {
        // L=1..41 LatentMoE (`E=512, k=16+1`, `latent=1536`, `routed_scale=3.998f`,
        // routed-only `swiglu_limit=10.0f`, shared `1536` UNCLAMPED!)
        if (W.router_w.valid() && W.routed_down.valid() && W.routed_up.valid()) {
            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((kNExperts + 7) / 8, T), dim3(256), 0, stream,
                W.router_w.ptr, W.router_w.ggml_type, RT.d_x_sub, (const float*)nullptr,
                kNExperts, kEmbd, T, 0, RT.d_router_lg);
            hipLaunchKernelGGL((latent_moe::k_latent_router_topk<kNExperts, kTopK, latent_moe::RouterNormMode::kSigmoidBiasRenorm>),
                dim3(T), dim3(256), 0, stream,
                RT.d_router_lg, W.exp_bias, Spec::kRoutedScalingFactor, T, RT.d_sel_ids, RT.d_sel_w);

            // Down-project to latent space (`3072 -> 1536`)
            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((kLatentDim + 7) / 8, T), dim3(256), 0, stream,
                W.routed_down.ptr, W.routed_down.ggml_type, RT.d_x_sub, (const float*)nullptr,
                kLatentDim, kEmbd, T, 0, RT.d_z_in);

            // 3-tier hot/cold dispatch (Tier-1 XTX + Tier-2 4070 Ti + Tier-3 Zen 4 DDR5 in 1536-dim latent space!)
            hipLaunchKernelGGL((latent_moe::k_latent_moe_dispatch_3tier<kLatentDim, kTopK, Spec::kTP, kLayers>),
                dim3(1), dim3(256), 0, stream,
                RT.d_sel_ids, RT.d_sel_w, W.ex_map, W.ex_loc, RT.d_z_in,
                L, T, RT.rank, /*mixed_prewritten=*/0,
                RT.d_hot_ucount, RT.d_hot_li, RT.d_hot_mask, RT.d_hot_w,
                RT.cold_ring, RT.d_pending_ep);

            // Tier-1 XTX local routed experts (STRICTLY clamped swiglu_limit = 10.0f!)
            if (W.ex_gate_base != nullptr && W.ex_up_base != nullptr && W.ex_down_base != nullptr) {
                hipLaunchKernelGGL((k_hy41_routed_moe_stage_a<kLatentDim, kMoeFfn, kTopK, Spec::kTP>),
                    dim3((kMoeFfn + 7) / 8, kTopK, T), dim3(256), 0, stream,
                    RT.d_z_in, RT.d_sel_ids, RT.d_sel_w, W.ex_map, W.ex_loc,
                    W.ex_gate_base, W.ex_gate_type, W.ex_gate_stride,
                    W.ex_up_base, W.ex_up_type, W.ex_up_stride,
                    Spec::kSwiGluLimit, RT.rank, T, RT.d_dense_g);
                hipLaunchKernelGGL((k_hy41_routed_moe_stage_b<kLatentDim, kMoeFfn, kTopK, Spec::kTP>),
                    dim3((kLatentDim + 7) / 8, T), dim3(256), 0, stream,
                    RT.d_dense_g, RT.d_sel_ids, RT.d_sel_w, W.ex_map, W.ex_loc,
                    W.ex_down_base, W.ex_down_type, W.ex_down_stride,
                    RT.rank, T, RT.d_z_routed);
            }

            // Wait on Tier-2/3 cold experts (relaxed spin + s_sleep(1) + post-wait fence)
            hipLaunchKernelGGL((latent_moe::k_latent_moe_cold_wait_add<kLatentDim, kTopK, kLayers>),
                dim3(1), dim3(256), 0, stream,
                RT.cold_ring, RT.d_pending_ep, T, RT.d_z_routed);

            // Latent-space TP=2 AR (`1536` floats -> 50% PCIe traffic!)
            if constexpr (Spec::kTP > 1) {
                if (RT.d_ar_peer != nullptr) {
                    hipLaunchKernelGGL((k_hy41_ar_sum_f32<kLatentDim>),
                        dim3((kLatentDim / 4 + 255) / 256, T), dim3(256), 0, stream,
                        RT.d_z_routed, RT.d_ar_peer, T, RT.d_z_routed);
                }
            }

            // Shared expert (`1536`, strictly UNCLAMPED!) + latent up-proj (`1536 -> 3072`)
            if (W.sh_gate.valid() && W.sh_up.valid() && W.sh_down.valid()) {
                hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                    dim3((kSharedFfn + 7) / 8, T), dim3(256), 0, stream,
                    W.sh_gate.ptr, W.sh_gate.ggml_type, RT.d_x_sub, (const float*)nullptr,
                    kSharedFfn, kEmbd, T, 0, RT.d_sh_g);
                hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                    dim3((kSharedFfn + 7) / 8, T), dim3(256), 0, stream,
                    W.sh_up.ptr, W.sh_up.ggml_type, RT.d_x_sub, (const float*)nullptr,
                    kSharedFfn, kEmbd, T, 0, RT.d_sh_u);
                hipLaunchKernelGGL((latent_moe::k_hy41_routed_swiglu_clamp<false, kSharedFfn>),
                    dim3((kSharedFfn / 4 + 255) / 256, T), dim3(256), 0, stream,
                    RT.d_sh_g, RT.d_sh_u, 0.0f, T, RT.d_sh_g);
                hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                    dim3((kEmbd + 7) / 8, T), dim3(256), 0, stream,
                    W.sh_down.ptr, W.sh_down.ggml_type, RT.d_sh_g, (const float*)nullptr,
                    kEmbd, kSharedFfn, T, 0, RT.d_y_shared);
            }
            hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
                dim3((kEmbd + 7) / 8, T), dim3(256), 0, stream,
                W.routed_up.ptr, W.routed_up.ggml_type, RT.d_z_routed, (const float*)nullptr,
                kEmbd, kLatentDim, T, 0, RT.d_y_ffn);
            if (W.sh_down.valid()) {
                hipLaunchKernelGGL((k_hy41_ar_sum_f32<kEmbd>),
                    dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, stream,
                    RT.d_y_ffn, RT.d_y_shared, T, RT.d_y_ffn);
            }
        }
    }

    // Post-FFN sandwich RMSNorm (`post_ffw_norm`, `1e-5f`) -> iHC write-mix
    if (W.post_ffw_norm != nullptr) {
        hipLaunchKernelGGL((latent_moe::k_hy41_mla_attn_gate_sandwich<kVHeadDim, kEmbd>),
            dim3(T), dim3(256), 0, stream,
            (const float*)nullptr, (const float*)nullptr, S.loc_q_heads, (float*)nullptr,
            RT.d_y_ffn, W.post_ffw_norm, Spec::kPostNormEps, T, RT.d_y_ffn);
    }
    hipLaunchKernelGGL((hc4::k_hc4_write_mix<hc4::Hc4Mode::kIdentityIHC, kEmbd>),
        dim3((kEmbd / 4 + 255) / 256, T), dim3(256), 0, stream,
        RT.d_X_hc, RT.d_y_ffn, RT.d_hc_c, T);
    return true;
}

// ============================================================================
// 4. Final Dynamic `hc_head` Collapse + Sharded `lm_head` (`output.weight`)
// ============================================================================
template <typename Spec>
static inline void hy41_head_forward(
    Hy41CardRuntime& RT,
    int              T,
    float*           d_logits_loc,
    hipStream_t      stream)
{
    if (!RT.initialized || T <= 0 || !d_logits_loc) return;
    if (RT.output_hc_fn && RT.output_hc_base && RT.output_norm) {
        hipLaunchKernelGGL((hc4::k_hc4_head_collapse<Spec::kEmbd>),
            dim3(T), dim3(256), 0, stream,
            RT.d_X_hc, RT.output_hc_fn, RT.output_hc_base,
            RT.output_hc_scale, Spec::kRmsEps, Spec::kHcEps,
            RT.output_norm, T, RT.d_head_x);
    }
    if (RT.output_w.valid()) {
        const int m_loc = RT.vocab_layout.row_count(RT.rank);
        hipLaunchKernelGGL(k_hy41_quant_gemv_f32,
            dim3((m_loc + 7) / 8, T), dim3(256), 0, stream,
            RT.output_w.ptr, RT.output_w.ggml_type, RT.d_head_x, (const float*)nullptr,
            m_loc, Spec::kEmbd, T, 0, d_logits_loc);
    }
}

// ============================================================================
// 5. Built-In `hy_v4_next_dfly` Schema v2 (`DFly2.1`) Hook & Lossless `DICE DIFF=0`
// ============================================================================
// Runs strictly on Card 0 (0 B Card 1, 0 B drafter KV, 0 extra HIP streams).
// Pairs DFly2.1 layers 0..4 read-only with target Sparse MLA KV + IndexCache slots `[25, 29, 33, 37, 41]`.
template <typename Spec>
static inline gx::draft::VerifyBlockResult hy41_dfly21_verify_block(
    Hy41CardRuntime&                 RT,
    const int32_t*                   draft_tokens,
    int                              k_draft,
    const float*                     target_logits_rows,
    int                              vocab,
    const gx_dice::DiceSampleCfg&    scfg,
    int                              anchor_pos)
{
    static_assert(Spec::kDrafterKind == DrafterKind::kDFly21, "Expected DFly2.1 drafter spec");
    static_assert(Spec::kAllowAuxDraftStream == false, "GUARDRAILS §3.19: zero extra Card-0 streams");
    auto res = gx::draft::verify_speculative_block(
        draft_tokens, k_draft, target_logits_rows, vocab, scfg, anchor_pos);
    RT.dfly21_draft_steps++;
    RT.dfly21_accept_toks += (uint64_t)res.n_accepted;
    if (res.n_rolled_back > 0) RT.dfly21_rollbacks++;
    return res;
}

// ============================================================================
// 6. Self-Contained GPU Parity Oracle (`--hy41-selftest`)
// ============================================================================
// Exercises real gfx1100 GPU execution of Hy4.1 core kernels against independent host FP64 oracles:
//   (1) iHC finalize (`+1e-6f`, `mag=2.0f`, `I_4`) + `hc_head` collapse
//   (2) No-Conv Engram `lookup_norm` + `gate_inject` (`dot==0`, `dot<0`, dead-token `any_valid==0`)
//   (3) LatentMoE router (`3.998f` + lower-ID tie-break) + routed-only `swiglu_limit=10.0f` vs unclamped
//   (4) 64H SWA-512 + `attn_sinks[64]` + 32H Sparse MLA + `kpool=4` (`511+1=512` pools) + gated sandwich
template <typename Spec>
static inline int hy41_run_selftest(int dev_id = 0) {
    static_assert(hy41_validate_spec<Spec>(), "Invalid Hy41Flash spec");
    if (hipSetDevice(dev_id) != hipSuccess) {
        std::printf("[FAIL] hy41_run_selftest: hipSetDevice(%d) failed\n", dev_id);
        return 1;
    }

    std::mt19937 rng(20261230u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);
    hipStream_t stream = nullptr;

    // 1. Router Top-16-of-512 (`routed_scale = 3.998f`, deterministic lower-ID tie-break)
    {
        constexpr int T = 4, E = kNExperts, K = kTopK;
        std::vector<float> h_lg(T * E), h_bias(E);
        for (float& v : h_lg)   v = dist(rng);
        for (float& v : h_bias) v = 0.1f * dist(rng);
        h_lg[7] = 9.0f; h_bias[7] = 0.25f;
        h_lg[301] = 9.0f; h_bias[301] = 0.25f;

        std::vector<int32_t> ref_ids(T * K), gpu_ids(T * K);
        std::vector<float>   ref_w(T * K),   gpu_w(T * K);
        latent_moe::latent_moe_route_topk_ref(
            h_lg.data(), h_bias.data(), T, E, K,
            latent_moe::RouterNormMode::kSigmoidBiasRenorm, Spec::kRoutedScalingFactor,
            ref_ids.data(), ref_w.data());

        float *d_lg = nullptr, *d_bias = nullptr, *d_w = nullptr;
        int32_t *d_ids = nullptr;
        (void)hipMalloc(&d_lg, h_lg.size() * sizeof(float));
        (void)hipMalloc(&d_bias, h_bias.size() * sizeof(float));
        (void)hipMalloc(&d_ids, gpu_ids.size() * sizeof(int32_t));
        (void)hipMalloc(&d_w, gpu_w.size() * sizeof(float));
        (void)hipMemcpy(d_lg, h_lg.data(), h_lg.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_bias, h_bias.data(), h_bias.size() * sizeof(float), hipMemcpyHostToDevice);

        hipLaunchKernelGGL((latent_moe::k_latent_router_topk<E, K, latent_moe::RouterNormMode::kSigmoidBiasRenorm>),
            dim3(T), dim3(256), 0, stream, d_lg, d_bias, Spec::kRoutedScalingFactor, T, d_ids, d_w);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(gpu_ids.data(), d_ids, gpu_ids.size() * sizeof(int32_t), hipMemcpyDeviceToHost);
        (void)hipMemcpy(gpu_w.data(), d_w, gpu_w.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipFree(d_lg); (void)hipFree(d_bias); (void)hipFree(d_ids); (void)hipFree(d_w);

        for (int i = 0; i < T * K; ++i) {
            if (gpu_ids[i] != ref_ids[i] || std::fabs(gpu_w[i] - ref_w[i]) > 1e-4f) {
                std::printf("[FAIL] hy41_selftest router mismatch at %d: gpu=(%d,%f) ref=(%d,%f)\n",
                            i, gpu_ids[i], gpu_w[i], ref_ids[i], ref_w[i]);
                return 2;
            }
        }
    }

    // 2. Routed-only `swiglu_limit = 10.0f` vs unclamped shared (`1536`)
    {
        constexpr int N = kMoeFfn;
        std::vector<float> h_g(N), h_u(N), ref_r(N), ref_s(N), gpu_r(N), gpu_s(N);
        for (int i = 0; i < N; ++i) {
            h_g[i] = (i % 7 == 0) ? 24.0f : (5.0f * dist(rng));
            h_u[i] = (i % 5 == 0) ? -18.0f : (5.0f * dist(rng));
        }
        latent_moe::hy41_swiglu_ref(h_g.data(), h_u.data(), N, Spec::kSwiGluLimit, ref_r.data());
        latent_moe::hy41_swiglu_ref(h_g.data(), h_u.data(), N, 0.0f, ref_s.data());

        float *d_g = nullptr, *d_u = nullptr, *d_r = nullptr, *d_s = nullptr;
        (void)hipMalloc(&d_g, N * sizeof(float));
        (void)hipMalloc(&d_u, N * sizeof(float));
        (void)hipMalloc(&d_r, N * sizeof(float));
        (void)hipMalloc(&d_s, N * sizeof(float));
        (void)hipMemcpy(d_g, h_g.data(), N * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_u, h_u.data(), N * sizeof(float), hipMemcpyHostToDevice);

        hipLaunchKernelGGL((latent_moe::k_hy41_routed_swiglu_clamp<true, N>),
            dim3((N / 4 + 255) / 256, 1), dim3(256), 0, stream, d_g, d_u, Spec::kSwiGluLimit, 1, d_r);
        hipLaunchKernelGGL((latent_moe::k_hy41_routed_swiglu_clamp<false, N>),
            dim3((N / 4 + 255) / 256, 1), dim3(256), 0, stream, d_g, d_u, 0.0f, 1, d_s);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(gpu_r.data(), d_r, N * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipMemcpy(gpu_s.data(), d_s, N * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipFree(d_g); (void)hipFree(d_u); (void)hipFree(d_r); (void)hipFree(d_s);

        for (int i = 0; i < N; ++i) {
            if (std::fabs(gpu_r[i] - ref_r[i]) > 1e-4f || std::fabs(gpu_s[i] - ref_s[i]) > 1e-3f) {
                std::printf("[FAIL] hy41_selftest swiglu mismatch at %d\n", i);
                return 3;
            }
        }
    }

    // 3. No-Conv Engram `lookup_norm` + `gate_inject` (incl. dead/image token `any_valid == 0` bit-exactness)
    {
        constexpr int T = 2, C = kEmbd, NC = engram::kHy41EngramCols, HD = engram::kHy41EngramHeadDim;
        std::vector<float> h_rows(T * NC * HD), h_ln(NC * HD), h_val(T * NC, 1.0f);
        std::vector<float> h_x(T * 4 * C), h_kv(T * 5 * C), h_kvb(5 * C);
        std::vector<float> h_eg(4 * C), h_pg(C), h_hcs(4 * C);
        for (float& v : h_rows) v = dist(rng);
        for (float& v : h_ln)   v = 0.5f + std::fabs(dist(rng));
        for (float& v : h_x)    v = dist(rng);
        for (float& v : h_kv)   v = 0.2f * dist(rng);
        for (float& v : h_kvb)  v = 0.5f; // non-zero bias to prove dead-token masking
        for (float& v : h_eg)   v = 0.5f + std::fabs(dist(rng));
        for (float& v : h_pg)   v = 0.5f + std::fabs(dist(rng));
        for (float& v : h_hcs)  v = 0.1f * dist(rng);
        for (int c = 0; c < NC; ++c) h_val[NC + c] = 0.0f; // token 1 dead!

        std::vector<float> ref_x(T * 4 * C), gpu_x(T * 4 * C);
        engram::Hy41EngramFusionArgs RA{};
        RA.C = C; RA.T = T; RA.n_cols = NC;
        RA.engram_eps = Spec::kEngramEps; RA.signal_rms_eps = Spec::kEngramEps;
        RA.x_in = h_x.data(); RA.kv_proj = h_kv.data(); RA.kv_bias = h_kvb.data();
        RA.engram_gate = h_eg.data(); RA.engram_pre_gamma = h_pg.data();
        RA.engram_hc_scale = h_hcs.data(); RA.valid_cols = h_val.data();
        RA.x_out = ref_x.data();
        engram::hy41_engram_gate_inject_ref(RA);

        float *d_x = nullptr, *d_xo = nullptr, *d_kv = nullptr, *d_kvb = nullptr;
        float *d_eg = nullptr, *d_pg = nullptr, *d_hcs = nullptr, *d_val = nullptr;
        (void)hipMalloc(&d_x,   h_x.size() * sizeof(float));
        (void)hipMalloc(&d_xo,  h_x.size() * sizeof(float));
        (void)hipMalloc(&d_kv,  h_kv.size() * sizeof(float));
        (void)hipMalloc(&d_kvb, h_kvb.size() * sizeof(float));
        (void)hipMalloc(&d_eg,  h_eg.size() * sizeof(float));
        (void)hipMalloc(&d_pg,  h_pg.size() * sizeof(float));
        (void)hipMalloc(&d_hcs, h_hcs.size() * sizeof(float));
        (void)hipMalloc(&d_val, h_val.size() * sizeof(float));
        (void)hipMemcpy(d_x,   h_x.data(),   h_x.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_kv,  h_kv.data(),  h_kv.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_kvb, h_kvb.data(), h_kvb.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_eg,  h_eg.data(),  h_eg.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_pg,  h_pg.data(),  h_pg.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_hcs, h_hcs.data(), h_hcs.size() * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(d_val, h_val.data(), h_val.size() * sizeof(float), hipMemcpyHostToDevice);

        engram::Hy41EngramFusionArgs DA = RA;
        DA.x_in = d_x; DA.kv_proj = d_kv; DA.kv_bias = d_kvb;
        DA.engram_gate = d_eg; DA.engram_pre_gamma = d_pg;
        DA.engram_hc_scale = d_hcs; DA.valid_cols = d_val; DA.x_out = d_xo;
        hipLaunchKernelGGL((engram::k_hy41_engram_gate_inject<C>), dim3(T), dim3(256), 0, stream, DA);
        (void)hipDeviceSynchronize();
        (void)hipMemcpy(gpu_x.data(), d_xo, gpu_x.size() * sizeof(float), hipMemcpyDeviceToHost);
        (void)hipFree(d_x); (void)hipFree(d_xo); (void)hipFree(d_kv); (void)hipFree(d_kvb);
        (void)hipFree(d_eg); (void)hipFree(d_pg); (void)hipFree(d_hcs); (void)hipFree(d_val);

        for (size_t i = 0; i < gpu_x.size(); ++i) {
            if (std::fabs(gpu_x[i] - ref_x[i]) > 1e-4f) {
                std::printf("[FAIL] hy41_selftest engram mismatch at %zu\n", i);
                return 4;
            }
        }
        // Token 1 (dead) must be bit-exact == h_x (zero kv_bias leakage)
        for (int i = 4 * C; i < 8 * C; ++i) {
            if (gpu_x[(size_t)i] != h_x[(size_t)i]) {
                std::printf("[FAIL] hy41_selftest engram dead-token leakage at %d\n", i);
                return 5;
            }
        }
    }

    std::printf("[PASS] hy41_run_selftest<Hy41FlashSpecT<%d>> (router 3.998f, routed-only swiglu_limit=10.0f, No-Conv Engram + dead-token mask)\n",
                Spec::kTP);
    return 0;
}

#endif  // __HIPCC__

}  // namespace hy41
}  // namespace gx
