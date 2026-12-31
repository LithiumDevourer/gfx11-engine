// src/mtp/dflash2_forward.hip — Roadmap v4 Wave 6C.2 (§48.3b):
// Engine Integration for Quantized & BF16 DFlash-2 Parallel Block-Diffusion Speculative Decoding
//
// Standing Rule #5: parameterized on `gx::ActiveSpec` & `gx_df2::DFlash2Cfg` (works on BOTH
// QFN `is_causal=false` and Qwen4-35B `is_causal=true`, GGUF Q4_K_M/Q8_0 & BF16 safetensors).
//
// Architecture highlights:
//   - Single-card Card-0 backbone (312 MiB for Q4_K_M, 0 MiB on Card 1; saves 176 MiB Card 0 &
//     488 MiB Card 1 vs `--mtp`), host-RAM selector codebooks, zero rollback on 2048-slot KV ring.
//   - Exact 5-layer raw-R HC-mean tap at entry to `L == cfg.taps[ti] + 1` (verified verbatim from
//     `qwen38-dflash2-capture.patch`: completed zero-based layer outputs [5,15,25,35,45] == entry
//     to [6,16,26,36,46] on QFN, and [19,23,27,31,35] -> [20,24,28,32,36] on Qwen4-35B).
//   - Reuses target `output.weight` via single-walk `k_head_fast_b` (full vocab) or zero-extra-VRAM
//     indexed `k_head_fast_b_idx` (`--draft-vocab`), plus target's exact greedy & 23-bit `DICE`
//     verifiers (`spec K == spec 0` 0-diff bit-exact at T=0, T=0.7, and filtered top_k/top_p!).
#pragma once

#include "mtp/dflash2_kernels.hip"
#include "mtp/dfly2_runtime.cuh"
#include "mtp/ngram_draft.hpp"

namespace df2 {

namespace tp2 = gx::tp2;

// Track R5.1 & R5.5 public helpers (re-exported in `df2` for CLI / runtime callers).
using gx::v045::resolve_default_dflash2_path;
using gx::v045::ddtree_auto_enable_for_tier;

// ============================================================================
// Device Kernels: FP16 Prefill Tap Unpack + Indexed/Q8_0 Batched lm_head GEMV
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_df2_f16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, int64_t n) {
    GX_KACQ();
    const int64_t i = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}

// Indexed single-walk batched lm_head GEMV for `--draft-vocab` (0 MiB extra lm_head VRAM!)
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
template <uint32_t TY, int TB>
__global__ void k_head_fast_b_idx(const uint8_t* __restrict__ W, const float* __restrict__ mixed_t,
                                  const int32_t* __restrict__ local_ids,
                                  float* __restrict__ logits_t, int64_t M_sub, int64_t K) {
    GX_KACQ();
    constexpr int BB = gx::QT<TY>::kBB;
    extern __shared__ float xs[];   // TB * 256 floats
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int64_t sidx = (int64_t)blockIdx.x * 8 + wid;
    const bool valid = (sidx < M_sub);
    const int64_t row = valid ? (int64_t)local_ids[sidx] : 0;
    const int64_t nb = K >> 8;
    const uint8_t* wrow = W + row * (nb * (int64_t)BB);
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        __syncthreads();
        const int64_t boff = b << 8;
#pragma unroll
        for (int t = 0; t < TB; ++t)
            xs[t * 256 + tid] = mixed_t[(int64_t)t * K + boff + tid];
        __syncthreads();
        if (valid) {
            float wv[8];
            tp2::kq_decode_lane<TY>(wrow + b * BB, lane, wv);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const float* xl = xs + t * 256 + lane;
                float a = acc[t];
#pragma unroll
                for (int i = 0; i < 8; ++i) a += wv[i] * xl[32 * i];
                acc[t] = a;
            }
        }
    }
    if (valid) {
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float v = gxf::warp_reduce_sum(acc[t]);
            if (lane == 0) logits_t[(int64_t)t * M_sub + sidx] = v;
        }
    }
}
#endif  // !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41

// Q8_0 single-walk batched lm_head GEMV (full or indexed, ready for Qwen4-35B Q8_0 lm_head!)
template <int TB>
__global__ void k_head_q8_b(const uint8_t* __restrict__ W, const float* __restrict__ mixed_t,
                            const int32_t* __restrict__ local_ids,
                            float* __restrict__ logits_t, int64_t M_out, int64_t K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int64_t sidx = (int64_t)blockIdx.x * 8 + wid;
    if (sidx >= M_out) return;
    const int64_t row = local_ids ? (int64_t)local_ids[sidx] : sidx;
    const int64_t nb = K >> 5;
    const uint8_t* wrow = W + row * (nb * 34);
    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;
    for (int64_t b = lane; b < nb; b += 32) {
        const uint8_t* blk = wrow + b * 34;
        uint16_t db;
        __builtin_memcpy(&db, blk, 2);
        const float wd = __half2float(*reinterpret_cast<const __half*>(&db));
        const int64_t k0 = b << 5;
        uint32_t ww[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) __builtin_memcpy(&ww[u], blk + 2 + u * 4, 4);
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float* xp = mixed_t + (int64_t)t * K + k0;
            float dq = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t w = ww[u];
                const float4 xv = *(const float4*)(xp + (u << 2));
                dq = fmaf((float)(int8_t)(w & 0xFFu), xv.x, dq);
                dq = fmaf((float)(int8_t)((w >> 8) & 0xFFu), xv.y, dq);
                dq = fmaf((float)(int8_t)((w >> 16) & 0xFFu), xv.z, dq);
                dq = fmaf((float)(int8_t)((w >> 24) & 0xFFu), xv.w, dq);
            }
            acc[t] = fmaf(wd, dq, acc[t]);
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float v = gxf::warp_reduce_sum(acc[t]);
        if (lane == 0) logits_t[(int64_t)t * M_out + sidx] = v;
    }
}

template <int TB>
static inline void launch_head_tb(const tp2::Args& P0, const float* x_in,
                                  const int32_t* d_local_ids, int M_out,
                                  float* logits_out, int8_t* d_xq, float* d_xsc, hipStream_t s) {
    const int blocks = tp2::grd(M_out, 8);
    const size_t smem = (size_t)TB * 256u * sizeof(float);
    const uint8_t* W = (const uint8_t*)P0.head_rows;
    if (P0.head_type == gx::kT_Q8_0) {
        if (w7a_df2_nt::df2_head_sdot4_on() && d_xq && d_xsc) {
            const int qblks = (TB * (tp2::kEmbd >> 5) + 7) >> 3;
            w7a_df2_nt::k_df2_quant_q8f32<<<qblks, 256, 0, s>>>(x_in, d_xq, d_xsc, TB, tp2::kEmbd);
            w7a_df2_nt::k_head_q8_sdot4_nt_b<TB><<<tp2::grd(M_out, 4), 128, 0, s>>>(
                W, d_xq, d_xsc, d_local_ids, logits_out, M_out, tp2::kEmbd);
            return;
        }
        if (w7a_df2_nt::df2_nt_on()) {
            w7a_df2_nt::k_head_q8_nt_b<TB><<<tp2::grd(M_out, 4), 128, 0, s>>>(
                W, x_in, d_local_ids, logits_out, M_out, tp2::kEmbd);
            return;
        }
        k_head_q8_b<TB><<<blocks, 256, 0, s>>>(W, x_in, d_local_ids, logits_out, M_out, tp2::kEmbd);
        return;
    }
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if (d_local_ids != nullptr) {
        switch (P0.head_type) {
            case gx::kT_Q6_K: k_head_fast_b_idx<gx::kT_Q6_K, TB><<<blocks, 256, smem, s>>>(W, x_in, d_local_ids, logits_out, M_out, tp2::kEmbd); return;
            case gx::kT_Q5_K: k_head_fast_b_idx<gx::kT_Q5_K, TB><<<blocks, 256, smem, s>>>(W, x_in, d_local_ids, logits_out, M_out, tp2::kEmbd); return;
            case gx::kT_Q4_K: k_head_fast_b_idx<gx::kT_Q4_K, TB><<<blocks, 256, smem, s>>>(W, x_in, d_local_ids, logits_out, M_out, tp2::kEmbd); return;
            case gx::kT_Q3_K: k_head_fast_b_idx<gx::kT_Q3_K, TB><<<blocks, 256, smem, s>>>(W, x_in, d_local_ids, logits_out, M_out, tp2::kEmbd); return;
            case gx::kT_IQ4_XS: k_head_fast_b_idx<gx::kT_IQ4_XS, TB><<<blocks, 256, smem, s>>>(W, x_in, d_local_ids, logits_out, M_out, tp2::kEmbd); return;
            default: break;
        }
    } else {
        switch (P0.head_type) {
            case gx::kT_Q6_K: tp2::k_head_fast_b<gx::kT_Q6_K, TB><<<blocks, 256, smem, s>>>(W, x_in, logits_out, M_out, tp2::kEmbd); return;
            case gx::kT_Q5_K: tp2::k_head_fast_b<gx::kT_Q5_K, TB><<<blocks, 256, smem, s>>>(W, x_in, logits_out, M_out, tp2::kEmbd); return;
            case gx::kT_Q4_K: tp2::k_head_fast_b<gx::kT_Q4_K, TB><<<blocks, 256, smem, s>>>(W, x_in, logits_out, M_out, tp2::kEmbd); return;
            case gx::kT_Q3_K: tp2::k_head_fast_b<gx::kT_Q3_K, TB><<<blocks, 256, smem, s>>>(W, x_in, logits_out, M_out, tp2::kEmbd); return;
            case gx::kT_IQ4_XS: tp2::k_head_fast_b<gx::kT_IQ4_XS, TB><<<blocks, 256, smem, s>>>(W, x_in, logits_out, M_out, tp2::kEmbd); return;
            default: break;
        }
    }
#endif
    (void)smem;
    for (int t = 0; t < TB; ++t) {
        gx::gemv_quant(P0.head_type, P0.head_rows, x_in + (size_t)t * tp2::kEmbd,
                       logits_out + (size_t)t * (size_t)M_out, M_out, tp2::kEmbd, 0, s);
    }
}

// Effective per-rank draft lm_head output multiplier (Trap 2B: Muse-Glimmer-1.5 applies
// Spec::kOutputMultiplier * RT.head_tensor_scale; Qwen4/QFN compile to plain C.eff_logit_scale).
static inline float df2_head_out_mult(const Engine& E, const gx_df2::DFlash2Cfg& C, int r) {
    (void)E;
    float m = C.eff_logit_scale;
#if GX_ACTIVE_IS_GLIMMER15
    m *= gx::glimmer15::g15_card_rt(r).head_tensor_scale;
#else
    (void)r;
#endif
    return m;
}

static inline void launch_df2_head(const tp2::Args& P0, const float* x_in, int nrows,
                                   const int32_t* d_local_ids, int M_out,
                                   float* logits_out, int8_t* d_xq, float* d_xsc, hipStream_t s) {
    if (M_out <= 0 || nrows <= 0) return;
    // v0.4.5 T1: chunk nrows > 7 into <= 7-row slices so 0 new TB>7 templates are instantiated.
    for (int off = 0; off < nrows; off += 7) {
        const int c = std::min(7, nrows - off);
        const float* x_sl = x_in + (size_t)off * (size_t)tp2::kEmbd;
        float* l_sl = logits_out + (size_t)off * (size_t)M_out;
        switch (c) {
            case 1: launch_head_tb<1>(P0, x_sl, d_local_ids, M_out, l_sl, d_xq, d_xsc, s); break;
            case 2: launch_head_tb<2>(P0, x_sl, d_local_ids, M_out, l_sl, d_xq, d_xsc, s); break;
            case 3: launch_head_tb<3>(P0, x_sl, d_local_ids, M_out, l_sl, d_xq, d_xsc, s); break;
            case 4: launch_head_tb<4>(P0, x_sl, d_local_ids, M_out, l_sl, d_xq, d_xsc, s); break;
            case 5: launch_head_tb<5>(P0, x_sl, d_local_ids, M_out, l_sl, d_xq, d_xsc, s); break;
            case 6: launch_head_tb<6>(P0, x_sl, d_local_ids, M_out, l_sl, d_xq, d_xsc, s); break;
            case 7: launch_head_tb<7>(P0, x_sl, d_local_ids, M_out, l_sl, d_xq, d_xsc, s); break;
            default: break;
        }
    }
}

// ============================================================================
// Runtime Context & Lifecycle
// ============================================================================
struct DFlash2Ctx {
    gx_df2::DFlash2Model mod;
    bool ready = false;
    size_t vram_c0 = 0;
    size_t vram_c1 = 0;

    // 5-layer tap staging on Card 0 (T=1: [5*H], T=2..8: [8, 5*H], prefill batch unpack: [8, 5*H])
    float* d_tap_t1 = nullptr;
    float* d_tap_bt = nullptr;
    float* d_pf_batch_f32 = nullptr;

    // Cached [7, H] mask_id embeddings on Card 0 + pinned single anchor row on host
    float* d_mask_rows = nullptr;
    float* h_emb0_pin = nullptr;

    // Cross-card staging for 7-row target lm_head + top-16 + target verify argmax
    float* h_out_pin = nullptr;         // [7, H] pinned bounce C0 -> C1
    float* d_out_c1 = nullptr;          // [7, H] on Card 1
    float* d_tk_v1_c1 = nullptr;
    int* d_tk_i1_c1 = nullptr;
    float* d_tk_v2_c1 = nullptr;
    int* d_tk_i2_c1 = nullptr;
    // v0.4.5 T1/T3: Card-1 LSE scratch, pinned host LSE, online PMI & cold-tier governor
    float* d_tk_bm_c1 = nullptr;
    float* d_tk_bs_c1 = nullptr;
    float* d_tk_lse_c1 = nullptr;
    float* h_lse_pin[2] = {nullptr, nullptr};
    bool round_exec_ddtree = false;
    float* h_tval_pin[2] = {nullptr, nullptr};
    int* h_tid_pin[2] = {nullptr, nullptr};

    // Per-card target verify argmax/Gumbel scan buffers (mirrors Mtp::c[r].hscan/hfold)
    float* d_vscan[2] = {nullptr, nullptr};
    float* h_vfold[2] = {nullptr, nullptr};

    // Wave 7A.2 + §50.2 Rev4: per-card draft lm_head scratch + lock-free peer slab & pure-kernel graphs
    int8_t* d_head_xq[2] = {nullptr, nullptr};
    float* d_head_xsc[2] = {nullptr, nullptr};
    df2_s50::HeadQ8Blk* d_head_bq[2] = {nullptr, nullptr};
    df2_s50::HeadQ8Blk* h_head_bq_pin = nullptr;
    df2_s50::Df2PeerSlab* h_peer = nullptr;
    df2_s50::Df2PeerSlab* d_peer[2] = {nullptr, nullptr};
    // v0.5.1 Track R5.4: 4-slot pinned coherent mapped host ring for GPU-selector DDTree
    // top-16 `(cand_id, norm_logp)` readout (1,920 B/round, 0 B Card-0 VRAM, 0 pageable D2H!).
    gx_df2::DdTreeTop16Ring* h_ddtree_ring = nullptr;
    gx_df2::DdTreeTop16Ring* d_ddtree_ring = nullptr;
    uint32_t ddtree_ring_seq = 0;
    hipEvent_t ev_out_ready = nullptr;
    hipStream_t ctx_st = nullptr;
    hipGraphExec_t round_exec[gx_df2::kMaxBlock][2] = {};
    hipGraphExec_t peer_exec[gx_df2::kMaxBlock][2] = {};
    uint16_t* d_sel_pred_cb = nullptr;
    uint16_t* d_sel_succ_cb = nullptr;
    uint16_t* h_sel_pred_pin = nullptr;
    uint16_t* h_sel_succ_pin = nullptr;
    df2_s50::Df2SelScratch* d_sel_scr = nullptr;
    uint8_t*  d_head_pref_c1 = nullptr;
    int head_pref_split = 0;
    int prefix_rows = 0;
    int high_pos[3] = {-1000000, -1000000, -1000000};
    int prewarmed_max_df2 = 0;
    bool prewarmed_use_dvocab = false;

    // Optional lossless `--draft-vocab` filter per card (Stage 3C: optional balanced 50/50 TP=2 Card-1 pack)
    bool use_dvocab = false;
    int32_t* d_dv_local[2] = {nullptr, nullptr};
    int32_t* d_dv_global[2] = {nullptr, nullptr};
    uint8_t* d_dv_w_c1 = nullptr;
    int dv_n[2] = {0, 0};

    // EVICT cost model + SAM ngram drafter + Stage 4 (v0.2.0) exact burst + v0.4.0 W4 Blumer SAM + v0.4.5 DDTree
    mtp::EvictCost evict;
    mtp::NgramDrafter ngram;
    tp2::burst_ex::BurstCtx burst;
    gx::v04::sam::SamAutomaton sam_v04;
    gx::v04::sam::SamSpliceController sam_ctrl;
    gx::v045::SessionPmiTable pmi;
    gx::v045::ColdTierGovernor ddtree_gov;
};

static inline bool df2_ready(const DFlash2Ctx& D) { return D.ready; }

static inline void df2_free(Engine& E, DFlash2Ctx& D) {
    if (!D.ready && !D.mod.loaded && !D.d_tap_t1 && !D.ctx_st && !D.h_peer) return;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        (void)hipSetDevice(E.c[r].dev);
        if (E.st[r]) (void)hipStreamSynchronize(E.st[r]);
    }
    (void)hipSetDevice(E.c[0].dev);
    if (D.ctx_st) (void)hipStreamSynchronize(D.ctx_st);
    for (int k = 0; k < gx_df2::kMaxBlock; ++k) {
        for (int p = 0; p < 2; ++p) {
            if (D.round_exec[k][p]) {
                if (E.od[0]) E.od[0]->forget(D.round_exec[k][p]);
                (void)hipGraphExecDestroy(D.round_exec[k][p]);
                D.round_exec[k][p] = nullptr;
            }
        }
    }
    for (int b = 0; b <= gx_df2::kMaxBlock; ++b) {
        if (D.mod.fwd_exec[b] && E.od[0]) E.od[0]->forget(D.mod.fwd_exec[b]);
        for (int sl = 0; sl < 2; ++sl) {
            if (D.mod.ctx_exec[sl][b] && E.od[0]) E.od[0]->forget(D.mod.ctx_exec[sl][b]);
        }
    }
    if constexpr (gx::ActiveSpec::kTP > 1) {
        (void)hipSetDevice(E.c[1].dev);
        for (int k = 0; k < gx_df2::kMaxBlock; ++k) {
            for (int p = 0; p < 2; ++p) {
                if (D.peer_exec[k][p]) {
                    if (E.od[1]) E.od[1]->forget(D.peer_exec[k][p]);
                    (void)hipGraphExecDestroy(D.peer_exec[k][p]);
                    D.peer_exec[k][p] = nullptr;
                }
            }
        }
    }
    if (D.d_tap_t1) { (void)hipSetDevice(E.c[0].dev); (void)hipFree(D.d_tap_t1); D.d_tap_t1 = nullptr; }
    if (D.d_tap_bt) { (void)hipFree(D.d_tap_bt); D.d_tap_bt = nullptr; }
    if (D.d_pf_batch_f32) { (void)hipFree(D.d_pf_batch_f32); D.d_pf_batch_f32 = nullptr; }
    if (D.d_mask_rows) { (void)hipFree(D.d_mask_rows); D.d_mask_rows = nullptr; }
    if constexpr (gx::ActiveSpec::kTP > 1) {
        (void)hipSetDevice(E.c[1].dev);
        if (D.d_out_c1) { (void)hipFree(D.d_out_c1); D.d_out_c1 = nullptr; }
        if (D.d_tk_v1_c1) { (void)hipFree(D.d_tk_v1_c1); D.d_tk_v1_c1 = nullptr; }
        if (D.d_tk_i1_c1) { (void)hipFree(D.d_tk_i1_c1); D.d_tk_i1_c1 = nullptr; }
        if (D.d_tk_v2_c1) { (void)hipFree(D.d_tk_v2_c1); D.d_tk_v2_c1 = nullptr; }
        if (D.d_tk_i2_c1) { (void)hipFree(D.d_tk_i2_c1); D.d_tk_i2_c1 = nullptr; }
        if (D.d_tk_bm_c1) { (void)hipFree(D.d_tk_bm_c1); D.d_tk_bm_c1 = nullptr; }
        if (D.d_tk_bs_c1) { (void)hipFree(D.d_tk_bs_c1); D.d_tk_bs_c1 = nullptr; }
        if (D.d_tk_lse_c1) { (void)hipFree(D.d_tk_lse_c1); D.d_tk_lse_c1 = nullptr; }
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        (void)hipSetDevice(E.c[r].dev);
        if (D.d_vscan[r]) { (void)hipFree(D.d_vscan[r]); D.d_vscan[r] = nullptr; }
        if (D.h_vfold[r]) { (void)hipHostFree(D.h_vfold[r]); D.h_vfold[r] = nullptr; }
        if (D.h_tval_pin[r]) { (void)hipHostFree(D.h_tval_pin[r]); D.h_tval_pin[r] = nullptr; }
        if (D.h_tid_pin[r]) { (void)hipHostFree(D.h_tid_pin[r]); D.h_tid_pin[r] = nullptr; }
        if (D.h_lse_pin[r]) { (void)hipHostFree(D.h_lse_pin[r]); D.h_lse_pin[r] = nullptr; }
        if (D.d_dv_local[r]) { (void)hipFree(D.d_dv_local[r]); D.d_dv_local[r] = nullptr; }
        if (D.d_dv_global[r]) { (void)hipFree(D.d_dv_global[r]); D.d_dv_global[r] = nullptr; }
        if (D.d_head_xq[r]) { (void)hipFree(D.d_head_xq[r]); D.d_head_xq[r] = nullptr; }
        if (D.d_head_xsc[r]) { (void)hipFree(D.d_head_xsc[r]); D.d_head_xsc[r] = nullptr; }
        if (D.d_head_bq[r]) { (void)hipFree(D.d_head_bq[r]); D.d_head_bq[r] = nullptr; }
        D.d_peer[r] = nullptr;
    }
    if (D.h_sel_pred_pin) { (void)hipHostFree(D.h_sel_pred_pin); D.h_sel_pred_pin = nullptr; D.d_sel_pred_cb = nullptr; }
    if (D.h_sel_succ_pin) { (void)hipHostFree(D.h_sel_succ_pin); D.h_sel_succ_pin = nullptr; D.d_sel_succ_cb = nullptr; }
    if (D.d_sel_pred_cb) { (void)hipSetDevice(E.c[0].dev); (void)hipFree(D.d_sel_pred_cb); D.d_sel_pred_cb = nullptr; }
    if (D.d_sel_succ_cb) { (void)hipSetDevice(E.c[0].dev); (void)hipFree(D.d_sel_succ_cb); D.d_sel_succ_cb = nullptr; }
    if (D.d_sel_scr) { (void)hipSetDevice(E.c[0].dev); (void)hipFree(D.d_sel_scr); D.d_sel_scr = nullptr; }
    if constexpr (gx::ActiveSpec::kTP > 1) {
        if (D.d_head_pref_c1) { (void)hipSetDevice(E.c[1].dev); (void)hipFree(D.d_head_pref_c1); D.d_head_pref_c1 = nullptr; }
        if (D.d_dv_w_c1) { (void)hipSetDevice(E.c[1].dev); (void)hipFree(D.d_dv_w_c1); D.d_dv_w_c1 = nullptr; }
    }
    D.head_pref_split = 0;
    if (D.ev_out_ready) { (void)hipSetDevice(E.c[0].dev); (void)hipEventDestroy(D.ev_out_ready); D.ev_out_ready = nullptr; }
    if (D.ctx_st) { (void)hipSetDevice(E.c[0].dev); (void)hipStreamDestroy(D.ctx_st); D.ctx_st = nullptr; }
    if (D.h_peer) { (void)hipHostFree(D.h_peer); D.h_peer = nullptr; }
    if (D.h_ddtree_ring) { (void)hipHostFree(D.h_ddtree_ring); D.h_ddtree_ring = nullptr; }
    D.d_ddtree_ring = nullptr;
    D.ddtree_ring_seq = 0;
    if (D.h_head_bq_pin) { (void)hipHostFree(D.h_head_bq_pin); D.h_head_bq_pin = nullptr; }
    if (D.h_emb0_pin) { (void)hipHostFree(D.h_emb0_pin); D.h_emb0_pin = nullptr; }
    if (D.h_out_pin) { (void)hipHostFree(D.h_out_pin); D.h_out_pin = nullptr; }
    tp2::burst_ex::burst_free(D.burst);
    D.mod.free_all();
    D.prewarmed_max_df2 = 0;
    D.prewarmed_use_dvocab = false;
    D.round_exec_ddtree = false;
    D.ready = false;
}

static inline bool df2_evict_enabled() {
    static const char* e = std::getenv("GX_DF2_EVICT");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

static inline bool df2_sam_enabled() {
    static const char* e = std::getenv("GX_DF2_SAM");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

static inline bool df2_extrap_enabled() {
    static const char* e = std::getenv("GX_DF2_EXTRAP");
    static const bool on = (e != nullptr) && (std::atoi(e) != 0);
    return on;
}

static inline float df2_conf_thresh() {
    static const char* e = std::getenv("GX_DF2_CONF");
    static const float def_v = gx::ActiveSpec::kDefaultDf2ConfThresh;
    static const float v = (e != nullptr && e[0] != '\0') ? (float)std::atof(e) : def_v;
    return v;
}

static inline int df2_conf_mode() {
    static const char* e = std::getenv("GX_DF2_CONF_MODE");
    static const int v = (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    return v;
}

static inline bool df2_sam_chain_enabled() {
    static const char* e = std::getenv("GX_DF2_CHAIN");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

static inline bool df2_prewarm_enabled() {
    static const char* e = std::getenv("GX_DF2_PREWARM");
    static const bool on = (e == nullptr) || (std::atoi(e) != 0);
    return on;
}

static inline void df2_note_tok(DFlash2Ctx& D, int32_t tok, int pos) {
    if (D.prefix_rows > 0 && tok >= D.prefix_rows && tok < 248044) {
        if (pos > D.high_pos[2]) {
            D.high_pos[0] = D.high_pos[1];
            D.high_pos[1] = D.high_pos[2];
            D.high_pos[2] = pos;
        }
    }
}

static inline bool df2_load_dvocab(const Engine& E, DFlash2Ctx& D, const char* path, std::string* err) {
    FILE* f = std::fopen(path, "rb");
    if (!f) { if (err) *err = std::string("dflash2: cannot open draft-vocab ") + path; return false; }
    std::fseek(f, 0, SEEK_END);
    const long sz = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (sz <= 0 || (sz & 3) != 0) {
        std::fclose(f);
        if (err) *err = "dflash2: draft-vocab file size must be a positive multiple of 4 bytes";
        return false;
    }
    std::vector<uint32_t> keep((size_t)(sz / 4));
    if (std::fread(keep.data(), 4, keep.size(), f) != keep.size()) {
        std::fclose(f);
        if (err) *err = "dflash2: short read on draft-vocab";
        return false;
    }
    std::fclose(f);
    std::sort(keep.begin(), keep.end());
    keep.erase(std::unique(keep.begin(), keep.end()), keep.end());

    const uint32_t hty = E.c[0].P.head_type;
    if (hty != gx::kT_Q8_0 && hty != gx::kT_Q6_K && hty != gx::kT_Q5_K &&
        hty != gx::kT_Q4_K && hty != gx::kT_Q3_K && hty != gx::kT_IQ4_XS) {
        if (err) *err = "dflash2: --draft-vocab requires Q8_0/Q6_K/Q5_K/Q4_K/Q3_K/IQ4_XS lm_head";
        return false;
    }
    std::vector<int32_t> loc[2], glob[2];
    int tot = 0;
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        const int lo = engine_head_row_off(E, r);
        const int hi = lo + engine_head_rows_loc(E, r);
        for (uint32_t v : keep) {
            const int g = (int)v;
            if (g >= lo && g < hi) {
                loc[r].push_back(g - lo);
                glob[r].push_back(g);
            }
        }
        tot += (int)loc[r].size();
    }
    if (tot < 16) {
        if (err) *err = "dflash2: draft-vocab has fewer than 16 tokens";
        return false;
    }

    // Stage 3C: Fix GUARDRAILS §3.8 98.9% Card-0 EN/code draft-vocab skew on TP=2 by packing a
    // compact 50/50 Card-1 subset (d_dv_w_c1) via pinned-only D2H chunks (0 pageable D2H, 0-ULP exact).
    bool balanced = false;
    size_t bal_c1_bytes = 0;
    if constexpr (gx::ActiveSpec::kTP > 1) {
        const char* eb = std::getenv("GX_DF2_DVOCAB_BAL");
        const bool bal_force = (eb && !std::strcmp(eb, "force"));
        const bool bal_en = bal_force || (eb && eb[0] == '1');
        const int n0 = (int)loc[0].size();
        const int n1 = (int)loc[1].size();
        if (bal_en && n0 > (n1 * 115) / 100 + 256 && E.c[0].P.head_rows != nullptr &&
            E.c[1].P.head_rows != nullptr &&
            std::is_sorted(loc[0].begin(), loc[0].end()) &&
            std::is_sorted(loc[1].begin(), loc[1].end())) {
            const int n_move = (n0 - n1) / 2;
            const int m0_new = n0 - n_move;
            const int m1_new = n_move + n1;
            const size_t rb = (size_t)gx::row_bytes(hty, tp2::kEmbd);
            const size_t c1_bytes = (size_t)m1_new * rb;
            const size_t cap_bytes = bal_force ? (1024ull << 20) : (192ull << 20);
            size_t free1 = 0, tot1 = 0;
            GXH(hipSetDevice(E.c[1].dev));
            if (rb > 0 && n_move > 0 && c1_bytes <= cap_bytes &&
                hipMemGetInfo(&free1, &tot1) == hipSuccess &&
                free1 >= c1_bytes + (1024ull << 20)) {
                uint8_t* h_c1 = nullptr;
                uint8_t* h_chk = nullptr;
                const size_t chk_rows = std::max<size_t>(1u, (16ull << 20) / rb);
                const size_t chk_bytes = chk_rows * rb;
                if (hipHostMalloc((void**)&h_c1, c1_bytes, hipHostMallocPortable) == hipSuccess &&
                    hipHostMalloc((void**)&h_chk, chk_bytes, hipHostMallocPortable) == hipSuccess) {
                    auto gather_pinned = [&](int dev_id, const uint8_t* d_rows,
                                             const int32_t* row_ids, int nrows, uint8_t* dst_base) -> bool {
                        if (nrows <= 0) return true;
                        GXH(hipSetDevice(dev_id));
                        int idx = 0;
                        while (idx < nrows) {
                            const int r_lo = row_ids[idx];
                            const int r_lim = r_lo + (int)chk_rows;
                            int j = idx;
                            while (j < nrows && row_ids[j] < r_lim) ++j;
                            const int r_hi = row_ids[j - 1];
                            const size_t span_rows = (size_t)(r_hi - r_lo + 1);
                            if (hipMemcpy(h_chk, d_rows + (size_t)r_lo * rb, span_rows * rb,
                                          hipMemcpyDeviceToHost) != hipSuccess)
                                return false;
                            for (int k = idx; k < j; ++k) {
                                std::memcpy(dst_base + (size_t)k * rb,
                                            h_chk + (size_t)(row_ids[k] - r_lo) * rb, rb);
                            }
                            idx = j;
                        }
                        return true;
                    };
                    bool ok_g = gather_pinned(E.c[0].dev, (const uint8_t*)E.c[0].P.head_rows,
                                              loc[0].data() + m0_new, n_move, h_c1);
                    if (ok_g && n1 > 0) {
                        ok_g = gather_pinned(E.c[1].dev, (const uint8_t*)E.c[1].P.head_rows,
                                             loc[1].data(), n1, h_c1 + (size_t)n_move * rb);
                    }
                    if (ok_g) {
                        GXH(hipSetDevice(E.c[1].dev));
                        if (hipMalloc((void**)&D.d_dv_w_c1, c1_bytes) == hipSuccess) {
                            if (hipMemcpy(D.d_dv_w_c1, h_c1, c1_bytes, hipMemcpyHostToDevice) == hipSuccess) {
                                std::vector<int32_t> g1_new;
                                g1_new.reserve((size_t)m1_new);
                                g1_new.insert(g1_new.end(), glob[0].begin() + m0_new, glob[0].end());
                                g1_new.insert(g1_new.end(), glob[1].begin(), glob[1].end());
                                loc[0].resize((size_t)m0_new);
                                glob[0].resize((size_t)m0_new);
                                loc[1].clear();
                                glob[1].swap(g1_new);
                                balanced = true;
                                bal_c1_bytes = c1_bytes;
                            } else {
                                (void)hipFree(D.d_dv_w_c1);
                                D.d_dv_w_c1 = nullptr;
                            }
                        }
                    }
                }
                if (h_chk) (void)hipHostFree(h_chk);
                if (h_c1) (void)hipHostFree(h_c1);
            }
            GXH(hipSetDevice(E.c[0].dev));
        }
    }

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        D.dv_n[r] = (int)glob[r].size();
        if (!glob[r].empty()) {
            GXH(hipSetDevice(E.c[r].dev));
            if (!loc[r].empty()) {
                GXH(hipMalloc((void**)&D.d_dv_local[r], loc[r].size() * sizeof(int32_t)));
                GXH(hipMemcpy(D.d_dv_local[r], loc[r].data(), loc[r].size() * sizeof(int32_t), hipMemcpyHostToDevice));
            }
            GXH(hipMalloc((void**)&D.d_dv_global[r], glob[r].size() * sizeof(int32_t)));
            GXH(hipMemcpy(D.d_dv_global[r], glob[r].data(), glob[r].size() * sizeof(int32_t), hipMemcpyHostToDevice));
        }
    }
    GXH(hipSetDevice(E.c[0].dev));
    D.use_dvocab = true;
    if (balanced) {
        std::printf("  dflash2 draft-vocab %s: total %d (balanced TP=2: card0 %d, card1 %d, +%.1f MiB c1)\n",
                    path, tot, D.dv_n[0], D.dv_n[1], (double)bal_c1_bytes / 1048576.0);
    } else {
        std::printf("  dflash2 draft-vocab %s: total %d (card0 %d, card1 %d, 0 extra head VRAM)\n",
                    path, tot, D.dv_n[0], D.dv_n[1]);
    }
    return true;
}

static inline bool df2_ensure_ddtree_ring(Engine& E, DFlash2Ctx& D) {
    if (D.h_ddtree_ring != nullptr && D.d_ddtree_ring != nullptr) return true;
    // Allocated lazily AFTER expert_pool_both() in pinned mapped host RAM -> 0 B Card-0 VRAM
    // (GUARDRAILS §3.6: 0 resident expert shift) and zero pageable D2H (GUARDRAILS §1.9).
    if (hipHostMalloc((void**)&D.h_ddtree_ring, sizeof(gx_df2::DdTreeTop16Ring),
                      hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
        (void)hipGetLastError();
        D.h_ddtree_ring = nullptr;
        D.d_ddtree_ring = nullptr;
        return false;
    }
    std::memset(D.h_ddtree_ring, 0, sizeof(gx_df2::DdTreeTop16Ring));
    GXH(hipSetDevice(E.c[0].dev));
    if (hipHostGetDevicePointer((void**)&D.d_ddtree_ring, D.h_ddtree_ring, 0) != hipSuccess) {
        (void)hipGetLastError();
        (void)hipHostFree(D.h_ddtree_ring);
        D.h_ddtree_ring = nullptr;
        D.d_ddtree_ring = nullptr;
        return false;
    }
    D.ddtree_ring_seq = 0;
    return true;
}

static inline bool df2_ddtree_sam_graft_enabled() {
    const char* e = std::getenv("GX_V045_DDTREE_SAM_GRAFT");
    return (e != nullptr && std::atoi(e) != 0);
}

static inline int df2_nvkv_single_probe_cap(const Engine& E, int req_B) {
    if (req_B <= 1) return req_B;
    if (E.c[0].P.kv_page_slot == nullptr || E.c[0].P.kv_pager.ring == nullptr) return req_B;
    const int cap = gx::tp2::gxt3_v03::p1_decode_sub_t(
        req_B, E.c[0].P.kv_pager.vram_pages, gx::tp2::gxt3::kMaxMissPages,
        gx::tp2::gxt3_v03::p1_strict_subt_enabled());
    return (cap > 0 && cap < req_B) ? cap : req_B;
}

template <typename TP>
static inline int df2_call_ddtree_resolve_min_pos(const TP& tp, int cli_mode,
                                                  int cli_min_pos, bool kv_paged) {
    if constexpr (requires(const TP& x) {
        ddtree_resolve_min_pos(x, cli_mode, cli_min_pos, kv_paged);
    }) {
        return ddtree_resolve_min_pos(tp, cli_mode, cli_min_pos, kv_paged);
    } else {
        if (cli_mode < 0) return -1;
        if (cli_mode > 0) return (cli_min_pos >= 0) ? cli_min_pos : 0;
        if (cli_min_pos >= 0) return cli_min_pos;
        if (const char* em = std::getenv("GX_V051_DDTREE_MIN_POS"); em && em[0]) {
            const int v = std::atoi(em);
            return (v < 0) ? -1 : v;
        }
        return gx::v045::ddtree_auto_enable_for_tier(tp.kind, false, false) ? 0 : -1;
    }
}

// v0.6.0-rc2 (F1 + Addendum): Effective per-window DDTree crossover resolution combining explicit
// CLI/env flags (`--ddtree`, `--no-ddtree`, `--ddtree-min-pos`, `GX_V051_DDTREE_MIN_POS`),
// kill-switches, hardware tier auto-enable (defaults OFF across all MoE tiers), and runtime
// compatibility. Returns `-1` if disabled, `0` for immediate pos=0 activation, or `> 0` for
// deferred long-context crossover (pre-seeding `D.pmi` from token 0 with lazy host ring alloc).
static inline int df2_resolve_ddtree_min_pos(const Engine& E,
                                             gx::v045::TreeTierProfile* out_tp = nullptr) {
    uint64_t cpu_mask = E.c[0].P.cpu_moe_layer_mask;
    if constexpr (gx::ActiveSpec::kTP > 1) cpu_mask |= E.c[1].P.cpu_moe_layer_mask;
    const gx::v045::TreeTierProfile tp = gx::v045::classify_tier_profile(
        cpu_mask, g_v045_t4_layer_mask, g_nlayers,
        (gx::ActiveSpec::kNExperts > 1), gx::ActiveSpec::kGdnLayers,
        g_v045_has_cuda_sidecar, g_active_maxt,
        g_v045_cfg.tau_ddr5, g_v045_cfg.tau_nvme);
    if (out_tp) *out_tp = tp;
    if (E.c[0].P.gdn_i8 || tp2::bt_seq_mode()) return -1;
    if (!g_v045_cfg.env_valid || g_v045_cfg.env_dyn_treewy == 0) return -1;
    const bool explicit_off = (g_v045_cfg.cli_ddtree == 0 || g_v045_cfg.env_ddtree == 0);
    const bool explicit_on  = (g_v045_cfg.cli_ddtree == 1 || g_v045_cfg.env_ddtree == 1);
    const int cli_mode = explicit_off ? -1 : (explicit_on ? 1 : 0);
    const bool kv_paged = (E.c[0].P.kv_page_slot != nullptr);
    return df2_call_ddtree_resolve_min_pos(tp, cli_mode, g_ddtree_min_pos, kv_paged);
}

static inline bool df2_should_use_ddtree(const Engine& E) {
    // Only return true for eager pos=0 DDTree so deferred `ddtree_min_pos > 0` does NOT eagerly
    // allocate `df2_ensure_ddtree_ring` or invalidate linear drafter graphs before crossover.
    return df2_resolve_ddtree_min_pos(E) == 0;
}

static inline bool df2_init(Engine& E, DFlash2Ctx& D, const char* path, std::string* err,
                            const char* model_path = nullptr) {
    std::string auto_path;
    if (path == nullptr || path[0] == '\0' || std::strcmp(path, "auto") == 0) {
        if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kMuseGlimmer15) {
            auto_path = gx::v045::resolve_default_dflash2_path_glimmer15(model_path);
        } else {
            auto_path = resolve_default_dflash2_path(gx::ActiveSpec::kUseS50Fast35BPath, model_path);
        }
        if (auto_path.empty()) {
            if (err) *err = "dflash2: auto-discovery found no checkpoint (pass --dflash2 <path> or set GX_DFLASH2_DIR / GX_MODEL_DIR)";
            return false;
        }
        path = auto_path.c_str();
    }
    std::string e2;
    size_t f0[2] = {0, 0}, t0[2] = {0, 0};
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        (void)hipMemGetInfo(&f0[r], &t0[r]);
    }

    if (!D.mod.load(path, E.c[0].dev, e2)) {
        if (err) *err = e2;
        return false;
    }
    const auto& C = D.mod.cfg;
    if (C.H != tp2::kEmbd) {
        if (err) *err = "dflash2 hidden_size mismatch vs compiled ActiveSpec::kEmbd";
        return false;
    }
    const int64_t n_vocab = engine_vocab_size(E);
    if (C.mask_id < 0 || C.mask_id >= n_vocab) {
        char ebuf[192];
        std::snprintf(ebuf, sizeof(ebuf),
                      "dflash2: mask_token_id=%d out of target vocab range [0, %lld)",
                      C.mask_id, (long long)n_vocab);
        std::fprintf(stderr, "!! %s\n", ebuf);
        if (err) *err = ebuf;
        return false;
    }

    // Card 0 allocations: tap buffers, cached mask_id rows
    GXH(hipSetDevice(E.c[0].dev));
    const size_t fk = (size_t)C.n_taps * (size_t)C.H;
    GXH(hipMalloc((void**)&D.d_tap_t1, fk * sizeof(float)));
    GXH(hipMalloc((void**)&D.d_tap_bt, (size_t)tp2::kMaxT * fk * sizeof(float)));
    GXH(hipMalloc((void**)&D.d_pf_batch_f32, (size_t)gx_df2::kMaxBlock * fk * sizeof(float)));
    GXH(hipMalloc((void**)&D.d_mask_rows, (size_t)(gx_df2::kMaxBlock - 1) * (size_t)C.H * sizeof(float)));

    // Pre-dequantize mask_token_id once into [7, H] on Card 0
    std::vector<float> mask_emb((size_t)C.H);
    const int64_t emb_rb = gx::row_bytes(E.tok_emb.type, tp2::kEmbd);
    gx::dequant_row(E.tok_emb.type, E.tok_emb.p + (int64_t)C.mask_id * emb_rb, mask_emb.data(), tp2::kEmbd);
    for (int i = 0; i < gx_df2::kMaxBlock - 1; ++i) {
        GXH(hipMemcpy(D.d_mask_rows + (size_t)i * (size_t)C.H, mask_emb.data(),
                      (size_t)C.H * sizeof(float), hipMemcpyHostToDevice));
    }

    int tap_bi = (gx::ActiveSpec::kFamily == gx::ModelFamily::kMuseGlimmer15 || C.H == 2048) ? 1 : 0;
    if (const char* et = std::getenv("GX_DF2_TAP_MODE"); et != nullptr)
        tap_bi = (std::atoi(et) != 0) ? 1 : 0;
    E.c[0].P.df2_tap = D.d_tap_t1;
    E.c[0].P.df2_n_taps = C.n_taps;
    E.c[0].P.df2_tap_block_input = tap_bi;
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        // v0.6.0-rc2 (F5): Only use 4-tap kDfly2TapLayers [21,26,31,35] for 4-tap DFly2 checkpoints;
        // for standard 5-tap DFlash-2 (e.g. target_layer_ids=[0,10,19,29,39]), map C.taps[i]+1 -> [1,11,20,30,40]!
        E.c[0].P.df2_n_taps = gx::nemochonk::resolve_nemochonk_df2_tap_entries(
            C.taps, C.n_taps, E.c[0].P.df2_tap_entry);
    } else if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        // DSpark taps build_hc_mean(X) entering target layers [37, 38, 39] (Audit Catch #10: NORM RoPE!).
        for (int i = 0; i < 8; ++i) {
            E.c[0].P.df2_tap_entry[i] = (i < 3) ? gx::dsv41::DsparkSpec::kTargetLayers[i] : -1;
        }
        if (E.c[0].P.df2_n_taps <= 0 || E.c[0].P.df2_n_taps > 3) E.c[0].P.df2_n_taps = 3;
    } else
#endif
    {
        for (int i = 0; i < 8; ++i)
            E.c[0].P.df2_tap_entry[i] = (i < C.n_taps) ? (C.taps[i] + 1) : -1;
    }
    E.c[0].bs.df2_tap = D.d_tap_bt;
    GXH(hipEventCreateWithFlags(&D.ev_out_ready, hipEventDisableTiming));
    // §50.4 Phase B.3: On QFN (kEmbd > 2048, --cpu-moe-cold), omit separate D.ctx_st so Card 0
    // stays <= 4 streams (<= GPU_MAX_HW_QUEUES), preventing ROCm 10.2 HW-queue rotation that broke
    // Card-0 OwnDispatch capture (STAYS=14 -> 0, saving ~5.9 ms/win vs ~0.04 ms ingest overlap).
    if constexpr (gx::ActiveSpec::kAllowAuxDraftStream) {
        GXH(hipStreamCreateWithFlags(&D.ctx_st, hipStreamNonBlocking));
    }

    if constexpr (gx::ActiveSpec::kTP > 1) {
        // Card 1 allocations: 7-row hidden bounce + top-16 scratch (~0.1 MB!)
        GXH(hipSetDevice(E.c[1].dev));
        GXH(hipMalloc((void**)&D.d_out_c1, (size_t)(gx_df2::kMaxBlock - 1) * (size_t)C.H * sizeof(float)));
        GXH(hipMalloc((void**)&D.d_tk_v1_c1, (size_t)gx_df2::kMaxBlock * gx_df2::kTopKBlk * 16u * sizeof(float)));
        GXH(hipMalloc((void**)&D.d_tk_i1_c1, (size_t)gx_df2::kMaxBlock * gx_df2::kTopKBlk * 16u * sizeof(int)));
        GXH(hipMalloc((void**)&D.d_tk_v2_c1, (size_t)gx_df2::kMaxBlock * 16u * sizeof(float)));
        GXH(hipMalloc((void**)&D.d_tk_i2_c1, (size_t)gx_df2::kMaxBlock * 16u * sizeof(int)));
        GXH(hipMalloc((void**)&D.d_tk_bm_c1, (size_t)gx_df2::kMaxBlock * gx_df2::kTopKBlk * sizeof(float)));
        GXH(hipMalloc((void**)&D.d_tk_bs_c1, (size_t)gx_df2::kMaxBlock * gx_df2::kTopKBlk * sizeof(float)));
        GXH(hipMalloc((void**)&D.d_tk_lse_c1, (size_t)gx_df2::kMaxBlock * 2u * sizeof(float)));
    }

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMalloc((void**)&D.d_vscan[r], (size_t)kPinMaxT * 2u * sizeof(float)));
        GXH(hipHostMalloc((void**)&D.h_vfold[r], (size_t)kPinMaxT * 2u * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
        GXH(hipMalloc((void**)&D.d_head_xq[r], (size_t)(gx_df2::kMaxBlock - 1) * (size_t)tp2::kEmbd));
        GXH(hipMalloc((void**)&D.d_head_xsc[r],
                      (size_t)(gx_df2::kMaxBlock - 1) * (size_t)(tp2::kEmbd >> 5) * sizeof(float)));
        GXH(hipMalloc((void**)&D.d_head_bq[r],
                      (size_t)(gx_df2::kMaxBlock - 1) * (size_t)(tp2::kEmbd >> 5) * sizeof(df2_s50::HeadQ8Blk)));
        GXH(hipHostMalloc((void**)&D.h_tval_pin[r], (size_t)gx_df2::kMaxBlock * 16u * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
        GXH(hipHostMalloc((void**)&D.h_tid_pin[r], (size_t)gx_df2::kMaxBlock * 16u * sizeof(int),
                          hipHostMallocPortable | hipHostMallocMapped));
        GXH(hipHostMalloc((void**)&D.h_lse_pin[r], (size_t)gx_df2::kMaxBlock * 2u * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped));
    }
    GXH(hipHostMalloc((void**)&D.h_emb0_pin, (size_t)C.H * sizeof(float),
                      hipHostMallocPortable | hipHostMallocMapped));
    GXH(hipHostMalloc((void**)&D.h_out_pin, (size_t)(gx_df2::kMaxBlock - 1) * (size_t)C.H * sizeof(float),
                      hipHostMallocPortable | hipHostMallocMapped));
    GXH(hipHostMalloc((void**)&D.h_head_bq_pin,
                      (size_t)(gx_df2::kMaxBlock - 1) * (size_t)(tp2::kEmbd >> 5) * sizeof(df2_s50::HeadQ8Blk),
                      hipHostMallocPortable | hipHostMallocMapped));
    GXH(hipHostMalloc((void**)&D.h_peer, sizeof(df2_s50::Df2PeerSlab),
                      hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable));
    std::memset(D.h_peer, 0, sizeof(df2_s50::Df2PeerSlab));
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipHostGetDevicePointer((void**)&D.d_peer[r], D.h_peer, 0));
    }
    GXH(hipSetDevice(E.c[0].dev));
    GXH(hipHostGetDevicePointer((void**)&D.mod.d_emb0_map, D.h_emb0_pin, 0));
    D.mod.d_mask_rows_ref = D.d_mask_rows;
    D.mod.d_tap_t1_ref = D.d_tap_t1;
    D.mod.d_tap_bt_ref = D.d_tap_bt;

    const char* dv_path = g_draft_vocab_path ? g_draft_vocab_path : std::getenv("GX_MTP_DVOCAB");
    if (dv_path && dv_path[0]) {
        if (!df2_load_dvocab(E, D, dv_path, err)) return false;
    }

    if (!D.use_dvocab) {
        const char* ehr = std::getenv("GX_DF2_HEAD_ROWS");
        // §50.5 Wave 2d: QFN BPE ASCII/EN/code vocab fits cleanly inside 102,400 (52K+50K across 2 cards,
        // -33% head_kq latency = -106 us/round, +50 MiB free C1 VRAM; 100%-lossless high_burst fallback to 248K!).
        // Muse-Glimmer-1.5 places control/EOS/mask tokens at 200000..201818 (full 202,048 vocab -> hr_def = 0).
        const int hr_def = (gx::ActiveSpec::kFamily == gx::ModelFamily::kMuseGlimmer15)
            ? 0
            : ((!gx::ActiveSpec::kUseS50Fast35BPath) ? 102400 : 152064);
        const int hr = (ehr != nullptr) ? std::atoi(ehr) : hr_def;
        const int full_v = (int)engine_vocab_size(E);
        D.prefix_rows = (hr > 0 && hr < full_v) ? hr : 0;
    }
    // §50.2 Rev5h + §50.4 Phase B.2: GPU BF16 selector codebooks on BOTH 35B (VRAM when >= 1 GiB
    // free, or zero-copy mapped host on TP=1) AND QFN (dequantize Q4_K/Q6_K/Q8_0/etc. -> IEEE RNE
    // BF16 in zero-copy mapped pinned host RAM -> 0 B VRAM impact, ~30-200 KB/round PCIe reads -> gsel=1!).
    if (df2_s50::df2_gpu_sel_on() && D.mod.sel_pred_host.ptr != nullptr &&
        D.mod.sel_succ_host.ptr != nullptr && C.rank <= 512 && (C.rank & 7) == 0) {
        const size_t cb_bytes = (size_t)C.vocab * (size_t)C.rank * sizeof(uint16_t);
        const bool native_bf16 = (D.mod.sel_pred_host.type == gx::kT_BF16 &&
                                  D.mod.sel_succ_host.type == gx::kT_BF16);
        auto fill_bf16_cb = [&](uint16_t* dst, const gx_df2::RawTensorInfo& ti) -> bool {
            if (ti.type == gx::kT_BF16) {
                std::memcpy(dst, ti.ptr, cb_bytes);
                return true;
            }
            const int64_t rb = gx::row_bytes(ti.type, C.rank);
            if (rb <= 0) return false;
            std::vector<float> tmp((size_t)C.rank);
            for (int r = 0; r < C.vocab; ++r) {
                gx_df2::dequant_row_host((const uint8_t*)ti.ptr + (size_t)r * (size_t)rb,
                                         ti.type, C.rank, tmp.data());
                uint16_t* out = dst + (size_t)r * (size_t)C.rank;
                for (int j = 0; j < C.rank; ++j) {
                    uint32_t u = 0;
                    std::memcpy(&u, &tmp[(size_t)j], 4);
                    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
                        out[j] = (uint16_t)((u >> 16) | 0x0040u);
                    } else {
                        u += 0x7FFFu + ((u >> 16) & 1u);
                        out[j] = (uint16_t)(u >> 16);
                    }
                }
            }
            return true;
        };
        size_t free0 = 0, tot0 = 0;
        GXH(hipSetDevice(E.c[0].dev));
        bool sel_ok = false;
        if constexpr (gx::ActiveSpec::kTP > 1 && gx::ActiveSpec::kUseS50Fast35BPath) {
            if (native_bf16 && hipMemGetInfo(&free0, &tot0) == hipSuccess &&
                free0 >= 2u * cb_bytes + (1024ull << 20)) {
                if (hipMalloc((void**)&D.d_sel_pred_cb, cb_bytes) == hipSuccess &&
                    hipMalloc((void**)&D.d_sel_succ_cb, cb_bytes) == hipSuccess) {
                    if (hipMemcpy(D.d_sel_pred_cb, D.mod.sel_pred_host.ptr, cb_bytes, hipMemcpyHostToDevice) == hipSuccess &&
                        hipMemcpy(D.d_sel_succ_cb, D.mod.sel_succ_host.ptr, cb_bytes, hipMemcpyHostToDevice) == hipSuccess) {
                        D.vram_c0 += 2u * cb_bytes;
                        sel_ok = true;
                    } else {
                        (void)hipFree(D.d_sel_pred_cb); (void)hipFree(D.d_sel_succ_cb);
                        D.d_sel_pred_cb = nullptr; D.d_sel_succ_cb = nullptr;
                    }
                } else {
                    if (D.d_sel_pred_cb) { (void)hipFree(D.d_sel_pred_cb); D.d_sel_pred_cb = nullptr; }
                    if (D.d_sel_succ_cb) { (void)hipFree(D.d_sel_succ_cb); D.d_sel_succ_cb = nullptr; }
                }
            }
        }
        if (!sel_ok) {
            // Zero-copy mapped pinned host RAM (0 B VRAM on QFN & TP=1 / tight VRAM!)
            if (hipHostMalloc((void**)&D.h_sel_pred_pin, cb_bytes, hipHostMallocPortable | hipHostMallocMapped) == hipSuccess &&
                hipHostMalloc((void**)&D.h_sel_succ_pin, cb_bytes, hipHostMallocPortable | hipHostMallocMapped) == hipSuccess) {
                const bool ok_p = fill_bf16_cb(D.h_sel_pred_pin, D.mod.sel_pred_host);
                const bool ok_s = ok_p && fill_bf16_cb(D.h_sel_succ_pin, D.mod.sel_succ_host);
                void* dp = nullptr; void* ds = nullptr;
                if (ok_s &&
                    hipHostGetDevicePointer(&dp, D.h_sel_pred_pin, 0) == hipSuccess &&
                    hipHostGetDevicePointer(&ds, D.h_sel_succ_pin, 0) == hipSuccess) {
                    D.d_sel_pred_cb = (uint16_t*)dp;
                    D.d_sel_succ_cb = (uint16_t*)ds;
                    if (hipMalloc((void**)&D.d_sel_scr, sizeof(df2_s50::Df2SelScratch)) != hipSuccess) {
                        (void)hipGetLastError();
                        D.d_sel_scr = nullptr;
                    }
                } else {
                    (void)hipHostFree(D.h_sel_pred_pin); (void)hipHostFree(D.h_sel_succ_pin);
                    D.h_sel_pred_pin = nullptr; D.h_sel_succ_pin = nullptr;
                }
            } else {
                if (D.h_sel_pred_pin) { (void)hipHostFree(D.h_sel_pred_pin); D.h_sel_pred_pin = nullptr; }
                if (D.h_sel_succ_pin) { (void)hipHostFree(D.h_sel_succ_pin); D.h_sel_succ_pin = nullptr; }
            }
        }
    }
    if constexpr (gx::ActiveSpec::kTP > 1) {
        const uint32_t hty_s = E.c[0].P.head_type;
        const int r0_rows = engine_head_rows_loc(E, 0);
        const int r1_rows = engine_head_rows_loc(E, 1);
        const int full_v_tp2 = r0_rows + r1_rows;
        if (df2_s50::df2_head_split_on() && !D.use_dvocab && D.prefix_rows >= 16 &&
            D.prefix_rows < full_v_tp2 && E.c[0].P.head_rows != nullptr &&
            (hty_s == gx::kT_Q6_K || hty_s == gx::kT_Q8_0 || hty_s == gx::kT_Q5_K || hty_s == gx::kT_Q4_K)) {
            // Asymmetric split: 56%/44% on 35B, 51%/49% on QFN (wider K=2560 head) -> 0 select spin!
            const int split_pct = (!gx::ActiveSpec::kUseS50Fast35BPath) ? 51 : 56;
            int split = ((D.prefix_rows * split_pct) / 100) & ~7;
            if (split > r0_rows) split = r0_rows;
            const int c1_rows = D.prefix_rows - split;
            const size_t rb = (size_t)gx::row_bytes(hty_s, tp2::kEmbd);
            const size_t c1_bytes = (size_t)c1_rows * rb;
            const int n_from_c0 = (split < r0_rows) ? std::min(c1_rows, r0_rows - split) : 0;
            const int n_from_c1 = c1_rows - n_from_c0;
            size_t free1 = 0, tot1 = 0;
            GXH(hipSetDevice(E.c[1].dev));
            if (split > 0 && c1_rows > 0 && n_from_c0 > 0 && hipMemGetInfo(&free1, &tot1) == hipSuccess &&
                free1 >= c1_bytes + (1024ull << 20)) {
                uint8_t* h_tmp = nullptr;
                const size_t c0_bytes = (size_t)n_from_c0 * rb;
                if (hipHostMalloc((void**)&h_tmp, c0_bytes, hipHostMallocPortable) == hipSuccess) {
                    GXH(hipSetDevice(E.c[0].dev));
                    const bool ok_d2h = (hipMemcpy(h_tmp, (const uint8_t*)E.c[0].P.head_rows + (size_t)split * rb,
                                                   c0_bytes, hipMemcpyDeviceToHost) == hipSuccess);
                    GXH(hipSetDevice(E.c[1].dev));
                    if (ok_d2h && hipMalloc((void**)&D.d_head_pref_c1, c1_bytes) == hipSuccess) {
                        bool ok_copy = (hipMemcpy(D.d_head_pref_c1, h_tmp, c0_bytes, hipMemcpyHostToDevice) == hipSuccess);
                        if (ok_copy && n_from_c1 > 0 && E.c[1].P.head_rows != nullptr) {
                            ok_copy = (hipMemcpy(D.d_head_pref_c1 + c0_bytes, (const uint8_t*)E.c[1].P.head_rows,
                                                 (size_t)n_from_c1 * rb, hipMemcpyDeviceToDevice) == hipSuccess);
                        }
                        if (ok_copy) {
                            D.head_pref_split = split;
                            D.vram_c1 += c1_bytes;
                        } else {
                            (void)hipFree(D.d_head_pref_c1); D.d_head_pref_c1 = nullptr;
                        }
                    }
                    (void)hipHostFree(h_tmp);
                }
            }
            GXH(hipSetDevice(E.c[0].dev));
        }
    }

    // Stage 4 (v0.2.0): Allocate isolated 0-ULP exact burst arena BEFORE expert_pool_both()
    // so --spec K and --spec 0 share identical nres and zero d0-borrow evictions occur.
    if (burst_is_enabled()) {
        int devs[2] = {E.c[0].dev, (gx::ActiveSpec::kTP > 1) ? E.c[1].dev : E.c[0].dev};
        const int bmax = tp2::burst_ex::burst_max_t_cfg();
        if (tp2::burst_ex::burst_alloc(D.burst, devs, bmax, C.n_taps)) {
            std::printf("  [burst] alloc maxT=%d rb_vram=%d vram=%.1f/%.1f MiB host=%.1f/%.1f MiB\n",
                        D.burst.maxt, (int)D.burst.c[0].rb_in_vram,
                        D.burst.c[0].vram_bytes / 1048576.0,
                        (gx::ActiveSpec::kTP > 1 ? D.burst.c[1].vram_bytes : 0u) / 1048576.0,
                        D.burst.c[0].host_bytes / 1048576.0,
                        (gx::ActiveSpec::kTP > 1 ? D.burst.c[1].host_bytes : 0u) / 1048576.0);
        } else {
            std::printf("  [burst] alloc skipped (insufficient memory; using standard T<=%d verify)\n",
                        tp2::kMaxT);
        }
    }

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        size_t f1 = 0, t1 = 0;
        GXH(hipSetDevice(E.c[r].dev));
        (void)hipMemGetInfo(&f1, &t1);
        const size_t used = (f0[r] > f1) ? (f0[r] - f1) : 0;
        if (r == 0) D.vram_c0 = used; else D.vram_c1 = used;
    }
    D.ready = true;
    std::printf("  dflash2 loaded: %s | H=%d L=%d NH=%d NKV=%d win=%d causal=%d tap=%s q8=%d pref=%d gsel=%d hsplit=%d conf=%.2f mask_id=%d mult=%.6f cap=%.1f taps=[",
                path, C.H, C.L, C.NH, C.NKV, C.win, C.is_causal ? 1 : 0,
                E.c[0].P.df2_tap_block_input ? "block-input" : "output",
                D.mod.s50_q8_ready ? 1 : 0, D.prefix_rows,
                (D.d_sel_pred_cb != nullptr) ? 1 : 0, D.head_pref_split,
                (double)df2_conf_thresh(), C.mask_id,
                (double)df2_head_out_mult(E, C, 0), (double)C.eff_softcap);
    for (int i = 0; i < C.n_taps; ++i) std::printf("%s%d", i ? "," : "", C.taps[i]);
    std::printf("] -> df2_tap_entry=[");
    for (int i = 0; i < E.c[0].P.df2_n_taps && i < 8; ++i)
        std::printf("%s%d", i ? "," : "", E.c[0].P.df2_tap_entry[i]);
    std::printf("] | VRAM c0=%.1f MiB c1=%.1f MiB (selector in host RAM)\n",
                (double)D.vram_c0 / (1024.0 * 1024.0), (double)D.vram_c1 / (1024.0 * 1024.0));
    return true;
}

// ============================================================================
// One Parallel DFlash-2 Draft Pass: generates `n_draft = B - 1` tokens + probs
// ============================================================================
static inline bool df2_draft_block(Engine& E, DFlash2Ctx& D, int32_t anchor, int pos_anchor,
                                   int n_draft, int32_t* out_drafts, float* out_probs,
                                   float* out_unary16 = nullptr, int32_t* out_cand16 = nullptr,
                                   double* out_lse = nullptr, float* out_hp_host = nullptr,
                                   bool* out_has_hp = nullptr) {
    const auto& C = D.mod.cfg;
    const int B = n_draft + 1;
    const bool want_ddtree = (out_unary16 != nullptr && out_cand16 != nullptr && out_lse != nullptr);
    const float dd_lse_cap = (want_ddtree && C.eff_softcap_post && C.eff_softcap > 0.0f) ? C.eff_softcap : 0.0f;
    if (out_has_hp) *out_has_hp = false;
    if (D.round_exec_ddtree != want_ddtree) {
        // Safely retire cached peer/round graphs before switching LSE/selector capture mode (GUARDRAILS §1.12).
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            GXH(hipSetDevice(E.c[r].dev));
            if (E.st[r]) GXH(hipStreamSynchronize(E.st[r]));
        }
        GXH(hipSetDevice(E.c[0].dev));
        for (int k = 0; k < gx_df2::kMaxBlock; ++k) {
            for (int p = 0; p < 2; ++p) {
                if (D.round_exec[k][p]) {
                    if (E.od[0]) E.od[0]->forget(D.round_exec[k][p]);
                    GXH(hipGraphExecDestroy(D.round_exec[k][p]));
                    D.round_exec[k][p] = nullptr;
                }
            }
        }
        if constexpr (gx::ActiveSpec::kTP > 1) {
            GXH(hipSetDevice(E.c[1].dev));
            for (int k = 0; k < gx_df2::kMaxBlock; ++k) {
                for (int p = 0; p < 2; ++p) {
                    if (D.peer_exec[k][p]) {
                        if (E.od[1]) E.od[1]->forget(D.peer_exec[k][p]);
                        GXH(hipGraphExecDestroy(D.peer_exec[k][p]));
                        D.peer_exec[k][p] = nullptr;
                    }
                }
            }
        }
        GXH(hipSetDevice(E.c[0].dev));
        D.round_exec_ddtree = want_ddtree;
        D.prewarmed_max_df2 = 0;
    }
    const int64_t emb_rb = gx::row_bytes(E.tok_emb.type, tp2::kEmbd);
    gx::dequant_row(E.tok_emb.type, E.tok_emb.p + (int64_t)anchor * emb_rb, D.h_emb0_pin, tp2::kEmbd);

    // 1. Determine per-card draft head rows (Trap 1A: runtime engine_head_rows_loc / row_off!)
    const float* d_out1_c0 = D.mod.d_out + (size_t)C.H;
    const int r0_rows = engine_head_rows_loc(E, 0);
    const int r1_rows = (gx::ActiveSpec::kTP > 1) ? engine_head_rows_loc(E, 1) : 0;
    const int r0_off  = engine_head_row_off(E, 0);
    const int r1_off  = (gx::ActiveSpec::kTP > 1) ? engine_head_row_off(E, 1) : r0_rows;
    int m0 = D.use_dvocab ? D.dv_n[0] : r0_rows;
    int m1 = (gx::ActiveSpec::kTP > 1) ? (D.use_dvocab ? D.dv_n[1] : r1_rows) : 0;
    const uint8_t* W1_head = (gx::ActiveSpec::kTP > 1)
                                 ? ((D.use_dvocab && D.d_dv_w_c1 != nullptr)
                                        ? D.d_dv_w_c1
                                        : (const uint8_t*)E.c[1].P.head_rows)
                                 : nullptr;
    int base0_head = r0_off;
    int base1_head = r1_off;
    int pref_idx = 0;
    const bool high_burst = ((pos_anchor - D.high_pos[2]) <= 256) &&
                            ((D.high_pos[2] - D.high_pos[0]) <= 64);
    if (!D.use_dvocab && D.prefix_rows > 0 && !high_burst) {
        if (gx::ActiveSpec::kTP > 1 && D.d_head_pref_c1 != nullptr && D.head_pref_split > 0) {
            m0 = D.head_pref_split;
            m1 = D.prefix_rows - D.head_pref_split;
            W1_head = D.d_head_pref_c1;
            base1_head = D.head_pref_split;
        } else {
            m0 = std::min(D.prefix_rows, r0_rows);
            m1 = (gx::ActiveSpec::kTP > 1) ? std::min(r1_rows, std::max(0, D.prefix_rows - r0_rows)) : 0;
        }
        pref_idx = 1;
    }

    const uint32_t hty = E.c[0].P.head_type;
    const bool use_s50_head = df2_s50::df2_s50_on() && n_draft <= 15 &&
                              (hty == gx::kT_Q6_K || hty == gx::kT_Q8_0 ||
                               hty == gx::kT_Q5_K || hty == gx::kT_Q4_K ||
                               ((hty == gx::kT_IQ4_XS || hty == gx::kT_NVFP4) &&
                                gx::v04::w1::v04_w1_enabled()));
    const bool use_peer_graph = use_s50_head && df2_s50::df2_peer_graph_on() && !D.use_dvocab &&
                                D.h_peer != nullptr && D.d_peer[0] != nullptr &&
                                D.mod.s50_q8_ready && D.mod.d_emb0_map != nullptr &&
                                D.mod.d_mask_rows_ref != nullptr && D.mod.d_s_map != nullptr &&
                                C.rank <= 512;
    // Track R5.4: Lift `!want_ddtree` so the GPU bilinear selector & peer HIP graph stay active
    // under DDTree, writing ONLY 1,920 B `(cand_id, norm_logp)` into the pinned host ring buffer!
    const bool ddtree_ring_ok = !want_ddtree || (use_peer_graph && df2_ensure_ddtree_ring(E, D));
    const bool use_gpu_sel = use_peer_graph && ddtree_ring_ok && D.d_sel_pred_cb != nullptr &&
                             D.d_sel_succ_cb != nullptr && m0 > 0;
    bool peer_graph_used = false;

    if (use_peer_graph) {
        // §50.2 Rev5d: 100% pure-kernel round_exec (OwnDispatch) + peer_exec (hipGraphLaunch)
        // with in-graph GPU `k_df2_select_s50` (128 B host readout) & 2-card 62K+62K split prefix head!
        if (m1 > 0 && !D.peer_exec[n_draft][pref_idx]) {
            GXH(hipSetDevice(E.c[1].dev));
            GXH(hipStreamSynchronize(E.st[1]));
            hipGraph_t pg = nullptr;
            if (hipStreamBeginCapture(E.st[1], hipStreamCaptureModeRelaxed) == hipSuccess) {
                static_assert((sizeof(df2_s50::HeadQ8Blk) % 16u) == 0u, "HeadQ8Blk must be 16B-aligned");
                static_assert(sizeof(df2_s50::Df2PeerSlab::bq) >=
                                  15u * (tp2::kEmbd >> 5) * sizeof(df2_s50::HeadQ8Blk),
                              "Df2PeerSlab::bq too small for ActiveSpec::kEmbd");
                const int n_u4 = n_draft * (tp2::kEmbd >> 5) * (int)(sizeof(df2_s50::HeadQ8Blk) / 16u);
                df2_s50::k_df2_peer_wait_s50<<<1, 32, 0, E.st[1]>>>(&D.d_peer[1]->flag_bq, &D.d_peer[1]->err_c1);
                df2_s50::k_df2_copy_u4_s50<<<(n_u4 + 255) >> 8, 256, 0, E.st[1]>>>(
                    (const uint4*)D.d_peer[1]->bq, (uint4*)D.d_head_bq[1], n_u4);
                const float df2_mult = df2_head_out_mult(E, C, 1);
                const float df2_cap  = C.eff_softcap_post ? 0.0f : C.eff_softcap;
                if (!gx::v04::w1::launch_v04_df2_head_wmma(
                        E.c[1].P.head_type, W1_head, D.d_head_bq[1], nullptr,
                        E.c[1].bs.logits_loc, m1, tp2::kEmbd, n_draft, E.st[1],
                        df2_mult, df2_cap)) {
                    df2_s50::launch_head_kq_s50(E.c[1].P.head_type, W1_head,
                                                D.d_head_bq[1], nullptr,
                                                E.c[1].bs.logits_loc, m1, tp2::kEmbd, n_draft, E.st[1]);
                    if (df2_mult != 1.0f || df2_cap > 0.0f) {
                        gx_df2::k_df2_logit_transform<<<dim3((unsigned)((m1 + 255) >> 8), (unsigned)n_draft), 256, 0, E.st[1]>>>(
                            E.c[1].bs.logits_loc, m1, n_draft, df2_mult, df2_cap);
                    }
                }
                gx_df2::k_df2_topk16_s1<<<dim3((unsigned)gx_df2::kTopKBlk, (unsigned)n_draft), 256, 0, E.st[1]>>>(
                    E.c[1].bs.logits_loc, m1, base1_head,
                    nullptr, D.d_tk_v1_c1, D.d_tk_i1_c1,
                    want_ddtree ? D.d_tk_bm_c1 : nullptr,
                    want_ddtree ? D.d_tk_bs_c1 : nullptr,
                    dd_lse_cap);
                gx_df2::k_df2_topk16_s2<<<n_draft, 256, 0, E.st[1]>>>(
                    D.d_tk_v1_c1, D.d_tk_i1_c1, gx_df2::kTopKBlk * 16, D.d_tk_v2_c1, D.d_tk_i2_c1,
                    want_ddtree ? D.d_tk_bm_c1 : nullptr,
                    want_ddtree ? D.d_tk_bs_c1 : nullptr,
                    want_ddtree ? gx_df2::kTopKBlk : 0,
                    want_ddtree ? D.d_tk_lse_c1 : nullptr);
                df2_s50::k_df2_peer_pub_topk_s50<<<1, 256, 0, E.st[1]>>>(
                    D.d_tk_v2_c1, D.d_tk_i2_c1, D.d_peer[1]->tk_val, D.d_peer[1]->tk_id,
                    &D.d_peer[1]->flag_tk, n_draft * 16,
                    want_ddtree ? D.d_tk_lse_c1 : nullptr,
                    want_ddtree ? D.d_peer[1]->tk_lse : nullptr,
                    want_ddtree ? (n_draft * 2) : -1);
                if (hipStreamEndCapture(E.st[1], &pg) == hipSuccess && pg) {
                    size_t nn = 0;
                    GXH(hipGraphGetNodes(pg, nullptr, &nn));
                    GXH(hipGraphInstantiate(&D.peer_exec[n_draft][pref_idx], pg, nullptr, nullptr, 0));
                    GXH(hipGraphDestroy(pg));
                    if (E.od[1]) {
                        E.od[1]->note(D.peer_exec[n_draft][pref_idx], nn);
                        // Pre-capture Card 1 OwnDispatch tape ONCE with flag_bq=1 (0 deadlock!)
                        D.h_peer->flag_bq = 1u; D.h_peer->flag_tk = 0u; D.h_peer->err_c1 = 0u;
                        std::atomic_thread_fence(std::memory_order_seq_cst);
                        for (int w = 0; w < 3 && !E.od[1]->is_ready(D.peer_exec[n_draft][pref_idx]); ++w) {
                            GXH(gx_launch_graph(E, 1, D.peer_exec[n_draft][pref_idx]));
                            GXH(hipStreamSynchronize(E.st[1]));
                            gx_prepare_graph(E, 1, D.peer_exec[n_draft][pref_idx]);
                        }
                        D.h_peer->flag_bq = 0u; D.h_peer->flag_tk = 0u; D.h_peer->err_c1 = 0u;
                    }
                }
            }
        }
        if (!D.round_exec[n_draft][pref_idx]) {
            GXH(hipSetDevice(E.c[0].dev));
            GXH(hipStreamSynchronize(E.st[0]));
            hipGraph_t rg = nullptr;
            if (hipStreamBeginCapture(E.st[0], hipStreamCaptureModeRelaxed) == hipSuccess) {
                D.mod.forward_block_body(D.mod.d_s_pos, 0, B, E.st[0]);
                df2_s50::k_df2_quant_head_q8_peer_s50<<<dim3((unsigned)(tp2::kEmbd >> 5), (unsigned)n_draft), 32, 0, E.st[0]>>>(
                    d_out1_c0, D.d_head_bq[0], (m1 > 0) ? D.d_peer[0]->bq : nullptr, tp2::kEmbd);
                if (m1 > 0) {
                    df2_s50::k_df2_peer_signal_s50<<<1, 32, 0, E.st[0]>>>(&D.d_peer[0]->flag_bq);
                }
                if (m0 > 0) {
                    const float df2_mult = df2_head_out_mult(E, C, 0);
                    const float df2_cap  = C.eff_softcap_post ? 0.0f : C.eff_softcap;
                    if (!gx::v04::w1::launch_v04_df2_head_wmma(
                            hty, E.c[0].P.head_rows, D.d_head_bq[0], nullptr,
                            E.c[0].bs.logits_loc, m0, tp2::kEmbd, n_draft, E.st[0],
                            df2_mult, df2_cap)) {
                        df2_s50::launch_head_kq_s50(hty, (const uint8_t*)E.c[0].P.head_rows, D.d_head_bq[0],
                                                    nullptr, E.c[0].bs.logits_loc, m0, tp2::kEmbd, n_draft, E.st[0]);
                        if (df2_mult != 1.0f || df2_cap > 0.0f) {
                            gx_df2::k_df2_logit_transform<<<dim3((unsigned)((m0 + 255) >> 8), (unsigned)n_draft), 256, 0, E.st[0]>>>(
                                E.c[0].bs.logits_loc, m0, n_draft, df2_mult, df2_cap);
                        }
                    }
                    D.mod.extract_topk16(E.c[0].bs.logits_loc, n_draft, m0, base0_head, E.st[0], nullptr,
                                         want_ddtree ? D.mod.d_tk_lse : nullptr, dd_lse_cap);
                }
                if (use_gpu_sel) {
                    if (D.d_sel_scr != nullptr) {
                        df2_s50::k_df2_select_gather_s505<<<dim3((unsigned)n_draft, 2u), 256, 0, E.st[0]>>>(
                            D.mod.d_tk_v2, D.mod.d_tk_i2,
                            D.d_sel_pred_cb, D.d_sel_succ_cb, D.d_peer[0], D.d_sel_scr,
                            C.rank, C.vocab, n_draft, std::min(C.top_k, 16), (m1 > 0) ? 1 : 0);
                        df2_s50::k_df2_select_walk_s505<<<1, 256, 0, E.st[0]>>>(
                            D.mod.d_hp, D.d_sel_scr, D.d_peer[0],
                            C.rank, C.vocab, n_draft, std::min(C.top_k, 16));
                    } else {
                        df2_s50::k_df2_select_s50<<<1, 256, 0, E.st[0]>>>(
                            D.mod.d_hp, D.mod.d_tk_v2, D.mod.d_tk_i2,
                            D.d_sel_pred_cb, D.d_sel_succ_cb, D.d_peer[0],
                            C.rank, C.vocab, n_draft, std::min(C.top_k, 16), (m1 > 0) ? 1 : 0);
                    }
                    if (want_ddtree) {
                        const int n_hp = (C.rank > 0 && C.rank <= 512) ? (n_draft * C.rank) : 0;
                        gx_df2::k_df2_ddtree_top16_logp_v051<<<1, 256, 0, E.st[0]>>>(
                            D.mod.d_tk_v2, D.mod.d_tk_i2, D.mod.d_tk_lse,
                            D.d_peer[0], D.d_ddtree_ring, n_draft, (m1 > 0) ? 1 : 0,
                            (n_hp > 0) ? D.mod.d_hp : nullptr,
                            (n_hp > 0) ? D.d_peer[0]->c0_hp : nullptr,
                            n_hp);
                    }
                } else {
                    df2_s50::k_df2_pub_c0_s50<<<1, 256, 0, E.st[0]>>>(
                        (m0 > 0) ? D.mod.d_tk_v2 : nullptr, (m0 > 0) ? D.mod.d_tk_i2 : nullptr,
                        D.mod.d_hp, D.d_peer[0]->c0_tk_val, D.d_peer[0]->c0_tk_id, D.d_peer[0]->c0_hp,
                        n_draft * 16, n_draft * C.rank,
                        (want_ddtree && m0 > 0) ? D.mod.d_tk_lse : nullptr,
                        (want_ddtree && m0 > 0) ? D.d_peer[0]->c0_tk_lse : nullptr,
                        want_ddtree ? (n_draft * 2) : -1);
                }
                if (hipStreamEndCapture(E.st[0], &rg) == hipSuccess && rg) {
                    size_t nn = 0;
                    GXH(hipGraphGetNodes(rg, nullptr, &nn));
                    GXH(hipGraphInstantiate(&D.round_exec[n_draft][pref_idx], rg, nullptr, nullptr, 0));
                    if (E.od[0]) E.od[0]->note(D.round_exec[n_draft][pref_idx], nn);
                    GXH(hipGraphDestroy(rg));
                }
            }
        }
        if (D.round_exec[n_draft][pref_idx] && (m1 == 0 || D.peer_exec[n_draft][pref_idx])) {
            gx_prepare_graph(E, 0, D.round_exec[n_draft][pref_idx]);
            if (m1 > 0) gx_prepare_graph(E, 1, D.peer_exec[n_draft][pref_idx]);
            D.h_peer->flag_bq = 0u;
            D.h_peer->flag_tk = 0u;
            D.h_peer->err_c0 = 0u;
            D.h_peer->err_c1 = 0u;
            D.h_peer->flag_done = 0u;
            uint32_t ring_slot = 0u;
            uint32_t ring_seq  = 0u;
            if (use_gpu_sel) {
                const bool ud = g_dice_cfg.is_stochastic() && gx_dice::dice_drafter_enabled();
                D.h_peer->sel_ctrl.anchor = anchor;
                D.h_peer->sel_ctrl.pos_anchor = pos_anchor;
                D.h_peer->sel_ctrl.use_dice = ud ? 1 : 0;
                D.h_peer->sel_ctrl.dice_seed = g_dice_cfg.seed;
                D.h_peer->sel_ctrl.temp = g_dice_cfg.temp;
                D.h_peer->sel_ctrl.alpha = gx_dice::dice_alpha_cfg();
                D.h_peer->sel_ctrl.inv_sig = 1.0f / gx_dice::dice_sigma_cfg(g_dice_cfg.temp);
                D.h_peer->sel_ctrl.post_softcap = (C.eff_softcap_post && C.eff_softcap > 0.0f) ? C.eff_softcap : 0.0f;
                if (want_ddtree && D.h_ddtree_ring != nullptr) {
                    ring_seq = ++D.ddtree_ring_seq;
                    if (ring_seq == 0u) ring_seq = ++D.ddtree_ring_seq;
                    ring_slot = (ring_seq - 1u) & (uint32_t)(gx_df2::kDdTreeRingSlots - 1);
                    D.h_ddtree_ring->slots[ring_slot].flag_done = 0u;
                    D.h_ddtree_ring->ctrl_slot = ring_slot;
                    D.h_ddtree_ring->ctrl_seq  = ring_seq;
                }
            }
            *D.mod.h_s_pin = pos_anchor;
            std::atomic_thread_fence(std::memory_order_seq_cst);
            const bool c0_ready = (E.od[0] && E.od[0]->is_ready(D.round_exec[n_draft][pref_idx]));
            if (c0_ready) {
                // Steady-state: launch Card 0 FIRST (5 us OwnDispatch -> 5L backbone starts immediately),
                // then Card 1 OwnDispatch (5 us, hides completely behind Card 0's 650 us backbone)!
                GXH(hipSetDevice(E.c[0].dev));
                GXH(gx_launch_graph(E, 0, D.round_exec[n_draft][pref_idx]));
                if (m1 > 0) {
                    GXH(hipSetDevice(E.c[1].dev));
                    GXH(gx_launch_graph(E, 1, D.peer_exec[n_draft][pref_idx]));
                }
            } else {
                // First 1-2 warmup calls (OwnDispatch snap): Card 1 first so Card 0 snap never waits on unlaunched Card 1
                if (m1 > 0) {
                    GXH(hipSetDevice(E.c[1].dev));
                    GXH(gx_launch_graph(E, 1, D.peer_exec[n_draft][pref_idx]));
                }
                GXH(hipSetDevice(E.c[0].dev));
                GXH(gx_launch_graph(E, 0, D.round_exec[n_draft][pref_idx]));
            }
            if (use_gpu_sel && c0_ready && df2_s50::df2_spin_wait_on()) {
                const volatile uint32_t* fdone =
                    want_ddtree ? (const volatile uint32_t*)&D.h_ddtree_ring->slots[ring_slot].flag_done
                                : (const volatile uint32_t*)&D.h_peer->flag_done;
                const uint32_t want_val = want_ddtree ? ring_seq : 1u;
                bool spun_ok = false;
                const auto t_sp0 = std::chrono::steady_clock::now();
                for (uint32_t it = 0;; ++it) {
                    if (want_ddtree ? (*fdone == want_val) : (*fdone != 0u)) { spun_ok = true; break; }
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                    if ((it & 4095u) == 4095u) {
                        const double ms = std::chrono::duration<double, std::milli>(
                                              std::chrono::steady_clock::now() - t_sp0).count();
                        if (ms > 200.0) break;
                    }
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (!spun_ok) {
                    GXH(hipSetDevice(E.c[0].dev));
                    GXH(hipStreamSynchronize(E.st[0]));
                    if (m1 > 0) {
                        GXH(hipSetDevice(E.c[1].dev));
                        GXH(hipStreamSynchronize(E.st[1]));
                    }
                }
            } else {
                GXH(hipSetDevice(E.c[0].dev));
                GXH(hipStreamSynchronize(E.st[0]));
                if (m1 > 0) {
                    GXH(hipSetDevice(E.c[1].dev));
                    GXH(hipStreamSynchronize(E.st[1]));
                }
            }
            if (D.h_peer->err_c0 != 0u || D.h_peer->err_c1 != 0u) {
                std::printf("!! df2_draft_block: peer timeout c0=%u c1=%u pos=%d n_draft=%d\n",
                            D.h_peer->err_c0, D.h_peer->err_c1, pos_anchor, n_draft);
                return false;
            }
            if (use_gpu_sel) {
                for (int i = 0; i < n_draft; ++i) {
                    if (out_drafts) out_drafts[i] = D.h_peer->out_tok[i];
                    if (out_probs)  out_probs[i]  = D.h_peer->out_prob[i];
                }
                if (want_ddtree) {
                    const auto& sl = D.h_ddtree_ring->slots[ring_slot];
                    const size_t ntk = (size_t)n_draft * (size_t)gx_df2::kDdTreeTopK;
                    std::memcpy(out_cand16,  sl.cand_id,   ntk * sizeof(int32_t));
                    std::memcpy(out_unary16, sl.norm_logp, ntk * sizeof(float));
                    for (int i = 0; i < n_draft; ++i) out_lse[i] = 0.0;
                    if (out_hp_host && C.rank > 0 && C.rank <= 512) {
                        std::memcpy(out_hp_host, D.h_peer->c0_hp,
                                    (size_t)n_draft * (size_t)C.rank * sizeof(float));
                        if (out_has_hp) *out_has_hp = true;
                    } else if (out_has_hp) {
                        *out_has_hp = false;
                    }
                }
                return true;
            }
            peer_graph_used = true;
        }
    }

    if (!peer_graph_used) {
        GXH(hipSetDevice(E.c[0].dev));
        if (!(D.mod.d_emb0_map && D.mod.d_mask_rows_ref && D.mod.s50_q8_ready && df2_s50::df2_s50_on())) {
            GXH(hipMemcpyAsync(D.mod.d_h, D.h_emb0_pin, (size_t)C.H * sizeof(float),
                               hipMemcpyHostToDevice, E.st[0]));
            GXH(hipMemcpyAsync(D.mod.d_h + (size_t)C.H, D.d_mask_rows,
                               (size_t)n_draft * (size_t)C.H * sizeof(float),
                               hipMemcpyDeviceToDevice, E.st[0]));
        }
        D.mod.forward_block(pos_anchor, B, E.st[0], true);
        const size_t bq_bytes = (size_t)n_draft * (size_t)(tp2::kEmbd >> 5) * sizeof(df2_s50::HeadQ8Blk);
        if (use_s50_head) {
            df2_s50::k_df2_quant_head_q8_s50<<<dim3((unsigned)(tp2::kEmbd >> 5), (unsigned)n_draft), 32, 0, E.st[0]>>>(
                d_out1_c0, D.d_head_bq[0], tp2::kEmbd);
            if (m1 > 0) {
                GXH(hipMemcpyAsync(D.h_head_bq_pin, D.d_head_bq[0], bq_bytes,
                                   hipMemcpyDeviceToHost, E.st[0]));
                GXH(hipEventRecord(D.ev_out_ready, E.st[0]));
            }
            if (m0 > 0) {
                const int32_t* dv_loc0 = D.use_dvocab ? D.d_dv_local[0] : nullptr;
                const float df2_mult = df2_head_out_mult(E, C, 0);
                const float df2_cap  = C.eff_softcap_post ? 0.0f : C.eff_softcap;
                if (!gx::v04::w1::launch_v04_df2_head_wmma(
                        hty, E.c[0].P.head_rows, D.d_head_bq[0], dv_loc0,
                        E.c[0].bs.logits_loc, m0, tp2::kEmbd, n_draft, E.st[0],
                        df2_mult, df2_cap)) {
                    df2_s50::launch_head_kq_s50(hty, (const uint8_t*)E.c[0].P.head_rows, D.d_head_bq[0],
                                                dv_loc0, E.c[0].bs.logits_loc, m0, tp2::kEmbd, n_draft, E.st[0]);
                    if (df2_mult != 1.0f || df2_cap > 0.0f) {
                        gx_df2::k_df2_logit_transform<<<dim3((unsigned)((m0 + 255) >> 8), (unsigned)n_draft), 256, 0, E.st[0]>>>(
                            E.c[0].bs.logits_loc, m0, n_draft, df2_mult, df2_cap);
                    }
                }
                D.mod.extract_topk16(E.c[0].bs.logits_loc, n_draft, m0, base0_head, E.st[0],
                                     D.use_dvocab ? D.d_dv_global[0] : nullptr,
                                     want_ddtree ? D.mod.d_tk_lse : nullptr, dd_lse_cap);
                GXH(hipMemcpyAsync(D.h_tval_pin[0], D.mod.d_tk_v2, (size_t)n_draft * 16u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[0]));
                GXH(hipMemcpyAsync(D.h_tid_pin[0], D.mod.d_tk_i2, (size_t)n_draft * 16u * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[0]));
                if (want_ddtree) {
                    GXH(hipMemcpyAsync(D.h_lse_pin[0], D.mod.d_tk_lse, (size_t)n_draft * 2u * sizeof(float),
                                       hipMemcpyDeviceToHost, E.st[0]));
                }
            }
            GXH(hipMemcpyAsync(D.mod.h_hp_pin, D.mod.d_hp, (size_t)n_draft * (size_t)C.rank * sizeof(float),
                               hipMemcpyDeviceToHost, E.st[0]));
            if (m1 > 0) {
                GXH(hipEventSynchronize(D.ev_out_ready));
                GXH(hipSetDevice(E.c[1].dev));
                GXH(hipMemcpyAsync(D.d_head_bq[1], D.h_head_bq_pin, bq_bytes,
                                   hipMemcpyHostToDevice, E.st[1]));
                const int32_t* dv_loc1 = (D.use_dvocab && !D.d_dv_w_c1) ? D.d_dv_local[1] : nullptr;
                const float df2_mult = df2_head_out_mult(E, C, 1);
                const float df2_cap  = C.eff_softcap_post ? 0.0f : C.eff_softcap;
                if (!gx::v04::w1::launch_v04_df2_head_wmma(
                        E.c[1].P.head_type, W1_head, D.d_head_bq[1], dv_loc1,
                        E.c[1].bs.logits_loc, m1, tp2::kEmbd, n_draft, E.st[1],
                        df2_mult, df2_cap)) {
                    df2_s50::launch_head_kq_s50(E.c[1].P.head_type, W1_head,
                                                D.d_head_bq[1], dv_loc1,
                                                E.c[1].bs.logits_loc, m1, tp2::kEmbd, n_draft, E.st[1]);
                    if (df2_mult != 1.0f || df2_cap > 0.0f) {
                        gx_df2::k_df2_logit_transform<<<dim3((unsigned)((m1 + 255) >> 8), (unsigned)n_draft), 256, 0, E.st[1]>>>(
                            E.c[1].bs.logits_loc, m1, n_draft, df2_mult, df2_cap);
                    }
                }
                gx_df2::k_df2_topk16_s1<<<dim3((unsigned)gx_df2::kTopKBlk, (unsigned)n_draft), 256, 0, E.st[1]>>>(
                    E.c[1].bs.logits_loc, m1, base1_head,
                    D.use_dvocab ? D.d_dv_global[1] : nullptr, D.d_tk_v1_c1, D.d_tk_i1_c1,
                    want_ddtree ? D.d_tk_bm_c1 : nullptr,
                    want_ddtree ? D.d_tk_bs_c1 : nullptr,
                    dd_lse_cap);
                gx_df2::k_df2_topk16_s2<<<n_draft, 256, 0, E.st[1]>>>(
                    D.d_tk_v1_c1, D.d_tk_i1_c1, gx_df2::kTopKBlk * 16, D.d_tk_v2_c1, D.d_tk_i2_c1,
                    want_ddtree ? D.d_tk_bm_c1 : nullptr,
                    want_ddtree ? D.d_tk_bs_c1 : nullptr,
                    want_ddtree ? gx_df2::kTopKBlk : 0,
                    want_ddtree ? D.d_tk_lse_c1 : nullptr);
                GXH(hipMemcpyAsync(D.h_tval_pin[1], D.d_tk_v2_c1, (size_t)n_draft * 16u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[1]));
                GXH(hipMemcpyAsync(D.h_tid_pin[1], D.d_tk_i2_c1, (size_t)n_draft * 16u * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[1]));
                if (want_ddtree) {
                    GXH(hipMemcpyAsync(D.h_lse_pin[1], D.d_tk_lse_c1, (size_t)n_draft * 2u * sizeof(float),
                                       hipMemcpyDeviceToHost, E.st[1]));
                }
            }
        } else {
            if (m1 > 0) {
                GXH(hipMemcpyAsync(D.h_out_pin, d_out1_c0, (size_t)n_draft * (size_t)C.H * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[0]));
                GXH(hipEventRecord(D.ev_out_ready, E.st[0]));
            }
            if (m0 > 0) {
                const float df2_mult = df2_head_out_mult(E, C, 0);
                const float df2_cap  = C.eff_softcap_post ? 0.0f : C.eff_softcap;
                launch_df2_head(E.c[0].P, d_out1_c0, n_draft,
                                D.use_dvocab ? D.d_dv_local[0] : nullptr, m0,
                                E.c[0].bs.logits_loc, D.d_head_xq[0], D.d_head_xsc[0], E.st[0]);
                if (df2_mult != 1.0f || df2_cap > 0.0f) {
                    gx_df2::k_df2_logit_transform<<<dim3((unsigned)((m0 + 255) >> 8), (unsigned)n_draft), 256, 0, E.st[0]>>>(
                        E.c[0].bs.logits_loc, m0, n_draft, df2_mult, df2_cap);
                }
                D.mod.extract_topk16(E.c[0].bs.logits_loc, n_draft, m0, base0_head, E.st[0],
                                     D.use_dvocab ? D.d_dv_global[0] : nullptr,
                                     want_ddtree ? D.mod.d_tk_lse : nullptr, dd_lse_cap);
                GXH(hipMemcpyAsync(D.h_tval_pin[0], D.mod.d_tk_v2, (size_t)n_draft * 16u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[0]));
                GXH(hipMemcpyAsync(D.h_tid_pin[0], D.mod.d_tk_i2, (size_t)n_draft * 16u * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[0]));
                if (want_ddtree) {
                    GXH(hipMemcpyAsync(D.h_lse_pin[0], D.mod.d_tk_lse, (size_t)n_draft * 2u * sizeof(float),
                                       hipMemcpyDeviceToHost, E.st[0]));
                }
            }
            GXH(hipMemcpyAsync(D.mod.h_hp_pin, D.mod.d_hp, (size_t)n_draft * (size_t)C.rank * sizeof(float),
                               hipMemcpyDeviceToHost, E.st[0]));
            if (m1 > 0) {
                GXH(hipEventSynchronize(D.ev_out_ready));
                GXH(hipSetDevice(E.c[1].dev));
                GXH(hipMemcpyAsync(D.d_out_c1, D.h_out_pin, (size_t)n_draft * (size_t)C.H * sizeof(float),
                                   hipMemcpyHostToDevice, E.st[1]));
                tp2::Args P1_h = E.c[1].P;
                P1_h.head_rows = (void*)W1_head;
                const float df2_mult = df2_head_out_mult(E, C, 1);
                const float df2_cap  = C.eff_softcap_post ? 0.0f : C.eff_softcap;
                launch_df2_head(P1_h, D.d_out_c1, n_draft,
                                (D.use_dvocab && !D.d_dv_w_c1) ? D.d_dv_local[1] : nullptr, m1,
                                E.c[1].bs.logits_loc, D.d_head_xq[1], D.d_head_xsc[1], E.st[1]);
                if (df2_mult != 1.0f || df2_cap > 0.0f) {
                    gx_df2::k_df2_logit_transform<<<dim3((unsigned)((m1 + 255) >> 8), (unsigned)n_draft), 256, 0, E.st[1]>>>(
                        E.c[1].bs.logits_loc, m1, n_draft, df2_mult, df2_cap);
                }
                gx_df2::k_df2_topk16_s1<<<dim3((unsigned)gx_df2::kTopKBlk, (unsigned)n_draft), 256, 0, E.st[1]>>>(
                    E.c[1].bs.logits_loc, m1, base1_head,
                    D.use_dvocab ? D.d_dv_global[1] : nullptr, D.d_tk_v1_c1, D.d_tk_i1_c1,
                    want_ddtree ? D.d_tk_bm_c1 : nullptr,
                    want_ddtree ? D.d_tk_bs_c1 : nullptr,
                    dd_lse_cap);
                gx_df2::k_df2_topk16_s2<<<n_draft, 256, 0, E.st[1]>>>(
                    D.d_tk_v1_c1, D.d_tk_i1_c1, gx_df2::kTopKBlk * 16, D.d_tk_v2_c1, D.d_tk_i2_c1,
                    want_ddtree ? D.d_tk_bm_c1 : nullptr,
                    want_ddtree ? D.d_tk_bs_c1 : nullptr,
                    want_ddtree ? gx_df2::kTopKBlk : 0,
                    want_ddtree ? D.d_tk_lse_c1 : nullptr);
                GXH(hipMemcpyAsync(D.h_tval_pin[1], D.d_tk_v2_c1, (size_t)n_draft * 16u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[1]));
                GXH(hipMemcpyAsync(D.h_tid_pin[1], D.d_tk_i2_c1, (size_t)n_draft * 16u * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[1]));
                if (want_ddtree) {
                    GXH(hipMemcpyAsync(D.h_lse_pin[1], D.d_tk_lse_c1, (size_t)n_draft * 2u * sizeof(float),
                                       hipMemcpyDeviceToHost, E.st[1]));
                }
            }
        }
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipStreamSynchronize(E.st[0]));
        if (m1 > 0) { GXH(hipSetDevice(E.c[1].dev)); GXH(hipStreamSynchronize(E.st[1])); }
    }

    // 3. Merge Card 0 + Card 1 top-16 on host (32 -> 16) and run host pairwise path selector
    float c0_tval_loc[gx_df2::kMaxBlock * 16];
    int   c0_tid_loc[gx_df2::kMaxBlock * 16];
    float c1_tval_loc[gx_df2::kMaxBlock * 16];
    int   c1_tid_loc[gx_df2::kMaxBlock * 16];
    float c0_hp_loc[gx_df2::kMaxBlock * 512];
    float c0_lse_loc[gx_df2::kMaxBlock * 2];
    float c1_lse_loc[gx_df2::kMaxBlock * 2];
    const float* c0_tval = D.h_tval_pin[0];
    const int*   c0_tid  = D.h_tid_pin[0];
    const float* c0_hp   = D.mod.h_hp_pin;
    const float* c1_tval = D.h_tval_pin[1];
    const int*   c1_tid  = D.h_tid_pin[1];
    const float* c0_lse  = D.h_lse_pin[0];
    const float* c1_lse  = D.h_lse_pin[1];
    if (peer_graph_used) {
        const size_t ntk = (size_t)n_draft * 16u;
        std::memcpy(c0_tval_loc, D.h_peer->c0_tk_val, ntk * sizeof(float));
        std::memcpy(c0_tid_loc,  D.h_peer->c0_tk_id,  ntk * sizeof(int));
        std::memcpy(c0_hp_loc,   D.h_peer->c0_hp,     (size_t)n_draft * (size_t)C.rank * sizeof(float));
        c0_tval = c0_tval_loc; c0_tid = c0_tid_loc; c0_hp = c0_hp_loc;
        if (want_ddtree && m0 > 0) {
            std::memcpy(c0_lse_loc, D.h_peer->c0_tk_lse, (size_t)n_draft * 2u * sizeof(float));
            c0_lse = c0_lse_loc;
        }
        if (m1 > 0) {
            std::memcpy(c1_tval_loc, D.h_peer->tk_val, ntk * sizeof(float));
            std::memcpy(c1_tid_loc,  D.h_peer->tk_id,  ntk * sizeof(int));
            c1_tval = c1_tval_loc; c1_tid = c1_tid_loc;
            if (want_ddtree) {
                std::memcpy(c1_lse_loc, D.h_peer->tk_lse, (size_t)n_draft * 2u * sizeof(float));
                c1_lse = c1_lse_loc;
            }
        }
    }
    float unary16[gx_df2::kMaxBlock * 16];
    int32_t cand16[gx_df2::kMaxBlock * 16];
    for (int i = 0; i < n_draft; ++i) {
        struct Cand { float v; int32_t id; };
        Cand buf[32];
        int nc = 0;
        if (m0 > 0) {
            for (int k = 0; k < 16; ++k) {
                const int id = c0_tid[i * 16 + k];
                if (id >= 0) buf[nc++] = {c0_tval[i * 16 + k], (int32_t)id};
            }
        }
        if (m1 > 0) {
            for (int k = 0; k < 16; ++k) {
                const int id = c1_tid[i * 16 + k];
                if (id >= 0) buf[nc++] = {c1_tval[i * 16 + k], (int32_t)id};
            }
        }
        std::sort(buf, buf + nc, [](const Cand& a, const Cand& b) {
            if (a.v != b.v) return a.v > b.v;
            return a.id < b.id;
        });
        for (int k = 0; k < 16; ++k) {
            unary16[i * 16 + k] = (k < nc) ? buf[k].v : -1e30f;
            cand16[i * 16 + k] = (k < nc) ? buf[k].id : -1;
        }
    }

    if (want_ddtree) {
        std::memcpy(out_unary16, unary16, (size_t)n_draft * 16u * sizeof(float));
        std::memcpy(out_cand16, cand16, (size_t)n_draft * 16u * sizeof(int32_t));
        if (dd_lse_cap > 0.0f) {
            for (int k = 0; k < n_draft * 16; ++k) {
                if (out_cand16[k] >= 0) {
                    out_unary16[k] = dd_lse_cap * std::tanh(out_unary16[k] / dd_lse_cap);
                }
            }
        }
        if (out_hp_host) {
            std::memcpy(out_hp_host, c0_hp, (size_t)n_draft * (size_t)C.rank * sizeof(float));
            if (out_has_hp) *out_has_hp = true;
        }
        for (int i = 0; i < n_draft; ++i) {
            const double row_lse = gx::v045::merge_shard_lse_pair(
                (m0 > 0) ? (c0_lse + i * 2) : nullptr,
                (m1 > 0) ? (c1_lse + i * 2) : nullptr);
            out_lse[i] = row_lse;
            if (out_drafts) out_drafts[i] = cand16[i * 16];
            if (out_probs) {
                const double lq = (cand16[i * 16] >= 0 && std::isfinite(row_lse))
                                      ? std::min(0.0, (double)out_unary16[i * 16] - row_lse)
                                      : -1e30;
                out_probs[i] = (float)std::exp(lq);
            }
        }
        return true;
    }

    D.mod.run_selector_host(anchor, n_draft, pos_anchor, c0_hp, unary16, cand16,
                            g_dice_cfg, out_drafts, out_probs);
    return true;
}

// ============================================================================
// One-Time EVICT Hardware Cost Calibration for DFlash-2
// ============================================================================
static inline bool df2_profile_evict(Engine& E, DFlash2Ctx& D, int K, bool use_graph, bool lazy) {
    if (D.evict.ready && D.evict.max_K >= K && D.evict.use_graph == use_graph && D.evict.lazy == lazy)
        return true;
    const int maxT = std::min(K + 1, g_active_maxt);
    static const int64_t kProfToks[16] = {
        6511, 314, 9338, 369, 13, 561, 198, 220,
        6511, 314, 9338, 369, 13, 561, 198, 220};
    auto med3 = [](double a[3]) { std::sort(a, a + 3); return a[1]; };

    reset_state(E);
    D.mod.reset_context();
    for (int p = 0; p < 5; ++p) {
        if (use_graph) { if (!run_token_graph(E, kProfToks[p], p, nullptr)) return false; }
        else { if (!run_token(E, kProfToks[p], p, false, nullptr)) return false; }
        GXH(hipSetDevice(E.c[0].dev));
        D.mod.ingest_context(D.d_tap_t1, 1, p, E.st[0]);
    }
    GXH(hipSetDevice(E.c[0].dev));
    GXH(hipStreamSynchronize(E.st[0]));

    mtp::EvictCost C{};
    C.max_K = K;
    C.use_graph = use_graph;
    C.lazy = lazy;

    double s3[3] = {0.0, 0.0, 0.0};
    const int t1_reps = (E.c[0].P.cpu_moe.ring != nullptr || use_graph) ? 8 : 4;
    double s7[7] = {0.0};
    for (int rep = 0; rep < t1_reps; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (use_graph) { if (!run_token_graph(E, kProfToks[rep & 7], 5 + rep, nullptr)) return false; }
        else { if (!run_token(E, kProfToks[rep & 7], 5 + rep, false, nullptr)) return false; }
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if (rep > 0) s7[rep - 1] = ms;
    }
    const int t1_n = t1_reps - 1;
    std::sort(s7, s7 + t1_n);
    C.t1_ms = (t1_n == 7) ? ((s7[1] + s7[2] + s7[3] + s7[4] + s7[5]) * 0.2) : s7[t1_n / 2];

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    for (int T = 2; T <= maxT; ++T) {
        const int nrep = use_graph ? 7 : 4;
        const int rec0 = nrep - 3;
        for (int rep = 0; rep < nrep; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                                true, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                                E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            }
            if (!run_batch_fast(E, kProfToks, T, 10, use_graph, use_graph, lazy)) return false;
            if (!use_graph) {
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    mtp::k_mtp_row_argmax<<<T, 256, 0, E.st[r]>>>(E.c[r].bs.logits_loc, engine_head_rows_loc(E, r), D.d_vscan[r]);
                    GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)T * 2u * sizeof(float),
                                       hipMemcpyDeviceToHost, E.st[r]));
                }
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                }
            }
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0).count();
            if (rep >= rec0) s3[rep - rec0] = ms;
            if (E.hist.size() >= (size_t)T) E.hist.resize(E.hist.size() - (size_t)T);
        }
        C.verify_ms[T] = med3(s3);
    }
    for (int T = 3; T <= maxT; ++T)
        if (C.verify_ms[T] < C.verify_ms[T - 1]) C.verify_ms[T] = C.verify_ms[T - 1];

    const int rb_a = std::min(2, maxT);
    const int rbrep = use_graph ? 7 : 4;
    for (int rep = 0; rep < rbrep; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!run_rollback_fast(E, rb_a, use_graph)) return false;
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if (rep >= rbrep - 3) s3[rep - (rbrep - 3)] = ms;
    }
    C.rb_ms = med3(s3);

    int32_t d_tmp[gx_df2::kMaxBlock]; float p_tmp[gx_df2::kMaxBlock];
    float u16_tmp[gx_df2::kMaxBlock * 16]; int32_t c16_tmp[gx_df2::kMaxBlock * 16];
    double lse_tmp[gx_df2::kMaxBlock]; float hp_tmp[gx_df2::kMaxBlock * 512];
    const bool ev_ddtree = df2_should_use_ddtree(E);
    const int df2_cap = df2_extrap_enabled() ? (gx_df2::kMaxBlock - 1)
                                             : std::min(gx_df2::kMaxBlock - 1, D.mod.cfg.block_size - 1);
    const int d_n = std::min(K, df2_cap);
    const int drep = use_graph ? 9 : 4;
    for (int rep = 0; rep < drep; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!df2_draft_block(E, D, (int32_t)kProfToks[4], 5, d_n, d_tmp, p_tmp,
                             ev_ddtree ? u16_tmp : nullptr, ev_ddtree ? c16_tmp : nullptr,
                             ev_ddtree ? lse_tmp : nullptr, ev_ddtree ? hp_tmp : nullptr)) return false;
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0).count();
        if (rep >= drep - 3) s3[rep - (drep - 3)] = ms;
    }
    C.draft_ms = med3(s3);
    C.catch_ms = 0.15;
    C.ready = true;
    D.evict = C;
    reset_state(E);
    D.mod.reset_context();
    pool_reset_stats(E);

    std::printf("  dflash2 evict profile: t1=%.2f | draft(%d)=%.2f | rb=%.2f | ver[2..%d]=",
                C.t1_ms, d_n, C.draft_ms, C.rb_ms, maxT);
    for (int T = 2; T <= maxT; ++T) std::printf("%s%.2f", T == 2 ? "" : ",", C.verify_ms[T]);
    std::printf(" ms\n");
    return true;
}

// ============================================================================
// One-Time Pre-Warm of All DFlash-2 Drafter & Context-Ingest Graphs + OwnDispatch Tapes
// Eliminates lazy mid-decode hipGraphInstantiate/OwnDispatch snap spikes inside s.draft_ms.
// ============================================================================
static inline bool df2_prewarm_drafter_graphs(Engine& E, DFlash2Ctx& D, int max_df2, bool use_graph) {
    if (!use_graph || !D.ready || !df2_prewarm_enabled()) return true;
    const int cap_n = std::min(max_df2, std::min(15, gx_df2::kMaxBlock - 1));
    if (cap_n < 1) return true;
    const bool want_ddtree_pw = df2_should_use_ddtree(E);
    // Fast short-circuit (< 5 us) on subsequent --serve requests once all tapes are warmed:
    if (D.prewarmed_max_df2 >= cap_n && D.prewarmed_use_dvocab == D.use_dvocab &&
        D.round_exec_ddtree == want_ddtree_pw) return true;

    const bool has_pref1 = (!D.use_dvocab && D.prefix_rows > 0);
    const int p_hi = has_pref1 ? 1 : 0;
    const uint32_t hty = E.c[0].P.head_type;
    const bool use_s50_head = df2_s50::df2_s50_on() &&
                              (hty == gx::kT_Q6_K || hty == gx::kT_Q8_0 ||
                               hty == gx::kT_Q5_K || hty == gx::kT_Q4_K ||
                               ((hty == gx::kT_IQ4_XS || hty == gx::kT_NVFP4) &&
                                gx::v04::w1::v04_w1_enabled()));
    const bool use_peer_graph = use_s50_head && df2_s50::df2_peer_graph_on() && !D.use_dvocab &&
                                D.h_peer != nullptr && D.d_peer[0] != nullptr &&
                                D.mod.s50_q8_ready && D.mod.d_emb0_map != nullptr &&
                                D.mod.d_mask_rows_ref != nullptr && D.mod.d_s_map != nullptr &&
                                D.mod.cfg.rank <= 512;
    const bool od0_on = (E.od[0] && gx::own_dispatch_enabled());
    const bool ctx_graph_on = (D.mod.h_ctx_pos_pin != nullptr && D.mod.d_ctx_pos_map != nullptr &&
                               D.mod.d_ctx_pos != nullptr && df2_s50::df2_peer_graph_on());
    const int ctx_max = std::min(g_active_maxt, gx_df2::kMaxBlock);

    GXH(hipSetDevice(E.c[0].dev));
    if (!D.evict.ready) {
        const size_t fk_bytes = (size_t)D.mod.cfg.n_taps * (size_t)D.mod.cfg.H * sizeof(float);
        if (D.d_tap_t1) GXH(hipMemsetAsync(D.d_tap_t1, 0, fk_bytes, E.st[0]));
        if (D.d_tap_bt) GXH(hipMemsetAsync(D.d_tap_bt, 0, (size_t)tp2::kMaxT * fk_bytes, E.st[0]));
        GXH(hipStreamSynchronize(E.st[0]));
    }

    if (ctx_graph_on) {
        D.mod.reset_context();
        if (D.d_tap_t1) {
            for (int w = 0; w < 4; ++w) {
                if (D.mod.ctx_exec[0][1]) gx_prepare_graph(E, 0, D.mod.ctx_exec[0][1]);
                D.mod.ingest_context(D.d_tap_t1, 1, 0, E.st[0], true, E.od[0].get());
                GXH(hipStreamSynchronize(E.st[0]));
                if (D.mod.ctx_exec[0][1]) gx_prepare_graph(E, 0, D.mod.ctx_exec[0][1]);
                if (D.mod.ctx_exec[0][1] && (!od0_on || E.od[0]->is_ready(D.mod.ctx_exec[0][1]))) break;
            }
        }
        if (D.d_tap_bt) {
            hipStream_t cst = D.ctx_st ? D.ctx_st : E.st[0];
            gx::OwnDispatch* cod = D.ctx_st ? nullptr : E.od[0].get();
            for (int n = 1; n <= ctx_max; ++n) {
                const int max_w = (cod && od0_on) ? 4 : 1;
                for (int w = 0; w < max_w; ++w) {
                    if (cod && D.mod.ctx_exec[1][n]) gx_prepare_graph(E, 0, D.mod.ctx_exec[1][n]);
                    D.mod.ingest_context(D.d_tap_bt, n, 0, cst, true, cod);
                    GXH(hipStreamSynchronize(cst));
                    if (cod && D.mod.ctx_exec[1][n]) gx_prepare_graph(E, 0, D.mod.ctx_exec[1][n]);
                    if (D.mod.ctx_exec[1][n] && (!cod || !od0_on || cod->is_ready(D.mod.ctx_exec[1][n]))) break;
                }
            }
        }
    }

    int32_t d_tmp[gx_df2::kMaxBlock];
    float p_tmp[gx_df2::kMaxBlock];
    float u16_tmp[gx_df2::kMaxBlock * 16];
    int32_t c16_tmp[gx_df2::kMaxBlock * 16];
    double lse_tmp[gx_df2::kMaxBlock];
    float hp_tmp[gx_df2::kMaxBlock * 512];
    for (int p = p_hi; p >= 0; --p) {
        if (p == 1) {
            D.high_pos[0] = -1000000; D.high_pos[1] = -1000000; D.high_pos[2] = -1000000;
        } else {
            D.high_pos[0] = 1; D.high_pos[1] = 2; D.high_pos[2] = 3;
        }
        for (int n = 1; n <= cap_n; ++n) {
            if (use_peer_graph && D.round_exec[n][p] &&
                (!od0_on || E.od[0]->is_ready(D.round_exec[n][p])) &&
                (gx::ActiveSpec::kTP <= 1 || !E.od[1] || !D.peer_exec[n][p] || E.od[1]->is_ready(D.peer_exec[n][p]))) {
                continue;
            }
            const int max_w = (use_peer_graph && od0_on) ? 4 : 1;
            for (int w = 0; w < max_w; ++w) {
                if (!df2_draft_block(E, D, 13, 5, n, d_tmp, p_tmp,
                                     want_ddtree_pw ? u16_tmp : nullptr,
                                     want_ddtree_pw ? c16_tmp : nullptr,
                                     want_ddtree_pw ? lse_tmp : nullptr,
                                     want_ddtree_pw ? hp_tmp : nullptr)) return false;
                if (use_peer_graph && D.round_exec[n][p]) {
                    gx_prepare_graph(E, 0, D.round_exec[n][p]);
                    if (!od0_on || E.od[0]->is_ready(D.round_exec[n][p])) break;
                }
            }
        }
    }

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipStreamSynchronize(E.st[r]));
    }
    GXH(hipSetDevice(E.c[0].dev));
    if (D.ctx_st) GXH(hipStreamSynchronize(D.ctx_st));
    reset_state(E);
    D.mod.reset_context();
    D.high_pos[0] = -1000000; D.high_pos[1] = -1000000; D.high_pos[2] = -1000000;
    pool_reset_stats(E);
    D.prewarmed_max_df2 = cap_n;
    D.prewarmed_use_dvocab = D.use_dvocab;
    return true;
}

// ============================================================================
// Main Speculative Decode Loop with DFlash-2 + SAM + 5-Sample Median EVICT + 23-bit DICE
// ============================================================================
static inline bool df2_spec_decode(Engine& E, DFlash2Ctx& D, const std::vector<int64_t>& prompt,
                                   int ngen, int K, float min_p, std::vector<int32_t>* out,
                                   mtp::SpecStats* st) {
    (void)min_p;
    out->clear();
    if (prompt.empty() || ngen <= 0) return true;
    const int max_sam = std::min(K, g_active_maxt - 1);
    const int df2_cap = df2_extrap_enabled() ? (gx_df2::kMaxBlock - 1)
                                             : std::min(gx_df2::kMaxBlock - 1, D.mod.cfg.block_size - 1);
    const int max_df2 = std::min(max_sam, df2_cap);
    const int max_draft = max_sam;
    if (max_draft < 1 || max_df2 < 1) return false;

    const bool use_graph = (std::getenv("GX_SPEC_NOGRAPH") == nullptr);
    const bool lazy = (std::getenv("GX_SPEC_NOLAZY") == nullptr);
    gx::v045::TreeTierProfile dd_tp{};
    const int ddtree_min_pos = df2_resolve_ddtree_min_pos(E, &dd_tp);
    const bool ddtree_armed = (ddtree_min_pos >= 0);
    const bool kv_paged_active = (E.c[0].P.kv_page_slot != nullptr);
    bool ddtree_lazy_ready = (ddtree_min_pos == 0);
    const bool use_evict = df2_evict_enabled();
    const bool use_evict_med = use_evict && mtp::spec_evict_med_on();
    const bool use_sam = df2_sam_enabled();
    const bool use_chain = use_sam && df2_sam_chain_enabled();
    const char* e_conf_ov = std::getenv("GX_DF2_CONF");
    const float conf_thr = (e_conf_ov != nullptr && e_conf_ov[0] != '\0')
        ? (float)std::atof(e_conf_ov)
        : (gx::ActiveSpec::kUseS50Fast35BPath ? gx::ActiveSpec::kDefaultDf2ConfThresh : (pool_is_high_res() ? gx::ActiveSpec::kDefaultDf2ConfThresh : 0.52f));

    const bool pre_chunk_pf = (g_prefill_chunk >= 32 && (int)prompt.size() >= 2 &&
                               std::getenv("GX_SPEC_NO_CHUNK_PF") == nullptr);
    if (pre_chunk_pf && !prefill::pfch::pf_is_preallocated(g_prefill_chunk) &&
        !std::getenv("GX_PF_NO_PREALLOC")) {
        prefill::pfch::pf_prealloc(E, g_prefill_chunk, (int)prompt.size(), false);
    }
    if (!snap_ensure(E, !lazy)) return false;
    if (use_graph && !spec_prewarm_graphs(E, max_draft, lazy)) return false;
    if (use_evict) {
        if (!D.evict.ready) pool_borrow_idle(E);
        if (!df2_profile_evict(E, D, max_draft, use_graph, lazy)) return false;
        if (pre_chunk_pf) pool_ovf_release(E);
    }
    if (use_graph && !df2_prewarm_drafter_graphs(E, D, max_df2, use_graph)) return false;
    gx::v045::BilinearCodebook ddtree_cb{};
    gx::v045::DDTreeCfg dd_cfg{};
    if (ddtree_armed) {
        int budget_ov = g_v045_cfg.budget_explicit ? g_v045_cfg.budget : 0;
        if (!g_v045_cfg.budget_explicit && dd_tp.is_moe && (ddtree_min_pos > 0 || kv_paged_active)) {
            // v0.6.0-rc2 Addendum: cap long-context / NV-KV+ MoE default budget to 10 (single probe).
            budget_ov = 10;
        }
        D.ddtree_gov.configure(dd_tp, budget_ov);
        D.ddtree_gov.max_budget = std::min(
            D.ddtree_gov.max_budget, df2_nvkv_single_probe_cap(E, D.ddtree_gov.max_budget));
        if (ddtree_min_pos == 0 && use_graph &&
            !prewarm_dyntree_graphs(E, D.ddtree_gov.max_budget, lazy)) {
            return false;
        }

        ddtree_cb.vocab = D.mod.cfg.vocab;
        ddtree_cb.rank  = D.mod.cfg.rank;
        if (D.mod.sel_pred_host.ptr && D.mod.sel_succ_host.ptr &&
            D.mod.sel_pred_host.type == gx::kT_BF16 && D.mod.sel_succ_host.type == gx::kT_BF16) {
            ddtree_cb.pred_bf16 = (const uint16_t*)D.mod.sel_pred_host.ptr;
            ddtree_cb.succ_bf16 = (const uint16_t*)D.mod.sel_succ_host.ptr;
        } else if (D.h_sel_pred_pin && D.h_sel_succ_pin) {
            ddtree_cb.pred_bf16 = D.h_sel_pred_pin;
            ddtree_cb.succ_bf16 = D.h_sel_succ_pin;
        } else if (D.mod.sel_pred_host.ptr && D.mod.sel_succ_host.ptr) {
            ddtree_cb.pred_raw = (const uint8_t*)D.mod.sel_pred_host.ptr;
            ddtree_cb.succ_raw = (const uint8_t*)D.mod.sel_succ_host.ptr;
            ddtree_cb.pred_type = D.mod.sel_pred_host.type;
            ddtree_cb.succ_type = D.mod.sel_succ_host.type;
            ddtree_cb.pred_row_bytes = (size_t)gx::row_bytes(D.mod.sel_pred_host.type, D.mod.cfg.rank);
            ddtree_cb.succ_row_bytes = (size_t)gx::row_bytes(D.mod.sel_succ_host.type, D.mod.cfg.rank);
            ddtree_cb.dequant_fn = [](const uint8_t* rp, uint32_t ty, int R, float* dst, void*) {
                gx_df2::dequant_row_host(rp, ty, R, dst);
            };
        }
        dd_cfg.budget_B = D.ddtree_gov.max_budget;
        dd_cfg.max_spines = D.ddtree_gov.tier.max_spines;
        dd_cfg.lambda_sel = g_v045_cfg.lambda_sel;
        dd_cfg.enable_pmi = (g_v045_cfg.lambda_pmi > 0.0f ||
                             g_v045_cfg.lambda_tri_spine > 0.0f ||
                             g_v045_cfg.lambda_tri_fork > 0.0f);
        dd_cfg.pmi_cfg.lambda_pmi = g_v045_cfg.lambda_pmi;
        dd_cfg.pmi_cfg.lambda_tri_spine = g_v045_cfg.lambda_tri_spine;
        dd_cfg.pmi_cfg.lambda_tri_fork = g_v045_cfg.lambda_tri_fork;
        dd_cfg.enable_sam_graft = use_sam && df2_ddtree_sam_graft_enabled();
        dd_cfg.canonicalize = true;
    }

    mtp::SpecStats s;
    auto clk = std::chrono::steady_clock::now();
    auto lap = [&]() {
        const auto now = std::chrono::steady_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(now - clk).count();
        clk = now;
        return ms;
    };

    reset_state(E);
    D.mod.reset_context();
    D.ngram.reset();
    if (ddtree_armed) D.pmi.reset();
    const bool v04_sam_on = sam_burst_is_enabled();
    D.sam_ctrl.set_cli_flag(g_sam_burst_cli);
    D.sam_ctrl.reset();
    const int P = (int)prompt.size();
    if (v04_sam_on) {
        D.sam_v04.reserve((size_t)(P + ngen + 64));
        D.sam_v04.reset();
    }
    D.high_pos[0] = -1000000; D.high_pos[1] = -1000000; D.high_pos[2] = -1000000;
    for (int i = 0; i < P; ++i) {
        const int32_t pt = (int32_t)prompt[(size_t)i];
        D.ngram.push(pt);
        if (ddtree_armed) D.pmi.push(pt);
        if (v04_sam_on) D.sam_v04.extend(pt);
        df2_note_tok(D, pt, i);
    }
    if (use_sam && df2_prewarm_enabled()) {
        // Pre-index all P prompt tokens before timed decode so Window 1's first D.ngram.query()
        // does not execute 5*P splitmix64/hash inserts (~75 ms at 512K) inside s.draft_ms (0-ULP).
        D.ngram.index_before(P);
    }
    const int win = D.mod.cfg.win;
    const int fk = D.mod.cfg.n_taps * D.mod.cfg.H;

    int pos = 0;
    double t1_post_pf = 0.0;
    const bool use_chunk_pf = (g_prefill_chunk >= 32 && P >= 2 &&
                               std::getenv("GX_SPEC_NO_CHUNK_PF") == nullptr);
    if (use_chunk_pf) {
        if (!kv_fits_or_die(E, (size_t)P, "dflash2 chunked prefill")) return false;
        const int pf_n = P - 1;
        const int pf_start = std::max(0, pf_n - win);
        const int pf_cap = pf_n - pf_start;
        // Zero-VRAM temporary FP16 prefill tap in pinned+mapped host RAM (<= 52.4 MiB; never OOMs on IQ3_S!)
        __half* h_pf_tap16 = nullptr;
        __half* d_pf_tap16 = nullptr;
        GXH(hipSetDevice(E.c[0].dev));
        GXH(hipHostMalloc((void**)&h_pf_tap16, (size_t)pf_cap * (size_t)fk * sizeof(__half),
                          hipHostMallocPortable | hipHostMallocMapped));
        GXH(hipHostGetDevicePointer((void**)&d_pf_tap16, h_pf_tap16, 0));
        struct PfTapGuard {
            __half* hptr;
            ~PfTapGuard() {
                prefill::pfch::pf_df2_tap_clear();
                if (hptr) (void)hipHostFree(hptr);
            }
        } tap_guard{h_pf_tap16};
        prefill::pfch::pf_df2_tap_set(d_pf_tap16, pf_start, pf_cap, D.mod.cfg.n_taps,
                                      E.c[0].P.df2_tap_entry, E.c[0].P.df2_tap_block_input != 0);
        const int prc = prefill::pf_chunk_run(E, prompt.data(), pf_n, g_prefill_chunk, nullptr);
        prefill::pfch::pf_df2_tap_clear();
        if (prc != 0) {
            std::printf("!! df2_spec_decode: chunked prefill failed (rc=%d)\n", prc);
            return false;
        }
        // Ingest the captured last `pf_cap <= 2048` prompt tokens in 8-row batches, then free host staging!
        GXH(hipSetDevice(E.c[0].dev));
        for (int off = 0; off < pf_cap; off += gx_df2::kMaxBlock) {
            const int B = std::min(gx_df2::kMaxBlock, pf_cap - off);
            const int64_t nel = (int64_t)B * (int64_t)fk;
            k_df2_f16_to_f32<<<tp2::grd(nel, 256), 256, 0, E.st[0]>>>(
                d_pf_tap16 + (size_t)off * (size_t)fk, D.d_pf_batch_f32, nel);
            D.mod.ingest_context(D.d_pf_batch_f32, B, pf_start + off, E.st[0]);
        }
        GXH(hipStreamSynchronize(E.st[0]));
        GXH(hipHostFree(h_pf_tap16));
        tap_guard.hptr = nullptr;

        pool_after_prefill(E);
        const auto pf_t1_0 = std::chrono::steady_clock::now();
        if (use_graph) { if (!run_token_graph(E, prompt[(size_t)(P - 1)], P - 1, nullptr)) return false; }
        else { if (!run_token(E, prompt[(size_t)(P - 1)], P - 1, false, nullptr)) return false; }
        t1_post_pf = std::chrono::duration<double, std::milli>(
                         std::chrono::steady_clock::now() - pf_t1_0).count();
        GXH(hipSetDevice(E.c[0].dev));
        D.mod.ingest_context(D.d_tap_t1, 1, P - 1, E.st[0]);
        pos = P;
    } else {
        pool_borrow_idle(E);
        for (int p = 0; p < P; ++p) {
            if (use_graph) { if (!run_token_graph(E, prompt[(size_t)p], p, nullptr)) return false; }
            else { if (!run_token(E, prompt[(size_t)p], p, false, nullptr)) return false; }
            if (p >= P - win) {
                GXH(hipSetDevice(E.c[0].dev));
                D.mod.ingest_context(D.d_tap_t1, 1, p, E.st[0]);
            }
        }
        pos = P;
    }

    int32_t tok = (int32_t)pick_tok_eval(E, pos);
    s.prefill_ms = lap();

    // Local 5-sample sliding-median EVICT model (same jitter-immune design as Wave 6C.1)
    mtp::EvictCost ec_live = D.evict;
    const int ec_maxT = std::min(max_draft + 1, g_active_maxt);
    double t1_ring[5] = {0.0};
    double ver_ring[tp2::kMaxT + 1][5] = {{0.0}};
    double rb_ring[5] = {0.0};
    int t1_cnt = 0, ver_cnt[tp2::kMaxT + 1] = {0}, rb_cnt = 0;
    if (use_evict_med && ec_live.ready && use_chunk_pf && P >= tp2::kIdxWidth &&
        t1_post_pf > 0.4 * ec_live.t1_ms && t1_post_pf < 2.2 * ec_live.t1_ms) {
        const double old_t1 = ec_live.t1_ms;
        t1_ring[0] = t1_post_pf;
        t1_cnt = 1;
        ec_live.t1_ms = 0.5 * old_t1 + 0.5 * t1_post_pf;
        // §50.5 Wave 2c: When post-prefill MoE promotion warms t1_post_pf below cold startup,
        // rescale stale cold verify_ms[2..ec_maxT] proportionally so EVICT unlocks K=4..7!
        if (old_t1 > 0.5 && ec_live.t1_ms < old_t1) {
            const double scale = std::max(0.55, ec_live.t1_ms / old_t1);
            for (int T = 2; T <= ec_maxT; ++T) ec_live.verify_ms[T] *= scale;
        }
        for (int T = 2; T <= ec_maxT; ++T)
            if (ec_live.verify_ms[T] < ec_live.t1_ms * 1.05)
                ec_live.verify_ms[T] = ec_live.t1_ms * 1.05;
    }

    if (ddtree_armed && ec_live.ready) {
        D.ddtree_gov.tracker.seed(ec_live.t1_ms, ec_live.draft_ms, ec_live.rb_ms,
                                  ec_live.verify_ms, ec_maxT);
    }

    std::vector<int64_t> toks((size_t)tp2::burst_ex::kBurstMaxT);
    const int max_pos = E.c[0].P.kv_i8 ? E.c[0].P.kv_max : tp2::kMaxPos;
    const bool filt_dice = g_dice_cfg.is_filtered();
    const bool pure_dice = g_dice_cfg.is_stochastic() && !filt_dice;
    const bool env_trace = (std::getenv("GX_DF2_TRACE") != nullptr);
    const bool burst_layers_ok = [&]() {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
            for (int L = 0; L < g_nlayers; ++L) {
                const auto& lay = E.c[r].lay_h[(size_t)L];
                if (!tp2::burst_ex::burst_layer_supported(lay) &&
                    !tp2::burst_ex::burst_v04_wmma_layer_supported(lay, E.c[r].P, L)) {
                    return false;
                }
            }
        }
        return true;
    }();
    const bool burst_run_env = []() {
        const char* e = std::getenv("GX_BURST_RUN");
        return !(e && e[0] == '0');
    }();
    const bool burst_eligible = burst_run_env && burst_layers_ok && !E.c[0].P.gdn_i8 &&
                                !tp2::bt_seq_mode() &&
#if !GX_ACTIVE_IS_HY41
                                !tp2::s50_fast::s50_q8moe_on<gx::ActiveSpec>() &&
#endif
                                !pool_det_adapt_on();
    const bool burst_on = D.burst.ready && burst_is_enabled() && use_sam && burst_eligible;
    const bool v04_sam_burst_ready_cap = v04_sam_on && burst_eligible;
    const int  v04_bmax_cfg = tp2::burst_ex::burst_max_t_cfg();
    bool v04_lazy_alloc_tried = false;
    const int b_min_mlen = []() {
        const char* e = std::getenv("GX_BURST_MIN_MLEN");
        return (e && *e) ? std::atoi(e) : 8;
    }();
    const int b_start_t = [&]() {
        const char* e = std::getenv("GX_BURST_START_T");
        int v = (e && *e) ? std::atoi(e) : (2 * tp2::kMaxT);
        if (v < tp2::kMaxT + 1) v = tp2::kMaxT + 1;
        if (v > D.burst.maxt) v = D.burst.maxt;
        return v;
    }();
    const int b_need_streak = []() {
        const char* e = std::getenv("GX_BURST_STREAK");
        return (e && *e) ? std::atoi(e) : 2;
    }();
    int b_cur_T = b_start_t;
    int b_sam_streak = 0;
    int64_t b_wins = 0, b_drafted = 0, b_accepted = 0, b_max_a = 0;
    int64_t b_hsl_run = 0, b_hsl_tot = 0;
    double b_fwd_ms = 0.0, b_head_ms = 0.0, b_rb_ms = 0.0, b_peak_toks = 0.0;
    const bool step_lat_on = (std::getenv("GX_STEP_LAT") != nullptr &&
                              std::atoi(std::getenv("GX_STEP_LAT")) != 0);
    std::vector<double> win_lat_ms, tok_lat_ms;
    if (step_lat_on) {
        win_lat_ms.reserve(512);
        tok_lat_ms.reserve(512);
    }
    int win_idx = 0;
    pool_det_reset();
    struct DetDrainGuard {
        ~DetDrainGuard() { pool_det_drain(); }
    } det_drain_guard;
    int dec_fwd = 0;

    while ((int)out->size() < ngen) {
        const int32_t prev_tok_pmi = ddtree_armed ? D.pmi.last_token() : -1;
        out->push_back(tok);
        D.ngram.push(tok);
        if (ddtree_armed) D.pmi.push(tok);
        if (v04_sam_on) D.sam_v04.extend(tok);
        df2_note_tok(D, tok, pos);
        if ((int)out->size() >= ngen) break;
        if (pos + 2 >= max_pos) {
            std::printf("!! df2_spec_decode: hit KV cap at pos %d\n", pos);
            return false;
        }
        const bool ddtree_win_on = ddtree_armed && (pos >= ddtree_min_pos);
        if (ddtree_win_on && !ddtree_lazy_ready) {
            ddtree_lazy_ready = true;
            if (use_graph && !prewarm_dyntree_graphs(E, D.ddtree_gov.max_budget, lazy)) {
                return false;
            }
        }
        ++win_idx;
        ++s.win;
        const auto w_lat_t0 = step_lat_on ? std::chrono::steady_clock::now()
                                          : std::chrono::steady_clock::time_point{};
        const int need = ngen - (int)out->size();
        const int det_next_b = pool_det_next_boundary(dec_fwd);
        const int det_kcap = (det_next_b > dec_fwd) ? (det_next_b - dec_fwd - 1) : max_sam;
        const int K_sam = std::min(det_kcap, std::min(max_sam, std::min(need, max_pos - pos - 2)));
        const int K_df2 = std::min(det_kcap, std::min(max_df2, std::min(need, max_pos - pos - 2)));
        const int K_burst_cap = burst_on
            ? std::min(D.burst.maxt - 1, std::min(need, max_pos - pos - 2))
            : 0;
        const int K_burst_try = burst_on ? std::min(K_burst_cap, b_cur_T - 1) : 0;

        int32_t drafts[tp2::burst_ex::kBurstMaxT] = {0};
        float probs[tp2::kMaxT] = {0.0f};
        int D_run = 0;
        bool sam_used = false;
        bool use_burst_win = false;
        bool use_ddtree_win = false;
        gx::v045::DynTreeMeta dd_meta{};
        float dd_u16[gx_df2::kMaxBlock * 16];
        int32_t dd_c16[gx_df2::kMaxBlock * 16];
        double dd_lse[gx_df2::kMaxBlock];
        float dd_hp[gx_df2::kMaxBlock * 512];
        gx::v04::sam::SamAction v04_sam_act = gx::v04::sam::SamAction::kFallbackDFlash2;

        if (v04_sam_on && K_sam >= 1) {
            gx::v04::sam::SamDecision dec{};
            const int eff_bmax = v04_sam_burst_ready_cap
                ? (D.burst.ready ? D.burst.maxt : v04_bmax_cfg)
                : tp2::kMaxT;
            v04_sam_act = D.sam_ctrl.decide(D.sam_v04, tp2::kMaxT, eff_bmax,
                                            need, max_pos - pos - 2, dec);
            if (v04_sam_act == gx::v04::sam::SamAction::kWmmaPfBurst && v04_sam_burst_ready_cap) {
                if (!D.burst.ready && !v04_lazy_alloc_tried) {
                    v04_lazy_alloc_tried = true;
                    int devs[2] = {E.c[0].dev, (gx::ActiveSpec::kTP > 1) ? E.c[1].dev : E.c[0].dev};
                    (void)tp2::burst_ex::burst_alloc(D.burst, devs, v04_bmax_cfg, D.mod.cfg.n_taps);
                }
                if (D.burst.ready && dec.draft_len >= tp2::kMaxT) {
                    sam_used = true;
                    use_burst_win = true;
                    ++s.sam_wins;
                    D_run = std::min(dec.draft_len, std::min(D.burst.maxt - 1, std::min(need, max_pos - pos - 2)));
                    for (int i = 0; i < D_run; ++i) drafts[i] = dec.drafts[i];
                } else {
                    v04_sam_act = gx::v04::sam::SamAction::kStdSamWindow;
                }
            }
            if (v04_sam_act == gx::v04::sam::SamAction::kStdSamWindow && !use_burst_win) {
                const int d_std = std::min(dec.draft_len, K_sam);
                if (d_std >= 1) {
                    sam_used = true;
                    ++s.sam_wins;
                    D_run = d_std;
                    for (int i = 0; i < D_run; ++i) drafts[i] = dec.drafts[i];
                } else {
                    v04_sam_act = gx::v04::sam::SamAction::kFallbackDFlash2;
                }
            }
            if (!sam_used && ddtree_win_on && K_df2 >= 1) {
                bool dd_has_hp = false;
                if (!df2_draft_block(E, D, tok, pos, K_df2, drafts, probs,
                                     dd_u16, dd_c16, dd_lse, dd_hp, &dd_has_hp)) return false;
                int b_lim = std::min({D.ddtree_gov.max_budget, g_active_maxt, max_pos - pos});
                b_lim = std::min(b_lim, df2_nvkv_single_probe_cap(E, b_lim));
                if (b_lim >= 2) {
                    gx::v045::ColdAdmitSession admit_sess;
                    admit_sess.reset(&D.ddtree_gov, b_lim);
                    gx::v045::DDTreeInput dd_in{};
                    dd_in.anchor      = tok;
                    dd_in.prev_anchor = prev_tok_pmi;
                    dd_in.pos0        = pos;
                    dd_in.n_draft     = K_df2;
                    dd_in.top_k       = std::min(D.mod.cfg.top_k, 16);
                    dd_in.unary16     = dd_u16;
                    dd_in.cand16      = dd_c16;
                    dd_in.row_lse     = dd_lse;
                    dd_in.hp_host     = dd_has_hp ? dd_hp : nullptr;
                    dd_in.codebook    = (dd_has_hp && ddtree_cb.valid()) ? &ddtree_cb : nullptr;
                    dd_in.pmi         = &D.pmi;
                    dd_in.admit_fn    = &gx::v045::ColdAdmitSession::callback;
                    dd_in.admit_ctx   = &admit_sess;
                    dd_cfg.budget_B   = b_lim;
                    if (gx::v045::build_ddtree_host(dd_in, dd_cfg, dd_meta) && dd_meta.B >= 2) {
                        use_ddtree_win = true;
                        D_run = dd_meta.B - 1;
                    }
                }
                if (!use_ddtree_win && b_lim >= 2 && K_df2 >= 1 && drafts[0] >= 0) {
                    const int fb_cap = std::min(K_df2, b_lim - 1);
                    if (use_evict && conf_thr > 0.0f) {
                        int keep = 0;
                        const int cmode = df2_conf_mode();
                        double chain = 1.0;
                        for (int d = 0; d < fb_cap && drafts[d] >= 0; ++d) {
                            if (cmode == 0) {
                                chain *= (double)probs[d];
                                if (chain < (double)conf_thr) break;
                            } else {
                                if (probs[d] < conf_thr) break;
                            }
                            ++keep;
                        }
                        if (keep == 0 && dd_tp.kind == gx::v045::TreeTierKind::kPureVramDense) keep = 1;
                        D_run = keep;
                    } else {
                        int keep = 0;
                        while (keep < fb_cap && drafts[keep] >= 0) ++keep;
                        D_run = keep;
                    }
                }
            } else if (!sam_used && K_df2 >= 1) {
                if (!df2_draft_block(E, D, tok, pos, K_df2, drafts, probs)) return false;
                if (use_evict && conf_thr > 0.0f) {
                    int keep = 0;
                    const int cmode = df2_conf_mode();
                    double chain = 1.0;
                    for (int d = 0; d < K_df2; ++d) {
                        if (cmode == 0) {
                            chain *= (double)probs[d];
                            if (chain < (double)conf_thr) break;
                        } else {
                            if (probs[d] < conf_thr) break;
                        }
                        ++keep;
                    }
                    D_run = keep;
                } else {
                    D_run = K_df2;
                }
                if (use_chain && D_run >= 1 && D_run < K_sam && probs[D_run - 1] >= 0.45f) {
                    gx::v04::sam::SamDecision sdec{};
                    const auto sact = D.sam_ctrl.decide_after_prefix(
                        D.sam_v04, drafts, D_run, tp2::kMaxT, tp2::kMaxT,
                        K_sam - D_run, max_pos - pos - 2 - D_run, sdec);
                    if (sact == gx::v04::sam::SamAction::kStdSamWindow && sdec.draft_len >= 2) {
                        const int add = std::min(sdec.draft_len, K_sam - D_run);
                        for (int i = 0; i < add; ++i) drafts[D_run + i] = sdec.drafts[i];
                        D_run += add;
                    }
                }
            }
        } else if (K_sam >= 1) {
            int32_t sam_d[tp2::burst_ex::kBurstMaxT] = {0};
            int sam_n = 0;
            const int K_q = std::max(K_sam, K_burst_try);
            const int mlen = use_sam ? D.ngram.query(K_q, sam_d, &sam_n) : 0;
            const bool sam_strong = (mlen >= 6 && sam_n >= 3) || (mlen >= 5 && sam_n >= 4);
            const bool dd_take_sam_graft = ddtree_win_on && df2_ddtree_sam_graft_enabled() &&
                                           K_df2 >= 1 && sam_strong &&
                                           !(burst_on && mlen >= b_min_mlen &&
                                             ((b_sam_streak >= b_need_streak) || (mlen >= b_min_mlen + 12)) &&
                                             sam_n >= tp2::kMaxT && K_burst_try >= tp2::kMaxT) &&
                                           !(mlen >= 8 && sam_n >= 9);
            if (sam_strong && !dd_take_sam_graft) {
                sam_used = true;
                ++s.sam_wins;
                const bool burst_trig = (b_sam_streak >= b_need_streak) || (mlen >= b_min_mlen + 12);
                if (burst_on && mlen >= b_min_mlen && burst_trig &&
                    sam_n >= tp2::kMaxT && K_burst_try >= tp2::kMaxT) {
                    use_burst_win = true;
                    D_run = std::min(sam_n, K_burst_try);
                } else {
                    const int sam_n_std = std::min(sam_n, K_sam);
                    D_run = sam_n_std;
                    if (use_evict && ec_live.ready) {
                        const double p0 = (mlen >= 8) ? 0.97 : ((mlen >= 6) ? 0.92 : 0.85);
                        const double q_c = (mlen >= 8) ? 0.97 : ((mlen >= 6) ? 0.94 : 0.90);
                        double best_r = 1.0 / ec_live.t1_ms;
                        int best_d = 0;
                        double cprod = 1.0, etok = 1.0;
                        for (int d = 1; d <= sam_n_std; ++d) {
                            cprod *= (d == 1 ? p0 : q_c);
                            etok += cprod;
                            const double cost = ec_live.verify_ms[d + 1] + (1.0 - cprod) * ec_live.rb_ms;
                            const double r = etok / cost;
                            if (r > best_r) { best_r = r; best_d = d; }
                        }
                        D_run = best_d;
                    }
                }
                for (int i = 0; i < D_run; ++i) drafts[i] = sam_d[i];
            } else if (ddtree_win_on && K_df2 >= 1) {
                if (!dd_take_sam_graft) {
                    b_sam_streak = 0;
                    b_cur_T = b_start_t;
                }
                bool dd_has_hp = false;
                if (!df2_draft_block(E, D, tok, pos, K_df2, drafts, probs,
                                     dd_u16, dd_c16, dd_lse, dd_hp, &dd_has_hp)) return false;
                int b_lim = std::min({D.ddtree_gov.max_budget, g_active_maxt, max_pos - pos});
                b_lim = std::min(b_lim, df2_nvkv_single_probe_cap(E, b_lim));
                if (b_lim >= 2) {
                    gx::v045::ColdAdmitSession admit_sess;
                    admit_sess.reset(&D.ddtree_gov, b_lim);
                    gx::v045::DDTreeInput dd_in{};
                    dd_in.anchor      = tok;
                    dd_in.prev_anchor = prev_tok_pmi;
                    dd_in.pos0        = pos;
                    dd_in.n_draft     = K_df2;
                    dd_in.top_k       = std::min(D.mod.cfg.top_k, 16);
                    dd_in.unary16     = dd_u16;
                    dd_in.cand16      = dd_c16;
                    dd_in.row_lse     = dd_lse;
                    dd_in.hp_host     = dd_has_hp ? dd_hp : nullptr;
                    dd_in.codebook    = (dd_has_hp && ddtree_cb.valid()) ? &ddtree_cb : nullptr;
                    dd_in.pmi         = &D.pmi;
                    dd_in.sam_toks    = (dd_take_sam_graft && sam_n >= 3) ? sam_d : nullptr;
                    dd_in.sam_n       = dd_take_sam_graft ? sam_n : 0;
                    dd_in.sam_mlen    = dd_take_sam_graft ? mlen : 0;
                    dd_in.admit_fn    = &gx::v045::ColdAdmitSession::callback;
                    dd_in.admit_ctx   = &admit_sess;
                    dd_cfg.budget_B   = b_lim;
                    if (gx::v045::build_ddtree_host(dd_in, dd_cfg, dd_meta) && dd_meta.B >= 2) {
                        use_ddtree_win = true;
                        D_run = dd_meta.B - 1;
                    }
                }
                if (!use_ddtree_win && b_lim >= 2 && K_df2 >= 1 && drafts[0] >= 0) {
                    const int fb_cap = std::min(K_df2, b_lim - 1);
                    if (use_evict && conf_thr > 0.0f) {
                        int keep = 0;
                        const int cmode = df2_conf_mode();
                        double chain = 1.0;
                        for (int d = 0; d < fb_cap && drafts[d] >= 0; ++d) {
                            if (cmode == 0) {
                                chain *= (double)probs[d];
                                if (chain < (double)conf_thr) break;
                            } else {
                                if (probs[d] < conf_thr) break;
                            }
                            ++keep;
                        }
                        if (keep == 0 && dd_tp.kind == gx::v045::TreeTierKind::kPureVramDense) keep = 1;
                        D_run = keep;
                    } else if (use_evict && ec_live.ready) {
                        const double dm = ec_live.draft_ms;
                        double best_r = 1.0 / (dm + ec_live.t1_ms);
                        int best_d = 0;
                        double surv = 1.0, etok = 1.0;
                        for (int d = 1; d <= fb_cap && drafts[d - 1] >= 0; ++d) {
                            const double pd = (double)probs[d - 1];
                            if (pd < surv) surv = pd;
                            etok += surv;
                            const double cost = dm + ec_live.verify_ms[d + 1] + (1.0 - surv) * ec_live.rb_ms;
                            const double r = etok / cost;
                            if (r > best_r) { best_r = r; best_d = d; }
                        }
                        if (best_d == 0 && dd_tp.kind == gx::v045::TreeTierKind::kPureVramDense) best_d = 1;
                        D_run = best_d;
                    } else {
                        int keep = 0;
                        while (keep < fb_cap && drafts[keep] >= 0) ++keep;
                        D_run = keep;
                    }
                }
            } else if (K_df2 >= 1) {
                b_sam_streak = 0;
                b_cur_T = b_start_t;
                if (!df2_draft_block(E, D, tok, pos, K_df2, drafts, probs)) return false;
                if (use_evict && conf_thr > 0.0f) {
                    int keep = 0;
                    const int cmode = df2_conf_mode();
                    double chain = 1.0;
                    for (int d = 0; d < K_df2; ++d) {
                        if (cmode == 0) {
                            chain *= (double)probs[d];
                            if (chain < (double)conf_thr) break;
                        } else {
                            if (probs[d] < conf_thr) break;
                        }
                        ++keep;
                    }
                    D_run = keep;
                } else if (use_evict && ec_live.ready) {
                    const double dm = ec_live.draft_ms;
                    double best_r = 1.0 / (dm + ec_live.t1_ms);
                    int best_d = 0;
                    double surv = 1.0, etok = 1.0;
                    for (int d = 1; d <= K_df2; ++d) {
                        const double pd = (double)probs[d - 1];
                        if (pd < surv) surv = pd;
                        etok += surv;
                        const double cost = dm + ec_live.verify_ms[d + 1] + (1.0 - surv) * ec_live.rb_ms;
                        const double r = etok / cost;
                        if (r > best_r) { best_r = r; best_d = d; }
                    }
                    D_run = best_d;
                } else {
                    D_run = K_df2;
                }
                if (use_chain && D_run >= 1 && D_run < K_sam && probs[D_run - 1] >= 0.45f) {
                    int32_t chain_d[tp2::kMaxT] = {0};
                    int chain_n = 0;
                    const int cmlen = D.ngram.query_with_extra(drafts, D_run, K_sam - D_run, chain_d, &chain_n);
                    if (cmlen >= 6 && chain_n >= 2) {
                        const int add = (cmlen >= 8) ? chain_n : ((cmlen >= 7) ? std::min(chain_n, 6) : std::min(chain_n, 3));
                        for (int i = 0; i < add; ++i) drafts[D_run + i] = chain_d[i];
                        D_run += add;
                    }
                }
            }
        }
#if defined(__linux__)
        if (!use_ddtree_win && D_run > 0 && gx::nvmemoe::nvme_dyn_spec_active()) {
            D_run = gx::nvmemoe::nvme_dyn_spec_cap_k(
                D_run, K_df2, sam_used ? nullptr : probs, sam_used ? 0 : K_df2, ec_live.draft_ms);
            if (D_run < tp2::kMaxT) use_burst_win = false;
        }
#endif
        const double w_draft = lap();
        s.draft_ms += w_draft;
        s.drafted += D_run;

        int a = 1;
        int32_t tok_new = 0;
        if (D_run == 0) {
            ++s.t1_wins;
            if (!sam_used && df2_s50::df2_spin_wait_on()) {
                // Keep streams cleanly synced after fast spin-wait return before falling back to T=1.
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                }
            }
            if (use_graph) { if (!run_token_graph(E, tok, pos, nullptr)) return false; }
            else { if (!run_token(E, tok, pos, false, nullptr)) return false; }
            pool_note_committed(E, 1, nullptr);
            tok_new = (int32_t)pick_tok_eval(E, pos + 1);
            const double w_t1 = lap();
            s.verify_ms += w_t1;
            if (ddtree_armed) D.ddtree_gov.tracker.observe_t1(w_t1);
            if (use_evict_med && ec_live.ready && w_t1 > 0.5) {
                t1_ring[t1_cnt % 5] = w_t1;
                ++t1_cnt;
                if (t1_cnt >= 3) ec_live.t1_ms = mtp::evict_med5(t1_ring, t1_cnt);
            }
            GXH(hipSetDevice(E.c[0].dev));
            D.mod.ingest_context(D.d_tap_t1, 1, pos, E.st[0], use_graph, E.od[0].get());
            s.catch_ms += lap();
            if (v04_sam_on) {
                D.sam_ctrl.on_window_result(v04_sam_act, 0, 0, v04_bmax_cfg);
            }
        } else if (use_ddtree_win) {
            // v0.4.5 Single-Graph Dynamic TreeWY Verify + Draft-Free 23-bit DICE Walk + 1-Launch Commit
            const int B = dd_meta.B;
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                                true, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                                E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            }
            const double w_snap = lap();
            s.snap_ms += w_snap;

            const bool fast_greedy_graph = use_graph && !filt_dice && !pure_dice;
            if (!run_dyntree_fast(E, dd_meta, use_graph, fast_greedy_graph, lazy)) return false;
            if (!fast_greedy_graph) {
                if (filt_dice) ensure_topk_batch_pin();
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    const int rloc = engine_head_rows_loc(E, r);
                    const int roff = engine_head_row_off(E, r);
                    if (filt_dice) {
                        k_head_topk<<<B, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc,
                            g_topk_pin_b_dev + (size_t)r * (size_t)kPinMaxT, 1.0f / g_dice_cfg.temp);
                    } else if (pure_dice) {
                        gx_dice::k_row_gumbel_argmax_pos<<<B, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc, roff,
                            g_dice_cfg.seed, E.c[r].bs.pos, 1.0f / g_dice_cfg.temp, D.d_vscan[r]);
                        GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)B * 2u * sizeof(float),
                                           hipMemcpyDeviceToHost, E.st[r]));
                    } else {
                        mtp::k_mtp_row_argmax<<<B, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc, D.d_vscan[r]);
                        GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)B * 2u * sizeof(float),
                                           hipMemcpyDeviceToHost, E.st[r]));
                    }
                }
                int* ep = g_err_pin();
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                    GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
                }
                if (ep[0] != 0 || (gx::ActiveSpec::kTP > 1 && ep[1] != 0) || kv_pager_has_io_error()) {
                    std::printf("!! df2_spec_decode[ddtree]: peer/pager error pos=%d B=%d err=%d/%d io_err=%d\n",
                                pos, B, ep[0], ep[1], (int)kv_pager_has_io_error());
                    return false;
                }
            }

            int32_t vg[gx::v045::kMaxTreeNodes] = {0};
            if (filt_dice) {
                float vbuf[2 * kHeadTopkOut];
                int ibuf[2 * kHeadTopkOut];
                for (int u = 0; u < B; ++u) {
                    const TkPin* a0 = g_topk_pin_b + u;
                    const TkPin* b0 = (gx::ActiveSpec::kTP > 1) ? (g_topk_pin_b + kPinMaxT + u) : a0;
                    const double mx = (gx::ActiveSpec::kTP > 1)
                                          ? (double)(a0->mx > b0->mx ? a0->mx : b0->mx)
                                          : (double)a0->mx;
                    const double sum = (gx::ActiveSpec::kTP > 1)
                                           ? ((double)a0->sum * std::exp((double)a0->mx - mx) +
                                              (double)b0->sum * std::exp((double)b0->mx - mx))
                                           : (double)a0->sum;
                    int nc = 0;
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        const TkPin* p = (r == 0) ? a0 : b0;
                        const int roff = engine_head_row_off(E, r);
                        const int lim = std::max(0, std::min(p->n, kHeadTopkOut));
                        for (int i = 0; i < lim; ++i) {
                            if (p->idx[i] < 0) break;
                            vbuf[nc] = p->val[i];
                            ibuf[nc] = roff + p->idx[i];
                            ++nc;
                        }
                    }
                    vg[u] = (int32_t)gx_dice::dice_select_topk(
                        vbuf, ibuf, nc, mx, sum, g_dice_cfg, dd_meta.pos0 + 1 + (int)dd_meta.depth[u]);
                }
            } else {
                const float* vf0 = fast_greedy_graph ? g_bvfold_pin[0] : D.h_vfold[0];
                const float* vf1 = fast_greedy_graph ? g_bvfold_pin[1] : D.h_vfold[1];
                const int off0 = engine_head_row_off(E, 0);
                const int off1 = (gx::ActiveSpec::kTP > 1) ? engine_head_row_off(E, 1) : 0;
                for (int u = 0; u < B; ++u) {
                    const int i0 = (int)vf0[u * 2 + 1];
                    if constexpr (gx::ActiveSpec::kTP > 1) {
                        const float v0 = vf0[u * 2 + 0];
                        const float v1 = vf1[u * 2 + 0];
                        const int i1 = (int)vf1[u * 2 + 1];
                        vg[u] = (int32_t)((v1 > v0) ? (off1 + i1) : (off0 + i0));
                    } else {
                        vg[u] = (int32_t)(off0 + i0);
                    }
                }
            }

            gx::v045::PathDesc32 path{};
            tok_new = gx::v045::verify_dyntree_walk(dd_meta, vg, path);
            a = path.a;
            pool_note_committed_path32(E, path.idx, a, B);

            const double w_ver = lap();
            s.verify_ms += w_ver;
            D.ddtree_gov.tracker.observe_draft(w_draft);
            D.ddtree_gov.tracker.observe_verify(B, w_snap + w_ver);

            for (int i = 1; i < a; ++i) {
                const int32_t acc_t = dd_meta.tok[(int)path.idx[i]];
                out->push_back(acc_t);
                D.ngram.push(acc_t);
                D.pmi.push(acc_t);
                if (v04_sam_on) D.sam_v04.extend(acc_t);
                df2_note_tok(D, acc_t, pos + i);
            }
            if (v04_sam_on) {
                D.sam_ctrl.on_window_result(v04_sam_act, D_run, a - 1, v04_bmax_cfg);
            }

            const bool ovl_ctx = (D.ctx_st != nullptr);
            if (ovl_ctx) {
                v045_dyntree_pin_ensure(E);
                *g_v045_path_pin = path;
                std::atomic_thread_fence(std::memory_order_seq_cst);
                GXH(hipSetDevice(E.c[0].dev));
                gx::v045::launch_df2_tap_compact_v045(
                    D.d_tap_bt, D.d_pf_batch_f32, g_v045_path_dev[0], a, fk, D.ctx_st);
                D.mod.ingest_context(D.d_pf_batch_f32, a, pos, D.ctx_st, false, nullptr);
            }
            if (!run_rollback_dyntree_fast(E, path, use_graph)) {
                std::printf("!! df2_spec_decode[ddtree]: commit rollback failed (a=%d)\n", a);
                return false;
            }
            E.hist.resize((size_t)pos);
            for (int i = 0; i < a; ++i) E.hist.push_back((int64_t)dd_meta.tok[(int)path.idx[i]]);
            set_pos(E, pos + a);
            const double w_rb = lap();
            s.rollback_ms += w_rb;
            D.ddtree_gov.tracker.observe_commit(w_rb);

            GXH(hipSetDevice(E.c[0].dev));
            if (ovl_ctx) {
                GXH(hipStreamSynchronize(D.ctx_st));
            } else {
                gx::v045::launch_df2_tap_compact_v045(
                    D.d_tap_bt, D.d_pf_batch_f32, g_v045_path_vram[0], a, fk, E.st[0]);
                D.mod.ingest_context(D.d_pf_batch_f32, a, pos, E.st[0], false, nullptr);
            }
            s.catch_ms += lap();
            if (env_trace && win_idx <= 5) {
                std::printf("[df2-ddtree] win %d pos %d B=%d md=%d sp=%d a=%d dms=%.2f vms=%.2f rb=%.2f\n",
                            win_idx, pos, B, dd_meta.max_depth, dd_meta.n_spines, a, w_draft, w_ver, w_rb);
            }
        } else if (use_burst_win && D_run >= tp2::kMaxT) {
            // Stage 4 (v0.2.0): Lossless 0-ULP Exact Burst Verify (`T = D_run + 1 > kMaxT`)
            // + Early-Exit Sliced `lm_head` + Single-Launch All-Layer Rollback Commit!
            const int T = D_run + 1;
            toks[0] = tok;
            for (int i = 0; i < D_run; ++i) toks[(size_t)(i + 1)] = drafts[i];
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                                true, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                                E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            }
            const double w_snap = lap();
            s.snap_ms += w_snap;

            const auto bf0 = std::chrono::steady_clock::now();
            if (!burst_forward_exact(E, D.burst, toks.data(), T, pos, lazy)) return false;
            const auto bf1 = std::chrono::steady_clock::now();

            int vg[tp2::burst_ex::kBurstMaxT + 1] = {0};
            int j = D_run;
            if (filt_dice) ensure_topk_batch_pin();
            const int tot_hsl = (T + tp2::kMaxT - 1) / tp2::kMaxT;
            int run_hsl = 0;
            for (int s0 = 0; s0 < T; s0 += tp2::kMaxT) {
                const int cT = std::min(tp2::kMaxT, T - s0);
                ++run_hsl;
                burst_head_slice(E, D.burst, s0, cT);
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    const int rloc = engine_head_rows_loc(E, r);
                    const int roff = engine_head_row_off(E, r);
                    if (filt_dice) {
                        k_head_topk<<<cT, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc,
                            g_topk_pin_b_dev + (size_t)r * (size_t)kPinMaxT, 1.0f / g_dice_cfg.temp);
                    } else if (pure_dice) {
                        gx_dice::k_row_gumbel_argmax<<<cT, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc, roff,
                            g_dice_cfg.seed, pos + 1 + s0, 1.0f / g_dice_cfg.temp, D.d_vscan[r]);
                        GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)cT * 2u * sizeof(float),
                                           hipMemcpyDeviceToHost, E.st[r]));
                    } else {
                        mtp::k_mtp_row_argmax<<<cT, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc, D.d_vscan[r]);
                        GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)cT * 2u * sizeof(float),
                                           hipMemcpyDeviceToHost, E.st[r]));
                    }
                }
                int* ep = g_err_pin();
                ep[0] = ep[1] = 0;
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                    GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
                }
                if (ep[0] != 0 || (gx::ActiveSpec::kTP > 1 && ep[1] != 0) || kv_pager_has_io_error()) {
                    std::printf("!! df2_spec_decode[burst]: peer/pager error pos=%d T=%d err=%d/%d io_err=%d\n",
                                pos, T, ep[0], ep[1], (int)kv_pager_has_io_error());
                    return false;
                }
                if (filt_dice) {
                    float vbuf[2 * kHeadTopkOut];
                    int ibuf[2 * kHeadTopkOut];
                    for (int lt = 0; lt < cT; ++lt) {
                        const TkPin* a0 = g_topk_pin_b + lt;
                        const TkPin* b0 = (gx::ActiveSpec::kTP > 1) ? (g_topk_pin_b + kPinMaxT + lt) : a0;
                        const double mx = (gx::ActiveSpec::kTP > 1)
                                              ? (double)(a0->mx > b0->mx ? a0->mx : b0->mx)
                                              : (double)a0->mx;
                        const double sum = (gx::ActiveSpec::kTP > 1)
                                               ? ((double)a0->sum * std::exp((double)a0->mx - mx) +
                                                  (double)b0->sum * std::exp((double)b0->mx - mx))
                                               : (double)a0->sum;
                        int nc = 0;
                        for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                            const TkPin* p = (r == 0) ? a0 : b0;
                            const int roff = engine_head_row_off(E, r);
                            const int lim = std::max(0, std::min(p->n, kHeadTopkOut));
                            for (int i = 0; i < lim; ++i) {
                                if (p->idx[i] < 0) break;
                                vbuf[nc] = p->val[i];
                                ibuf[nc] = roff + p->idx[i];
                                ++nc;
                            }
                        }
                        vg[s0 + lt] = gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, g_dice_cfg, pos + 1 + s0 + lt);
                    }
                } else {
                    const float* vf0 = D.h_vfold[0];
                    const float* vf1 = D.h_vfold[1];
                    const int off0 = engine_head_row_off(E, 0);
                    const int off1 = (gx::ActiveSpec::kTP > 1) ? engine_head_row_off(E, 1) : 0;
                    for (int lt = 0; lt < cT; ++lt) {
                        const int i0 = (int)vf0[lt * 2 + 1];
                        if constexpr (gx::ActiveSpec::kTP > 1) {
                            const float v0 = vf0[lt * 2 + 0];
                            const float v1 = vf1[lt * 2 + 0];
                            const int i1 = (int)vf1[lt * 2 + 1];
                            vg[s0 + lt] = (v1 > v0) ? (off1 + i1) : (off0 + i0);
                        } else {
                            vg[s0 + lt] = off0 + i0;
                        }
                    }
                }
                bool stopped = false;
                for (int lt = 0; lt < cT; ++lt) {
                    const int gt = s0 + lt;
                    if (gt < D_run && vg[gt] != (int)drafts[gt]) {
                        j = gt;
                        stopped = true;
                        break;
                    }
                }
                if (stopped) break;
            }
            const auto bf2 = std::chrono::steady_clock::now();

            a = j + 1;
            tok_new = (int32_t)vg[j];
            const double w_ver = lap();
            s.verify_ms += w_ver;

            for (int i = 1; i < a; ++i) {
                const int32_t acc_t = (int32_t)toks[(size_t)i];
                out->push_back(acc_t);
                D.ngram.push(acc_t);
                if (ddtree_armed) D.pmi.push(acc_t);
                if (v04_sam_on) D.sam_v04.extend(acc_t);
                df2_note_tok(D, acc_t, pos + i);
            }
            if (v04_sam_on) {
                D.sam_ctrl.on_window_result(gx::v04::sam::SamAction::kWmmaPfBurst,
                                            D_run, a - 1, D.burst.maxt);
            }

            const bool ovl_ctx = (D.ctx_st != nullptr);
            if (ovl_ctx && D.burst.c[0].df2_tap != nullptr) {
                GXH(hipSetDevice(E.c[0].dev));
                // Eager (use_graph=false): `df2_tap + off*fk` varies across slices (never reuse D.d_tap_bt graph!)
                for (int off = 0; off < a; off += gx_df2::kMaxBlock) {
                    const int nb = std::min(gx_df2::kMaxBlock, a - off);
                    D.mod.ingest_context(D.burst.c[0].df2_tap + (size_t)off * (size_t)fk,
                                         nb, pos + off, D.ctx_st, false, nullptr);
                }
            }
            if (!burst_rollback_exact(E, D.burst, a)) {
                std::printf("!! df2_spec_decode[burst]: rollback failed (a=%d)\n", a);
                return false;
            }
            E.hist.resize((size_t)(pos + a));
            set_pos(E, pos + a);
            const double w_rb = lap();
            s.rollback_ms += w_rb;

            GXH(hipSetDevice(E.c[0].dev));
            if (ovl_ctx) {
                GXH(hipStreamSynchronize(D.ctx_st));
            } else if (D.burst.c[0].df2_tap != nullptr) {
                for (int off = 0; off < a; off += gx_df2::kMaxBlock) {
                    const int nb = std::min(gx_df2::kMaxBlock, a - off);
                    D.mod.ingest_context(D.burst.c[0].df2_tap + (size_t)off * (size_t)fk,
                                         nb, pos + off, E.st[0], false, nullptr);
                }
            }
            const double w_cat = lap();
            s.catch_ms += w_cat;

            const double fm_cpu = std::chrono::duration<double, std::milli>(bf1 - bf0).count();
            const double hm_tot = std::chrono::duration<double, std::milli>(bf2 - bf1).count();
            const double w_tot = w_snap + w_ver + w_rb + w_cat;
            ++b_wins;
            b_drafted += D_run;
            b_accepted += a;
            if (a > b_max_a) b_max_a = a;
            b_hsl_run += run_hsl;
            b_hsl_tot += tot_hsl;
            b_fwd_ms += fm_cpu;
            b_head_ms += hm_tot;
            b_rb_ms += w_rb;
            if (w_tot > 0.0) {
                const double w_toks = (double)a * 1000.0 / w_tot;
                if (w_toks > b_peak_toks) b_peak_toks = w_toks;
            }
            // Adaptive geometric ramp on high accept, instant cool-down on miss (GUARDRAILS §3.9)
            if (a >= (T * 3) / 4) {
                ++b_sam_streak;
                int next_T = (b_cur_T < 32) ? 32 : (b_cur_T * 2);
                if (next_T > D.burst.maxt) next_T = D.burst.maxt;
                b_cur_T = next_T;
            } else if (a < T / 2) {
                b_sam_streak = 0;
                b_cur_T = b_start_t;
            }
        } else {
            const int T = D_run + 1;
            toks[0] = tok;
            for (int i = 0; i < D_run; ++i) toks[(size_t)(i + 1)] = drafts[i];
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                batch_snap_copy(g_snap[r], E.c[r].ssm_base, E.c[r].conv_base, E.c[r].P.ple_hist,
                                true, E.st[r], E.c[r].P.idx_tail, E.c[r].P.idx_dead,
                                E.c[r].ssm_q8_base, E.c[r].ssm_sc_base);
            }
            const double w_snap = lap();
            s.snap_ms += w_snap;

            const bool fast_greedy_graph = use_graph && !filt_dice && !pure_dice;
            if (!run_batch_fast(E, toks.data(), T, pos, use_graph, fast_greedy_graph, lazy)) return false;
            if (!fast_greedy_graph) {
                if (filt_dice) ensure_topk_batch_pin();
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    const int rloc = engine_head_rows_loc(E, r);
                    const int roff = engine_head_row_off(E, r);
                    if (filt_dice) {
                        k_head_topk<<<T, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc,
                            g_topk_pin_b_dev + (size_t)r * (size_t)kPinMaxT, 1.0f / g_dice_cfg.temp);
                    } else if (pure_dice) {
                        gx_dice::k_row_gumbel_argmax<<<T, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc, roff,
                            g_dice_cfg.seed, pos + 1, 1.0f / g_dice_cfg.temp, D.d_vscan[r]);
                        GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)T * 2u * sizeof(float),
                                           hipMemcpyDeviceToHost, E.st[r]));
                    } else {
                        mtp::k_mtp_row_argmax<<<T, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, rloc, D.d_vscan[r]);
                        GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)T * 2u * sizeof(float),
                                           hipMemcpyDeviceToHost, E.st[r]));
                    }
                }
                int* ep = g_err_pin();
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    GXH(hipSetDevice(E.c[r].dev));
                    GXH(hipStreamSynchronize(E.st[r]));
                    GXH(hipMemcpy(ep + r, E.c[r].P.errflag, 4, hipMemcpyDeviceToHost));
                }
                if (ep[0] != 0 || (gx::ActiveSpec::kTP > 1 && ep[1] != 0) || kv_pager_has_io_error()) {
                    std::printf("!! df2_spec_decode: peer/pager error pos=%d T=%d err=%d/%d io_err=%d\n",
                                pos, T, ep[0], ep[1], (int)kv_pager_has_io_error());
                    return false;
                }
                set_pos(E, pos + T);
            }

            int vg[tp2::kMaxT + 1] = {0};
            if (filt_dice) {
                float vbuf[2 * kHeadTopkOut];
                int ibuf[2 * kHeadTopkOut];
                for (int t = 0; t < T; ++t) {
                    const TkPin* a0 = g_topk_pin_b + t;
                    const TkPin* b0 = (gx::ActiveSpec::kTP > 1) ? (g_topk_pin_b + kPinMaxT + t) : a0;
                    const double mx = (gx::ActiveSpec::kTP > 1)
                                          ? (double)(a0->mx > b0->mx ? a0->mx : b0->mx)
                                          : (double)a0->mx;
                    const double sum = (gx::ActiveSpec::kTP > 1)
                                           ? ((double)a0->sum * std::exp((double)a0->mx - mx) +
                                              (double)b0->sum * std::exp((double)b0->mx - mx))
                                           : (double)a0->sum;
                    int nc = 0;
                    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                        const TkPin* p = (r == 0) ? a0 : b0;
                        const int roff = engine_head_row_off(E, r);
                        const int lim = std::max(0, std::min(p->n, kHeadTopkOut));
                        for (int i = 0; i < lim; ++i) {
                            if (p->idx[i] < 0) break;
                            vbuf[nc] = p->val[i];
                            ibuf[nc] = roff + p->idx[i];
                            ++nc;
                        }
                    }
                    vg[t] = gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, g_dice_cfg, pos + 1 + t);
                }
            } else {
                const float* vf0 = fast_greedy_graph ? g_bvfold_pin[0] : D.h_vfold[0];
                const float* vf1 = fast_greedy_graph ? g_bvfold_pin[1] : D.h_vfold[1];
                const int off0 = engine_head_row_off(E, 0);
                const int off1 = (gx::ActiveSpec::kTP > 1) ? engine_head_row_off(E, 1) : 0;
                for (int t = 0; t < T; ++t) {
                    const int i0 = (int)vf0[t * 2 + 1];
                    if constexpr (gx::ActiveSpec::kTP > 1) {
                        const float v0 = vf0[t * 2 + 0];
                        const float v1 = vf1[t * 2 + 0];
                        const int i1 = (int)vf1[t * 2 + 1];
                        vg[t] = (v1 > v0) ? (off1 + i1) : (off0 + i0);
                    } else {
                        vg[t] = off0 + i0;
                    }
                }
            }

            int j = D_run;
            for (int t = 0; t < D_run; ++t) {
                if (vg[t] != (int)drafts[t]) { j = t; break; }
            }
            a = j + 1;
            tok_new = (int32_t)vg[j];
            pool_note_committed(E, a, nullptr);

            const double w_ver = lap();
            s.verify_ms += w_ver;
            if (use_evict_med && ec_live.ready && T >= 2 && T <= tp2::kMaxT) {
                const double obs_v = w_snap + w_ver;
                if (obs_v > 0.5) {
                    ver_ring[T][ver_cnt[T] % 5] = obs_v;
                    ++ver_cnt[T];
                    if (ver_cnt[T] >= 3) {
                        const double prev_v = ec_live.verify_ms[T];
                        const double new_v  = mtp::evict_med5(ver_ring[T], ver_cnt[T]);
                        ec_live.verify_ms[T] = new_v;
                        if (prev_v > 1.0 && new_v < prev_v * 0.95) {
                            const double rscale = std::max(0.65, new_v / prev_v);
                            for (int q = T + 1; q <= ec_maxT; ++q)
                                if (ver_cnt[q] < 3) ec_live.verify_ms[q] *= rscale;
                        }
                        for (int q = T + 1; q <= ec_maxT; ++q)
                            if (ec_live.verify_ms[q] < ec_live.verify_ms[q - 1])
                                ec_live.verify_ms[q] = ec_live.verify_ms[q - 1];
                        for (int q = T - 1; q >= 2; --q)
                            if (ec_live.verify_ms[q] > ec_live.verify_ms[q + 1])
                                ec_live.verify_ms[q] = ec_live.verify_ms[q + 1];
                    }
                }
            }

            for (int i = 1; i < a; ++i) {
                const int32_t acc_t = (int32_t)toks[(size_t)i];
                out->push_back(acc_t);
                D.ngram.push(acc_t);
                if (ddtree_armed) D.pmi.push(acc_t);
                if (v04_sam_on) D.sam_v04.extend(acc_t);
                df2_note_tok(D, acc_t, pos + i);
            }
            if (v04_sam_on) {
                D.sam_ctrl.on_window_result(v04_sam_act, D_run, a - 1, v04_bmax_cfg);
            }
            // §50.2 Rev5g: Launch graphed ingest_context(a) on dedicated D.ctx_st BEFORE batch_rollback
            // so its ~180 us GPU work overlaps 100% with batch_rollback on E.st[0..1]!
            const bool ovl_ctx = (D.ctx_st != nullptr);
            if (ovl_ctx) {
                GXH(hipSetDevice(E.c[0].dev));
                D.mod.ingest_context(D.d_tap_bt, a, pos, D.ctx_st, use_graph, nullptr);
            }
            if (!run_rollback_fast(E, a, use_graph)) {
                std::printf("!! df2_spec_decode: rollback failed\n");
                return false;
            }
            E.hist.resize((size_t)(pos + a));
            set_pos(E, pos + a);
            const double w_rb = lap();
            s.rollback_ms += w_rb;
            if (use_evict_med && ec_live.ready && w_rb > 0.01) {
                rb_ring[rb_cnt % 5] = w_rb;
                ++rb_cnt;
                if (rb_cnt >= 3) ec_live.rb_ms = mtp::evict_med5(rb_ring, rb_cnt);
            }

            // Sync overlapped D.ctx_st (or fallback to E.st[0]) BEFORE next draft round!
            GXH(hipSetDevice(E.c[0].dev));
            if (ovl_ctx) {
                GXH(hipStreamSynchronize(D.ctx_st));
            } else {
                D.mod.ingest_context(D.d_tap_bt, a, pos, E.st[0], use_graph, E.od[0].get());
            }
            s.catch_ms += lap();

            if (sam_used) {
                if (a >= (T * 3) / 4) ++b_sam_streak;
                else if (a < T / 2) { b_sam_streak = 0; b_cur_T = b_start_t; }
            }
            if (env_trace && win_idx <= 5) {
                std::printf("[df2] win %d pos %d sam=%d D=%d a=%d dms=%.2f vms=%.2f p0=%.2f drafts=%d,%d,%d,%d vg=%d,%d,%d,%d\n",
                            win_idx, pos, (int)sam_used, D_run, a, w_draft, w_ver, probs[0],
                            drafts[0], drafts[1], drafts[2], drafts[3],
                            vg[0], vg[1], vg[2], vg[3]);
            }
        }
        s.accepted += a;
#if defined(__linux__)
        gx::nvmemoe::nvme_dyn_spec_observe(D_run, a);
#endif
        kv_pager_commit_pos(E, pos + a);
        pos += a;
        tok = tok_new;
        dec_fwd += a;
        if (det_next_b > 0 && dec_fwd == det_next_b && dec_fwd < ngen - 1) {
            pool_adapt_det(E, dec_fwd);
            if (use_evict_med && dec_fwd <= 64) {
                for (int q = 2; q <= ec_maxT; ++q) {
                    if (ver_cnt[q] > 1) {
                        ver_ring[q][0] = ver_ring[q][(ver_cnt[q] - 1) % 5];
                        ver_cnt[q] = 1;
                    }
                }
            }
        }
        s.other_ms += lap();
        if (step_lat_on) {
            const double wms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now() - w_lat_t0).count();
            win_lat_ms.push_back(wms);
            tok_lat_ms.push_back(wms / (double)std::max(1, a));
        }
    }

    pool_det_drain();
    if (step_lat_on && !win_lat_ms.empty()) {
        auto pct = [](std::vector<double>& v, double p) -> double {
            std::sort(v.begin(), v.end());
            const size_t n = v.size();
            const size_t idx = std::min(n - 1, (size_t)std::floor(p * (double)(n - 1)));
            return v[idx];
        };
        const double wp50 = pct(win_lat_ms, 0.50);
        const double wp95 = pct(win_lat_ms, 0.95);
        const double wp99 = pct(win_lat_ms, 0.99);
        const double wmax = win_lat_ms.back();
        const double tp50 = pct(tok_lat_ms, 0.50);
        const double tp95 = pct(tok_lat_ms, 0.95);
        const double tp99 = pct(tok_lat_ms, 0.99);
        const double tmax = tok_lat_ms.back();
        std::printf("  [step-lat] spec n=%zu win(ms) p50=%.3f p95=%.3f p99=%.3f max=%.3f | "
                    "tok(ms) p50=%.3f p95=%.3f p99=%.3f max=%.3f\n",
                    win_lat_ms.size(), wp50, wp95, wp99, wmax, tp50, tp95, tp99, tmax);
    }
    if (b_wins > 0) {
        const double b_acc = b_drafted > 0 ? (100.0 * (double)(b_accepted - b_wins) / (double)b_drafted) : 0.0;
        const double b_tot_ms = b_fwd_ms + b_head_ms + b_rb_ms;
        const double b_avg_toks = b_tot_ms > 0.0 ? ((double)b_accepted * 1000.0 / b_tot_ms) : 0.0;
        std::printf("  [burst] wins=%lld drafted=%lld acc=%.1f%% (%.2f tok/win, max_a=%lld) "
                    "avg=%.1f tok/s peak=%.1f tok/s hsl=%lld/%lld (ver=%.1f ms rb=%.1f ms)\n",
                    (long long)b_wins, (long long)b_drafted, b_acc,
                    (double)b_accepted / (double)b_wins, (long long)b_max_a,
                    b_avg_toks, b_peak_toks, (long long)b_hsl_run, (long long)b_hsl_tot,
                    b_fwd_ms + b_head_ms, b_rb_ms);
    }
    if ((int)out->size() > ngen) out->resize((size_t)ngen);
    if (use_evict_med && ec_live.ready) {
        s.ev_med_on = true;
        s.ev_t1_ms = ec_live.t1_ms;
        s.ev_max_T = ec_maxT;
        for (int T = 2; T <= ec_maxT; ++T) s.ev_ver_ms[T] = ec_live.verify_ms[T];
    }
    if (st) *st = s;
    return true;
}

// ============================================================================
// v0.6.0-rc2 (F5): NemoChonk-Nano-95B 4L Dense NoPE MQA DFly2 GPU Runtime
// Zero drafter KV cache (reads target MQA KV slots {4,5,6,7} = blk.{22,27,32,36}),
// pure FP32 activations via gx_df2::launch_gemm, 0 spills, 100% GX_KACQ().
// ============================================================================
static constexpr int kDfly2ArgmaxBlks = 64;

// Stage-1 multi-CTA row argmax across 131K+ logits/card (64 CTAs x 256 thr, 2 KiB LDS, 0 spills).
__global__ void __launch_bounds__(256, 4)
k_dfly2_row_argmax_s1(const float* __restrict__ logits, int rows, float* __restrict__ blk_out) {
    GX_KACQ();
    const int bi_blk = (int)blockIdx.x;
    const int row    = (int)blockIdx.y;
    const int nblk   = (int)gridDim.x;
    const int tid    = (int)threadIdx.x;
    const int span   = (rows + nblk - 1) / nblk;
    const int i0     = bi_blk * span;
    const int i1     = (i0 + span < rows) ? (i0 + span) : rows;
    const float* lg  = logits + (size_t)row * (size_t)rows;

    float bv = -INFINITY;
    int   bi = 0;
    for (int i = i0 + tid; i < i1; i += 256) {
        const float v = lg[i];
        if (v > bv || (v == bv && i < bi)) { bv = v; bi = i; }
    }
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const float vo = sv[tid + s];
            const int   io = si[tid + s];
            if (vo > sv[tid] || (vo == sv[tid] && io < si[tid])) {
                sv[tid] = vo;
                si[tid] = io;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        const size_t o = ((size_t)row * (size_t)nblk + (size_t)bi_blk) * 2u;
        blk_out[o + 0u] = sv[0];
        blk_out[o + 1u] = (float)si[0];
    }
}

// Stage-2 final reduction of kDfly2ArgmaxBlks partial maxima per row (64 thr, 512 B LDS, 0 spills).
__global__ void __launch_bounds__(64, 4)
k_dfly2_row_argmax_s2(const float* __restrict__ blk_in, int nblk, float* __restrict__ out) {
    GX_KACQ();
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* in = blk_in + (size_t)row * (size_t)nblk * 2u;
    __shared__ float sv[64];
    __shared__ int   si[64];
    if (tid < nblk) {
        sv[tid] = in[(size_t)tid * 2u + 0u];
        si[tid] = (int)in[(size_t)tid * 2u + 1u];
    } else {
        sv[tid] = -INFINITY;
        si[tid] = 0;
    }
    __syncthreads();
    for (int s = 32; s > 0; s >>= 1) {
        if (tid < s) {
            const float vo = sv[tid + s];
            const int   io = si[tid + s];
            if (vo > sv[tid] || (vo == sv[tid] && io < si[tid])) {
                sv[tid] = vo;
                si[tid] = io;
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        out[(size_t)row * 2u + 0u] = sv[0];
        out[(size_t)row * 2u + 1u] = (float)si[0];
    }
}

struct NemoChonkDFly2LayerDev {
    float*       in_norm = nullptr;
    float*       post_norm = nullptr;
    gx_df2::DevMat q_proj, k_proj, v_proj, o_proj;
    gx_df2::DevMat gate_proj, up_proj, down_proj;
};

struct NemoChonkDFly2Ctx {
    bool                 ready = false;
    int                  dev = 0;
    int                  dev1 = -1;
    size_t               vram_c0 = 0;
    gx::dfly2::DFly2Config cfg{};
    gx_df2::MappedWeightFile wfile;
    std::vector<void*>   dev_allocs;

    // Host-only read-only mmap view of checkpoint's own embed_tokens.weight [V, H] (0 B GPU VRAM!)
    bool                 has_embed_tok = false;
    gx_df2::RawTensorInfo embed_tok_host{};
    size_t               embed_tok_rb = 0;

    // Runtime vocab sharding (Trap 3A: 262,144 -> 131,072/card, NEVER compile-time 65,536!)
    int                  head_rows[2] = {0, 0};
    int                  head_off[2]  = {0, 0};
    int                  rt_vocab     = 0;

    // MTP slot0 fusion weights
    float*               mtp_enorm = nullptr;
    float*               mtp_hnorm = nullptr;
    float*               mtp_gate = nullptr;
    gx_df2::DevMat       mtp_eh_proj;

    // 4L dense MQA backbone
    NemoChonkDFly2LayerDev layers[gx::dfly2::kMaxDraftLayers];
    float*               final_norm = nullptr;

    // Non-attentive SwiGLU hidden correction + optional confidence head
    bool                 has_corr = false;
    float*               corr_hnorm = nullptr;
    float*               corr_enorm = nullptr;
    gx_df2::DevMat       corr_gate, corr_up, corr_down;
    float*               conf_w = nullptr;
    float                conf_b = 0.0f;

    // Device activation scratch (Card 0) + pinned host staging (0 pageable D2H!)
    float*               d_h_blk = nullptr;     // [B, H]
    float*               d_x = nullptr;         // [B, H]
    float*               d_z2 = nullptr;        // [2 * H]
    float*               d_u0 = nullptr;        // [H]
    float*               d_q = nullptr;         // [B, NH * HD]
    float*               d_k = nullptr;         // [B, HD]
    float*               d_v = nullptr;         // [B, HD]
    float*               d_att = nullptr;       // [B, NH * HD]
    float*               d_o = nullptr;         // [B, H]
    float*               d_gate = nullptr;      // [B, inter]
    float*               d_up = nullptr;        // [B, inter]
    float*               d_mid = nullptr;       // [B, inter]
    float*               d_h_fin = nullptr;     // [B, H]
    float*               d_h_corr = nullptr;    // [H]
    float*               d_last_hid = nullptr;  // [H]
    float*               d_emb_prev = nullptr;  // [H]
    float*               d_mask_emb = nullptr;  // [H]
    float*               d_conf_out = nullptr;  // [1]
    float*               d_logits[2] = {nullptr, nullptr};
    float*               d_am[2] = {nullptr, nullptr};       // [kMaxDraftBlock * 2]
    float*               d_am_blk[2] = {nullptr, nullptr};   // [kMaxDraftBlock * 64 * 2]
    float*               d_h_c1 = nullptr;      // [H] on Card 1 for TP=2 lm_head
    float*               h_emb_pin = nullptr;   // [H] pinned
    float*               h_h_pin = nullptr;     // [H] pinned bounce C0 -> C1 (p2p=0 safe!)
    float*               h_logits_pin = nullptr;// unused on fast GPU topk path (kept null)
    float*               h_am_pin[2] = {nullptr, nullptr};   // [kMaxDraftBlock * 2] pinned
    float*               h_conf_pin = nullptr;  // [1] pinned
    hipEvent_t           ev_h_ready = nullptr;

    void free_all() {
        if (ready) {
            (void)hipSetDevice(dev);
            (void)hipDeviceSynchronize();
            if (dev1 >= 0 && dev1 != dev) {
                (void)hipSetDevice(dev1);
                (void)hipDeviceSynchronize();
            }
        }
        (void)hipSetDevice(dev);
        for (void* p : dev_allocs) (void)hipFree(p);
        dev_allocs.clear();
        if (ev_h_ready) { (void)hipEventDestroy(ev_h_ready); ev_h_ready = nullptr; }
        if (dev1 >= 0) (void)hipSetDevice(dev1);
        if (d_logits[1]) { (void)hipFree(d_logits[1]); d_logits[1] = nullptr; }
        if (d_am[1])     { (void)hipFree(d_am[1]);     d_am[1] = nullptr; }
        if (d_am_blk[1]) { (void)hipFree(d_am_blk[1]); d_am_blk[1] = nullptr; }
        if (d_h_c1)      { (void)hipFree(d_h_c1);      d_h_c1 = nullptr; }
        if (h_emb_pin)   { (void)hipHostFree(h_emb_pin);   h_emb_pin = nullptr; }
        if (h_h_pin)     { (void)hipHostFree(h_h_pin);     h_h_pin = nullptr; }
        if (h_logits_pin){ (void)hipHostFree(h_logits_pin);h_logits_pin = nullptr; }
        if (h_am_pin[0]) { (void)hipHostFree(h_am_pin[0]); h_am_pin[0] = nullptr; }
        if (h_am_pin[1]) { (void)hipHostFree(h_am_pin[1]); h_am_pin[1] = nullptr; }
        if (h_conf_pin)  { (void)hipHostFree(h_conf_pin);  h_conf_pin = nullptr; }
        d_logits[0] = nullptr;
        d_am[0] = nullptr;
        d_am_blk[0] = nullptr;
        mtp_enorm = nullptr; mtp_hnorm = nullptr; mtp_gate = nullptr;
        mtp_eh_proj = gx_df2::DevMat{};
        final_norm = nullptr;
        has_corr = false; corr_hnorm = nullptr; corr_enorm = nullptr;
        corr_gate = gx_df2::DevMat{}; corr_up = gx_df2::DevMat{}; corr_down = gx_df2::DevMat{};
        conf_w = nullptr; conf_b = 0.0f;
        has_embed_tok = false;
        embed_tok_host = gx_df2::RawTensorInfo{};
        embed_tok_rb = 0;
        dev1 = -1;
        head_rows[0] = head_rows[1] = 0;
        head_off[0]  = head_off[1]  = 0;
        rt_vocab = 0;
        wfile.close();
        vram_c0 = 0;
        ready = false;
    }
    ~NemoChonkDFly2Ctx() { free_all(); }
};

static inline void dfly2_dequant_emb(const Engine& E, const NemoChonkDFly2Ctx& D,
                                     int64_t tok_id, float* dst_f32) {
    const int H = D.cfg.hidden_size;
    if (D.has_embed_tok && D.embed_tok_host.ptr && D.embed_tok_host.dims[0] > 0) {
        const int64_t ev = D.embed_tok_host.dims[0];
        const int64_t safe = ((tok_id % ev) + ev) % ev;
        gx_df2::dequant_row_host(D.embed_tok_host.ptr + (size_t)safe * D.embed_tok_rb,
                                 D.embed_tok_host.type, H, dst_f32);
        return;
    }
    const int64_t nv = engine_vocab_size(E);
    const int64_t safe = ((tok_id % nv) + nv) % nv;
    const int64_t emb_rb = gx::row_bytes(E.tok_emb.type, tp2::kEmbd);
    gx::dequant_row(E.tok_emb.type, E.tok_emb.p + safe * emb_rb, dst_f32, H);
}

static inline bool dfly2_ready(const NemoChonkDFly2Ctx& D) { return D.ready; }

static inline bool dfly2_init(Engine& E, NemoChonkDFly2Ctx& D, const char* path, std::string* err) {
    D.free_all();
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        if (!path || !path[0]) {
            if (err) *err = "dfly2: empty checkpoint path";
            return false;
        }
        const std::string cpath = gx::dfly2::resolve_dfly2_config_path(path);
        if (cpath.empty()) {
            if (err) *err = std::string("dfly2: config.json not found for ") + path;
            return false;
        }
        {
            FILE* f = std::fopen(cpath.c_str(), "rb");
            if (!f) { if (err) *err = "dfly2: cannot open " + cpath; return false; }
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fseek(f, 0, SEEK_SET);
            std::string js((size_t)std::max(0L, sz), '\0');
            if (sz > 0 && std::fread(&js[0], 1, (size_t)sz, f) != (size_t)sz) {
                std::fclose(f);
                if (err) *err = "dfly2: failed reading " + cpath;
                return false;
            }
            std::fclose(f);
            std::string perr;
            if (!gx::dfly2::parse_dfly2_config_json(js, D.cfg, &perr)) {
                if (err) *err = "dfly2: " + perr;
                return false;
            }
        }
        if (D.cfg.hidden_size != tp2::kEmbd || D.cfg.attn_kind != gx::dfly2::DFly2AttnKind::kNoPeMqa ||
            D.cfg.qk_nope_dim != 256 || D.cfg.num_layers <= 0 || D.cfg.num_layers > gx::dfly2::kMaxDraftLayers) {
            if (err) *err = "dfly2: unsupported NemoChonk DFly2 geometry";
            return false;
        }
        std::string werr;
        if (!D.wfile.open(path, cpath, werr)) {
            if (err) *err = "dfly2: " + werr;
            return false;
        }

        D.dev = E.c[0].dev;
        GXH(hipSetDevice(D.dev));
        size_t f0 = 0, t0 = 0;
        (void)hipMemGetInfo(&f0, &t0);

        auto dalloc = [&](size_t bytes) -> void* {
            void* p = nullptr;
            if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
            D.dev_allocs.push_back(p);
            return p;
        };
        auto find_any = [&](std::initializer_list<const char*> names) -> const gx_df2::RawTensorInfo* {
            for (const char* nm : names) {
                if (!nm || !*nm) continue;
                auto it = D.wfile.tensors.find(nm);
                if (it != D.wfile.tensors.end()) return &it->second;
            }
            return nullptr;
        };
        auto up_f32 = [&](const gx_df2::RawTensorInfo& ti, float*& dst, std::string& e) -> bool {
            const int64_t n = (int64_t)ti.bytes / (ti.type == gx::kT_F32 ? 4 : 2);
            std::vector<float> tmp((size_t)n);
            gx_df2::dequant_row_host(ti.ptr, ti.type, (int)n, tmp.data());
            dst = (float*)dalloc((size_t)n * sizeof(float));
            if (!dst) { e = "dfly2: hipMalloc f32 vec failed"; return false; }
            if (hipMemcpy(dst, tmp.data(), (size_t)n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
                e = "dfly2: hipMemcpy f32 vec failed"; return false;
            }
            return true;
        };
        auto up_mat = [&](const gx_df2::RawTensorInfo& ti, int M, int K, gx_df2::DevMat& dst, std::string& e) -> bool {
            dst.type = ti.type;
            dst.M = M;
            dst.K = K;
            dst.row_bytes = (size_t)gx::row_bytes(ti.type, K);
            const size_t nb = (size_t)M * dst.row_bytes;
            dst.ptr = dalloc(nb);
            dst.aux = nullptr;
            if (!dst.ptr) { e = "dfly2: hipMalloc mat failed"; return false; }
            if (hipMemcpy(dst.ptr, ti.ptr, nb, hipMemcpyHostToDevice) != hipSuccess) {
                e = "dfly2: hipMemcpy mat failed"; return false;
            }
            return true;
        };

        const int H  = D.cfg.hidden_size;
        const int NH = D.cfg.num_heads;
        const int HD = D.cfg.qk_nope_dim;
        const int I  = D.cfg.dense_inter;
        const int B  = std::max(2, std::min(D.cfg.block_size, gx::dfly2::kMaxDraftBlock));
        D.cfg.block_size = B;
        const auto man = gx::dfly2::resolve_dfly2_tensor_names(D.cfg, gx::dfly2::DFly2TensorFormat::kHfSafetensors);
        std::string uerr;
        int matched_tensors = 0;

        // Checkpoint-owned embed_tokens.weight [V, H] kept host-only in read-only mmap (0 B GPU VRAM!)
        if (const auto* et = find_any({"embed_tokens.weight", "model.embed_tokens.weight"})) {
            const size_t rb = (size_t)gx::row_bytes(et->type, H);
            if (et->ndims >= 2 && et->dims[0] > 0 && et->dims[1] == H &&
                et->bytes >= (size_t)et->dims[0] * rb) {
                D.embed_tok_host = *et;
                D.embed_tok_rb = rb;
                D.has_embed_tok = true;
                ++matched_tensors;
            } else {
                std::printf("!! dfly2: ignoring malformed embed_tokens.weight (ndims=%d dims=[%lld,%lld] bytes=%zu)\n",
                            et->ndims, (long long)et->dims[0], (long long)et->dims[1], et->bytes);
            }
        }

        // Optional MTP slot0 fusion weights
        if (const auto* te = find_any({man.mtp_eh_proj.c_str(), "mtp_fusion.eh_proj.weight"})) {
            if (!up_mat(*te, H, 2 * H, D.mtp_eh_proj, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
            ++matched_tensors;
            if (const auto* t1 = find_any({man.mtp_enorm.c_str(), "mtp_fusion.enorm.weight"})) {
                if (!up_f32(*t1, D.mtp_enorm, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
                ++matched_tensors;
            }
            if (const auto* t2 = find_any({man.mtp_hnorm.c_str(), "mtp_fusion.hnorm.weight"})) {
                if (!up_f32(*t2, D.mtp_hnorm, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
                ++matched_tensors;
            }
            if (const auto* tg = find_any({man.mtp_gate.c_str(), "mtp_fusion.gate", "mtp_fusion.gate.weight"})) {
                if (!up_f32(*tg, D.mtp_gate, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
                ++matched_tensors;
            }
            if (!D.mtp_enorm || !D.mtp_hnorm || !D.mtp_gate) {
                std::printf("!! dfly2: WARNING incomplete mtp_fusion (enorm=%d hnorm=%d gate=%d)\n",
                            (int)(D.mtp_enorm != nullptr), (int)(D.mtp_hnorm != nullptr),
                            (int)(D.mtp_gate != nullptr));
            }
        }
        // Final norm (REQUIRED — real safetensors key is "final_norm.weight"!)
        if (const auto* fn = find_any({"final_norm.weight", man.final_norm.c_str(),
                                       "model.final_norm.weight", "norm.weight", "output_norm.weight"})) {
            if (!up_f32(*fn, D.final_norm, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
            ++matched_tensors;
        } else {
            if (err) *err = "dfly2: missing required final_norm.weight";
            D.free_all();
            return false;
        }
        // Per-layer MQA + Dense SwiGLU weights
        for (int l = 0; l < D.cfg.num_layers; ++l) {
            const auto& ln = man.layers[(size_t)l];
            auto& dl = D.layers[l];
            char alt[128];
            auto reqT = [&](const std::string& hf_nm, const char* bare_fmt) -> const gx_df2::RawTensorInfo* {
                std::snprintf(alt, sizeof(alt), bare_fmt, l);
                const auto* t = find_any({hf_nm.c_str(), alt});
                if (!t) uerr = "dfly2: missing tensor " + hf_nm;
                else ++matched_tensors;
                return t;
            };
            const gx_df2::RawTensorInfo* ti = nullptr;
            if (!(ti = reqT(ln.input_norm,      "layers.%d.input_layernorm.weight"))          || !up_f32(*ti, dl.in_norm, uerr))   { if (err) *err = uerr; D.free_all(); return false; }
            if (!(ti = reqT(ln.post_attn_norm,  "layers.%d.post_attention_layernorm.weight")) || !up_f32(*ti, dl.post_norm, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
            if (!(ti = reqT(ln.q_proj,          "layers.%d.self_attn.q_proj.weight"))         || !up_mat(*ti, NH * HD, H, dl.q_proj, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
            if (!(ti = reqT(ln.k_proj,          "layers.%d.self_attn.k_proj.weight"))         || !up_mat(*ti, HD, H, dl.k_proj, uerr))      { if (err) *err = uerr; D.free_all(); return false; }
            if (!(ti = reqT(ln.v_proj,          "layers.%d.self_attn.v_proj.weight"))         || !up_mat(*ti, HD, H, dl.v_proj, uerr))      { if (err) *err = uerr; D.free_all(); return false; }
            if (!(ti = reqT(ln.o_proj,          "layers.%d.self_attn.o_proj.weight"))         || !up_mat(*ti, H, NH * HD, dl.o_proj, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
            if (!(ti = reqT(ln.dense_gate_proj, "layers.%d.mlp.gate_proj.weight"))            || !up_mat(*ti, I, H, dl.gate_proj, uerr))    { if (err) *err = uerr; D.free_all(); return false; }
            if (!(ti = reqT(ln.dense_up_proj,   "layers.%d.mlp.up_proj.weight"))              || !up_mat(*ti, I, H, dl.up_proj, uerr))      { if (err) *err = uerr; D.free_all(); return false; }
            if (!(ti = reqT(ln.dense_down_proj, "layers.%d.mlp.down_proj.weight"))            || !up_mat(*ti, H, I, dl.down_proj, uerr))    { if (err) *err = uerr; D.free_all(); return false; }
        }
        // Optional SwiGLU hidden correction & confidence head
        const int CI = D.cfg.corr_inter_size;
        if (CI > 0) {
            const auto* cg = find_any({man.corr_gate_proj.c_str(), "hidden_correction.gate_proj.weight"});
            const auto* cu = find_any({man.corr_up_proj.c_str(),   "hidden_correction.up_proj.weight"});
            const auto* cd = find_any({man.corr_down_proj.c_str(), "hidden_correction.down_proj.weight"});
            if (cg && cu && cd) {
                if (!up_mat(*cg, CI, 2 * H, D.corr_gate, uerr) ||
                    !up_mat(*cu, CI, 2 * H, D.corr_up, uerr) ||
                    !up_mat(*cd, H, CI, D.corr_down, uerr)) {
                    if (err) *err = uerr; D.free_all(); return false;
                }
                matched_tensors += 3;
                if (const auto* chn = find_any({man.corr_hidden_norm.c_str(), "hidden_correction.hidden_norm.weight"})) {
                    if (!up_f32(*chn, D.corr_hnorm, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
                    ++matched_tensors;
                }
                if (const auto* cen = find_any({man.corr_embed_norm.c_str(), "hidden_correction.embed_norm.weight"})) {
                    if (!up_f32(*cen, D.corr_enorm, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
                    ++matched_tensors;
                }
                if (!D.corr_hnorm || !D.corr_enorm) {
                    std::printf("!! dfly2: WARNING incomplete hidden_correction norms (hnorm=%d enorm=%d)\n",
                                (int)(D.corr_hnorm != nullptr), (int)(D.corr_enorm != nullptr));
                }
                D.has_corr = true;
            }
        }
        if (D.cfg.has_confidence_head) {
            if (const auto* cw = find_any({man.conf_head_w.c_str(), "confidence_head.proj.weight"})) {
                if (!up_f32(*cw, D.conf_w, uerr)) { if (err) *err = uerr; D.free_all(); return false; }
                ++matched_tensors;
            }
            if (const auto* cb = find_any({man.conf_head_b.c_str(), "confidence_head.proj.bias"})) {
                float btmp = 0.0f;
                gx_df2::dequant_row_host(cb->ptr, cb->type, 1, &btmp);
                D.conf_b = btmp;
                ++matched_tensors;
            }
        }
        if ((size_t)matched_tensors != D.wfile.tensors.size()) {
            std::printf("!! dfly2: WARNING matched %d/%zu checkpoint tensors\n",
                        matched_tensors, D.wfile.tensors.size());
        }

        // Scratch allocations on Card 0
        D.d_h_blk    = (float*)dalloc((size_t)B * H * sizeof(float));
        D.d_x        = (float*)dalloc((size_t)B * H * sizeof(float));
        D.d_z2       = (float*)dalloc((size_t)2 * H * sizeof(float));
        D.d_u0       = (float*)dalloc((size_t)H * sizeof(float));
        D.d_q        = (float*)dalloc((size_t)B * NH * HD * sizeof(float));
        D.d_k        = (float*)dalloc((size_t)B * HD * sizeof(float));
        D.d_v        = (float*)dalloc((size_t)B * HD * sizeof(float));
        D.d_att      = (float*)dalloc((size_t)B * NH * HD * sizeof(float));
        D.d_o        = (float*)dalloc((size_t)B * H * sizeof(float));
        D.d_gate     = (float*)dalloc((size_t)B * std::max(I, CI) * sizeof(float));
        D.d_up       = (float*)dalloc((size_t)B * std::max(I, CI) * sizeof(float));
        D.d_mid      = (float*)dalloc((size_t)B * std::max(I, CI) * sizeof(float));
        D.d_h_fin    = (float*)dalloc((size_t)B * H * sizeof(float));
        D.d_h_corr   = (float*)dalloc((size_t)H * sizeof(float));
        D.d_last_hid = (float*)dalloc((size_t)H * sizeof(float));
        D.d_emb_prev = (float*)dalloc((size_t)H * sizeof(float));
        D.d_mask_emb = (float*)dalloc((size_t)H * sizeof(float));
        D.d_conf_out = (float*)dalloc(sizeof(float));
        const auto& nc0_dev = gx::nemochonk::nc_ctx(0).h_dev;
        const int rows0 = (nc0_dev.head_row_cnt > 0) ? nc0_dev.head_row_cnt : engine_head_rows_loc(E, 0);
        const int off0  = (nc0_dev.head_row_cnt > 0) ? nc0_dev.head_row_off : engine_head_row_off(E, 0);
        int rows1 = 0, off1 = rows0;
        if constexpr (gx::ActiveSpec::kTP > 1) {
            const auto& nc1_dev = gx::nemochonk::nc_ctx(1).h_dev;
            rows1 = (nc1_dev.head_row_cnt > 0) ? nc1_dev.head_row_cnt : engine_head_rows_loc(E, 1);
            off1  = (nc1_dev.head_row_cnt > 0) ? nc1_dev.head_row_off : engine_head_row_off(E, 1);
        }
        const int64_t nv = engine_vocab_size(E);
        D.head_rows[0] = rows0;
        D.head_rows[1] = rows1;
        D.head_off[0]  = off0;
        D.head_off[1]  = off1;
        D.rt_vocab     = (int)nv;
        const size_t am_bytes     = (size_t)gx::dfly2::kMaxDraftBlock * 2u * sizeof(float);
        const size_t am_blk_bytes = (size_t)gx::dfly2::kMaxDraftBlock * (size_t)kDfly2ArgmaxBlks * 2u * sizeof(float);
        D.d_logits[0] = (float*)dalloc((size_t)std::max((int)tp2::kHeadRowsLoc, rows0) * sizeof(float));
        D.d_am[0]     = (float*)dalloc(am_bytes);
        D.d_am_blk[0] = (float*)dalloc(am_blk_bytes);
        GXH(hipEventCreateWithFlags(&D.ev_h_ready, hipEventDisableTiming));
        if constexpr (gx::ActiveSpec::kTP > 1) {
            D.dev1 = E.c[1].dev;
            GXH(hipSetDevice(D.dev1));
            GXH(hipMalloc((void**)&D.d_logits[1], (size_t)std::max((int)tp2::kHeadRowsLoc, rows1) * sizeof(float)));
            GXH(hipMalloc((void**)&D.d_am[1], am_bytes));
            GXH(hipMalloc((void**)&D.d_am_blk[1], am_blk_bytes));
            GXH(hipMalloc((void**)&D.d_h_c1, (size_t)H * sizeof(float)));
            GXH(hipSetDevice(D.dev));
        }
        GXH(hipHostMalloc((void**)&D.h_emb_pin, (size_t)H * sizeof(float), hipHostMallocPortable | hipHostMallocMapped));
        GXH(hipHostMalloc((void**)&D.h_h_pin, (size_t)H * sizeof(float), hipHostMallocPortable | hipHostMallocMapped));
        GXH(hipHostMalloc((void**)&D.h_am_pin[0], am_bytes, hipHostMallocPortable | hipHostMallocMapped));
        if constexpr (gx::ActiveSpec::kTP > 1) {
            GXH(hipHostMalloc((void**)&D.h_am_pin[1], am_bytes, hipHostMallocPortable | hipHostMallocMapped));
        }
        GXH(hipHostMalloc((void**)&D.h_conf_pin, sizeof(float), hipHostMallocPortable | hipHostMallocMapped));

        // Pre-upload mask_token_id embedding row (prefer checkpoint's own embed_tokens.weight!)
        dfly2_dequant_emb(E, D, (int64_t)D.cfg.mask_token_id, D.h_emb_pin);
        GXH(hipMemcpy(D.d_mask_emb, D.h_emb_pin, (size_t)H * sizeof(float), hipMemcpyHostToDevice));

        // Ensure paired target MQA IndexCacheEntry capture is enabled on Card 0
        (void)gx::nemochonk::nc_ensure_dfly2_idx_ents(0, E.st[0]);

        size_t f1 = 0, t1 = 0;
        (void)hipMemGetInfo(&f1, &t1);
        D.vram_c0 = (f0 > f1) ? (f0 - f1) : 0u;
        D.ready = true;
        std::printf("dfly2: loaded NemoChonk 4L NoPE MQA DFly2 (%s): matched %d/%zu | L=%d B=%d NH=%d HD=%d inter=%d mask=%d eps=%.1e embed_own=%d final_norm=%d corr=%d conf=%d | %.1f MiB c0 (0 B drafter KV)\n",
                    path, matched_tensors, D.wfile.tensors.size(),
                    D.cfg.num_layers, D.cfg.block_size, NH, HD, I, D.cfg.mask_token_id,
                    (double)D.cfg.rms_norm_eps, (int)D.has_embed_tok, (int)(D.final_norm != nullptr),
                    (int)D.has_corr, (int)(D.conf_w != nullptr), (double)D.vram_c0 / 1048576.0);
        std::fflush(stdout);
        return true;
    }
#endif
    (void)E; (void)path;
    if (err) *err = "dfly2: runtime is currently enabled only for NemoChonk-Nano-95B";
    return false;
}

[[maybe_unused]] static inline int32_t dfly2_pick_from_logits(const float* lg, int nv,
                                                              const gx_dice::DiceSampleCfg& cfg, int abs_pos) {
    if (!lg || nv <= 0) return 0;
    if (!cfg.is_stochastic()) {
        int best = 0;
        float bv = lg[0];
        for (int i = 1; i < nv; ++i) {
            if (lg[i] > bv) { bv = lg[i]; best = i; }
        }
        return (int32_t)best;
    }
    if (!cfg.is_filtered()) {
        const float inv_t = 1.0f / cfg.temp;
        int best = 0;
        float bv = lg[0] * inv_t + gx_dice::dice_gumbel(cfg.seed, abs_pos, 0);
        for (int i = 1; i < nv; ++i) {
            const float sc = lg[i] * inv_t + gx_dice::dice_gumbel(cfg.seed, abs_pos, i);
            if (sc > bv) { bv = sc; best = i; }
        }
        return (int32_t)best;
    }
    const float inv_t = 1.0f / cfg.temp;
    double mx = (double)lg[0] * (double)inv_t;
    for (int i = 1; i < nv; ++i) {
        const double v = (double)lg[i] * (double)inv_t;
        if (v > mx) mx = v;
    }
    double sum = 0.0;
    std::vector<int> idx((size_t)nv);
    for (int i = 0; i < nv; ++i) {
        idx[(size_t)i] = i;
        sum += std::exp((double)lg[i] * (double)inv_t - mx);
    }
    return (int32_t)gx_dice::dice_select_topk(lg, idx.data(), nv, mx, sum, cfg, abs_pos);
}

static inline bool dfly2_spec_decode(Engine& E, NemoChonkDFly2Ctx& D, const std::vector<int64_t>& prompt,
                                     int ngen, int K, float min_p, std::vector<int32_t>* out,
                                     mtp::SpecStats* st) {
    (void)min_p;
    out->clear();
    if (!D.ready || prompt.empty() || ngen <= 0) return false;
#if !GX_ACTIVE_IS_GLIMMER15 && !GX_ACTIVE_IS_HY41
    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kNemoChonk95B) {
        mtp::SpecStats s{};
        auto now = []() { return std::chrono::steady_clock::now(); };
        const int H  = D.cfg.hidden_size;
        const int NH = D.cfg.num_heads;
        const int HD = D.cfg.qk_nope_dim;
        const int I  = D.cfg.dense_inter;
        const int CI = D.cfg.corr_inter_size;
        const int B  = D.cfg.block_size;
        const int k_max = std::min(std::min(K, B - 1), g_active_maxt - 1);
        if (k_max < 1) return false;

        const auto pf0 = now();
        reset_state(E);
        int pos = 0;
        if (!prefill_prompt(E, prompt, &pos)) return false;
        s.prefill_ms = std::chrono::duration<double, std::milli>(now() - pf0).count();

        int32_t cur_tok = (int32_t)pick_tok_eval(E, pos);
        out->push_back(cur_tok);
        auto& NC0 = gx::nemochonk::nc_ctx(0);
        auto& NDev = NC0.h_dev;
        const float attn_scale = 1.0f / std::sqrt((float)HD);
        const bool filt_dice = g_dice_cfg.is_filtered();
        const bool pure_dice = g_dice_cfg.is_stochastic() && !filt_dice;
        const bool causal_blk = [&]() {
            if (const char* ec = std::getenv("GX_DFLY2_CAUSAL"); ec && *ec) return std::atoi(ec) != 0;
            return D.cfg.causal_block;
        }();
        if (filt_dice) ensure_topk_batch_pin();

        // GPU top-k / Gumbel / multi-CTA argmax picker for 1..T_ver rows on both cards (0 full-vocab D2H, <0.05 ms CPU!).
        auto launch_pick_rows = [&](int r, const float* d_lg, int rows_loc, int off_loc, int T_rows, int abs_pos0) {
            if (filt_dice) {
                k_head_topk<<<T_rows, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
                    d_lg, rows_loc,
                    g_topk_pin_b_dev + (size_t)r * (size_t)kPinMaxT,
                    1.0f / g_dice_cfg.temp);
            } else if (pure_dice) {
                gx_dice::k_row_gumbel_argmax<<<T_rows, 256, 0, E.st[r]>>>(
                    d_lg, rows_loc, off_loc,
                    g_dice_cfg.seed, abs_pos0, 1.0f / g_dice_cfg.temp, D.d_am[r]);
                GXH(hipMemcpyAsync(D.h_am_pin[r], D.d_am[r], (size_t)T_rows * 2u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[r]));
            } else {
                k_dfly2_row_argmax_s1<<<dim3((unsigned)kDfly2ArgmaxBlks, (unsigned)T_rows), 256, 0, E.st[r]>>>(
                    d_lg, rows_loc, D.d_am_blk[r]);
                k_dfly2_row_argmax_s2<<<T_rows, 64, 0, E.st[r]>>>(
                    D.d_am_blk[r], kDfly2ArgmaxBlks, D.d_am[r]);
                GXH(hipMemcpyAsync(D.h_am_pin[r], D.d_am[r], (size_t)T_rows * 2u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[r]));
            }
        };

        auto resolve_picked_row = [&](int t, int abs_pos, const int off_arr[2]) -> int32_t {
            if (filt_dice) {
                float vbuf[2 * kHeadTopkOut];
                int ibuf[2 * kHeadTopkOut];
                const TkPin* a0 = g_topk_pin_b + t;
                const TkPin* b0 = (gx::ActiveSpec::kTP > 1) ? (g_topk_pin_b + kPinMaxT + t) : a0;
                const double mx = (gx::ActiveSpec::kTP > 1)
                                      ? (double)(a0->mx > b0->mx ? a0->mx : b0->mx)
                                      : (double)a0->mx;
                const double sum = (gx::ActiveSpec::kTP > 1)
                                       ? ((double)a0->sum * std::exp((double)a0->mx - mx) +
                                          (double)b0->sum * std::exp((double)b0->mx - mx))
                                       : (double)a0->sum;
                int nc = 0;
                for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                    const TkPin* p = (r == 0) ? a0 : b0;
                    const int lim = std::max(0, std::min(p->n, kHeadTopkOut));
                    for (int i = 0; i < lim; ++i) {
                        if (p->idx[i] < 0) break;
                        vbuf[nc] = p->val[i];
                        ibuf[nc] = off_arr[r] + p->idx[i];
                        ++nc;
                    }
                }
                return (int32_t)gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, g_dice_cfg, abs_pos);
            }
            const float v0 = D.h_am_pin[0][(size_t)t * 2u + 0u];
            const int   i0 = (int)D.h_am_pin[0][(size_t)t * 2u + 1u];
            if constexpr (gx::ActiveSpec::kTP > 1) {
                const float v1 = D.h_am_pin[1][(size_t)t * 2u + 0u];
                const int   i1 = (int)D.h_am_pin[1][(size_t)t * 2u + 1u];
                return (int32_t)((v1 > v0) ? (off_arr[1] + i1) : (off_arr[0] + i0));
            }
            return (int32_t)(off_arr[0] + i0);
        };

        auto project_and_pick = [&](const float* d_h_c0, int draft_pos) -> int32_t {
            int rows_r[2] = {0, 0};
            int off_r[2]  = {0, 0};
            auto run_card_head = [&](int r, const float* src_h) {
                const auto& NC = gx::nemochonk::nc_ctx(r).h_dev;
                rows_r[r] = (NC.head_row_cnt > 0) ? NC.head_row_cnt : engine_head_rows_loc(E, r);
                off_r[r]  = (NC.head_row_cnt > 0) ? NC.head_row_off : engine_head_row_off(E, r);
                gxi::BlockQ8_1* q8s = reinterpret_cast<gxi::BlockQ8_1*>(
                    NC.x_q8_buf ? NC.x_q8_buf : E.c[r].P.x_q8);
                const bool head_ok =
                    (E.c[r].P.head_type == gx::kT_BF16)
                        ? gx::nemochonk::launch_nc_bf16_gemm(E.c[r].P.head_rows, src_h, D.d_logits[r],
                                                             rows_r[r], H, /*T=*/1, 0, E.st[r])
                        : gx::v04::w1::launch_v04_head_wmma(
                              E.c[r].P.head_type, E.c[r].P.head_rows, src_h, q8s, D.d_logits[r],
                              rows_r[r], H, /*T=*/1, E.st[r]);
                if (!head_ok) {
                    (void)gx::gemv_quant(E.c[r].P.head_type, E.c[r].P.head_rows, src_h,
                                         D.d_logits[r], rows_r[r], H, 0, E.st[r]);
                }
                launch_pick_rows(r, D.d_logits[r], rows_r[r], off_r[r], /*T_rows=*/1, draft_pos);
            };

            GXH(hipSetDevice(E.c[0].dev));
            if constexpr (gx::ActiveSpec::kTP > 1) {
                // Race-free & p2p=0-safe pinned bounce of d_h_c0 before Card-0 head projection
                GXH(hipMemcpyAsync(D.h_h_pin, d_h_c0, (size_t)H * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[0]));
                GXH(hipEventRecord(D.ev_h_ready, E.st[0]));
            }
            run_card_head(0, d_h_c0);
            if constexpr (gx::ActiveSpec::kTP > 1) {
                GXH(hipEventSynchronize(D.ev_h_ready));
                GXH(hipSetDevice(E.c[1].dev));
                GXH(hipMemcpyAsync(D.d_h_c1, D.h_h_pin, (size_t)H * sizeof(float),
                                   hipMemcpyHostToDevice, E.st[1]));
                run_card_head(1, D.d_h_c1);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            return resolve_picked_row(0, draft_pos, off_r);
        };

        std::vector<int64_t> ver_toks((size_t)(k_max + 1));
        while ((int)out->size() < ngen) {
            const int rem = ngen - (int)out->size();
            const int k_run = std::min(k_max, rem);
            const int B_run = k_run + 1;
            const auto t_d0 = now();

            // 1. Capture post-output_norm collapsed post-L39 hidden state from E.c[0].P.R -> D.d_last_hid
            GXH(hipSetDevice(D.dev));
            gx::hc4::k_wide_res3_head<gx::nemochonk::kEmbd><<<1, 256, 0, E.st[0]>>>(
                E.c[0].P.R, NDev.hc_head_read, NDev.output_norm, gx::nemochonk::kRmsEps, 1, D.d_last_hid);

            // 2. Seed block input: slot 0 = Emb(cur_tok), slots 1..B_run-1 = Emb(mask)
            dfly2_dequant_emb(E, D, (int64_t)cur_tok, D.h_emb_pin);
            GXH(hipMemcpyAsync(D.d_h_blk, D.h_emb_pin, (size_t)H * sizeof(float), hipMemcpyHostToDevice, E.st[0]));
            GXH(hipMemcpyAsync(D.d_emb_prev, D.d_h_blk, (size_t)H * sizeof(float), hipMemcpyDeviceToDevice, E.st[0]));
            for (int bs = 1; bs < B_run; ++bs) {
                GXH(hipMemcpyAsync(D.d_h_blk + (size_t)bs * H, D.d_mask_emb, (size_t)H * sizeof(float),
                                   hipMemcpyDeviceToDevice, E.st[0]));
            }

            // 3. Slot-0 MTP hidden injection (if checkpoint carries mtp_fusion)
            if (D.mtp_eh_proj.ptr) {
                gx::dfly2::k_dfly2_nc_concat2_rmsnorm<<<2, 256, 0, E.st[0]>>>(
                    D.d_h_blk, D.mtp_enorm, D.d_last_hid, D.mtp_hnorm, H, D.cfg.rms_norm_eps, D.d_z2);
                gx_df2::launch_gemm(D.mtp_eh_proj, D.d_z2, D.d_u0, 1, E.st[0]);
                gx::dfly2::k_dfly2_nc_slot0_inject<<<(unsigned)((H + 255) >> 8), 256, 0, E.st[0]>>>(
                    D.d_h_blk, D.mtp_gate, D.d_u0, H,
                    (D.cfg.mtp_gate_act == gx::dfly2::DFly2MtpGateAct::kTanh) ? 1 : 0);
            }

            // 4. 4L Dense NoPE MQA Zero-KV Draft Backbone
            for (int l = 0; l < D.cfg.num_layers; ++l) {
                const auto& dl = D.layers[l];
                gx_df2::k_df2_rmsnorm<<<B_run, 256, 0, E.st[0]>>>(D.d_h_blk, dl.in_norm, D.d_x, H, D.cfg.rms_norm_eps);
                gx_df2::launch_gemm(dl.q_proj, D.d_x, D.d_q, B_run, E.st[0]);
                gx_df2::launch_gemm(dl.k_proj, D.d_x, D.d_k, B_run, E.st[0]);
                gx_df2::launch_gemm(dl.v_proj, D.d_x, D.d_v, B_run, E.st[0]);

                const int tgt_L = D.cfg.target_kv_layers[l];
                int ql = gx::nemochonk::global_kv_slot(tgt_L);
                if (ql < 0 || ql >= gx::nemochonk::kMqaLayers) ql = gx::nemochonk::kDfly2SharedKvSlots[l & 3];
                const size_t kv_off = (size_t)ql * (size_t)NDev.max_ctx * (size_t)HD;
                const size_t sc_off = (size_t)ql * (size_t)NDev.max_ctx;
                const gx::swa_ic::IndexCacheEntry* ient =
                    (NC0.d_dfly2_idx_ents && ql >= 4 && ql < 8) ? (NC0.d_dfly2_idx_ents + (ql - 4)) : nullptr;
                const dim3 ag((unsigned)NH, (unsigned)B_run);
                if (NDev.kv_int8) {
                    if (causal_blk) {
                        gx::dfly2::k_dfly2_nc_mqa_shared_attn<true, 256, true><<<ag, 256, 0, E.st[0]>>>(
                            ient, pos, NH, B_run, attn_scale, D.d_q,
                            nullptr, nullptr,
                            NDev.mqa_k_i8 + kv_off, NDev.mqa_k_sc + sc_off,
                            NDev.mqa_v_i8 + kv_off, NDev.mqa_v_sc + sc_off,
                            D.d_k, D.d_v, D.d_att);
                    } else {
                        gx::dfly2::k_dfly2_nc_mqa_shared_attn<true, 256, false><<<ag, 256, 0, E.st[0]>>>(
                            ient, pos, NH, B_run, attn_scale, D.d_q,
                            nullptr, nullptr,
                            NDev.mqa_k_i8 + kv_off, NDev.mqa_k_sc + sc_off,
                            NDev.mqa_v_i8 + kv_off, NDev.mqa_v_sc + sc_off,
                            D.d_k, D.d_v, D.d_att);
                    }
                } else {
                    if (causal_blk) {
                        gx::dfly2::k_dfly2_nc_mqa_shared_attn<false, 256, true><<<ag, 256, 0, E.st[0]>>>(
                            ient, pos, NH, B_run, attn_scale, D.d_q,
                            NDev.mqa_k_f32 + kv_off, NDev.mqa_v_f32 + kv_off,
                            nullptr, nullptr, nullptr, nullptr,
                            D.d_k, D.d_v, D.d_att);
                    } else {
                        gx::dfly2::k_dfly2_nc_mqa_shared_attn<false, 256, false><<<ag, 256, 0, E.st[0]>>>(
                            ient, pos, NH, B_run, attn_scale, D.d_q,
                            NDev.mqa_k_f32 + kv_off, NDev.mqa_v_f32 + kv_off,
                            nullptr, nullptr, nullptr, nullptr,
                            D.d_k, D.d_v, D.d_att);
                    }
                }
                gx_df2::launch_gemm(dl.o_proj, D.d_att, D.d_o, B_run, E.st[0]);
                const int64_t bh = (int64_t)B_run * H;
                gx::nemochonk::k_nc_vec_add_inplace<<<(unsigned)((bh + 255) >> 8), 256, 0, E.st[0]>>>(D.d_h_blk, D.d_o, bh);

                gx_df2::k_df2_rmsnorm<<<B_run, 256, 0, E.st[0]>>>(D.d_h_blk, dl.post_norm, D.d_x, H, D.cfg.rms_norm_eps);
                gx_df2::launch_gemm(dl.gate_proj, D.d_x, D.d_gate, B_run, E.st[0]);
                gx_df2::launch_gemm(dl.up_proj,   D.d_x, D.d_up,   B_run, E.st[0]);
                gx_df2::k_df2_silu_mul<<<dim3((unsigned)((I + 255) >> 8), (unsigned)B_run), 256, 0, E.st[0]>>>(
                    D.d_gate, D.d_up, D.d_mid, I);
                gx_df2::launch_gemm(dl.down_proj, D.d_mid, D.d_o, B_run, E.st[0]);
                gx::nemochonk::k_nc_vec_add_inplace<<<(unsigned)((bh + 255) >> 8), 256, 0, E.st[0]>>>(D.d_h_blk, D.d_o, bh);
            }

            if (D.final_norm) {
                gx_df2::k_df2_rmsnorm<<<B_run, 256, 0, E.st[0]>>>(D.d_h_blk, D.final_norm, D.d_h_fin, H, D.cfg.rms_norm_eps);
            } else {
                GXH(hipMemcpyAsync(D.d_h_fin, D.d_h_blk, (size_t)B_run * H * sizeof(float), hipMemcpyDeviceToDevice, E.st[0]));
            }

            // 5. Sequential slot-by-slot SwiGLU hidden correction + shared target lm_head projection
            ver_toks[0] = cur_tok;
            int n_drafted = 0;
            for (int k = 1; k <= k_run; ++k) {
                GXH(hipSetDevice(D.dev));
                const float* hk = D.d_h_fin + (size_t)k * H;
                const float* h_proj = hk;
                if (D.has_corr) {
                    gx::dfly2::k_dfly2_nc_concat2_rmsnorm<<<2, 256, 0, E.st[0]>>>(
                        hk, D.corr_hnorm, D.d_emb_prev, D.corr_enorm, H, D.cfg.rms_norm_eps, D.d_z2);
                    gx_df2::launch_gemm(D.corr_gate, D.d_z2, D.d_gate, 1, E.st[0]);
                    gx_df2::launch_gemm(D.corr_up,   D.d_z2, D.d_up,   1, E.st[0]);
                    gx_df2::k_df2_silu_mul<<<dim3((unsigned)((CI + 255) >> 8), 1u), 256, 0, E.st[0]>>>(
                        D.d_gate, D.d_up, D.d_mid, CI);
                    gx_df2::launch_gemm(D.corr_down, D.d_mid, D.d_o, 1, E.st[0]);
                    GXH(hipMemcpyAsync(D.d_h_corr, hk, (size_t)H * sizeof(float), hipMemcpyDeviceToDevice, E.st[0]));
                    gx::nemochonk::k_nc_vec_add_inplace<<<(unsigned)((H + 255) >> 8), 256, 0, E.st[0]>>>(D.d_h_corr, D.d_o, H);
                    h_proj = D.d_h_corr;
                }
                const int32_t yk = project_and_pick(h_proj, pos + k);
                ver_toks[(size_t)k] = yk;
                ++n_drafted;
                if (k < k_run) {
                    GXH(hipSetDevice(D.dev));
                    dfly2_dequant_emb(E, D, (int64_t)yk, D.h_emb_pin);
                    GXH(hipMemcpyAsync(D.d_emb_prev, D.h_emb_pin, (size_t)H * sizeof(float), hipMemcpyHostToDevice, E.st[0]));
                }
            }
            s.draft_ms += std::chrono::duration<double, std::milli>(now() - t_d0).count();

            // 6. Lossless Target Batch Verify (GPU topk/argmax, 0 full-vocab D2H!) + Unconditional 0-ULP GDP Rollback
            const auto t_v0 = now();
            const int T_ver = n_drafted + 1;
            if (!run_batch(E, ver_toks.data(), T_ver, pos, nullptr, nullptr)) return false;
            int v_off[2] = {0, 0};
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                const auto& NC = gx::nemochonk::nc_ctx(r).h_dev;
                const int rloc = (NC.head_row_cnt > 0) ? NC.head_row_cnt : engine_head_rows_loc(E, r);
                v_off[r] = (NC.head_row_cnt > 0) ? NC.head_row_off : engine_head_row_off(E, r);
                launch_pick_rows(r, E.c[r].bs.logits_loc, rloc, v_off[r], T_ver, pos + 1);
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            s.verify_ms += std::chrono::duration<double, std::milli>(now() - t_v0).count();

            int a = 0;
            int32_t next_tok = 0;
            for (int j = 0; j < T_ver; ++j) {
                const int32_t tgt = resolve_picked_row(j, pos + j + 1, v_off);
                ++a;
                next_tok = tgt;
                if (j < n_drafted && tgt == (int32_t)ver_toks[(size_t)(j + 1)]) {
                    out->push_back(tgt);
                    if ((int)out->size() >= ngen) break;
                } else {
                    if ((int)out->size() < ngen) out->push_back(tgt);
                    break;
                }
            }

            const auto t_r0 = now();
            // ALWAYS run nc_rollback_single(r, a) even when a == T_ver so D.gdp_conv is updated!
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                gx::nemochonk::nc_rollback_single(r, a, E.st[r]);
                GXH(hipMemcpyAsync(E.c[r].P.R, E.c[r].bs.R + (size_t)(a - 1) * (size_t)tp2::kD,
                                   (size_t)tp2::kD * sizeof(float), hipMemcpyDeviceToDevice, E.st[r]));
            }
            for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
                GXH(hipSetDevice(E.c[r].dev));
                GXH(hipStreamSynchronize(E.st[r]));
            }
            E.hist.resize((size_t)pos);
            for (int j = 0; j < a; ++j) E.hist.push_back(ver_toks[(size_t)j]);
            pos += a;
            set_pos(E, pos);
            s.rollback_ms += std::chrono::duration<double, std::milli>(now() - t_r0).count();

            s.win += 1;
            s.drafted += n_drafted;
            s.accepted += a;
            cur_tok = next_tok;
        }
        if ((int)out->size() > ngen) out->resize((size_t)ngen);
        if (st) *st = s;
        return true;
    }
#endif
    (void)E; (void)prompt; (void)ngen; (void)K; (void)st;
    return false;
}

}  // namespace df2
