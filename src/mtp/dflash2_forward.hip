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
#include "mtp/ngram_draft.hpp"

namespace df2 {

namespace tp2 = gx::tp2;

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
    for (int t = 0; t < TB; ++t) {
        gx::gemv_quant(P0.head_type, P0.head_rows, x_in + (size_t)t * tp2::kEmbd,
                       logits_out + (size_t)t * tp2::kHeadRowsLoc, tp2::kHeadRowsLoc, tp2::kEmbd, 0, s);
    }
}

static inline void launch_df2_head(const tp2::Args& P0, const float* x_in, int nrows,
                                   const int32_t* d_local_ids, int M_out,
                                   float* logits_out, int8_t* d_xq, float* d_xsc, hipStream_t s) {
    if (M_out <= 0 || nrows <= 0) return;
    switch (nrows) {
        case 1: launch_head_tb<1>(P0, x_in, d_local_ids, M_out, logits_out, d_xq, d_xsc, s); break;
        case 2: launch_head_tb<2>(P0, x_in, d_local_ids, M_out, logits_out, d_xq, d_xsc, s); break;
        case 3: launch_head_tb<3>(P0, x_in, d_local_ids, M_out, logits_out, d_xq, d_xsc, s); break;
        case 4: launch_head_tb<4>(P0, x_in, d_local_ids, M_out, logits_out, d_xq, d_xsc, s); break;
        case 5: launch_head_tb<5>(P0, x_in, d_local_ids, M_out, logits_out, d_xq, d_xsc, s); break;
        case 6: launch_head_tb<6>(P0, x_in, d_local_ids, M_out, logits_out, d_xq, d_xsc, s); break;
        case 7: launch_head_tb<7>(P0, x_in, d_local_ids, M_out, logits_out, d_xq, d_xsc, s); break;
        default: break;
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

    // EVICT cost model + SAM ngram drafter + Stage 4 (v0.2.0) 0-ULP exact burst arena
    mtp::EvictCost evict;
    mtp::NgramDrafter ngram;
    tp2::burst_ex::BurstCtx burst;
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
    }
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        (void)hipSetDevice(E.c[r].dev);
        if (D.d_vscan[r]) { (void)hipFree(D.d_vscan[r]); D.d_vscan[r] = nullptr; }
        if (D.h_vfold[r]) { (void)hipHostFree(D.h_vfold[r]); D.h_vfold[r] = nullptr; }
        if (D.h_tval_pin[r]) { (void)hipHostFree(D.h_tval_pin[r]); D.h_tval_pin[r] = nullptr; }
        if (D.h_tid_pin[r]) { (void)hipHostFree(D.h_tid_pin[r]); D.h_tid_pin[r] = nullptr; }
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
    if (D.h_head_bq_pin) { (void)hipHostFree(D.h_head_bq_pin); D.h_head_bq_pin = nullptr; }
    if (D.h_emb0_pin) { (void)hipHostFree(D.h_emb0_pin); D.h_emb0_pin = nullptr; }
    if (D.h_out_pin) { (void)hipHostFree(D.h_out_pin); D.h_out_pin = nullptr; }
    tp2::burst_ex::burst_free(D.burst);
    D.mod.free_all();
    D.prewarmed_max_df2 = 0;
    D.prewarmed_use_dvocab = false;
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
    static const float def_v = (gx::ActiveSpec::kEmbd > 2048) ? 0.48f : 0.38f;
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
        const int lo = r * tp2::kHeadRowsLoc;
        const int hi = lo + tp2::kHeadRowsLoc;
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

static inline bool df2_init(Engine& E, DFlash2Ctx& D, const char* path, std::string* err) {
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

    int tap_bi = (C.H == 2048) ? 1 : 0;
    if (const char* et = std::getenv("GX_DF2_TAP_MODE"); et != nullptr)
        tap_bi = (std::atoi(et) != 0) ? 1 : 0;
    E.c[0].P.df2_tap = D.d_tap_t1;
    E.c[0].P.df2_n_taps = C.n_taps;
    E.c[0].P.df2_tap_block_input = tap_bi;
    for (int i = 0; i < 8; ++i)
        E.c[0].P.df2_tap_entry[i] = (i < C.n_taps) ? (C.taps[i] + 1) : -1;
    E.c[0].bs.df2_tap = D.d_tap_bt;
    GXH(hipEventCreateWithFlags(&D.ev_out_ready, hipEventDisableTiming));
    // §50.4 Phase B.3: On QFN (kEmbd > 2048, --cpu-moe-cold), omit separate D.ctx_st so Card 0
    // stays <= 4 streams (<= GPU_MAX_HW_QUEUES), preventing ROCm 10.2 HW-queue rotation that broke
    // Card-0 OwnDispatch capture (STAYS=14 -> 0, saving ~5.9 ms/win vs ~0.04 ms ingest overlap).
    if constexpr (gx::ActiveSpec::kEmbd <= 2048) {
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
    }

    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        GXH(hipSetDevice(E.c[r].dev));
        GXH(hipMalloc((void**)&D.d_vscan[r], (size_t)tp2::kMaxT * 2u * sizeof(float)));
        GXH(hipHostMalloc((void**)&D.h_vfold[r], (size_t)tp2::kMaxT * 2u * sizeof(float),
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
        const int hr_def = (gx::ActiveSpec::kEmbd > 2048) ? 102400 : 152064;
        const int hr = (ehr != nullptr) ? std::atoi(ehr) : hr_def;
        const int full_v = gx::ActiveSpec::kTP * tp2::kHeadRowsLoc;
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
        if constexpr (gx::ActiveSpec::kTP > 1 && gx::ActiveSpec::kEmbd <= 2048) {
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
        if (df2_s50::df2_head_split_on() && !D.use_dvocab && D.prefix_rows >= 16 &&
            D.prefix_rows < 2 * tp2::kHeadRowsLoc && E.c[0].P.head_rows != nullptr &&
            (hty_s == gx::kT_Q6_K || hty_s == gx::kT_Q8_0 || hty_s == gx::kT_Q5_K || hty_s == gx::kT_Q4_K)) {
            // Asymmetric split: 56%/44% on 35B, 51%/49% on QFN (wider K=2560 head) -> 0 select spin!
            const int split_pct = (gx::ActiveSpec::kEmbd > 2048) ? 51 : 56;
            int split = ((D.prefix_rows * split_pct) / 100) & ~7;
            if (split > tp2::kHeadRowsLoc) split = tp2::kHeadRowsLoc;
            const int c1_rows = D.prefix_rows - split;
            const size_t rb = (size_t)gx::row_bytes(hty_s, tp2::kEmbd);
            const size_t c1_bytes = (size_t)c1_rows * rb;
            const int n_from_c0 = (split < tp2::kHeadRowsLoc) ? std::min(c1_rows, tp2::kHeadRowsLoc - split) : 0;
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
    std::printf("  dflash2 loaded: %s | H=%d L=%d NH=%d NKV=%d win=%d causal=%d tap=%s q8=%d pref=%d gsel=%d hsplit=%d conf=%.2f taps=[",
                path, C.H, C.L, C.NH, C.NKV, C.win, C.is_causal ? 1 : 0,
                E.c[0].P.df2_tap_block_input ? "block-input" : "output",
                D.mod.s50_q8_ready ? 1 : 0, D.prefix_rows,
                (D.d_sel_pred_cb != nullptr) ? 1 : 0, D.head_pref_split,
                (double)df2_conf_thresh());
    for (int i = 0; i < C.n_taps; ++i) std::printf("%s%d", i ? "," : "", C.taps[i]);
    std::printf("] -> entry=[");
    for (int i = 0; i < C.n_taps; ++i) std::printf("%s%d", i ? "," : "", C.taps[i] + 1);
    std::printf("] | VRAM c0=%.1f MiB c1=%.1f MiB (selector in host RAM)\n",
                (double)D.vram_c0 / (1024.0 * 1024.0), (double)D.vram_c1 / (1024.0 * 1024.0));
    return true;
}

// ============================================================================
// One Parallel DFlash-2 Draft Pass: generates `n_draft = B - 1` tokens + probs
// ============================================================================
static inline bool df2_draft_block(Engine& E, DFlash2Ctx& D, int32_t anchor, int pos_anchor,
                                   int n_draft, int32_t* out_drafts, float* out_probs) {
    const auto& C = D.mod.cfg;
    const int B = n_draft + 1;
    const int64_t emb_rb = gx::row_bytes(E.tok_emb.type, tp2::kEmbd);
    gx::dequant_row(E.tok_emb.type, E.tok_emb.p + (int64_t)anchor * emb_rb, D.h_emb0_pin, tp2::kEmbd);

    // 1. Determine per-card draft head rows (2-card 62K+62K split prefix on TP=2; adaptive 98K on TP=1)
    const float* d_out1_c0 = D.mod.d_out + (size_t)C.H;
    int m0 = D.use_dvocab ? D.dv_n[0] : tp2::kHeadRowsLoc;
    int m1 = (gx::ActiveSpec::kTP > 1) ? (D.use_dvocab ? D.dv_n[1] : tp2::kHeadRowsLoc) : 0;
    const uint8_t* W1_head = (gx::ActiveSpec::kTP > 1)
                                 ? ((D.use_dvocab && D.d_dv_w_c1 != nullptr)
                                        ? D.d_dv_w_c1
                                        : (const uint8_t*)E.c[1].P.head_rows)
                                 : nullptr;
    int base1_head = tp2::kHeadRowsLoc;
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
            m0 = std::min(D.prefix_rows, tp2::kHeadRowsLoc);
            m1 = (gx::ActiveSpec::kTP > 1) ? std::max(0, D.prefix_rows - tp2::kHeadRowsLoc) : 0;
        }
        pref_idx = 1;
    }

    const uint32_t hty = E.c[0].P.head_type;
    const bool use_s50_head = df2_s50::df2_s50_on() && n_draft <= 15 &&
                              (hty == gx::kT_Q6_K || hty == gx::kT_Q8_0 ||
                               hty == gx::kT_Q5_K || hty == gx::kT_Q4_K);
    const bool use_peer_graph = use_s50_head && df2_s50::df2_peer_graph_on() && !D.use_dvocab &&
                                D.h_peer != nullptr && D.d_peer[0] != nullptr &&
                                D.mod.s50_q8_ready && D.mod.d_emb0_map != nullptr &&
                                D.mod.d_mask_rows_ref != nullptr && D.mod.d_s_map != nullptr &&
                                C.rank <= 512;
    const bool use_gpu_sel = use_peer_graph && D.d_sel_pred_cb != nullptr &&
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
                const int n_u4 = n_draft * (tp2::kEmbd >> 5) * (int)(sizeof(df2_s50::HeadQ8Blk) / 16u);
                df2_s50::k_df2_peer_wait_s50<<<1, 32, 0, E.st[1]>>>(&D.d_peer[1]->flag_bq, &D.d_peer[1]->err_c1);
                df2_s50::k_df2_copy_u4_s50<<<(n_u4 + 255) >> 8, 256, 0, E.st[1]>>>(
                    (const uint4*)D.d_peer[1]->bq, (uint4*)D.d_head_bq[1], n_u4);
                df2_s50::launch_head_kq_s50(E.c[1].P.head_type, W1_head,
                                            D.d_head_bq[1], nullptr,
                                            E.c[1].bs.logits_loc, m1, tp2::kEmbd, n_draft, E.st[1]);
                gx_df2::k_df2_topk16_s1<<<dim3((unsigned)gx_df2::kTopKBlk, (unsigned)n_draft), 256, 0, E.st[1]>>>(
                    E.c[1].bs.logits_loc, m1, base1_head,
                    nullptr, D.d_tk_v1_c1, D.d_tk_i1_c1);
                gx_df2::k_df2_topk16_s2<<<n_draft, 256, 0, E.st[1]>>>(
                    D.d_tk_v1_c1, D.d_tk_i1_c1, gx_df2::kTopKBlk * 16, D.d_tk_v2_c1, D.d_tk_i2_c1);
                df2_s50::k_df2_peer_pub_topk_s50<<<1, 256, 0, E.st[1]>>>(
                    D.d_tk_v2_c1, D.d_tk_i2_c1, D.d_peer[1]->tk_val, D.d_peer[1]->tk_id,
                    &D.d_peer[1]->flag_tk, n_draft * 16);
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
                    df2_s50::launch_head_kq_s50(hty, (const uint8_t*)E.c[0].P.head_rows, D.d_head_bq[0],
                                                nullptr, E.c[0].bs.logits_loc, m0, tp2::kEmbd, n_draft, E.st[0]);
                    D.mod.extract_topk16(E.c[0].bs.logits_loc, n_draft, m0, 0, E.st[0], nullptr);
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
                } else {
                    df2_s50::k_df2_pub_c0_s50<<<1, 256, 0, E.st[0]>>>(
                        (m0 > 0) ? D.mod.d_tk_v2 : nullptr, (m0 > 0) ? D.mod.d_tk_i2 : nullptr,
                        D.mod.d_hp, D.d_peer[0]->c0_tk_val, D.d_peer[0]->c0_tk_id, D.d_peer[0]->c0_hp,
                        n_draft * 16, n_draft * C.rank);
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
            if (use_gpu_sel) {
                const bool ud = g_dice_cfg.is_stochastic() && gx_dice::dice_drafter_enabled();
                D.h_peer->sel_ctrl.anchor = anchor;
                D.h_peer->sel_ctrl.pos_anchor = pos_anchor;
                D.h_peer->sel_ctrl.use_dice = ud ? 1 : 0;
                D.h_peer->sel_ctrl.dice_seed = g_dice_cfg.seed;
                D.h_peer->sel_ctrl.temp = g_dice_cfg.temp;
                D.h_peer->sel_ctrl.alpha = gx_dice::dice_alpha_cfg();
                D.h_peer->sel_ctrl.inv_sig = 1.0f / gx_dice::dice_sigma_cfg(g_dice_cfg.temp);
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
                const volatile uint32_t* fdone = (const volatile uint32_t*)&D.h_peer->flag_done;
                bool spun_ok = false;
                const auto t_sp0 = std::chrono::steady_clock::now();
                for (uint32_t it = 0;; ++it) {
                    if (*fdone != 0u) { spun_ok = true; break; }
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
                    out_drafts[i] = D.h_peer->out_tok[i];
                    out_probs[i]  = D.h_peer->out_prob[i];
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
                df2_s50::launch_head_kq_s50(hty, (const uint8_t*)E.c[0].P.head_rows, D.d_head_bq[0],
                                            D.use_dvocab ? D.d_dv_local[0] : nullptr,
                                            E.c[0].bs.logits_loc, m0, tp2::kEmbd, n_draft, E.st[0]);
                D.mod.extract_topk16(E.c[0].bs.logits_loc, n_draft, m0, 0, E.st[0],
                                     D.use_dvocab ? D.d_dv_global[0] : nullptr);
                GXH(hipMemcpyAsync(D.h_tval_pin[0], D.mod.d_tk_v2, (size_t)n_draft * 16u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[0]));
                GXH(hipMemcpyAsync(D.h_tid_pin[0], D.mod.d_tk_i2, (size_t)n_draft * 16u * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[0]));
            }
            GXH(hipMemcpyAsync(D.mod.h_hp_pin, D.mod.d_hp, (size_t)n_draft * (size_t)C.rank * sizeof(float),
                               hipMemcpyDeviceToHost, E.st[0]));
            if (m1 > 0) {
                GXH(hipEventSynchronize(D.ev_out_ready));
                GXH(hipSetDevice(E.c[1].dev));
                GXH(hipMemcpyAsync(D.d_head_bq[1], D.h_head_bq_pin, bq_bytes,
                                   hipMemcpyHostToDevice, E.st[1]));
                df2_s50::launch_head_kq_s50(E.c[1].P.head_type, W1_head,
                                            D.d_head_bq[1],
                                            (D.use_dvocab && !D.d_dv_w_c1) ? D.d_dv_local[1] : nullptr,
                                            E.c[1].bs.logits_loc, m1, tp2::kEmbd, n_draft, E.st[1]);
                gx_df2::k_df2_topk16_s1<<<dim3((unsigned)gx_df2::kTopKBlk, (unsigned)n_draft), 256, 0, E.st[1]>>>(
                    E.c[1].bs.logits_loc, m1, base1_head,
                    D.use_dvocab ? D.d_dv_global[1] : nullptr, D.d_tk_v1_c1, D.d_tk_i1_c1);
                gx_df2::k_df2_topk16_s2<<<n_draft, 256, 0, E.st[1]>>>(
                    D.d_tk_v1_c1, D.d_tk_i1_c1, gx_df2::kTopKBlk * 16, D.d_tk_v2_c1, D.d_tk_i2_c1);
                GXH(hipMemcpyAsync(D.h_tval_pin[1], D.d_tk_v2_c1, (size_t)n_draft * 16u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[1]));
                GXH(hipMemcpyAsync(D.h_tid_pin[1], D.d_tk_i2_c1, (size_t)n_draft * 16u * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[1]));
            }
        } else {
            if (m1 > 0) {
                GXH(hipMemcpyAsync(D.h_out_pin, d_out1_c0, (size_t)n_draft * (size_t)C.H * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[0]));
                GXH(hipEventRecord(D.ev_out_ready, E.st[0]));
            }
            if (m0 > 0) {
                launch_df2_head(E.c[0].P, d_out1_c0, n_draft,
                                D.use_dvocab ? D.d_dv_local[0] : nullptr, m0,
                                E.c[0].bs.logits_loc, D.d_head_xq[0], D.d_head_xsc[0], E.st[0]);
                D.mod.extract_topk16(E.c[0].bs.logits_loc, n_draft, m0, 0, E.st[0],
                                     D.use_dvocab ? D.d_dv_global[0] : nullptr);
                GXH(hipMemcpyAsync(D.h_tval_pin[0], D.mod.d_tk_v2, (size_t)n_draft * 16u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[0]));
                GXH(hipMemcpyAsync(D.h_tid_pin[0], D.mod.d_tk_i2, (size_t)n_draft * 16u * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[0]));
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
                launch_df2_head(P1_h, D.d_out_c1, n_draft,
                                (D.use_dvocab && !D.d_dv_w_c1) ? D.d_dv_local[1] : nullptr, m1,
                                E.c[1].bs.logits_loc, D.d_head_xq[1], D.d_head_xsc[1], E.st[1]);
                gx_df2::k_df2_topk16_s1<<<dim3((unsigned)gx_df2::kTopKBlk, (unsigned)n_draft), 256, 0, E.st[1]>>>(
                    E.c[1].bs.logits_loc, m1, base1_head,
                    D.use_dvocab ? D.d_dv_global[1] : nullptr, D.d_tk_v1_c1, D.d_tk_i1_c1);
                gx_df2::k_df2_topk16_s2<<<n_draft, 256, 0, E.st[1]>>>(
                    D.d_tk_v1_c1, D.d_tk_i1_c1, gx_df2::kTopKBlk * 16, D.d_tk_v2_c1, D.d_tk_i2_c1);
                GXH(hipMemcpyAsync(D.h_tval_pin[1], D.d_tk_v2_c1, (size_t)n_draft * 16u * sizeof(float),
                                   hipMemcpyDeviceToHost, E.st[1]));
                GXH(hipMemcpyAsync(D.h_tid_pin[1], D.d_tk_i2_c1, (size_t)n_draft * 16u * sizeof(int),
                                   hipMemcpyDeviceToHost, E.st[1]));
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
    const float* c0_tval = D.h_tval_pin[0];
    const int*   c0_tid  = D.h_tid_pin[0];
    const float* c0_hp   = D.mod.h_hp_pin;
    const float* c1_tval = D.h_tval_pin[1];
    const int*   c1_tid  = D.h_tid_pin[1];
    if (peer_graph_used) {
        const size_t ntk = (size_t)n_draft * 16u;
        std::memcpy(c0_tval_loc, D.h_peer->c0_tk_val, ntk * sizeof(float));
        std::memcpy(c0_tid_loc,  D.h_peer->c0_tk_id,  ntk * sizeof(int));
        std::memcpy(c0_hp_loc,   D.h_peer->c0_hp,     (size_t)n_draft * (size_t)C.rank * sizeof(float));
        c0_tval = c0_tval_loc; c0_tid = c0_tid_loc; c0_hp = c0_hp_loc;
        if (m1 > 0) {
            std::memcpy(c1_tval_loc, D.h_peer->tk_val, ntk * sizeof(float));
            std::memcpy(c1_tid_loc,  D.h_peer->tk_id,  ntk * sizeof(int));
            c1_tval = c1_tval_loc; c1_tid = c1_tid_loc;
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
    const int maxT = std::min(K + 1, tp2::kMaxT);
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
                    mtp::k_mtp_row_argmax<<<T, 256, 0, E.st[r]>>>(E.c[r].bs.logits_loc, tp2::kHeadRowsLoc, D.d_vscan[r]);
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
    const int df2_cap = df2_extrap_enabled() ? (gx_df2::kMaxBlock - 1)
                                             : std::min(gx_df2::kMaxBlock - 1, D.mod.cfg.block_size - 1);
    const int d_n = std::min(K, df2_cap);
    const int drep = use_graph ? 9 : 4;
    for (int rep = 0; rep < drep; ++rep) {
        const auto t0 = std::chrono::steady_clock::now();
        if (!df2_draft_block(E, D, (int32_t)kProfToks[4], 5, d_n, d_tmp, p_tmp)) return false;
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
    // Fast short-circuit (< 5 us) on subsequent --serve requests once all tapes are warmed:
    if (D.prewarmed_max_df2 >= cap_n && D.prewarmed_use_dvocab == D.use_dvocab) return true;

    const bool has_pref1 = (!D.use_dvocab && D.prefix_rows > 0);
    const int p_hi = has_pref1 ? 1 : 0;
    const uint32_t hty = E.c[0].P.head_type;
    const bool use_s50_head = df2_s50::df2_s50_on() &&
                              (hty == gx::kT_Q6_K || hty == gx::kT_Q8_0 ||
                               hty == gx::kT_Q5_K || hty == gx::kT_Q4_K);
    const bool use_peer_graph = use_s50_head && df2_s50::df2_peer_graph_on() && !D.use_dvocab &&
                                D.h_peer != nullptr && D.d_peer[0] != nullptr &&
                                D.mod.s50_q8_ready && D.mod.d_emb0_map != nullptr &&
                                D.mod.d_mask_rows_ref != nullptr && D.mod.d_s_map != nullptr &&
                                D.mod.cfg.rank <= 512;
    const bool od0_on = (E.od[0] && gx::own_dispatch_enabled());
    const bool ctx_graph_on = (D.mod.h_ctx_pos_pin != nullptr && D.mod.d_ctx_pos_map != nullptr &&
                               D.mod.d_ctx_pos != nullptr && df2_s50::df2_peer_graph_on());
    const int ctx_max = std::min((int)tp2::kMaxT, gx_df2::kMaxBlock);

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
                if (!df2_draft_block(E, D, 13, 5, n, d_tmp, p_tmp)) return false;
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
    const int max_sam = std::min(K, tp2::kMaxT - 1);
    const int df2_cap = df2_extrap_enabled() ? (gx_df2::kMaxBlock - 1)
                                             : std::min(gx_df2::kMaxBlock - 1, D.mod.cfg.block_size - 1);
    const int max_df2 = std::min(max_sam, df2_cap);
    const int max_draft = max_sam;
    if (max_draft < 1 || max_df2 < 1) return false;

    const bool use_graph = (std::getenv("GX_SPEC_NOGRAPH") == nullptr);
    const bool lazy = (std::getenv("GX_SPEC_NOLAZY") == nullptr);
    const bool use_evict = df2_evict_enabled();
    const bool use_evict_med = use_evict && mtp::spec_evict_med_on();
    const bool use_sam = df2_sam_enabled();
    const bool use_chain = use_sam && df2_sam_chain_enabled();
    const char* e_conf_ov = std::getenv("GX_DF2_CONF");
    const float conf_thr = (e_conf_ov != nullptr && e_conf_ov[0] != '\0')
        ? (float)std::atof(e_conf_ov)
        : ((gx::ActiveSpec::kEmbd > 2048) ? (pool_is_high_res() ? 0.48f : 0.52f) : 0.38f);

    const bool pre_chunk_pf = (g_prefill_chunk >= 32 && (int)prompt.size() >= 2 &&
                               std::getenv("GX_SPEC_NO_CHUNK_PF") == nullptr);
    if (pre_chunk_pf && !prefill::pfch::pf_is_preallocated(g_prefill_chunk) &&
        !std::getenv("GX_PF_NO_PREALLOC")) {
        prefill::pfch::pf_prealloc(E, g_prefill_chunk);
    }
    if (!snap_ensure(E, !lazy)) return false;
    if (use_graph && !spec_prewarm_graphs(E, max_draft, lazy)) return false;
    if (use_evict) {
        if (!D.evict.ready) pool_borrow_idle(E);
        if (!df2_profile_evict(E, D, max_draft, use_graph, lazy)) return false;
        if (pre_chunk_pf) pool_ovf_release(E);
    }
    if (use_graph && !df2_prewarm_drafter_graphs(E, D, max_df2, use_graph)) return false;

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
    D.high_pos[0] = -1000000; D.high_pos[1] = -1000000; D.high_pos[2] = -1000000;
    const int P = (int)prompt.size();
    for (int i = 0; i < P; ++i) {
        const int32_t pt = (int32_t)prompt[(size_t)i];
        D.ngram.push(pt);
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
    const int ec_maxT = std::min(max_draft + 1, tp2::kMaxT);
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

    std::vector<int64_t> toks((size_t)tp2::burst_ex::kBurstMaxT);
    const int max_pos = E.c[0].P.kv_i8 ? E.c[0].P.kv_max : tp2::kMaxPos;
    const bool filt_dice = g_dice_cfg.is_filtered();
    const bool pure_dice = g_dice_cfg.is_stochastic() && !filt_dice;
    const bool env_trace = (std::getenv("GX_DF2_TRACE") != nullptr);
    const bool burst_layers_ok = [&]() {
        for (int r = 0; r < gx::ActiveSpec::kTP; ++r)
            for (int L = 0; L < g_nlayers; ++L)
                if (!tp2::burst_ex::burst_layer_supported(E.c[r].lay_h[(size_t)L])) return false;
        return true;
    }();
    const bool burst_run_env = []() {
        const char* e = std::getenv("GX_BURST_RUN");
        return !(e && e[0] == '0');
    }();
    const bool burst_on = D.burst.ready && burst_is_enabled() && burst_run_env && use_sam && burst_layers_ok &&
                          !E.c[0].P.gdn_i8 && !tp2::bt_seq_mode() &&
                          !tp2::s50_fast::s50_q8moe_on<gx::ActiveSpec>() &&
                          !pool_det_adapt_on();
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
        out->push_back(tok);
        D.ngram.push(tok);
        df2_note_tok(D, tok, pos);
        if ((int)out->size() >= ngen) break;
        if (pos + 2 >= max_pos) {
            std::printf("!! df2_spec_decode: hit KV cap at pos %d\n", pos);
            return false;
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

        if (K_sam >= 1) {
            int32_t sam_d[tp2::burst_ex::kBurstMaxT] = {0};
            int sam_n = 0;
            const int K_q = std::max(K_sam, K_burst_try);
            const int mlen = use_sam ? D.ngram.query(K_q, sam_d, &sam_n) : 0;
            const bool sam_strong = (mlen >= 6 && sam_n >= 3) || (mlen >= 5 && sam_n >= 4);
            if (sam_strong) {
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
        if (D_run > 0 && gx::nvmemoe::nvme_dyn_spec_active()) {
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
            if (use_graph) { if (!run_token_graph(E, tok, pos, nullptr)) return false; }
            else { if (!run_token(E, tok, pos, false, nullptr)) return false; }
            pool_note_committed(E, 1, nullptr);
            tok_new = (int32_t)pick_tok_eval(E, pos + 1);
            const double w_t1 = lap();
            s.verify_ms += w_t1;
            if (use_evict_med && ec_live.ready && w_t1 > 0.5) {
                t1_ring[t1_cnt % 5] = w_t1;
                ++t1_cnt;
                if (t1_cnt >= 3) ec_live.t1_ms = mtp::evict_med5(t1_ring, t1_cnt);
            }
            GXH(hipSetDevice(E.c[0].dev));
            D.mod.ingest_context(D.d_tap_t1, 1, pos, E.st[0], use_graph, E.od[0].get());
            s.catch_ms += lap();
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
                    if (filt_dice) {
                        k_head_topk<<<cT, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
                            E.c[r].bs.logits_loc, tp2::kHeadRowsLoc,
                            g_topk_pin_b + (size_t)r * (size_t)tp2::kMaxT, 1.0f / g_dice_cfg.temp);
                    } else if (pure_dice) {
                        gx_dice::k_row_gumbel_argmax<<<cT, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, tp2::kHeadRowsLoc, r * tp2::kHeadRowsLoc,
                            g_dice_cfg.seed, pos + 1 + s0, 1.0f / g_dice_cfg.temp, D.d_vscan[r]);
                        GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)cT * 2u * sizeof(float),
                                           hipMemcpyDeviceToHost, E.st[r]));
                    } else {
                        mtp::k_mtp_row_argmax<<<cT, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, tp2::kHeadRowsLoc, D.d_vscan[r]);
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
                        const TkPin* b0 = (gx::ActiveSpec::kTP > 1) ? (g_topk_pin_b + tp2::kMaxT + lt) : a0;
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
                                ibuf[nc] = r * tp2::kHeadRowsLoc + p->idx[i];
                                ++nc;
                            }
                        }
                        vg[s0 + lt] = gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, g_dice_cfg, pos + 1 + s0 + lt);
                    }
                } else {
                    const float* vf0 = D.h_vfold[0];
                    const float* vf1 = D.h_vfold[1];
                    for (int lt = 0; lt < cT; ++lt) {
                        const int i0 = (int)vf0[lt * 2 + 1];
                        if constexpr (gx::ActiveSpec::kTP > 1) {
                            const float v0 = vf0[lt * 2 + 0];
                            const float v1 = vf1[lt * 2 + 0];
                            const int i1 = (int)vf1[lt * 2 + 1];
                            vg[s0 + lt] = (v1 > v0) ? (tp2::kHeadRowsLoc + i1) : i0;
                        } else {
                            vg[s0 + lt] = i0;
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
                df2_note_tok(D, acc_t, pos + i);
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
                    if (filt_dice) {
                        k_head_topk<<<T, 1024, 2 * 1024 * sizeof(float), E.st[r]>>>(
                            E.c[r].bs.logits_loc, tp2::kHeadRowsLoc,
                            g_topk_pin_b + (size_t)r * (size_t)tp2::kMaxT, 1.0f / g_dice_cfg.temp);
                    } else if (pure_dice) {
                        gx_dice::k_row_gumbel_argmax<<<T, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, tp2::kHeadRowsLoc, r * tp2::kHeadRowsLoc,
                            g_dice_cfg.seed, pos + 1, 1.0f / g_dice_cfg.temp, D.d_vscan[r]);
                        GXH(hipMemcpyAsync(D.h_vfold[r], D.d_vscan[r], (size_t)T * 2u * sizeof(float),
                                           hipMemcpyDeviceToHost, E.st[r]));
                    } else {
                        mtp::k_mtp_row_argmax<<<T, 256, 0, E.st[r]>>>(
                            E.c[r].bs.logits_loc, tp2::kHeadRowsLoc, D.d_vscan[r]);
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
                    const TkPin* b0 = (gx::ActiveSpec::kTP > 1) ? (g_topk_pin_b + tp2::kMaxT + t) : a0;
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
                            ibuf[nc] = r * tp2::kHeadRowsLoc + p->idx[i];
                            ++nc;
                        }
                    }
                    vg[t] = gx_dice::dice_select_topk(vbuf, ibuf, nc, mx, sum, g_dice_cfg, pos + 1 + t);
                }
            } else {
                const float* vf0 = fast_greedy_graph ? g_bvfold_pin[0] : D.h_vfold[0];
                const float* vf1 = fast_greedy_graph ? g_bvfold_pin[1] : D.h_vfold[1];
                for (int t = 0; t < T; ++t) {
                    const int i0 = (int)vf0[t * 2 + 1];
                    if constexpr (gx::ActiveSpec::kTP > 1) {
                        const float v0 = vf0[t * 2 + 0];
                        const float v1 = vf1[t * 2 + 0];
                        const int i1 = (int)vf1[t * 2 + 1];
                        vg[t] = (v1 > v0) ? (tp2::kHeadRowsLoc + i1) : i0;
                    } else {
                        vg[t] = i0;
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
                df2_note_tok(D, acc_t, pos + i);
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

}  // namespace df2
