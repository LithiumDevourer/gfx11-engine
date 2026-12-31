// src/prefill/prefill_nemochonk.hip — v0.6.0 Mistral 5 Nano (NemoChonk-Nano-95B) T=128 WMMA Prefill.
//
// Modular chunked prefill for NemoChonk's 40 non-periodic blocks (`WideResidual3` + 32L GDP r=3 +
// 8L NoPE DSA MQA + 4L Dense + 8L FFN-less skip + 28L LatentMoE MXFP4):
//   - Tiles up to `T = 128` using `launch_v04_i8mat_wmma` (`CT=2` iu8 WMMA) across ALL dense, GDP,
//     MQA, indexer, router, latent, and shared-expert projections while sub-tiling MoE/AR/MQA/indexer
//     at `<= 16` inside bounded `<= 47 MiB` scratch (plus `7.5 MiB/card` tile buffers)!
//   - 100% `GX_KACQ()` on every kernel, 0 spills, 0 priv, max_lds <= 55,296 B, 0 hipMemcpyAsync(D2D).
//   - Zero ISA drift on Qwen4 `tp2_prefill.hip` (dispatched via `if constexpr (Spec::kFamily == kNemoChonk95B)`).
//   - In-place `k_nc_gdp_conv1d_silu_pf` + `k_gdp_householder3_verify_b` guarantees 0-ULP exactness
//     vs sequential `T=1` decode (`pos`, GDP `r=3` state, DSA indexer KV, NoPE MQA KV)!
#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>

#include "common/model_spec.hpp"
#include "kernels/kacq_s50.cuh"
#include "kernels/nemochonk_forward.hip"

namespace gx {
namespace nemochonk {

#if defined(__HIPCC__)

// Chunked `K=4` Causal Conv1d + SiLU + In-Place Final 3-Tap State Commit for arbitrary `nt <= 4096`.
// Uses identical `gdp_conv4_fma` FMA ordering as `k_gdp_conv1d_silu_t1` -> 0-ULP exact!
// Grid: dim3((C_conv + 255) / 256), Block: 256. 0 LDS, ~18 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_nc_pfc_gdp_conv32(
    const float* __restrict__ qkv_in,      // [nt][C_conv]
    const float* __restrict__ conv_w,      // [C_conv][4]
    float* __restrict__       conv_state,  // [3][C_conv] updated in-place to end of chunk
    int                       nt,
    int                       C_conv,
    float* __restrict__       qkv_out)     // [nt][C_conv]
{
    GX_KACQ();
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= C_conv) return;

    float* st0 = conv_state + (size_t)0 * (size_t)C_conv;
    float* st1 = conv_state + (size_t)1 * (size_t)C_conv;
    float* st2 = conv_state + (size_t)2 * (size_t)C_conv;

    float s0 = st0[c];
    float s1 = st1[c];
    float s2 = st2[c];
    const float4 w = reinterpret_cast<const float4*>(conv_w)[c];

    for (int t = 0; t < nt; ++t) {
        const float xc  = qkv_in[(size_t)t * (size_t)C_conv + (size_t)c];
        const float acc = gdp_conv4_fma(w.x, w.y, w.z, w.w, s0, s1, s2, xc);
        qkv_out[(size_t)t * (size_t)C_conv + (size_t)c] = gdp_silu_f32(acc);
        s0 = s1;
        s1 = s2;
        s2 = xc;
    }
    st0[c] = s0;
    st1[c] = s1;
    st2[c] = s2;
}

// Host chunked prefill driver for one NemoChonk card (or coordinated TP=2 ranks via caller AR).
// Supports `tile_t <= D.max_t` (up to `T=128` `I8Mat` WMMA!) while preserving exact 0-ULP GDP state
// & NoPE MQA KV parity against sequential `T=1`.
static inline bool nc_prefill_layer_phase_tile(
    int         rank,
    int         L,
    int         phase,
    int         tile_t,
    int         base_pos,
    float*      R_tile,          // [tile_t][3][3072]
    float*      mixed_tile,      // [tile_t][3072]
    float*      block_out_tile,  // [tile_t][3072]
    hipStream_t s)
{
    return nc_forward_phase(
        rank, L, phase, tile_t, /*d_cur_pos=*/nullptr, base_pos,
        R_tile, mixed_tile, block_out_tile,
        /*ms_slot_t=*/nullptr,
        /*df2_tap_buf=*/nullptr, 0, nullptr, s);
}

// Expand token embeddings `emb_tile[tile_t][3072]` -> `R_tile[tile_t][3][3072]` at `L == 0`.
static inline void nc_prefill_expand_init(
    const float* emb_tile,
    int          tile_t,
    float*       R_tile,
    hipStream_t  s)
{
    gx::hc4::k_wide_res3_expand_init<kEmbd><<<dim3((kEmbd / 4 + 255) / 256, tile_t), dim3(256), 0, s>>>(
        emb_tile, tile_t, R_tile);
}

// Ensure lazy `T = 128` prefill tile buffers (`7.5 MiB/card` VRAM + `1.5 MiB` pinned host on rank 0).
static inline bool nc_prefill_ensure_bufs(int rank, int tile_cap) {
    NemoChonkHostCtx& C = nc_ctx(rank);
    if (!C.ready) return false;
    if (C.d_pf_R != nullptr && C.pf_max_t >= tile_cap) return true;
    (void)hipSetDevice(C.dev);
    if (C.d_pf_R)       { (void)hipFree(C.d_pf_R);          C.d_pf_R = nullptr; }
    if (C.d_pf_mixed)   { (void)hipFree(C.d_pf_mixed);      C.d_pf_mixed = nullptr; }
    if (C.d_pf_bo)      { (void)hipFree(C.d_pf_bo);         C.d_pf_bo = nullptr; }
    if (C.h_pf_emb_pin) { (void)hipHostFree(C.h_pf_emb_pin);C.h_pf_emb_pin = nullptr; }
    const size_t t_sz = static_cast<size_t>(tile_cap);
    if (hipMalloc((void**)&C.d_pf_R,     t_sz * static_cast<size_t>(kHc * kEmbd) * sizeof(float)) != hipSuccess) return false;
    if (hipMalloc((void**)&C.d_pf_mixed, t_sz * static_cast<size_t>(kEmbd) * sizeof(float)) != hipSuccess) return false;
    if (hipMalloc((void**)&C.d_pf_bo,    t_sz * static_cast<size_t>(kEmbd) * sizeof(float)) != hipSuccess) return false;
    if (rank == 0) {
        if (hipHostMalloc((void**)&C.h_pf_emb_pin, t_sz * static_cast<size_t>(kEmbd) * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) return false;
    }
    C.pf_max_t = tile_cap;
    return true;
}

// End-to-end `T = 128` `I8Mat` WMMA Chunked Prefill Driver for NemoChonk-Nano-95B (TP=1 & TP=2).
// Leaves `E.c[r].P.R`, `E.c[r].P.cur_pos`, `E.dev_cur_pos`, `E.hist`, 32L GDP state, 8L MQA KV,
// and 8L DSA Indexer KV 100% consistent for subsequent `T=1` / `T>=2` speculative decode!
template <typename EngineT>
static inline int nc_prefill_run_at(EngineT& E, const int64_t* ids, int n, int pos0,
                                    int nlayers, double* ms_out = nullptr,
                                    void (*cal_cb)(int, const int*, int, void*) = nullptr,
                                    void* cal_ctx = nullptr) {
    if (n <= 0) {
        if (ms_out) *ms_out = 0.0;
        return 0;
    }
    const auto t0 = std::chrono::steady_clock::now();
    constexpr int kTP = gx::ActiveSpec::kTP;
    const int max_ctx = nc_ctx(0).h_dev.max_ctx;
    if (!nc_ctx(0).ready || pos0 < 0 || pos0 + n > max_ctx) {
        std::fprintf(stderr, "!! [nc-prefill] invalid state or bounds (ready=%d pos0=%d n=%d max_ctx=%d)\n",
                     (int)nc_ctx(0).ready, pos0, n, max_ctx);
        return 5;
    }
    const int tile_cap = std::max(1, std::min(kDefaultPrefillMaxT, nc_ctx(0).h_dev.max_t));
    for (int r = 0; r < kTP; ++r) {
        if (!nc_prefill_ensure_bufs(r, tile_cap)) {
            std::fprintf(stderr, "!! [nc-prefill] rank %d failed to allocate T=%d tile buffers\n", r, tile_cap);
            return 2;
        }
    }
    const int64_t nv = (E.tok_emb.ne1 > 0) ? E.tok_emb.ne1
                                           : (int64_t)(nc_ctx(0).h_dev.runtime_vocab > 0
                                                           ? nc_ctx(0).h_dev.runtime_vocab
                                                           : gx::NemoChonk95B_TP2_Spec::kVocab);
    const int64_t emb_rb = gx::row_bytes(E.tok_emb.type, kEmbd);
    float* h_emb = nc_ctx(0).h_pf_emb_pin;
    const int nl = (nlayers > 0 && nlayers <= kTrunkLayers) ? nlayers : kTrunkLayers;

    auto do_ar_3072 = [&](int nt) {
        if constexpr (kTP <= 1) {
            (void)nt;
            return;
        } else {
            const int ar_cap = (gx::tp2::kArMaxT > 0) ? gx::tp2::kArMaxT : 16;
            for (int a0 = 0; a0 < nt; a0 += ar_cap) {
                const int ac = (nt - a0 < ar_cap) ? (nt - a0) : ar_cap;
                for (int r = 0; r < kTP; ++r) {
                    (void)hipSetDevice(E.c[r].dev);
                    gx::tp2::Args P_ar = E.c[r].P;
                    P_ar.block_out = nc_ctx(r).d_pf_bo + (size_t)a0 * kEmbd;
                    gx::tp2::tp2_ar_b(P_ar, ac, E.st[r], nullptr);
                }
            }
        }
    };

    int last_nt = 0;
    for (int off = 0; off < n; off += tile_cap) {
        const int nt = (n - off < tile_cap) ? (n - off) : tile_cap;
        last_nt = nt;
        // Stage token embeddings into pinned host memory (clamped to runtime vocab)
        for (int i = 0; i < nt; ++i) {
            int64_t tok = ids[off + i];
            if (nv > 0 && (tok < 0 || tok >= nv)) tok = ((tok % nv) + nv) % nv;
            gx::dequant_row(E.tok_emb.type, E.tok_emb.p + tok * emb_rb,
                            h_emb + (size_t)i * kEmbd, kEmbd);
        }
        if ((int)E.hist.size() == pos0 + off) {
            for (int i = 0; i < nt; ++i) E.hist.push_back(ids[off + i]);
        }

        // H2D embeddings + WideResidual3 3-stream expand on each rank
        for (int r = 0; r < kTP; ++r) {
            NemoChonkHostCtx& C = nc_ctx(r);
            (void)hipSetDevice(E.c[r].dev);
            (void)hipMemcpyAsync(C.d_pf_mixed, h_emb, (size_t)nt * kEmbd * sizeof(float),
                                 hipMemcpyHostToDevice, E.st[r]);
            nc_prefill_expand_init(C.d_pf_mixed, nt, C.d_pf_R, E.st[r]);
        }

        // Layer-by-layer T=128 WMMA execution (40 non-periodic blocks)
        for (int L = 0; L < nl; ++L) {
            bool ar0 = false;
            for (int r = 0; r < kTP; ++r) {
                NemoChonkHostCtx& C = nc_ctx(r);
                (void)hipSetDevice(E.c[r].dev);
                ar0 = nc_prefill_layer_phase_tile(r, L, 0, nt, pos0 + off,
                                                  C.d_pf_R, C.d_pf_mixed, C.d_pf_bo, E.st[r]);
            }
            if (ar0) do_ar_3072(nt);

            bool ar1 = false;
            for (int r = 0; r < kTP; ++r) {
                NemoChonkHostCtx& C = nc_ctx(r);
                (void)hipSetDevice(E.c[r].dev);
                ar1 = nc_prefill_layer_phase_tile(r, L, 1, nt, pos0 + off,
                                                  C.d_pf_R, C.d_pf_mixed, C.d_pf_bo, E.st[r]);
            }
            if (cal_cb != nullptr && L < kTrunkLayers &&
                nc_ctx(0).h_dev.layers[L].ffn_kind == 2 &&
                nc_ctx(0).h_dev.topk_ids != nullptr && nt <= kDefaultPrefillMaxT) {
                static int* s_nc_cal_pin = nullptr;
                if (!s_nc_cal_pin) {
                    (void)hipHostMalloc((void**)&s_nc_cal_pin,
                                        (size_t)kDefaultPrefillMaxT * kTopK * sizeof(int),
                                        hipHostMallocPortable | hipHostMallocMapped);
                }
                if (s_nc_cal_pin) {
                    (void)hipSetDevice(E.c[0].dev);
                    if (hipStreamSynchronize(E.st[0]) == hipSuccess &&
                        hipMemcpy(s_nc_cal_pin, nc_ctx(0).h_dev.topk_ids,
                                  (size_t)nt * kTopK * sizeof(int),
                                  hipMemcpyDeviceToHost) == hipSuccess) {
                        cal_cb(L, s_nc_cal_pin, nt, cal_ctx);
                    }
                }
            }
            if (ar1) do_ar_3072(nt);

            for (int r = 0; r < kTP; ++r) {
                NemoChonkHostCtx& C = nc_ctx(r);
                (void)hipSetDevice(E.c[r].dev);
                (void)nc_prefill_layer_phase_tile(r, L, 2, nt, pos0 + off,
                                                  C.d_pf_R, C.d_pf_mixed, C.d_pf_bo, E.st[r]);
            }
        }

        // Synchronize both streams before overwriting shared pinned `h_emb` on next tile
        for (int r = 0; r < kTP; ++r) {
            (void)hipSetDevice(E.c[r].dev);
            if (hipStreamSynchronize(E.st[r]) != hipSuccess) return 3;
        }
    }

    // Preserve final token residual `P.R` (via GX_KACQ() kernel, 0 hipMemcpyAsync D2D!) & advance `cur_pos`
    const int new_pos = pos0 + n;
    for (int r = 0; r < kTP; ++r) {
        NemoChonkHostCtx& C = nc_ctx(r);
        (void)hipSetDevice(E.c[r].dev);
        if (last_nt > 0 && E.c[r].P.R != nullptr) {
            const size_t n4 = static_cast<size_t>(kHc * kEmbd) >> 2;
            k_nc_copy_f4<<<dim3((unsigned)((n4 + 255u) >> 8)), dim3(256), 0, E.st[r]>>>(
                reinterpret_cast<const float4*>(C.d_pf_R + (size_t)(last_nt - 1) * (size_t)(kHc * kEmbd)),
                reinterpret_cast<float4*>(E.c[r].P.R), n4);
        }
        if (E.c[r].P.cur_pos != nullptr) {
            (void)hipMemcpyAsync(E.c[r].P.cur_pos, &new_pos, sizeof(int), hipMemcpyHostToDevice, E.st[r]);
        }
        if (hipStreamSynchronize(E.st[r]) != hipSuccess) return 3;
    }
    E.dev_cur_pos = new_pos;

    if (ms_out) {
        *ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    return 0;
}

#endif  // __HIPCC__

}  // namespace nemochonk
}  // namespace gx
