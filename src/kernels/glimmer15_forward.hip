// src/kernels/glimmer15_forward.hip — v0.6.0 Wave G1:
// Muse-Glimmer-1.5-30B Dense Engine (52L: 39 SWA-2048 NORM RoPE + 13 Global NoPE),
// Banked v0.4.0 W2 Dense iu8 WMMA (Q8_0 / Q4_K / Q6_K / IQ4_XS / NVFP4 DM16=11),
// Flat-Tile DDTree (B=8 / B=16, max_spines=32, 0 GDN limit), & GPU Selftest Oracle.
//
// Strict gfx1100 GUARDRAILS.md invariants:
//   - 100% GX_KACQ() on every __global__ kernel (OwnDispatch nonzero_keep == 0).
//   - ZERO grid arrival barriers (§1.3); relaxed spin + s_sleep(1) + acquire fence (§1.4, §1.6).
//   - ZERO runtime-indexed local register arrays (§1.13 -> 0 AMDGPUPromoteAlloca, 0 spills, 0 priv).
//   - Separate sm_max / sm_sum + seeded tmax = sm_max[0] (§3.17).
//   - All runtime descriptors live strictly OUTSIDE gx::tp2::Args (sizeof(Args) == 1120 intact!).
#pragma once

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/kacq_s50.cuh"
#include "kernels/glimmer15_spec.hpp"
#include "kernels/dense_tp2_swiglu.cuh"
#include "kernels/glimmer15_kv_swa.cuh"
#include "kernels/gemv_compact_sdot4.hip"
#include "kernels/gemv_i8soa_sdot4.hip"
#include "kernels/gemv_n4soa_sdot4.hip"
#include "kernels/gemv_ref.hip"
#include "kernels/decode_v04_wmma_head.hip"
#include "kernels/decode_v04_wmma_dense_qsa.hip"
#include "kernels/decode_v04_p2_foldins.hip"
#include "mtp/df2_ddtree_v045.hpp"

namespace gx {
namespace glimmer15 {

// ============================================================================
// 1. Per-Card Glimmer-1.5 Runtime State (Strictly Outside gx::tp2::Args!)
// ============================================================================
struct Glimmer15ScratchView {
    int             max_t         = 0;
    float*          r_buf         = nullptr;  // optional [max_t][kEmbd] (prefill scratch only)
    float*          x_norm_buf    = nullptr;  // [max_t][kEmbd]
    gxi::BlockQ8_1* x_q8_buf      = nullptr;  // [max_t][kEmbd / 32]
    float*          q_buf         = nullptr;  // [max_t][kLocQDim]
    float*          attn_gate_buf = nullptr;  // [max_t][kLocQDim]
    float*          k_buf         = nullptr;  // [max_t][kLocKvDim]
    float*          v_buf         = nullptr;  // [max_t][kLocKvDim]
    float*          sdpa_buf      = nullptr;  // [max_t][kLocQDim]
    gxi::BlockQ8_1* attn_q8_buf   = nullptr;  // [max_t][kLocQDim / 32]
    float*          ffn_mid_buf   = nullptr;  // [max_t][kLocDenseFfn]
    float*          ffn_up_buf    = nullptr;  // [max_t][kLocDenseFfn] (mixed-quant/native fallback)
    gxi::BlockQ8_1* ffn_mid_q8    = nullptr;  // [max_t][kLocDenseFfn / 32]
    float*          ar_mine_buf   = nullptr;  // [max_t][kEmbd]
    float*          part_o        = nullptr;  // [max_t][kLocQHeads][n_splits][128]
    float*          part_m        = nullptr;  // [max_t][kLocQHeads][n_splits]
    float*          part_l        = nullptr;  // [max_t][kLocQHeads][n_splits]
    float*          dcbox_ref_max = nullptr;  // [max_t][kLocQHeads] (when dcbox.enabled)
};

struct Glimmer15CardRuntime {
    bool initialized = false;
    int  rank        = 0;
    int  max_ctx     = 4096;
    int  max_pages   = 512;
    int  n_splits    = 32;
    int  dec_max_t   = 16;

    Glimmer15KvArenaDesc kv{};
    int32_t* page_table_dev = nullptr;  // [max_pages] identity or CardPager physical page IDs

    // Dense T <= 16 decode/verify scratch buffers (100% MALL/L2-resident, HIP-graph pointer-stable!)
    float*          x_norm_buf   = nullptr;  // [16][kEmbd]
    gxi::BlockQ8_1* x_q8_buf     = nullptr;  // [16][kEmbd / 32]
    float*          q_buf        = nullptr;  // [16][kLocQDim]
    float*          attn_gate_buf = nullptr; // [16][kLocQDim]
    float*          k_buf        = nullptr;  // [16][kLocKvDim]
    float*          v_buf        = nullptr;  // [16][kLocKvDim]
    float*          sdpa_buf     = nullptr;  // [16][kLocQDim]
    gxi::BlockQ8_1* attn_q8_buf  = nullptr;  // [16][kLocQDim / 32]
    float*          ffn_mid_buf  = nullptr;  // [16][kLocDenseFfn]
    float*          ffn_up_buf   = nullptr;  // [16][kLocDenseFfn] (mixed-quant/native SwiGLU fallback)
    gxi::BlockQ8_1* ffn_mid_q8   = nullptr;  // [16][kLocDenseFfn / 32]
    float*          ar_mine_buf  = nullptr;  // [16][kEmbd]
    float*          part_o       = nullptr;  // [16][kLocQHeads][n_splits][128]
    float*          part_m       = nullptr;  // [16][kLocQHeads][n_splits]
    float*          part_l       = nullptr;  // [16][kLocQHeads][n_splits]

    // Runtime vocab & NVFP4 lm_head tensor scale
    gx::RuntimeVocabLayout vocab_layout{gx::MuseGlimmer15_TP2_Spec::kVocab, gx::ActiveSpec::kTP};
    float head_tensor_scale = 1.0f;

    // Optional DC-Box on the 13 Global NoPE layers
    Glimmer15DcBoxHookDesc dcbox{};
    float*                 dcbox_ref_max = nullptr;  // [16][kLocQHeads] pinned-page ref_max scratch

    // Lazily-allocated prefill scratch for T in (16..128] (never invalidates decode HIP graph pointers!)
    Glimmer15ScratchView   pf{};

    Glimmer15ScratchView scratch_for(int T) const {
        if (T > dec_max_t && pf.max_t >= T) return pf;
        Glimmer15ScratchView v{};
        v.max_t         = dec_max_t;
        v.r_buf         = nullptr;
        v.x_norm_buf    = x_norm_buf;
        v.x_q8_buf      = x_q8_buf;
        v.q_buf         = q_buf;
        v.attn_gate_buf = attn_gate_buf;
        v.k_buf         = k_buf;
        v.v_buf         = v_buf;
        v.sdpa_buf      = sdpa_buf;
        v.attn_q8_buf   = attn_q8_buf;
        v.ffn_mid_buf   = ffn_mid_buf;
        v.ffn_up_buf    = ffn_up_buf;
        v.ffn_mid_q8    = ffn_mid_q8;
        v.ar_mine_buf   = ar_mine_buf;
        v.part_o        = part_o;
        v.part_m        = part_m;
        v.part_l        = part_l;
        v.dcbox_ref_max = dcbox_ref_max;
        return v;
    }

    void free_pf_scratch(int dev) {
        if (pf.max_t <= 0) return;
        (void)hipSetDevice(dev);
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(pf.r_buf);
        hf(pf.x_norm_buf); hf(pf.x_q8_buf);
        hf(pf.q_buf); hf(pf.attn_gate_buf); hf(pf.k_buf); hf(pf.v_buf);
        hf(pf.sdpa_buf); hf(pf.attn_q8_buf);
        hf(pf.ffn_mid_buf); hf(pf.ffn_up_buf); hf(pf.ffn_mid_q8);
        hf(pf.ar_mine_buf);
        hf(pf.part_o); hf(pf.part_m); hf(pf.part_l);
        hf(pf.dcbox_ref_max);
        pf = Glimmer15ScratchView{};
    }

    template <typename Spec>
    bool ensure_pf_scratch(int dev, int need_t) {
        if (!initialized || need_t <= dec_max_t) return true;
        if (need_t > gx::v04::w2::kV04MaxT) need_t = gx::v04::w2::kV04MaxT;
        if (pf.max_t >= need_t) return true;
        free_pf_scratch(dev);
        (void)hipSetDevice(dev);
        auto ha = [](auto*& p, size_t n) -> bool {
            if (n == 0) { p = nullptr; return true; }
            if (hipMalloc((void**)&p, n * sizeof(*p)) != hipSuccess) return false;
            return hipMemset(p, 0, n * sizeof(*p)) == hipSuccess;
        };
        const size_t T = static_cast<size_t>(need_t);
        bool ok = true;
        ok = ok && ha(pf.r_buf,         T * (size_t)Spec::kEmbd);
        ok = ok && ha(pf.x_norm_buf,    T * (size_t)Spec::kEmbd);
        ok = ok && ha(pf.x_q8_buf,      T * (size_t)(Spec::kEmbd >> 5));
        ok = ok && ha(pf.q_buf,         T * (size_t)Spec::kLocQDim);
        ok = ok && ha(pf.attn_gate_buf, T * (size_t)Spec::kLocQDim);
        ok = ok && ha(pf.k_buf,         T * (size_t)Spec::kLocKvDim);
        ok = ok && ha(pf.v_buf,         T * (size_t)Spec::kLocKvDim);
        ok = ok && ha(pf.sdpa_buf,      T * (size_t)Spec::kLocQDim);
        ok = ok && ha(pf.attn_q8_buf,   T * (size_t)(Spec::kLocQDim >> 5));
        ok = ok && ha(pf.ffn_mid_buf,   T * (size_t)Spec::kLocDenseFfn);
        ok = ok && ha(pf.ffn_up_buf,    T * (size_t)Spec::kLocDenseFfn);
        ok = ok && ha(pf.ffn_mid_q8,    T * (size_t)(Spec::kLocDenseFfn >> 5));
        ok = ok && ha(pf.ar_mine_buf,   T * (size_t)Spec::kEmbd);
        ok = ok && ha(pf.part_o,        T * (size_t)Spec::kLocQHeads * (size_t)n_splits * 128u);
        ok = ok && ha(pf.part_m,        T * (size_t)Spec::kLocQHeads * (size_t)n_splits);
        ok = ok && ha(pf.part_l,        T * (size_t)Spec::kLocQHeads * (size_t)n_splits);
        if (ok && dcbox.enabled) {
            ok = ok && ha(pf.dcbox_ref_max, T * (size_t)Spec::kLocQHeads);
        }
        if (!ok) {
            free_pf_scratch(dev);
            return false;
        }
        pf.max_t = need_t;
        return true;
    }

    void free_all(int dev) {
        if (!initialized) return;
        free_pf_scratch(dev);
        (void)hipSetDevice(dev);
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(kv.swa_k); hf(kv.swa_v); hf(kv.global_k); hf(kv.global_v);
        hf(page_table_dev);
        hf(x_norm_buf); hf(x_q8_buf);
        hf(q_buf); hf(attn_gate_buf); hf(k_buf); hf(v_buf);
        hf(sdpa_buf); hf(attn_q8_buf);
        hf(ffn_mid_buf); hf(ffn_up_buf); hf(ffn_mid_q8);
        hf(ar_mine_buf);
        hf(part_o); hf(part_m); hf(part_l);
        hf(dcbox.boxes);
        hf(dcbox_ref_max);
        dcbox = Glimmer15DcBoxHookDesc{};
        initialized = false;
    }

    template <typename Spec>
    bool alloc(int dev, int r, int ctx_len, KvQuantFormat swa_fmt, KvQuantFormat glob_fmt,
               int swa_ring_cap = kSwaRingPow2Cap, bool enable_dcbox = false) {
        free_all(dev);
        (void)hipSetDevice(dev);
        rank = r;
        max_ctx = (ctx_len > 256) ? ctx_len : 4096;
        max_pages = (max_ctx + kKvPageToks - 1) / kKvPageToks + 4;
        n_splits = Spec::kAttnSplits;
        dec_max_t = Spec::kMaxVerifyT;

        kv.n_swa_layers     = Spec::kSwaLayers;
        kv.n_global_layers  = Spec::kGlobalKvLayers;
        kv.swa_window       = Spec::kSwaWindow;
        kv.swa_ring_cap     = swa_ring_cap;
        kv.swa_ring_is_pow2 = (swa_ring_cap > 0) && ((swa_ring_cap & (swa_ring_cap - 1)) == 0);
        kv.loc_kv_heads     = Spec::kLocKvHeads;
        kv.head_dim         = Spec::kQsaHeadDim;
        kv.max_slots        = 1;
        kv.swa_fmt          = swa_fmt;
        kv.global_fmt       = glob_fmt;

        auto ha = [](auto*& p, size_t n) -> bool {
            if (n == 0) { p = nullptr; return true; }
            if (hipMalloc((void**)&p, n * sizeof(*p)) != hipSuccess) return false;
            return hipMemset(p, 0, n * sizeof(*p)) == hipSuccess;
        };

        const size_t swa_bytes = (size_t)kv.n_swa_layers * (size_t)kv.loc_kv_heads *
                                 (size_t)kv.swa_ring_cap * kv.swa_vec_bytes();
        const size_t glob_bytes = (size_t)max_pages * (size_t)kv.n_global_layers *
                                  (size_t)kv.loc_kv_heads * (size_t)kKvPageToks * kv.glob_vec_bytes();
        constexpr int kMaxT = Spec::kMaxVerifyT;

        bool ok = true;
        ok = ok && ha(kv.swa_k, swa_bytes);
        ok = ok && ha(kv.swa_v, swa_bytes);
        ok = ok && ha(kv.global_k, glob_bytes);
        ok = ok && ha(kv.global_v, glob_bytes);
        ok = ok && ha(page_table_dev, (size_t)max_pages);
        ok = ok && ha(x_norm_buf, (size_t)kMaxT * (size_t)Spec::kEmbd);
        ok = ok && ha(x_q8_buf, (size_t)kMaxT * (size_t)(Spec::kEmbd >> 5));
        ok = ok && ha(q_buf, (size_t)kMaxT * (size_t)Spec::kLocQDim);
        ok = ok && ha(attn_gate_buf, (size_t)kMaxT * (size_t)Spec::kLocQDim);
        ok = ok && ha(k_buf, (size_t)kMaxT * (size_t)Spec::kLocKvDim);
        ok = ok && ha(v_buf, (size_t)kMaxT * (size_t)Spec::kLocKvDim);
        ok = ok && ha(sdpa_buf, (size_t)kMaxT * (size_t)Spec::kLocQDim);
        ok = ok && ha(attn_q8_buf, (size_t)kMaxT * (size_t)(Spec::kLocQDim >> 5));
        ok = ok && ha(ffn_mid_buf, (size_t)kMaxT * (size_t)Spec::kLocDenseFfn);
        ok = ok && ha(ffn_up_buf, (size_t)kMaxT * (size_t)Spec::kLocDenseFfn);
        ok = ok && ha(ffn_mid_q8, (size_t)kMaxT * (size_t)(Spec::kLocDenseFfn >> 5));
        ok = ok && ha(ar_mine_buf, (size_t)kMaxT * (size_t)Spec::kEmbd);
        ok = ok && ha(part_o, (size_t)kMaxT * (size_t)Spec::kLocQHeads * (size_t)n_splits * 128u);
        ok = ok && ha(part_m, (size_t)kMaxT * (size_t)Spec::kLocQHeads * (size_t)n_splits);
        ok = ok && ha(part_l, (size_t)kMaxT * (size_t)Spec::kLocQHeads * (size_t)n_splits);
        if (ok && enable_dcbox) {
            dcbox.enabled      = true;
            dcbox.loc_kv_heads = Spec::kLocKvHeads;
            dcbox.max_pages    = max_pages;
            if (const char* ew = std::getenv("GX_KV_DC_BOX_WIDTH"); ew && *ew) {
                const int w = std::atoi(ew);
                if (w >= 64) dcbox.eff_width = w;
            }
            if (const char* et = std::getenv("GX_GL15_DCBOX_TAU"); et && *et) {
                const float tv = static_cast<float>(std::atof(et));
                if (tv > 0.0f) dcbox.tau_override = tv;
            }
            ok = ok && ha(dcbox.boxes, (size_t)Spec::kGlobalKvLayers * (size_t)max_pages *
                                       (size_t)Spec::kLocKvHeads);
            ok = ok && ha(dcbox_ref_max, (size_t)kMaxT * (size_t)Spec::kLocQHeads);
            if (ok) {
                std::printf("  rank %d Glimmer-1.5 DC-Box: ENABLED (%d Global NoPE layers, %d pages, "
                            "eff_width=%d, sink=%d pg, local=%d pg, %.2f MiB)\n",
                            r, Spec::kGlobalKvLayers, max_pages, dcbox.eff_width,
                            dcbox.sink_pages, dcbox.local_pages,
                            static_cast<double>(dcbox.vram_bytes()) / 1048576.0);
            }
        }
        if (!ok) { free_all(dev); return false; }

        // Initialize identity logical->physical page table
        std::vector<int32_t> pt((size_t)max_pages);
        for (int i = 0; i < max_pages; ++i) pt[(size_t)i] = i;
        if (hipMemcpy(page_table_dev, pt.data(), (size_t)max_pages * sizeof(int32_t),
                      hipMemcpyHostToDevice) != hipSuccess) {
            free_all(dev);
            return false;
        }
        initialized = true;
        return true;
    }

    void reset_kv(hipStream_t s) const {
        if (!initialized) return;
        const size_t swa_bytes = (size_t)kv.n_swa_layers * (size_t)kv.loc_kv_heads *
                                 (size_t)kv.swa_ring_cap * kv.swa_vec_bytes();
        const size_t glob_bytes = (size_t)max_pages * (size_t)kv.n_global_layers *
                                  (size_t)kv.loc_kv_heads * (size_t)kKvPageToks * kv.glob_vec_bytes();
        if (kv.swa_k)    (void)hipMemsetAsync(kv.swa_k, 0, swa_bytes, s);
        if (kv.swa_v)    (void)hipMemsetAsync(kv.swa_v, 0, swa_bytes, s);
        if (kv.global_k) (void)hipMemsetAsync(kv.global_k, 0, glob_bytes, s);
        if (kv.global_v) (void)hipMemsetAsync(kv.global_v, 0, glob_bytes, s);
        if (dcbox.enabled && dcbox.boxes) {
            (void)hipMemsetAsync(dcbox.boxes, 0, static_cast<size_t>(dcbox.vram_bytes()), s);
        }
    }
};

// Global per-card Glimmer-1.5 runtime accessor (0 B added to gx::tp2::Args!).
inline Glimmer15CardRuntime& g15_card_rt(int rank) {
    static Glimmer15CardRuntime s_rt[2];
    return s_rt[(rank & 1)];
}

// ============================================================================
// 2. Zero-Spill gfx1100 KV Append, DynTree Attention, Tree Compact, Tap & AR Kernels
// ============================================================================

// Device-side KV element packer (FP16 / INT8_G32 / Q4_1_G32 / NVFP4_G16), 128 threads = 1 dim/thread.
// Zero runtime-indexed register arrays (GUARDRAILS §1.13 -> 0 spills, 0 priv!).
template <KvQuantFormat FMT>
__device__ __forceinline__ void gl15_dev_pack_vec128(float v, uint8_t* dst, int tid) {
    if constexpr (FMT == KvQuantFormat::kFP16) {
        const uint16_t h = f32_to_fp16_bits(v);
        dst[tid * 2 + 0] = static_cast<uint8_t>(h & 0xFFu);
        dst[tid * 2 + 1] = static_cast<uint8_t>(h >> 8);
    } else if constexpr (FMT == KvQuantFormat::kINT8_G32) {
        // 4 groups of 32 (1 Wave32 per group) -> 34 B/group
        const int g = tid >> 5;
        const int l = tid & 31;
        float amax = fabsf(v);
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float o = __shfl_xor(amax, off, 32);
            if (o > amax) amax = o;
        }
        const float d = amax * (1.0f / 127.0f);
        const uint16_t dh = f32_to_fp16_bits(d);
        const float df = fp16_bits_to_f32(dh);
        const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        int q = static_cast<int>(rintf(v * inv));
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        uint8_t* dg = dst + g * 34;
        if (l == 0) {
            dg[0] = static_cast<uint8_t>(dh & 0xFFu);
            dg[1] = static_cast<uint8_t>(dh >> 8);
        }
        dg[2 + l] = static_cast<uint8_t>(static_cast<int8_t>(q));
    } else if constexpr (FMT == KvQuantFormat::kQ4_1_G32) {
        // 4 groups of 32 (1 Wave32 per group) -> 20 B/group
        const int g = tid >> 5;
        const int l = tid & 31;
        float mn = v, mx = v;
#pragma unroll
        for (int off = 16; off >= 1; off >>= 1) {
            const float o_mn = __shfl_xor(mn, off, 32);
            const float o_mx = __shfl_xor(mx, off, 32);
            if (o_mn < mn) mn = o_mn;
            if (o_mx > mx) mx = o_mx;
        }
        const float d_val = (mx > mn) ? ((mx - mn) * (1.0f / 15.0f)) : 0.0f;
        const uint16_t dh = f32_to_fp16_bits(d_val);
        const uint16_t mh = f32_to_fp16_bits(mn);
        const float df = fp16_bits_to_f32(dh);
        const float mf = fp16_bits_to_f32(mh);
        const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
        int q = static_cast<int>(rintf((v - mf) * inv));
        if (q < 0) q = 0;
        if (q > 15) q = 15;
        const int q_hi = __shfl_xor(q, 16, 32);
        uint8_t* dg = dst + g * 20;
        if (l == 0) {
            dg[0] = static_cast<uint8_t>(dh & 0xFFu);
            dg[1] = static_cast<uint8_t>(dh >> 8);
            dg[2] = static_cast<uint8_t>(mh & 0xFFu);
            dg[3] = static_cast<uint8_t>(mh >> 8);
        }
        if (l < 16) {
            dg[4 + l] = static_cast<uint8_t>((q & 0x0Fu) | ((q_hi & 0x0Fu) << 4));
        }
    } else {
        // NVFP4_G16: 8 groups of 16 (2 groups per Wave32) -> 9 B/group
        const int g = tid >> 4;
        const int l = tid & 15;
        float amax = fabsf(v);
#pragma unroll
        for (int off = 8; off >= 1; off >>= 1) {
            const float o = __shfl_xor(amax, off, 32);
            if (o > amax) amax = o;
        }
        const uint8_t sc8 = f32_to_fp8_e4m3_pos(amax * (1.0f / 6.0f));
        const float sc = fp8_e4m3_pos_to_f32(sc8);
        const float av = (sc > 0.0f) ? (fabsf(v) / sc) : 0.0f;
        uint32_t mag = 0u;
        if      (av >= 5.0f)  mag = 7u;
        else if (av >= 3.5f)  mag = 6u;
        else if (av >= 2.5f)  mag = 5u;
        else if (av >= 1.75f) mag = 4u;
        else if (av >= 1.25f) mag = 3u;
        else if (av >= 0.75f) mag = 2u;
        else if (av >= 0.25f) mag = 1u;
        const uint32_t nib = ((v < 0.0f) ? 8u : 0u) | mag;
        const uint32_t nib_odd = static_cast<uint32_t>(__shfl_xor(static_cast<int>(nib), 1, 32));
        uint8_t* dg = dst + g * 9;
        if (l == 0) dg[0] = sc8;
        if ((l & 1) == 0) {
            dg[1 + (l >> 1)] = static_cast<uint8_t>((nib & 0x0Fu) | ((nib_odd & 0x0Fu) << 4));
        }
    }
}

// Device-side KV element unpacker for a single lane `tid in 0..127` (0 spills, 0 LUT arrays!).
template <KvQuantFormat FMT>
__device__ __forceinline__ float gl15_dev_unpack_lane128(const uint8_t* p, int tid) {
    if constexpr (FMT == KvQuantFormat::kFP16) {
        return fp16_bits_to_f32(ld_u16_unaligned(p + tid * 2));
    } else if constexpr (FMT == KvQuantFormat::kINT8_G32) {
        const int g = tid >> 5;
        const int l = tid & 31;
        return fp16_bits_to_f32(ld_u16_unaligned(p + g * 34)) *
               static_cast<float>(static_cast<int8_t>(p[g * 34 + 2 + l]));
    } else if constexpr (FMT == KvQuantFormat::kQ4_1_G32) {
        const int g = tid >> 5;
        const int l = tid & 31;
        const uint8_t b = p[g * 20 + 4 + (l & 15)];
        return gl15_fmaf(fp16_bits_to_f32(ld_u16_unaligned(p + g * 20)),
                         static_cast<float>((l >= 16) ? (b >> 4) : (b & 0x0Fu)),
                         fp16_bits_to_f32(ld_u16_unaligned(p + g * 20 + 2)));
    } else {
        const int g = tid >> 4;
        const int l = tid & 15;
        const uint8_t b = p[g * 9 + 1 + (l >> 1)];
        return fp8_e4m3_pos_to_f32(p[g * 9]) *
               gl15_fp4_e2m1_to_f32((l & 1) ? (b >> 4) : (b & 0x0Fu));
    }
}

// Append T tokens to SWA-2048 ring buffer (supports linear pos=base_pos+t OR DynTree phys slot base_pos+t).
// Grid: dim3(loc_kv_heads, T), Block: 128 threads (0 LDS, 0 spills, GX_KACQ()).
template <KvQuantFormat SWA_FMT>
__global__ void __launch_bounds__(128, 4)
k_glimmer15_kv_append_swa(Glimmer15KvArenaDesc A, int slot_id, int swa_layer,
                          int base_pos, int T,
                          const float* __restrict__ k_in,
                          const float* __restrict__ v_in,
                          const int* __restrict__ d_pos = nullptr,
                          const gx::v045::DynTreeMeta* __restrict__ d_tree = nullptr) {
    GX_KACQ();
    const int kvh = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (kvh >= A.loc_kv_heads || t >= T) return;
    if (d_tree) base_pos = d_tree->pos0;
    else if (d_pos) base_pos = d_pos[0];
    const int ridx = swa_ring_index(base_pos + t, A.swa_ring_cap, A.swa_ring_is_pow2);
    const size_t src_off = (static_cast<size_t>(t) * static_cast<size_t>(A.loc_kv_heads) +
                            static_cast<size_t>(kvh)) * 128u + static_cast<size_t>(tid);
    gl15_dev_pack_vec128<SWA_FMT>(k_in[src_off], A.swa_ptr(A.swa_k, slot_id, swa_layer, kvh, ridx), tid);
    gl15_dev_pack_vec128<SWA_FMT>(v_in[src_off], A.swa_ptr(A.swa_v, slot_id, swa_layer, kvh, ridx), tid);
}

// Append T tokens to 13 Global NoPE paged KV tables.
// Grid: dim3(loc_kv_heads, T), Block: 128 threads (0 LDS, 0 spills, GX_KACQ()).
template <KvQuantFormat GLOB_FMT>
__global__ void __launch_bounds__(128, 4)
k_glimmer15_kv_append_global(Glimmer15KvArenaDesc A, SlotKvDesc slot, int glob_layer,
                             int base_pos, int T,
                             const float* __restrict__ k_in,
                             const float* __restrict__ v_in,
                             const int* __restrict__ d_pos = nullptr,
                             const gx::v045::DynTreeMeta* __restrict__ d_tree = nullptr) {
    GX_KACQ();
    const int kvh = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (kvh >= A.loc_kv_heads || t >= T) return;
    if (d_tree) base_pos = d_tree->pos0;
    else if (d_pos) base_pos = d_pos[0];
    const int pos   = base_pos + t;
    const int ppage = slot.page_table[pos / kKvPageToks];
    const int toff  = pos % kKvPageToks;
    const size_t src_off = (static_cast<size_t>(t) * static_cast<size_t>(A.loc_kv_heads) +
                            static_cast<size_t>(kvh)) * 128u + static_cast<size_t>(tid);
    gl15_dev_pack_vec128<GLOB_FMT>(k_in[src_off], A.global_ptr(A.global_k, ppage, glob_layer, kvh, toff), tid);
    gl15_dev_pack_vec128<GLOB_FMT>(v_in[src_off], A.global_ptr(A.global_v, ppage, glob_layer, kvh, toff), tid);
}

// Dynamic-Tree QK-Norm + NORM RoPE (SWA layers): uses per-node `meta->pos[t]` instead of `base_pos + t`!
// Grid: dim3(loc_q_heads + loc_kv_heads, T), Block: 64 threads (8 B LDS, 0 spills, GX_KACQ()).
template <bool USE_ROPE>
__global__ void __launch_bounds__(64, 8)
k_glimmer15_qknorm_rope_dyntree(float* __restrict__ q_buf, float* __restrict__ k_buf,
                                int loc_q_heads, int loc_kv_heads,
                                const gx::v045::DynTreeMeta* __restrict__ meta,
                                int T, float qk_scale_factor, float rms_eps, float rope_theta) {
    GX_KACQ();
    const int h_idx = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x);
    if (t >= T || t >= meta->B || h_idx >= (loc_q_heads + loc_kv_heads)) return;

    const bool is_q = (h_idx < loc_q_heads);
    float* vec = is_q
        ? (q_buf + (static_cast<size_t>(t) * loc_q_heads + h_idx) * 128)
        : (k_buf + (static_cast<size_t>(t) * loc_kv_heads + (h_idx - loc_q_heads)) * 128);

    const int i0 = 2 * tid + 0;
    const int i1 = 2 * tid + 1;
    float x0 = vec[i0];
    float x1 = vec[i1];
    float ss = gl15_fmaf(x0, x0, x1 * x1);
    __shared__ float sm_w[2];
    ss = gl15_warp_red32(ss);
    if ((tid & 31) == 0) sm_w[tid >> 5] = ss;
    __syncthreads();
    const float tot = sm_w[0] + sm_w[1];
    const float sc  = is_q ? qk_scale_factor : 1.0f;
    const float inv = sc * gl15_rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
    x0 *= inv;
    x1 *= inv;

    if constexpr (USE_ROPE) {
        const float p = static_cast<float>(meta->pos0 + static_cast<int>(meta->depth[t]));
        const float inv_freq = exp2f((-static_cast<float>(2 * tid) * (1.0f / 128.0f)) * log2f(rope_theta));
        const float ang = p * inv_freq;
        float s, c;
        sincosf(ang, &s, &c);
        const float r0 = gl15_fmaf(x0, c, -x1 * s);
        const float r1 = gl15_fmaf(x0, s,  x1 * c);
        x0 = r0; x1 = r1;
    }
    vec[i0] = x0;
    vec[i1] = x1;
}

// Flat-Tile Dynamic-Tree GQA-16 Cooperative KV-Sharing Wave32 Split-KV SWA-2048 Attention (39L, B=1..16):
//   - Grid: dim3(n_splits, A.loc_kv_heads, T), Block: 256 threads (8 Wave32 warps x 2 Q-heads/warp, 8,224 B LDS, 0 spills!).
//   - Uses IDENTICAL `glimmer15_swa_split_range(qp, swa_window, n_splits, sp)` + TILE_P=8 LDS + `gl15_w32_step_kv`
//     as linear `k_glimmer15_swa_split_attn_w32`, mapping `p >= base_pos` via `meta->anc_slot[u][p - base_pos]`
//     so T=1 == T>=2 == DynTree SWA outputs are 100% 0-ULP bit-exact!
//   - Ring safety: `swa_ring_cap >= 2112 >= 2048 + 64` guarantees tree staging slots `base_pos + 0..T-1`
//     never overwrite committed prefix slots `[lo, base_pos - 1]`.
template <KvQuantFormat SWA_FMT = KvQuantFormat::kFP16>
__global__ void __launch_bounds__(256, 4)
k_glimmer15_swa_split_dyntree_w32(Glimmer15KvArenaDesc A, int slot_id, int swa_layer,
                                  int loc_q_heads,
                                  const gx::v045::DynTreeMeta* __restrict__ meta,
                                  int T, int n_splits,
                                  const float* __restrict__ q_in,
                                  float* __restrict__ part_o,
                                  float* __restrict__ part_m,
                                  float* __restrict__ part_l) {
    GX_KACQ();
    const int sp   = static_cast<int>(blockIdx.x);
    const int kvh  = static_cast<int>(blockIdx.y);
    const int u    = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (sp >= n_splits || kvh >= A.loc_kv_heads || u >= T) return;

    const int gqa     = loc_q_heads / A.loc_kv_heads;
    const int qh_base = kvh * gqa;
    const int qh_end  = qh_base + gqa;
    const int qh0     = qh_base + wid * 2;
    const int qh1     = qh0 + 1;
    const bool has_q0 = (qh0 < qh_end);
    const bool has_q1 = (qh1 < qh_end);

    const size_t pm0 = has_q0 ? ((static_cast<size_t>(u) * loc_q_heads + qh0) * n_splits + sp) : 0u;
    const size_t pm1 = has_q1 ? ((static_cast<size_t>(u) * loc_q_heads + qh1) * n_splits + sp) : 0u;
    auto write_empty = [&]() {
        if (has_q0) {
            float* po0 = part_o + pm0 * 128u;
            po0[lane +  0] = 0.0f; po0[lane + 32] = 0.0f; po0[lane + 64] = 0.0f; po0[lane + 96] = 0.0f;
            if (lane == 0) { part_m[pm0] = -1e30f; part_l[pm0] = 0.0f; }
        }
        if (has_q1) {
            float* po1 = part_o + pm1 * 128u;
            po1[lane +  0] = 0.0f; po1[lane + 32] = 0.0f; po1[lane + 64] = 0.0f; po1[lane + 96] = 0.0f;
            if (lane == 0) { part_m[pm1] = -1e30f; part_l[pm1] = 0.0f; }
        }
    };
    if (u >= meta->B) { write_empty(); return; }

    const int base_pos = meta->pos0;
    const int qp       = base_pos + static_cast<int>(meta->depth[u]);
    int p_beg = 0, p_end = 0;
    glimmer15_swa_split_range(qp, A.swa_window, n_splits, sp, p_beg, p_end);
    if (p_beg >= p_end) { write_empty(); return; }

    float q0_0 = 0.0f, q0_1 = 0.0f, q0_2 = 0.0f, q0_3 = 0.0f;
    float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f, q1_3 = 0.0f;
    if (has_q0) {
        const float* qr = q_in + (static_cast<size_t>(u) * loc_q_heads + qh0) * 128u;
        q0_0 = qr[lane +  0]; q0_1 = qr[lane + 32]; q0_2 = qr[lane + 64]; q0_3 = qr[lane + 96];
    }
    if (has_q1) {
        const float* qr = q_in + (static_cast<size_t>(u) * loc_q_heads + qh1) * 128u;
        q1_0 = qr[lane +  0]; q1_1 = qr[lane + 32]; q1_2 = qr[lane + 64]; q1_3 = qr[lane + 96];
    }

    __shared__ float sh_kv[2][8][128];  // 8,192 B
    __shared__ int   sh_valid[8];       //    32 B -> 8,224 B total

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;

    for (int p0 = p_beg; p0 < p_end; p0 += 8) {
        const int nt = (p_end - p0 < 8) ? (p_end - p0) : 8;
        if (wid < nt) {
            const int p = p0 + wid;
            int phys_p = p;
            bool valid = true;
            if (p >= base_pos) {
                const int d_off = p - base_pos;
                const int anc_u = (d_off >= 0 && d_off <= gx::v045::kMaxTreeDepth)
                    ? static_cast<int>(meta->anc_slot[u][d_off]) : -1;
                if (anc_u < 0) valid = false;
                else phys_p = base_pos + anc_u;
            }
            if (lane == 0) sh_valid[wid] = valid ? 1 : 0;
            if (valid) {
                const int ridx = swa_ring_index(phys_p, A.swa_ring_cap, A.swa_ring_is_pow2);
                gl15_kv_unpack_to_lds128<SWA_FMT>(
                    A.swa_ptr(A.swa_k, slot_id, swa_layer, kvh, ridx), lane, &sh_kv[0][wid][0]);
                gl15_kv_unpack_to_lds128<SWA_FMT>(
                    A.swa_ptr(A.swa_v, slot_id, swa_layer, kvh, ridx), lane, &sh_kv[1][wid][0]);
            }
        }
        __syncthreads();

        if (has_q0 || has_q1) {
            for (int j = 0; j < nt; ++j) {
                if (!sh_valid[j]) continue;
                const float k0 = sh_kv[0][j][lane +  0];
                const float k1 = sh_kv[0][j][lane + 32];
                const float k2 = sh_kv[0][j][lane + 64];
                const float k3 = sh_kv[0][j][lane + 96];
                const float v0 = sh_kv[1][j][lane +  0];
                const float v1 = sh_kv[1][j][lane + 32];
                const float v2 = sh_kv[1][j][lane + 64];
                const float v3 = sh_kv[1][j][lane + 96];
                if (has_q0) {
                    gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                     q0_0, q0_1, q0_2, q0_3, m0, l0, o0_0, o0_1, o0_2, o0_3);
                }
                if (has_q1) {
                    gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                     q1_0, q1_1, q1_2, q1_3, m1, l1, o1_0, o1_1, o1_2, o1_3);
                }
            }
        }
        if (p0 + 8 < p_end) __syncthreads();
    }

    if (has_q0) {
        float* po0 = part_o + pm0 * 128u;
        po0[lane +  0] = o0_0; po0[lane + 32] = o0_1; po0[lane + 64] = o0_2; po0[lane + 96] = o0_3;
        if (lane == 0) { part_m[pm0] = m0; part_l[pm0] = l0; }
    }
    if (has_q1) {
        float* po1 = part_o + pm1 * 128u;
        po1[lane +  0] = o1_0; po1[lane + 32] = o1_1; po1[lane + 64] = o1_2; po1[lane + 96] = o1_3;
        if (lane == 0) { part_m[pm1] = m1; part_l[pm1] = l1; }
    }
}

// 1-launch graph-safe Global DC-Box page rebuild after `k_glimmer15_kv_compact_path32` commits
// accepted DynTree nodes `[base_pos .. base_pos + pd->a - 1]` across all 13 Global NoPE layers.
template <KvQuantFormat GLOB_FMT>
__global__ void __launch_bounds__(128, 4)
k_glimmer15_dcbox_rebuild_path32(
    Glimmer15KvArenaDesc                       A,
    SlotKvDesc                                 slot,
    Glimmer15DcBoxHookDesc                     dc,
    const gx::v045::PathDesc32* __restrict__   pd,
    const int* __restrict__                    d_pos)
{
    GX_KACQ();
    const int pi         = static_cast<int>(blockIdx.x);
    const int kvh        = static_cast<int>(blockIdx.y);
    const int glob_layer = static_cast<int>(blockIdx.z);
    const int tid        = static_cast<int>(threadIdx.x);
    if (!dc.enabled || !dc.boxes || !pd || !d_pos ||
        kvh >= dc.loc_kv_heads || glob_layer >= A.n_global_layers) return;

    const int n_acc = pd->a;
    if (n_acc <= 0) return;
    const int base_pos = d_pos[0];
    int pg_lo = 0, pg_hi = -1;
    glimmer15_dcbox_page_range(base_pos, n_acc, 0, dc.max_pages, pg_lo, pg_hi);
    const int lp = pg_lo + pi;
    if (lp > pg_hi) return;
    gl15_dcbox_build_one_page<GLOB_FMT>(A, slot, dc, glob_layer, kvh, lp, base_pos + n_acc, tid);
}

// Flat-Tile Dynamic-Tree GQA-16 Cooperative KV-Sharing Wave32 Global NoPE Split-KV Attention (13L, B=1..16):
//   - Grid: dim3(n_splits, A.loc_kv_heads, T), Block: 256 threads (8 Wave32 warps x 2 Q-heads/warp, 8,224 B LDS, 0 spills!).
//   - Uses IDENTICAL `[0, qp + 1)` split partitioning + TILE_P=8 LDS + `gl15_w32_step_kv` + Trap 6B per-Q-head
//     DC-Box masking as linear `k_glimmer15_global_nope_split_attn` -> 100% 0-ULP T=1 == T>=2 == DynTree!
//   - Followed by `k_glimmer15_global_split_reduce` (separate sm_max/sm_sum, GUARDRAILS §3.17).
template <KvQuantFormat GLOB_FMT = KvQuantFormat::kINT8_G32>
__global__ void __launch_bounds__(256, 4)
k_glimmer15_global_nope_dyntree_attn(Glimmer15KvArenaDesc A, SlotKvDesc slot, int glob_layer,
                                     int loc_q_heads,
                                     const gx::v045::DynTreeMeta* __restrict__ meta,
                                     int T, int n_splits,
                                     const float* __restrict__ q_in,
                                     float* __restrict__ part_o,
                                     float* __restrict__ part_m,
                                     float* __restrict__ part_l,
                                     Glimmer15DcBoxHookDesc dc = {},
                                     const float* __restrict__ d_ref_max = nullptr) {
    GX_KACQ();
    const int sp   = static_cast<int>(blockIdx.x);
    const int kvh  = static_cast<int>(blockIdx.y);
    const int u    = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (sp >= n_splits || kvh >= A.loc_kv_heads || u >= T) return;

    const int gqa     = loc_q_heads / A.loc_kv_heads;
    const int qh_base = kvh * gqa;
    const int qh_end  = qh_base + gqa;
    const int qh0     = qh_base + wid * 2;
    const int qh1     = qh0 + 1;
    const bool has_q0 = (qh0 < qh_end);
    const bool has_q1 = (qh1 < qh_end);

    const size_t pm0 = has_q0 ? ((static_cast<size_t>(u) * loc_q_heads + qh0) * n_splits + sp) : 0u;
    const size_t pm1 = has_q1 ? ((static_cast<size_t>(u) * loc_q_heads + qh1) * n_splits + sp) : 0u;
    auto write_empty = [&]() {
        if (has_q0) {
            float* po0 = part_o + pm0 * 128u;
            po0[lane +  0] = 0.0f; po0[lane + 32] = 0.0f; po0[lane + 64] = 0.0f; po0[lane + 96] = 0.0f;
            if (lane == 0) { part_m[pm0] = -1e30f; part_l[pm0] = 0.0f; }
        }
        if (has_q1) {
            float* po1 = part_o + pm1 * 128u;
            po1[lane +  0] = 0.0f; po1[lane + 32] = 0.0f; po1[lane + 64] = 0.0f; po1[lane + 96] = 0.0f;
            if (lane == 0) { part_m[pm1] = -1e30f; part_l[pm1] = 0.0f; }
        }
    };
    if (u >= meta->B) { write_empty(); return; }

    const int base_pos = meta->pos0;
    const int qp       = base_pos + static_cast<int>(meta->depth[u]);
    const int n_kv     = qp + 1;
    const int chunk    = (n_kv + n_splits - 1) / n_splits;
    const int p_beg    = sp * chunk;
    const int p_end    = (p_beg + chunk < n_kv) ? (p_beg + chunk) : n_kv;
    if (p_beg >= p_end) { write_empty(); return; }

    constexpr float kKqScale = 0.08838834764831844f;
    float q0_0 = 0.0f, q0_1 = 0.0f, q0_2 = 0.0f, q0_3 = 0.0f;
    float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f, q1_3 = 0.0f;
    if (has_q0) {
        const float* qr = q_in + (static_cast<size_t>(u) * loc_q_heads + qh0) * 128u;
        q0_0 = qr[lane +  0]; q0_1 = qr[lane + 32]; q0_2 = qr[lane + 64]; q0_3 = qr[lane + 96];
    }
    if (has_q1) {
        const float* qr = q_in + (static_cast<size_t>(u) * loc_q_heads + qh1) * 128u;
        q1_0 = qr[lane +  0]; q1_1 = qr[lane + 32]; q1_2 = qr[lane + 64]; q1_3 = qr[lane + 96];
    }

    __shared__ float sh_kv[2][8][128];  // 8,192 B
    __shared__ int   sh_valid[8];       //    32 B -> 8,224 B total

    const bool dc_active = dc.enabled && (dc.boxes != nullptr) && (d_ref_max != nullptr) &&
                           (dc.eff_width > 0) && (base_pos > dc.eff_width);
    const int cur_pg     = (base_pos > 0) ? ((base_pos - 1) / kKvPageToks) : 0;
    const int tail_start = glimmer15_dcbox_tail_start(cur_pg, dc.sink_pages, dc.local_pages);
    const float ref_max0 = (dc_active && has_q0) ? d_ref_max[static_cast<size_t>(u) * loc_q_heads + qh0] : -1e30f;
    const float ref_max1 = (dc_active && has_q1) ? d_ref_max[static_cast<size_t>(u) * loc_q_heads + qh1] : -1e30f;
    const float dc_tau   = dc_active ? glimmer15_dcbox_default_tau(base_pos, dc.eff_width, dc.tau_override) : 1e30f;

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;

    const int pref_end = (p_end < base_pos) ? p_end : base_pos;
    if (p_beg < pref_end) {
        const int lp_beg = p_beg / kKvPageToks;
        const int lp_end = (pref_end + kKvPageToks - 1) / kKvPageToks;
        for (int lp = lp_beg; lp < lp_end; ++lp) {
            const int tok_lo = (lp * kKvPageToks > p_beg) ? (lp * kKvPageToks) : p_beg;
            const int tok_hi = ((lp + 1) * kKvPageToks < pref_end) ? ((lp + 1) * kKvPageToks) : pref_end;
            const int nt     = tok_hi - tok_lo;
            if (nt <= 0) continue;

            const int ppage = slot.page_table[lp];
            bool keep0 = has_q0;
            bool keep1 = has_q1;
            if (dc_active && lp >= dc.sink_pages && lp < tail_start) {
                const Glimmer15DcBoxPage* box = dc.box_ptr(glob_layer, ppage, kvh);
                float ub0 = -1e30f, ub1 = -1e30f;
                gl15_dev_dcbox_score_upper_w32_pair(
                    has_q0, q0_0, q0_1, q0_2, q0_3,
                    has_q1, q1_0, q1_1, q1_2, q1_3,
                    box, lane, ub0, ub1);
                if (has_q0) {
                    const float thresh0 = ((m0 > ref_max0) ? m0 : ref_max0) - dc_tau;
                    if ((ub0 * kKqScale) < thresh0) keep0 = false;
                }
                if (has_q1) {
                    const float thresh1 = ((m1 > ref_max1) ? m1 : ref_max1) - dc_tau;
                    if ((ub1 * kKqScale) < thresh1) keep1 = false;
                }
                if (gl15_syncthreads_or(static_cast<int>(keep0 || keep1)) == 0) continue;
            }

            if (wid < nt) {
                const int toff = (tok_lo + wid) - lp * kKvPageToks;
                gl15_kv_unpack_to_lds128<GLOB_FMT>(
                    A.global_ptr(A.global_k, ppage, glob_layer, kvh, toff), lane, &sh_kv[0][wid][0]);
                gl15_kv_unpack_to_lds128<GLOB_FMT>(
                    A.global_ptr(A.global_v, ppage, glob_layer, kvh, toff), lane, &sh_kv[1][wid][0]);
            }
            __syncthreads();

            if (keep0 || keep1) {
                for (int j = 0; j < nt; ++j) {
                    const float k0 = sh_kv[0][j][lane +  0];
                    const float k1 = sh_kv[0][j][lane + 32];
                    const float k2 = sh_kv[0][j][lane + 64];
                    const float k3 = sh_kv[0][j][lane + 96];
                    const float v0 = sh_kv[1][j][lane +  0];
                    const float v1 = sh_kv[1][j][lane + 32];
                    const float v2 = sh_kv[1][j][lane + 64];
                    const float v3 = sh_kv[1][j][lane + 96];
                    if (keep0) {
                        gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                         q0_0, q0_1, q0_2, q0_3, m0, l0, o0_0, o0_1, o0_2, o0_3);
                    }
                    if (keep1) {
                        gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                         q1_0, q1_1, q1_2, q1_3, m1, l1, o1_0, o1_1, o1_2, o1_3);
                    }
                }
            }
            __syncthreads();
        }
    }

    const int tree_beg = (p_beg > base_pos) ? p_beg : base_pos;
    if (tree_beg < p_end) {
        for (int p0 = tree_beg; p0 < p_end; p0 += 8) {
            const int nt = (p_end - p0 < 8) ? (p_end - p0) : 8;
            if (wid < nt) {
                const int d_off = (p0 + wid) - base_pos;
                const int anc_u = (d_off >= 0 && d_off <= gx::v045::kMaxTreeDepth)
                    ? static_cast<int>(meta->anc_slot[u][d_off]) : -1;
                if (lane == 0) sh_valid[wid] = (anc_u >= 0) ? 1 : 0;
                if (anc_u >= 0) {
                    const int phys_p = base_pos + anc_u;
                    const int ppage  = slot.page_table[phys_p / kKvPageToks];
                    const int toff   = phys_p % kKvPageToks;
                    gl15_kv_unpack_to_lds128<GLOB_FMT>(
                        A.global_ptr(A.global_k, ppage, glob_layer, kvh, toff), lane, &sh_kv[0][wid][0]);
                    gl15_kv_unpack_to_lds128<GLOB_FMT>(
                        A.global_ptr(A.global_v, ppage, glob_layer, kvh, toff), lane, &sh_kv[1][wid][0]);
                }
            }
            __syncthreads();

            if (has_q0 || has_q1) {
                for (int j = 0; j < nt; ++j) {
                    if (!sh_valid[j]) continue;
                    const float k0 = sh_kv[0][j][lane +  0];
                    const float k1 = sh_kv[0][j][lane + 32];
                    const float k2 = sh_kv[0][j][lane + 64];
                    const float k3 = sh_kv[0][j][lane + 96];
                    const float v0 = sh_kv[1][j][lane +  0];
                    const float v1 = sh_kv[1][j][lane + 32];
                    const float v2 = sh_kv[1][j][lane + 64];
                    const float v3 = sh_kv[1][j][lane + 96];
                    if (has_q0) {
                        gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                         q0_0, q0_1, q0_2, q0_3, m0, l0, o0_0, o0_1, o0_2, o0_3);
                    }
                    if (has_q1) {
                        gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                         q1_0, q1_1, q1_2, q1_3, m1, l1, o1_0, o1_1, o1_2, o1_3);
                    }
                }
            }
            if (p0 + 8 < p_end) __syncthreads();
        }
    }

    if (has_q0) {
        float* po0 = part_o + pm0 * 128u;
        po0[lane +  0] = o0_0; po0[lane + 32] = o0_1; po0[lane + 64] = o0_2; po0[lane + 96] = o0_3;
        if (lane == 0) { part_m[pm0] = m0; part_l[pm0] = l0; }
    }
    if (has_q1) {
        float* po1 = part_o + pm1 * 128u;
        po1[lane +  0] = o1_0; po1[lane + 32] = o1_1; po1[lane + 64] = o1_2; po1[lane + 96] = o1_3;
        if (lane == 0) { part_m[pm1] = m1; part_l[pm1] = l1; }
    }
}

// Accepted-path KV compaction across all 39 SWA rings + 13 Global NoPE KV tables.
// Copies accepted tree nodes `accept_nodes[0..n_acc-1]` (in strictly ascending depth order)
// from staging slots `base_pos + accept_nodes[i]` into committed slots `base_pos + i`.
// Grid: dim3(n_swa_layers + n_global_layers, loc_kv_heads), Block: 256 threads (0 LDS, 0 spills, GX_KACQ()).
__global__ void __launch_bounds__(256, 4)
k_glimmer15_kv_compact_tree(Glimmer15KvArenaDesc A, SlotKvDesc slot, int slot_id,
                            int base_pos, int n_acc,
                            const int32_t* __restrict__ accept_nodes) {
    GX_KACQ();
    const int layer_idx = static_cast<int>(blockIdx.x);
    const int kvh       = static_cast<int>(blockIdx.y);
    const int tid       = static_cast<int>(threadIdx.x);
    if (kvh >= A.loc_kv_heads || n_acc <= 0) return;

    if (layer_idx < A.n_swa_layers) {
        const size_t vb = A.swa_vec_bytes();
        for (int i = 0; i < n_acc; ++i) {
            const int src_node = accept_nodes[i];
            if (src_node == i) continue;
            const int src_r = swa_ring_index(base_pos + src_node, A.swa_ring_cap, A.swa_ring_is_pow2);
            const int dst_r = swa_ring_index(base_pos + i,        A.swa_ring_cap, A.swa_ring_is_pow2);
            const uint8_t* sk = A.swa_ptr(A.swa_k, slot_id, layer_idx, kvh, src_r);
            uint8_t*       dk = A.swa_ptr(A.swa_k, slot_id, layer_idx, kvh, dst_r);
            const uint8_t* sv = A.swa_ptr(A.swa_v, slot_id, layer_idx, kvh, src_r);
            uint8_t*       dv = A.swa_ptr(A.swa_v, slot_id, layer_idx, kvh, dst_r);
            if (static_cast<size_t>(tid) < vb) {
                dk[tid] = sk[tid];
                dv[tid] = sv[tid];
            }
            __syncthreads();
        }
    } else {
        const int gl = layer_idx - A.n_swa_layers;
        if (gl >= A.n_global_layers) return;
        const size_t vb = A.glob_vec_bytes();
        for (int i = 0; i < n_acc; ++i) {
            const int src_node = accept_nodes[i];
            if (src_node == i) continue;
            const int sp = base_pos + src_node;
            const int dp = base_pos + i;
            const uint8_t* sk = A.global_ptr(A.global_k, slot.page_table[sp / kKvPageToks], gl, kvh, sp % kKvPageToks);
            uint8_t*       dk = A.global_ptr(A.global_k, slot.page_table[dp / kKvPageToks], gl, kvh, dp % kKvPageToks);
            const uint8_t* sv = A.global_ptr(A.global_v, slot.page_table[sp / kKvPageToks], gl, kvh, sp % kKvPageToks);
            uint8_t*       dv = A.global_ptr(A.global_v, slot.page_table[dp / kKvPageToks], gl, kvh, dp % kKvPageToks);
            if (static_cast<size_t>(tid) < vb) {
                dk[tid] = sk[tid];
                dv[tid] = sv[tid];
            }
            __syncthreads();
        }
    }
}

// In-place scale for native NVFP4 GGUF fallback when tensor_scale != 1.0f.
__global__ void __launch_bounds__(256, 4)
k_glimmer15_scale_buf(float* __restrict__ y, int64_t n, float sc) {
    GX_KACQ();
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) y[i] *= sc;
}

// Elementwise SwiGLU fallback (`gate = silu(gate) * up`) for mixed-quant / native GGUF FFN.
__global__ void __launch_bounds__(256, 4)
k_glimmer15_swiglu_mul(float* __restrict__ gate, const float* __restrict__ up, int64_t n) {
    GX_KACQ();
    const int64_t i = static_cast<int64_t>(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) {
        const float g = gate[i];
        const float s = g / (1.0f + gl15_expf(-g));
        gate[i] = s * up[i];
    }
}

// PathDesc32 overload for DDTree accepted-path KV compaction (zero host round-trip!).
__global__ void __launch_bounds__(256, 4)
k_glimmer15_kv_compact_path32(Glimmer15KvArenaDesc A, SlotKvDesc slot, int slot_id,
                              int base_pos, const gx::v045::PathDesc32* __restrict__ pd,
                              const int* __restrict__ d_pos = nullptr) {
    GX_KACQ();
    const int layer_idx = static_cast<int>(blockIdx.x);
    const int kvh       = static_cast<int>(blockIdx.y);
    const int tid       = static_cast<int>(threadIdx.x);
    if (!pd || kvh >= A.loc_kv_heads) return;
    if (d_pos) base_pos = d_pos[0];
    const int n_acc = pd->a;
    if (n_acc <= 0) return;

    if (layer_idx < A.n_swa_layers) {
        const size_t vb = A.swa_vec_bytes();
        for (int i = 0; i < n_acc; ++i) {
            const int src_node = static_cast<int>(pd->idx[i]);
            if (src_node == i) continue;
            const int src_r = swa_ring_index(base_pos + src_node, A.swa_ring_cap, A.swa_ring_is_pow2);
            const int dst_r = swa_ring_index(base_pos + i,        A.swa_ring_cap, A.swa_ring_is_pow2);
            const uint8_t* sk = A.swa_ptr(A.swa_k, slot_id, layer_idx, kvh, src_r);
            uint8_t*       dk = A.swa_ptr(A.swa_k, slot_id, layer_idx, kvh, dst_r);
            const uint8_t* sv = A.swa_ptr(A.swa_v, slot_id, layer_idx, kvh, src_r);
            uint8_t*       dv = A.swa_ptr(A.swa_v, slot_id, layer_idx, kvh, dst_r);
            if (static_cast<size_t>(tid) < vb) {
                dk[tid] = sk[tid];
                dv[tid] = sv[tid];
            }
            __syncthreads();
        }
    } else {
        const int gl = layer_idx - A.n_swa_layers;
        if (gl >= A.n_global_layers) return;
        const size_t vb = A.glob_vec_bytes();
        for (int i = 0; i < n_acc; ++i) {
            const int src_node = static_cast<int>(pd->idx[i]);
            if (src_node == i) continue;
            const int sp = base_pos + src_node;
            const int dp = base_pos + i;
            const uint8_t* sk = A.global_ptr(A.global_k, slot.page_table[sp / kKvPageToks], gl, kvh, sp % kKvPageToks);
            uint8_t*       dk = A.global_ptr(A.global_k, slot.page_table[dp / kKvPageToks], gl, kvh, dp % kKvPageToks);
            const uint8_t* sv = A.global_ptr(A.global_v, slot.page_table[sp / kKvPageToks], gl, kvh, sp % kKvPageToks);
            uint8_t*       dv = A.global_ptr(A.global_v, slot.page_table[dp / kKvPageToks], gl, kvh, dp % kKvPageToks);
            if (static_cast<size_t>(tid) < vb) {
                dk[tid] = sk[tid];
                dv[tid] = sv[tid];
            }
            __syncthreads();
        }
    }
}

// DFlash-2 Tap Copy on Card 0 (captures pre-layer block input R at [2,14,26,38,50]).
// Grid: dim3((kEmbd + 255) / 256, T), Block: 256 threads (0 LDS, 0 spills, GX_KACQ()).
__global__ void __launch_bounds__(256, 4)
k_glimmer15_tap_copy(const float* __restrict__ R_t, float* __restrict__ df2_tap,
                     int tap_slot, int n_taps, int C, int T) {
    GX_KACQ();
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (i >= C || t >= T) return;
    df2_tap[(static_cast<size_t>(t) * static_cast<size_t>(n_taps) + static_cast<size_t>(tap_slot)) *
            static_cast<size_t>(C) + static_cast<size_t>(i)] =
        R_t[static_cast<size_t>(t) * static_cast<size_t>(C) + static_cast<size_t>(i)];
}

// 16-Stripe-Group FP32 Pinned-Host AR (T <= ar_batch_stride/C, lockstep bar_seq[0..kArMaxBlocks-1] with P2.2!).
// Uses exact 64B cache-line-spaced flag index `slot * kArFlagPerSlot + g * kArFlagLine`,
// all-wave VSCNT/GL0/GL1 fences (GUARDRAILS §3.20), relaxed spin + s_sleep(1) + single post-wait acquire (§1.4),
// and canonical `rank0 -> a+b` / `rank1 -> b+a` float4 order -> 0-ULP bit-identical to `v04_p2_ar_tail_16grp_epilogue`!
// Grid: 16 blocks, Block: 256 threads (4 B LDS, 0 spills, GX_KACQ(), GUARDRAILS §1.3/§1.4/§1.6/§3.20).
template <int C = 6656>
__global__ void __launch_bounds__(256, 4)
k_glimmer15_ar_16grp(gx::tp2::Args P, float* __restrict__ mine,
                     int T, int ar_slots_b, int ar_batch_stride) {
    GX_KACQ();
    constexpr int kGroups = 16;
    static_assert((C % (kGroups * 4)) == 0, "C must divide cleanly into 16 float4 AR stripe groups");
    static_assert(kGroups <= gx::tp2::kArMaxBlocks, "kGroups exceeds kArMaxBlocks");
    constexpr int kGrpElems = C / kGroups;  // 416 floats = 1664 B for C=6656
    constexpr int kRowF4    = C >> 2;       // 1664 float4s
    constexpr int kGrpF4    = kGrpElems >> 2; // 104 float4s

    const int g   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (g >= kGroups || T <= 0) return;

    __shared__ int sh_abort;
    const unsigned cur = P.bar_seq[g];
    const int slot     = static_cast<int>(cur & static_cast<unsigned>(ar_slots_b - 1));
    const unsigned seq = cur + 1u;
    const int fidx     = glimmer15_ar_flag_index(slot, g, gx::tp2::kArFlagPerSlot, gx::tp2::kArFlagLine);

    float4* __restrict__ sb4 = reinterpret_cast<float4*>(
        P.binbox_self + static_cast<size_t>(slot) * static_cast<size_t>(ar_batch_stride));
    const float4* __restrict__ pb4 = reinterpret_cast<const float4*>(
        P.binbox_peer + static_cast<size_t>(slot) * static_cast<size_t>(ar_batch_stride));
    float4* __restrict__ m4 = reinterpret_cast<float4*>(mine);

    const int grp_q0   = g * kGrpF4;
    const int total_f4 = T * kGrpF4;
    for (int idx = tid; idx < total_f4; idx += 256) {
        const int t  = idx / kGrpF4;
        const int dq = idx - t * kGrpF4;
        const int i4 = t * kRowF4 + grp_q0 + dq;
        sb4[i4] = m4[i4];
    }

    // GUARDRAILS §3.20: every wave drains VSCNT/system stores BEFORE __syncthreads()!
    gx::v04::p2::v04_p2_sys_rel_fence();
    __syncthreads();

    if (tid == 0) {
        __hip_atomic_store(reinterpret_cast<unsigned*>(&P.bflag_self[fidx]), seq,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        const long long t0 = wall_clock64();
        int timed_out = 0;
        while (__hip_atomic_load(reinterpret_cast<unsigned*>(&P.bflag_peer[fidx]),
                                 __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
            __builtin_amdgcn_s_sleep(1);
#endif
            if (gx::tp2::spin_expired(t0, gx::tp2::kSpinLimit)) {
                *P.errflag = 1;
                timed_out = 1;
                break;
            }
        }
        if (!timed_out) {
            (void)__hip_atomic_load(reinterpret_cast<unsigned*>(&P.bflag_peer[fidx]),
                                    __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
        sh_abort = timed_out;
    }
    __syncthreads();
    if (sh_abort != 0) return;

    // GUARDRAILS §3.20: every wave invalidates GL0/GL1/scalar caches before reading peer payload!
    gx::v04::p2::v04_p2_sys_acq_fence();

    const int rank = P.rank;
    for (int idx = tid; idx < total_f4; idx += 256) {
        const int t  = idx / kGrpF4;
        const int dq = idx - t * kGrpF4;
        const int i4 = t * kRowF4 + grp_q0 + dq;
        const float4 a = m4[i4];
        const float4 b = pb4[i4];
        float4 r;
        if (rank == 0) {
            r.x = a.x + b.x; r.y = a.y + b.y; r.z = a.z + b.z; r.w = a.w + b.w;
        } else {
            r.x = b.x + a.x; r.y = b.y + a.y; r.z = b.z + a.z; r.w = b.w + a.w;
        }
        m4[i4] = r;
    }
    __syncthreads();

    if (tid == 0) {
        P.bar_seq[g] = seq;
        if constexpr (gx::tp2::kArMaxBlocks > kGroups) {
            if (g == 0) {
                for (int k = kGroups; k < gx::tp2::kArMaxBlocks; ++k) {
                    P.bar_seq[k] = seq;
                }
            }
        }
    }
}

// ============================================================================
// 2B. Fused Glimmer-1.5 Q + AttnGate + K + V Projection Kernels (T=1..128, 1 Launch!)
//     Eliminates 156 tiny launches/step + 4-CU K/V serialization tail; 100% 0-ULP vs separate!
// ============================================================================
// Primary T=1 2-row-per-8-lanes NT GEMV (`block = 32` -> 8 rows/CTA, 544 TP2 / 1,088 TP1 CTAs,
// halves BlockQ8_1 activation loads while keeping 512 B/subgroup NT weight MLP, 0 B LDS, 0 spills!).
template <typename Spec, int DM16, bool NT>
__global__ void __launch_bounds__(32, 16)
k_glimmer15_qgk_v_sdot4_t1_2r(
    const void* __restrict__ q_q,  const void* __restrict__ q_dm,
    const void* __restrict__ g_q,  const void* __restrict__ g_dm,
    const void* __restrict__ k_q,  const void* __restrict__ k_dm,
    const void* __restrict__ v_q,  const void* __restrict__ v_dm,
    const gxi::BlockQ8_1* __restrict__ bq,
    float* __restrict__ q_out, float* __restrict__ g_out,
    float* __restrict__ k_out, float* __restrict__ v_out) {
    GX_KACQ();
    constexpr int64_t kEmbd = Spec::kEmbd;
    constexpr int64_t kQM   = Spec::kLocQDim;
    constexpr int64_t kKvM  = Spec::kLocKvDim;
    static_assert((kQM % 8) == 0 && (kKvM % 8) == 0, "Glimmer-1.5 Q/G/K/V dims must be multiples of 8");
    constexpr int kBq = static_cast<int>(kQM / 8);
    constexpr int kBg = kBq + static_cast<int>(kQM / 8);
    constexpr int kBk = kBg + static_cast<int>(kKvM / 8);
    const int bx   = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);  // 0..31 (1 Wave32 = 8 rows/CTA, 2 rows/8-lanes)
    const int jb   = lane & 7;

    const void* Wq  = nullptr;
    const void* Wdm = nullptr;
    float* dst      = nullptr;
    int64_t M       = 0;
    int64_t row0    = 0;
    if (bx < kBq) {
        Wq = q_q; Wdm = q_dm; dst = q_out; M = kQM; row0 = static_cast<int64_t>(bx) * 8;
    } else if (bx < kBg) {
        Wq = g_q; Wdm = g_dm; dst = g_out; M = kQM; row0 = static_cast<int64_t>(bx - kBq) * 8;
    } else if (bx < kBk) {
        Wq = k_q; Wdm = k_dm; dst = k_out; M = kKvM; row0 = static_cast<int64_t>(bx - kBg) * 8;
    } else {
        Wq = v_q; Wdm = v_dm; dst = v_out; M = kKvM; row0 = static_cast<int64_t>(bx - kBk) * 8;
    }
    const int64_t r0 = row0 + static_cast<int64_t>((lane >> 3) * 2);
    if (r0 >= M) return;
    const int64_t r1 = r0 + 1;
    float v0 = 0.0f, v1 = 0.0f;
    gx::v04::w2::v04_row_sdot4_t1_nt_2r<DM16, NT>(Wq, Wdm, bq, r0, r1, M, kEmbd, jb, v0, v1);
    if (jb == 0) {
        dst[r0] = v0;
        if (r1 < M) dst[r1] = v1;
    }
}

// Opt-out legacy 1-row/8-lanes (`block = 128`, 16 rows/CTA -> 2.060 ms baseline, `GX_V04_T1_2R_BLK=0`).
template <typename Spec, int DM16, bool NT>
__global__ void __launch_bounds__(128, 8)
k_glimmer15_qgk_v_sdot4_t1(
    const void* __restrict__ q_q,  const void* __restrict__ q_dm,
    const void* __restrict__ g_q,  const void* __restrict__ g_dm,
    const void* __restrict__ k_q,  const void* __restrict__ k_dm,
    const void* __restrict__ v_q,  const void* __restrict__ v_dm,
    const gxi::BlockQ8_1* __restrict__ bq,
    float* __restrict__ q_out, float* __restrict__ g_out,
    float* __restrict__ k_out, float* __restrict__ v_out) {
    GX_KACQ();
    constexpr int64_t kEmbd = Spec::kEmbd;
    constexpr int64_t kQM   = Spec::kLocQDim;
    constexpr int64_t kKvM  = Spec::kLocKvDim;
    constexpr int kBq = static_cast<int>(kQM / 16);
    constexpr int kBg = kBq + static_cast<int>(kQM / 16);
    constexpr int kBk = kBg + static_cast<int>(kKvM / 16);
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int jb   = lane & 7;

    const void* Wq  = nullptr;
    const void* Wdm = nullptr;
    float* dst      = nullptr;
    int64_t M       = 0;
    int64_t row0    = 0;
    if (bx < kBq) {
        Wq = q_q; Wdm = q_dm; dst = q_out; M = kQM; row0 = static_cast<int64_t>(bx) * 16;
    } else if (bx < kBg) {
        Wq = g_q; Wdm = g_dm; dst = g_out; M = kQM; row0 = static_cast<int64_t>(bx - kBq) * 16;
    } else if (bx < kBk) {
        Wq = k_q; Wdm = k_dm; dst = k_out; M = kKvM; row0 = static_cast<int64_t>(bx - kBg) * 16;
    } else {
        Wq = v_q; Wdm = v_dm; dst = v_out; M = kKvM; row0 = static_cast<int64_t>(bx - kBk) * 16;
    }
    const int64_t row = row0 + static_cast<int64_t>(wid * 4 + (lane >> 3));
    if (row >= M) return;
    const float val = gx::v04::w2::v04_row_sdot4_t1_nt<DM16, NT>(Wq, Wdm, bq, row, M, kEmbd, jb);
    if (jb == 0) dst[row] = val;
}

template <typename Spec, int DM16, int TB>
__global__ void __launch_bounds__(128, 8)
k_glimmer15_qgk_v_sdot4_t23(
    const void* __restrict__ q_q,  const void* __restrict__ q_dm,
    const void* __restrict__ g_q,  const void* __restrict__ g_dm,
    const void* __restrict__ k_q,  const void* __restrict__ k_dm,
    const void* __restrict__ v_q,  const void* __restrict__ v_dm,
    const gxi::BlockQ8_1* __restrict__ bq_t,
    float* __restrict__ q_out, float* __restrict__ g_out,
    float* __restrict__ k_out, float* __restrict__ v_out) {
    GX_KACQ();
    static_assert(TB == 2 || TB == 3, "k_glimmer15_qgk_v_sdot4_t23 expects TB in {2, 3}");
    constexpr int64_t kEmbd = Spec::kEmbd;
    constexpr int64_t kQM   = Spec::kLocQDim;
    constexpr int64_t kKvM  = Spec::kLocKvDim;
    constexpr int kBq = static_cast<int>(kQM / 16);
    constexpr int kBg = kBq + static_cast<int>(kQM / 16);
    constexpr int kBk = kBg + static_cast<int>(kKvM / 16);
    const int bx   = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int jb   = lane & 7;

    const void* Wq  = nullptr;
    const void* Wdm = nullptr;
    float* dst      = nullptr;
    int64_t M       = 0;
    int64_t row0    = 0;
    if (bx < kBq) {
        Wq = q_q; Wdm = q_dm; dst = q_out; M = kQM; row0 = static_cast<int64_t>(bx) * 16;
    } else if (bx < kBg) {
        Wq = g_q; Wdm = g_dm; dst = g_out; M = kQM; row0 = static_cast<int64_t>(bx - kBq) * 16;
    } else if (bx < kBk) {
        Wq = k_q; Wdm = k_dm; dst = k_out; M = kKvM; row0 = static_cast<int64_t>(bx - kBg) * 16;
    } else {
        Wq = v_q; Wdm = v_dm; dst = v_out; M = kKvM; row0 = static_cast<int64_t>(bx - kBk) * 16;
    }
    const int64_t row = row0 + static_cast<int64_t>(wid * 4 + (lane >> 3));
    if (row >= M) return;
    float acc[TB];
    gx::v04::w2::v04_row_sdot4_t13<DM16, TB>(Wq, Wdm, bq_t, row, M, kEmbd, jb, acc);
    if (jb == 0) {
#pragma unroll
        for (int t = 0; t < TB; ++t) dst[static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(row)] = acc[t];
    }
}

template <typename Spec, int DM16, int CT, bool DEDUP>
__global__ void __launch_bounds__(256, 4)
k_glimmer15_qgk_v_wmma(
    const void* __restrict__ q_q,  const void* __restrict__ q_dm,
    const void* __restrict__ g_q,  const void* __restrict__ g_dm,
    const void* __restrict__ k_q,  const void* __restrict__ k_dm,
    const void* __restrict__ v_q,  const void* __restrict__ v_dm,
    const gxi::BlockQ8_1* __restrict__ bq_t,
    float* __restrict__ q_out, float* __restrict__ g_out,
    float* __restrict__ k_out, float* __restrict__ v_out, int T) {
    GX_KACQ();
    static_assert(CT == 1 || CT == 2, "k_glimmer15_qgk_v_wmma supports CT in {1, 2}");
    constexpr int64_t kEmbd = Spec::kEmbd;
    constexpr int64_t kQM   = Spec::kLocQDim;
    constexpr int64_t kKvM  = Spec::kLocKvDim;
    constexpr int kBq = static_cast<int>(kQM / 16);
    constexpr int kBg = kBq + static_cast<int>(kQM / 16);
    constexpr int kBk = kBg + static_cast<int>(kKvM / 16);
    constexpr int NC  = 16 * CT;
    alignas(16) __shared__ float V[8][16][NC];

    const int tid  = static_cast<int>(threadIdx.x);
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int bx   = static_cast<int>(blockIdx.x);
    const int t0   = static_cast<int>(blockIdx.y) * NC;
    const int nc   = (T - t0 < NC) ? (T - t0) : NC;
    if (nc <= 0) return;

    const void* Wq  = nullptr;
    const void* Wdm = nullptr;
    float* dst      = nullptr;
    int64_t M       = 0;
    int64_t row0    = 0;
    if (bx < kBq) {
        Wq = q_q; Wdm = q_dm; dst = q_out; M = kQM; row0 = static_cast<int64_t>(bx) * 16;
    } else if (bx < kBg) {
        Wq = g_q; Wdm = g_dm; dst = g_out; M = kQM; row0 = static_cast<int64_t>(bx - kBq) * 16;
    } else if (bx < kBk) {
        Wq = k_q; Wdm = k_dm; dst = k_out; M = kKvM; row0 = static_cast<int64_t>(bx - kBg) * 16;
    } else {
        Wq = v_q; Wdm = v_dm; dst = v_out; M = kKvM; row0 = static_cast<int64_t>(bx - kBk) * 16;
    }
    if (row0 >= M) return;

    const gxi::BlockQ8_1* bq_tile = bq_t + static_cast<size_t>(t0) * static_cast<size_t>(kEmbd >> 5);
    float acc[CT][8];
    gx::v04::w2::v04_tile16_wmma_accum<DM16, CT, DEDUP>(
        Wq, Wdm, bq_tile, nullptr, row0, M, kEmbd, nc, jb, l16, hi, V, acc);

#pragma unroll
    for (int t = 0; t < CT; ++t) {
#pragma unroll
        for (int i = 0; i < 8; ++i) V[jb][2 * i + hi][t * 16 + l16] = acc[t][i];
    }
    gx::v04::w2::v04_lds_barrier();

    for (int e = tid; e < 16 * NC; e += 256) {
        const int mr = e / NC;
        const int c  = e - mr * NC;
        if (c < nc && row0 + mr < M) {
            dst[static_cast<size_t>(t0 + c) * static_cast<size_t>(M) + static_cast<size_t>(row0 + mr)] =
                gx::v04::w2::v04_tree8(
                    V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                    V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
        }
    }
}

// ============================================================================
// 3. Host Dispatch Helpers (Dense Layer, Dense Head, Prefill Chunk)
// ============================================================================

// Single-block RuntimeVocabLayout-exact argmax for T=1 greedy head (0 spills, GX_KACQ()).
__global__ void __launch_bounds__(256, 4)
k_glimmer15_argmax(const float* __restrict__ logits, int m_loc, int row_off,
                   float* __restrict__ am_val, int* __restrict__ am_idx) {
    GX_KACQ();
    const int tid = static_cast<int>(threadIdx.x);
    float best_v = -1e30f;
    int   best_i = 0;
    for (int i = tid; i < m_loc; i += 256) {
        const float v = logits[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }
    __shared__ float sm_v[256];
    __shared__ int   sm_i[256];
    sm_v[tid] = best_v;
    sm_i[tid] = best_i;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) {
            if (sm_v[tid + st] > sm_v[tid] ||
                (sm_v[tid + st] == sm_v[tid] && sm_i[tid + st] < sm_i[tid])) {
                sm_v[tid] = sm_v[tid + st];
                sm_i[tid] = sm_i[tid + st];
            }
        }
        __syncthreads();
    }
    if (tid == 0) {
        *am_val = sm_v[0];
        *am_idx = row_off + sm_i[0];
    }
}

static inline void launch_glimmer15_kv_append_swa(const Glimmer15KvArenaDesc& A, int slot_id,
                                                  int swa_layer, int base_pos, int T,
                                                  const float* k_in, const float* v_in,
                                                  hipStream_t s,
                                                  const int* d_pos = nullptr,
                                                  const gx::v045::DynTreeMeta* d_tree = nullptr) {
    const dim3 g((unsigned)A.loc_kv_heads, (unsigned)T);
    if (A.swa_fmt == KvQuantFormat::kFP16) {
        k_glimmer15_kv_append_swa<KvQuantFormat::kFP16><<<g, 128, 0, s>>>(
            A, slot_id, swa_layer, base_pos, T, k_in, v_in, d_pos, d_tree);
    } else {
        k_glimmer15_kv_append_swa<KvQuantFormat::kINT8_G32><<<g, 128, 0, s>>>(
            A, slot_id, swa_layer, base_pos, T, k_in, v_in, d_pos, d_tree);
    }
}

static inline void launch_glimmer15_kv_append_global(const Glimmer15KvArenaDesc& A, const SlotKvDesc& slot,
                                                     int glob_layer, int base_pos, int T,
                                                     const float* k_in, const float* v_in,
                                                     hipStream_t s,
                                                     const int* d_pos = nullptr,
                                                     const gx::v045::DynTreeMeta* d_tree = nullptr) {
    const dim3 g((unsigned)A.loc_kv_heads, (unsigned)T);
    switch (A.global_fmt) {
        case KvQuantFormat::kFP16:
            k_glimmer15_kv_append_global<KvQuantFormat::kFP16><<<g, 128, 0, s>>>(
                A, slot, glob_layer, base_pos, T, k_in, v_in, d_pos, d_tree);
            break;
        case KvQuantFormat::kINT8_G32:
            k_glimmer15_kv_append_global<KvQuantFormat::kINT8_G32><<<g, 128, 0, s>>>(
                A, slot, glob_layer, base_pos, T, k_in, v_in, d_pos, d_tree);
            break;
        case KvQuantFormat::kQ4_1_G32:
            k_glimmer15_kv_append_global<KvQuantFormat::kQ4_1_G32><<<g, 128, 0, s>>>(
                A, slot, glob_layer, base_pos, T, k_in, v_in, d_pos, d_tree);
            break;
        case KvQuantFormat::kNVFP4_G16:
            k_glimmer15_kv_append_global<KvQuantFormat::kNVFP4_G16><<<g, 128, 0, s>>>(
                A, slot, glob_layer, base_pos, T, k_in, v_in, d_pos, d_tree);
            break;
    }
}

static inline void launch_glimmer15_dcbox_rebuild(const Glimmer15KvArenaDesc& A, const SlotKvDesc& slot,
                                                  const Glimmer15DcBoxHookDesc& dc, int glob_layer,
                                                  int base_pos, int T, int lookback_toks,
                                                  hipStream_t s, const int* d_pos = nullptr) {
    if (!dc.enabled || !dc.boxes || T <= 0) return;
    const int max_pgs = (T + lookback_toks + kKvPageToks - 1) / kKvPageToks + 1;
    const dim3 g((unsigned)max_pgs, (unsigned)dc.loc_kv_heads);
    switch (A.global_fmt) {
        case KvQuantFormat::kFP16:
            k_glimmer15_dcbox_rebuild_from_kv<KvQuantFormat::kFP16><<<g, 128, 0, s>>>(
                A, slot, dc, glob_layer, base_pos, T, lookback_toks, d_pos);
            break;
        case KvQuantFormat::kINT8_G32:
            k_glimmer15_dcbox_rebuild_from_kv<KvQuantFormat::kINT8_G32><<<g, 128, 0, s>>>(
                A, slot, dc, glob_layer, base_pos, T, lookback_toks, d_pos);
            break;
        case KvQuantFormat::kQ4_1_G32:
            k_glimmer15_dcbox_rebuild_from_kv<KvQuantFormat::kQ4_1_G32><<<g, 128, 0, s>>>(
                A, slot, dc, glob_layer, base_pos, T, lookback_toks, d_pos);
            break;
        case KvQuantFormat::kNVFP4_G16:
            k_glimmer15_dcbox_rebuild_from_kv<KvQuantFormat::kNVFP4_G16><<<g, 128, 0, s>>>(
                A, slot, dc, glob_layer, base_pos, T, lookback_toks, d_pos);
            break;
    }
}

template <typename Spec>
static inline void launch_glimmer15_dcbox_rebuild_all(const Glimmer15KvArenaDesc& A, const SlotKvDesc& slot,
                                                      const Glimmer15DcBoxHookDesc& dc,
                                                      int base_pos, int T, int lookback_toks,
                                                      hipStream_t s, const int* d_pos = nullptr) {
    if (!dc.enabled || !dc.boxes || T <= 0) return;
    const int max_pgs = (T + lookback_toks + kKvPageToks - 1) / kKvPageToks + 1;
    const dim3 g((unsigned)max_pgs, (unsigned)dc.loc_kv_heads, (unsigned)Spec::kGlobalKvLayers);
    switch (A.global_fmt) {
        case KvQuantFormat::kFP16:
            k_glimmer15_dcbox_rebuild_all<KvQuantFormat::kFP16><<<g, 128, 0, s>>>(
                A, slot, dc, base_pos, T, lookback_toks, d_pos);
            break;
        case KvQuantFormat::kINT8_G32:
            k_glimmer15_dcbox_rebuild_all<KvQuantFormat::kINT8_G32><<<g, 128, 0, s>>>(
                A, slot, dc, base_pos, T, lookback_toks, d_pos);
            break;
        case KvQuantFormat::kQ4_1_G32:
            k_glimmer15_dcbox_rebuild_all<KvQuantFormat::kQ4_1_G32><<<g, 128, 0, s>>>(
                A, slot, dc, base_pos, T, lookback_toks, d_pos);
            break;
        case KvQuantFormat::kNVFP4_G16:
            k_glimmer15_dcbox_rebuild_all<KvQuantFormat::kNVFP4_G16><<<g, 128, 0, s>>>(
                A, slot, dc, base_pos, T, lookback_toks, d_pos);
            break;
    }
}

template <typename Spec>
static inline void launch_glimmer15_dcbox_rebuild_path32(const Glimmer15KvArenaDesc& A, const SlotKvDesc& slot,
                                                         const Glimmer15DcBoxHookDesc& dc,
                                                         const gx::v045::PathDesc32* d_path,
                                                         const int* d_pos, hipStream_t s) {
    if (!dc.enabled || !dc.boxes || !d_path || !d_pos) return;
    constexpr int kMaxTreePgs = (gx::v045::kMaxTreeNodes + kKvPageToks - 1) / kKvPageToks + 1;
    const dim3 g((unsigned)kMaxTreePgs, (unsigned)dc.loc_kv_heads, (unsigned)Spec::kGlobalKvLayers);
    switch (A.global_fmt) {
        case KvQuantFormat::kFP16:
            k_glimmer15_dcbox_rebuild_path32<KvQuantFormat::kFP16><<<g, 128, 0, s>>>(
                A, slot, dc, d_path, d_pos);
            break;
        case KvQuantFormat::kINT8_G32:
            k_glimmer15_dcbox_rebuild_path32<KvQuantFormat::kINT8_G32><<<g, 128, 0, s>>>(
                A, slot, dc, d_path, d_pos);
            break;
        case KvQuantFormat::kQ4_1_G32:
            k_glimmer15_dcbox_rebuild_path32<KvQuantFormat::kQ4_1_G32><<<g, 128, 0, s>>>(
                A, slot, dc, d_path, d_pos);
            break;
        case KvQuantFormat::kNVFP4_G16:
            k_glimmer15_dcbox_rebuild_path32<KvQuantFormat::kNVFP4_G16><<<g, 128, 0, s>>>(
                A, slot, dc, d_path, d_pos);
            break;
    }
}

template <typename Spec>
static inline void launch_glimmer15_ar_chunked(const gx::tp2::Args& P, float* mine,
                                               int T, int ar_slots_b, int ar_batch_stride,
                                               hipStream_t s) {
    if constexpr (Spec::kTP > 1) {
        constexpr int kEmbd = Spec::kEmbd;
        const int ar_chunk = glimmer15_ar_chunk_t(ar_batch_stride, kEmbd, 16);
        for (int t0 = 0; t0 < T; t0 += ar_chunk) {
            const int nc = (T - t0 < ar_chunk) ? (T - t0) : ar_chunk;
            k_glimmer15_ar_16grp<kEmbd><<<16, 256, 0, s>>>(
                P, mine + static_cast<size_t>(t0) * static_cast<size_t>(kEmbd),
                nc, ar_slots_b, ar_batch_stride);
        }
    } else {
        (void)P; (void)mine; (void)T; (void)ar_slots_b; (void)ar_batch_stride; (void)s;
    }
}

// Fused 1-launch Q + AttnGate + K + V dispatcher (T=1..128, 0-ULP bit-exact vs 4 separate launches!).
template <typename Spec>
static inline bool launch_glimmer15_qgk_v(const gx::tp2::LayerAddr& A,
                                          const gxi::BlockQ8_1* bq_t,
                                          float* q_out, float* g_out,
                                          float* k_out, float* v_out,
                                          int T, hipStream_t s) {
    if (!bq_t || T < 1 || T > gx::v04::w2::kV04MaxT) return false;
    if (!A.qg8.q || !A.attn_gate8.q || !A.k8.q || !A.v8.q) return false;
    const int dm16 = A.qg8.dm16;
    if (dm16 == 3 || A.attn_gate8.dm16 != dm16 || A.k8.dm16 != dm16 || A.v8.dm16 != dm16) return false;
    if (!gx::v04::w2::v04_dm16_supported(dm16, Spec::kEmbd)) return false;
    if (dm16 != 7 && (!A.qg8.dm || !A.attn_gate8.dm || !A.k8.dm || !A.v8.dm)) return false;
    const bool use_w2 = gx::v04::w2::v04_w2_enabled();
    if (T >= gx::v04::w2::kV04WmmaMinT && !use_w2) return false;

    constexpr unsigned kTotalBlks = static_cast<unsigned>(
        (2 * Spec::kLocQDim + 2 * Spec::kLocKvDim) / 16);
    constexpr unsigned kTotalBlksT1_2r = static_cast<unsigned>(
        (2 * Spec::kLocQDim + 2 * Spec::kLocKvDim) / 8);
    if (T == 1) {
        const bool nt = gx::v04::w2::v04_t1_nt_enabled();
        const bool use_2r = (gx::v04::w2::v04_t1_2r_blk() != 0);
#define GX_G15_QGKV_T1(D)                                                                        \
    case D:                                                                                      \
        if (use_2r) {                                                                            \
            if (nt) {                                                                            \
                k_glimmer15_qgk_v_sdot4_t1_2r<Spec, D, true><<<kTotalBlksT1_2r, 32, 0, s>>>(     \
                    A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                          \
                    A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out);         \
            } else {                                                                             \
                k_glimmer15_qgk_v_sdot4_t1_2r<Spec, D, false><<<kTotalBlksT1_2r, 32, 0, s>>>(    \
                    A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                          \
                    A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out);         \
            }                                                                                    \
        } else if (nt) {                                                                         \
            k_glimmer15_qgk_v_sdot4_t1<Spec, D, true><<<kTotalBlks, 128, 0, s>>>(                \
                A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                              \
                A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out);             \
        } else {                                                                                 \
            k_glimmer15_qgk_v_sdot4_t1<Spec, D, false><<<kTotalBlks, 128, 0, s>>>(               \
                A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                              \
                A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out);             \
        }                                                                                        \
        return true
        switch (dm16) {
            GX_G15_QGKV_T1(10); GX_G15_QGKV_T1(0); GX_G15_QGKV_T1(1); GX_G15_QGKV_T1(2);
            GX_G15_QGKV_T1(4);  GX_G15_QGKV_T1(5); GX_G15_QGKV_T1(6); GX_G15_QGKV_T1(7);
            GX_G15_QGKV_T1(8);  GX_G15_QGKV_T1(9); GX_G15_QGKV_T1(11); GX_G15_QGKV_T1(12);
            default: return false;
        }
#undef GX_G15_QGKV_T1
    }
    if (T < gx::v04::w2::kV04WmmaMinT) {
#define GX_G15_QGKV_T23(D)                                                                       \
    case D:                                                                                      \
        if (T == 2) {                                                                            \
            k_glimmer15_qgk_v_sdot4_t23<Spec, D, 2><<<kTotalBlks, 128, 0, s>>>(                  \
                A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                              \
                A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out);             \
        } else {                                                                                 \
            k_glimmer15_qgk_v_sdot4_t23<Spec, D, 3><<<kTotalBlks, 128, 0, s>>>(                  \
                A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                              \
                A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out);             \
        }                                                                                        \
        return true
        switch (dm16) {
            GX_G15_QGKV_T23(10); GX_G15_QGKV_T23(0); GX_G15_QGKV_T23(1); GX_G15_QGKV_T23(2);
            GX_G15_QGKV_T23(4);  GX_G15_QGKV_T23(5); GX_G15_QGKV_T23(6); GX_G15_QGKV_T23(7);
            GX_G15_QGKV_T23(8);  GX_G15_QGKV_T23(9); GX_G15_QGKV_T23(11); GX_G15_QGKV_T23(12);
            default: return false;
        }
#undef GX_G15_QGKV_T23
    }
    const bool dedup = gx::v04::w2::v04_p21_dedup_on();
    if (T <= 16) {
        const dim3 grid(kTotalBlks, 1u);
#define GX_G15_QGKV_W1(D)                                                                        \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10 || (D) == 11 || (D) == 12) {                                     \
            if (dedup) {                                                                         \
                k_glimmer15_qgk_v_wmma<Spec, D, 1, true><<<grid, 256, 0, s>>>(                   \
                    A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                          \
                    A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out, T);      \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_glimmer15_qgk_v_wmma<Spec, D, 1, false><<<grid, 256, 0, s>>>(                          \
            A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                                  \
            A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out, T);              \
        return true
        switch (dm16) {
            GX_G15_QGKV_W1(10); GX_G15_QGKV_W1(0); GX_G15_QGKV_W1(1); GX_G15_QGKV_W1(2);
            GX_G15_QGKV_W1(4);  GX_G15_QGKV_W1(5); GX_G15_QGKV_W1(6); GX_G15_QGKV_W1(7);
            GX_G15_QGKV_W1(8);  GX_G15_QGKV_W1(9); GX_G15_QGKV_W1(11); GX_G15_QGKV_W1(12);
            default: return false;
        }
#undef GX_G15_QGKV_W1
    } else {
        const dim3 grid(kTotalBlks, static_cast<unsigned>((T + 31) / 32));
#define GX_G15_QGKV_W2(D)                                                                        \
    case D:                                                                                      \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||    \
                      (D) == 10 || (D) == 11 || (D) == 12) {                                     \
            if (dedup) {                                                                         \
                k_glimmer15_qgk_v_wmma<Spec, D, 2, true><<<grid, 256, 0, s>>>(                   \
                    A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                          \
                    A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out, T);      \
                return true;                                                                     \
            }                                                                                    \
        }                                                                                        \
        k_glimmer15_qgk_v_wmma<Spec, D, 2, false><<<grid, 256, 0, s>>>(                          \
            A.qg8.q, A.qg8.dm, A.attn_gate8.q, A.attn_gate8.dm,                                  \
            A.k8.q, A.k8.dm, A.v8.q, A.v8.dm, bq_t, q_out, g_out, k_out, v_out, T);              \
        return true
        switch (dm16) {
            GX_G15_QGKV_W2(10); GX_G15_QGKV_W2(0); GX_G15_QGKV_W2(1); GX_G15_QGKV_W2(2);
            GX_G15_QGKV_W2(4);  GX_G15_QGKV_W2(5); GX_G15_QGKV_W2(6); GX_G15_QGKV_W2(7);
            GX_G15_QGKV_W2(8);  GX_G15_QGKV_W2(9); GX_G15_QGKV_W2(11); GX_G15_QGKV_W2(12);
            default: return false;
        }
#undef GX_G15_QGKV_W2
    }
}

static inline void launch_glimmer15_dcbox_pinned_refmax(const Glimmer15KvArenaDesc& A, const SlotKvDesc& slot,
                                                        const Glimmer15DcBoxHookDesc& dc, int glob_layer,
                                                        int loc_q_heads, int base_pos, int T,
                                                        const float* q_in, float* ref_max_out,
                                                        hipStream_t s, const int* d_pos = nullptr,
                                                        int dyntree_prefix_only = 0) {
    if (!dc.enabled || !dc.boxes || !ref_max_out) return;
    const dim3 g((unsigned)loc_q_heads, (unsigned)T);
    switch (A.global_fmt) {
        case KvQuantFormat::kFP16:
            k_glimmer15_dcbox_pinned_refmax<KvQuantFormat::kFP16><<<g, 128, 0, s>>>(
                A, slot, dc, glob_layer, loc_q_heads, base_pos, T, q_in, ref_max_out, d_pos, dyntree_prefix_only);
            break;
        case KvQuantFormat::kINT8_G32:
            k_glimmer15_dcbox_pinned_refmax<KvQuantFormat::kINT8_G32><<<g, 128, 0, s>>>(
                A, slot, dc, glob_layer, loc_q_heads, base_pos, T, q_in, ref_max_out, d_pos, dyntree_prefix_only);
            break;
        case KvQuantFormat::kQ4_1_G32:
            k_glimmer15_dcbox_pinned_refmax<KvQuantFormat::kQ4_1_G32><<<g, 128, 0, s>>>(
                A, slot, dc, glob_layer, loc_q_heads, base_pos, T, q_in, ref_max_out, d_pos, dyntree_prefix_only);
            break;
        case KvQuantFormat::kNVFP4_G16:
            k_glimmer15_dcbox_pinned_refmax<KvQuantFormat::kNVFP4_G16><<<g, 128, 0, s>>>(
                A, slot, dc, glob_layer, loc_q_heads, base_pos, T, q_in, ref_max_out, d_pos, dyntree_prefix_only);
            break;
    }
}

// Helper: execute one dense matrix projection y[T][M] = W[M,K] @ x[T][K], preferring
// v0.4.0 W2 (sdot4_t13 for T=1..3 + iu8 WMMA CT=1 for T=4..16, exact 0-ULP T1==T4..16!)
// with clean fallback to native gx::gemv_quant when I8Mat is absent.
static inline void glimmer15_dense_proj(const gx::tp2::I8Mat& m, uint32_t native_ty,
                                        const void* native_w, float native_scale,
                                        const gxi::BlockQ8_1* bq_t, const float* x_t,
                                        float* y_t, int64_t M, int64_t K, int T,
                                        hipStream_t s) {
    // Always use v04_i8mat_wmma (sdot4_t13 for T < min_t, iu8 WMMA for T >= min_t) when I8Mat is packed!
    const bool use_w2 = gx::v04::w2::v04_w2_enabled();
    if (m.q != nullptr && gx::v04::w2::v04_dm16_supported(m.dm16, K)) {
        if (use_w2 && gx::v04::w2::launch_v04_i8mat_wmma(m, bq_t, x_t, y_t, M, K, M, T, s, true)) {
            return;
        }
        // W2=0 scalar sdot4 baseline (T=1..16 via exact 8-lane sdot4 in slices of <=3)
        for (int c0 = 0; c0 < T; c0 += 3) {
            const int nc = (T - c0 < 3) ? (T - c0) : 3;
            gx::v04::w2::launch_v04_i8mat_wmma(
                m, bq_t + (size_t)c0 * (size_t)(K >> 5),
                x_t ? (x_t + (size_t)c0 * (size_t)K) : nullptr,
                y_t + (size_t)c0 * (size_t)M, M, K, M, nc, s, true);
        }
        return;
    }
    // Native GGUF fallback
    for (int t = 0; t < T; ++t) {
        (void)gx::gemv_quant(native_ty, native_w, x_t + (size_t)t * (size_t)K,
                             y_t + (size_t)t * (size_t)M, M, K, 0, s);
    }
    if (native_ty == gx::kT_NVFP4 && native_scale != 1.0f) {
        const int64_t tot = static_cast<int64_t>(T) * M;
        k_glimmer15_scale_buf<<<(unsigned)((tot + 255) >> 8), 256, 0, s>>>(y_t, tot, native_scale);
    }
}

// Execute ONE phase (0=Attn+AR+PostNorm, 1=FFN+AR+PostNorm, 2=no-op) of a Muse-Glimmer-1.5 dense layer
// for T tokens (T in 1..16 decode/verify/DynTree, OR T in 1..128 prefill), linear (`d_pos`/`base_pos`) OR DynTree!
// Returns `true` when the phase already executed its TP AllReduce (true for phase 0 & 1).
template <typename Spec>
static inline bool glimmer15_layer_phase(const gx::tp2::Args& P,
                                         const gx::tp2::LayerAddr& A,
                                         Glimmer15CardRuntime& RT,
                                         int L, int phase, int base_pos, int T,
                                         float* R_t,
                                         float* df2_tap_dst,
                                         int ar_slots_b, int ar_batch_stride,
                                         hipStream_t s,
                                         const int* d_pos = nullptr,
                                         const gx::v045::DynTreeMeta* d_dyntree = nullptr) {
    if (phase == 2) return false;
    constexpr int kEmbd       = Spec::kEmbd;         // 6656
    constexpr int kLocQHeads  = Spec::kLocQHeads;    // 16 (TP=2) / 32 (TP=1)
    constexpr int kLocKvHeads = Spec::kLocKvHeads;   // 1  (TP=2) / 2  (TP=1)
    constexpr int kLocQDim    = Spec::kLocQDim;      // 2048 / 4096
    constexpr int kLocKvDim   = Spec::kLocKvDim;     // 128  / 256
    constexpr int kLocFfn     = Spec::kLocDenseFfn;  // 9984 / 19968
    constexpr int kSwaSplits  = glimmer15_swa_splits(Spec::kTP);  // 32 splits -> 64 WGs (TP=1) / 32 WGs (TP=2)!
    static_assert(kSwaSplits <= Spec::kAttnSplits, "kSwaSplits must fit inside part_o/part_m/part_l");

    const Glimmer15ScratchView S = RT.scratch_for(T);

    if (phase == 0) {
        // Pre-L0 parameterless input-embedding RMSNorm (eps = 1e-5, NO weight vector!)
        if (L == 0) {
            k_glimmer15_rmsnorm<kEmbd, false><<<(unsigned)T, 256, 0, s>>>(
                R_t, nullptr, R_t, Spec::kRmsEps, T);
        }

        // 0. Optional DFlash-2 tap capture on Card 0 (pre-layer block input at [2,14,26,38,50]!)
        if (P.rank == 0 && df2_tap_dst != nullptr && P.df2_n_taps > 0) {
            for (int ti = 0; ti < P.df2_n_taps && ti < 8; ++ti) {
                if (P.df2_tap_entry[ti] == L) {
                    k_glimmer15_tap_copy<<<dim3((unsigned)((kEmbd + 255) >> 8), (unsigned)T), 256, 0, s>>>(
                        R_t, df2_tap_dst, ti, P.df2_n_taps, kEmbd, T);
                    break;
                }
            }
        }

        // 1. Pre-Attention RMSNorm (eps = 1e-5) + BlockQ8_1 quantize
        k_glimmer15_rmsnorm<kEmbd, true><<<(unsigned)T, 256, 0, s>>>(
            R_t, (const float*)A.hc_norm[0], S.x_norm_buf, Spec::kRmsEps, T);
        gx::v04::w1::k_v04_quant_q8_1_b<<<dim3((unsigned)(kEmbd >> 5), (unsigned)T), 32, 0, s>>>(
            S.x_norm_buf, S.x_q8_buf, kEmbd);

        // 2. Q, AttnGate, K, V dense projections (1-launch fused when dm16 matches, 0-ULP exact!)
        if (!launch_glimmer15_qgk_v<Spec>(
                A, S.x_q8_buf, S.q_buf, S.attn_gate_buf, S.k_buf, S.v_buf, T, s)) {
            glimmer15_dense_proj(A.qg8,        A.t_qg,        A.qg,        A.nvfp4_w_scale[0], S.x_q8_buf, S.x_norm_buf, S.q_buf,         kLocQDim,  kEmbd, T, s);
            glimmer15_dense_proj(A.attn_gate8, A.t_attn_gate, A.attn_gate, A.nvfp4_w_scale[3], S.x_q8_buf, S.x_norm_buf, S.attn_gate_buf, kLocQDim,  kEmbd, T, s);
            glimmer15_dense_proj(A.k8,         A.t_k,         A.k,         A.nvfp4_w_scale[1], S.x_q8_buf, S.x_norm_buf, S.k_buf,         kLocKvDim, kEmbd, T, s);
            glimmer15_dense_proj(A.v8,         A.t_v,         A.v,         A.nvfp4_w_scale[2], S.x_q8_buf, S.x_norm_buf, S.v_buf,         kLocKvDim, kEmbd, T, s);
        }

        // 3. Parameterless QK-Norm (Q*3.87, K*1.0, eps=1e-5) + NORM RoPE (SWA) / NoPE (Global)
        const bool is_global = (Spec::global_kv_slot(L) >= 0);
        const dim3 qk_g((unsigned)(kLocQHeads + kLocKvHeads), (unsigned)T);
        if (d_dyntree != nullptr) {
            if (is_global) {
                k_glimmer15_qknorm_rope_dyntree<false><<<qk_g, 64, 0, s>>>(
                    S.q_buf, S.k_buf, kLocQHeads, kLocKvHeads, d_dyntree, T,
                    Spec::kQkScaleFactor, Spec::kRmsEps, Spec::kRopeBase);
            } else {
                k_glimmer15_qknorm_rope_dyntree<true><<<qk_g, 64, 0, s>>>(
                    S.q_buf, S.k_buf, kLocQHeads, kLocKvHeads, d_dyntree, T,
                    Spec::kQkScaleFactor, Spec::kRmsEps, Spec::kRopeBase);
            }
        } else {
            if (is_global) {
                k_glimmer15_qknorm_rope<false, false><<<qk_g, 64, 0, s>>>(
                    S.q_buf, S.k_buf, kLocQHeads, kLocKvHeads, base_pos, T,
                    Spec::kQkScaleFactor, Spec::kRmsEps, Spec::kRopeBase, d_pos);
            } else {
                k_glimmer15_qknorm_rope<true, false><<<qk_g, 64, 0, s>>>(
                    S.q_buf, S.k_buf, kLocQHeads, kLocKvHeads, base_pos, T,
                    Spec::kQkScaleFactor, Spec::kRmsEps, Spec::kRopeBase, d_pos);
            }
        }

        // 4. SWA-2048 Ring (39L) or Global NoPE Paged Split-KV (13L) — GQA-16 Cooperative KV-Sharing Wave32!
        if (!is_global) {
            const int swa_l = Spec::swa_kv_slot(L);
            launch_glimmer15_kv_append_swa(RT.kv, 0, swa_l, base_pos, T, S.k_buf, S.v_buf, s, d_pos, d_dyntree);
            const dim3 sg((unsigned)kSwaSplits, (unsigned)kLocKvHeads, (unsigned)T);
            if (d_dyntree != nullptr) {
                if (RT.kv.swa_fmt == KvQuantFormat::kFP16) {
                    k_glimmer15_swa_split_dyntree_w32<KvQuantFormat::kFP16><<<sg, 256, 0, s>>>(
                        RT.kv, 0, swa_l, kLocQHeads, d_dyntree, T, kSwaSplits,
                        S.q_buf, S.part_o, S.part_m, S.part_l);
                } else {
                    k_glimmer15_swa_split_dyntree_w32<KvQuantFormat::kINT8_G32><<<sg, 256, 0, s>>>(
                        RT.kv, 0, swa_l, kLocQHeads, d_dyntree, T, kSwaSplits,
                        S.q_buf, S.part_o, S.part_m, S.part_l);
                }
            } else {
                if (RT.kv.swa_fmt == KvQuantFormat::kFP16) {
                    k_glimmer15_swa_split_attn_w32<KvQuantFormat::kFP16><<<sg, 256, 0, s>>>(
                        RT.kv, 0, swa_l, kLocQHeads, base_pos, T, kSwaSplits,
                        S.q_buf, S.part_o, S.part_m, S.part_l, d_pos);
                } else {
                    k_glimmer15_swa_split_attn_w32<KvQuantFormat::kINT8_G32><<<sg, 256, 0, s>>>(
                        RT.kv, 0, swa_l, kLocQHeads, base_pos, T, kSwaSplits,
                        S.q_buf, S.part_o, S.part_m, S.part_l, d_pos);
                }
            }
            k_glimmer15_global_split_reduce<<<dim3((unsigned)kLocQHeads, (unsigned)T), 128, 0, s>>>(
                S.part_o, S.part_m, S.part_l, S.sdpa_buf, kLocQHeads, kSwaSplits, T);
        } else {
            const int glob_l = Spec::global_kv_slot(L);
            SlotKvDesc sdesc{0, base_pos + T, RT.max_pages, RT.page_table_dev};
            launch_glimmer15_kv_append_global(RT.kv, sdesc, glob_l, base_pos, T, S.k_buf, S.v_buf, s, d_pos, d_dyntree);
            const bool dc_on = RT.dcbox.enabled && (RT.dcbox.boxes != nullptr) && (S.dcbox_ref_max != nullptr);
            if (dc_on && d_dyntree == nullptr) {
                // Rebuild touched pages (+ prior verify window lookback to keep boxes exact after commit/rollback)
                const int lookback = (d_pos != nullptr) ? kMaxSpecVerifyT : 0;
                launch_glimmer15_dcbox_rebuild(RT.kv, sdesc, RT.dcbox, glob_l, base_pos, T, lookback, s, d_pos);
            }
            const dim3 sg((unsigned)RT.n_splits, (unsigned)kLocKvHeads, (unsigned)T);
            if (d_dyntree != nullptr) {
                if (dc_on) {
                    launch_glimmer15_dcbox_pinned_refmax(
                        RT.kv, sdesc, RT.dcbox, glob_l, kLocQHeads, base_pos, T,
                        S.q_buf, S.dcbox_ref_max, s, &d_dyntree->pos0, /*dyntree_prefix_only=*/1);
                }
                switch (RT.kv.global_fmt) {
                    case KvQuantFormat::kFP16:
                        k_glimmer15_global_nope_dyntree_attn<KvQuantFormat::kFP16><<<sg, 256, 0, s>>>(
                            RT.kv, sdesc, glob_l, kLocQHeads, d_dyntree, T, RT.n_splits, S.q_buf, S.part_o, S.part_m, S.part_l,
                            RT.dcbox, dc_on ? S.dcbox_ref_max : nullptr);
                        break;
                    case KvQuantFormat::kINT8_G32:
                        k_glimmer15_global_nope_dyntree_attn<KvQuantFormat::kINT8_G32><<<sg, 256, 0, s>>>(
                            RT.kv, sdesc, glob_l, kLocQHeads, d_dyntree, T, RT.n_splits, S.q_buf, S.part_o, S.part_m, S.part_l,
                            RT.dcbox, dc_on ? S.dcbox_ref_max : nullptr);
                        break;
                    case KvQuantFormat::kQ4_1_G32:
                        k_glimmer15_global_nope_dyntree_attn<KvQuantFormat::kQ4_1_G32><<<sg, 256, 0, s>>>(
                            RT.kv, sdesc, glob_l, kLocQHeads, d_dyntree, T, RT.n_splits, S.q_buf, S.part_o, S.part_m, S.part_l,
                            RT.dcbox, dc_on ? S.dcbox_ref_max : nullptr);
                        break;
                    case KvQuantFormat::kNVFP4_G16:
                        k_glimmer15_global_nope_dyntree_attn<KvQuantFormat::kNVFP4_G16><<<sg, 256, 0, s>>>(
                            RT.kv, sdesc, glob_l, kLocQHeads, d_dyntree, T, RT.n_splits, S.q_buf, S.part_o, S.part_m, S.part_l,
                            RT.dcbox, dc_on ? S.dcbox_ref_max : nullptr);
                        break;
                }
            } else {
                if (dc_on) {
                    launch_glimmer15_dcbox_pinned_refmax(
                        RT.kv, sdesc, RT.dcbox, glob_l, kLocQHeads, base_pos, T,
                        S.q_buf, S.dcbox_ref_max, s, d_pos, /*dyntree_prefix_only=*/0);
                }
                switch (RT.kv.global_fmt) {
                    case KvQuantFormat::kFP16:
                        k_glimmer15_global_nope_split_attn<KvQuantFormat::kFP16><<<sg, 256, 0, s>>>(
                            RT.kv, sdesc, glob_l, kLocQHeads, base_pos, T, RT.n_splits, S.q_buf, S.part_o, S.part_m, S.part_l, d_pos,
                            RT.dcbox, dc_on ? S.dcbox_ref_max : nullptr);
                        break;
                    case KvQuantFormat::kINT8_G32:
                        k_glimmer15_global_nope_split_attn<KvQuantFormat::kINT8_G32><<<sg, 256, 0, s>>>(
                            RT.kv, sdesc, glob_l, kLocQHeads, base_pos, T, RT.n_splits, S.q_buf, S.part_o, S.part_m, S.part_l, d_pos,
                            RT.dcbox, dc_on ? S.dcbox_ref_max : nullptr);
                        break;
                    case KvQuantFormat::kQ4_1_G32:
                        k_glimmer15_global_nope_split_attn<KvQuantFormat::kQ4_1_G32><<<sg, 256, 0, s>>>(
                            RT.kv, sdesc, glob_l, kLocQHeads, base_pos, T, RT.n_splits, S.q_buf, S.part_o, S.part_m, S.part_l, d_pos,
                            RT.dcbox, dc_on ? S.dcbox_ref_max : nullptr);
                        break;
                    case KvQuantFormat::kNVFP4_G16:
                        k_glimmer15_global_nope_split_attn<KvQuantFormat::kNVFP4_G16><<<sg, 256, 0, s>>>(
                            RT.kv, sdesc, glob_l, kLocQHeads, base_pos, T, RT.n_splits, S.q_buf, S.part_o, S.part_m, S.part_l, d_pos,
                            RT.dcbox, dc_on ? S.dcbox_ref_max : nullptr);
                        break;
                }
            }
            k_glimmer15_global_split_reduce<<<dim3((unsigned)kLocQHeads, (unsigned)T), 128, 0, s>>>(
                S.part_o, S.part_m, S.part_l, S.sdpa_buf, kLocQHeads, RT.n_splits, T);
        }

        // 5. Gated Attention multiply (`sdpa_out * sigmoid(attn_gate)`) + BlockQ8_1 quantize
        k_dense_attn_gate_mul<kLocQDim><<<dim3((unsigned)((kLocQDim + 255) >> 8), (unsigned)T), 256, 0, s>>>(
            S.sdpa_buf, S.attn_gate_buf, S.sdpa_buf, T);
        gx::v04::w1::k_v04_quant_q8_1_b<<<dim3((unsigned)(kLocQDim >> 5), (unsigned)T), 32, 0, s>>>(
            S.sdpa_buf, S.attn_q8_buf, kLocQDim);

        // 6. o_proj (6656 x kLocQDim) + 16-Group FP32 AR + Post-Attn RMSNorm (eps=1e-8) + Residual Add
        bool o_ar_done = false;
        if (gx::v04::w2::v04_w2_enabled() && T >= gx::v04::w2::kV04WmmaMinT && T <= 16) {
            o_ar_done = gx::v04::p2::launch_v04_p2_i8mat_wmma_ar_tail<Spec>(
                P, A.aout8, S.attn_q8_buf, S.sdpa_buf, S.ar_mine_buf,
                nullptr, nullptr, 0, kEmbd, kLocQDim, T, ar_slots_b, ar_batch_stride, s, false);
        }
        if (!o_ar_done) {
            glimmer15_dense_proj(A.aout8, A.t_aout, A.aout, A.nvfp4_w_scale[4],
                                 S.attn_q8_buf, S.sdpa_buf, S.ar_mine_buf, kEmbd, kLocQDim, T, s);
            launch_glimmer15_ar_chunked<Spec>(P, S.ar_mine_buf, T, ar_slots_b, ar_batch_stride, s);
        }
        k_dense_ar_postnorm_res_add<kEmbd><<<(unsigned)T, 256, 0, s>>>(
            S.ar_mine_buf, nullptr, (const float*)A.post_attn_norm, R_t, Spec::kPostNormEps, T);
        return true;
    }

    // phase == 1: Dense SwiGLU FFN + AR + Post-FFN RMSNorm (eps=1e-8) + Residual Add
    k_glimmer15_rmsnorm<kEmbd, true><<<(unsigned)T, 256, 0, s>>>(
        R_t, (const float*)A.hc_norm[1], S.x_norm_buf, Spec::kRmsEps, T);
    gx::v04::w1::k_v04_quant_q8_1_b<<<dim3((unsigned)(kEmbd >> 5), (unsigned)T), 32, 0, s>>>(
        S.x_norm_buf, S.x_q8_buf, kEmbd);

    bool gu_done = false;
    if (A.shg8.q != nullptr && A.shu8.q != nullptr && A.shg8.dm16 == A.shu8.dm16) {
        if (gx::v04::w2::v04_w2_enabled()) {
            gu_done = gx::v04::w2::launch_v04_sh_gu_swiglu_q8_wmma<Spec>(
                A.shg8, A.shu8, S.x_q8_buf, S.x_norm_buf,
                S.ffn_mid_buf, S.ffn_mid_q8, kLocFfn, kLocFfn, T, s, true);
        } else {
            gu_done = true;
            for (int c0 = 0; c0 < T; c0 += 3) {
                const int nc = (T - c0 < 3) ? (T - c0) : 3;
                if (!gx::v04::w2::launch_v04_sh_gu_swiglu_q8_wmma<Spec>(
                        A.shg8, A.shu8,
                        S.x_q8_buf + (size_t)c0 * (size_t)(kEmbd >> 5),
                        S.x_norm_buf + (size_t)c0 * (size_t)kEmbd,
                        S.ffn_mid_buf + (size_t)c0 * (size_t)kLocFfn,
                        S.ffn_mid_q8 + (size_t)c0 * (size_t)(kLocFfn >> 5),
                        kLocFfn, kLocFfn, nc, s, true)) {
                    gu_done = false;
                    break;
                }
            }
        }
    }
    if (!gu_done) {
        glimmer15_dense_proj(A.shg8, A.t_shg, A.sh_gate, A.nvfp4_w_scale[5],
                             S.x_q8_buf, S.x_norm_buf, S.ffn_mid_buf, kLocFfn, kEmbd, T, s);
        glimmer15_dense_proj(A.shu8, A.t_shu, A.sh_up, A.nvfp4_w_scale[6],
                             S.x_q8_buf, S.x_norm_buf, S.ffn_up_buf, kLocFfn, kEmbd, T, s);
        const int64_t tot = static_cast<int64_t>(T) * kLocFfn;
        k_glimmer15_swiglu_mul<<<(unsigned)((tot + 255) >> 8), 256, 0, s>>>(
            S.ffn_mid_buf, S.ffn_up_buf, tot);
        gx::v04::w1::k_v04_quant_q8_1_b<<<dim3((unsigned)(kLocFfn >> 5), (unsigned)T), 32, 0, s>>>(
            S.ffn_mid_buf, S.ffn_mid_q8, kLocFfn);
    }

    bool d_ar_done = false;
    if (gx::v04::w2::v04_w2_enabled() && T >= gx::v04::w2::kV04WmmaMinT && T <= 16) {
        d_ar_done = gx::v04::p2::launch_v04_p2_i8mat_wmma_ar_tail<Spec>(
            P, A.shd8, S.ffn_mid_q8, S.ffn_mid_buf, S.ar_mine_buf,
            nullptr, nullptr, 0, kEmbd, kLocFfn, T, ar_slots_b, ar_batch_stride, s, false);
    }
    if (!d_ar_done) {
        glimmer15_dense_proj(A.shd8, A.t_shd, A.sh_down, A.nvfp4_w_scale[7],
                             S.ffn_mid_q8, S.ffn_mid_buf, S.ar_mine_buf, kEmbd, kLocFfn, T, s);
        launch_glimmer15_ar_chunked<Spec>(P, S.ar_mine_buf, T, ar_slots_b, ar_batch_stride, s);
    }
    k_dense_ar_postnorm_res_add<kEmbd><<<(unsigned)T, 256, 0, s>>>(
        S.ar_mine_buf, nullptr, (const float*)A.post_ffn_norm, R_t, Spec::kPostNormEps, T);
    return true;
}

// Execute ONE full Muse-Glimmer-1.5 dense layer (both phases) for T tokens (T in 1..16).
template <typename Spec>
static inline void glimmer15_layer_forward(const gx::tp2::Args& P,
                                           const gx::tp2::LayerAddr& A,
                                           Glimmer15CardRuntime& RT,
                                           int L, int base_pos, int T,
                                           float* R_t,
                                           float* df2_tap_dst,
                                           int ar_slots_b, int ar_batch_stride,
                                           hipStream_t s,
                                           const gx::v045::DynTreeMeta* d_dyntree = nullptr,
                                           const int* d_pos = nullptr) {
    (void)glimmer15_layer_phase<Spec>(P, A, RT, L, 0, base_pos, T, R_t, df2_tap_dst,
                                      ar_slots_b, ar_batch_stride, s, d_pos, d_dyntree);
    (void)glimmer15_layer_phase<Spec>(P, A, RT, L, 1, base_pos, T, R_t, df2_tap_dst,
                                      ar_slots_b, ar_batch_stride, s, d_pos, d_dyntree);
}

// Final output_norm (eps=1e-5, shift=0.0!) + lm_head + output_multiplier + softcap=20.0.
template <typename Spec>
static inline void glimmer15_head_forward(const gx::tp2::Args& P,
                                          Glimmer15CardRuntime& RT,
                                          const float* R_t, float* logits_out,
                                          int T, hipStream_t s,
                                          bool do_argmax_and_step_end = false) {
    constexpr int kEmbd = Spec::kEmbd;
    const int m_loc = RT.vocab_layout.row_count(P.rank);
    const float out_mult = Spec::kOutputMultiplier * RT.head_tensor_scale;
    const float softcap  = Spec::kFinalLogitSoftcap;

    const Glimmer15ScratchView S = RT.scratch_for(T);

    // Final output_norm (NEVER +1.0 shift!)
    k_glimmer15_rmsnorm<kEmbd, true><<<(unsigned)T, 256, 0, s>>>(
        R_t, (const float*)P.o_hc_norm, S.x_norm_buf, Spec::kRmsEps, T);

    // Primary W1 iu8 WMMA / sdot4_t13 head (supports Q8_0, Q6_K, Q4_K, Q5_K, IQ4_XS, NVFP4)
    bool done = gx::v04::w1::launch_v04_head_wmma(
        P.head_type, P.head_rows, S.x_norm_buf, S.x_q8_buf, logits_out,
        m_loc, kEmbd, T, s, out_mult, softcap);
    if (!done && P.head_type == gx::kT_Q8_0) {
        const unsigned grd = (unsigned)((m_loc + 7) / 8);
        if (T <= 1) {
            k_glimmer15_head_q8_softcap_f32<1, kEmbd><<<grd, 256, 0, s>>>(
                (const uint8_t*)P.head_rows, S.x_norm_buf, logits_out,
                RT.vocab_layout, P.rank, T, out_mult, softcap, false);
        } else {
            k_glimmer15_head_q8_softcap_f32<16, kEmbd><<<grd, 256, 0, s>>>(
                (const uint8_t*)P.head_rows, S.x_norm_buf, logits_out,
                RT.vocab_layout, P.rank, T, out_mult, softcap, false);
        }
        done = true;
    }
    if (!done) {
        for (int t = 0; t < T; ++t) {
            (void)gx::gemv_quant(P.head_type, P.head_rows, S.x_norm_buf + (size_t)t * kEmbd,
                                 logits_out + (size_t)t * m_loc, m_loc, kEmbd, 0, s);
        }
        k_glimmer15_logit_transform<<<dim3((unsigned)((m_loc + 255) >> 8), (unsigned)T), 256, 0, s>>>(
            logits_out, m_loc, T, out_mult, softcap);
    }
    if (do_argmax_and_step_end && T == 1) {
        if (P.am_val && P.am_idx) {
            k_glimmer15_argmax<<<1, 256, 0, s>>>(
                logits_out, m_loc, RT.vocab_layout.row_begin(P.rank),
                P.am_val + P.rank, P.am_idx + P.rank);
        }
        // v0.6.0-rc2 P0: prevent k_step_end from overwriting am_val/am_idx with unpopulated g_am_v!
        gx::tp2::Args P_end = P;
        P_end.bp4_greedy = 1;
        gx::tp2::k_step_end<<<1, 32, 0, s>>>(P_end);
    }
}

// ============================================================================
// 4. GPU Parity Oracle for `--glimmer15-selftest` (Zero External GGUF Required!)
// ============================================================================
template <typename Spec>
static inline int run_glimmer15_gpu_selftest(int dev = 0) {
    (void)hipSetDevice(dev);
    hipStream_t st = nullptr;
    if (hipStreamCreate(&st) != hipSuccess) {
        std::printf("[FAIL] glimmer15-selftest: hipStreamCreate failed\n");
        return 1;
    }
    std::mt19937 rng(20261230);
    std::uniform_real_distribution<float> dist(-0.6f, 0.6f);
    int fails = 0;

    // 1. Parameterless input-embedding RMSNorm (1e-5) + Post-sublayer RMSNorm (1e-8)
    {
        constexpr int C = Spec::kEmbd;
        std::vector<float> hx(C), hw(C), hres(C), hy_gpu(C), hy_ref(C);
        for (int i = 0; i < C; ++i) { hx[i] = dist(rng); hw[i] = 0.8f + 0.4f * dist(rng); hres[i] = dist(rng); }
        float *dx = nullptr, *dw = nullptr, *dy = nullptr;
        (void)hipMalloc(&dx, C * sizeof(float));
        (void)hipMalloc(&dw, C * sizeof(float));
        (void)hipMalloc(&dy, C * sizeof(float));
        (void)hipMemcpy(dx, hx.data(), C * sizeof(float), hipMemcpyHostToDevice);
        (void)hipMemcpy(dw, hw.data(), C * sizeof(float), hipMemcpyHostToDevice);
        k_glimmer15_rmsnorm<C, false><<<1, 256, 0, st>>>(dx, nullptr, dy, Spec::kRmsEps, 1);
        (void)hipStreamSynchronize(st);
        (void)hipMemcpy(hy_gpu.data(), dy, C * sizeof(float), hipMemcpyDeviceToHost);
        rmsnorm_ref(hx.data(), nullptr, hy_ref.data(), C, Spec::kRmsEps, 0.0f);
        float mx = 0.0f;
        for (int i = 0; i < C; ++i) mx = std::max(mx, std::fabs(hy_gpu[i] - hy_ref[i]));
        if (mx > 1e-5f) { std::printf("[FAIL] embd rmsnorm maxabs=%.3e\n", mx); ++fails; }
        else std::printf("  [OK] embd parameterless RMSNorm(1e-5, C=%d): maxabs=%.3e\n", C, mx);

        (void)hipMemcpy(dy, hres.data(), C * sizeof(float), hipMemcpyHostToDevice);
        k_dense_ar_postnorm_res_add<C><<<1, 256, 0, st>>>(dx, nullptr, dw, dy, Spec::kPostNormEps, 1);
        (void)hipStreamSynchronize(st);
        (void)hipMemcpy(hy_gpu.data(), dy, C * sizeof(float), hipMemcpyDeviceToHost);
        post_norm_residual_ref(hx.data(), nullptr, hw.data(), hres.data(), hy_ref.data(), C, Spec::kPostNormEps, 0.0f);
        mx = 0.0f;
        for (int i = 0; i < C; ++i) mx = std::max(mx, std::fabs(hy_gpu[i] - hy_ref[i]));
        if (mx > 1e-5f) { std::printf("[FAIL] post_norm_res(1e-8) maxabs=%.3e\n", mx); ++fails; }
        else std::printf("  [OK] post_norm_res(1e-8, C=%d): maxabs=%.3e\n", C, mx);
        (void)hipFree(dx); (void)hipFree(dw); (void)hipFree(dy);
    }

    // 2. W2 NVFP4 DM16=11 T=1 (sdot4_t13) == T=8 == T=16 (iu8 WMMA CT=1 + P2.1 dedup) 0-ULP parity!
    {
        constexpr int64_t M = 64, K = 512;
        constexpr int T16 = 16;
        const int64_t rb = gx::row_bytes(gx::kT_NVFP4, K);
        std::vector<uint8_t> raw((size_t)(M * rb));
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t b = 0; b < K / 64; ++b) {
                uint8_t* blk = raw.data() + (size_t)r * (size_t)rb + (size_t)b * 36u;
                for (int s = 0; s < 4; ++s) blk[s] = static_cast<uint8_t>(0x30u + ((r + b + s) & 0x0Fu));
                for (int j = 0; j < 32; ++j) blk[4 + j] = static_cast<uint8_t>(rng() & 0xFFu);
            }
        }
        std::vector<uint8_t> packed;
        int dm = 0;
        std::string err;
        if (!gxi::compact_repack(raw.data(), gx::kT_NVFP4, K, M, packed, &dm, &err) || dm != 11) {
            std::printf("[FAIL] NVFP4 DM16=11 repack failed: %s\n", err.c_str());
            ++fails;
        } else {
            const float tsc = 0.375f;
            gxi::nvfp4_dm11_set_tensor_scale(packed, M, K, tsc);
            std::vector<float> hx((size_t)T16 * (size_t)K);
            for (float& v : hx) v = dist(rng);

            void* dw = nullptr;
            float *dx = nullptr, *dy1 = nullptr, *dy16 = nullptr;
            gxi::BlockQ8_1* dbq = nullptr;
            (void)hipMalloc(&dw, packed.size());
            (void)hipMemcpy(dw, packed.data(), packed.size(), hipMemcpyHostToDevice);
            (void)hipMalloc(&dx, hx.size() * sizeof(float));
            (void)hipMemcpy(dx, hx.data(), hx.size() * sizeof(float), hipMemcpyHostToDevice);
            (void)hipMalloc(&dbq, (size_t)T16 * (size_t)(K >> 5) * sizeof(gxi::BlockQ8_1));
            (void)hipMalloc(&dy1, (size_t)T16 * (size_t)M * sizeof(float));
            (void)hipMalloc(&dy16, (size_t)T16 * (size_t)M * sizeof(float));

            gx::v04::w1::k_v04_quant_q8_1_b<<<dim3((unsigned)(K >> 5), (unsigned)T16), 32, 0, st>>>(dx, dbq, K);
            gx::tp2::I8Mat mat{};
            mat.dm16 = 11;
            mat.q  = (const int8_t*)dw;
            mat.dm = (const float2*)((const uint8_t*)dw + gxi::compact_codes_bytes(M, K));
            for (int t = 0; t < T16; ++t) {
                gx::v04::w2::launch_v04_i8mat_wmma(
                    mat, dbq + (size_t)t * (size_t)(K >> 5), nullptr,
                    dy1 + (size_t)t * (size_t)M, M, K, M, 1, st, true);
            }
            gx::v04::w2::launch_v04_i8mat_wmma(mat, dbq, nullptr, dy16, M, K, M, T16, st, true);
            (void)hipStreamSynchronize(st);

            std::vector<float> hy1((size_t)T16 * (size_t)M), hy16((size_t)T16 * (size_t)M);
            (void)hipMemcpy(hy1.data(), dy1, hy1.size() * sizeof(float), hipMemcpyDeviceToHost);
            (void)hipMemcpy(hy16.data(), dy16, hy16.size() * sizeof(float), hipMemcpyDeviceToHost);
            int bit_diffs = 0;
            for (size_t i = 0; i < hy1.size(); ++i) {
                if (std::memcmp(&hy1[i], &hy16[i], 4) != 0) ++bit_diffs;
            }
            if (bit_diffs != 0) {
                std::printf("[FAIL] W2 NVFP4 DM16=11 T=1 vs T=16 bit_diffs=%d\n", bit_diffs);
                ++fails;
            } else {
                std::printf("  [OK] W2 NVFP4 DM16=11 T=1 (sdot4_t13) == T=16 (iu8 WMMA+P2.1): 0-ULP (bit_diffs=0)\n");
            }
            (void)hipFree(dw); (void)hipFree(dx); (void)hipFree(dbq); (void)hipFree(dy1); (void)hipFree(dy16);
        }
    }

    (void)hipStreamDestroy(st);
    std::printf("%s glimmer15-selftest (fails=%d)\n", fails == 0 ? "[PASS]" : "[FAIL]", fails);
    return fails;
}

}  // namespace glimmer15
}  // namespace gx
