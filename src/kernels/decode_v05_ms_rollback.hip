// src/kernels/decode_v05_ms_rollback.hip — gfx11-engine v0.5.0 Track S3:
// ReplaySSM (arXiv:2610.13778v1) Zero-Snapshot Multi-Slot Lazy Verify & Single-Launch Commit
//
// Standing invariants:
//   - ZERO B * 30..54 MiB pre-verify GDN/conv/PLE/indexer snapshot allocations or D2D copies!
//   - Strictly outside gx::tp2::Args (0 bytes added to Args).
//   - 100% parameterized on Spec::* (QfnSpec, Qfn_TP1_Spec, Qwen4_35B_TP2_Spec, Qwen4_35B_TP1_Spec).
//   - GX_KACQ() at entry of every __global__ kernel.
//   - 0 VGPR spills, 0 private scratch, 0 grid arrival barriers (GUARDRAILS §1.3),
//     0 AMDGPUPromoteAlloca (GUARDRAILS §1.13).
//   - Locked 4-tap conv FMA order matching GUARDRAILS §3.10 & d4_tree::gdn_conv4_dot:
//       s = w1 * h1; s = fmaf(w0, h0, s); s = fmaf(w2, h2, s); s = fmaf(w3, x, s);
//   - Exact 0-ULP (0 bit diffs) vs sequential T=1 and k_gdn_commit_all_b / k_ple_ring_push_all_b /
//     k_idx_k_append_ms, honoring v0.3.5 MropeDevState (slot_delta, slot_open, mrope_idx_grp_pos).
//
// Compiles cleanly in THREE modes:
//   1. Pure C++20 host oracle (g++ -O3 -std=c++20 -march=x86-64-v3 -I src) via #if !defined(__HIP_DEVICE_COMPILE__)
//   2. Standalone gfx1100 ISA probe (clang++ --offload-arch=gfx1100 -DGX_KACQ_ENABLE -I src)
//   3. Integrated inside gx::tp2 (templated SlotStateT / LayerT bind directly to SlotDevState / LayerAddr)
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>

#include "common/model_spec.hpp"
#include "kernels/kacq_s50.cuh"
#include "vision/vis_types.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

#ifndef GX_V05_HD
#  if defined(__HIPCC__)
#    define GX_V05_HD __host__ __device__ __forceinline__
#  else
#    define GX_V05_HD static inline
#  endif
#endif

namespace gx {
namespace v05 {

// ============================================================================
// Constants & POD Descriptors (0 bytes added to gx::tp2::Args)
// ============================================================================
static constexpr int   kMaxCommitSlotsV05  = 32;  // covers B=1..16 ragged spec & B=17..32 non-spec
static constexpr int   kMaxGdnLayersV05    = 48;  // >= QFN (36) & 35B (30)
static constexpr int   kMaxLocQkHeadsV05   = 16;  // >= TP=2 (8) & TP=1 (16)
static constexpr int   kPleHistV05         = 9;
static constexpr int   kNrotV05            = 64;
static constexpr float kRmsEpsV05          = 1e-6f;
static constexpr float kRopeBaseV05        = 1e7f;

#if defined(__HIPCC__)
using HalfElemV05 = __half;
#else
using HalfElemV05 = uint16_t;
#endif

// Standalone POD views mirroring gx::tp2::SlotDevState and gx::tp2::LayerAddr field names
// so kernels instantiate directly on BOTH standalone structs AND gx::tp2::{SlotDevState, LayerAddr}.
struct SlotStatePtrsV05 {
    float*       conv_base;  // [kLayers * kGdnQkvLoc * 4]
    float*       ssm_base;   // [kLayers * kLocVHeads * 128 * 128]
    float*       ple_hist;   // [kD * kPleHistV05]
    HalfElemV05* idx_pool;   // [kQsaLayers * (idx_blocks + 1) * 128]
    float*       idx_dead;   // [kQsaLayers * 128]
    float*       idx_tail;   // [kQsaLayers * 3 * 128]
};

struct LayerPtrsV05 {
    const void* conv;        // float [kGdnQkvLoc * 4]
    const void* alpha;       // uint16_t bf16 [kLocVHeads * kEmbd]
    const void* beta;        // uint16_t bf16 [kLocVHeads * kEmbd]
    const void* ssm_a;       // float [kLocVHeads]
    const void* dt;          // float [kLocVHeads]
    const void* ssm_norm;    // float [kGdnHeadDim]
    const void* idx_kn;      // float [kIdxDim]
    int         idx_on;      // 1 if QSA indexer enabled on this layer
};

// POD device descriptor for multi-slot ReplaySSM lazy verify & single-launch commit.
// Carries per-active-slot span/accept metadata + M-RoPE (slot_delta, slot_open) for up to 32
// concurrent slots (supporting all 64 logical slot IDs), while also supporting direct read from
// v0.3.5 gx::vis::MropeDevState* (g_mrope_dev) when `use_mrope_dev != 0`.
struct RaggedCommitDesc {
    int                   n_dec;
    int                   use_mrope_dev;
    int                   slot_ids[kMaxCommitSlotsV05];
    int                   span_off[kMaxCommitSlotsV05];
    int                   span_len[kMaxCommitSlotsV05];
    int                   accept_len[kMaxCommitSlotsV05];
    int                   pos0[kMaxCommitSlotsV05];
    int32_t               slot_delta[kMaxCommitSlotsV05];
    gx::vis::MropeOpenGrp slot_open[kMaxCommitSlotsV05];
};

static_assert(std::is_trivially_copyable_v<RaggedCommitDesc>,
              "RaggedCommitDesc must be trivially copyable POD for device upload");
static_assert(std::is_standard_layout_v<RaggedCommitDesc>,
              "RaggedCommitDesc must be standard layout POD");

static inline RaggedCommitDesc make_empty_commit_desc() noexcept {
    RaggedCommitDesc d{};
    d.n_dec = 0;
    d.use_mrope_dev = 0;
    for (int i = 0; i < kMaxCommitSlotsV05; ++i) {
        d.slot_ids[i] = 0;
        d.span_off[i] = 0;
        d.span_len[i] = 0;
        d.accept_len[i] = 0;
        d.pos0[i] = 0;
        d.slot_delta[i] = 0;
        d.slot_open[i] = gx::vis::kInactiveOpenGrp;
    }
    return d;
}

static inline void fill_commit_desc_mrope(RaggedCommitDesc& d,
                                          const gx::vis::MropeDevState& ms) noexcept {
    const int n = (d.n_dec < kMaxCommitSlotsV05) ? d.n_dec : kMaxCommitSlotsV05;
    for (int i = 0; i < n; ++i) {
        const int sid = d.slot_ids[i];
        if (sid >= 0 && sid < gx::vis::kMaxMropeSlots) {
            d.slot_delta[i] = ms.slot_delta[sid];
            d.slot_open[i]  = ms.slot_open[sid];
        } else {
            d.slot_delta[i] = 0;
            d.slot_open[i]  = gx::vis::kInactiveOpenGrp;
        }
    }
}

// ============================================================================
// Locked 0-ULP Numeric Primitives (GUARDRAILS §3.10)
// ============================================================================
// Exact gfx1100 ISA order matching k_gdn_qkvz_conv (T=1), k_gdn_conv_b, and d4_tree::gdn_conv4_dot:
//   v_mul_f32(w1, h1) -> v_fmac_f32(w0, h0) -> v_fmac_f32(w2, h2) -> v_fmac_f32(w3, x)
GX_V05_HD float gdn_conv4_dot_v05(float w0, float w1, float w2, float w3,
                                  float h0, float h1, float h2, float x) {
    float s = w1 * h1;
    s = fmaf(w0, h0, s);
    s = fmaf(w2, h2, s);
    s = fmaf(w3, x, s);
    return s;
}

GX_V05_HD float bf2f_v05(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f = 0.0f;
    __builtin_memcpy(&f, &u, sizeof(float));
    return f;
}

#if defined(__HIPCC__)
__device__ __forceinline__ float sigm_v05(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

__device__ __forceinline__ float silu_v05(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

// Exact 0-ULP 2-barrier 128-thread wave32 reduction (identical IEEE-754 tree to w4a_prod::block_red_128).
__device__ __forceinline__ float block_red_128_v05(float v, float* sm) {
    const int tid = (int)threadIdx.x;
    if (tid < 128) sm[tid] = v;
    __syncthreads();
    if (tid < 32) {
        float x = (sm[tid] + sm[tid + 64]) + (sm[tid + 32] + sm[tid + 96]);
        x += __shfl_down(x, 16, 32);
        x += __shfl_down(x,  8, 32);
        x += __shfl_down(x,  4, 32);
        x += __shfl_down(x,  2, 32);
        x += __shfl_down(x,  1, 32);
        if (tid == 0) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

// ============================================================================
// Device Completion Atomics (Lock-Free Last-Block-Out — ZERO Grid Barriers!)
// ============================================================================
static __device__ unsigned g_v05_gdn_verify_done[kMaxCommitSlotsV05 * gx::kMaxLocVHeads];
static __device__ unsigned g_v05_convk_read_done[kMaxCommitSlotsV05 * kMaxGdnLayersV05 * kMaxLocQkHeadsV05];

#if !GX_ACTIVE_IS_HY41
// ============================================================================
// 1. ReplaySSM Zero-Snapshot Multi-Slot Lazy Verify GDN Kernel
//    Grid:  dim3(Spec::kLocVHeads, Spec::kGdnStateSplits, desc->n_dec)
//    Block: 128 threads (NW = 4, RN = 32)
//    Reads slots[sid].{ssm_base, conv_base} READ-ONLY into registers, advances across
//    [span_off[i] .. span_off[i] + span_len[i]) writing exact 0-ULP ssm_o_t WITHOUT mutating
//    ssm_base or conv_base!
// ============================================================================
template <typename Spec, int NW = 4, typename SlotStateT = SlotStatePtrsV05,
          typename LayerT = LayerPtrsV05>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_gdn_lazy_verify_ms_v05(const LayerT* __restrict__ lay_dev, int L,
                         const RaggedCommitDesc* __restrict__ desc,
                         const SlotStateT* __restrict__ slots,
                         const float* __restrict__ qkv_L,
                         const float* __restrict__ mixed_L,
                         const float* __restrict__ z_L,
                         float* __restrict__ ssm_o_L,
                         float* __restrict__ bo_L = nullptr) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr unsigned kLastSplit = (unsigned)(Spec::kGdnStateSplits - 1);
    static_assert(Spec::kLocVHeads <= gx::kMaxLocVHeads,
                  "k_gdn_lazy_verify_ms_v05: kLocVHeads exceeds kMaxLocVHeads");
    static_assert(HD == 128 && (HD % NW) == 0,
                  "k_gdn_lazy_verify_ms_v05 expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32,
                  "k_gdn_lazy_verify_ms_v05 expects 32 cols per split");
    static_assert(Spec::kLocVHeads == Spec::kLocQkHeads * Spec::kGdnVPerQk,
                  "k_gdn_lazy_verify_ms_v05 head ratio invariant");

    const int lv       = (int)blockIdx.x;
    const int split    = (int)blockIdx.y;
    const int active_i = (int)blockIdx.z;
    if (active_i >= desc->n_dec) return;

    const int off = desc->span_off[active_i];
    const int len = desc->span_len[active_i];
    if (len <= 0) return;

    const int sid  = desc->slot_ids[active_i];
    const int lqh  = lv % Spec::kLocQkHeads;
    const int tid  = (int)threadIdx.x;
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int col  = split * 32 + lane;
    const int r0   = wp * RN;

    const LayerT& LA = lay_dev[L];
    const float* cw  = (const float*)LA.conv;
    const SlotStateT& st = slots[sid];

    // READ-ONLY pointers into live slot state (never written during verify!)
    const float* c_src = st.conv_base + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    const float* S0 =
        st.ssm_base + ((size_t)L * (size_t)Spec::kLocVHeads + (size_t)lv) * (size_t)HD * (size_t)HD;

    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S0[(size_t)(r0 + r) * (size_t)HD + (size_t)col];

    // Register-resident 4-tap conv history for q, k (all 128 threads) and v (warp 0 only).
    // Conv weights are read directly from GL1/L2 constant cw[] to keep VGPRs tight (0 spills).
    const int q_ch = lqh * HD + tid;
    float hq0 = c_src[(size_t)q_ch * 4u + 0u];
    float hq1 = c_src[(size_t)q_ch * 4u + 1u];
    float hq2 = c_src[(size_t)q_ch * 4u + 2u];

    const int k_ch = kKOff + lqh * HD + tid;
    float hk0 = c_src[(size_t)k_ch * 4u + 0u];
    float hk1 = c_src[(size_t)k_ch * 4u + 1u];
    float hk2 = c_src[(size_t)k_ch * 4u + 2u];

    const int v_ch = kVOff + lv * HD + col;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    if (wp == 0) {
        hv0 = c_src[(size_t)v_ch * 4u + 0u];
        hv1 = c_src[(size_t)v_ch * 4u + 1u];
        hv2 = c_src[(size_t)v_ch * 4u + 2u];
    }

    __shared__ float sk[HD];
    __shared__ float sq[HD];
    __shared__ float sv[32];
    __shared__ float sb2[2];
    __shared__ float smred[HD];
    __shared__ float sh_chain[32];

    const uint16_t* arow = (const uint16_t*)LA.alpha + (size_t)lv * (size_t)Spec::kEmbd;
    const uint16_t* brow = (const uint16_t*)LA.beta + (size_t)lv * (size_t)Spec::kEmbd;
    const float* av = (const float*)LA.ssm_a;
    const float* dv = (const float*)LA.dt;
    const float* vh = (const float*)LA.ssm_norm;

    for (int step = 0; step < len; ++step) {
        const int t = off + step;
        const float* qkvt = qkv_L + (size_t)t * (size_t)Spec::kGdnQkvLoc;
        const float* mixt = mixed_L + (size_t)t * (size_t)Spec::kEmbd;

        // Locked 0-ULP 4-tap conv for q, k, and v (GUARDRAILS §3.10)
        const float xq = qkvt[q_ch];
        const float sq_raw = silu_v05(gdn_conv4_dot_v05(
            cw[(size_t)q_ch * 4u + 0u], cw[(size_t)q_ch * 4u + 1u],
            cw[(size_t)q_ch * 4u + 2u], cw[(size_t)q_ch * 4u + 3u],
            hq0, hq1, hq2, xq));
        hq0 = hq1;
        hq1 = hq2;
        hq2 = xq;
        sq[tid] = sq_raw;

        const float xk = qkvt[k_ch];
        const float sk_raw = silu_v05(gdn_conv4_dot_v05(
            cw[(size_t)k_ch * 4u + 0u], cw[(size_t)k_ch * 4u + 1u],
            cw[(size_t)k_ch * 4u + 2u], cw[(size_t)k_ch * 4u + 3u],
            hk0, hk1, hk2, xk));
        hk0 = hk1;
        hk1 = hk2;
        hk2 = xk;
        sk[tid] = sk_raw;

        if (wp == 0) {
            const float xv = qkvt[v_ch];
            sv[lane] = silu_v05(gdn_conv4_dot_v05(
                cw[(size_t)v_ch * 4u + 0u], cw[(size_t)v_ch * 4u + 1u],
                cw[(size_t)v_ch * 4u + 2u], cw[(size_t)v_ch * 4u + 3u],
                hv0, hv1, hv2, xv));
            hv0 = hv1;
            hv1 = hv2;
            hv2 = xv;
        }

        // Exact 0-ULP L2 norms of k and q (identical tree to w4c / T=1)
        const float sk2 = block_red_128_v05(sk_raw * sk_raw, smred);
        if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEpsV05);
        __syncthreads();
        sk[tid] *= sb2[0];

        const float sq2 = block_red_128_v05(sq_raw * sq_raw, smred);
        if (tid == 0) sb2[1] = rsqrtf(sq2 + kRmsEpsV05);
        __syncthreads();
        sq[tid] *= sb2[1];

        // Exact 0-ULP alpha & beta projection
        float sa = 0.0f, sb = 0.0f;
#pragma unroll 1
        for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
            const int i = it * (4 * HD) + tid;
            sa = fmaf(bf2f_v05(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
            sb = fmaf(bf2f_v05(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
            sa = fmaf(bf2f_v05(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
            sb = fmaf(bf2f_v05(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
            sa = fmaf(bf2f_v05(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
            sb = fmaf(bf2f_v05(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
            sa = fmaf(bf2f_v05(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
            sb = fmaf(bf2f_v05(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
        }
        sa = block_red_128_v05(sa, smred);
        __syncthreads();
        sb = block_red_128_v05(sb, smred);
        __syncthreads();
        if (tid == 0) {
            const float v = sa + dv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            const float bv = sigm_v05(sb);
            const float lv_g = sp * av[lv];
            if (bo_L != nullptr && split == 0) {
                bo_L[(size_t)t * (size_t)Spec::kEmbd + (size_t)lv] = bv;
                bo_L[(size_t)t * (size_t)Spec::kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv] = lv_g;
            }
            sb2[0] = bv;
            sb2[1] = __expf(lv_g);
        }
        __syncthreads();
        const float beta  = sb2[0];
        const float g_dec = sb2[1];

        // Exact 0-ULP sequential warp chain for kv = S^T * sk (order r = 0..127)
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (wp == w) {
                float acc = (w == 0) ? 0.0f : sh_chain[lane];
#pragma unroll
                for (int r = 0; r < RN; ++r) acc = fmaf(sr[r], sk[r0 + r], acc);
                sh_chain[lane] = acc;
            }
            __syncthreads();
        }
        const float kv    = sh_chain[lane];
        const float delta = fmaf(-g_dec, kv, sv[lane]) * beta;

        // Register-only recurrence advance (ZERO writes to ssm_base!)
#pragma unroll
        for (int r = 0; r < RN; ++r) {
            sr[r] = fmaf(g_dec, sr[r], sk[r0 + r] * delta);
        }
        __syncthreads();

        // Exact 0-ULP sequential warp chain for out = S_new^T * sq
#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (wp == w) {
                float acc = (w == 0) ? 0.0f : sh_chain[lane];
#pragma unroll
                for (int r = 0; r < RN; ++r) acc = fmaf(sr[r], sq[r0 + r], acc);
                sh_chain[lane] = acc;
            }
            __syncthreads();
        }
        if (wp == 0) {
            ssm_o_L[(size_t)t * (size_t)Spec::kGdnGateLoc + (size_t)lv * (size_t)HD + (size_t)col] =
                sh_chain[lane] * rsqrtf((float)HD);
        }
        __syncthreads();
    }

    // Lock-free last-block-out RMSNorm + gate epilogue across the 4 splits (ZERO grid barriers!)
    if (z_L == nullptr) return;
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_last;
    const int done_idx = active_i * gx::kMaxLocVHeads + lv;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_v05_gdn_verify_done[done_idx], 1u,
                                                     __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == kLastSplit) ? 1 : 0;
        if (is_last) {
            __hip_atomic_store(&g_v05_gdn_verify_done[done_idx], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
        sh_last = is_last;
    }
    __syncthreads();
    if (!sh_last) return;
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

    for (int step = 0; step < len; ++step) {
        const int t = off + step;
        const size_t goff = (size_t)t * (size_t)Spec::kGdnGateLoc + (size_t)lv * (size_t)HD;
        const float ov = ssm_o_L[goff + (size_t)tid];
        const float ss = block_red_128_v05(ov * ov, smred);
        if (tid == 0) sb2[1] = rsqrtf(ss / (float)HD + kRmsEpsV05);
        __syncthreads();
        ssm_o_L[goff + (size_t)tid] = ov * sb2[1] * vh[tid] * sigm_v05(z_L[goff + (size_t)tid]);
        __syncthreads();
    }
}

// ============================================================================
// 2. ReplaySSM Zero-Snapshot Single-Launch All-Layer Multi-Slot GDN Commit
//    Grid:  dim3(Spec::kLocVHeads, Spec::kGdnStateSplits, desc->n_dec * Spec::kGdnLayers)
//    Block: 128 threads (NW = 4, RN = 32)
//    Advances each active slot i's live slots[sid].{ssm_base, conv_base} IN-PLACE across its
//    exact accept_len[i] tokens with ZERO snapshot copies and ZERO data races (shared k_ch
//    conv writeback uses lock-free last-reader-out atomic ownership — 0 grid barriers!).
// ============================================================================
template <typename Spec, int NW = 4, typename SlotStateT = SlotStatePtrsV05,
          typename LayerT = LayerPtrsV05>
__global__ void __launch_bounds__(NW * 32, NW == 4 ? 4 : 2)
k_gdn_commit_multislot_v05(const LayerT* __restrict__ lay_dev, int maxt,
                           const RaggedCommitDesc* __restrict__ desc,
                           const SlotStateT* __restrict__ slots,
                           const float* __restrict__ qkv_t,
                           const float* __restrict__ mixed0) {
    GX_KACQ();
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int RN = HD / NW;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr int kGdnPerBlock = Spec::kQsaInterval - 1;
    static constexpr unsigned kKReaders = (unsigned)(Spec::kGdnVPerQk * Spec::kGdnStateSplits);
    static_assert(HD == 128 && (HD % NW) == 0,
                  "k_gdn_commit_multislot_v05 expects HD=128 divisible by NW");
    static_assert(Spec::kGdnStateSplits == HD / 32,
                  "k_gdn_commit_multislot_v05 expects 32 cols per split");
    static_assert(Spec::kLocVHeads == Spec::kLocQkHeads * Spec::kGdnVPerQk,
                  "k_gdn_commit_multislot_v05 head ratio invariant");
    static_assert(Spec::kGdnLayers <= kMaxGdnLayersV05 && Spec::kLocQkHeads <= kMaxLocQkHeadsV05,
                  "k_gdn_commit_multislot_v05 atomic counter ceiling exceeded");
    static_assert(Spec::kQsaInterval >= 2 && Spec::kLayers == Spec::kGdnLayers + Spec::kQsaLayers,
                  "k_gdn_commit_multislot_v05 layer geometry mismatch");

    const int lv       = (int)blockIdx.x;
    const int split    = (int)blockIdx.y;
    const int zg       = (int)blockIdx.z;
    const int active_i = zg / Spec::kGdnLayers;
    const int g        = zg - active_i * Spec::kGdnLayers;
    if (active_i >= desc->n_dec) return;

    const int off = desc->span_off[active_i];
    const int a   = desc->accept_len[active_i];
    if (a <= 0) return;

    const int L    = g + (g / kGdnPerBlock);
    const int sid  = desc->slot_ids[active_i];
    const int lqh  = lv % Spec::kLocQkHeads;
    const int tid  = (int)threadIdx.x;
    const int wp   = tid >> 5;
    const int lane = tid & 31;
    const int col  = split * 32 + lane;
    const int r0   = wp * RN;

    const LayerT& LA = lay_dev[L];
    const float* cw  = (const float*)LA.conv;
    const SlotStateT& st = slots[sid];

    float* c_live = st.conv_base + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
    const float* qkv_L = qkv_t + (size_t)L * (size_t)maxt * (size_t)Spec::kGdnQkvLoc;
    const float* mix_L = mixed0 + (size_t)L * (size_t)maxt * (size_t)Spec::kEmbd;

    float* S =
        st.ssm_base + ((size_t)L * (size_t)Spec::kLocVHeads + (size_t)lv) * (size_t)HD * (size_t)HD;

    // Load live SSM state ONCE (disjoint per (active_i, L, lv, split))
    float sr[RN];
#pragma unroll
    for (int r = 0; r < RN; ++r) sr[r] = S[(size_t)(r0 + r) * (size_t)HD + (size_t)col];

    // Load live `k` conv state & weights (shared read across kKReaders blocks; race-free writeback below)
    const int k_ch = kKOff + lqh * HD + tid;
    float hk0 = c_live[(size_t)k_ch * 4u + 0u];
    float hk1 = c_live[(size_t)k_ch * 4u + 1u];
    float hk2 = c_live[(size_t)k_ch * 4u + 2u];
    const float wk0 = cw[(size_t)k_ch * 4u + 0u];
    const float wk1 = cw[(size_t)k_ch * 4u + 1u];
    const float wk2 = cw[(size_t)k_ch * 4u + 2u];
    const float wk3 = cw[(size_t)k_ch * 4u + 3u];

    // Load live `v` conv state & weights in warp 0 ONLY (disjoint per (active_i, L, lv, split))
    const int v_ch = kVOff + lv * HD + col;
    float hv0 = 0.0f, hv1 = 0.0f, hv2 = 0.0f;
    float wv0 = 0.0f, wv1 = 0.0f, wv2 = 0.0f, wv3 = 0.0f;
    if (wp == 0) {
        hv0 = c_live[(size_t)v_ch * 4u + 0u];
        hv1 = c_live[(size_t)v_ch * 4u + 1u];
        hv2 = c_live[(size_t)v_ch * 4u + 2u];
        wv0 = cw[(size_t)v_ch * 4u + 0u];
        wv1 = cw[(size_t)v_ch * 4u + 1u];
        wv2 = cw[(size_t)v_ch * 4u + 2u];
        wv3 = cw[(size_t)v_ch * 4u + 3u];
    }

    __shared__ float sk[HD];
    __shared__ float sv[32];
    __shared__ float sb2[2];
    __shared__ float smred[HD];
    __shared__ float sh_chain[32];

    const uint16_t* arow = (const uint16_t*)LA.alpha + (size_t)lv * (size_t)Spec::kEmbd;
    const uint16_t* brow = (const uint16_t*)LA.beta + (size_t)lv * (size_t)Spec::kEmbd;
    const float* av = (const float*)LA.ssm_a;
    const float* dv = (const float*)LA.dt;

    for (int step = 0; step < a; ++step) {
        const int t = off + step;
        const float* qkvt = qkv_L + (size_t)t * (size_t)Spec::kGdnQkvLoc;
        const float* mixt = mix_L + (size_t)t * (size_t)Spec::kEmbd;

        const float xk = qkvt[k_ch];
        const float sk_raw = silu_v05(gdn_conv4_dot_v05(wk0, wk1, wk2, wk3, hk0, hk1, hk2, xk));
        hk0 = hk1;
        hk1 = hk2;
        hk2 = xk;
        sk[tid] = sk_raw;

        if (wp == 0) {
            const float xv = qkvt[v_ch];
            sv[lane] = silu_v05(gdn_conv4_dot_v05(wv0, wv1, wv2, wv3, hv0, hv1, hv2, xv));
            hv0 = hv1;
            hv1 = hv2;
            hv2 = xv;
        }

        const float sk2 = block_red_128_v05(sk_raw * sk_raw, smred);
        if (tid == 0) sb2[0] = rsqrtf(sk2 + kRmsEpsV05);
        __syncthreads();
        sk[tid] *= sb2[0];

        float sa = 0.0f, sb = 0.0f;
#pragma unroll 1
        for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
            const int i = it * (4 * HD) + tid;
            sa = fmaf(bf2f_v05(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
            sb = fmaf(bf2f_v05(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
            sa = fmaf(bf2f_v05(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
            sb = fmaf(bf2f_v05(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
            sa = fmaf(bf2f_v05(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
            sb = fmaf(bf2f_v05(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
            sa = fmaf(bf2f_v05(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
            sb = fmaf(bf2f_v05(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
        }
        sa = block_red_128_v05(sa, smred);
        __syncthreads();
        sb = block_red_128_v05(sb, smred);
        __syncthreads();
        if (tid == 0) {
            const float v = sa + dv[lv];
            const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
            const float bv = sigm_v05(sb);
            const float lv_g = sp * av[lv];
            sb2[0] = bv;
            sb2[1] = __expf(lv_g);
        }
        __syncthreads();
        const float beta  = sb2[0];
        const float g_dec = sb2[1];

#pragma unroll
        for (int w = 0; w < NW; ++w) {
            if (wp == w) {
                float acc = (w == 0) ? 0.0f : sh_chain[lane];
#pragma unroll
                for (int r = 0; r < RN; ++r) acc = fmaf(sr[r], sk[r0 + r], acc);
                sh_chain[lane] = acc;
            }
            __syncthreads();
        }
        const float kv    = sh_chain[lane];
        const float delta = fmaf(-g_dec, kv, sv[lane]) * beta;

#pragma unroll
        for (int r = 0; r < RN; ++r) {
            sr[r] = fmaf(g_dec, sr[r], sk[r0 + r] * delta);
        }
        __syncthreads();
    }

    // Store committed SSM state ONCE (disjoint per (active_i, L, lv, split))
#pragma unroll
    for (int r = 0; r < RN; ++r) S[(size_t)(r0 + r) * (size_t)HD + (size_t)col] = sr[r];

    // Store committed `v` conv state ONCE (disjoint per (active_i, L, lv, split))
    if (wp == 0) {
        c_live[(size_t)v_ch * 4u + 0u] = hv0;
        c_live[(size_t)v_ch * 4u + 1u] = hv1;
        c_live[(size_t)v_ch * 4u + 2u] = hv2;
    }

    // Store committed `q` conv state ONCE (disjoint owner: split == 0 && lv < kLocQkHeads)
    if (split == 0 && lv < Spec::kLocQkHeads) {
        const int q_ch = lv * HD + tid;
        float hq0 = c_live[(size_t)q_ch * 4u + 0u];
        float hq1 = c_live[(size_t)q_ch * 4u + 1u];
        float hq2 = c_live[(size_t)q_ch * 4u + 2u];
        for (int step = 0; step < a; ++step) {
            const int t = off + step;
            const float xq = qkv_L[(size_t)t * (size_t)Spec::kGdnQkvLoc + (size_t)q_ch];
            hq0 = hq1;
            hq1 = hq2;
            hq2 = xq;
        }
        c_live[(size_t)q_ch * 4u + 0u] = hq0;
        c_live[(size_t)q_ch * 4u + 1u] = hq1;
        c_live[(size_t)q_ch * 4u + 2u] = hq2;
    }

    // Lock-free last-reader-out writeback for shared `k` conv state (0 WAR races, 0 snapshots,
    // 0 grid barriers): all kKReaders blocks for (active_i, g, lqh) have finished reading and
    // consuming c_live[k_ch * 4 + 0..2] inside the loop above before reaching this atomic.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncthreads();
    __shared__ int sh_k_owner;
    const int k_idx = zg * Spec::kLocQkHeads + lqh;
    if (tid == 0) {
        const unsigned prev = __hip_atomic_fetch_add(&g_v05_convk_read_done[k_idx], 1u,
                                                     __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
        const int is_last = (prev == (kKReaders - 1u)) ? 1 : 0;
        if (is_last) {
            __hip_atomic_store(&g_v05_convk_read_done[k_idx], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
        }
        sh_k_owner = is_last;
    }
    __syncthreads();
    if (sh_k_owner) {
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        c_live[(size_t)k_ch * 4u + 0u] = hk0;
        c_live[(size_t)k_ch * 4u + 1u] = hk1;
        c_live[(size_t)k_ch * 4u + 2u] = hk2;
    }
}

// ============================================================================
// 3. ReplaySSM Zero-Snapshot Multi-Slot In-Place PLE Ring Commit
//    Grid:  dim3((Spec::kD + 255) / 256, desc->n_dec)
//    Block: 256 threads
//    Uses scalar register staging h0..h8 (ZERO dynamic array indexing -> 0 AMDGPUPromoteAlloca,
//    0 LDS, 0 spills, 0 B snapshot copy!).
// ============================================================================
template <typename Spec, typename SlotStateT = SlotStatePtrsV05>
__global__ void __launch_bounds__(256, 4)
k_ple_ring_push_ms_v05(const RaggedCommitDesc* __restrict__ desc,
                       const SlotStateT* __restrict__ slots,
                       const float* __restrict__ xn_t) {
    GX_KACQ();
    static_assert(kPleHistV05 == 9, "k_ple_ring_push_ms_v05 expects kPleHist == 9");
    const int active_i = (int)blockIdx.y;
    if (active_i >= desc->n_dec) return;

    const int c = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (c >= Spec::kD) return;

    const int off = desc->span_off[active_i];
    const int a   = desc->accept_len[active_i];
    if (a <= 0) return;

    const int sid = desc->slot_ids[active_i];
    float* h = slots[sid].ple_hist + (size_t)c * (size_t)kPleHistV05;

    float h0, h1, h2, h3, h4, h5, h6, h7, h8;
    if (a >= kPleHistV05) {
        const int base_t = off + a - kPleHistV05;
        h0 = xn_t[(size_t)(base_t + 0) * (size_t)Spec::kD + (size_t)c];
        h1 = xn_t[(size_t)(base_t + 1) * (size_t)Spec::kD + (size_t)c];
        h2 = xn_t[(size_t)(base_t + 2) * (size_t)Spec::kD + (size_t)c];
        h3 = xn_t[(size_t)(base_t + 3) * (size_t)Spec::kD + (size_t)c];
        h4 = xn_t[(size_t)(base_t + 4) * (size_t)Spec::kD + (size_t)c];
        h5 = xn_t[(size_t)(base_t + 5) * (size_t)Spec::kD + (size_t)c];
        h6 = xn_t[(size_t)(base_t + 6) * (size_t)Spec::kD + (size_t)c];
        h7 = xn_t[(size_t)(base_t + 7) * (size_t)Spec::kD + (size_t)c];
        h8 = xn_t[(size_t)(base_t + 8) * (size_t)Spec::kD + (size_t)c];
    } else {
        h0 = h[0]; h1 = h[1]; h2 = h[2]; h3 = h[3]; h4 = h[4];
        h5 = h[5]; h6 = h[6]; h7 = h[7]; h8 = h[8];
        for (int step = 0; step < a; ++step) {
            const float cur = xn_t[(size_t)(off + step) * (size_t)Spec::kD + (size_t)c];
            h0 = h1; h1 = h2; h2 = h3; h3 = h4;
            h4 = h5; h5 = h6; h6 = h7; h7 = h8;
            h8 = cur;
        }
    }
    h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3; h[4] = h4;
    h[5] = h5; h[6] = h6; h[7] = h7; h[8] = h8;
}

// ============================================================================
// 4. ReplaySSM Zero-Snapshot Multi-Slot QSAIndexer Key Commit (v0.3.5 M-RoPE Safe)
//    Grid:  dim3(Spec::kQsaLayers, desc->n_dec)
//    Block: 128 threads (Spec::kIdxDim)
//    Advances slots[sid].{idx_tail, idx_pool, idx_dead} in-place across [pos0[i] .. pos0[i] + a)
//    honoring v0.3.5 MropeDevState (explicit mrope_dev pointer / g_mrope_dev OR desc->slot_delta/open).
// ============================================================================
template <typename Spec, typename SlotStateT = SlotStatePtrsV05, typename LayerT = LayerPtrsV05>
__global__ void __launch_bounds__(128, 4)
k_idx_k_append_ms_v05(const LayerT* __restrict__ lay_dev, int maxt, int idx_blocks,
                      const RaggedCommitDesc* __restrict__ desc,
                      const SlotStateT* __restrict__ slots,
                      const float* __restrict__ idx_ktmp_t,
                      const gx::vis::MropeDevState* __restrict__ mrope_dev = nullptr) {
    GX_KACQ();
    static constexpr int kDim = Spec::kIdxDim;
    static_assert(kDim == 128, "k_idx_k_append_ms_v05 expects kIdxDim == 128");

    const int isl      = (int)blockIdx.x;
    const int active_i = (int)blockIdx.y;
    if (active_i >= desc->n_dec) return;

    const int L = isl * Spec::kQsaInterval + (Spec::kQsaInterval - 1);
    const LayerT& LA = lay_dev[L];
    if (!LA.idx_on) return;

    const int off  = desc->span_off[active_i];
    const int a    = desc->accept_len[active_i];
    const int pos0 = desc->pos0[active_i];
    if (a <= 0) return;

    const int sid = desc->slot_ids[active_i];
    const int tid = (int)threadIdx.x;

    int32_t m_delta = desc->slot_delta[active_i];
    const gx::vis::MropeOpenGrp* og_ptr = &desc->slot_open[active_i];
    if (desc->use_mrope_dev && mrope_dev != nullptr &&
        sid >= 0 && sid < gx::vis::kMaxMropeSlots) {
        m_delta = mrope_dev->slot_delta[sid];
        og_ptr  = &mrope_dev->slot_open[sid];
    }

    const float* gamma = (const float*)LA.idx_kn;
    const SlotStateT& st = slots[sid];
    __half* pool_L = st.idx_pool + (size_t)isl * (size_t)(idx_blocks + 1) * (size_t)kDim;
    float*  tail_L = st.idx_tail + (size_t)isl * 3u * (size_t)kDim;
    float*  dead_L = st.idx_dead + (size_t)isl * (size_t)kDim;

    float tl0  = tail_L[0 * kDim + tid];
    float tl1  = tail_L[1 * kDim + tid];
    float tl2  = tail_L[2 * kDim + tid];
    float dcur = dead_L[tid];
    __shared__ float sm[kDim];

    for (int step = 0; step < a; ++step) {
        const int pos = pos0 + step;
        const int t   = off + step;
        const float* kraw = idx_ktmp_t + ((size_t)isl * (size_t)maxt + (size_t)t) * (size_t)kDim;
        const float v = __half2float(__float2half_rn(kraw[tid]));
        const int pb = pos & 3;
        if (pos > 0 && pb < 3) {
            if (pb == 0) tl0 = v;
            else if (pb == 1) tl1 = v;
            else tl2 = v;
            continue;
        }
        const float s = (pos == 0) ? (4.0f * v) : (((tl0 + tl1) + tl2) + v);
        const float mean = s * 0.25f;
        sm[tid] = mean * mean;
        __syncthreads();
        for (int q = 64; q > 0; q >>= 1) {
            if (tid < q) sm[tid] += sm[tid + q];
            __syncthreads();
        }
        const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + kRmsEpsV05);
        sm[tid] = r * mean * gamma[tid];
        __syncthreads();
        if (tid < (kNrotV05 >> 1)) {
            const int i = tid, j = tid + (kNrotV05 >> 1);
            const int rp = (pos == 0)
                               ? 0
                               : gx::vis::mrope_idx_grp_pos(pos >> 2, i, m_delta, *og_ptr);
            const float th = (float)rp * __powf(kRopeBaseV05, -2.0f * (float)i / (float)kNrotV05);
            const float cs = __cosf(th), sn = __sinf(th);
            const float a0 = sm[i], b0 = sm[j];
            sm[i] = a0 * cs - b0 * sn;
            sm[j] = a0 * sn + b0 * cs;
        }
        __syncthreads();
        const int b = pos >> 2;
        pool_L[(size_t)b * (size_t)kDim + (size_t)tid] = __float2half(sm[tid]);
        if (pos == 0) dcur = sm[tid];
        __syncthreads();
    }

    tail_L[0 * kDim + tid] = tl0;
    tail_L[1 * kDim + tid] = tl1;
    tail_L[2 * kDim + tid] = tl2;
    dead_L[tid] = dcur;
}

// Unified ReplaySSM Multi-Slot Commit Launch Helper (2-3 launches total, 0 B snapshot copies)
template <typename Spec, typename SlotStateT = SlotStatePtrsV05, typename LayerT = LayerPtrsV05>
static inline hipError_t launch_replayssm_commit_ms_v05(
    const LayerT* lay_dev, int maxt, int idx_blocks, int n_dec,
    const RaggedCommitDesc* d_desc, const SlotStateT* d_slots,
    const float* qkv_t, const float* mixed0, const float* xn_t,
    const float* idx_ktmp_t, const gx::vis::MropeDevState* mrope_dev,
    bool idx_active, hipStream_t stream) {
    if (n_dec <= 0 || n_dec > kMaxCommitSlotsV05) return hipSuccess;
    if constexpr (Spec::kAttnPattern == gx::AttnPatternKind::kGdpDsaMqa ||
                  Spec::kFamily == gx::ModelFamily::kDeepSeekV41Flash) {
        (void)lay_dev; (void)maxt; (void)idx_blocks; (void)d_desc; (void)d_slots;
        (void)qkv_t; (void)mixed0; (void)xn_t; (void)idx_ktmp_t;
        (void)mrope_dev; (void)idx_active; (void)stream;
        return hipSuccess;
    } else {

    const dim3 gdn_grid((unsigned)Spec::kLocVHeads, (unsigned)Spec::kGdnStateSplits,
                        (unsigned)(n_dec * Spec::kGdnLayers));
    k_gdn_commit_multislot_v05<Spec, 4, SlotStateT, LayerT><<<gdn_grid, 128, 0, stream>>>(
        lay_dev, maxt, d_desc, d_slots, qkv_t, mixed0);
    hipError_t err = hipGetLastError();
    if (err != hipSuccess) return err;

    const dim3 ple_grid((unsigned)((Spec::kD + 255) / 256), (unsigned)n_dec);
    k_ple_ring_push_ms_v05<Spec, SlotStateT><<<ple_grid, 256, 0, stream>>>(d_desc, d_slots, xn_t);
    err = hipGetLastError();
    if (err != hipSuccess) return err;

    if (idx_active && idx_ktmp_t != nullptr && idx_blocks > 0) {
        const dim3 idx_grid((unsigned)Spec::kQsaLayers, (unsigned)n_dec);
        k_idx_k_append_ms_v05<Spec, SlotStateT, LayerT><<<idx_grid, Spec::kIdxDim, 0, stream>>>(
            lay_dev, maxt, idx_blocks, d_desc, d_slots, idx_ktmp_t, mrope_dev);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
    }
    return hipSuccess;
    }  // else (!kGdpDsaMqa)
}
#else
// Hy4.1-Flash has 0 GDN and 0 Qwen4 PLE; SWA-512 ring KV + IndexPool are 0-ULP rollback-invariant!
template <typename Spec, typename SlotStateT = SlotStatePtrsV05, typename LayerT = LayerPtrsV05>
static inline hipError_t launch_replayssm_commit_ms_v05(
    const LayerT*, int, int, int, const RaggedCommitDesc*, const SlotStateT*,
    const float*, const float*, const float*, const float*,
    const gx::vis::MropeDevState*, bool, hipStream_t) {
    return hipSuccess;
}
#endif  // !GX_ACTIVE_IS_HY41
#endif  // defined(__HIPCC__)

// ============================================================================
// Pure-CPU Exact Reference Implementations (0 bit diffs vs sequential T=1!)
// ============================================================================
#if !defined(__HIP_DEVICE_COMPILE__)

namespace cpu_ref {

static inline float sigm_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline float silu_f32(float x) {
    return x * (1.0f / (1.0f + std::exp(-x)));
}

static inline float rsqrt_f32(float x) {
    return 1.0f / std::sqrt(x);
}

// IEEE-754 binary32 <-> binary16 round-to-nearest-even (exact match to __float2half_rn / __half2float)
static inline uint16_t f32_to_f16_rn(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t exp  = (x >> 23) & 0xFFu;
    const uint32_t mant = x & 0x007FFFFFu;
    if (exp == 0xFFu) {
        if (mant == 0u) return (uint16_t)(sign | 0x7C00u);
        return (uint16_t)(sign | 0x7C00u | (mant >> 13) | 1u);
    }
    const int32_t e = (int32_t)exp - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7C00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        const uint32_t m = mant | 0x00800000u;
        const int shift = 14 - e;
        const uint32_t half_lsb = 1u << (shift - 1);
        const uint32_t rem = m & ((1u << shift) - 1u);
        uint32_t q = m >> shift;
        if (rem > half_lsb || (rem == half_lsb && (q & 1u))) ++q;
        return (uint16_t)(sign | q);
    }
    const uint32_t rem = mant & 0x1FFFu;
    uint32_t h_mant = mant >> 13;
    if (rem > 0x1000u || (rem == 0x1000u && (h_mant & 1u))) {
        ++h_mant;
        if (h_mant == 0x0400u) {
            h_mant = 0u;
            const int32_t e2 = e + 1;
            if (e2 >= 31) return (uint16_t)(sign | 0x7C00u);
            return (uint16_t)(sign | ((uint32_t)e2 << 10));
        }
    }
    return (uint16_t)(sign | ((uint32_t)e << 10) | h_mant);
}

static inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = ((uint32_t)h & 0x8000u) << 16;
    const uint32_t exp  = ((uint32_t)h >> 10) & 0x1Fu;
    const uint32_t mant = (uint32_t)h & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            uint32_t m = mant;
            int32_t e = -14;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            u = sign | ((uint32_t)(e + 127) << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline uint16_t pack_half_elem(float f) {
    return f32_to_f16_rn(f);
}

// Exact IEEE-754 tree matching block_red_128_v05 / w4a_prod::block_red_128.
// noinline prevents host -O3 fp-contract=fast from fusing caller `x*x` into `v[i]+v[i+64]`
// (mirrors GPU __syncthreads() barrier in block_red_128_v05; GUARDRAILS §3.10).
__attribute__((noinline)) static inline float block_red_128_exact(const float v[128]) {
    float x[32];
    for (int i = 0; i < 32; ++i) {
        x[i] = (v[i] + v[i + 64]) + (v[i + 32] + v[i + 96]);
    }
    for (int off = 16; off > 0; off >>= 1) {
        for (int i = 0; i < off; ++i) x[i] = x[i] + x[i + off];
    }
    return x[0];
}

// Exact IEEE-754 tree matching k_idx_k_append binary reduction (q = 64, 32, 16, 8, 4, 2, 1).
__attribute__((noinline)) static inline float idx_red_128_exact(const float v[128]) {
    float sm[128];
    for (int i = 0; i < 128; ++i) sm[i] = v[i];
    for (int q = 64; q > 0; q >>= 1) {
        for (int i = 0; i < q; ++i) sm[i] += sm[i + q];
    }
    return sm[0];
}

// Sequential T=1 reference step for one GDN layer on one slot (mutates conv_L & ssm_L in-place
// and optionally writes ssm_o_out & bo_out).
template <typename Spec, typename LayerT = LayerPtrsV05>
static inline void cpu_gdn_step_t1_ref(const LayerT& LA, float* conv_L, float* ssm_L,
                                       const float* qkvt, const float* mixt, const float* zt,
                                       float* ssm_o_out, float* bo_out) {
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    const float* cw = (const float*)LA.conv;

    // 1. 4-tap conv + SiLU over all kGdnQkvLoc channels (locked FMA order, GUARDRAILS §3.10)
    float y[Spec::kGdnQkvLoc];
    for (int c = 0; c < Spec::kGdnQkvLoc; ++c) {
        float* h = conv_L + (size_t)c * 4u;
        const float* w = cw + (size_t)c * 4u;
        const float x = qkvt[c];
        const float s = gdn_conv4_dot_v05(w[0], w[1], w[2], w[3], h[0], h[1], h[2], x);
        h[0] = h[1];
        h[1] = h[2];
        h[2] = x;
        y[c] = silu_f32(s);
    }

    const float* av = (const float*)LA.ssm_a;
    const float* dv = (const float*)LA.dt;
    const float* vh = (const float*)LA.ssm_norm;

    // 2. Per-V-head SSM recurrence & output RMSNorm + gate
    for (int lv = 0; lv < Spec::kLocVHeads; ++lv) {
        const int lqh = lv % Spec::kLocQkHeads;
        float sk[HD], sq[HD], sk_sq[HD], sq_sq[HD];
        for (int i = 0; i < HD; ++i) {
            sk[i] = y[kKOff + lqh * HD + i];
            sq[i] = y[lqh * HD + i];
            sk_sq[i] = sk[i] * sk[i];
            sq_sq[i] = sq[i] * sq[i];
        }
        const float rsk = rsqrt_f32(block_red_128_exact(sk_sq) + kRmsEpsV05);
        const float rsq = rsqrt_f32(block_red_128_exact(sq_sq) + kRmsEpsV05);
        for (int i = 0; i < HD; ++i) {
            sk[i] *= rsk;
            sq[i] *= rsq;
        }

        const uint16_t* arow = (const uint16_t*)LA.alpha + (size_t)lv * (size_t)Spec::kEmbd;
        const uint16_t* brow = (const uint16_t*)LA.beta + (size_t)lv * (size_t)Spec::kEmbd;
        float sa_t[HD], sb_t[HD];
        for (int tid = 0; tid < HD; ++tid) {
            float sa = 0.0f, sb = 0.0f;
            for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
                const int i = it * (4 * HD) + tid;
                sa = std::fmaf(bf2f_v05(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
                sb = std::fmaf(bf2f_v05(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
                sa = std::fmaf(bf2f_v05(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
                sb = std::fmaf(bf2f_v05(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
                sa = std::fmaf(bf2f_v05(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
                sb = std::fmaf(bf2f_v05(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
                sa = std::fmaf(bf2f_v05(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
                sb = std::fmaf(bf2f_v05(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
            }
            sa_t[tid] = sa;
            sb_t[tid] = sb;
        }
        const float sa_tot = block_red_128_exact(sa_t);
        const float sb_tot = block_red_128_exact(sb_t);
        const float v = sa_tot + dv[lv];
        const float sp = (v > 20.0f) ? v : std::log(1.0f + std::exp(v));
        const float beta = sigm_f32(sb_tot);
        const float lv_g = sp * av[lv];
        const float g_dec = std::exp(lv_g);
        if (bo_out != nullptr) {
            bo_out[lv] = beta;
            bo_out[Spec::kLocVHeads + lv] = lv_g;
        }

        float* S = ssm_L + (size_t)lv * (size_t)HD * (size_t)HD;
        float out_raw[HD];
        const float inv_sqrt_hd = rsqrt_f32((float)HD);
        for (int col = 0; col < HD; ++col) {
            float kv = 0.0f;
            for (int r = 0; r < HD; ++r) kv = std::fmaf(S[(size_t)r * HD + col], sk[r], kv);
            const float delta = std::fmaf(-g_dec, kv, y[kVOff + lv * HD + col]) * beta;
            for (int r = 0; r < HD; ++r) {
                S[(size_t)r * HD + col] = std::fmaf(g_dec, S[(size_t)r * HD + col], sk[r] * delta);
            }
            if (ssm_o_out != nullptr) {
                float o = 0.0f;
                for (int r = 0; r < HD; ++r) o = std::fmaf(S[(size_t)r * HD + col], sq[r], o);
                out_raw[col] = o * inv_sqrt_hd;
            }
        }
        if (ssm_o_out != nullptr) {
            if (zt != nullptr) {
                float o_sq[HD];
                for (int d = 0; d < HD; ++d) o_sq[d] = out_raw[d] * out_raw[d];
                const float r_o = rsqrt_f32(block_red_128_exact(o_sq) / (float)HD + kRmsEpsV05);
                for (int d = 0; d < HD; ++d) {
                    ssm_o_out[lv * HD + d] = out_raw[d] * r_o * vh[d] * sigm_f32(zt[lv * HD + d]);
                }
            } else {
                for (int d = 0; d < HD; ++d) ssm_o_out[lv * HD + d] = out_raw[d];
            }
        }
    }
}

// CPU reference #1: ReplaySSM multi-slot lazy verify (READ-ONLY on slots[sid].{ssm_base, conv_base})
template <typename Spec, typename SlotStateT = SlotStatePtrsV05, typename LayerT = LayerPtrsV05>
static inline void cpu_gdn_lazy_verify_ms_v05(const LayerT* lay_dev, int L,
                                              const RaggedCommitDesc& desc,
                                              const SlotStateT* slots,
                                              const float* qkv_L, const float* mixed_L,
                                              const float* z_L, float* ssm_o_L,
                                              float* bo_L = nullptr) {
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;

    const LayerT& LA = lay_dev[L];
    const float* cw = (const float*)LA.conv;
    const float* av = (const float*)LA.ssm_a;
    const float* dv = (const float*)LA.dt;
    const float* vh = (const float*)LA.ssm_norm;
    const float inv_sqrt_hd = rsqrt_f32((float)HD);

    for (int active_i = 0; active_i < desc.n_dec; ++active_i) {
        const int off = desc.span_off[active_i];
        const int len = desc.span_len[active_i];
        if (len <= 0) continue;
        const int sid = desc.slot_ids[active_i];
        const float* c_src = slots[sid].conv_base + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;

        for (int lv = 0; lv < Spec::kLocVHeads; ++lv) {
            const int lqh = lv % Spec::kLocQkHeads;
            const float* S0 =
                slots[sid].ssm_base +
                ((size_t)L * (size_t)Spec::kLocVHeads + (size_t)lv) * (size_t)HD * (size_t)HD;

            // Local register-file copies (never written back to slots[sid]!)
            float S_reg[HD * HD];
            std::memcpy(S_reg, S0, sizeof(S_reg));

            float hq[HD][3], hk[HD][3], hv[HD][3];
            for (int d = 0; d < HD; ++d) {
                const int q_ch = lqh * HD + d;
                const int k_ch = kKOff + lqh * HD + d;
                const int v_ch = kVOff + lv * HD + d;
                for (int p = 0; p < 3; ++p) {
                    hq[d][p] = c_src[(size_t)q_ch * 4u + (size_t)p];
                    hk[d][p] = c_src[(size_t)k_ch * 4u + (size_t)p];
                    hv[d][p] = c_src[(size_t)v_ch * 4u + (size_t)p];
                }
            }

            const uint16_t* arow = (const uint16_t*)LA.alpha + (size_t)lv * (size_t)Spec::kEmbd;
            const uint16_t* brow = (const uint16_t*)LA.beta + (size_t)lv * (size_t)Spec::kEmbd;

            for (int step = 0; step < len; ++step) {
                const int t = off + step;
                const float* qkvt = qkv_L + (size_t)t * (size_t)Spec::kGdnQkvLoc;
                const float* mixt = mixed_L + (size_t)t * (size_t)Spec::kEmbd;

                float sq[HD], sk[HD], sv[HD], sq_sq[HD], sk_sq[HD];
                for (int d = 0; d < HD; ++d) {
                    const int q_ch = lqh * HD + d;
                    const float xq = qkvt[q_ch];
                    sq[d] = silu_f32(gdn_conv4_dot_v05(
                        cw[(size_t)q_ch * 4u + 0u], cw[(size_t)q_ch * 4u + 1u],
                        cw[(size_t)q_ch * 4u + 2u], cw[(size_t)q_ch * 4u + 3u],
                        hq[d][0], hq[d][1], hq[d][2], xq));
                    hq[d][0] = hq[d][1]; hq[d][1] = hq[d][2]; hq[d][2] = xq;
                    sq_sq[d] = sq[d] * sq[d];

                    const int k_ch = kKOff + lqh * HD + d;
                    const float xk = qkvt[k_ch];
                    sk[d] = silu_f32(gdn_conv4_dot_v05(
                        cw[(size_t)k_ch * 4u + 0u], cw[(size_t)k_ch * 4u + 1u],
                        cw[(size_t)k_ch * 4u + 2u], cw[(size_t)k_ch * 4u + 3u],
                        hk[d][0], hk[d][1], hk[d][2], xk));
                    hk[d][0] = hk[d][1]; hk[d][1] = hk[d][2]; hk[d][2] = xk;
                    sk_sq[d] = sk[d] * sk[d];

                    const int v_ch = kVOff + lv * HD + d;
                    const float xv = qkvt[v_ch];
                    sv[d] = silu_f32(gdn_conv4_dot_v05(
                        cw[(size_t)v_ch * 4u + 0u], cw[(size_t)v_ch * 4u + 1u],
                        cw[(size_t)v_ch * 4u + 2u], cw[(size_t)v_ch * 4u + 3u],
                        hv[d][0], hv[d][1], hv[d][2], xv));
                    hv[d][0] = hv[d][1]; hv[d][1] = hv[d][2]; hv[d][2] = xv;
                }

                const float rsk = rsqrt_f32(block_red_128_exact(sk_sq) + kRmsEpsV05);
                const float rsq = rsqrt_f32(block_red_128_exact(sq_sq) + kRmsEpsV05);
                for (int d = 0; d < HD; ++d) {
                    sk[d] *= rsk;
                    sq[d] *= rsq;
                }

                float sa_t[HD], sb_t[HD];
                for (int tid = 0; tid < HD; ++tid) {
                    float sa = 0.0f, sb = 0.0f;
                    for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
                        const int i = it * (4 * HD) + tid;
                        sa = std::fmaf(bf2f_v05(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
                        sb = std::fmaf(bf2f_v05(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
                        sa = std::fmaf(bf2f_v05(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
                        sb = std::fmaf(bf2f_v05(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
                        sa = std::fmaf(bf2f_v05(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
                        sb = std::fmaf(bf2f_v05(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
                        sa = std::fmaf(bf2f_v05(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
                        sb = std::fmaf(bf2f_v05(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
                    }
                    sa_t[tid] = sa;
                    sb_t[tid] = sb;
                }
                const float sa_tot = block_red_128_exact(sa_t);
                const float sb_tot = block_red_128_exact(sb_t);
                const float v = sa_tot + dv[lv];
                const float sp = (v > 20.0f) ? v : std::log(1.0f + std::exp(v));
                const float beta = sigm_f32(sb_tot);
                const float lv_g = sp * av[lv];
                const float g_dec = std::exp(lv_g);
                if (bo_L != nullptr) {
                    bo_L[(size_t)t * (size_t)Spec::kEmbd + (size_t)lv] = beta;
                    bo_L[(size_t)t * (size_t)Spec::kEmbd + (size_t)Spec::kLocVHeads + (size_t)lv] =
                        lv_g;
                }

                const size_t goff =
                    (size_t)t * (size_t)Spec::kGdnGateLoc + (size_t)lv * (size_t)HD;
                for (int col = 0; col < HD; ++col) {
                    float kv = 0.0f;
                    for (int r = 0; r < HD; ++r) kv = std::fmaf(S_reg[(size_t)r * HD + col], sk[r], kv);
                    const float delta = std::fmaf(-g_dec, kv, sv[col]) * beta;
                    for (int r = 0; r < HD; ++r) {
                        S_reg[(size_t)r * HD + col] =
                            std::fmaf(g_dec, S_reg[(size_t)r * HD + col], sk[r] * delta);
                    }
                    float o = 0.0f;
                    for (int r = 0; r < HD; ++r) o = std::fmaf(S_reg[(size_t)r * HD + col], sq[r], o);
                    ssm_o_L[goff + (size_t)col] = o * inv_sqrt_hd;
                }
            }

            if (z_L != nullptr) {
                for (int step = 0; step < len; ++step) {
                    const int t = off + step;
                    const size_t goff =
                        (size_t)t * (size_t)Spec::kGdnGateLoc + (size_t)lv * (size_t)HD;
                    float o_sq[HD];
                    for (int d = 0; d < HD; ++d) {
                        const float ov = ssm_o_L[goff + (size_t)d];
                        o_sq[d] = ov * ov;
                    }
                    const float r_o = rsqrt_f32(block_red_128_exact(o_sq) / (float)HD + kRmsEpsV05);
                    for (int d = 0; d < HD; ++d) {
                        ssm_o_L[goff + (size_t)d] =
                            ssm_o_L[goff + (size_t)d] * r_o * vh[d] * sigm_f32(z_L[goff + (size_t)d]);
                    }
                }
            }
        }
    }
}

// CPU reference #2: ReplaySSM zero-snapshot multi-slot all-layer GDN commit (in-place)
template <typename Spec, typename SlotStateT = SlotStatePtrsV05, typename LayerT = LayerPtrsV05>
static inline void cpu_gdn_commit_multislot_v05(const LayerT* lay_dev, int maxt,
                                                const RaggedCommitDesc& desc,
                                                const SlotStateT* slots,
                                                const float* qkv_t, const float* mixed0) {
    static constexpr int HD = Spec::kGdnHeadDim;
    static constexpr int kKOff = Spec::kLocQkHeads * HD;
    static constexpr int kVOff = 2 * Spec::kLocQkHeads * HD;
    static constexpr int kGdnPerBlock = Spec::kQsaInterval - 1;

    for (int active_i = 0; active_i < desc.n_dec; ++active_i) {
        const int off = desc.span_off[active_i];
        const int a   = desc.accept_len[active_i];
        if (a <= 0) continue;
        const int sid = desc.slot_ids[active_i];

        for (int g = 0; g < Spec::kGdnLayers; ++g) {
            const int L = g + (g / kGdnPerBlock);
            const LayerT& LA = lay_dev[L];
            const float* cw = (const float*)LA.conv;
            const float* av = (const float*)LA.ssm_a;
            const float* dv = (const float*)LA.dt;

            float* c_live = slots[sid].conv_base + (size_t)L * (size_t)Spec::kGdnQkvLoc * 4u;
            const float* qkv_L = qkv_t + (size_t)L * (size_t)maxt * (size_t)Spec::kGdnQkvLoc;
            const float* mix_L = mixed0 + (size_t)L * (size_t)maxt * (size_t)Spec::kEmbd;

            // Keep initial k conv state read-only across all V-heads (mirroring GPU last-reader-out)
            float hk_final[Spec::kLocQkHeads * HD][3];

            for (int lv = 0; lv < Spec::kLocVHeads; ++lv) {
                const int lqh = lv % Spec::kLocQkHeads;
                float* S =
                    slots[sid].ssm_base +
                    ((size_t)L * (size_t)Spec::kLocVHeads + (size_t)lv) * (size_t)HD * (size_t)HD;

                float hk[HD][3], hv[HD][3];
                for (int d = 0; d < HD; ++d) {
                    const int k_ch = kKOff + lqh * HD + d;
                    const int v_ch = kVOff + lv * HD + d;
                    for (int p = 0; p < 3; ++p) {
                        hk[d][p] = c_live[(size_t)k_ch * 4u + (size_t)p];
                        hv[d][p] = c_live[(size_t)v_ch * 4u + (size_t)p];
                    }
                }

                const uint16_t* arow = (const uint16_t*)LA.alpha + (size_t)lv * (size_t)Spec::kEmbd;
                const uint16_t* brow = (const uint16_t*)LA.beta + (size_t)lv * (size_t)Spec::kEmbd;

                for (int step = 0; step < a; ++step) {
                    const int t = off + step;
                    const float* qkvt = qkv_L + (size_t)t * (size_t)Spec::kGdnQkvLoc;
                    const float* mixt = mix_L + (size_t)t * (size_t)Spec::kEmbd;

                    float sk[HD], sv[HD], sk_sq[HD];
                    for (int d = 0; d < HD; ++d) {
                        const int k_ch = kKOff + lqh * HD + d;
                        const float xk = qkvt[k_ch];
                        sk[d] = silu_f32(gdn_conv4_dot_v05(
                            cw[(size_t)k_ch * 4u + 0u], cw[(size_t)k_ch * 4u + 1u],
                            cw[(size_t)k_ch * 4u + 2u], cw[(size_t)k_ch * 4u + 3u],
                            hk[d][0], hk[d][1], hk[d][2], xk));
                        hk[d][0] = hk[d][1]; hk[d][1] = hk[d][2]; hk[d][2] = xk;
                        sk_sq[d] = sk[d] * sk[d];

                        const int v_ch = kVOff + lv * HD + d;
                        const float xv = qkvt[v_ch];
                        sv[d] = silu_f32(gdn_conv4_dot_v05(
                            cw[(size_t)v_ch * 4u + 0u], cw[(size_t)v_ch * 4u + 1u],
                            cw[(size_t)v_ch * 4u + 2u], cw[(size_t)v_ch * 4u + 3u],
                            hv[d][0], hv[d][1], hv[d][2], xv));
                        hv[d][0] = hv[d][1]; hv[d][1] = hv[d][2]; hv[d][2] = xv;
                    }

                    const float rsk = rsqrt_f32(block_red_128_exact(sk_sq) + kRmsEpsV05);
                    for (int d = 0; d < HD; ++d) sk[d] *= rsk;

                    float sa_t[HD], sb_t[HD];
                    for (int tid = 0; tid < HD; ++tid) {
                        float sa = 0.0f, sb = 0.0f;
                        for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
                            const int i = it * (4 * HD) + tid;
                            sa = std::fmaf(bf2f_v05(arow[i + 0 * HD]), mixt[i + 0 * HD], sa);
                            sb = std::fmaf(bf2f_v05(brow[i + 0 * HD]), mixt[i + 0 * HD], sb);
                            sa = std::fmaf(bf2f_v05(arow[i + 1 * HD]), mixt[i + 1 * HD], sa);
                            sb = std::fmaf(bf2f_v05(brow[i + 1 * HD]), mixt[i + 1 * HD], sb);
                            sa = std::fmaf(bf2f_v05(arow[i + 2 * HD]), mixt[i + 2 * HD], sa);
                            sb = std::fmaf(bf2f_v05(brow[i + 2 * HD]), mixt[i + 2 * HD], sb);
                            sa = std::fmaf(bf2f_v05(arow[i + 3 * HD]), mixt[i + 3 * HD], sa);
                            sb = std::fmaf(bf2f_v05(brow[i + 3 * HD]), mixt[i + 3 * HD], sb);
                        }
                        sa_t[tid] = sa;
                        sb_t[tid] = sb;
                    }
                    const float sa_tot = block_red_128_exact(sa_t);
                    const float sb_tot = block_red_128_exact(sb_t);
                    const float v = sa_tot + dv[lv];
                    const float sp = (v > 20.0f) ? v : std::log(1.0f + std::exp(v));
                    const float beta = sigm_f32(sb_tot);
                    const float g_dec = std::exp(sp * av[lv]);

                    for (int col = 0; col < HD; ++col) {
                        float kv = 0.0f;
                        for (int r = 0; r < HD; ++r) kv = std::fmaf(S[(size_t)r * HD + col], sk[r], kv);
                        const float delta = std::fmaf(-g_dec, kv, sv[col]) * beta;
                        for (int r = 0; r < HD; ++r) {
                            S[(size_t)r * HD + col] =
                                std::fmaf(g_dec, S[(size_t)r * HD + col], sk[r] * delta);
                        }
                    }
                }

                // Write v conv state
                for (int d = 0; d < HD; ++d) {
                    const int v_ch = kVOff + lv * HD + d;
                    c_live[(size_t)v_ch * 4u + 0u] = hv[d][0];
                    c_live[(size_t)v_ch * 4u + 1u] = hv[d][1];
                    c_live[(size_t)v_ch * 4u + 2u] = hv[d][2];
                }
                if (lv < Spec::kLocQkHeads) {
                    for (int d = 0; d < HD; ++d) {
                        for (int p = 0; p < 3; ++p) hk_final[lv * HD + d][p] = hk[d][p];
                    }
                }
            }

            // Write committed k & q conv states after all V-heads finished reading
            for (int lqh = 0; lqh < Spec::kLocQkHeads; ++lqh) {
                for (int d = 0; d < HD; ++d) {
                    const int k_ch = kKOff + lqh * HD + d;
                    c_live[(size_t)k_ch * 4u + 0u] = hk_final[lqh * HD + d][0];
                    c_live[(size_t)k_ch * 4u + 1u] = hk_final[lqh * HD + d][1];
                    c_live[(size_t)k_ch * 4u + 2u] = hk_final[lqh * HD + d][2];

                    const int q_ch = lqh * HD + d;
                    float hq0 = c_live[(size_t)q_ch * 4u + 0u];
                    float hq1 = c_live[(size_t)q_ch * 4u + 1u];
                    float hq2 = c_live[(size_t)q_ch * 4u + 2u];
                    for (int step = 0; step < a; ++step) {
                        const int t = off + step;
                        const float xq = qkv_L[(size_t)t * (size_t)Spec::kGdnQkvLoc + (size_t)q_ch];
                        hq0 = hq1;
                        hq1 = hq2;
                        hq2 = xq;
                    }
                    c_live[(size_t)q_ch * 4u + 0u] = hq0;
                    c_live[(size_t)q_ch * 4u + 1u] = hq1;
                    c_live[(size_t)q_ch * 4u + 2u] = hq2;
                }
            }
        }
    }
}

// Sequential T=1 reference for PLE ring push
template <typename Spec>
static inline void cpu_ple_ring_push_t1_ref(float* ple_hist, const float* xn_row) {
    for (int c = 0; c < Spec::kD; ++c) {
        float* h = ple_hist + (size_t)c * (size_t)kPleHistV05;
        for (int r = 0; r < kPleHistV05 - 1; ++r) h[r] = h[r + 1];
        h[kPleHistV05 - 1] = xn_row[c];
    }
}

// CPU reference #3: ReplaySSM multi-slot in-place PLE ring commit
template <typename Spec, typename SlotStateT = SlotStatePtrsV05>
static inline void cpu_ple_ring_push_ms_v05(const RaggedCommitDesc& desc,
                                            const SlotStateT* slots, const float* xn_t) {
    for (int active_i = 0; active_i < desc.n_dec; ++active_i) {
        const int off = desc.span_off[active_i];
        const int a   = desc.accept_len[active_i];
        if (a <= 0) continue;
        const int sid = desc.slot_ids[active_i];
        for (int c = 0; c < Spec::kD; ++c) {
            float* h = slots[sid].ple_hist + (size_t)c * (size_t)kPleHistV05;
            float h0, h1, h2, h3, h4, h5, h6, h7, h8;
            if (a >= kPleHistV05) {
                const int base_t = off + a - kPleHistV05;
                h0 = xn_t[(size_t)(base_t + 0) * (size_t)Spec::kD + (size_t)c];
                h1 = xn_t[(size_t)(base_t + 1) * (size_t)Spec::kD + (size_t)c];
                h2 = xn_t[(size_t)(base_t + 2) * (size_t)Spec::kD + (size_t)c];
                h3 = xn_t[(size_t)(base_t + 3) * (size_t)Spec::kD + (size_t)c];
                h4 = xn_t[(size_t)(base_t + 4) * (size_t)Spec::kD + (size_t)c];
                h5 = xn_t[(size_t)(base_t + 5) * (size_t)Spec::kD + (size_t)c];
                h6 = xn_t[(size_t)(base_t + 6) * (size_t)Spec::kD + (size_t)c];
                h7 = xn_t[(size_t)(base_t + 7) * (size_t)Spec::kD + (size_t)c];
                h8 = xn_t[(size_t)(base_t + 8) * (size_t)Spec::kD + (size_t)c];
            } else {
                h0 = h[0]; h1 = h[1]; h2 = h[2]; h3 = h[3]; h4 = h[4];
                h5 = h[5]; h6 = h[6]; h7 = h[7]; h8 = h[8];
                for (int step = 0; step < a; ++step) {
                    const float cur = xn_t[(size_t)(off + step) * (size_t)Spec::kD + (size_t)c];
                    h0 = h1; h1 = h2; h2 = h3; h3 = h4;
                    h4 = h5; h5 = h6; h6 = h7; h7 = h8;
                    h8 = cur;
                }
            }
            h[0] = h0; h[1] = h1; h[2] = h2; h[3] = h3; h[4] = h4;
            h[5] = h5; h[6] = h6; h[7] = h7; h[8] = h8;
        }
    }
}

// Sequential T=1 reference for one QSA layer's indexer key append (honoring M-RoPE)
template <typename Spec>
static inline void cpu_idx_k_append_t1_ref(int pos, const float* kraw, const float* gamma,
                                           uint16_t* pool_L, float* tail_L, float* dead_L,
                                           int32_t m_delta, const gx::vis::MropeOpenGrp& m_open) {
    static constexpr int kDim = Spec::kIdxDim;
    float v[kDim];
    for (int d = 0; d < kDim; ++d) v[d] = f16_to_f32(f32_to_f16_rn(kraw[d]));

    const int pb = pos & 3;
    if (pos > 0 && pb < 3) {
        for (int d = 0; d < kDim; ++d) tail_L[pb * kDim + d] = v[d];
        return;
    }
    float mean[kDim], sq[kDim], sm[kDim];
    for (int d = 0; d < kDim; ++d) {
        const float s =
            (pos == 0) ? (4.0f * v[d])
                       : (((tail_L[0 * kDim + d] + tail_L[1 * kDim + d]) + tail_L[2 * kDim + d]) +
                          v[d]);
        mean[d] = s * 0.25f;
        sq[d] = mean[d] * mean[d];
    }
    const float r = rsqrt_f32(idx_red_128_exact(sq) * (1.0f / 128.0f) + kRmsEpsV05);
    for (int d = 0; d < kDim; ++d) sm[d] = r * mean[d] * gamma[d];

    for (int i = 0; i < (kNrotV05 >> 1); ++i) {
        const int j = i + (kNrotV05 >> 1);
        const int rp = (pos == 0) ? 0 : gx::vis::mrope_idx_grp_pos(pos >> 2, i, m_delta, m_open);
        const float th = (float)rp * std::pow(kRopeBaseV05, -2.0f * (float)i / (float)kNrotV05);
        const float cs = std::cos(th), sn = std::sin(th);
        const float a0 = sm[i], b0 = sm[j];
        sm[i] = a0 * cs - b0 * sn;
        sm[j] = a0 * sn + b0 * cs;
    }
    const int b = pos >> 2;
    for (int d = 0; d < kDim; ++d) {
        pool_L[(size_t)b * (size_t)kDim + (size_t)d] = pack_half_elem(sm[d]);
        if (pos == 0) dead_L[d] = sm[d];
    }
}

// CPU reference #4: ReplaySSM multi-slot QSAIndexer key commit (v0.3.5 M-RoPE aware)
template <typename Spec, typename SlotStateT = SlotStatePtrsV05, typename LayerT = LayerPtrsV05>
static inline void cpu_idx_k_append_ms_v05(const LayerT* lay_dev, int maxt, int idx_blocks,
                                           const RaggedCommitDesc& desc, const SlotStateT* slots,
                                           const float* idx_ktmp_t,
                                           const gx::vis::MropeDevState* mrope_dev = nullptr) {
    static constexpr int kDim = Spec::kIdxDim;
    for (int active_i = 0; active_i < desc.n_dec; ++active_i) {
        const int off  = desc.span_off[active_i];
        const int a    = desc.accept_len[active_i];
        const int pos0 = desc.pos0[active_i];
        if (a <= 0) continue;

        const int sid = desc.slot_ids[active_i];
        int32_t m_delta = desc.slot_delta[active_i];
        gx::vis::MropeOpenGrp m_open = desc.slot_open[active_i];
        if (desc.use_mrope_dev && mrope_dev != nullptr &&
            sid >= 0 && sid < gx::vis::kMaxMropeSlots) {
            m_delta = mrope_dev->slot_delta[sid];
            m_open  = mrope_dev->slot_open[sid];
        }

        for (int isl = 0; isl < Spec::kQsaLayers; ++isl) {
            const int L = isl * Spec::kQsaInterval + (Spec::kQsaInterval - 1);
            const LayerT& LA = lay_dev[L];
            if (!LA.idx_on) continue;

            const float* gamma = (const float*)LA.idx_kn;
            uint16_t* pool_L = reinterpret_cast<uint16_t*>(slots[sid].idx_pool) +
                               (size_t)isl * (size_t)(idx_blocks + 1) * (size_t)kDim;
            float* tail_L = slots[sid].idx_tail + (size_t)isl * 3u * (size_t)kDim;
            float* dead_L = slots[sid].idx_dead + (size_t)isl * (size_t)kDim;

            float tl0[kDim], tl1[kDim], tl2[kDim], dcur[kDim];
            for (int d = 0; d < kDim; ++d) {
                tl0[d]  = tail_L[0 * kDim + d];
                tl1[d]  = tail_L[1 * kDim + d];
                tl2[d]  = tail_L[2 * kDim + d];
                dcur[d] = dead_L[d];
            }

            for (int step = 0; step < a; ++step) {
                const int pos = pos0 + step;
                const int t   = off + step;
                const float* kraw =
                    idx_ktmp_t + ((size_t)isl * (size_t)maxt + (size_t)t) * (size_t)kDim;
                float v[kDim];
                for (int d = 0; d < kDim; ++d) v[d] = f16_to_f32(f32_to_f16_rn(kraw[d]));

                const int pb = pos & 3;
                if (pos > 0 && pb < 3) {
                    if (pb == 0) {
                        for (int d = 0; d < kDim; ++d) tl0[d] = v[d];
                    } else if (pb == 1) {
                        for (int d = 0; d < kDim; ++d) tl1[d] = v[d];
                    } else {
                        for (int d = 0; d < kDim; ++d) tl2[d] = v[d];
                    }
                    continue;
                }

                float mean[kDim], sq[kDim], sm[kDim];
                for (int d = 0; d < kDim; ++d) {
                    const float s = (pos == 0) ? (4.0f * v[d]) : (((tl0[d] + tl1[d]) + tl2[d]) + v[d]);
                    mean[d] = s * 0.25f;
                    sq[d] = mean[d] * mean[d];
                }
                const float r = rsqrt_f32(idx_red_128_exact(sq) * (1.0f / 128.0f) + kRmsEpsV05);
                for (int d = 0; d < kDim; ++d) sm[d] = r * mean[d] * gamma[d];

                for (int i = 0; i < (kNrotV05 >> 1); ++i) {
                    const int j = i + (kNrotV05 >> 1);
                    const int rp =
                        (pos == 0) ? 0 : gx::vis::mrope_idx_grp_pos(pos >> 2, i, m_delta, m_open);
                    const float th =
                        (float)rp * std::pow(kRopeBaseV05, -2.0f * (float)i / (float)kNrotV05);
                    const float cs = std::cos(th), sn = std::sin(th);
                    const float a0 = sm[i], b0 = sm[j];
                    sm[i] = a0 * cs - b0 * sn;
                    sm[j] = a0 * sn + b0 * cs;
                }
                const int b = pos >> 2;
                for (int d = 0; d < kDim; ++d) {
                    pool_L[(size_t)b * (size_t)kDim + (size_t)d] = pack_half_elem(sm[d]);
                    if (pos == 0) dcur[d] = sm[d];
                }
            }

            for (int d = 0; d < kDim; ++d) {
                tail_L[0 * kDim + d] = tl0[d];
                tail_L[1 * kDim + d] = tl1[d];
                tail_L[2 * kDim + d] = tl2[d];
                dead_L[d] = dcur[d];
            }
        }
    }
}

}  // namespace cpu_ref
#endif  // !defined(__HIP_DEVICE_COMPILE__)

}  // namespace v05
}  // namespace gx
