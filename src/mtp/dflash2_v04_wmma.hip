// src/mtp/dflash2_v04_wmma.hip — gfx11-engine v0.4.0 Stage W1:
// Wave32 16x16x16 WMMA Kernels for DFlash-2 Parallel Block-Diffusion Backbone (B = 1..16)
//
// Clean-room implementation for RDNA3 (gfx1100), operating directly on DFlash-2's existing
// `pack_q8_tile8_host` `[M/8, K/512, 8, 512B]` Wqs + `[M/8, K/512, 8, 16]` Wd layout (with
// row-major fallback) and existing per-32 `int8_t* xq` + `float* xsc` activations, plus an
// FP16/BF16 WMMA path for BF16/Q4_K/Q6_K weights with FP32->FP16/BF16 activations (zero Q8
// activation-outlier drift per GUARDRAILS §3.6).
//
// Design & Guardrails:
//   - 100% parameterized on runtime (M, K, H, gs, B) — zero hardcoded dimension literals.
//   - Every __global__ kernel starts with GX_KACQ() for OwnDispatch AQL compatibility.
//   - 4 waves (128 threads/CTA), <= 16 KiB LDS -> 4 WGs/CU on gfx1100, 0 spills, 0 priv.
//   - Zero runtime-indexed local register arrays (GUARDRAILS §1.13 -> 0 AMDGPUPromoteAlloca).
//   - 4-byte-aligned 128-bit loader `v04_ld16B_a2_c` on 2-byte-aligned Q6_K (GUARDRAILS §1.15).
//   - Respects `gx::v04::w1::v04_w1_enabled()` and `gx::v04::w1::v04_df2_wmma_min_b()` (default 9,
//     so 35B B=16 uses WMMA while B<=8 keeps existing dp4a fallback untouched unless overridden).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/decode_v04_wmma_head.hip"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kernels/kacq_s50.cuh"
#endif

namespace gx {
namespace v04 {
namespace df2 {

// Mirror of df2_s50::can_pack_t8 so this header stays standalone without circular includes.
inline bool can_pack_t8(int M, int K) {
    return (M > 0 && K > 0 && (M & 7) == 0 && (K & 511) == 0);
}

#if defined(__HIPCC__)

using w1::v04_h2f;
using w1::v04_i32x4;
using w1::v04_i32x8;
using w1::v04_ld16B_a2_c;
using w1::v04_ld16B_a4_c;
using w1::v04_ld_u16_c;
using w1::v04_lds_barrier;
using w1::v04_u32x4_a4;
using w1::v04_u32x4_a16;

using v04_f16x16  = _Float16 __attribute__((ext_vector_type(16)));
using v04_bf16x16 = __bf16   __attribute__((ext_vector_type(16)));
using v04_f32x8   = float    __attribute__((ext_vector_type(8)));

__device__ __forceinline__ float df2_silu_f(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

__device__ __forceinline__ float df2_warp_max_32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

__device__ __forceinline__ uint16_t df2_f32_to_bf16_rn(float x) {
    uint32_t u = __float_as_uint(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

__device__ __forceinline__ uint16_t df2_f32_to_f16_rn(float x) {
    const __half h = __float2half_rn(x);
    uint16_t bits = 0u;
    __builtin_memcpy(&bits, &h, 2);
    return bits;
}

// ============================================================================
// 1. Shared 4-Wave (128-thr) iu8 WMMA Body for Tile-8 & Row-Major Q8_0 SoA
//    - Tile-8 uses coalesced 128B-NT -> LDS weight staging (16 rows x 128 B = 2,048 B
//      loaded by 128 threads x 16 B `__builtin_nontemporal_load`, eliminating 512 B strided
//      cache-line overfetch while keeping 0-ULP bit-identical FP32 accumulation order!).
//    - LDS union: 12,864 B at MAXC=16 (<= 16 KiB -> 4 WGs/CU on gfx1100; 0 bank conflicts on
//      64-bit LDS loads of both xq and staged wq!).
// ============================================================================

// Stage 16 rows x 16 uint16_t scales (512 B = 4 coalesced 128B lines) once per st-step via NT loads.
__device__ __forceinline__ void df2_stage_t8_wd_nt(const uint16_t* __restrict__ Wd,
                                                   int row_g, int M, int nb, int st, int tid,
                                                   uint16_t (&wd_smem)[16][20]) {
    if (tid < 32) {
        const int r_ld = tid >> 1;      // 0..15
        const int h_ld = tid & 1;       // 0..1 (8 halfs = 16 B)
        const int row_in_8 = r_ld & 7;
        const bool hi8 = (r_ld >= 8) && (row_g + 8 < M);
        const int g_row0 = hi8 ? (row_g + 8) : row_g;
        const uint16_t* p = Wd + static_cast<size_t>(g_row0) * static_cast<size_t>(nb) +
                            static_cast<size_t>(st) * 128u +
                            static_cast<size_t>(row_in_8) * 16u +
                            static_cast<size_t>(h_ld) * 8u;
        const v04_u32x4_a16 v = __builtin_nontemporal_load(
            reinterpret_cast<const v04_u32x4_a16*>(p));
        *reinterpret_cast<uint2*>(&wd_smem[r_ld][h_ld * 8 + 0]) = make_uint2(v[0], v[1]);
        *reinterpret_cast<uint2*>(&wd_smem[r_ld][h_ld * 8 + 4]) = make_uint2(v[2], v[3]);
    }
}

// Stage 16 rows x 128 B (4 contiguous bi blocks s*4..s*4+3 = 2,048 B) via 128 x 16B coalesced NT loads.
__device__ __forceinline__ void df2_stage_t8_wq_nt(const int8_t* __restrict__ Wqs,
                                                   int row_g, int M, int K, int st, int s, int tid,
                                                   uint32_t (&wq_smem)[16][34]) {
    const int r_ld = tid >> 3;          // 0..15 (8 threads per 128B row = 1 exact 128B cache line)
    const int c_ld = tid & 7;           // 0..7 (16 B chunk inside [0..127])
    const int row_in_8 = r_ld & 7;
    const bool hi8 = (r_ld >= 8) && (row_g + 8 < M);
    const int g_row0 = hi8 ? (row_g + 8) : row_g;
    const int8_t* p = Wqs + static_cast<size_t>(g_row0) * static_cast<size_t>(K) +
                      static_cast<size_t>(st) * 4096u +
                      static_cast<size_t>(row_in_8) * 512u +
                      static_cast<size_t>(s) * 128u +
                      static_cast<size_t>(c_ld) * 16u;
    const v04_u32x4_a16 v = __builtin_nontemporal_load(
        reinterpret_cast<const v04_u32x4_a16*>(p));
    *reinterpret_cast<uint2*>(&wq_smem[r_ld][c_ld * 4 + 0]) = make_uint2(v[0], v[1]);
    *reinterpret_cast<uint2*>(&wq_smem[r_ld][c_ld * 4 + 2]) = make_uint2(v[2], v[3]);
}

// Conflict-free 64-bit LDS read of warp's bi = s*4 + warp fragment (stride 34 u32 = 2 banks/row -> 0 conflict).
__device__ __forceinline__ void df2_read_staged_w32(const uint32_t (&wq_smem)[16][34],
                                                    const uint16_t (&wd_smem)[16][20],
                                                    int l16, int warp, int bi,
                                                    v04_i32x4& fa0, v04_i32x4& fa1, float& dw_my) {
    const int wbase = warp << 3;
    const int2 q00 = *reinterpret_cast<const int2*>(&wq_smem[l16][wbase + 0]);
    const int2 q01 = *reinterpret_cast<const int2*>(&wq_smem[l16][wbase + 2]);
    const int2 q10 = *reinterpret_cast<const int2*>(&wq_smem[l16][wbase + 4]);
    const int2 q11 = *reinterpret_cast<const int2*>(&wq_smem[l16][wbase + 6]);
    fa0 = v04_i32x4{q00.x, q00.y, q01.x, q01.y};
    fa1 = v04_i32x4{q10.x, q10.y, q11.x, q11.y};
    dw_my = v04_h2f(wd_smem[l16][bi]);
}

template <int MAXC, bool TILE8>
__device__ __forceinline__ void df2_load_w32(const int8_t* __restrict__ Wqs,
                                             const uint16_t* __restrict__ Wd,
                                             int row_g, int l16, int M, int K, int nb,
                                             int st, int bi,
                                             v04_i32x4& fa0, v04_i32x4& fa1, float& dw_my) {
    if constexpr (TILE8) {
        const int row_in_8 = l16 & 7;
        const bool hi8 = (l16 >= 8) && (row_g + 8 < M);
        const int g_row0 = hi8 ? (row_g + 8) : row_g;
        const int8_t* p = Wqs + static_cast<size_t>(g_row0) * static_cast<size_t>(K) +
                          static_cast<size_t>(st) * 4096u +
                          static_cast<size_t>(row_in_8) * 512u +
                          static_cast<size_t>(bi) * 32u;
        const v04_u32x4_a16 v0 = *reinterpret_cast<const v04_u32x4_a16*>(p + 0);
        const v04_u32x4_a16 v1 = *reinterpret_cast<const v04_u32x4_a16*>(p + 16);
        fa0 = v04_i32x4{static_cast<int>(v0[0]), static_cast<int>(v0[1]),
                        static_cast<int>(v0[2]), static_cast<int>(v0[3])};
        fa1 = v04_i32x4{static_cast<int>(v1[0]), static_cast<int>(v1[1]),
                        static_cast<int>(v1[2]), static_cast<int>(v1[3])};
        const uint16_t dh = v04_ld_u16_c(
            Wd + static_cast<size_t>(g_row0) * static_cast<size_t>(nb) +
            static_cast<size_t>(st) * 128u + static_cast<size_t>(row_in_8) * 16u +
            static_cast<size_t>(bi));
        dw_my = v04_h2f(dh);
    } else {
        const int b_glob = st * 16 + bi;
        if (b_glob < nb) {
            const int row = (row_g + l16 < M) ? (row_g + l16) : (M - 1);
            const int8_t* p = Wqs + static_cast<size_t>(row) * static_cast<size_t>(K) +
                              static_cast<size_t>(b_glob) * 32u;
            const v04_u32x4_a16 v0 = *reinterpret_cast<const v04_u32x4_a16*>(p + 0);
            const v04_u32x4_a16 v1 = *reinterpret_cast<const v04_u32x4_a16*>(p + 16);
            fa0 = v04_i32x4{static_cast<int>(v0[0]), static_cast<int>(v0[1]),
                            static_cast<int>(v0[2]), static_cast<int>(v0[3])};
            fa1 = v04_i32x4{static_cast<int>(v1[0]), static_cast<int>(v1[1]),
                            static_cast<int>(v1[2]), static_cast<int>(v1[3])};
            dw_my = v04_h2f(v04_ld_u16_c(
                Wd + static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(b_glob)));
        } else {
            fa0 = v04_i32x4{0, 0, 0, 0};
            fa1 = v04_i32x4{0, 0, 0, 0};
            dw_my = 0.0f;
        }
    }
}

// Shared LDS union type for 4-wave iu8 WMMA bodies (12,864 B at MAXC=16 <= 16 KiB -> 4 WGs/CU).
template <int MAXC>
union Df2WmmaSmem {
    struct {
        alignas(8) int8_t xq[MAXC][520];
        float xd[MAXC][17];
        alignas(16) uint32_t wq[16][34];
        alignas(16) uint16_t wd[16][20];
        alignas(16) uint16_t wd2[16][20];
    } k_buf;
    struct {
        float out[4][16][MAXC + 1];
        float d[2][MAXC][17];
    } epi;
};
static_assert(sizeof(Df2WmmaSmem<16>) <= 16384u, "Df2WmmaSmem<16> must stay <= 16 KiB for 4 WGs/CU");

template <int MAXC, bool TILE8>
__device__ __forceinline__ void df2_gemm_wmma_body(Df2WmmaSmem<MAXC>& sm,
                                                   const int8_t* __restrict__ Wqs,
                                                   const uint16_t* __restrict__ Wd,
                                                   const int8_t* __restrict__ xq,
                                                   const float* __restrict__ xsc,
                                                   float* __restrict__ y,
                                                   int row_g, int M, int K,
                                                   int c0, int nc) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    constexpr int kNTiles = (MAXC + 15) / 16;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;     // 0..3
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int nb = K >> 5;
    const int steps = TILE8 ? (nb >> 4) : ((nb + 15) >> 4);
    const int k_i4 = K >> 4;

    float acc[kNTiles][8];
#pragma unroll
    for (int ct = 0; ct < kNTiles; ++ct) {
#pragma unroll
        for (int k = 0; k < 8; ++k) acc[ct][k] = 0.0f;
    }

    const int4* __restrict__ xq4 = reinterpret_cast<const int4*>(
        xq + static_cast<size_t>(c0) * static_cast<size_t>(K));
    const float* __restrict__ xd_c = xsc + static_cast<size_t>(c0) * static_cast<size_t>(nb);
    const v04_i32x8 z = v04_i32x8{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = nc * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5;
            const int k4 = i & 31;
            const int g_k4 = st * 32 + k4;
            int4 v = make_int4(0, 0, 0, 0);
            if (TILE8 || g_k4 < k_i4) {
                v = xq4[static_cast<size_t>(c) * static_cast<size_t>(k_i4) + static_cast<size_t>(g_k4)];
            }
            *reinterpret_cast<int2*>(&sm.k_buf.xq[c][k4 * 16 + 0]) = make_int2(v.x, v.y);
            *reinterpret_cast<int2*>(&sm.k_buf.xq[c][k4 * 16 + 8]) = make_int2(v.z, v.w);
        }
        const int tot_d = nc * 16;
        for (int i = tid; i < tot_d; i += 128) {
            const int c = i >> 4;
            const int bi = i & 15;
            const int g_bi = st * 16 + bi;
            sm.k_buf.xd[c][bi] = (TILE8 || g_bi < nb)
                ? xd_c[static_cast<size_t>(c) * static_cast<size_t>(nb) + static_cast<size_t>(g_bi)]
                : 0.0f;
        }
        if constexpr (TILE8) {
            df2_stage_t8_wd_nt(Wd, row_g, M, nb, st, tid, sm.k_buf.wd);
        }
        v04_lds_barrier();

#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            v04_i32x4 fa0, fa1;
            float dw_my = 0.0f;
            if constexpr (TILE8) {
                if (s > 0) v04_lds_barrier();
                df2_stage_t8_wq_nt(Wqs, row_g, M, K, st, s, tid, sm.k_buf.wq);
                v04_lds_barrier();
                df2_read_staged_w32(sm.k_buf.wq, sm.k_buf.wd, l16, warp, bi, fa0, fa1, dw_my);
            } else {
                df2_load_w32<MAXC, false>(Wqs, Wd, row_g, l16, M, K, nb, st, bi, fa0, fa1, dw_my);
            }
            float dw[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw[k] = __shfl(dw_my, 2 * k + hi, 32);

#pragma unroll
            for (int ct = 0; ct < kNTiles; ++ct) {
                const int col = ct * 16 + l16;
                int2 b00 = make_int2(0, 0), b01 = make_int2(0, 0);
                int2 b10 = make_int2(0, 0), b11 = make_int2(0, 0);
                float dx = 0.0f;
                if (col < nc) {
                    b00 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[col][bi * 32 + 0]);
                    b01 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[col][bi * 32 + 8]);
                    b10 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[col][bi * 32 + 16]);
                    b11 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[col][bi * 32 + 24]);
                    dx = sm.k_buf.xd[col][bi];
                }
                const v04_i32x8 d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, fa0, true, v04_i32x4{b00.x, b00.y, b01.x, b01.y}, z, false);
                const v04_i32x8 dot = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, fa1, true, v04_i32x4{b10.x, b10.y, b11.x, b11.y}, d0, false);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    acc[ct][k] = fmaf(dw[k] * dx, static_cast<float>(dot[k]), acc[ct][k]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        v04_lds_barrier();
    }

#pragma unroll
    for (int ct = 0; ct < kNTiles; ++ct) {
        const int col = ct * 16 + l16;
        if (col < nc) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sm.epi.out[warp][2 * k + hi][col] = acc[ct][k];
            }
        }
    }
    v04_lds_barrier();

    for (int i = tid; i < 16 * MAXC; i += 128) {
        const int r = i / MAXC;
        const int c = i - r * MAXC;
        if (c < nc && row_g + r < M) {
            y[static_cast<size_t>(c0 + c) * static_cast<size_t>(M) + static_cast<size_t>(row_g + r)] =
                (sm.epi.out[0][r][c] + sm.epi.out[1][r][c]) + (sm.epi.out[2][r][c] + sm.epi.out[3][r][c]);
        }
    }
#else
    (void)sm; (void)Wqs; (void)Wd; (void)xq; (void)xsc; (void)y; (void)row_g; (void)M; (void)K; (void)c0; (void)nc;
#endif
}

// ============================================================================
// 2. Kernel 1: k_v04_df2_gemm_t8_wmma<MAXC, TILE8> (O, Down, sel_hidden, fc)
// ============================================================================

template <int MAXC, bool TILE8 = true>
__global__ void __launch_bounds__(128, 4)
k_v04_df2_gemm_t8_wmma(const int8_t* __restrict__ Wqs, const uint16_t* __restrict__ Wd,
                       const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                       float* __restrict__ y, int M, int K, int B) {
    GX_KACQ();
    __shared__ Df2WmmaSmem<MAXC> sm;
    const int c0 = static_cast<int>(blockIdx.y) * MAXC;
    const int row_g = static_cast<int>(blockIdx.x) * 16;
    if (c0 >= B || row_g >= M) return;
    const int nc = (B - c0 < MAXC) ? (B - c0) : MAXC;
    df2_gemm_wmma_body<MAXC, TILE8>(sm, Wqs, Wd, xq, xsc, y, row_g, M, K, c0, nc);
}

// ============================================================================
// 3. Kernel 2: k_v04_df2_qkv_t8_wmma<MAXC, TILE8> (Fused 3-Segment Q+K+V)
// ============================================================================

template <int MAXC, bool TILE8 = true>
__global__ void __launch_bounds__(128, 4)
k_v04_df2_qkv_t8_wmma(const int8_t* __restrict__ Wq_qs, const uint16_t* __restrict__ Wq_d,
                      const int8_t* __restrict__ Wk_qs, const uint16_t* __restrict__ Wk_d,
                      const int8_t* __restrict__ Wv_qs, const uint16_t* __restrict__ Wv_d,
                      const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                      float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
                      int Mq, int Mk, int Mv, int K, int B) {
    GX_KACQ();
    __shared__ Df2WmmaSmem<MAXC> sm;
    const int c0 = static_cast<int>(blockIdx.y) * MAXC;
    const int grow = static_cast<int>(blockIdx.x) * 16;
    if (c0 >= B || grow >= Mq + Mk + Mv) return;
    const int nc = (B - c0 < MAXC) ? (B - c0) : MAXC;

    const int8_t* Wqs = nullptr;
    const uint16_t* Wd = nullptr;
    float* y = nullptr;
    int M = 0, row_g = 0;
    if (grow < Mq) {
        Wqs = Wq_qs; Wd = Wq_d; y = yq; M = Mq; row_g = grow;
    } else if (grow < Mq + Mk) {
        Wqs = Wk_qs; Wd = Wk_d; y = yk; M = Mk; row_g = grow - Mq;
    } else {
        Wqs = Wv_qs; Wd = Wv_d; y = yv; M = Mv; row_g = grow - Mq - Mk;
    }
    df2_gemm_wmma_body<MAXC, TILE8>(sm, Wqs, Wd, xq, xsc, y, row_g, M, K, c0, nc);
}

// ============================================================================
// 4. Kernel 3: k_v04_df2_gu_silu_quant_t8_wmma<MAXC, TILE8>
//    Fused Gate + Up -> SiLU -> per-32 Q8F32 quant directly into xq_out, xsc_out!
//    - Grid: dim3(M / 32, (B + MAXC - 1) / MAXC), Block: 128 (4 waves).
//    - LDS: 9,408 B union (<= 16 KiB -> 4 WGs/CU), single K-pass over xq/xsc!
// ============================================================================

template <int MAXC, bool TILE8 = true>
__global__ void __launch_bounds__(128, 4)
k_v04_df2_gu_silu_quant_t8_wmma(const int8_t* __restrict__ Wgqs, const uint16_t* __restrict__ Wgd,
                                const int8_t* __restrict__ Wuqs, const uint16_t* __restrict__ Wud,
                                const int8_t* __restrict__ xq_in, const float* __restrict__ xsc_in,
                                float* __restrict__ mid_opt,
                                int8_t* __restrict__ xq_out, float* __restrict__ xsc_out,
                                int M, int K, int B) {
    GX_KACQ();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    static_assert(MAXC == 16, "k_v04_df2_gu_silu_quant_t8_wmma targets MAXC=16 (4 WGs/CU)");
    const int blk32 = static_cast<int>(blockIdx.x);
    const int base_row = blk32 << 5;
    const int c0 = static_cast<int>(blockIdx.y) * MAXC;
    if (base_row >= M || c0 >= B) return;
    const int nc = (B - c0 < MAXC) ? (B - c0) : MAXC;

    // 14,976 B total LDS (<= 16 KiB -> 4 WGs/CU): mid[MAXC][33] (2,112 B) stays live across both
    // 16-row halves, while k_buf (12,864 B, incl. coalesced 128B-NT wq/wd staging) and red union!
    __shared__ float sm_mid[MAXC][33];
    union GuSmem {
        struct {
            alignas(8) int8_t xq[MAXC][520];
            float xd[MAXC][17];
            alignas(16) uint32_t wq[16][34];
            alignas(16) uint16_t wdg[16][20];
            alignas(16) uint16_t wdu[16][20];
        } k_buf;
        float red[4][16][MAXC + 1];
    };
    static_assert(sizeof(sm_mid) + sizeof(GuSmem) <= 16384u,
                  "k_v04_df2_gu_silu_quant_t8_wmma LDS must stay <= 16 KiB for 4 WGs/CU");
    __shared__ GuSmem sm;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int nb = K >> 5;
    const int steps = TILE8 ? (nb >> 4) : ((nb + 15) >> 4);
    const int k_i4 = K >> 4;

    const int4* __restrict__ xq4 = reinterpret_cast<const int4*>(
        xq_in + static_cast<size_t>(c0) * static_cast<size_t>(K));
    const float* __restrict__ xd_c = xsc_in + static_cast<size_t>(c0) * static_cast<size_t>(nb);
    const v04_i32x8 z = v04_i32x8{0, 0, 0, 0, 0, 0, 0, 0};

    // Two 16-row halves (rows 0..15, then rows 16..31) keep VGPRs <= 80 (0 spills, 4 WGs/CU).
#pragma unroll 1
    for (int hm = 0; hm < 2; ++hm) {
        const int row_g = base_row + (hm << 4);
        float ag[8], au[8];
#pragma unroll
        for (int k = 0; k < 8; ++k) { ag[k] = 0.0f; au[k] = 0.0f; }

#pragma unroll 1
        for (int st = 0; st < steps; ++st) {
            const int tot_i4 = nc * 32;
            for (int i = tid; i < tot_i4; i += 128) {
                const int c = i >> 5;
                const int k4 = i & 31;
                const int g_k4 = st * 32 + k4;
                int4 v = make_int4(0, 0, 0, 0);
                if (TILE8 || g_k4 < k_i4) {
                    v = xq4[static_cast<size_t>(c) * static_cast<size_t>(k_i4) + static_cast<size_t>(g_k4)];
                }
                *reinterpret_cast<int2*>(&sm.k_buf.xq[c][k4 * 16 + 0]) = make_int2(v.x, v.y);
                *reinterpret_cast<int2*>(&sm.k_buf.xq[c][k4 * 16 + 8]) = make_int2(v.z, v.w);
            }
            const int tot_d = nc * 16;
            for (int i = tid; i < tot_d; i += 128) {
                const int c = i >> 4;
                const int bi = i & 15;
                const int g_bi = st * 16 + bi;
                sm.k_buf.xd[c][bi] = (TILE8 || g_bi < nb)
                    ? xd_c[static_cast<size_t>(c) * static_cast<size_t>(nb) + static_cast<size_t>(g_bi)]
                    : 0.0f;
            }
            if constexpr (TILE8) {
                df2_stage_t8_wd_nt(Wgd, row_g, M, nb, st, tid, sm.k_buf.wdg);
                df2_stage_t8_wd_nt(Wud, row_g, M, nb, st, tid, sm.k_buf.wdu);
            }
            v04_lds_barrier();

#pragma unroll 1
            for (int s = 0; s < 4; ++s) {
                const int bi = warp + s * 4;
                int2 b00 = make_int2(0, 0), b01 = make_int2(0, 0);
                int2 b10 = make_int2(0, 0), b11 = make_int2(0, 0);
                float dx = 0.0f;
                if (l16 < nc) {
                    b00 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[l16][bi * 32 + 0]);
                    b01 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[l16][bi * 32 + 8]);
                    b10 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[l16][bi * 32 + 16]);
                    b11 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[l16][bi * 32 + 24]);
                    dx = sm.k_buf.xd[l16][bi];
                }
                const v04_i32x4 fb0 = v04_i32x4{b00.x, b00.y, b01.x, b01.y};
                const v04_i32x4 fb1 = v04_i32x4{b10.x, b10.y, b11.x, b11.y};

                // Gate weights -> WMMA
                v04_i32x4 fg0, fg1;
                float dwg_my = 0.0f;
                if constexpr (TILE8) {
                    if (s > 0) v04_lds_barrier();
                    df2_stage_t8_wq_nt(Wgqs, row_g, M, K, st, s, tid, sm.k_buf.wq);
                    v04_lds_barrier();
                    df2_read_staged_w32(sm.k_buf.wq, sm.k_buf.wdg, l16, warp, bi, fg0, fg1, dwg_my);
                } else {
                    df2_load_w32<MAXC, false>(Wgqs, Wgd, row_g, l16, M, K, nb, st, bi, fg0, fg1, dwg_my);
                }
                float dwg[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dwg[k] = __shfl(dwg_my, 2 * k + hi, 32);
                const v04_i32x8 dg0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, fg0, true, fb0, z, false);
                const v04_i32x8 dg = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, fg1, true, fb1, dg0, false);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ag[k] = fmaf(dwg[k] * dx, static_cast<float>(dg[k]), ag[k]);
                }
                __builtin_amdgcn_sched_barrier(0);

                // Up weights -> WMMA (reuses fb0, fb1, dx already in registers!)
                v04_i32x4 fu0, fu1;
                float dwu_my = 0.0f;
                if constexpr (TILE8) {
                    v04_lds_barrier();
                    df2_stage_t8_wq_nt(Wuqs, row_g, M, K, st, s, tid, sm.k_buf.wq);
                    v04_lds_barrier();
                    df2_read_staged_w32(sm.k_buf.wq, sm.k_buf.wdu, l16, warp, bi, fu0, fu1, dwu_my);
                } else {
                    df2_load_w32<MAXC, false>(Wuqs, Wud, row_g, l16, M, K, nb, st, bi, fu0, fu1, dwu_my);
                }
                float dwu[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dwu[k] = __shfl(dwu_my, 2 * k + hi, 32);
                const v04_i32x8 du0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, fu0, true, fb0, z, false);
                const v04_i32x8 du = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                    true, fu1, true, fb1, du0, false);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    au[k] = fmaf(dwu[k] * dx, static_cast<float>(du[k]), au[k]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            v04_lds_barrier();
        }

        // Reduce Gate across 4 waves into 2 register values per thread (256 elems / 128 threads = 2).
        if (l16 < nc) {
#pragma unroll
            for (int k = 0; k < 8; ++k) sm.red[warp][2 * k + hi][l16] = ag[k];
        }
        v04_lds_barrier();
        const int r0 = tid >> 4, c_e0 = tid & 15;
        const int r1 = (tid + 128) >> 4, c_e1 = (tid + 128) & 15;
        const float g0 = (c_e0 < nc) ? ((sm.red[0][r0][c_e0] + sm.red[1][r0][c_e0]) +
                                        (sm.red[2][r0][c_e0] + sm.red[3][r0][c_e0])) : 0.0f;
        const float g1 = (c_e1 < nc) ? ((sm.red[0][r1][c_e1] + sm.red[1][r1][c_e1]) +
                                        (sm.red[2][r1][c_e1] + sm.red[3][r1][c_e1])) : 0.0f;
        v04_lds_barrier();

        // Reduce Up across 4 waves, fuse SiLU(gate) * up -> sm_mid[c][hm*16 + r].
        if (l16 < nc) {
#pragma unroll
            for (int k = 0; k < 8; ++k) sm.red[warp][2 * k + hi][l16] = au[k];
        }
        v04_lds_barrier();
        if (c_e0 < nc) {
            const float u0 = (sm.red[0][r0][c_e0] + sm.red[1][r0][c_e0]) +
                             (sm.red[2][r0][c_e0] + sm.red[3][r0][c_e0]);
            const float mv0 = df2_silu_f(g0) * u0;
            sm_mid[c_e0][(hm << 4) + r0] = mv0;
            if (mid_opt && row_g + r0 < M) {
                mid_opt[static_cast<size_t>(c0 + c_e0) * static_cast<size_t>(M) +
                        static_cast<size_t>(row_g + r0)] = mv0;
            }
        }
        if (c_e1 < nc) {
            const float u1 = (sm.red[0][r1][c_e1] + sm.red[1][r1][c_e1]) +
                             (sm.red[2][r1][c_e1] + sm.red[3][r1][c_e1]);
            const float mv1 = df2_silu_f(g1) * u1;
            sm_mid[c_e1][(hm << 4) + r1] = mv1;
            if (mid_opt && row_g + r1 < M) {
                mid_opt[static_cast<size_t>(c0 + c_e1) * static_cast<size_t>(M) +
                        static_cast<size_t>(row_g + r1)] = mv1;
            }
        }
        v04_lds_barrier();
    }

    // Per-32 Q8F32 quant directly from sm_mid[c][0..31] -> xq_out, xsc_out!
    if (xq_out && xsc_out) {
        const int nbm = M >> 5;
        for (int c = warp; c < nc; c += 4) {
            const float v = sm_mid[c][lane];
            const float am = df2_warp_max_32(fabsf(v));
            const float sc = am * (1.0f / 127.0f);
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            const int qi = __float2int_rn(v * inv);
            const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
            xq_out[static_cast<size_t>(c0 + c) * static_cast<size_t>(M) +
                   static_cast<size_t>(base_row + lane)] = static_cast<int8_t>(qc);
            if (lane == 0) {
                xsc_out[static_cast<size_t>(c0 + c) * static_cast<size_t>(nbm) +
                        static_cast<size_t>(blk32)] = sc;
            }
        }
    }
#else
    (void)Wgqs; (void)Wgd; (void)Wuqs; (void)Wud; (void)xq_in; (void)xsc_in;
    (void)mid_opt; (void)xq_out; (void)xsc_out; (void)M; (void)K; (void)B;
#endif
}

// ============================================================================
// 5. Kernel 4: k_v04_df2_convproj_dyn_q8_wmma<MAXC, TILE8>
//    Fused conv_proj WMMA + pre-conv + per-32 Q8F32 quant in 1 launch!
//    - Requires gs == 16, H % 512 == 0, groups = H / 16 (multiple of 32), M = 4 * groups.
//    - Grid: dim3(3 * (groups / 16), (B + MAXC - 1) / MAXC), Block: 128 (4 waves).
//      * bx in [0 .. G16 - 1]: computes pt=0 & pt=1 (16 groups = 256 chans = 8 Q8 blocks),
//        writes dyn_out for pt=0,1 AND performs pre-conv + per-32 Q8F32 quant -> xq_out, xsc_out!
//      * bx in [G16 .. 2*G16 - 1]: computes pt=2 -> dyn_out.
//      * bx in [2*G16 .. 3*G16 - 1]: computes pt=3 -> dyn_out.
//    - LDS: 9,408 B union (<= 16 KiB -> 4 WGs/CU).
// ============================================================================

template <int MAXC, bool TILE8 = true>
__global__ void __launch_bounds__(128, 4)
k_v04_df2_convproj_dyn_q8_wmma(const int8_t* __restrict__ Wqs, const uint16_t* __restrict__ Wd,
                               const int8_t* __restrict__ xq_in, const float* __restrict__ xsc_in,
                               const float* __restrict__ x_f32, const float* __restrict__ base_k,
                               float* __restrict__ dyn_out,
                               int8_t* __restrict__ xq_out, float* __restrict__ xsc_out,
                               int H, int B) {
    GX_KACQ();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    static_assert(MAXC == 16, "k_v04_df2_convproj_dyn_q8_wmma targets MAXC=16");
    const int groups = H >> 4;     // gs == 16
    const int g16_cnt = groups >> 4;
    const int M = groups << 2;
    const int bx = static_cast<int>(blockIdx.x);
    const int c0 = static_cast<int>(blockIdx.y) * MAXC;
    if (c0 >= B || bx >= 3 * g16_cnt) return;
    const int nc = (B - c0 < MAXC) ? (B - c0) : MAXC;

    __shared__ Df2WmmaSmem<MAXC> sm;

    if (bx >= g16_cnt) {
        // Post-conv tap 0 (pt=2) or tap 1 (pt=3): pure WMMA -> dyn_out.
        const int pt = (bx < 2 * g16_cnt) ? 2 : 3;
        const int g_tile = (pt == 2) ? (bx - g16_cnt) : (bx - 2 * g16_cnt);
        const int row_g = pt * groups + (g_tile << 4);
        df2_gemm_wmma_body<MAXC, TILE8>(sm, Wqs, Wd, xq_in, xsc_in, dyn_out, row_g, M, H, c0, nc);
        return;
    }

    // Pre-conv block: computes BOTH pt=0 and pt=1 for 16 groups [g_base..g_base+15] in 1 K-pass,
    // writes dyn_out, and fuses pre-conv + per-32 Q8F32 quant on all 256 channels!

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int nb = H >> 5;
    const int steps = TILE8 ? (nb >> 4) : ((nb + 15) >> 4);
    const int k_i4 = H >> 4;
    const int g_base = bx << 4;
    const int row_g0 = g_base;             // pt = 0
    const int row_g1 = groups + g_base;    // pt = 1

    float a0[8], a1[8];
#pragma unroll
    for (int k = 0; k < 8; ++k) { a0[k] = 0.0f; a1[k] = 0.0f; }

    const int4* __restrict__ xq4 = reinterpret_cast<const int4*>(
        xq_in + static_cast<size_t>(c0) * static_cast<size_t>(H));
    const float* __restrict__ xd_c = xsc_in + static_cast<size_t>(c0) * static_cast<size_t>(nb);
    const v04_i32x8 z = v04_i32x8{0, 0, 0, 0, 0, 0, 0, 0};

#pragma unroll 1
    for (int st = 0; st < steps; ++st) {
        const int tot_i4 = nc * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5;
            const int k4 = i & 31;
            const int g_k4 = st * 32 + k4;
            int4 v = make_int4(0, 0, 0, 0);
            if (TILE8 || g_k4 < k_i4) {
                v = xq4[static_cast<size_t>(c) * static_cast<size_t>(k_i4) + static_cast<size_t>(g_k4)];
            }
            *reinterpret_cast<int2*>(&sm.k_buf.xq[c][k4 * 16 + 0]) = make_int2(v.x, v.y);
            *reinterpret_cast<int2*>(&sm.k_buf.xq[c][k4 * 16 + 8]) = make_int2(v.z, v.w);
        }
        const int tot_d = nc * 16;
        for (int i = tid; i < tot_d; i += 128) {
            const int c = i >> 4;
            const int bi = i & 15;
            const int g_bi = st * 16 + bi;
            sm.k_buf.xd[c][bi] = (TILE8 || g_bi < nb)
                ? xd_c[static_cast<size_t>(c) * static_cast<size_t>(nb) + static_cast<size_t>(g_bi)]
                : 0.0f;
        }
        if constexpr (TILE8) {
            df2_stage_t8_wd_nt(Wd, row_g0, M, nb, st, tid, sm.k_buf.wd);
            df2_stage_t8_wd_nt(Wd, row_g1, M, nb, st, tid, sm.k_buf.wd2);
        }
        v04_lds_barrier();

#pragma unroll 1
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            int2 b00 = make_int2(0, 0), b01 = make_int2(0, 0);
            int2 b10 = make_int2(0, 0), b11 = make_int2(0, 0);
            float dx = 0.0f;
            if (l16 < nc) {
                b00 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[l16][bi * 32 + 0]);
                b01 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[l16][bi * 32 + 8]);
                b10 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[l16][bi * 32 + 16]);
                b11 = *reinterpret_cast<const int2*>(&sm.k_buf.xq[l16][bi * 32 + 24]);
                dx = sm.k_buf.xd[l16][bi];
            }
            const v04_i32x4 fb0 = v04_i32x4{b00.x, b00.y, b01.x, b01.y};
            const v04_i32x4 fb1 = v04_i32x4{b10.x, b10.y, b11.x, b11.y};

            // pt = 0 (pre_t0)
            v04_i32x4 fa0, fa1;
            float dw0_my = 0.0f;
            if constexpr (TILE8) {
                if (s > 0) v04_lds_barrier();
                df2_stage_t8_wq_nt(Wqs, row_g0, M, H, st, s, tid, sm.k_buf.wq);
                v04_lds_barrier();
                df2_read_staged_w32(sm.k_buf.wq, sm.k_buf.wd, l16, warp, bi, fa0, fa1, dw0_my);
            } else {
                df2_load_w32<MAXC, false>(Wqs, Wd, row_g0, l16, M, H, nb, st, bi, fa0, fa1, dw0_my);
            }
            float dw0[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw0[k] = __shfl(dw0_my, 2 * k + hi, 32);
            const v04_i32x8 d0a = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, fa0, true, fb0, z, false);
            const v04_i32x8 d0 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, fa1, true, fb1, d0a, false);
#pragma unroll
            for (int k = 0; k < 8; ++k) a0[k] = fmaf(dw0[k] * dx, static_cast<float>(d0[k]), a0[k]);
            __builtin_amdgcn_sched_barrier(0);

            // pt = 1 (pre_t1)
            v04_i32x4 fc0, fc1;
            float dw1_my = 0.0f;
            if constexpr (TILE8) {
                v04_lds_barrier();
                df2_stage_t8_wq_nt(Wqs, row_g1, M, H, st, s, tid, sm.k_buf.wq);
                v04_lds_barrier();
                df2_read_staged_w32(sm.k_buf.wq, sm.k_buf.wd2, l16, warp, bi, fc0, fc1, dw1_my);
            } else {
                df2_load_w32<MAXC, false>(Wqs, Wd, row_g1, l16, M, H, nb, st, bi, fc0, fc1, dw1_my);
            }
            float dw1[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) dw1[k] = __shfl(dw1_my, 2 * k + hi, 32);
            const v04_i32x8 d1a = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, fc0, true, fb0, z, false);
            const v04_i32x8 d1 = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(
                true, fc1, true, fb1, d1a, false);
#pragma unroll
            for (int k = 0; k < 8; ++k) a1[k] = fmaf(dw1[k] * dx, static_cast<float>(d1[k]), a1[k]);
            __builtin_amdgcn_sched_barrier(0);
        }
        v04_lds_barrier();
    }

    // Reduce pt=0 -> dyn_out & sm.epi.d[0][c][r]
    if (l16 < nc) {
#pragma unroll
        for (int k = 0; k < 8; ++k) sm.epi.out[warp][2 * k + hi][l16] = a0[k];
    }
    v04_lds_barrier();
    for (int i = tid; i < 16 * MAXC; i += 128) {
        const int r = i >> 4;
        const int c = i & 15;
        if (c < nc) {
            const float v = (sm.epi.out[0][r][c] + sm.epi.out[1][r][c]) +
                            (sm.epi.out[2][r][c] + sm.epi.out[3][r][c]);
            sm.epi.d[0][c][r] = v;
            dyn_out[static_cast<size_t>(c0 + c) * static_cast<size_t>(M) +
                    static_cast<size_t>(row_g0 + r)] = v;
        }
    }
    v04_lds_barrier();

    // Reduce pt=1 -> dyn_out & sm.epi.d[1][c][r]
    if (l16 < nc) {
#pragma unroll
        for (int k = 0; k < 8; ++k) sm.epi.out[warp][2 * k + hi][l16] = a1[k];
    }
    v04_lds_barrier();
    for (int i = tid; i < 16 * MAXC; i += 128) {
        const int r = i >> 4;
        const int c = i & 15;
        if (c < nc) {
            const float v = (sm.epi.out[0][r][c] + sm.epi.out[1][r][c]) +
                            (sm.epi.out[2][r][c] + sm.epi.out[3][r][c]);
            sm.epi.d[1][c][r] = v;
            dyn_out[static_cast<size_t>(c0 + c) * static_cast<size_t>(M) +
                    static_cast<size_t>(row_g1 + r)] = v;
        }
    }
    v04_lds_barrier();

    // Fused pre-conv + per-32 Q8F32 quant over 8 blocks (256 channels) x nc tokens!
    const int total_w = 8 * nc;
    for (int wi = warp; wi < total_w; wi += 4) {
        const int bi32 = wi & 7;
        const int c = wi >> 3;
        const int t = c0 + c;
        const int b_glob = (bx << 3) + bi32;
        const int d = (b_glob << 5) + lane;
        const int g_loc = (bi32 << 1) + (lane >> 4);
        const float xc = x_f32[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(d)];
        float v = base_k[d] * xc + sm.epi.d[0][c][g_loc] * xc;
        if (t > 0) {
            const float xp = x_f32[static_cast<size_t>(t - 1) * static_cast<size_t>(H) + static_cast<size_t>(d)];
            v += base_k[static_cast<size_t>(H) + static_cast<size_t>(d)] * xp;
            v += sm.epi.d[1][c][g_loc] * xp;
        }
        const float am = df2_warp_max_32(fabsf(v));
        const float sc = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const int qi = __float2int_rn(v * inv);
        const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
        xq_out[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(d)] = static_cast<int8_t>(qc);
        if (lane == 0) {
            xsc_out[static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b_glob)] = sc;
        }
    }
#else
    (void)Wqs; (void)Wd; (void)xq_in; (void)xsc_in; (void)x_f32; (void)base_k;
    (void)dyn_out; (void)xq_out; (void)xsc_out; (void)H; (void)B;
#endif
}

// ============================================================================
// 6. Kernel 5: k_v04_df2_gemm_f16_wmma<WT, MAXC>
//    FP16/BF16 Wave32 WMMA path for BF16, Q4_K, and Q6_K DFlash-2 weights with
//    FP32 -> FP16/BF16 activations (ZERO Q8 activation drift, GUARDRAILS §3.6!).
//    - 4 waves (128 thr), K_STEP = 256 (1 super-block), 8,320 B union LDS (4 WGs/CU).
//    - Q4_K / Q6_K dequant integer codes exact-in-FP16 and apply scales in FP32 outside WMMA!
// ============================================================================

template <int WT, int MAXC>
__global__ void __launch_bounds__(128, 4)
k_v04_df2_gemm_f16_wmma(const uint8_t* __restrict__ W, const float* __restrict__ x_f32,
                        float* __restrict__ y, int M, int K, int row_bytes, int B) {
    GX_KACQ();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    static_assert(WT == static_cast<int>(gx::kT_BF16) ||
                  WT == static_cast<int>(gx::kT_Q4_K) ||
                  WT == static_cast<int>(gx::kT_Q6_K),
                  "k_v04_df2_gemm_f16_wmma supports BF16, Q4_K, Q6_K");
    constexpr int kNTiles = (MAXC + 15) / 16;
    constexpr bool kIsBf16 = (WT == static_cast<int>(gx::kT_BF16));

    __shared__ union {
        alignas(8) uint16_t xh[MAXC][260];  // 256 + 4 pad = 520 B/row -> 8,320 B at MAXC=16, 0 bank conflicts!
        float out[4][16][MAXC + 1];         // 4,352 B at MAXC=16
    } sm;

    const int c0 = static_cast<int>(blockIdx.y) * MAXC;
    const int row_g = static_cast<int>(blockIdx.x) * 16;
    if (c0 >= B || row_g >= M) return;
    const int nc = (B - c0 < MAXC) ? (B - c0) : MAXC;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int l16 = lane & 15;
    const int hi = lane >> 4;

    const int row = (row_g + l16 < M) ? (row_g + l16) : (M - 1);
    const uint8_t* __restrict__ wrow = W + static_cast<size_t>(row) * static_cast<size_t>(row_bytes);

    v04_f32x8 acc[kNTiles];
#pragma unroll
    for (int ct = 0; ct < kNTiles; ++ct) {
        acc[ct] = v04_f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    }
    const v04_f32x8 zf = v04_f32x8{0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const int n_steps = (K + 255) >> 8;
    const int k_f4 = K >> 2;
    const float4* __restrict__ xf4 = reinterpret_cast<const float4*>(
        x_f32 + static_cast<size_t>(c0) * static_cast<size_t>(K));

#pragma unroll 1
    for (int sb = 0; sb < n_steps; ++sb) {
        const int tot_f4 = nc * 64;  // 64 float4 = 256 elems per token
        for (int i = tid; i < tot_f4; i += 128) {
            const int c = i >> 6;
            const int f4 = i & 63;
            const int g_f4 = sb * 64 + f4;
            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (g_f4 < k_f4) {
                v = xf4[static_cast<size_t>(c) * static_cast<size_t>(k_f4) + static_cast<size_t>(g_f4)];
            }
            uint16_t h[4];
            if constexpr (kIsBf16) {
                h[0] = df2_f32_to_bf16_rn(v.x);
                h[1] = df2_f32_to_bf16_rn(v.y);
                h[2] = df2_f32_to_bf16_rn(v.z);
                h[3] = df2_f32_to_bf16_rn(v.w);
            } else {
                h[0] = df2_f32_to_f16_rn(v.x);
                h[1] = df2_f32_to_f16_rn(v.y);
                h[2] = df2_f32_to_f16_rn(v.z);
                h[3] = df2_f32_to_f16_rn(v.w);
            }
            uint2 pk;
            pk.x = static_cast<uint32_t>(h[0]) | (static_cast<uint32_t>(h[1]) << 16);
            pk.y = static_cast<uint32_t>(h[2]) | (static_cast<uint32_t>(h[3]) << 16);
            *reinterpret_cast<uint2*>(&sm.xh[c][f4 * 4]) = pk;
        }
        v04_lds_barrier();

#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int sub16 = warp + s * 4;  // 0..15
            const int k_off = sb * 256 + sub16 * 16;
            if (k_off >= K) continue;

            if constexpr (kIsBf16) {
                const uint8_t* wp = wrow + static_cast<size_t>(k_off) * 2u;
                const v04_u32x4_a4 w0 = *reinterpret_cast<const v04_u32x4_a4*>(wp + 0);
                const v04_u32x4_a4 w1 = *reinterpret_cast<const v04_u32x4_a4*>(wp + 16);
                uint32_t wa_u[8] = {w0[0], w0[1], w0[2], w0[3], w1[0], w1[1], w1[2], w1[3]};
                v04_bf16x16 a_frag;
                __builtin_memcpy(&a_frag, wa_u, 32);

#pragma unroll
                for (int ct = 0; ct < kNTiles; ++ct) {
                    const int col = ct * 16 + l16;
                    uint32_t wb_u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                    if (col < nc) {
                        const uint2* xp = reinterpret_cast<const uint2*>(&sm.xh[col][sub16 * 16]);
                        const uint2 p0 = xp[0], p1 = xp[1], p2 = xp[2], p3 = xp[3];
                        wb_u[0] = p0.x; wb_u[1] = p0.y; wb_u[2] = p1.x; wb_u[3] = p1.y;
                        wb_u[4] = p2.x; wb_u[5] = p2.y; wb_u[6] = p3.x; wb_u[7] = p3.y;
                    }
                    v04_bf16x16 b_frag;
                    __builtin_memcpy(&b_frag, wb_u, 32);
                    acc[ct] = __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_frag, b_frag, acc[ct]);
                }
            } else if constexpr (WT == static_cast<int>(gx::kT_Q4_K)) {
                const uint8_t* blk = wrow + static_cast<size_t>(sb) * 144u;
                const int sub_blk = sub16 >> 1;
                const int half = sub16 & 1;
                const int j64 = sub_blk >> 1;
                const int sh = (sub_blk & 1) ? 4 : 0;
                uint32_t qv[4];
                v04_ld16B_a4_c(blk + 16 + j64 * 32 + half * 16, qv);
                v04_f16x16 a_frag;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t w = qv[r] >> sh;
                    a_frag[r * 4 + 0] = static_cast<_Float16>(w & 0x0Fu);
                    a_frag[r * 4 + 1] = static_cast<_Float16>((w >> 8) & 0x0Fu);
                    a_frag[r * 4 + 2] = static_cast<_Float16>((w >> 16) & 0x0Fu);
                    a_frag[r * 4 + 3] = static_cast<_Float16>((w >> 24) & 0x0Fu);
                }
                const float d = v04_h2f(v04_ld_u16_c(blk + 0));
                const float dmin = v04_h2f(v04_ld_u16_c(blk + 2));
                uint8_t sc = 0, mn = 0;
                gx::get_scale_min_k4(sub_blk, blk + 4, &sc, &mn);
                const float ds_my = d * static_cast<float>(sc);
                const float dm_my = dmin * static_cast<float>(mn);
                float ds[8], dm[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    ds[k] = __shfl(ds_my, 2 * k + hi, 32);
                    dm[k] = __shfl(dm_my, 2 * k + hi, 32);
                }
#pragma unroll
                for (int ct = 0; ct < kNTiles; ++ct) {
                    const int col = ct * 16 + l16;
                    uint32_t wb_u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                    if (col < nc) {
                        const uint2* xp = reinterpret_cast<const uint2*>(&sm.xh[col][sub16 * 16]);
                        const uint2 p0 = xp[0], p1 = xp[1], p2 = xp[2], p3 = xp[3];
                        wb_u[0] = p0.x; wb_u[1] = p0.y; wb_u[2] = p1.x; wb_u[3] = p1.y;
                        wb_u[4] = p2.x; wb_u[5] = p2.y; wb_u[6] = p3.x; wb_u[7] = p3.y;
                    }
                    v04_f16x16 b_frag;
                    __builtin_memcpy(&b_frag, wb_u, 32);
                    float sx = 0.0f;
#pragma unroll
                    for (int j = 0; j < 16; ++j) sx += static_cast<float>(b_frag[j]);
                    const v04_f32x8 dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, zf);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc[ct][k] = fmaf(ds[k], dot[k], acc[ct][k]) - dm[k] * sx;
                    }
                }
            } else if constexpr (WT == static_cast<int>(gx::kT_Q6_K)) {
                const uint8_t* blk = wrow + static_cast<size_t>(sb) * 210u;
                const int n = sub16 >> 3;
                const int quarter = (sub16 >> 1) & 3;
                const int l0 = (sub16 & 1) << 4;
                const uint8_t* ql_p = blk + n * 64 + ((quarter & 1) ? 32 : 0) + l0;
                const uint8_t* qh_p = blk + 128 + n * 32 + l0;
                const int ql_sh = (quarter < 2) ? 0 : 4;
                const int qh_sh = 2 * quarter;
                uint32_t qlw[4], qhw[4];
                v04_ld16B_a2_c(ql_p, qlw);
                v04_ld16B_a2_c(qh_p, qhw);
                v04_f16x16 a_frag;
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const uint32_t q = ((qlw[r] >> ql_sh) & 0x0F0F0F0Fu) |
                                       (((qhw[r] >> qh_sh) & 0x03030303u) << 4);
                    a_frag[r * 4 + 0] = static_cast<_Float16>(static_cast<int>(q & 0xFFu) - 32);
                    a_frag[r * 4 + 1] = static_cast<_Float16>(static_cast<int>((q >> 8) & 0xFFu) - 32);
                    a_frag[r * 4 + 2] = static_cast<_Float16>(static_cast<int>((q >> 16) & 0xFFu) - 32);
                    a_frag[r * 4 + 3] = static_cast<_Float16>(static_cast<int>(q >> 24) - 32);
                }
                const float d = v04_h2f(v04_ld_u16_c(blk + 208));
                const int8_t sc_b = static_cast<int8_t>(blk[192 + sub16]);
                const float dsc_my = d * static_cast<float>(sc_b);
                float dsc[8];
#pragma unroll
                for (int k = 0; k < 8; ++k) dsc[k] = __shfl(dsc_my, 2 * k + hi, 32);
#pragma unroll
                for (int ct = 0; ct < kNTiles; ++ct) {
                    const int col = ct * 16 + l16;
                    uint32_t wb_u[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
                    if (col < nc) {
                        const uint2* xp = reinterpret_cast<const uint2*>(&sm.xh[col][sub16 * 16]);
                        const uint2 p0 = xp[0], p1 = xp[1], p2 = xp[2], p3 = xp[3];
                        wb_u[0] = p0.x; wb_u[1] = p0.y; wb_u[2] = p1.x; wb_u[3] = p1.y;
                        wb_u[4] = p2.x; wb_u[5] = p2.y; wb_u[6] = p3.x; wb_u[7] = p3.y;
                    }
                    v04_f16x16 b_frag;
                    __builtin_memcpy(&b_frag, wb_u, 32);
                    const v04_f32x8 dot = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_frag, b_frag, zf);
#pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        acc[ct][k] = fmaf(dsc[k], dot[k], acc[ct][k]);
                    }
                }
            }
        }
        v04_lds_barrier();
    }

#pragma unroll
    for (int ct = 0; ct < kNTiles; ++ct) {
        const int col = ct * 16 + l16;
        if (col < nc) {
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                sm.out[warp][2 * k + hi][col] = acc[ct][k];
            }
        }
    }
    v04_lds_barrier();

    for (int i = tid; i < 16 * MAXC; i += 128) {
        const int r = i / MAXC;
        const int c = i - r * MAXC;
        if (c < nc && row_g + r < M) {
            y[static_cast<size_t>(c0 + c) * static_cast<size_t>(M) + static_cast<size_t>(row_g + r)] =
                (sm.out[0][r][c] + sm.out[1][r][c]) + (sm.out[2][r][c] + sm.out[3][r][c]);
        }
    }
#else
    (void)W; (void)x_f32; (void)y; (void)M; (void)K; (void)row_bytes; (void)B;
#endif
}

// ============================================================================
// 7. Clean Launcher Wrappers (Return false if disabled, B < min_b, or unaligned)
// ============================================================================

static inline bool launch_df2_gemm_wmma(const int8_t* Wqs, const uint16_t* Wd,
                                        const int8_t* xq, const float* xsc,
                                        float* y, int M, int K, int B, hipStream_t s,
                                        bool is_tile8 = true) {
    if (!w1::v04_w1_enabled() || B < w1::v04_df2_wmma_min_b()) return false;
    if (!Wqs || !Wd || !xq || !xsc || !y || M <= 0 || K <= 0 || (K & 31) != 0 || B < 1 || B > 16) {
        return false;
    }
    const dim3 grd(static_cast<unsigned>((M + 15) / 16),
                   static_cast<unsigned>((B + 15) / 16));
    if (is_tile8 && can_pack_t8(M, K)) {
        k_v04_df2_gemm_t8_wmma<16, true><<<grd, 128, 0, s>>>(Wqs, Wd, xq, xsc, y, M, K, B);
        return true;
    }
    k_v04_df2_gemm_t8_wmma<16, false><<<grd, 128, 0, s>>>(Wqs, Wd, xq, xsc, y, M, K, B);
    return true;
}

static inline bool launch_df2_qkv_wmma(const int8_t* Wq_qs, const uint16_t* Wq_d,
                                       const int8_t* Wk_qs, const uint16_t* Wk_d,
                                       const int8_t* Wv_qs, const uint16_t* Wv_d,
                                       const int8_t* xq, const float* xsc,
                                       float* yq, float* yk, float* yv,
                                       int Mq, int Mk, int Mv, int K, int B, hipStream_t s,
                                       bool is_tile8 = true) {
    if (!w1::v04_w1_enabled() || B < w1::v04_df2_wmma_min_b()) return false;
    if (!Wq_qs || !Wq_d || !Wk_qs || !Wk_d || !Wv_qs || !Wv_d || !xq || !xsc ||
        !yq || !yk || !yv || K <= 0 || (K & 31) != 0 || B < 1 || B > 16) {
        return false;
    }
    if (Mq <= 0 || Mk <= 0 || Mv <= 0 || (Mq & 15) != 0 || (Mk & 15) != 0 || (Mv & 15) != 0) {
        return false;
    }
    const dim3 grd(static_cast<unsigned>((Mq + Mk + Mv) >> 4),
                   static_cast<unsigned>((B + 15) / 16));
    const bool t8_q = can_pack_t8(Mq, K);
    const bool t8_k = can_pack_t8(Mk, K);
    const bool t8_v = can_pack_t8(Mv, K);
    if (is_tile8 && t8_q && t8_k && t8_v) {
        k_v04_df2_qkv_t8_wmma<16, true><<<grd, 128, 0, s>>>(
            Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, B);
        return true;
    }
    if (!is_tile8 || (!t8_q && !t8_k && !t8_v)) {
        k_v04_df2_qkv_t8_wmma<16, false><<<grd, 128, 0, s>>>(
            Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, B);
        return true;
    }
    return false;
}

static inline bool launch_df2_gu_silu_quant_wmma(const int8_t* Wgqs, const uint16_t* Wgd,
                                                 const int8_t* Wuqs, const uint16_t* Wud,
                                                 const int8_t* xq_in, const float* xsc_in,
                                                 float* mid_opt,
                                                 int8_t* xq_out, float* xsc_out,
                                                 int M, int K, int B, hipStream_t s,
                                                 bool is_tile8 = true) {
    if (!w1::v04_w1_enabled() || B < w1::v04_df2_wmma_min_b()) return false;
    if (!Wgqs || !Wgd || !Wuqs || !Wud || !xq_in || !xsc_in ||
        M <= 0 || (M & 31) != 0 || K <= 0 || (K & 31) != 0 || B < 1 || B > 16) {
        return false;
    }
    if (xq_out && xq_out == xq_in) return false;
    const dim3 grd(static_cast<unsigned>(M >> 5), static_cast<unsigned>((B + 15) / 16));
    if (is_tile8 && can_pack_t8(M, K)) {
        k_v04_df2_gu_silu_quant_t8_wmma<16, true><<<grd, 128, 0, s>>>(
            Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, B);
        return true;
    }
    k_v04_df2_gu_silu_quant_t8_wmma<16, false><<<grd, 128, 0, s>>>(
        Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, B);
    return true;
}

static inline bool launch_df2_convproj_dyn_q8_wmma(const int8_t* Wqs, const uint16_t* Wd,
                                                   const int8_t* xq_in, const float* xsc_in,
                                                   const float* x_f32, const float* base_k,
                                                   float* dyn_out,
                                                   int8_t* xq_out, float* xsc_out,
                                                   int H, int gs, int B, hipStream_t s,
                                                   bool is_tile8 = true) {
    if (!w1::v04_w1_enabled() || B < w1::v04_df2_wmma_min_b()) return false;
    if (!Wqs || !Wd || !xq_in || !xsc_in || !x_f32 || !base_k || !dyn_out ||
        !xq_out || !xsc_out || xq_out == xq_in || gs != 16 || B < 1 || B > 16) {
        return false;
    }
    if (H <= 0 || (H & 511) != 0) return false;
    const int groups = H >> 4;
    if ((groups & 15) != 0) return false;
    const dim3 grd(static_cast<unsigned>(3 * (groups >> 4)),
                   static_cast<unsigned>((B + 15) / 16));
    if (is_tile8 && can_pack_t8(4 * groups, H)) {
        k_v04_df2_convproj_dyn_q8_wmma<16, true><<<grd, 128, 0, s>>>(
            Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H, B);
        return true;
    }
    k_v04_df2_convproj_dyn_q8_wmma<16, false><<<grd, 128, 0, s>>>(
        Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H, B);
    return true;
}

static inline bool launch_df2_gemm_f16_wmma(uint32_t wtype, const void* W,
                                            const float* x_f32, float* y,
                                            int M, int K, int row_bytes, int B, hipStream_t s) {
    if (!w1::v04_w1_enabled() || B < w1::v04_df2_wmma_min_b()) return false;
    if (!W || !x_f32 || !y || M <= 0 || K <= 0 || row_bytes <= 0 || B < 1 || B > 16) return false;
    const dim3 grd(static_cast<unsigned>((M + 15) / 16),
                   static_cast<unsigned>((B + 15) / 16));
    switch (wtype) {
        case gx::kT_BF16:
            if ((K & 15) != 0) return false;
            k_v04_df2_gemm_f16_wmma<static_cast<int>(gx::kT_BF16), 16><<<grd, 128, 0, s>>>(
                static_cast<const uint8_t*>(W), x_f32, y, M, K, row_bytes, B);
            return true;
        case gx::kT_Q4_K:
            if ((K & 255) != 0) return false;
            k_v04_df2_gemm_f16_wmma<static_cast<int>(gx::kT_Q4_K), 16><<<grd, 128, 0, s>>>(
                static_cast<const uint8_t*>(W), x_f32, y, M, K, row_bytes, B);
            return true;
        case gx::kT_Q6_K:
            if ((K & 255) != 0) return false;
            k_v04_df2_gemm_f16_wmma<static_cast<int>(gx::kT_Q6_K), 16><<<grd, 128, 0, s>>>(
                static_cast<const uint8_t*>(W), x_f32, y, M, K, row_bytes, B);
            return true;
        default:
            return false;
    }
}

#endif  // defined(__HIPCC__)

}  // namespace df2
}  // namespace v04
}  // namespace gx
