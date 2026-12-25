// plans/decode_w7a_df2_nt.hip — Roadmap v4 Wave 7A.2 (Carnelian DF2_NT Upgrade):
// High-Throughput Non-Temporal (`global_load_b128 glc slc`) + Fused SwiGLU +
// Per-32 FP32-Scale `v_dot4_i32_i8` DFlash-2 & Q8_0 Batched Head Kernels for `gfx1100`.
//
// Design goals (obeying GUARDRAILS.md §1.8, §1.10, §1.13, §1.14, §3.6):
//   1. Pure 0-ULP FP32-activation NT kernels (`*_nt`):
//      - `k_df2_gemm_q4k_nt<B>`        (128 thr/blk = 4 warps, 128-bit NT `u4`, 0-ULP exact to k_df2_gemm_q4k)
//      - `k_df2_gemm_q6k_nt<B>`        (128 thr/blk = 4 warps, aligned(2) NT `u32`, 0-ULP exact to k_df2_gemm_q6k)
//      - `k_df2_gemm_q8soa_nt<B>`      (128 thr/blk = 4 warps, 128-bit NT `u4`, hoisted int8->f32 unpack!)
//      - `k_df2_gemm_bf16_nt<B>`       (128 thr/blk = 4 warps, 128-bit NT `u4`, 0-ULP exact to k_df2_gemm_bf16)
//      - `k_df2_gu_silu_{q4k,q8soa,bf16}_nt<B>` (fused gate+up+silu_f, 1 launch, zero d_gate/d_up traffic)
//      - `k_head_q8_nt_b<TB>`          (128 thr/blk = 4 warps, aligned(2) NT `u32`, hoisted int8->f32)
//   2. High-efficiency Per-32 FP32-Scale `v_dot4_i32_i8` NT kernels (`*_sdot4_nt`, for Q8_0 35B/QFN):
//      - `k_df2_quant_q8f32`           (1 warp per 32-elem block -> int8 codes + EXACT FP32 scale!)
//      - `k_df2_gemm_q8soa_sdot4_nt<B>` (8x v_dot4_i32_i8/block + 128-bit NT `u4`, 4 warps/blk)
//      - `k_df2_gu_silu_q8soa_sdot4_nt<B>` (fused gate+up+silu_f via sdot4 + 128-bit NT `u4`)
//      - `k_head_q8_sdot4_nt_b<TB>`    (510 MB Qwen4-35B Q8_0 lm_head via sdot4 + aligned(2) NT `u32`)
//
// Zero runtime-indexed local register arrays (0 LDS promotion, 0 spills).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "common/quant_all.hpp"
#include "kernels/kacq_s50.cuh"

namespace w7a_df2_nt {

using u32x4_nt = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
using u32_a2   = uint32_t __attribute__((aligned(2), may_alias));
using u16_a2   = uint16_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint4 ld_nt_u4(const void* ptr) {
    const u32x4_nt v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_nt*>(ptr));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint32_t ld_nt_u32_a2(const void* ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32_a2*>(ptr));
}

__device__ __forceinline__ uint16_t ld_nt_u16_a2(const void* ptr) {
    return __builtin_nontemporal_load(reinterpret_cast<const u16_a2*>(ptr));
}

__device__ __forceinline__ int32_t sdot4_i8(uint32_t a, uint32_t b, int32_t c) {
    int32_t r;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

__device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ float silu_exact(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    return v;
}

// ============================================================================
// 1. 0-ULP FP32-Activation Non-Temporal GEMMs (128 threads = 4 warps/block)
// ============================================================================

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gemm_q4k_nt(const uint8_t* __restrict__ W, const float* __restrict__ x,
                  float* __restrict__ y, int M, int K, int row_bytes) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int nsb = K >> 8;
    const int sb_grp = lane >> 4;
    const int sub16 = lane & 15;
    const int sub_blk = sub16 >> 1;
    const int half = sub16 & 1;
    const int j64 = sub_blk >> 1;
    const int is_hi = sub_blk & 1;
    const int sh = is_hi ? 4 : 0;
    const uint8_t* wrow = W + (size_t)row * (size_t)row_bytes;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int sb = sb_grp; sb < nsb; sb += 2) {
        const uint8_t* blk = wrow + (size_t)sb * 144u;
        const float d = h2f(ld_nt_u16_a2(blk + 0));
        const float dmin = h2f(ld_nt_u16_a2(blk + 2));
        uint8_t sc, mn;
        gx::get_scale_min_k4(sub_blk, blk + 4, &sc, &mn);
        const float ds = d * (float)sc;
        const float dm = dmin * (float)mn;

        // 144 B is 16-byte aligned; blk + 16 + j64*32 + half*16 is 16-byte aligned!
        const uint4 qv = ld_nt_u4(blk + 16 + j64 * 32 + half * 16);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const int k0 = (sb << 8) + (sub16 << 4);

        float wv[16];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t w = qw[r] >> sh;
            wv[r * 4 + 0] = (float)(w & 0x0Fu);
            wv[r * 4 + 1] = (float)((w >> 8) & 0x0Fu);
            wv[r * 4 + 2] = (float)((w >> 16) & 0x0Fu);
            wv[r * 4 + 3] = (float)((w >> 24) & 0x0Fu);
        }

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
            const float4 x0 = *(const float4*)(xp + 0);
            const float4 x1 = *(const float4*)(xp + 4);
            const float4 x2 = *(const float4*)(xp + 8);
            const float4 x3 = *(const float4*)(xp + 12);
            float dq = wv[0] * x0.x;
            dq = fmaf(wv[1], x0.y, dq);
            dq = fmaf(wv[2], x0.z, dq);
            dq = fmaf(wv[3], x0.w, dq);
            dq = fmaf(wv[4], x1.x, dq);
            dq = fmaf(wv[5], x1.y, dq);
            dq = fmaf(wv[6], x1.z, dq);
            dq = fmaf(wv[7], x1.w, dq);
            dq = fmaf(wv[8], x2.x, dq);
            dq = fmaf(wv[9], x2.y, dq);
            dq = fmaf(wv[10], x2.z, dq);
            dq = fmaf(wv[11], x2.w, dq);
            dq = fmaf(wv[12], x3.x, dq);
            dq = fmaf(wv[13], x3.y, dq);
            dq = fmaf(wv[14], x3.z, dq);
            dq = fmaf(wv[15], x3.w, dq);
            const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) +
                             ((x1.x + x1.y) + (x1.z + x1.w)) +
                             ((x2.x + x2.y) + (x2.z + x2.w)) +
                             ((x3.x + x3.y) + (x3.z + x3.w));
            acc[t] = fmaf(ds, dq, acc[t]) - dm * sx;
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gemm_q6k_nt(const uint8_t* __restrict__ W, const float* __restrict__ x,
                  float* __restrict__ y, int M, int K, int row_bytes) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int nsb = K >> 8;
    const int sb_grp = lane >> 4;
    const int sub16 = lane & 15;
    const int n = sub16 >> 3;
    const int quarter = (sub16 >> 1) & 3;
    const int l0 = (sub16 & 1) << 4;
    const uint8_t* wrow = W + (size_t)row * (size_t)row_bytes;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int sb = sb_grp; sb < nsb; sb += 2) {
        const uint8_t* blk = wrow + (size_t)sb * 210u;
        const float d = h2f(ld_nt_u16_a2(blk + 208));
        const int8_t* sc = (const int8_t*)(blk + 192);
        const float dsc = d * (float)sc[sub16];

        const uint8_t* ql_p = blk + n * 64 + ((quarter & 1) ? 32 : 0) + l0;
        const uint8_t* qh_p = blk + 128 + n * 32 + l0;
        const int ql_sh = (quarter < 2) ? 0 : 4;
        const int qh_sh = 2 * quarter;
        const int k0 = (sb << 8) + (sub16 << 4);

        float wv[16];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t qlw = ld_nt_u32_a2(ql_p + r * 4);
            const uint32_t qhw = ld_nt_u32_a2(qh_p + r * 4);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int q5 = (int)((qlw >> (8 * u + ql_sh)) & 0x0Fu);
                const int hi = (int)((qhw >> (8 * u + qh_sh)) & 0x03u);
                wv[r * 4 + u] = (float)((q5 | (hi << 4)) - 32);
            }
        }

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
            const float4 x0 = *(const float4*)(xp + 0);
            const float4 x1 = *(const float4*)(xp + 4);
            const float4 x2 = *(const float4*)(xp + 8);
            const float4 x3 = *(const float4*)(xp + 12);
            float dq = wv[0] * x0.x;
            dq = fmaf(wv[1], x0.y, dq);
            dq = fmaf(wv[2], x0.z, dq);
            dq = fmaf(wv[3], x0.w, dq);
            dq = fmaf(wv[4], x1.x, dq);
            dq = fmaf(wv[5], x1.y, dq);
            dq = fmaf(wv[6], x1.z, dq);
            dq = fmaf(wv[7], x1.w, dq);
            dq = fmaf(wv[8], x2.x, dq);
            dq = fmaf(wv[9], x2.y, dq);
            dq = fmaf(wv[10], x2.z, dq);
            dq = fmaf(wv[11], x2.w, dq);
            dq = fmaf(wv[12], x3.x, dq);
            dq = fmaf(wv[13], x3.y, dq);
            dq = fmaf(wv[14], x3.z, dq);
            dq = fmaf(wv[15], x3.w, dq);
            acc[t] = fmaf(dsc, dq, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

// Q8_0 SoA FP32-act NT: 128-bit NT weight loads + HOISTED int8->f32 unpack (8x fewer VALU ops at B=8!)
// 0-ULP bit-exact to k_df2_gemm_q8soa<B>.
template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gemm_q8soa_nt(const int8_t* __restrict__ Wqs, const uint16_t* __restrict__ Wd,
                    const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int nb = K >> 5;
    const int8_t* wrow = Wqs + (size_t)row * (size_t)K;
    const uint16_t* drow = Wd + (size_t)row * (size_t)nb;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const float wd = h2f(ld_nt_u16_a2(drow + b));
        const uint4 w0 = ld_nt_u4(wrow + (b << 5));
        const uint4 w1 = ld_nt_u4(wrow + (b << 5) + 16);
        const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        float wf[32];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t w = ww[u];
            wf[u * 4 + 0] = (float)(int8_t)(w & 0xFFu);
            wf[u * 4 + 1] = (float)(int8_t)((w >> 8) & 0xFFu);
            wf[u * 4 + 2] = (float)(int8_t)((w >> 16) & 0xFFu);
            wf[u * 4 + 3] = (float)(int8_t)((w >> 24) & 0xFFu);
        }
        const int k0 = b << 5;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
            float dq = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float4 xv = *(const float4*)(xp + (u << 2));
                dq = fmaf(wf[u * 4 + 0], xv.x, dq);
                dq = fmaf(wf[u * 4 + 1], xv.y, dq);
                dq = fmaf(wf[u * 4 + 2], xv.z, dq);
                dq = fmaf(wf[u * 4 + 3], xv.w, dq);
            }
            acc[t] = fmaf(wd, dq, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gemm_bf16_nt(const uint16_t* __restrict__ W, const float* __restrict__ x,
                   float* __restrict__ y, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int n8 = K >> 3;
    const uint16_t* wrow = W + (size_t)row * (size_t)K;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int k8 = lane; k8 < n8; k8 += 32) {
        const uint4 w = ld_nt_u4(wrow + (k8 << 3));
        const float w0 = __uint_as_float((w.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((w.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        const float w4 = __uint_as_float((w.z & 0xFFFFu) << 16);
        const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
        const float w6 = __uint_as_float((w.w & 0xFFFFu) << 16);
        const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)(k8 << 3);
            const float4 xa = *(const float4*)(xp);
            const float4 xb = *(const float4*)(xp + 4);
            float st = acc[t];
            st = fmaf(w0, xa.x, st);
            st = fmaf(w1, xa.y, st);
            st = fmaf(w2, xa.z, st);
            st = fmaf(w3, xa.w, st);
            st = fmaf(w4, xb.x, st);
            st = fmaf(w5, xb.y, st);
            st = fmaf(w6, xb.z, st);
            st = fmaf(w7, xb.w, st);
            acc[t] = st;
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

// ============================================================================
// 2. Fused Gate + Up + SiLU Non-Temporal Kernels (0-ULP FP32-Act)
//    Replaces 3 launches (gate_proj + up_proj + silu_mul) & eliminates d_gate/d_up I/O
// ============================================================================

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gu_silu_q4k_nt(const uint8_t* __restrict__ Wg, const uint8_t* __restrict__ Wu,
                     const float* __restrict__ x, float* __restrict__ mid,
                     int M, int K, int row_bytes) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int nsb = K >> 8;
    const int sb_grp = lane >> 4;
    const int sub16 = lane & 15;
    const int sub_blk = sub16 >> 1;
    const int half = sub16 & 1;
    const int j64 = sub_blk >> 1;
    const int sh = (sub_blk & 1) ? 4 : 0;
    const uint8_t* wgr = Wg + (size_t)row * (size_t)row_bytes;
    const uint8_t* wur = Wu + (size_t)row * (size_t)row_bytes;

    float ag[B], au[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int sb = sb_grp; sb < nsb; sb += 2) {
        const int k0 = (sb << 8) + (sub16 << 4);
        // Gate block
        {
            const uint8_t* blk = wgr + (size_t)sb * 144u;
            const float d = h2f(ld_nt_u16_a2(blk + 0));
            const float dmin = h2f(ld_nt_u16_a2(blk + 2));
            uint8_t sc, mn;
            gx::get_scale_min_k4(sub_blk, blk + 4, &sc, &mn);
            const float ds = d * (float)sc;
            const float dm = dmin * (float)mn;
            const uint4 qv = ld_nt_u4(blk + 16 + j64 * 32 + half * 16);
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            float wv[16];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t w = qw[r] >> sh;
                wv[r * 4 + 0] = (float)(w & 0x0Fu);
                wv[r * 4 + 1] = (float)((w >> 8) & 0x0Fu);
                wv[r * 4 + 2] = (float)((w >> 16) & 0x0Fu);
                wv[r * 4 + 3] = (float)((w >> 24) & 0x0Fu);
            }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
                const float4 x0 = *(const float4*)(xp + 0);
                const float4 x1 = *(const float4*)(xp + 4);
                const float4 x2 = *(const float4*)(xp + 8);
                const float4 x3 = *(const float4*)(xp + 12);
                float dq = wv[0] * x0.x;
                dq = fmaf(wv[1], x0.y, dq); dq = fmaf(wv[2], x0.z, dq); dq = fmaf(wv[3], x0.w, dq);
                dq = fmaf(wv[4], x1.x, dq); dq = fmaf(wv[5], x1.y, dq); dq = fmaf(wv[6], x1.z, dq); dq = fmaf(wv[7], x1.w, dq);
                dq = fmaf(wv[8], x2.x, dq); dq = fmaf(wv[9], x2.y, dq); dq = fmaf(wv[10], x2.z, dq); dq = fmaf(wv[11], x2.w, dq);
                dq = fmaf(wv[12], x3.x, dq); dq = fmaf(wv[13], x3.y, dq); dq = fmaf(wv[14], x3.z, dq); dq = fmaf(wv[15], x3.w, dq);
                const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w)) +
                                 ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
                ag[t] = fmaf(ds, dq, ag[t]) - dm * sx;
            }
        }
        // Up block (x stays L1D-hot!)
        {
            const uint8_t* blk = wur + (size_t)sb * 144u;
            const float d = h2f(ld_nt_u16_a2(blk + 0));
            const float dmin = h2f(ld_nt_u16_a2(blk + 2));
            uint8_t sc, mn;
            gx::get_scale_min_k4(sub_blk, blk + 4, &sc, &mn);
            const float ds = d * (float)sc;
            const float dm = dmin * (float)mn;
            const uint4 qv = ld_nt_u4(blk + 16 + j64 * 32 + half * 16);
            const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
            float wv[16];
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                const uint32_t w = qw[r] >> sh;
                wv[r * 4 + 0] = (float)(w & 0x0Fu);
                wv[r * 4 + 1] = (float)((w >> 8) & 0x0Fu);
                wv[r * 4 + 2] = (float)((w >> 16) & 0x0Fu);
                wv[r * 4 + 3] = (float)((w >> 24) & 0x0Fu);
            }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
                const float4 x0 = *(const float4*)(xp + 0);
                const float4 x1 = *(const float4*)(xp + 4);
                const float4 x2 = *(const float4*)(xp + 8);
                const float4 x3 = *(const float4*)(xp + 12);
                float dq = wv[0] * x0.x;
                dq = fmaf(wv[1], x0.y, dq); dq = fmaf(wv[2], x0.z, dq); dq = fmaf(wv[3], x0.w, dq);
                dq = fmaf(wv[4], x1.x, dq); dq = fmaf(wv[5], x1.y, dq); dq = fmaf(wv[6], x1.z, dq); dq = fmaf(wv[7], x1.w, dq);
                dq = fmaf(wv[8], x2.x, dq); dq = fmaf(wv[9], x2.y, dq); dq = fmaf(wv[10], x2.z, dq); dq = fmaf(wv[11], x2.w, dq);
                dq = fmaf(wv[12], x3.x, dq); dq = fmaf(wv[13], x3.y, dq); dq = fmaf(wv[14], x3.z, dq); dq = fmaf(wv[15], x3.w, dq);
                const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) + ((x1.x + x1.y) + (x1.z + x1.w)) +
                                 ((x2.x + x2.y) + (x2.z + x2.w)) + ((x3.x + x3.y) + (x3.z + x3.w));
                au[t] = fmaf(ds, dq, au[t]) - dm * sx;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float vg = warp_sum(ag[t]);
        const float vu = warp_sum(au[t]);
        if (lane == 0) mid[(size_t)t * (size_t)M + (size_t)row] = silu_exact(vg) * vu;
    }
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gu_silu_q8soa_nt(const int8_t* __restrict__ Wgqs, const uint16_t* __restrict__ Wgd,
                       const int8_t* __restrict__ Wuqs, const uint16_t* __restrict__ Wud,
                       const float* __restrict__ x, float* __restrict__ mid, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int nb = K >> 5;
    const int8_t* wgr = Wgqs + (size_t)row * (size_t)K;
    const uint16_t* dgr = Wgd + (size_t)row * (size_t)nb;
    const int8_t* wur = Wuqs + (size_t)row * (size_t)K;
    const uint16_t* dur = Wud + (size_t)row * (size_t)nb;

    float ag[B], au[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int b = lane; b < nb; b += 32) {
        const int k0 = b << 5;
        // Gate
        {
            const float wd = h2f(ld_nt_u16_a2(dgr + b));
            const uint4 w0 = ld_nt_u4(wgr + k0);
            const uint4 w1 = ld_nt_u4(wgr + k0 + 16);
            const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float wf[32];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t w = ww[u];
                wf[u * 4 + 0] = (float)(int8_t)(w & 0xFFu);
                wf[u * 4 + 1] = (float)(int8_t)((w >> 8) & 0xFFu);
                wf[u * 4 + 2] = (float)(int8_t)((w >> 16) & 0xFFu);
                wf[u * 4 + 3] = (float)(int8_t)((w >> 24) & 0xFFu);
            }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
                float dq = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 xv = *(const float4*)(xp + (u << 2));
                    dq = fmaf(wf[u * 4 + 0], xv.x, dq);
                    dq = fmaf(wf[u * 4 + 1], xv.y, dq);
                    dq = fmaf(wf[u * 4 + 2], xv.z, dq);
                    dq = fmaf(wf[u * 4 + 3], xv.w, dq);
                }
                ag[t] = fmaf(wd, dq, ag[t]);
            }
        }
        // Up
        {
            const float wd = h2f(ld_nt_u16_a2(dur + b));
            const uint4 w0 = ld_nt_u4(wur + k0);
            const uint4 w1 = ld_nt_u4(wur + k0 + 16);
            const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
            float wf[32];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t w = ww[u];
                wf[u * 4 + 0] = (float)(int8_t)(w & 0xFFu);
                wf[u * 4 + 1] = (float)(int8_t)((w >> 8) & 0xFFu);
                wf[u * 4 + 2] = (float)(int8_t)((w >> 16) & 0xFFu);
                wf[u * 4 + 3] = (float)(int8_t)((w >> 24) & 0xFFu);
            }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
                float dq = 0.0f;
#pragma unroll
                for (int u = 0; u < 8; ++u) {
                    const float4 xv = *(const float4*)(xp + (u << 2));
                    dq = fmaf(wf[u * 4 + 0], xv.x, dq);
                    dq = fmaf(wf[u * 4 + 1], xv.y, dq);
                    dq = fmaf(wf[u * 4 + 2], xv.z, dq);
                    dq = fmaf(wf[u * 4 + 3], xv.w, dq);
                }
                au[t] = fmaf(wd, dq, au[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float vg = warp_sum(ag[t]);
        const float vu = warp_sum(au[t]);
        if (lane == 0) mid[(size_t)t * (size_t)M + (size_t)row] = silu_exact(vg) * vu;
    }
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gu_silu_bf16_nt(const uint16_t* __restrict__ Wg, const uint16_t* __restrict__ Wu,
                      const float* __restrict__ x, float* __restrict__ mid, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int n8 = K >> 3;
    const uint16_t* wgr = Wg + (size_t)row * (size_t)K;
    const uint16_t* wur = Wu + (size_t)row * (size_t)K;

    float ag[B], au[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int k8 = lane; k8 < n8; k8 += 32) {
        const uint4 wg = ld_nt_u4(wgr + (k8 << 3));
        const uint4 wu = ld_nt_u4(wur + (k8 << 3));
        const float g0 = __uint_as_float((wg.x & 0xFFFFu) << 16), g1 = __uint_as_float(wg.x & 0xFFFF0000u);
        const float g2 = __uint_as_float((wg.y & 0xFFFFu) << 16), g3 = __uint_as_float(wg.y & 0xFFFF0000u);
        const float g4 = __uint_as_float((wg.z & 0xFFFFu) << 16), g5 = __uint_as_float(wg.z & 0xFFFF0000u);
        const float g6 = __uint_as_float((wg.w & 0xFFFFu) << 16), g7 = __uint_as_float(wg.w & 0xFFFF0000u);
        const float u0 = __uint_as_float((wu.x & 0xFFFFu) << 16), u1 = __uint_as_float(wu.x & 0xFFFF0000u);
        const float u2 = __uint_as_float((wu.y & 0xFFFFu) << 16), u3 = __uint_as_float(wu.y & 0xFFFF0000u);
        const float u4 = __uint_as_float((wu.z & 0xFFFFu) << 16), u5 = __uint_as_float(wu.z & 0xFFFF0000u);
        const float u6 = __uint_as_float((wu.w & 0xFFFFu) << 16), u7 = __uint_as_float(wu.w & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)(k8 << 3);
            const float4 xa = *(const float4*)(xp);
            const float4 xb = *(const float4*)(xp + 4);
            float sg = ag[t], su = au[t];
            sg = fmaf(g0, xa.x, sg); su = fmaf(u0, xa.x, su);
            sg = fmaf(g1, xa.y, sg); su = fmaf(u1, xa.y, su);
            sg = fmaf(g2, xa.z, sg); su = fmaf(u2, xa.z, su);
            sg = fmaf(g3, xa.w, sg); su = fmaf(u3, xa.w, su);
            sg = fmaf(g4, xb.x, sg); su = fmaf(u4, xb.x, su);
            sg = fmaf(g5, xb.y, sg); su = fmaf(u5, xb.y, su);
            sg = fmaf(g6, xb.z, sg); su = fmaf(u6, xb.z, su);
            sg = fmaf(g7, xb.w, sg); su = fmaf(u7, xb.w, su);
            ag[t] = sg; au[t] = su;
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float vg = warp_sum(ag[t]);
        const float vu = warp_sum(au[t]);
        if (lane == 0) mid[(size_t)t * (size_t)M + (size_t)row] = silu_exact(vg) * vu;
    }
}

// ============================================================================
// 3. Per-32 FP32-Scale `v_dot4_i32_i8` Non-Temporal Q8_0 Kernels (Carnelian DF2_NT)
//    Quantizes activations to INT8 with EXACT FP32 per-32 scale (zero FP16 scale loss)
//    -> 8x v_dot4_i32_i8 per 32-weight block, 4x smaller activation footprint.
// ============================================================================

// Grid: ((B * (K/32) + 7) / 8), Block: 256 (8 warps, 1 warp per 32-elem block)
__global__ void __launch_bounds__(256, 4)
k_df2_quant_q8f32(const float* __restrict__ x, int8_t* __restrict__ xq,
                  float* __restrict__ xsc, int B, int K) {
    GX_KACQ();
    const int nb = K >> 5;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int gblk = (int)blockIdx.x * 8 + wid;
    if (gblk >= B * nb) return;

    const float v = x[(size_t)gblk * 32u + (size_t)lane];
    float am = fabsf(v);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) am = fmaxf(am, __shfl_xor(am, off));
    const float sc = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int qi = __float2int_rn(v * inv);
    const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
    xq[(size_t)gblk * 32u + (size_t)lane] = (int8_t)qc;
    if (lane == 0) xsc[gblk] = sc;
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gemm_q8soa_sdot4_nt(const int8_t* __restrict__ Wqs, const uint16_t* __restrict__ Wd,
                          const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                          float* __restrict__ y, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int nb = K >> 5;
    const int8_t* wrow = Wqs + (size_t)row * (size_t)K;
    const uint16_t* drow = Wd + (size_t)row * (size_t)nb;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const float wd = h2f(ld_nt_u16_a2(drow + b));
        const uint4 w0 = ld_nt_u4(wrow + (b << 5));
        const uint4 w1 = ld_nt_u4(wrow + (b << 5) + 16);
        const int k0 = b << 5;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const int8_t* xp = xq + (size_t)t * (size_t)K + (size_t)k0;
            const uint4 x0 = *(const uint4*)(xp);
            const uint4 x1 = *(const uint4*)(xp + 16);
            int32_t s = 0;
            s = sdot4_i8(w0.x, x0.x, s);
            s = sdot4_i8(w0.y, x0.y, s);
            s = sdot4_i8(w0.z, x0.z, s);
            s = sdot4_i8(w0.w, x0.w, s);
            s = sdot4_i8(w1.x, x1.x, s);
            s = sdot4_i8(w1.y, x1.y, s);
            s = sdot4_i8(w1.z, x1.z, s);
            s = sdot4_i8(w1.w, x1.w, s);
            acc[t] = fmaf(wd * xsc[(size_t)t * (size_t)nb + (size_t)b], (float)s, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gu_silu_q8soa_sdot4_nt(const int8_t* __restrict__ Wgqs, const uint16_t* __restrict__ Wgd,
                             const int8_t* __restrict__ Wuqs, const uint16_t* __restrict__ Wud,
                             const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                             float* __restrict__ mid, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;

    const int nb = K >> 5;
    const int8_t* wgr = Wgqs + (size_t)row * (size_t)K;
    const uint16_t* dgr = Wgd + (size_t)row * (size_t)nb;
    const int8_t* wur = Wuqs + (size_t)row * (size_t)K;
    const uint16_t* dur = Wud + (size_t)row * (size_t)nb;

    float ag[B], au[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

    for (int b = lane; b < nb; b += 32) {
        const int k0 = b << 5;
        const float wgd = h2f(ld_nt_u16_a2(dgr + b));
        const uint4 g0 = ld_nt_u4(wgr + k0);
        const uint4 g1 = ld_nt_u4(wgr + k0 + 16);
        const float wud = h2f(ld_nt_u16_a2(dur + b));
        const uint4 u0 = ld_nt_u4(wur + k0);
        const uint4 u1 = ld_nt_u4(wur + k0 + 16);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const int8_t* xp = xq + (size_t)t * (size_t)K + (size_t)k0;
            const uint4 x0 = *(const uint4*)(xp);
            const uint4 x1 = *(const uint4*)(xp + 16);
            const float xs = xsc[(size_t)t * (size_t)nb + (size_t)b];
            int32_t sg = 0, su = 0;
            sg = sdot4_i8(g0.x, x0.x, sg); su = sdot4_i8(u0.x, x0.x, su);
            sg = sdot4_i8(g0.y, x0.y, sg); su = sdot4_i8(u0.y, x0.y, su);
            sg = sdot4_i8(g0.z, x0.z, sg); su = sdot4_i8(u0.z, x0.z, su);
            sg = sdot4_i8(g0.w, x0.w, sg); su = sdot4_i8(u0.w, x0.w, su);
            sg = sdot4_i8(g1.x, x1.x, sg); su = sdot4_i8(u1.x, x1.x, su);
            sg = sdot4_i8(g1.y, x1.y, sg); su = sdot4_i8(u1.y, x1.y, su);
            sg = sdot4_i8(g1.z, x1.z, sg); su = sdot4_i8(u1.z, x1.z, su);
            sg = sdot4_i8(g1.w, x1.w, sg); su = sdot4_i8(u1.w, x1.w, su);
            ag[t] = fmaf(wgd * xs, (float)sg, ag[t]);
            au[t] = fmaf(wud * xs, (float)su, au[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float vg = warp_sum(ag[t]);
        const float vu = warp_sum(au[t]);
        if (lane == 0) mid[(size_t)t * (size_t)M + (size_t)row] = silu_exact(vg) * vu;
    }
}

// ============================================================================
// 4. Batched Raw Q8_0 lm_head (2-byte aligned 34 B/block — Qwen4-35B 510 MB head!)
// ============================================================================

// 0-ULP FP32-act NT with hoisted int8->f32 unpack
template <int TB>
__global__ void __launch_bounds__(128, 4)
k_head_q8_nt_b(const uint8_t* __restrict__ W, const float* __restrict__ mixed_t,
               const int32_t* __restrict__ local_ids,
               float* __restrict__ logits_t, int64_t M_out, int64_t K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int64_t sidx = (int64_t)blockIdx.x * 4 + wid;
    if (sidx >= M_out) return;
    const int64_t row = local_ids ? (int64_t)local_ids[sidx] : sidx;
    const int64_t nb = K >> 5;
    const uint8_t* wrow = W + row * (nb * 34);

    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

    for (int64_t b = lane; b < nb; b += 32) {
        const uint8_t* blk = wrow + b * 34;
        const float wd = h2f(ld_nt_u16_a2(blk));
        float wf[32];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const uint32_t w = ld_nt_u32_a2(blk + 2 + u * 4);
            wf[u * 4 + 0] = (float)(int8_t)(w & 0xFFu);
            wf[u * 4 + 1] = (float)(int8_t)((w >> 8) & 0xFFu);
            wf[u * 4 + 2] = (float)(int8_t)((w >> 16) & 0xFFu);
            wf[u * 4 + 3] = (float)(int8_t)((w >> 24) & 0xFFu);
        }
        const int64_t k0 = b << 5;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const float* xp = mixed_t + (int64_t)t * K + k0;
            float dq = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const float4 xv = *(const float4*)(xp + (u << 2));
                dq = fmaf(wf[u * 4 + 0], xv.x, dq);
                dq = fmaf(wf[u * 4 + 1], xv.y, dq);
                dq = fmaf(wf[u * 4 + 2], xv.z, dq);
                dq = fmaf(wf[u * 4 + 3], xv.w, dq);
            }
            acc[t] = fmaf(wd, dq, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) logits_t[(int64_t)t * M_out + sidx] = v;
    }
}

// Per-32 FP32-scale sdot4 NT for 510 MB Q8_0 lm_head (zero extra weight RAM!)
template <int TB>
__global__ void __launch_bounds__(128, 4)
k_head_q8_sdot4_nt_b(const uint8_t* __restrict__ W,
                     const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                     const int32_t* __restrict__ local_ids,
                     float* __restrict__ logits_t, int64_t M_out, int64_t K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int64_t sidx = (int64_t)blockIdx.x * 4 + wid;
    if (sidx >= M_out) return;
    const int64_t row = local_ids ? (int64_t)local_ids[sidx] : sidx;
    const int64_t nb = K >> 5;
    const uint8_t* wrow = W + row * (nb * 34);

    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

    for (int64_t b = lane; b < nb; b += 32) {
        const uint8_t* blk = wrow + b * 34;
        const float wd = h2f(ld_nt_u16_a2(blk));
        uint32_t ww[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) ww[u] = ld_nt_u32_a2(blk + 2 + u * 4);
        const int64_t k0 = b << 5;
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int8_t* xp = xq + (int64_t)t * K + k0;
            const uint4 x0 = *(const uint4*)(xp);
            const uint4 x1 = *(const uint4*)(xp + 16);
            int32_t s = 0;
            s = sdot4_i8(ww[0], x0.x, s);
            s = sdot4_i8(ww[1], x0.y, s);
            s = sdot4_i8(ww[2], x0.z, s);
            s = sdot4_i8(ww[3], x0.w, s);
            s = sdot4_i8(ww[4], x1.x, s);
            s = sdot4_i8(ww[5], x1.y, s);
            s = sdot4_i8(ww[6], x1.z, s);
            s = sdot4_i8(ww[7], x1.w, s);
            acc[t] = fmaf(wd * xsc[(int64_t)t * nb + b], (float)s, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float v = warp_sum(acc[t]);
        if (lane == 0) logits_t[(int64_t)t * M_out + sidx] = v;
    }
}

// Runtime toggles (default ON = 1; set to 0 for A/B bisect against Wave 6C.2 legacy kernels).
static inline bool df2_nt_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_DF2_NT");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

static inline bool df2_head_sdot4_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_DF2_HEAD_SDOT4");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

}  // namespace w7a_df2_nt
