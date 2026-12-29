// src/kernels/gemv_i8soa_sdot4.hip -- §44.11 universal WEIGHT-LOSSLESS int8-SoA GEMV.
// Every dense GGUF type decodes to an EXACT int8 code q_i times a per-sub-block (d, m) pair:
// (the table below IS the whole decode rule; no per-type kernel is needed anywhere)
//     IQ4_XS  w = (d*(sc-32)) * kvalues_iq4nl[idx]          (code in [-127,113], m = 0)
//     Q4_K    w = (d*sc) * q - (dmin*m)                     (code in [0,15])
//     Q5_K    w = (d*sc) * q - (dmin*m)                     (code in [0,31])
//     Q3_K    w = (d_all*(sc-32)) * q                       (code in [-4,3], 16-wide sub-block)
//     Q6_K    w = (d*sc) * q                                (code in [-32,31], 16-wide sub-block)
//     Q4_0    w = d * (q-8)                                 Q5_0  w = d * q5
//     Q8_0    w = d * q8                                    Q2_0  w = d * (q-1)
//     IQ4_NL  w = d * kvalues_iq4nl[idx]                    Q4_1  w = d*q + m
// so ONE layout -- 16 contiguous int8 codes (one uint4) + one float2(d,m) per 16/32 weights --
// stores ANY of them with ZERO weight-quantisation error.
//
// Compute: quantise x[K] once into Q8_1 blocks ({d, sy0, sy1, int8 qs[32]}, 48 B / 32 values,
// sy0/sy1 = the INTEGER sums of the quantised codes q[0..15] / q[16..31] == GGML bsums), then the dot of 16 weights is
//     acc  = sdot4(w.w, qs.w) x4                 (16 int8 MACs, hardware v_dot4_i32_i8)
//     sum += dm.x * (d_x * (float)acc) - dm.y * (d_x * sy)      [sy = bsums of the codes]
// i.e. 4 dot instructions + 3 flops per 16 weights, no nibble unpacking, no lookup table and no
// per-element fma -- the FP32 path it replaces (gx::gemv_quant / gxf::gemv_fast) spent ~40
// instructions per element and measured 120 GB/s on the GDN qkv projection.
#pragma once

#include <hip/hip_runtime.h>
#include "kernels/kacq_s50.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/quant_all.hpp"

namespace gx {
static inline int s1_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_S1_MASK");
        return e ? std::atoi(e) : 13;   // 44.31: bit 2 (coop q8_1) opt-in only
    }();
    return v;
}
}  // namespace gx

namespace gxi {

// ------------------------------------------------------------------ Q8_1 activation block
// 48 B / 32 values, 16-byte aligned so int8_t qs[32] can be read as two uint4.
// NOT the ggml BlockQ8_1 (36 B): the two extra floats are the exact 16-value partial sums that
// let a 16-wide weight sub-block (Q3_K / Q6_K) apply its own (d, m) without a second pass.
struct __align__(16) BlockQ8_1 {
    float d;      // x[0..31] ~= d * qs[]
    float sy0;    // sum of the quantised codes q[0..15]  (GGML bsums)
    float sy1;    // sum of the quantised codes q[16..31] (GGML bsums)
    float pad_;
    int8_t qs[32];
};
static_assert(sizeof(BlockQ8_1) == 48, "BlockQ8_1 must be 48 B");

__device__ __forceinline__ float ibq_amax(const float* xb) {
    float a = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        const float t = fabsf(xb[i]);
        if (t > a) a = t;
    }
    return a;
}

// Quantise one 32-value block of x.  sy0/sy1 are the sums of the ORIGINAL values (that is what
// the `- m * sum(x)` term needs; summing the dequantised values would add the quantisation error).
__device__ __forceinline__ void ibq_make(const float* xb, BlockQ8_1* o) {
    const float amax = ibq_amax(xb);
    const float d = amax / 127.0f;
    const float inv = (d != 0.0f) ? 1.0f / d : 0.0f;
    float s0 = 0.0f, s1 = 0.0f;
    for (int i = 0; i < 16; ++i) {
        const float x = xb[i];
        int q = (int)rintf(x * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        o->qs[i] = (int8_t)q;
        s0 += (float)q;
    }
    for (int i = 16; i < 32; ++i) {
        const float x = xb[i];
        int q = (int)rintf(x * inv);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        o->qs[i] = (int8_t)q;
        s1 += (float)q;
    }
    o->d = d;
    o->sy0 = s0;
    o->sy1 = s1;
    o->pad_ = 0.0f;
}

// §44.31 Bit 1: 1-warp (32-lane) cooperative Q8_1 block quantiser.
// 0-ULP bit-identical to ibq_make: 100% coalesced 128-byte loads, butterfly warp amax,
// exact integer half-warp bsums (q in [-127, 127], sum of 16 integers <= 2032 is exact in f32).
__device__ __forceinline__ void ibq_make_warp(const float* __restrict__ xb,
                                              BlockQ8_1* __restrict__ o, int lane) {
    const float x = xb[lane];
    float amax = fabsf(x);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float d = amax / 127.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int q = (int)rintf(x * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    o->qs[lane] = (int8_t)q;
    int qs = q;
    qs += __shfl_down(qs, 8);
    qs += __shfl_down(qs, 4);
    qs += __shfl_down(qs, 2);
    qs += __shfl_down(qs, 1);
    if (lane == 0) {
        o->d = d;
        o->sy0 = (float)qs;
        o->pad_ = 0.0f;
    }
    if (lane == 16) {
        o->sy1 = (float)qs;
    }
}

__device__ __forceinline__ void ibq_make_block(const float* __restrict__ x,
                                               BlockQ8_1* __restrict__ bq, int64_t nb,
                                               int coop = 1) {
    if (coop) {
        const int lane = (int)(threadIdx.x & 31u);
        const int wid = (int)(threadIdx.x >> 5);
        const int nwarps = (int)(blockDim.x >> 5);
        for (int64_t b = wid; b < nb; b += nwarps)
            ibq_make_warp(x + (b << 5), bq + b, lane);
    } else {
        for (int64_t b = (int64_t)threadIdx.x; b < nb; b += (int64_t)blockDim.x)
            ibq_make(x + (b << 5), bq + b);
    }
}

// x[K] -> ceil(K/32) Q8_1 blocks (global memory).
__global__ void k_quant_q8_1(const float* __restrict__ x, BlockQ8_1* __restrict__ o, int nb) {
    GX_KACQ();
    const int b = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (b >= nb) return;
    ibq_make(x + 32 * b, o + b);
}

// Hardware integer dot: v_dot4_i32_i8 (gfx1100 dot1-insts). Inline asm keeps the feature local
// to this TU instead of requiring a whole-TU -mattr flag for the builtin.
__device__ __forceinline__ int sdot4(int a, int b, int c) {
    int r;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

__device__ __forceinline__ float warp_red(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down(v, o);
    return v;
}

// ---------------------------------------------------------------- weight layout / geometry
// codes: int8 [M][K]            (row-major; 16-value groups == one uint4)
// dm:    float2 [M][K/16]       (dm16)  or  float2 [M][K/32]
// The codes block is padded to a 256 B multiple so `dm` stays 16-byte aligned.
inline size_t i8soa_codes_bytes(int64_t M, int64_t K) {
    const size_t raw = (size_t)(M * K);
    return (raw + 255u) & ~(size_t)255u;
}
// The dm group size: Q3_K/Q6_K have a 16-value sub-scale.  bf16 (HC) deliberately stays at 32
// so its codes are identical to the shipped Q8_0 SoA convention (per-16 costs 20% more bytes).
inline int i8soa_dm16(uint32_t type) {
    return (type == gx::kT_Q3_K || type == gx::kT_Q6_K) ? 1 : 0;
}
inline size_t i8soa_dm_count(int64_t M, int64_t K, int dm16) {
    return (size_t)M * (size_t)(dm16 ? (K / 16) : (K / 32));
}
inline size_t i8soa_bytes(int64_t M, int64_t K, int dm16) {
    return i8soa_codes_bytes(M, K) + 8u * i8soa_dm_count(M, K, dm16);
}

// ------------------------------------------------------------------ the GEMV
// One warp per row (ROWS=1) or two rows per warp, 16 lanes each (ROWS=2).  x is quantised into
// LDS once per block, so a row re-reads only 1.25 B/weight from DRAM.
template <int DM16, int ROWS, int WPB>
__global__ void k_gemv_i8soa_sdot4(const int8_t* __restrict__ Wq, const float2* __restrict__ Wdm,
                                   const float* __restrict__ x, float* __restrict__ y, int64_t M,
                                   int64_t K, int accum, int coop = 1) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    BlockQ8_1* bq = (BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    ibq_make_block(x, bq, nb, coop);
    __syncthreads();

    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int sub = (ROWS == 2) ? (lane >> 4) : 0;         // which row of this warp
    const int nl = (ROWS == 2) ? 16 : 32;                  // lanes per row
    const int hlane = (ROWS == 2) ? (lane & 15) : lane;
    const int64_t row = (int64_t)(blockIdx.x * WPB + wid) * ROWS + sub;
    if (row >= M) return;

    const int8_t* wrow = Wq + row * K;
    const float2* drow = Wdm + row * (DM16 ? (K >> 4) : (K >> 5));
    const int64_t ng = K >> 4;                             // 16-value groups
    float acc = 0.0f;
    for (int64_t g = hlane; g < ng; g += nl) {
        const uint4 w = *(const uint4*)(wrow + (g << 4));
        const BlockQ8_1& bk = bq[g >> 1];
        const uint4 qx = *(const uint4*)(bk.qs + (((int)(g) & 1) << 4));
        int a = sdot4((int)w.x, (int)qx.x, 0);
        a = sdot4((int)w.y, (int)qx.y, a);
        a = sdot4((int)w.z, (int)qx.z, a);
        a = sdot4((int)w.w, (int)qx.w, a);
        const float2 dm = drow[DM16 ? g : (g >> 1)];
        const float sy = ((int)(g) & 1) ? bk.sy1 : bk.sy0;
        acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * sy);
    }
    if (ROWS == 2) {
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) acc += __shfl_down(acc, o, 16);
        if (hlane == 0) {
            if (accum) y[row] += acc;
            else y[row] = acc;
        }
    } else {
        acc = warp_red(acc);
        if (lane == 0) {
            if (accum) y[row] += acc;
            else y[row] = acc;
        }
    }
}

// Same maths, but the Q8_1 activations are produced by k_quant_q8_1 into global memory first
// (for a caller that quantises one x for several projections, or a fused layer kernel).
template <int DM16, int ROWS, int WPB>
__global__ void k_gemv_i8soa_sdot4_qx(const int8_t* __restrict__ Wq,
                                      const float2* __restrict__ Wdm,
                                      const BlockQ8_1* __restrict__ xq, float* __restrict__ y,
                                      int64_t M, int64_t K, int accum) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    BlockQ8_1* bq = (BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    for (int64_t b = (int64_t)threadIdx.x; b < nb; b += (int64_t)blockDim.x) bq[b] = xq[b];
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int sub = (ROWS == 2) ? (lane >> 4) : 0;
    const int nl = (ROWS == 2) ? 16 : 32;
    const int hlane = (ROWS == 2) ? (lane & 15) : lane;
    const int64_t row = (int64_t)(blockIdx.x * WPB + wid) * ROWS + sub;
    if (row >= M) return;
    const int8_t* wrow = Wq + row * K;
    const float2* drow = Wdm + row * (DM16 ? (K >> 4) : (K >> 5));
    const int64_t ng = K >> 4;
    float acc = 0.0f;
    for (int64_t g = hlane; g < ng; g += nl) {
        const uint4 w = *(const uint4*)(wrow + (g << 4));
        const BlockQ8_1& bk = bq[g >> 1];
        const uint4 qx4 = *(const uint4*)(bk.qs + (((int)(g) & 1) << 4));
        int a = sdot4((int)w.x, (int)qx4.x, 0);
        a = sdot4((int)w.y, (int)qx4.y, a);
        a = sdot4((int)w.z, (int)qx4.z, a);
        a = sdot4((int)w.w, (int)qx4.w, a);
        const float2 dm = drow[DM16 ? g : (g >> 1)];
        const float sy = ((int)(g) & 1) ? bk.sy1 : bk.sy0;
        acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * sy);
    }
    if (ROWS == 2) {
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) acc += __shfl_down(acc, o, 16);
        if (hlane == 0) {
            if (accum) y[row] += acc;
            else y[row] = acc;
        }
    } else {
        acc = warp_red(acc);
        if (lane == 0) {
            if (accum) y[row] += acc;
            else y[row] = acc;
        }
    }
}

// ------------------------------------------------------------------ host launch
static inline int i8soa_wpb(int rows_per_warp) { return 8 / (rows_per_warp == 2 ? 2 : 1); }

static inline void quantize_q8_1(const float* x, void* out, int64_t K, hipStream_t s) {
    const int nb = (int)((K + 31) / 32);
    k_quant_q8_1<<<(nb + 127) / 128, 128, 0, s>>>(x, (BlockQ8_1*)out, nb);
}

// blob: codes then dm (see i8soa_bytes).  rows_per_warp: 1 or 2 (only 1 is wired so far).
static inline void gemv_i8soa(const void* blob, int dm16, int rows_per_warp, const float* x,
                              float* y, int64_t M, int64_t K, int accum, hipStream_t s) {
    const int8_t* Wq = (const int8_t*)blob;
    const float2* Wdm = (const float2*)(Wq + i8soa_codes_bytes(M, K));
    const size_t smem = (size_t)(K >> 5) * sizeof(BlockQ8_1);
    const int coop = (gx::s1_mask() & 2) ? 1 : 0;
    if (rows_per_warp == 2) {
        const int wpb = 4;                                  // 8 warps x 2 rows
        const int blocks = (int)((M + 2 * wpb - 1) / (2 * wpb));
        if (dm16)
            k_gemv_i8soa_sdot4<1, 2, 4><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
        else
            k_gemv_i8soa_sdot4<0, 2, 4><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    } else {
        const int wpb = 8;
        const int blocks = (int)((M + wpb - 1) / wpb);
        if (dm16)
            k_gemv_i8soa_sdot4<1, 1, 8><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
        else
            k_gemv_i8soa_sdot4<0, 1, 8><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    }
}

static inline void gemv_i8soa_qx(const void* blob, int dm16, int rows_per_warp,
                                 const void* xq, float* y, int64_t M, int64_t K, int accum,
                                 hipStream_t s) {
    const int8_t* Wq = (const int8_t*)blob;
    const float2* Wdm = (const float2*)(Wq + i8soa_codes_bytes(M, K));
    const BlockQ8_1* xq1 = (const BlockQ8_1*)xq;
    const size_t smem = (size_t)(K >> 5) * sizeof(BlockQ8_1);
    if (rows_per_warp == 2) {
        const int wpb = 4;
        const int blocks = (int)((M + 2 * wpb - 1) / (2 * wpb));
        if (dm16)
            k_gemv_i8soa_sdot4_qx<1, 2, 4><<<blocks, 256, smem, s>>>(Wq, Wdm, xq1, y, M, K, accum);
        else
            k_gemv_i8soa_sdot4_qx<0, 2, 4><<<blocks, 256, smem, s>>>(Wq, Wdm, xq1, y, M, K, accum);
    } else {
        const int wpb = 8;
        const int blocks = (int)((M + wpb - 1) / wpb);
        if (dm16)
            k_gemv_i8soa_sdot4_qx<1, 1, 8><<<blocks, 256, smem, s>>>(Wq, Wdm, xq1, y, M, K, accum);
        else
            k_gemv_i8soa_sdot4_qx<0, 1, 8><<<blocks, 256, smem, s>>>(Wq, Wdm, xq1, y, M, K, accum);
    }
}

// ------------------------------------------------------------------ weight repack (host)
// One 16-value group -> 16 int8 codes + one float2(d, m).  Every formula below reproduces the
// exact float expression of gx::QT<T>::elem (same operands, same order), so the repacked weights
// are BIT-IDENTICAL to the native ones -- the SoA layout is lossless, not a re-quantisation.
// `blk` is the block base, `jl` the group's 16-aligned offset inside the block.
GX_HD inline bool i8soa_group(uint32_t type, const uint8_t* blk, int jl, int8_t* codes, float* pd,
                              float* pm) {
    *pm = 0.0f;
    switch (type) {
        case gx::kT_Q4_0: {
            *pd = gx::f16_to_f32(gx::u16_load(blk));
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                const int q = (j < 16) ? (int)(blk[2 + j] & 0x0F) : (int)(blk[2 + j - 16] >> 4);
                codes[i] = (int8_t)(q - 8);
            }
            return true;
        }
        case gx::kT_Q4_1: {
            *pd = gx::f16_to_f32(gx::u16_load(blk));
            *pm = -gx::f16_to_f32(gx::u16_load(blk + 2));       // w = q*d + m  ->  d*q - (-m)
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                codes[i] = (int8_t)((j < 16) ? (int)(blk[4 + j] & 0x0F) : (int)(blk[4 + j - 16] >> 4));
            }
            return true;
        }
        case gx::kT_Q5_0: {
            *pd = gx::f16_to_f32(gx::u16_load(blk));
            const uint32_t qh = gx::u32_load(blk + 2);
            const uint8_t* qs = blk + 6;
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                int x;
                if (j < 16) {
                    const uint8_t xh0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10);
                    x = (int)((qs[j] & 0x0F) | xh0) - 16;
                } else {
                    const int k = j - 16;
                    const uint8_t xh1 = (uint8_t)(((qh >> (k + 12))) & 0x10);
                    x = (int)((qs[k] >> 4) | xh1) - 16;
                }
                codes[i] = (int8_t)x;
            }
            return true;
        }
        case gx::kT_Q8_0: {
            *pd = gx::f16_to_f32(gx::u16_load(blk));
            for (int i = 0; i < 16; ++i) codes[i] = (int8_t)blk[2 + jl + i];
            return true;
        }
        case gx::kT_IQ4_NL: {
            *pd = gx::f16_to_f32(gx::u16_load(blk));
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                const uint8_t byte = blk[2 + (j & 15)];
                const int idx = (j < 16) ? (int)(byte & 0x0F) : (int)(byte >> 4);
                codes[i] = (int8_t)gx::iq4nl_value(idx);
            }
            return true;
        }
        case gx::kT_Q2_0: {
            *pd = gx::f16_to_f32(gx::u16_load(blk));
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                const int q = (int)((blk[2 + (j >> 2)] >> (2 * (j & 3))) & 0x03);
                codes[i] = (int8_t)(q - 1);
            }
            return true;
        }
        case gx::kT_Q3_K: {
            const uint8_t* hm = blk;
            const uint8_t* q = blk + 32;
            const float d_all = gx::f16_to_f32(gx::u16_load(blk + 108));
            int8_t sc[16];
            gx::q3k_scales(blk + 96, sc);
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                const int n = j >> 7;
                const int e = j & 127;
                const int jj = e >> 5;
                const int within = e & 31;
                const int l = within & 15;
                const int half = within >> 4;
                const int is = n * 8 + (e >> 4);
                *pd = d_all * (float)((int)sc[is] - 32);
                const int qq = (int)((q[n * 32 + half * 16 + l] >> (2 * jj)) & 3);
                const int hi = (hm[half * 16 + l] & (1u << (4 * n + jj))) ? 0 : 4;
                codes[i] = (int8_t)(qq - hi);
            }
            return true;
        }
        case gx::kT_Q4_K:
        case gx::kT_Q5_K: {
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
            const uint8_t* scales12 = blk + 4;
            const uint8_t* q = (type == gx::kT_Q4_K) ? blk + 16 : blk + 48;
            const uint8_t* qh = blk + 16;
            const int j64 = jl >> 6;
            const int sub = (jl >> 5) & 1;
            uint8_t sc = 0, mm = 0;
            gx::get_scale_min_k4(j64 * 2 + sub, scales12, &sc, &mm);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)mm;
            *pd = d1;
            *pm = m1;
            const uint8_t u = (uint8_t)((sub == 0) ? (1u << (2 * j64)) : (2u << (2 * j64)));
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                const int l = j & 31;
                int qq = (sub == 0) ? (int)(q[j64 * 32 + l] & 0x0F) : (int)(q[j64 * 32 + l] >> 4);
                if (type == gx::kT_Q5_K) {
                    const int hi = (qh[l] & u) ? 16 : 0;
                    qq += hi;
                }
                codes[i] = (int8_t)qq;
            }
            return true;
        }
        case gx::kT_Q6_K: {
            const uint8_t* ql = blk;
            const uint8_t* qh = blk + 128;
            const int8_t* sc = (const int8_t*)(blk + 192);
            const float d = gx::f16_to_f32(gx::u16_load(blk + 208));
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                const int n = j >> 7;
                const int e = j & 127;
                const int l = e & 31;
                const int quarter = e >> 5;
                const int is = (l >> 4);
                const uint8_t qlb = ql[n * 64 + l + ((quarter & 1) ? 32 : 0)];
                const int q5 = (quarter < 2) ? (int)(qlb & 0x0F) : (int)(qlb >> 4);
                const int hi = (int)((qh[n * 32 + l] >> (2 * quarter)) & 3);
                const int q = (q5 | (hi << 4)) - 32;
                *pd = d * (float)sc[n * 8 + is + 2 * quarter];
                codes[i] = (int8_t)q;
            }
            return true;
        }
        case gx::kT_IQ4_XS: {
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint32_t scales_h = gx::u16_load(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8;
            for (int i = 0; i < 16; ++i) {
                const int j = jl + i;
                const int ib = j >> 5;
                const int eo = j & 31;
                const int ls = (int)((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                               (int)(((scales_h >> (2 * ib)) & 3) << 4);
                *pd = d * (float)(ls - 32);
                const uint8_t byte = qs[ib * 16 + (eo & 15)];
                const int idx = (eo < 16) ? (int)(byte & 0x0F) : (int)(byte >> 4);
                codes[i] = (int8_t)gx::iq4nl_value(idx);
            }
            return true;
        }
        default:
            return false;
    }
}

// BF16 -> Q8_0 I8SoA (the HC projections): amax/127 per 32 values, same convention as
// gx::tp2::pack_hcsoa_bf16 bits==8, so the HC path keeps its already-gated §44.7 numerics.
// `g16` = the scale covers 16 values (vs 32).  bf16 weights are stored lossily as int8 codes, so
// the group size is the accuracy knob: per-16 halves the code step (wrelL2 6.7e-3 -> 3.3e-3).
GX_HD inline void i8soa_group_bf16(const uint16_t* row, int e0, int8_t* codes, float* d, int g16) {
    const int gs = g16 ? 16 : 32;
    const int b0 = (e0 / gs) * gs;                 // the block that owns the scale
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < gs; ++i) {
        v[i] = gx::bf16_to_f32(row[b0 + i]);
        const float a = fabsf(v[i]);
        if (a > amax) amax = a;
    }
    const float dd = amax / 127.0f;
    const float inv = (dd != 0.0f) ? 1.0f / dd : 0.0f;
    const int off = e0 - b0;
    for (int i = 0; i < 16; ++i) {
        int q = (int)(v[off + i] * inv + (v[off + i] >= 0.0f ? 0.5f : -0.5f));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        codes[i] = (int8_t)q;
    }
    *d = dd;
}

GX_HD inline void i8soa_group_f16(const uint16_t* row, int e0, int8_t* codes, float* d, int g16) {
    const int gs = g16 ? 16 : 32;
    const int b0 = (e0 / gs) * gs;
    float v[32];
    float amax = 0.0f;
    for (int i = 0; i < gs; ++i) {
        v[i] = gx::f16_to_f32(row[b0 + i]);
        const float a = fabsf(v[i]);
        if (a > amax) amax = a;
    }
    const float dd = amax / 127.0f;
    const float inv = (dd != 0.0f) ? 1.0f / dd : 0.0f;
    const int off = e0 - b0;
    for (int i = 0; i < 16; ++i) {
        int q = (int)(v[off + i] * inv + (v[off + i] >= 0.0f ? 0.5f : -0.5f));
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
        codes[i] = (int8_t)q;
    }
    *d = dd;
}

// Repack `nrows` rows of a native (or bf16/f16) row-major tensor into the I8SoA layout.
// `dm16` selects float2-per-16 (Q3_K / Q6_K) vs float2-per-32 (everything else).
inline bool i8soa_repack(const uint8_t* src, uint32_t type, int64_t ne0, int64_t nrows,
                         const int64_t* rowmap, std::vector<uint8_t>& out, int dm16,
                         std::string* err) {
    if (!src) { if (err) *err = "i8soa_repack: null source"; return false; }
    if ((ne0 % 32) != 0) { if (err) *err = "i8soa_repack: ne0 % 32 != 0"; return false; }
    const int64_t rb = gx::row_bytes(type, ne0);
    if (rb <= 0) { if (err) *err = "i8soa_repack: bad row_bytes"; return false; }
    const bool is_bf16 = (type == gx::kT_BF16);
    const bool is_f16  = (type == gx::kT_F16);
    if (!is_bf16 && !is_f16) {
        switch (type) {
            case gx::kT_Q4_0: case gx::kT_Q4_1: case gx::kT_Q5_0: case gx::kT_Q8_0:
            case gx::kT_IQ4_NL: case gx::kT_Q2_0: case gx::kT_Q3_K: case gx::kT_Q4_K:
            case gx::kT_Q5_K: case gx::kT_Q6_K: case gx::kT_IQ4_XS:
                break;
            default:
                if (err) *err = "i8soa_repack: unsupported type";
                return false;
        }
    }
    const size_t cb = i8soa_codes_bytes(nrows, ne0);
    out.assign(cb + 8u * i8soa_dm_count(nrows, ne0, dm16), 0);
    int8_t* codes = (int8_t*)out.data();
    float2* dm = (float2*)(out.data() + cb);
    const int be = (is_bf16 || is_f16) ? 32 : gx::q_elems(type);
    const int bb = (is_bf16 || is_f16) ? 64 : gx::q_bytes(type);
    if (be % 16 != 0) { if (err) *err = "i8soa_repack: block not a multiple of 16"; return false; }
    const int64_t ng = ne0 >> 4;
    for (int64_t r = 0; r < nrows; ++r) {
        const int64_t g = rowmap ? rowmap[r] : r;
        const uint8_t* row = src + (size_t)g * (size_t)rb;
        int8_t* crow = codes + (size_t)r * (size_t)ne0;
        float2* drow = dm + (size_t)r * (size_t)(dm16 ? (ne0 >> 4) : (ne0 >> 5));
        for (int64_t gi = 0; gi < ng; ++gi) {
            const int64_t e0 = gi << 4;
            const uint8_t* blk = row + (size_t)(e0 / be) * (size_t)bb;
            const int jl = (int)(e0 % be);
            int8_t c[16];
            float d = 0.0f, m = 0.0f;
            if (is_bf16) {
                i8soa_group_bf16((const uint16_t*)row, (int)e0, c, &d, dm16);
            } else if (is_f16) {
                i8soa_group_f16((const uint16_t*)row, (int)e0, c, &d, dm16);
            } else if (!i8soa_group(type, blk, jl, c, &d, &m)) {
                if (err) *err = "i8soa_repack: group decode failed";
                return false;
            }
            std::memcpy(crow + (size_t)e0, c, 16);
            float2* dst = &drow[dm16 ? gi : (gi >> 1)];
            if (dm16 || (gi & 1) == 0) { dst->x = d; dst->y = m; }
        }
    }
    return true;
}

}  // namespace gxi
