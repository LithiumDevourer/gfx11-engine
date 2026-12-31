// src/kernels/decode_w7a_iq_nt.hip - Wave 7A: Carnelian IQ_NT + 2D multi-row native IQ/K-quant MoE.
//
// Strictly Neon-authored (Tier 3 / 0-ULP FP32 exact to gx::iqmoe::dot32_t<TYPE> and tp2_batch.hip).
// Combines:
//   1. Wide 2-byte-aligned non-temporal loads (iq_ld{8,16,32,64}_nt, UB-free aligned(2) may_alias
//      for every even-byte GGUF quant block: 18/22/34/82/98/110/136/144/176/210 B).
//   2. Exact branchless SWAR sign negation (iq2_swar_neg) for IQ2_S, IQ3_S, and IQ3_XXS:
//      every byte in iq2s_grid ([8..43]), iq3s_grid ([1..15]), and iq3xxs_grid ([4..62]) is in
//      [1, 62], so ((g ^ m) + b) has zero inter-byte carry and yields exact signed int8_t +-w;
//      fmaf(db, (float)(int8_t)sw * x, acc) is 0-ULP bit-identical to fmaf(db * s, w * x, acc).
//   3. Halved LDS codebook staging for IQ3_S (2,048 B), IQ3_XXS (1,024 B), and IQ2_S (8,192 B);
//      0 B LDS for all other 9 quant formats (IQ4_NL, IQ4_XS, Q2_0, Q4_0, Q5_0, Q8_0, Q4/5/6_K).
//   4. Wave 6B 2D multi-row + down_part architecture ported to native iqn_b (compile-time WT):
//      - k_moe_gu_iqn_2d_w7a:   dim3((kFfn+15)/16, maxu), 2 rows/warp on na==1 (~80% of experts).
//      - k_moe_down_iqn_2d_w7a: dim3((kEmbd+31)/32, maxu), 4 rows/warp on na==1 writing down_part
//        so k_gemv_comb_ar_2d_w6b fuses routed combine directly into shd8 + AR!
//      - 16-lane sub-warp exact fast path when Spec::kFfn <= 512 (Qwen4-35B-A3B: nbs = 16 ->
//        100% lane utilization instead of 50%, 0-ULP identical to 32-lane warp_sum since lanes
//        16..31 are 0.0f).
//   5. Zero runtime-indexed local register arrays (GUARDRAILS.md §1.13: 0 AMDGPUPromoteAlloca).
#pragma once

#include <cstdint>
#include <cstdlib>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/iq_moe_dot.hip"
#include "kernels/kacq_s50.cuh"

namespace w7a_iq_nt {

using u16_a2    = uint16_t __attribute__((aligned(2), may_alias));
using u32_a4    = uint32_t __attribute__((aligned(4), may_alias));
using u32x2_a4  = unsigned int __attribute__((ext_vector_type(2), aligned(4), may_alias));
using u32x4_a4  = unsigned int __attribute__((ext_vector_type(4), aligned(4), may_alias));
using u32x4_a16 = unsigned int __attribute__((ext_vector_type(4), aligned(16), may_alias));

__device__ __forceinline__ uint8_t  iq_ld8_nt (const void* p) {
    return __builtin_nontemporal_load((const uint8_t*)p);
}
__device__ __forceinline__ uint16_t iq_ld16_nt(const void* p) {
    return __builtin_nontemporal_load((const u16_a2*)p);
}
__device__ __forceinline__ uint32_t iq_ld32_nt_a4(const void* p) {
    return __builtin_nontemporal_load((const u32_a4*)p);
}
__device__ __forceinline__ uint2 iq_ld64_nt_a4(const void* p) {
    const u32x2_a4 v = __builtin_nontemporal_load((const u32x2_a4*)p);
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ uint4 iq_ld128_nt_a4(const void* p) {
    const u32x4_a4 v = __builtin_nontemporal_load((const u32x4_a4*)p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint4 iq_ld128_nt(const void* p) {
    const u32x4_a16 v = __builtin_nontemporal_load((const u32x4_a16*)p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}
// Zero-OOB aligned(4) NT helpers (GUARDRAILS §1.15: never aligned(2) u32/u64 NT loads!).
__device__ __forceinline__ uint32_t iq_ld32_nt_safe(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) return iq_ld32_nt_a4(p);
    return (uint32_t)iq_ld16_nt(p) | ((uint32_t)iq_ld16_nt(p + 2) << 16);
}
// Interior 4 B NT load when [p-2 .. p+5] is proven strictly within the quant block.
__device__ __forceinline__ uint32_t iq_ld32_nt_interior(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) return iq_ld32_nt_a4(p);
    const uint2 v = iq_ld64_nt_a4(p - 2);
    return (v.x >> 16) | (v.y << 16);
}
// Interior 8 B NT load when [p-2 .. p+13] is proven strictly within the quant block.
__device__ __forceinline__ uint64_t iq_ld64_nt_interior(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) {
        const uint2 v = iq_ld64_nt_a4(p);
        return (uint64_t)v.x | ((uint64_t)v.y << 32);
    }
    const uint4 v = iq_ld128_nt_a4(p - 2);
    const uint32_t lo = (v.x >> 16) | (v.y << 16);
    const uint32_t hi = (v.y >> 16) | (v.z << 16);
    return (uint64_t)lo | ((uint64_t)hi << 32);
}
// Exact 0-OOB 18 B NT loader for IQ4_NL / Q2_0 / Q4_0 (`d` u16 + `qs` 16 B):
// emits 1x global_load_b128 + 1x global_load_ushort regardless of block parity.
__device__ __forceinline__ void iq_ld18_nt(const uint8_t* blk, uint16_t& d_out, uint4& qs_out) {
    if (((uintptr_t)blk & 2u) == 0u) {
        const uint4 v = iq_ld128_nt_a4(blk);
        const uint16_t tail = iq_ld16_nt(blk + 16);
        d_out    = (uint16_t)(v.x & 0xFFFFu);
        qs_out.x = (v.x >> 16) | (v.y << 16);
        qs_out.y = (v.y >> 16) | (v.z << 16);
        qs_out.z = (v.z >> 16) | (v.w << 16);
        qs_out.w = (v.w >> 16) | ((uint32_t)tail << 16);
    } else {
        d_out  = iq_ld16_nt(blk);
        qs_out = iq_ld128_nt_a4(blk + 2);
    }
}
// Exact 0-OOB 34 B NT loader for Q8_0 (`d` u16 + `qs` 32 B): 2x b128 + 1x u16.
__device__ __forceinline__ void iq_ld34_nt(const uint8_t* blk, uint16_t& d_out, uint4& q0, uint4& q1) {
    if (((uintptr_t)blk & 2u) == 0u) {
        const uint4 v0 = iq_ld128_nt_a4(blk);
        const uint4 v1 = iq_ld128_nt_a4(blk + 16);
        const uint16_t tail = iq_ld16_nt(blk + 32);
        d_out = (uint16_t)(v0.x & 0xFFFFu);
        q0.x = (v0.x >> 16) | (v0.y << 16);
        q0.y = (v0.y >> 16) | (v0.z << 16);
        q0.z = (v0.z >> 16) | (v0.w << 16);
        q0.w = (v0.w >> 16) | (v1.x << 16);
        q1.x = (v1.x >> 16) | (v1.y << 16);
        q1.y = (v1.y >> 16) | (v1.z << 16);
        q1.z = (v1.z >> 16) | (v1.w << 16);
        q1.w = (v1.w >> 16) | ((uint32_t)tail << 16);
    } else {
        d_out = iq_ld16_nt(blk);
        q0 = iq_ld128_nt_a4(blk + 2);
        q1 = iq_ld128_nt_a4(blk + 18);
    }
}
// Exact 0-OOB 32 B NT loader for 2-byte-aligned Q6_K slices (`ql` / `qh`).
__device__ __forceinline__ void iq_ld32B_nt(const uint8_t* p, uint32_t out[8]) {
    if (((uintptr_t)p & 2u) == 0u) {
        const uint4 a = iq_ld128_nt_a4(p);
        const uint4 b = iq_ld128_nt_a4(p + 16);
        out[0] = a.x; out[1] = a.y; out[2] = a.z; out[3] = a.w;
        out[4] = b.x; out[5] = b.y; out[6] = b.z; out[7] = b.w;
    } else {
        const uint16_t h = iq_ld16_nt(p);
        const uint4 v0 = iq_ld128_nt_a4(p + 2);
        const uint2 v1 = iq_ld64_nt_a4(p + 18);
        const uint32_t v2 = iq_ld32_nt_a4(p + 26);
        const uint16_t t = iq_ld16_nt(p + 30);
        out[0] = (uint32_t)h | (v0.x << 16);
        out[1] = (v0.x >> 16) | (v0.y << 16);
        out[2] = (v0.y >> 16) | (v0.z << 16);
        out[3] = (v0.z >> 16) | (v0.w << 16);
        out[4] = (v0.w >> 16) | (v1.x << 16);
        out[5] = (v1.x >> 16) | (v1.y << 16);
        out[6] = (v1.y >> 16) | (v2 << 16);
        out[7] = (v2 >> 16) | ((uint32_t)t << 16);
    }
}

// Branchless 4-lane SWAR byte negation for positive grid bytes in [1, 127].
__device__ __forceinline__ uint32_t iq2_swar_neg(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

__device__ __forceinline__ float warp_sum_16(float v) {
    v = v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xf, 0xf, true));
    v = v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xf, 0xf, true));
    v = v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xf, 0xf, true));
    v = v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xf, 0xf, true));
    return v;
}

// LDS codebook staging: active ONLY for IQ3_S (2 KB), IQ3_XXS (1 KB), IQ2_S (8 KB).
template <int WT>
struct IqGridSmem {
    uint8_t dummy;
    __device__ __forceinline__ void load(int) {}
    __device__ __forceinline__ const void* ptr() const { return nullptr; }
};

template <>
struct IqGridSmem<(int)gx::kT_IQ3_S> {
    uint32_t sgrid[512];  // 2,048 B
    __device__ __forceinline__ void load(int tid) {
        sgrid[tid]       = gxiq::iq3s_grid[tid];
        sgrid[tid + 256] = gxiq::iq3s_grid[tid + 256];
        __syncthreads();
    }
    __device__ __forceinline__ const uint32_t* ptr() const { return sgrid; }
};

template <>
struct IqGridSmem<(int)gx::kT_IQ3_XXS> {
    uint32_t sgrid[256];  // 1,024 B
    __device__ __forceinline__ void load(int tid) {
        sgrid[tid] = gxiq::iq3xxs_grid[tid];
        __syncthreads();
    }
    __device__ __forceinline__ const uint32_t* ptr() const { return sgrid; }
};

template <>
struct IqGridSmem<(int)gx::kT_IQ2_S> {
    uint64_t sgrid[1024];  // 8,192 B
    __device__ __forceinline__ void load(int tid) {
        sgrid[tid]       = gxiq::iq2s_grid[tid];
        sgrid[tid + 256] = gxiq::iq2s_grid[tid + 256];
        sgrid[tid + 512] = gxiq::iq2s_grid[tid + 512];
        sgrid[tid + 768] = gxiq::iq2s_grid[tid + 768];
        __syncthreads();
    }
    __device__ __forceinline__ const uint64_t* ptr() const { return sgrid; }
};

// ============================================================================
// Single-token 0-ULP NT dot32 (bit-exact to gx::iqmoe::dot32_t<WT>).
// ============================================================================
template <int WT>
__device__ __forceinline__ float dot32_nt_1(const uint8_t* __restrict__ row, int64_t sb,
                                            const float* __restrict__ x,
                                            const void* __restrict__ sgrid_raw) {
    const float* xv = x + (sb << 5);
    float acc = 0.0f;
    if constexpr (WT == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh;
        uint4 qs4;
        iq_ld18_nt(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4  = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t v0 = (int8_t)(wlo >> (8 * k));
                const int8_t v1 = (int8_t)(whi >> (8 * k));
                acc = fmaf(d * (float)v0, xv[j0 + k], acc);
                acc = fmaf(d * (float)v1, xv[j0 + k + 16], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ2_S) {
        const uint64_t* sgrid = (const uint64_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint32_t qs4 = iq_ld32_nt_interior(blk + 2 + 4 * ib);
        const uint32_t sg4 = iq_ld32_nt_interior(blk + 34 + 4 * ib);
        const uint32_t qhb = (uint32_t)iq_ld8_nt(blk + 66 + ib);
        const uint32_t scb = (uint32_t)iq_ld8_nt(blk + 74 + ib);
        const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g  = sgrid ? sgrid[gi & 1023u] : gxiq::iq2s_grid[gi & 1023u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw0 = iq2_swar_neg((uint32_t)g, sg & 0x0Fu);
            const uint32_t sw1 = iq2_swar_neg((uint32_t)(g >> 32), sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw0 >> (8 * j));
                acc = fmaf(dl, w * xx[j], acc);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw1 >> (8 * j));
                acc = fmaf(dl, w * xx[j + 4], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ3_S) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int pair = (int)((sb & 7) >> 1);
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint32_t qhb = (uint32_t)iq_ld8_nt(blk + 66 + 2 * pair + half);
        const uint32_t scb = (uint32_t)iq_ld8_nt(blk + 106 + pair);
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
        const uint64_t qs8 = iq_ld64_nt_interior(blk + 2 + 16 * pair + 8 * half);
        const uint32_t sg4 = iq_ld32_nt_interior(blk + 74 + 8 * pair + 4 * half);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t i1 = (qpair & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (qpair >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = sgrid ? sgrid[i1 & 511u] : gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = sgrid ? sgrid[i2 & 511u] : gxiq::iq3s_grid[i2 & 511u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
                acc = fmaf(db, w1 * xx[j], acc);
                acc = fmaf(db, w2 * xx[j + 4], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ3_XXS) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint64_t qs8   = iq_ld64_nt_interior(blk + 2 + 8 * ib);
        const uint32_t aux32 = iq_ld32_nt_safe(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (uint32_t)gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t g1 = sgrid ? sgrid[qpair & 0xFFu] : gxiq::iq3xxs_grid[qpair & 0xFFu];
            const uint32_t g2 = sgrid ? sgrid[qpair >> 8]    : gxiq::iq3xxs_grid[qpair >> 8];
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
                acc = fmaf(db, w1 * xx[j], acc);
                acc = fmaf(db, w2 * xx[j + 4], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint32_t scales_h = (uint32_t)iq_ld16_nt(blk + 2);
        const uint32_t scl = (uint32_t)iq_ld8_nt(blk + 4 + (ib >> 1));
        const uint8_t* qs = blk + 8 + 16 * ib;
        const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint4 qs4 = iq_ld128_nt_a4(qs);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4  = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t v0 = (int8_t)(wlo >> (8 * k));
                const int8_t v1 = (int8_t)(whi >> (8 * k));
                acc = fmaf(dl * (float)v0, xv[j0 + k], acc);
                acc = fmaf(dl * (float)v1, xv[j0 + k + 16], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_0) {
        const uint8_t* blk = row + sb * 22;
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint32_t qh = iq_ld32_nt_interior(blk + 2);
        const uint8_t* qs = blk + 6;
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = iq_ld32_nt_safe(qs + 4 * g);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = (float)((int)(q & 0x0Fu) | xh0) - 16.0f;
                const float w1 = (float)((int)(q >> 4)    | xh1) - 16.0f;
                acc = fmaf(d * w0, xv[j], acc);
                acc = fmaf(d * w1, xv[j + 16], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_1) {
        // 32 values, 24 B/blk (4-byte aligned): 1x b64 (d|m, qh) + 1x b128 (qs[16]) NT loads.
        const uint8_t* blk = row + sb * 24;
        const uint2 hdr = iq_ld64_nt_a4(blk);
        const uint4 qs4 = iq_ld128_nt_a4(blk + 8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float m = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        const uint32_t qh = hdr.y;
        const uint32_t qv[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qv[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = fmaf(d, (float)((int)(q & 0x0Fu) | xh0), m);
                const float w1 = fmaf(d, (float)((int)(q >> 4)    | xh1), m);
                acc = fmaf(w0, xv[j], acc);
                acc = fmaf(w1, xv[j + 16], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q2_0) {
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        uint16_t dh;
        uint4 qs4;
        iq_ld18_nt(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint64_t qs8 = half ? ((uint64_t)qs4.z | ((uint64_t)qs4.w << 32))
                                  : ((uint64_t)qs4.x | ((uint64_t)qs4.y << 32));
#pragma unroll 4
        for (int b = 0; b < 8; ++b) {
            const uint32_t qb = (uint32_t)((qs8 >> (8 * b)) & 0xFFu);
            const uint32_t codes =
                (qb & 0x03u) |
                (((qb >> 2) & 0x03u) << 8) |
                (((qb >> 4) & 0x03u) << 16) |
                (((qb >> 6) & 0x03u) << 24);
            const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
            const int j0 = 4 * b;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t qv = (int8_t)(w4 >> (8 * k));
                acc = fmaf(d * (float)qv, xv[j0 + k], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q4_0) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh;
        uint4 qs4;
        iq_ld18_nt(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                acc = fmaf(d * (float)((int)(q & 0xFu) - 8), xv[j], acc);
                acc = fmaf(d * (float)((int)(q >> 4)   - 8), xv[j + 16], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        uint16_t dh;
        uint4 q0, q1;
        iq_ld34_nt(blk, dh, q0, q1);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = qw[g];
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t qv = (int8_t)(q4 >> (8 * k));
                acc = fmaf(d * (float)qv, xv[j0 + k], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const float d    = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const float dmin = gx::iqmoe::iq_h2f(iq_ld16_nt(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32;
        const uint4 q0 = iq_ld128_nt(q + 0);
        const uint4 q1 = iq_ld128_nt(q + 16);
        const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t nibs = sub ? ((qw[g] >> 4) & 0x0F0F0F0Fu) : (qw[g] & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qq = (int)((nibs >> (8 * k)) & 0x0Fu);
                acc = fmaf(d1 * (float)qq - m1, xv[j0 + k], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const float d    = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const float dmin = gx::iqmoe::iq_h2f(iq_ld16_nt(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint4 h0 = iq_ld128_nt(blk + 16);
        const uint4 h1 = iq_ld128_nt(blk + 32);
        const uint8_t* ql = blk + 48 + j64 * 32;
        const uint4 l0 = iq_ld128_nt(ql + 0);
        const uint4 l1 = iq_ld128_nt(ql + 16);
        const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const uint32_t u = 1u << ib;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t qh4 = hw[g];
            const uint32_t ql4 = lw[g];
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const int hi = (qhb & u) ? 16 : 0;
                const int qq = (sub ? (int)(qlb >> 4) : (int)(qlb & 0x0Fu)) + hi;
                acc = fmaf(d1 * (float)qq - m1, xv[j0 + k], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const int8_t sc0 = (int8_t)iq_ld8_nt(blk + 192 + n * 8 + 2 * qtr);
        const int8_t sc1 = (int8_t)iq_ld8_nt(blk + 192 + n * 8 + 2 * qtr + 1);
        const float d  = gx::iqmoe::iq_h2f(iq_ld16_nt(blk + 208));
        const float d0 = d * (float)sc0;
        const float d1 = d * (float)sc1;
        const int qshift = 2 * qtr;
        uint32_t qlw[8], qhw[8];
        iq_ld32B_nt(ql, qlw);
        iq_ld32B_nt(qh, qhw);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t ql4 = qlw[g];
            const uint32_t qh4 = qhw[g];
            const int j0 = 4 * g;
            const float dg = (g < 4) ? d0 : d1;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const int q4 = (qtr < 2) ? (int)(qlb & 0x0Fu) : (int)(qlb >> 4);
                const int hi = (int)((qhb >> qshift) & 3u);
                const int qv = (q4 | (hi << 4)) - 32;
                acc = fmaf(dg * (float)qv, xv[j0 + k], acc);
            }
        }
    } else {
        acc = __int_as_float(0x7fc00000);
    }
    return acc;
}

// ============================================================================
// Multi-token 0-ULP NT dot32 (reuses weight decode across all active tokens in mask).
// Strictly compile-time constant `t` loops -> 0 AMDGPUPromoteAlloca!
// ============================================================================
template <int WT, int TB>
__device__ __forceinline__ void dot32_nt_m(const uint8_t* __restrict__ row, int64_t sb,
                                           const float* const (&xp)[TB], unsigned mask,
                                           const void* __restrict__ sgrid_raw, float (&acc)[TB]) {
    const int64_t xoff = sb << 5;
    float sub[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) sub[t] = 0.0f;

    if constexpr (WT == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh;
        uint4 qs4;
        iq_ld18_nt(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4  = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(wlo >> (8 * k));
                const float w1 = d * (float)(int8_t)(whi >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = xp[t] + xoff;
                    sub[t] = fmaf(w0, xv[j0 + k], sub[t]);
                    sub[t] = fmaf(w1, xv[j0 + k + 16], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ2_S) {
        const uint64_t* sgrid = (const uint64_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint32_t qs4 = iq_ld32_nt_interior(blk + 2 + 4 * ib);
        const uint32_t sg4 = iq_ld32_nt_interior(blk + 34 + 4 * ib);
        const uint32_t qhb = (uint32_t)iq_ld8_nt(blk + 66 + ib);
        const uint32_t scb = (uint32_t)iq_ld8_nt(blk + 74 + ib);
        const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g  = sgrid ? sgrid[gi & 1023u] : gxiq::iq2s_grid[gi & 1023u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw0 = iq2_swar_neg((uint32_t)g, sg & 0x0Fu);
            const uint32_t sw1 = iq2_swar_neg((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw0 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(dl, w * xp[t][xoff + 8 * l + j], sub[t]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw1 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(dl, w * xp[t][xoff + 8 * l + j + 4], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ3_S) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int pair = (int)((sb & 7) >> 1);
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint32_t qhb = (uint32_t)iq_ld8_nt(blk + 66 + 2 * pair + half);
        const uint32_t scb = (uint32_t)iq_ld8_nt(blk + 106 + pair);
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
        const uint64_t qs8 = iq_ld64_nt_interior(blk + 2 + 16 * pair + 8 * half);
        const uint32_t sg4 = iq_ld32_nt_interior(blk + 74 + 8 * pair + 4 * half);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t i1 = (qpair & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (qpair >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = sgrid ? sgrid[i1 & 511u] : gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = sgrid ? sgrid[i2 & 511u] : gxiq::iq3s_grid[i2 & 511u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xx = xp[t] + xoff + 8 * l;
                    sub[t] = fmaf(db, w1 * xx[j], sub[t]);
                    sub[t] = fmaf(db, w2 * xx[j + 4], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ3_XXS) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint64_t qs8   = iq_ld64_nt_interior(blk + 2 + 8 * ib);
        const uint32_t aux32 = iq_ld32_nt_safe(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (uint32_t)gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t g1 = sgrid ? sgrid[qpair & 0xFFu] : gxiq::iq3xxs_grid[qpair & 0xFFu];
            const uint32_t g2 = sgrid ? sgrid[qpair >> 8]    : gxiq::iq3xxs_grid[qpair >> 8];
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xx = xp[t] + xoff + 8 * l;
                    sub[t] = fmaf(db, w1 * xx[j], sub[t]);
                    sub[t] = fmaf(db, w2 * xx[j + 4], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint32_t scales_h = (uint32_t)iq_ld16_nt(blk + 2);
        const uint32_t scl = (uint32_t)iq_ld8_nt(blk + 4 + (ib >> 1));
        const uint8_t* qs = blk + 8 + 16 * ib;
        const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint4 qs4 = iq_ld128_nt_a4(qs);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4  = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = dl * (float)(int8_t)(wlo >> (8 * k));
                const float w1 = dl * (float)(int8_t)(whi >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = xp[t] + xoff;
                    sub[t] = fmaf(w0, xv[j0 + k], sub[t]);
                    sub[t] = fmaf(w1, xv[j0 + k + 16], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_0) {
        const uint8_t* blk = row + sb * 22;
        const float d = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const uint32_t qh = iq_ld32_nt_interior(blk + 2);
        const uint8_t* qs = blk + 6;
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = iq_ld32_nt_safe(qs + 4 * g);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = d * ((float)((int)(q & 0x0Fu) | xh0) - 16.0f);
                const float w1 = d * ((float)((int)(q >> 4)    | xh1) - 16.0f);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = xp[t] + xoff;
                    sub[t] = fmaf(w0, xv[j], sub[t]);
                    sub[t] = fmaf(w1, xv[j + 16], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_1) {
        const uint8_t* blk = row + sb * 24;
        const uint2 hdr = iq_ld64_nt_a4(blk);
        const uint4 qs4 = iq_ld128_nt_a4(blk + 8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float m = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        const uint32_t qh = hdr.y;
        const uint32_t qv[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qv[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = fmaf(d, (float)((int)(q & 0x0Fu) | xh0), m);
                const float w1 = fmaf(d, (float)((int)(q >> 4)    | xh1), m);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = xp[t] + xoff;
                    sub[t] = fmaf(w0, xv[j], sub[t]);
                    sub[t] = fmaf(w1, xv[j + 16], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q2_0) {
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        uint16_t dh;
        uint4 qs4;
        iq_ld18_nt(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint64_t qs8 = half ? ((uint64_t)qs4.z | ((uint64_t)qs4.w << 32))
                                  : ((uint64_t)qs4.x | ((uint64_t)qs4.y << 32));
#pragma unroll 4
        for (int b = 0; b < 8; ++b) {
            const uint32_t qb = (uint32_t)((qs8 >> (8 * b)) & 0xFFu);
            const uint32_t codes =
                (qb & 0x03u) |
                (((qb >> 2) & 0x03u) << 8) |
                (((qb >> 4) & 0x03u) << 16) |
                (((qb >> 6) & 0x03u) << 24);
            const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
            const int j0 = 4 * b;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(w4 >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xp[t][xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q4_0) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh;
        uint4 qs4;
        iq_ld18_nt(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const float w0 = d * (float)((int)(q & 0xFu) - 8);
                const float w1 = d * (float)((int)(q >> 4)   - 8);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = xp[t] + xoff;
                    sub[t] = fmaf(w0, xv[j], sub[t]);
                    sub[t] = fmaf(w1, xv[j + 16], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        uint16_t dh;
        uint4 q0, q1;
        iq_ld34_nt(blk, dh, q0, q1);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = (g & 4) ? ((g & 2) ? ((g & 1) ? q1.w : q1.z) : ((g & 1) ? q1.y : q1.x))
                                        : ((g & 2) ? ((g & 1) ? q0.w : q0.z) : ((g & 1) ? q0.y : q0.x));
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(q4 >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xp[t][xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const float d    = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const float dmin = gx::iqmoe::iq_h2f(iq_ld16_nt(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32;
        const uint4 q0 = iq_ld128_nt(q + 0);
        const uint4 q1 = iq_ld128_nt(q + 16);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = (g & 4) ? ((g & 2) ? ((g & 1) ? q1.w : q1.z) : ((g & 1) ? q1.y : q1.x))
                                        : ((g & 2) ? ((g & 1) ? q0.w : q0.z) : ((g & 1) ? q0.y : q0.x));
            const uint32_t nibs = sub_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d1 * (float)((nibs >> (8 * k)) & 0x0Fu) - m1;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xp[t][xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const float d    = gx::iqmoe::iq_h2f(iq_ld16_nt(blk));
        const float dmin = gx::iqmoe::iq_h2f(iq_ld16_nt(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint4 h0 = iq_ld128_nt(blk + 16);
        const uint4 h1 = iq_ld128_nt(blk + 32);
        const uint8_t* ql = blk + 48 + j64 * 32;
        const uint4 l0 = iq_ld128_nt(ql + 0);
        const uint4 l1 = iq_ld128_nt(ql + 16);
        const uint32_t u = 1u << ib;
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t qh4 = (g & 4) ? ((g & 2) ? ((g & 1) ? h1.w : h1.z) : ((g & 1) ? h1.y : h1.x))
                                         : ((g & 2) ? ((g & 1) ? h0.w : h0.z) : ((g & 1) ? h0.y : h0.x));
            const uint32_t ql4 = (g & 4) ? ((g & 2) ? ((g & 1) ? l1.w : l1.z) : ((g & 1) ? l1.y : l1.x))
                                         : ((g & 2) ? ((g & 1) ? l0.w : l0.z) : ((g & 1) ? l0.y : l0.x));
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const int hi = (qhb & u) ? 16 : 0;
                const int qq = (sub_hi ? (int)(qlb >> 4) : (int)(qlb & 0x0Fu)) + hi;
                const float w0 = d1 * (float)qq - m1;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xp[t][xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const int8_t sc0 = (int8_t)iq_ld8_nt(blk + 192 + n * 8 + 2 * qtr);
        const int8_t sc1 = (int8_t)iq_ld8_nt(blk + 192 + n * 8 + 2 * qtr + 1);
        const float d  = gx::iqmoe::iq_h2f(iq_ld16_nt(blk + 208));
        const float d0 = d * (float)sc0;
        const float d1 = d * (float)sc1;
        const int qshift = 2 * qtr;
        uint32_t qlw[8], qhw[8];
        iq_ld32B_nt(ql, qlw);
        iq_ld32B_nt(qh, qhw);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t ql4 = (g & 4) ? ((g & 2) ? ((g & 1) ? qlw[7] : qlw[6]) : ((g & 1) ? qlw[5] : qlw[4]))
                                         : ((g & 2) ? ((g & 1) ? qlw[3] : qlw[2]) : ((g & 1) ? qlw[1] : qlw[0]));
            const uint32_t qh4 = (g & 4) ? ((g & 2) ? ((g & 1) ? qhw[7] : qhw[6]) : ((g & 1) ? qhw[5] : qhw[4]))
                                         : ((g & 2) ? ((g & 1) ? qhw[3] : qhw[2]) : ((g & 1) ? qhw[1] : qhw[0]));
            const int j0 = 4 * g;
            const float dg = (g < 4) ? d0 : d1;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const int q4 = (qtr < 2) ? (int)(qlb & 0x0Fu) : (int)(qlb >> 4);
                const int hi = (int)((qhb >> qshift) & 3u);
                const int qv = (q4 | (hi << 4)) - 32;
                const float w0 = dg * (float)qv;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xp[t][xoff + j0 + k], sub[t]);
                }
            }
        }
    } else {
        const float nanv = __int_as_float(0x7fc00000);
#pragma unroll
        for (int t = 0; t < TB; ++t)
            if ((mask >> t) & 1u) sub[t] = nanv;
    }

#pragma unroll
    for (int t = 0; t < TB; ++t)
        if ((mask >> t) & 1u) acc[t] += sub[t];
}

// ============================================================================
// Standalone self-contained descriptor (mirrors LayerAddr expert fields, zero
// coupling to tp2_fast_decode.hip so probe_iq_nt_2d.hip compiles standalone!).
// ============================================================================
struct IqExDesc {
    const void*        ex_vram;
    const void*        ex_ovf;
    const void* const* ex_ovf_ptr;   // §50.2: live device &lay_dev[L].ex_ovf
    const void*    ex_host;
    const int32_t* ex_loc;
    uint32_t*      ex_hits;
    int32_t*       ex_miss;
    int64_t        ex_stride;
    int64_t        ex_gb;
    int64_t        ex_ub;
    int64_t        ex_rbg;
    int64_t        ex_rbu;
    int64_t        ex_rbd;
};

__device__ __forceinline__ const uint8_t* iq_ex_base(const IqExDesc& D, int li) {
    if (D.ex_loc) {
        const int slot = D.ex_loc[li];
        if (slot >= gx::kExOvfBase) {
            const void* ovf = D.ex_ovf_ptr ? *D.ex_ovf_ptr : D.ex_ovf;
            return ovf ? ((const uint8_t*)ovf + (int64_t)(slot - gx::kExOvfBase) * D.ex_stride) : nullptr;
        }
        if (slot >= 0)
            return D.ex_vram ? ((const uint8_t*)D.ex_vram + (int64_t)slot * D.ex_stride) : nullptr;
        return D.ex_host ? ((const uint8_t*)D.ex_host + (int64_t)(-slot - 1) * D.ex_stride) : nullptr;
    }
    return D.ex_vram ? ((const uint8_t*)D.ex_vram + (int64_t)li * D.ex_stride) : nullptr;
}

__device__ __forceinline__ float w7a_silu(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));  // §50.1: exact 0-ULP match to tp2_fast_decode::silu_f
}

template <int WT, bool kCoop8 = true>
__device__ __forceinline__ float dot32_nt_coop_1(const uint8_t* __restrict__ row, int64_t sb,
                                                 const float* __restrict__ x,
                                                 const void* __restrict__ sgrid_raw, int lane);

template <int WT, int TB, int kStride, bool kCoop8 = true>
__device__ __forceinline__ void dot32_nt_coop_m(const uint8_t* __restrict__ row, int64_t sb,
                                                const float* __restrict__ xbase,
                                                const int (&slot_t)[TB], unsigned mask,
                                                const void* __restrict__ sgrid_raw,
                                                float (&acc)[TB], int lane);

// ============================================================================
// 2D Multi-Row Gate+Up (`GT == UT == WT`): dim3((kFfn + 15) / 16, maxu), 256 thr
//   - na == 1 (~80% of experts): 2 rows/warp (L1D-hot x, amortized LDS sgrid).
//   - na >= 2: 1 row at a time with weight reuse across active tokens (0 LDS promote).
// ============================================================================
template <typename Spec, int TB, int WT>
__global__ void k_moe_gu_iqn_2d_w7a(IqExDesc D, const float* __restrict__ mixed,
                                    float* __restrict__ hbuf,
                                    const int* __restrict__ uniq_li,
                                    const unsigned* __restrict__ umask,
                                    const int* __restrict__ uslot,
                                    const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn  = Spec::kFfn;
    static constexpr int kTopK = Spec::kTopK;
    static constexpr int kRPW  = 2;  // §50.4 B.4: 2 rows/warp (40 blks/exp on QFN; eliminates kRPW=4 na=7 stragglers!)
    static constexpr bool kSplitGu = (kFfn > 512);
    static constexpr bool kUseCoop = kSplitGu &&
                                     (WT == (int)gx::kT_Q4_K || WT == (int)gx::kT_Q5_K ||
                                      WT == (int)gx::kT_IQ4_XS);
    static_assert((kFfn % (8 * kRPW)) == 0, "k_moe_gu_iqn_2d_w7a requires kFfn % (8*kRPW) == 0");

    __shared__ IqGridSmem<WT> sm;
    __shared__ float s_ag[kSplitGu ? 8 : 1][kSplitGu ? TB : 1];
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    sm.load((int)threadIdx.x);

    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r0   = ((int)blockIdx.x * 8 + wid) * kRPW;
    if (r0 >= kFfn) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;

    const int li = uniq_li[u];
    const uint8_t* ex = iq_ex_base(D, li);
    if (!ex) return;
    const int64_t nbs = kEmbd >> 5;
    const void* sg_ptr = sm.ptr();

    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const float* x0 = mixed + (int64_t)t0 * kEmbd;
        const int j = uslot[u * TB + t0];
        float* hp = hbuf + ((int64_t)t0 * kTopK + j) * kFfn + r0;
        if (lane == 0 && r0 == 0) {
            if (D.ex_hits) atomicAdd(&D.ex_hits[li], 1u);
            if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, 1);
        }
        // Process kRPW rows sequentially per warp: keeps x0 L1D-hot & amortizes LDS sgrid.
        // §50.4 B.4: Split Gate & Up sb-loops on QFN (kSplitGu) so LLVM never interleaves two
        // unrolled dot32_nt bodies -> halves VGPRs (IQ3_S 148->~76, IQ2_S 130->~72 -> 3 WGs/CU!).
#pragma unroll 1
        for (int dr = 0; dr < kRPW; ++dr) {
            const int r = r0 + dr;
            const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
            const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
            if constexpr (kSplitGu) {
                float ag = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32) {
                    if constexpr (kUseCoop) ag += dot32_nt_coop_1<WT>(rg, sb, x0, sg_ptr, lane);
                    else                    ag += dot32_nt_1<WT>(rg, sb, x0, sg_ptr);
                }
                ag = gx::iqmoe::warp_sum(ag);
                float au = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32) {
                    if constexpr (kUseCoop) au += dot32_nt_coop_1<WT>(ru, sb, x0, sg_ptr, lane);
                    else                    au += dot32_nt_1<WT>(ru, sb, x0, sg_ptr);
                }
                au = gx::iqmoe::warp_sum(au);
                if (lane == 0) hp[dr] = w7a_silu(ag) * au;
            } else {
                float ag = 0.0f, au = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32) {
                    ag += dot32_nt_1<WT>(rg, sb, x0, sg_ptr);
                    au += dot32_nt_1<WT>(ru, sb, x0, sg_ptr);
                }
                ag = gx::iqmoe::warp_sum(ag);
                au = gx::iqmoe::warp_sum(au);
                if (lane == 0) hp[dr] = w7a_silu(ag) * au;
            }
        }
        return;
    }

    if constexpr (kUseCoop) {
        int t_idx[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) t_idx[t] = t;
        if (lane == 0 && r0 == 0) {
            const unsigned c = (unsigned)__popc(mask);
            if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
            if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
        }
#pragma unroll 1
        for (int dr = 0; dr < kRPW; ++dr) {
            const int r = r0 + dr;
            {
                const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
                float ag[TB];
#pragma unroll
                for (int t = 0; t < TB; ++t) ag[t] = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32)
                    dot32_nt_coop_m<WT, TB, kEmbd>(rg, sb, mixed, t_idx, mask, sg_ptr, ag, lane);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float vg = gx::iqmoe::warp_sum(ag[t]);
                    if (lane == 0) s_ag[wid][t] = w7a_silu(vg);
                }
            }
            {
                const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
                float au[TB];
#pragma unroll
                for (int t = 0; t < TB; ++t) au[t] = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32)
                    dot32_nt_coop_m<WT, TB, kEmbd>(ru, sb, mixed, t_idx, mask, sg_ptr, au, lane);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float vu = gx::iqmoe::warp_sum(au[t]);
                    if (lane == 0) {
                        const int j = uslot[u * TB + t];
                        hbuf[((int64_t)t * kTopK + j) * kFfn + r] = s_ag[wid][t] * vu;
                    }
                }
            }
        }
        return;
    }

    if constexpr (kSplitGu) {
        if (lane == 0 && r0 == 0) {
            const unsigned c = (unsigned)__popc(mask);
            if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
            if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
        }
#pragma unroll 1
        for (int dr = 0; dr < kRPW; ++dr) {
            const int r = r0 + dr;
            {
                const float* xp[TB];
#pragma unroll
                for (int t = 0; t < TB; ++t) xp[t] = mixed + (int64_t)t * kEmbd;
                const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
                float ag[TB];
#pragma unroll
                for (int t = 0; t < TB; ++t) ag[t] = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32)
                    dot32_nt_m<WT, TB>(rg, sb, xp, mask, sg_ptr, ag);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float vg = gx::iqmoe::warp_sum(ag[t]);
                    if (lane == 0) s_ag[wid][t] = w7a_silu(vg);
                }
            }
            {
                const float* xp[TB];
#pragma unroll
                for (int t = 0; t < TB; ++t) xp[t] = mixed + (int64_t)t * kEmbd;
                const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
                float au[TB];
#pragma unroll
                for (int t = 0; t < TB; ++t) au[t] = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32)
                    dot32_nt_m<WT, TB>(ru, sb, xp, mask, sg_ptr, au);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float vu = gx::iqmoe::warp_sum(au[t]);
                    if (lane == 0) {
                        const int j = uslot[u * TB + t];
                        hbuf[((int64_t)t * kTopK + j) * kFfn + r] = s_ag[wid][t] * vu;
                    }
                }
            }
        }
        return;
    }

    const float* xp[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) xp[t] = mixed + (int64_t)t * kEmbd;

#pragma unroll 1
    for (int dr = 0; dr < kRPW; ++dr) {
        const int r = r0 + dr;
        const uint8_t* rg = ex + (int64_t)r * D.ex_rbg;
        const uint8_t* ru = ex + D.ex_gb + (int64_t)r * D.ex_rbu;
        float ag[TB], au[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }
        for (int64_t sb = lane; sb < nbs; sb += 32) {
            dot32_nt_m<WT, TB>(rg, sb, xp, mask, sg_ptr, ag);
            dot32_nt_m<WT, TB>(ru, sb, xp, mask, sg_ptr, au);
        }
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            if (!((mask >> t) & 1u)) continue;
            ag[t] = gx::iqmoe::warp_sum(ag[t]);
            au[t] = gx::iqmoe::warp_sum(au[t]);
        }
        if (lane == 0) {
            if (r == 0) {
                const unsigned c = (unsigned)__popc(mask);
                if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const int j = uslot[u * TB + t];
                hbuf[((int64_t)t * kTopK + j) * kFfn + r] = w7a_silu(ag[t]) * au[t];
            }
        }
    }
}

// ============================================================================
// 2D Multi-Row Down writing down_part: dim3((kEmbd + 31) / 32, maxu), 256 thr
//   - When Spec::kFfn <= 512 (Qwen4-35B-A3B, nbs = 16): 16-lane half-warps give
//     100% active lanes (2x parallelism vs 32-lane idle upper half) with 0-ULP
//     bit-exactness to 32-lane warp_sum!
//   - When Spec::kFfn > 512 (QFN, nbs = 20): 32-lane warp_sum across 4 rows/warp.
// ============================================================================
template <typename Spec, int TB, int WT>
__global__ void k_moe_down_iqn_2d_w7a(IqExDesc D, const float* __restrict__ hbuf,
                                      float* __restrict__ down_part,
                                      const int* __restrict__ uniq_li,
                                      const unsigned* __restrict__ umask,
                                      const int* __restrict__ uslot,
                                      const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn  = Spec::kFfn;
    static constexpr int kTopK = Spec::kTopK;
    static constexpr int64_t kNbs = kFfn >> 5;
    static_assert((kEmbd % 32) == 0, "k_moe_down_iqn_2d_w7a requires kEmbd % 32 == 0");

    __shared__ IqGridSmem<WT> sm;
    const int u = (int)blockIdx.y;
    if (u >= *ucount) return;
    sm.load((int)threadIdx.x);

    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int r0   = ((int)blockIdx.x * 8 + wid) * 4;
    if (r0 >= kEmbd) return;
    const unsigned mask = umask[u];
    if (mask == 0u) return;

    const int li = uniq_li[u];
    const uint8_t* ex = iq_ex_base(D, li);
    if (!ex) return;
    const uint8_t* base = ex + D.ex_gb + D.ex_ub;
    const void* sg_ptr = sm.ptr();

    // ~80% of experts hit 1 single token: 4 rows/warp sharing L1-hot hbuf!
    if ((mask & (mask - 1u)) == 0u) {
        const int t0 = __ffs((int)mask) - 1;
        const int j0 = uslot[u * TB + t0];
        const float* h0 = hbuf + ((int64_t)t0 * kTopK + j0) * kFfn;
        if constexpr (kNbs <= 32) {
            // 16-lane half-warps: hw=0 handles (r0, r0+1), hw=1 handles (r0+2, r0+3).
            // For 16 < kNbs <= 32 (QFN kNbs=20): sb=hl then sb=hl+16 matches 32-lane warp_sum
            // xor-16 -> xor-8..1 reduction to the exact 0-ULP bit while 2x-ing active lanes!
            const int hw = lane >> 4;
            const int hl = lane & 15;
            const int rbase = r0 + hw * 2;
            float* dp = down_part + ((size_t)t0 * kTopK + j0) * kEmbd + rbase;
#pragma unroll 1
            for (int dr = 0; dr < 2; ++dr) {
                const uint8_t* rd = base + (int64_t)(rbase + dr) * D.ex_rbd;
                float a = 0.0f;
                if constexpr (kNbs <= 16) {
                    a = (hl < kNbs) ? dot32_nt_1<WT>(rd, hl, h0, sg_ptr) : 0.0f;
                } else {
#pragma unroll 1
                    for (int64_t sb = hl; sb < kNbs; sb += 16)
                        a += dot32_nt_1<WT>(rd, sb, h0, sg_ptr);
                }
                a = warp_sum_16(a);
                if (hl == 0) dp[dr] = a;
            }
        } else {
            float* dp = down_part + ((size_t)t0 * kTopK + j0) * kEmbd + r0;
#pragma unroll 1
            for (int dr = 0; dr < 4; ++dr) {
                const uint8_t* rd = base + (int64_t)(r0 + dr) * D.ex_rbd;
                float a = 0.0f;
                for (int64_t sb = lane; sb < kNbs; sb += 32)
                    a += dot32_nt_1<WT>(rd, sb, h0, sg_ptr);
                a = gx::iqmoe::warp_sum(a);
                if (lane == 0) dp[dr] = a;
            }
        }
        return;
    }

    // Multi-token path: 1 row per half-warp (kNbs <= 16) or per warp (kNbs > 16).
    const float* hp[TB];
    int slot_t[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const int j = ((mask >> t) & 1u) ? uslot[u * TB + t] : 0;
        slot_t[t] = j;
        hp[t] = hbuf + ((int64_t)t * kTopK + j) * kFfn;
    }

    if constexpr (kNbs <= 32) {
        const int hw = lane >> 4;
        const int hl = lane & 15;
#pragma unroll 1
        for (int dr = 0; dr < 2; ++dr) {
            const int r = r0 + hw * 2 + dr;
            const uint8_t* rd = base + (int64_t)r * D.ex_rbd;
            float a[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) a[t] = 0.0f;
            if constexpr (kNbs <= 16) {
                if (hl < kNbs) dot32_nt_m<WT, TB>(rd, hl, hp, mask, sg_ptr, a);
            } else {
#pragma unroll 1
                for (int64_t sb = hl; sb < kNbs; sb += 16)
                    dot32_nt_m<WT, TB>(rd, sb, hp, mask, sg_ptr, a);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float vr = warp_sum_16(a[t]);
                if (hl == 0) down_part[((size_t)t * kTopK + slot_t[t]) * kEmbd + r] = vr;
            }
        }
    } else {
#pragma unroll 1
        for (int dr = 0; dr < 4; ++dr) {
            const int r = r0 + dr;
            const uint8_t* rd = base + (int64_t)r * D.ex_rbd;
            float a[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) a[t] = 0.0f;
            for (int64_t sb = lane; sb < kNbs; sb += 32)
                dot32_nt_m<WT, TB>(rd, sb, hp, mask, sg_ptr, a);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float vr = gx::iqmoe::warp_sum(a[t]);
                if (lane == 0) down_part[((size_t)t * kTopK + slot_t[t]) * kEmbd + r] = vr;
            }
        }
    }
}

// ============================================================================
// §50.4 Phase B.2: Cooperative 8-lane (256-weight superblock) & 2-lane (Q2_0)
// zero-overfetch NT loaders + zero-atomic 192-block persistent QFN MoE kernels.
//   - Eliminates 2x-4.5x redundant NT global loads on IQ3_S, IQ2_S, IQ3_XXS,
//     IQ4_XS, Q4_K, Q5_K, and Q2_0 (exact block-size bytes fetched, 0-ULP!).
//   - Eliminates ~200,000+ empty WGs/win & ~48,000 redundant LDS codebook loads.
//   - Splits GU na>=2 gate/up loops via 256-B intra-warp LDS s_ag[8][TB] and
//     removes 16-VGPR xp[TB] array -> cuts IQ3_S below 128 VGPR (2 WGs/CU, 0 spills!).
// ============================================================================

template <int WT, bool kCoop8>
__device__ __forceinline__ float dot32_nt_coop_1(const uint8_t* __restrict__ row, int64_t sb,
                                                 const float* __restrict__ x,
                                                 const void* __restrict__ sgrid_raw, int lane) {
    const float* xv = x + (sb << 5);
    float acc = 0.0f;
    if constexpr (kCoop8 && WT == (int)gx::kT_IQ3_S) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int g8 = lane & ~7;
        const int ib = lane & 7;
        const int half = ib & 1;
        const uint32_t odd = (uint32_t)(((uintptr_t)blk >> 1) & 1u);
        const uint8_t* p4 = blk + (odd << 1);
        const uint2 q2 = iq_ld64_nt_a4(p4 + 8 * ib);
        const uint32_t s1 = iq_ld32_nt_a4(p4 + 72 + 4 * ib);
        uint32_t tw = 0u;
        if (ib == 0)      tw = odd ? (uint32_t)iq_ld16_nt(blk) : iq_ld32_nt_a4(blk + 64);
        else if (ib == 1) tw = odd ? iq_ld32_nt_a4(blk + 66)   : iq_ld32_nt_a4(blk + 68);
        else if (ib == 2) tw = odd ? iq_ld32_nt_a4(blk + 70)   : iq_ld32_nt_a4(blk + 104);
        else if (ib == 3) tw = odd ? iq_ld32_nt_a4(blk + 106)  : (uint32_t)iq_ld16_nt(blk + 108);
        const uint32_t q2x_0 = __shfl(q2.x, g8);
        const uint32_t q_sh  = __shfl(q2.x, g8 + ((ib + 1) & 7));
        const uint32_t s1_0  = __shfl(s1, g8);
        const uint32_t s_sh  = __shfl(s1, g8 + ((ib + 1) & 7));
        const uint32_t t0    = __shfl(tw, g8 + 0);
        const uint32_t t1    = __shfl(tw, g8 + 1);
        const uint32_t t2    = __shfl(tw, g8 + 2);
        const uint32_t t3    = __shfl(tw, g8 + 3);
        const float d = gx::iqmoe::iq_h2f((uint16_t)((odd ? t0 : q2x_0) & 0xFFFFu));
        const uint32_t qnx = (ib < 7) ? q_sh : t0;
        const uint32_t qlo = odd ? q2.x : ((q2.x >> 16) | (q2.y << 16));
        const uint32_t qhi = odd ? q2.y : ((q2.y >> 16) | (qnx << 16));
        const uint64_t qs8 = (uint64_t)qlo | ((uint64_t)qhi << 32);
        const uint32_t qhw0 = odd ? t1 : ((t0 >> 16) | (t1 << 16));
        const uint32_t qhw1 = odd ? t2 : ((t1 >> 16) | (s1_0 << 16));
        const uint32_t qhb = (((ib < 4) ? qhw0 : qhw1) >> (8 * (ib & 3))) & 0xFFu;
        const uint32_t snx = (ib < 7) ? s_sh : t2;
        const uint32_t sg4 = odd ? s1 : ((s1 >> 16) | (snx << 16));
        const uint32_t scw = odd ? t3 : ((t2 >> 16) | (t3 << 16));
        const uint32_t scb = (scw >> (8 * (ib >> 1))) & 0xFFu;
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t i1 = (qpair & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (qpair >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = sgrid ? sgrid[i1 & 511u] : gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = sgrid ? sgrid[i2 & 511u] : gxiq::iq3s_grid[i2 & 511u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
                acc = fmaf(db, w1 * xx[j], acc);
                acc = fmaf(db, w2 * xx[j + 4], acc);
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_IQ2_S) {
        const uint64_t* sgrid = (const uint64_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int g8 = lane & ~7;
        const int ib = lane & 7;
        const uint32_t odd = (uint32_t)(((uintptr_t)blk >> 1) & 1u);
        const uint8_t* p4 = blk + (odd << 1);
        const uint32_t w0 = iq_ld32_nt_a4(p4 + 4 * ib);
        const uint32_t w1 = iq_ld32_nt_a4(p4 + 32 + 4 * ib);
        const uint32_t w2 = (ib < 4) ? iq_ld32_nt_a4(p4 + 64 + 4 * ib) : 0u;
        const uint32_t tl = (ib == 0) ? (uint32_t)iq_ld16_nt(odd ? blk : (blk + 80)) : 0u;
        const uint32_t w0_0  = __shfl(w0, g8);
        const uint32_t w0_sh = __shfl(w0, g8 + ((ib + 1) & 7));
        const uint32_t w1_0  = __shfl(w1, g8);
        const uint32_t w1_sh = __shfl(w1, g8 + ((ib + 1) & 7));
        const uint32_t w2_0  = __shfl(w2, g8 + 0);
        const uint32_t w2_1  = __shfl(w2, g8 + 1);
        const uint32_t w2_2  = __shfl(w2, g8 + 2);
        const uint32_t w2_3  = __shfl(w2, g8 + 3);
        const uint32_t tl_0  = __shfl(tl, g8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)((odd ? tl_0 : w0_0) & 0xFFFFu));
        const uint32_t w0_nx = (ib < 7) ? w0_sh : w1_0;
        const uint32_t w1_nx = (ib < 7) ? w1_sh : w2_0;
        const uint32_t qs4 = odd ? w0 : ((w0 >> 16) | (w0_nx << 16));
        const uint32_t sg4 = odd ? w1 : ((w1 >> 16) | (w1_nx << 16));
        const uint32_t qhlo = odd ? w2_0 : ((w2_0 >> 16) | (w2_1 << 16));
        const uint32_t qhhi = odd ? w2_1 : ((w2_1 >> 16) | (w2_2 << 16));
        const uint32_t sclo = odd ? w2_2 : ((w2_2 >> 16) | (w2_3 << 16));
        const uint32_t schi = odd ? w2_3 : ((w2_3 >> 16) | (tl_0 << 16));
        const uint32_t qhb = (((ib < 4) ? qhlo : qhhi) >> (8 * (ib & 3))) & 0xFFu;
        const uint32_t scb = (((ib < 4) ? sclo : schi) >> (8 * (ib & 3))) & 0xFFu;
        const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g  = sgrid ? sgrid[gi & 1023u] : gxiq::iq2s_grid[gi & 1023u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw0 = iq2_swar_neg((uint32_t)g, sg & 0x0Fu);
            const uint32_t sw1 = iq2_swar_neg((uint32_t)(g >> 32), sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw0 >> (8 * j));
                acc = fmaf(dl, w * xx[j], acc);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw1 >> (8 * j));
                acc = fmaf(dl, w * xx[j + 4], acc);
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_IQ3_XXS) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int g8 = lane & ~7;
        const int ib = lane & 7;
        const uint32_t odd = (uint32_t)(((uintptr_t)blk >> 1) & 1u);
        const uint8_t* p4 = blk + (odd << 1);
        const uint2 q2 = iq_ld64_nt_a4(p4 + 8 * ib);
        const uint32_t a1 = iq_ld32_nt_a4(p4 + 64 + 4 * ib);
        const uint32_t tl = (ib == 0) ? (uint32_t)iq_ld16_nt(odd ? blk : (blk + 96)) : 0u;
        const uint32_t q2x_0 = __shfl(q2.x, g8);
        const uint32_t q_sh  = __shfl(q2.x, g8 + ((ib + 1) & 7));
        const uint32_t a1_0  = __shfl(a1, g8);
        const uint32_t a_sh  = __shfl(a1, g8 + ((ib + 1) & 7));
        const uint32_t tl_0  = __shfl(tl, g8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)((odd ? tl_0 : q2x_0) & 0xFFFFu));
        const uint32_t qnx = (ib < 7) ? q_sh : a1_0;
        const uint32_t qlo = odd ? q2.x : ((q2.x >> 16) | (q2.y << 16));
        const uint32_t qhi = odd ? q2.y : ((q2.y >> 16) | (qnx << 16));
        const uint64_t qs8 = (uint64_t)qlo | ((uint64_t)qhi << 32);
        const uint32_t anx = (ib < 7) ? a_sh : tl_0;
        const uint32_t aux32 = odd ? a1 : ((a1 >> 16) | (anx << 16));
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (uint32_t)gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t g1 = sgrid ? sgrid[qpair & 0xFFu] : gxiq::iq3xxs_grid[qpair & 0xFFu];
            const uint32_t g2 = sgrid ? sgrid[qpair >> 8]    : gxiq::iq3xxs_grid[qpair >> 8];
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
                acc = fmaf(db, w1 * xx[j], acc);
                acc = fmaf(db, w2 * xx[j + 4], acc);
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int g8 = lane & ~7;
        const int ib = lane & 7;
        const uint2 h0 = (ib == 0) ? iq_ld64_nt_a4(blk) : make_uint2(0u, 0u);
        const uint32_t hx = __shfl(h0.x, g8);
        const uint32_t hy = __shfl(h0.y, g8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hx & 0xFFFFu));
        const uint32_t scales_h = hx >> 16;
        const uint32_t scl = (hy >> (8 * (ib >> 1))) & 0xFFu;
        const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint4 qs4 = iq_ld128_nt_a4(blk + 8 + 16 * ib);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4  = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t v0 = (int8_t)(wlo >> (8 * k));
                const int8_t v1 = (int8_t)(whi >> (8 * k));
                acc = fmaf(dl * (float)v0, xv[j0 + k], acc);
                acc = fmaf(dl * (float)v1, xv[j0 + k + 16], acc);
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int g8  = lane & ~7;
        const int ib  = lane & 7;
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const uint4 h0 = (ib == 0) ? iq_ld128_nt_a4(blk) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t hx = __shfl(h0.x, g8);
        const uint32_t hy = __shfl(h0.y, g8);
        const uint32_t hz = __shfl(h0.z, g8);
        const uint32_t hw = __shfl(h0.w, g8);
        const float d    = gx::iqmoe::iq_h2f((uint16_t)(hx & 0xFFFFu));
        const float dmin = gx::iqmoe::iq_h2f((uint16_t)(hx >> 16));
        const int k4 = ib & 3;
        const uint32_t sc = (ib < 4)
            ? ((hy >> (8 * k4)) & 63u)
            : (((hw >> (8 * k4)) & 0x0Fu) | ((((hy >> (8 * k4)) >> 6) & 3u) << 4));
        const uint32_t m = (ib < 4)
            ? ((hz >> (8 * k4)) & 63u)
            : ((((hw >> (8 * k4)) >> 4) & 0x0Fu) | ((((hz >> (8 * k4)) >> 6) & 3u) << 4));
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        // Each even/odd lane loads 16 B (total 32 B once!) and exchanges via 1-cycle shfl_xor(1).
        const uint4 mq = iq_ld128_nt_a4(blk + 16 + j64 * 32 + sub * 16);
        const uint4 pq = make_uint4(__shfl_xor(mq.x, 1), __shfl_xor(mq.y, 1),
                                    __shfl_xor(mq.z, 1), __shfl_xor(mq.w, 1));
        const uint4 q0 = sub ? pq : mq;
        const uint4 q1 = sub ? mq : pq;
        const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t nibs = sub ? ((qw[g] >> 4) & 0x0F0F0F0Fu) : (qw[g] & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qq = (int)((nibs >> (8 * k)) & 0x0Fu);
                acc = fmaf(d1 * (float)qq - m1, xv[j0 + k], acc);
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int g8  = lane & ~7;
        const int ib  = lane & 7;
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const uint4 h0 = (ib == 0) ? iq_ld128_nt_a4(blk) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t hx = __shfl(h0.x, g8);
        const uint32_t hy = __shfl(h0.y, g8);
        const uint32_t hz = __shfl(h0.z, g8);
        const uint32_t hw = __shfl(h0.w, g8);
        const float d    = gx::iqmoe::iq_h2f((uint16_t)(hx & 0xFFFFu));
        const float dmin = gx::iqmoe::iq_h2f((uint16_t)(hx >> 16));
        const int k4 = ib & 3;
        const uint32_t sc = (ib < 4)
            ? ((hy >> (8 * k4)) & 63u)
            : (((hw >> (8 * k4)) & 0x0Fu) | ((((hy >> (8 * k4)) >> 6) & 3u) << 4));
        const uint32_t m = (ib < 4)
            ? ((hz >> (8 * k4)) & 63u)
            : ((((hw >> (8 * k4)) >> 4) & 0x0Fu) | ((((hz >> (8 * k4)) >> 6) & 3u) << 4));
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint32_t qh_mine = iq_ld32_nt_a4(blk + 16 + ib * 4);
        const uint4 ml = iq_ld128_nt_a4(blk + 48 + j64 * 32 + sub * 16);
        const uint4 pl = make_uint4(__shfl_xor(ml.x, 1), __shfl_xor(ml.y, 1),
                                    __shfl_xor(ml.z, 1), __shfl_xor(ml.w, 1));
        const uint4 l0 = sub ? pl : ml;
        const uint4 l1 = sub ? ml : pl;
        const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const uint32_t u = 1u << ib;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t qh4 = __shfl(qh_mine, g8 + g);
            const uint32_t ql4 = lw[g];
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const int hi = (qhb & u) ? 16 : 0;
                const int qq = (sub ? (int)(qlb >> 4) : (int)(qlb & 0x0Fu)) + hi;
                acc = fmaf(d1 * (float)qq - m1, xv[j0 + k], acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q2_0) {
        // 2-lane cooperative loader (even loads exact 18 B, shfl_xor(1) delivers d + hi 8 B to odd).
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        uint16_t dh16 = 0;
        uint4 qs4 = make_uint4(0u, 0u, 0u, 0u);
        if (!half) iq_ld18_nt(blk, dh16, qs4);
        const uint32_t dh_p = __shfl_xor((uint32_t)dh16, 1);
        const uint32_t rz   = __shfl_xor(qs4.z, 1);
        const uint32_t rw   = __shfl_xor(qs4.w, 1);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(half ? dh_p : (uint32_t)dh16));
        const uint64_t qs8 = half ? ((uint64_t)rz | ((uint64_t)rw << 32))
                                  : ((uint64_t)qs4.x | ((uint64_t)qs4.y << 32));
#pragma unroll 4
        for (int b = 0; b < 8; ++b) {
            const uint32_t qb = (uint32_t)((qs8 >> (8 * b)) & 0xFFu);
            const uint32_t codes =
                (qb & 0x03u) |
                (((qb >> 2) & 0x03u) << 8) |
                (((qb >> 4) & 0x03u) << 16) |
                (((qb >> 6) & 0x03u) << 24);
            const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
            const int j0 = 4 * b;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t qv = (int8_t)(w4 >> (8 * k));
                acc = fmaf(d * (float)qv, xv[j0 + k], acc);
            }
        }
    } else {
        acc = dot32_nt_1<WT>(row, sb, x, sgrid_raw);
    }
    return acc;
}

template <int WT, int TB, int kStride, bool kCoop8>
__device__ __forceinline__ void dot32_nt_coop_m(const uint8_t* __restrict__ row, int64_t sb,
                                                const float* __restrict__ xbase,
                                                const int (&slot_t)[TB], unsigned mask,
                                                const void* __restrict__ sgrid_raw,
                                                float (&acc)[TB], int lane) {
    const int64_t xoff = sb << 5;
    float sub[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) sub[t] = 0.0f;
    auto xat = [&](int t, int k) -> float {
        return xbase[(int64_t)slot_t[t] * kStride + xoff + k];
    };

    if constexpr (kCoop8 && WT == (int)gx::kT_IQ3_S) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int g8 = lane & ~7;
        const int ib = lane & 7;
        const int half = ib & 1;
        const uint32_t odd = (uint32_t)(((uintptr_t)blk >> 1) & 1u);
        const uint8_t* p4 = blk + (odd << 1);
        const uint2 q2 = iq_ld64_nt_a4(p4 + 8 * ib);
        const uint32_t s1 = iq_ld32_nt_a4(p4 + 72 + 4 * ib);
        uint32_t tw = 0u;
        if (ib == 0)      tw = odd ? (uint32_t)iq_ld16_nt(blk) : iq_ld32_nt_a4(blk + 64);
        else if (ib == 1) tw = odd ? iq_ld32_nt_a4(blk + 66)   : iq_ld32_nt_a4(blk + 68);
        else if (ib == 2) tw = odd ? iq_ld32_nt_a4(blk + 70)   : iq_ld32_nt_a4(blk + 104);
        else if (ib == 3) tw = odd ? iq_ld32_nt_a4(blk + 106)  : (uint32_t)iq_ld16_nt(blk + 108);
        const uint32_t q2x_0 = __shfl(q2.x, g8);
        const uint32_t q_sh  = __shfl(q2.x, g8 + ((ib + 1) & 7));
        const uint32_t s1_0  = __shfl(s1, g8);
        const uint32_t s_sh  = __shfl(s1, g8 + ((ib + 1) & 7));
        const uint32_t t0    = __shfl(tw, g8 + 0);
        const uint32_t t1    = __shfl(tw, g8 + 1);
        const uint32_t t2    = __shfl(tw, g8 + 2);
        const uint32_t t3    = __shfl(tw, g8 + 3);
        const float d = gx::iqmoe::iq_h2f((uint16_t)((odd ? t0 : q2x_0) & 0xFFFFu));
        const uint32_t qnx = (ib < 7) ? q_sh : t0;
        const uint32_t qlo = odd ? q2.x : ((q2.x >> 16) | (q2.y << 16));
        const uint32_t qhi = odd ? q2.y : ((q2.y >> 16) | (qnx << 16));
        const uint64_t qs8 = (uint64_t)qlo | ((uint64_t)qhi << 32);
        const uint32_t qhw0 = odd ? t1 : ((t0 >> 16) | (t1 << 16));
        const uint32_t qhw1 = odd ? t2 : ((t1 >> 16) | (s1_0 << 16));
        const uint32_t qhb = (((ib < 4) ? qhw0 : qhw1) >> (8 * (ib & 3))) & 0xFFu;
        const uint32_t snx = (ib < 7) ? s_sh : t2;
        const uint32_t sg4 = odd ? s1 : ((s1 >> 16) | (snx << 16));
        const uint32_t scw = odd ? t3 : ((t2 >> 16) | (t3 << 16));
        const uint32_t scb = (scw >> (8 * (ib >> 1))) & 0xFFu;
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t i1 = (qpair & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (qpair >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = sgrid ? sgrid[i1 & 511u] : gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = sgrid ? sgrid[i2 & 511u] : gxiq::iq3s_grid[i2 & 511u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(db, w1 * xat(t, 8 * l + j), sub[t]);
                    sub[t] = fmaf(db, w2 * xat(t, 8 * l + j + 4), sub[t]);
                }
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_IQ2_S) {
        const uint64_t* sgrid = (const uint64_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int g8 = lane & ~7;
        const int ib = lane & 7;
        const uint32_t odd = (uint32_t)(((uintptr_t)blk >> 1) & 1u);
        const uint8_t* p4 = blk + (odd << 1);
        const uint32_t w0 = iq_ld32_nt_a4(p4 + 4 * ib);
        const uint32_t w1 = iq_ld32_nt_a4(p4 + 32 + 4 * ib);
        const uint32_t w2 = (ib < 4) ? iq_ld32_nt_a4(p4 + 64 + 4 * ib) : 0u;
        const uint32_t tl = (ib == 0) ? (uint32_t)iq_ld16_nt(odd ? blk : (blk + 80)) : 0u;
        const uint32_t w0_0  = __shfl(w0, g8);
        const uint32_t w0_sh = __shfl(w0, g8 + ((ib + 1) & 7));
        const uint32_t w1_0  = __shfl(w1, g8);
        const uint32_t w1_sh = __shfl(w1, g8 + ((ib + 1) & 7));
        const uint32_t w2_0  = __shfl(w2, g8 + 0);
        const uint32_t w2_1  = __shfl(w2, g8 + 1);
        const uint32_t w2_2  = __shfl(w2, g8 + 2);
        const uint32_t w2_3  = __shfl(w2, g8 + 3);
        const uint32_t tl_0  = __shfl(tl, g8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)((odd ? tl_0 : w0_0) & 0xFFFFu));
        const uint32_t w0_nx = (ib < 7) ? w0_sh : w1_0;
        const uint32_t w1_nx = (ib < 7) ? w1_sh : w2_0;
        const uint32_t qs4 = odd ? w0 : ((w0 >> 16) | (w0_nx << 16));
        const uint32_t sg4 = odd ? w1 : ((w1 >> 16) | (w1_nx << 16));
        const uint32_t qhlo = odd ? w2_0 : ((w2_0 >> 16) | (w2_1 << 16));
        const uint32_t qhhi = odd ? w2_1 : ((w2_1 >> 16) | (w2_2 << 16));
        const uint32_t sclo = odd ? w2_2 : ((w2_2 >> 16) | (w2_3 << 16));
        const uint32_t schi = odd ? w2_3 : ((w2_3 >> 16) | (tl_0 << 16));
        const uint32_t qhb = (((ib < 4) ? qhlo : qhhi) >> (8 * (ib & 3))) & 0xFFu;
        const uint32_t scb = (((ib < 4) ? sclo : schi) >> (8 * (ib & 3))) & 0xFFu;
        const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g  = sgrid ? sgrid[gi & 1023u] : gxiq::iq2s_grid[gi & 1023u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw0 = iq2_swar_neg((uint32_t)g, sg & 0x0Fu);
            const uint32_t sw1 = iq2_swar_neg((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw0 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(dl, w * xat(t, 8 * l + j), sub[t]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw1 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(dl, w * xat(t, 8 * l + j + 4), sub[t]);
                }
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_IQ3_XXS) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int g8 = lane & ~7;
        const int ib = lane & 7;
        const uint32_t odd = (uint32_t)(((uintptr_t)blk >> 1) & 1u);
        const uint8_t* p4 = blk + (odd << 1);
        const uint2 q2 = iq_ld64_nt_a4(p4 + 8 * ib);
        const uint32_t a1 = iq_ld32_nt_a4(p4 + 64 + 4 * ib);
        const uint32_t tl = (ib == 0) ? (uint32_t)iq_ld16_nt(odd ? blk : (blk + 96)) : 0u;
        const uint32_t q2x_0 = __shfl(q2.x, g8);
        const uint32_t q_sh  = __shfl(q2.x, g8 + ((ib + 1) & 7));
        const uint32_t a1_0  = __shfl(a1, g8);
        const uint32_t a_sh  = __shfl(a1, g8 + ((ib + 1) & 7));
        const uint32_t tl_0  = __shfl(tl, g8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)((odd ? tl_0 : q2x_0) & 0xFFFFu));
        const uint32_t qnx = (ib < 7) ? q_sh : a1_0;
        const uint32_t qlo = odd ? q2.x : ((q2.x >> 16) | (q2.y << 16));
        const uint32_t qhi = odd ? q2.y : ((q2.y >> 16) | (qnx << 16));
        const uint64_t qs8 = (uint64_t)qlo | ((uint64_t)qhi << 32);
        const uint32_t anx = (ib < 7) ? a_sh : tl_0;
        const uint32_t aux32 = odd ? a1 : ((a1 >> 16) | (anx << 16));
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (uint32_t)gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t g1 = sgrid ? sgrid[qpair & 0xFFu] : gxiq::iq3xxs_grid[qpair & 0xFFu];
            const uint32_t g2 = sgrid ? sgrid[qpair >> 8]    : gxiq::iq3xxs_grid[qpair >> 8];
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(db, w1 * xat(t, 8 * l + j), sub[t]);
                    sub[t] = fmaf(db, w2 * xat(t, 8 * l + j + 4), sub[t]);
                }
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int g8 = lane & ~7;
        const int ib = lane & 7;
        const uint2 h0 = (ib == 0) ? iq_ld64_nt_a4(blk) : make_uint2(0u, 0u);
        const uint32_t hx = __shfl(h0.x, g8);
        const uint32_t hy = __shfl(h0.y, g8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hx & 0xFFFFu));
        const uint32_t scales_h = hx >> 16;
        const uint32_t scl = (hy >> (8 * (ib >> 1))) & 0xFFu;
        const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint4 qs4 = iq_ld128_nt_a4(blk + 8 + 16 * ib);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4  = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = dl * (float)(int8_t)(wlo >> (8 * k));
                const float w1 = dl * (float)(int8_t)(whi >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xat(t, j0 + k), sub[t]);
                    sub[t] = fmaf(w1, xat(t, j0 + k + 16), sub[t]);
                }
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int g8  = lane & ~7;
        const int ib  = lane & 7;
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const uint4 h0 = (ib == 0) ? iq_ld128_nt_a4(blk) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t hx = __shfl(h0.x, g8);
        const uint32_t hy = __shfl(h0.y, g8);
        const uint32_t hz = __shfl(h0.z, g8);
        const uint32_t hw = __shfl(h0.w, g8);
        const float d    = gx::iqmoe::iq_h2f((uint16_t)(hx & 0xFFFFu));
        const float dmin = gx::iqmoe::iq_h2f((uint16_t)(hx >> 16));
        const int k4 = ib & 3;
        const uint32_t sc = (ib < 4)
            ? ((hy >> (8 * k4)) & 63u)
            : (((hw >> (8 * k4)) & 0x0Fu) | ((((hy >> (8 * k4)) >> 6) & 3u) << 4));
        const uint32_t m = (ib < 4)
            ? ((hz >> (8 * k4)) & 63u)
            : ((((hw >> (8 * k4)) >> 4) & 0x0Fu) | ((((hz >> (8 * k4)) >> 6) & 3u) << 4));
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint4 mq = iq_ld128_nt_a4(blk + 16 + j64 * 32 + sub_hi * 16);
        const uint4 pq = make_uint4(__shfl_xor(mq.x, 1), __shfl_xor(mq.y, 1),
                                    __shfl_xor(mq.z, 1), __shfl_xor(mq.w, 1));
        const uint4 q0 = sub_hi ? pq : mq;
        const uint4 q1 = sub_hi ? mq : pq;
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = (g & 4) ? ((g & 2) ? ((g & 1) ? q1.w : q1.z) : ((g & 1) ? q1.y : q1.x))
                                        : ((g & 2) ? ((g & 1) ? q0.w : q0.z) : ((g & 1) ? q0.y : q0.x));
            const uint32_t nibs = sub_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d1 * (float)((nibs >> (8 * k)) & 0x0Fu) - m1;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xat(t, j0 + k), sub[t]);
                }
            }
        }
    } else if constexpr (kCoop8 && WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int g8  = lane & ~7;
        const int ib  = lane & 7;
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const uint4 h0 = (ib == 0) ? iq_ld128_nt_a4(blk) : make_uint4(0u, 0u, 0u, 0u);
        const uint32_t hx = __shfl(h0.x, g8);
        const uint32_t hy = __shfl(h0.y, g8);
        const uint32_t hz = __shfl(h0.z, g8);
        const uint32_t hw = __shfl(h0.w, g8);
        const float d    = gx::iqmoe::iq_h2f((uint16_t)(hx & 0xFFFFu));
        const float dmin = gx::iqmoe::iq_h2f((uint16_t)(hx >> 16));
        const int k4 = ib & 3;
        const uint32_t sc = (ib < 4)
            ? ((hy >> (8 * k4)) & 63u)
            : (((hw >> (8 * k4)) & 0x0Fu) | ((((hy >> (8 * k4)) >> 6) & 3u) << 4));
        const uint32_t m = (ib < 4)
            ? ((hz >> (8 * k4)) & 63u)
            : ((((hw >> (8 * k4)) >> 4) & 0x0Fu) | ((((hz >> (8 * k4)) >> 6) & 3u) << 4));
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint32_t qh_mine = iq_ld32_nt_a4(blk + 16 + ib * 4);
        const uint4 ml = iq_ld128_nt_a4(blk + 48 + j64 * 32 + sub_hi * 16);
        const uint4 pl = make_uint4(__shfl_xor(ml.x, 1), __shfl_xor(ml.y, 1),
                                    __shfl_xor(ml.z, 1), __shfl_xor(ml.w, 1));
        const uint4 l0 = sub_hi ? pl : ml;
        const uint4 l1 = sub_hi ? ml : pl;
        const uint32_t u = 1u << ib;
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t qh4 = __shfl(qh_mine, g8 + g);
            const uint32_t ql4 = (g & 4) ? ((g & 2) ? ((g & 1) ? l1.w : l1.z) : ((g & 1) ? l1.y : l1.x))
                                         : ((g & 2) ? ((g & 1) ? l0.w : l0.z) : ((g & 1) ? l0.y : l0.x));
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const int hi = (qhb & u) ? 16 : 0;
                const int qq = (sub_hi ? (int)(qlb >> 4) : (int)(qlb & 0x0Fu)) + hi;
                const float w0 = d1 * (float)qq - m1;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xat(t, j0 + k), sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q2_0) {
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        uint16_t dh16 = 0;
        uint4 qs4 = make_uint4(0u, 0u, 0u, 0u);
        if (!half) iq_ld18_nt(blk, dh16, qs4);
        const uint32_t dh_p = __shfl_xor((uint32_t)dh16, 1);
        const uint32_t rz   = __shfl_xor(qs4.z, 1);
        const uint32_t rw   = __shfl_xor(qs4.w, 1);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(half ? dh_p : (uint32_t)dh16));
        const uint64_t qs8 = half ? ((uint64_t)rz | ((uint64_t)rw << 32))
                                  : ((uint64_t)qs4.x | ((uint64_t)qs4.y << 32));
#pragma unroll 4
        for (int b = 0; b < 8; ++b) {
            const uint32_t qb = (uint32_t)((qs8 >> (8 * b)) & 0xFFu);
            const uint32_t codes =
                (qb & 0x03u) |
                (((qb >> 2) & 0x03u) << 8) |
                (((qb >> 4) & 0x03u) << 16) |
                (((qb >> 6) & 0x03u) << 24);
            const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
            const int j0 = 4 * b;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(w4 >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xat(t, j0 + k), sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh;
        uint4 qs4;
        iq_ld18_nt(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4  = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(wlo >> (8 * k));
                const float w1 = d * (float)(int8_t)(whi >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xat(t, j0 + k), sub[t]);
                    sub[t] = fmaf(w1, xat(t, j0 + k + 16), sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_1) {
        const uint8_t* blk = row + sb * 24;
        const uint2 hdr = iq_ld64_nt_a4(blk);
        const uint4 qs4 = iq_ld128_nt_a4(blk + 8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float m = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        const uint32_t qh = hdr.y;
        const uint32_t qv[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qv[g];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = fmaf(d, (float)((int)(q & 0x0Fu) | xh0), m);
                const float w1 = fmaf(d, (float)((int)(q >> 4)    | xh1), m);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xat(t, j), sub[t]);
                    sub[t] = fmaf(w1, xat(t, j + 16), sub[t]);
                }
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        uint16_t dh;
        uint4 q0, q1;
        iq_ld34_nt(blk, dh, q0, q1);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = (g & 4) ? ((g & 2) ? ((g & 1) ? q1.w : q1.z) : ((g & 1) ? q1.y : q1.x))
                                        : ((g & 2) ? ((g & 1) ? q0.w : q0.z) : ((g & 1) ? q0.y : q0.x));
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(q4 >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, xat(t, j0 + k), sub[t]);
                }
            }
        }
    } else {
        const float* xp[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) xp[t] = xbase + (int64_t)slot_t[t] * kStride;
        dot32_nt_m<WT, TB>(row, sb, xp, mask, sgrid_raw, acc);
        return;
    }

#pragma unroll
    for (int t = 0; t < TB; ++t)
        if ((mask >> t) & 1u) acc[t] += sub[t];
}

// ============================================================================
// §50.5 Wave 2 Lever 2 v2: Zero-Spill Rolled 16-Lane Float4 QFN GPU MoE (0-ULP, 0 spill, 0 priv)
//   Probed in Probe #4 & #4b (cold-MALL TB=7, uc=32, total_fails=0, bit_diffs=0):
//     GU IQ2_S:   pers(576) 4.30x (491.2 -> 114.1 us, 85v/70s/8640B, 0 spill)
//     GU IQ3_XXS: 2D        3.68x (377.9 -> 102.6 us, 76v/38s/1472B, 391 GB/s, 0 spill)
//     GU IQ3_S:   pers(384) 3.50x (394.6 -> 112.6 us, 77v/72s/2496B, 400 GB/s, 0 spill)
//     GU IQ4_XS:  pers(576) 3.36x (338.6 -> 100.8 us, 75v/68s/448B,  553 GB/s, 0 spill)
//     GU Q4_K:    2D        4.71x (567.2 -> 120.4 us, 63v/34s/448B,  490 GB/s, 0 spill)
//     GU Q5_K:    2D        3.69x (534.5 -> 144.7 us, 108v/34s/448B, 498 GB/s, 0 spill)
//     DN IQ4_NL:  2D        2.05x (207.9 -> 101.4 us, 95v/52s/0B,    291 GB/s, 0 spill)
//     DN Q2_0:    2D        2.22x (257.5 -> 115.8 us, 104v/66s/0B,   0 spill)
//     DN Q5_1:    pers(576) 2.50x (214.6 ->  85.8 us, 135v/74s/0B,   458 GB/s, 0 spill)
//     DN Q8_0:    pers(576) 2.52x (261.9 -> 104.0 us, 92v/92s/0B,    535 GB/s, 0 spill)
//   Strictly guarded to Spec::kFfn > 512 && TB <= 8 so 35B binaries compile 0 new kernels.
// ============================================================================
__device__ __forceinline__ uint8_t  iq_ld8_c (const void* p) { return *(const uint8_t*)p; }
__device__ __forceinline__ uint16_t iq_ld16_c(const void* p) { return *(const u16_a2*)p; }
__device__ __forceinline__ uint32_t iq_ld32_c_a4(const void* p) { return *(const u32_a4*)p; }
__device__ __forceinline__ uint2 iq_ld64_c_a4(const void* p) {
    const u32x2_a4 v = *(const u32x2_a4*)p;
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ uint4 iq_ld128_c_a4(const void* p) {
    const u32x4_a4 v = *(const u32x4_a4*)p;
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint32_t iq_ld32_c_safe(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) return iq_ld32_c_a4(p);
    return (uint32_t)iq_ld16_c(p) | ((uint32_t)iq_ld16_c(p + 2) << 16);
}
__device__ __forceinline__ uint32_t iq_ld32_c_interior(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) return iq_ld32_c_a4(p);
    const uint2 v = iq_ld64_c_a4(p - 2);
    return (v.x >> 16) | (v.y << 16);
}
__device__ __forceinline__ uint64_t iq_ld64_c_interior(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) {
        const uint2 v = iq_ld64_c_a4(p);
        return (uint64_t)v.x | ((uint64_t)v.y << 32);
    }
    const uint4 v = iq_ld128_c_a4(p - 2);
    const uint32_t lo = (v.x >> 16) | (v.y << 16);
    const uint32_t hi = (v.y >> 16) | (v.z << 16);
    return (uint64_t)lo | ((uint64_t)hi << 32);
}
__device__ __forceinline__ void iq_ld18_c(const uint8_t* blk, uint16_t& d_out, uint4& qs_out) {
    if (((uintptr_t)blk & 2u) == 0u) {
        const uint4 v = iq_ld128_c_a4(blk);
        const uint16_t tail = iq_ld16_c(blk + 16);
        d_out    = (uint16_t)(v.x & 0xFFFFu);
        qs_out.x = (v.x >> 16) | (v.y << 16);
        qs_out.y = (v.y >> 16) | (v.z << 16);
        qs_out.z = (v.z >> 16) | (v.w << 16);
        qs_out.w = (v.w >> 16) | ((uint32_t)tail << 16);
    } else {
        d_out  = iq_ld16_c(blk);
        qs_out = iq_ld128_c_a4(blk + 2);
    }
}
__device__ __forceinline__ void iq_ld34_c(const uint8_t* blk, uint16_t& d_out, uint4& q0, uint4& q1) {
    if (((uintptr_t)blk & 2u) == 0u) {
        const uint4 v0 = iq_ld128_c_a4(blk);
        const uint4 v1 = iq_ld128_c_a4(blk + 16);
        const uint16_t tail = iq_ld16_c(blk + 32);
        d_out = (uint16_t)(v0.x & 0xFFFFu);
        q0.x  = (v0.x >> 16) | (v0.y << 16);
        q0.y  = (v0.y >> 16) | (v0.z << 16);
        q0.z  = (v0.z >> 16) | (v0.w << 16);
        q0.w  = (v0.w >> 16) | (v1.x << 16);
        q1.x  = (v1.x >> 16) | (v1.y << 16);
        q1.y  = (v1.y >> 16) | (v1.z << 16);
        q1.z  = (v1.z >> 16) | (v1.w << 16);
        q1.w  = (v1.w >> 16) | ((uint32_t)tail << 16);
    } else {
        d_out = iq_ld16_c(blk);
        q0    = iq_ld128_c_a4(blk + 2);
        q1    = iq_ld128_c_a4(blk + 18);
    }
}

template <int WT>
__device__ __forceinline__ float dot32_f4_1(const uint8_t* __restrict__ row, int64_t sb,
                                            const float* __restrict__ x,
                                            const void* __restrict__ sgrid_raw) {
    const float4* xv4 = reinterpret_cast<const float4*>(x + (sb << 5));
    float acc = 0.0f;
    if constexpr (WT == (int)gx::kT_IQ2_S) {
        const uint64_t* sgrid = (const uint64_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const uint32_t qs4 = iq_ld32_c_interior(blk + 2 + 4 * ib);
        const uint32_t sg4 = iq_ld32_c_interior(blk + 34 + 4 * ib);
        const uint32_t qhb = (uint32_t)iq_ld8_c(blk + 66 + ib);
        const uint32_t scb = (uint32_t)iq_ld8_c(blk + 74 + ib);
        const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g  = sgrid ? sgrid[gi & 1023u] : gxiq::iq2s_grid[gi & 1023u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw0 = iq2_swar_neg((uint32_t)g, sg & 0x0Fu);
            const uint32_t sw1 = iq2_swar_neg((uint32_t)(g >> 32), sg >> 4);
            const float4 xa = xv4[2 * l + 0];
            const float4 xb = xv4[2 * l + 1];
            acc = fmaf(dl, (float)(int8_t)(sw0 & 0xFFu) * xa.x, acc);
            acc = fmaf(dl, (float)(int8_t)((sw0 >> 8) & 0xFFu) * xa.y, acc);
            acc = fmaf(dl, (float)(int8_t)((sw0 >> 16) & 0xFFu) * xa.z, acc);
            acc = fmaf(dl, (float)(int8_t)(sw0 >> 24) * xa.w, acc);
            acc = fmaf(dl, (float)(int8_t)(sw1 & 0xFFu) * xb.x, acc);
            acc = fmaf(dl, (float)(int8_t)((sw1 >> 8) & 0xFFu) * xb.y, acc);
            acc = fmaf(dl, (float)(int8_t)((sw1 >> 16) & 0xFFu) * xb.z, acc);
            acc = fmaf(dl, (float)(int8_t)(sw1 >> 24) * xb.w, acc);
        }
    } else if constexpr (WT == (int)gx::kT_IQ3_S) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int pair = (int)((sb & 7) >> 1);
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const uint32_t qhb = (uint32_t)iq_ld8_c(blk + 66 + 2 * pair + half);
        const uint32_t scb = (uint32_t)iq_ld8_c(blk + 106 + pair);
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
        const uint64_t qs8 = iq_ld64_c_interior(blk + 2 + 16 * pair + 8 * half);
        const uint32_t sg4 = iq_ld32_c_interior(blk + 74 + 8 * pair + 4 * half);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t i1 = (qpair & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (qpair >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = sgrid ? sgrid[i1 & 511u] : gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = sgrid ? sgrid[i2 & 511u] : gxiq::iq3s_grid[i2 & 511u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
            const float4 xa = xv4[2 * l + 0];
            const float4 xb = xv4[2 * l + 1];
            acc = fmaf(db, (float)(int8_t)(sw1 & 0xFFu) * xa.x, acc);
            acc = fmaf(db, (float)(int8_t)(sw2 & 0xFFu) * xb.x, acc);
            acc = fmaf(db, (float)(int8_t)((sw1 >> 8) & 0xFFu) * xa.y, acc);
            acc = fmaf(db, (float)(int8_t)((sw2 >> 8) & 0xFFu) * xb.y, acc);
            acc = fmaf(db, (float)(int8_t)((sw1 >> 16) & 0xFFu) * xa.z, acc);
            acc = fmaf(db, (float)(int8_t)((sw2 >> 16) & 0xFFu) * xb.z, acc);
            acc = fmaf(db, (float)(int8_t)(sw1 >> 24) * xa.w, acc);
            acc = fmaf(db, (float)(int8_t)(sw2 >> 24) * xb.w, acc);
        }
    } else if constexpr (WT == (int)gx::kT_IQ3_XXS) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const uint64_t qs8   = iq_ld64_c_interior(blk + 2 + 8 * ib);
        const uint32_t aux32 = iq_ld32_c_safe(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (uint32_t)gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t g1 = sgrid ? sgrid[qpair & 0xFFu] : gxiq::iq3xxs_grid[qpair & 0xFFu];
            const uint32_t g2 = sgrid ? sgrid[qpair >> 8]    : gxiq::iq3xxs_grid[qpair >> 8];
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
            const float4 xa = xv4[2 * l + 0];
            const float4 xb = xv4[2 * l + 1];
            acc = fmaf(db, (float)(int8_t)(sw1 & 0xFFu) * xa.x, acc);
            acc = fmaf(db, (float)(int8_t)(sw2 & 0xFFu) * xb.x, acc);
            acc = fmaf(db, (float)(int8_t)((sw1 >> 8) & 0xFFu) * xa.y, acc);
            acc = fmaf(db, (float)(int8_t)((sw2 >> 8) & 0xFFu) * xb.y, acc);
            acc = fmaf(db, (float)(int8_t)((sw1 >> 16) & 0xFFu) * xa.z, acc);
            acc = fmaf(db, (float)(int8_t)((sw2 >> 16) & 0xFFu) * xb.z, acc);
            acc = fmaf(db, (float)(int8_t)(sw1 >> 24) * xa.w, acc);
            acc = fmaf(db, (float)(int8_t)(sw2 >> 24) * xb.w, acc);
        }
    } else if constexpr (WT == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const uint32_t scales_h = (uint32_t)iq_ld16_c(blk + 2);
        const uint32_t scl = (uint32_t)iq_ld8_c(blk + 4 + (ib >> 1));
        const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint4 qs4 = iq_ld128_c_a4(blk + 8 + 16 * ib);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const float4 xa = xv4[g];
            const float4 xb = xv4[g + 4];
            acc = fmaf(dl * (float)(int8_t)(wlo & 0xFFu), xa.x, acc);
            acc = fmaf(dl * (float)(int8_t)(whi & 0xFFu), xb.x, acc);
            acc = fmaf(dl * (float)(int8_t)((wlo >> 8) & 0xFFu), xa.y, acc);
            acc = fmaf(dl * (float)(int8_t)((whi >> 8) & 0xFFu), xb.y, acc);
            acc = fmaf(dl * (float)(int8_t)((wlo >> 16) & 0xFFu), xa.z, acc);
            acc = fmaf(dl * (float)(int8_t)((whi >> 16) & 0xFFu), xb.z, acc);
            acc = fmaf(dl * (float)(int8_t)(wlo >> 24), xa.w, acc);
            acc = fmaf(dl * (float)(int8_t)(whi >> 24), xb.w, acc);
        }
    } else if constexpr (WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const float dmin = gx::iqmoe::iq_h2f(iq_ld16_c(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32;
        const uint4 q0 = iq_ld128_c_a4(q + 0);
        const uint4 q1 = iq_ld128_c_a4(q + 16);
        const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t nibs = sub ? ((qw[g] >> 4) & 0x0F0F0F0Fu) : (qw[g] & 0x0F0F0F0Fu);
            const float4 xa = xv4[g];
            acc = fmaf(d1 * (float)(nibs & 0x0Fu) - m1, xa.x, acc);
            acc = fmaf(d1 * (float)((nibs >> 8) & 0x0Fu) - m1, xa.y, acc);
            acc = fmaf(d1 * (float)((nibs >> 16) & 0x0Fu) - m1, xa.z, acc);
            acc = fmaf(d1 * (float)((nibs >> 24) & 0x0Fu) - m1, xa.w, acc);
        }
    } else if constexpr (WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const float dmin = gx::iqmoe::iq_h2f(iq_ld16_c(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint4 h0 = iq_ld128_c_a4(blk + 16);
        const uint4 h1 = iq_ld128_c_a4(blk + 32);
        const uint8_t* ql = blk + 48 + j64 * 32;
        const uint4 l0 = iq_ld128_c_a4(ql + 0);
        const uint4 l1 = iq_ld128_c_a4(ql + 16);
        const uint32_t hw[8] = {h0.x, h0.y, h0.z, h0.w, h1.x, h1.y, h1.z, h1.w};
        const uint32_t lw[8] = {l0.x, l0.y, l0.z, l0.w, l1.x, l1.y, l1.z, l1.w};
        const uint32_t u = 1u << ib;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t qh4 = hw[g], ql4 = lw[g];
            const float4 xa = xv4[g];
            const int q0v = (sub ? (int)((ql4 & 0xFFu) >> 4) : (int)(ql4 & 0x0Fu)) + ((qh4 & u) ? 16 : 0);
            const int q1v = (sub ? (int)(((ql4 >> 8) & 0xFFu) >> 4) : (int)((ql4 >> 8) & 0x0Fu)) + (((qh4 >> 8) & u) ? 16 : 0);
            const int q2v = (sub ? (int)(((ql4 >> 16) & 0xFFu) >> 4) : (int)((ql4 >> 16) & 0x0Fu)) + (((qh4 >> 16) & u) ? 16 : 0);
            const int q3v = (sub ? (int)((ql4 >> 28) & 0x0Fu) : (int)((ql4 >> 24) & 0x0Fu)) + (((qh4 >> 24) & u) ? 16 : 0);
            acc = fmaf(d1 * (float)q0v - m1, xa.x, acc);
            acc = fmaf(d1 * (float)q1v - m1, xa.y, acc);
            acc = fmaf(d1 * (float)q2v - m1, xa.z, acc);
            acc = fmaf(d1 * (float)q3v - m1, xa.w, acc);
        }
    } else if constexpr (WT == (int)gx::kT_IQ4_NL) {
        uint16_t dh; uint4 qs4;
        iq_ld18_c(row + sb * 18, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const float4 xa = xv4[g], xb = xv4[g + 4];
            acc = fmaf(d * (float)(int8_t)(wlo & 0xFFu), xa.x, acc);
            acc = fmaf(d * (float)(int8_t)(whi & 0xFFu), xb.x, acc);
            acc = fmaf(d * (float)(int8_t)((wlo >> 8) & 0xFFu), xa.y, acc);
            acc = fmaf(d * (float)(int8_t)((whi >> 8) & 0xFFu), xb.y, acc);
            acc = fmaf(d * (float)(int8_t)((wlo >> 16) & 0xFFu), xa.z, acc);
            acc = fmaf(d * (float)(int8_t)((whi >> 16) & 0xFFu), xb.z, acc);
            acc = fmaf(d * (float)(int8_t)(wlo >> 24), xa.w, acc);
            acc = fmaf(d * (float)(int8_t)(whi >> 24), xb.w, acc);
        }
    } else if constexpr (WT == (int)gx::kT_Q2_0) {
        uint16_t dh; uint4 qs4;
        iq_ld18_c(row + (sb >> 1) * 18, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t q2w[2] = {(sb & 1) ? qs4.z : qs4.x, (sb & 1) ? qs4.w : qs4.y};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const uint32_t w32 = q2w[h];
#pragma unroll
            for (int b = 0; b < 4; ++b) {
                const uint32_t qb = (w32 >> (8 * b)) & 0xFFu;
                const uint32_t codes = (qb & 3u) | (((qb >> 2) & 3u) << 8) |
                                       (((qb >> 4) & 3u) << 16) | (((qb >> 6) & 3u) << 24);
                const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
                const float4 xa = xv4[h * 4 + b];
                acc = fmaf(d * (float)(int8_t)(w4 & 0xFFu), xa.x, acc);
                acc = fmaf(d * (float)(int8_t)((w4 >> 8) & 0xFFu), xa.y, acc);
                acc = fmaf(d * (float)(int8_t)((w4 >> 16) & 0xFFu), xa.z, acc);
                acc = fmaf(d * (float)(int8_t)(w4 >> 24), xa.w, acc);
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_1) {
        const uint8_t* blk = row + sb * 24;
        const uint2 hdr = iq_ld64_c_a4(blk);
        const uint4 qs4 = iq_ld128_c_a4(blk + 8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float m = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        const uint32_t qh = hdr.y;
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
            const float4 xa = xv4[g], xb = xv4[g + 4];
            const int j0 = 4 * g;
            acc = fmaf(fmaf(d, (float)((int)(q4 & 0x0Fu) | (((qh >> (j0 + 0)) & 1u) ? 16 : 0)), m), xa.x, acc);
            acc = fmaf(fmaf(d, (float)((int)((q4 >> 4) & 0x0Fu) | (((qh >> (j0 + 16)) & 1u) ? 16 : 0)), m), xb.x, acc);
            acc = fmaf(fmaf(d, (float)((int)((q4 >> 8) & 0x0Fu) | (((qh >> (j0 + 1)) & 1u) ? 16 : 0)), m), xa.y, acc);
            acc = fmaf(fmaf(d, (float)((int)((q4 >> 12) & 0x0Fu) | (((qh >> (j0 + 17)) & 1u) ? 16 : 0)), m), xb.y, acc);
            acc = fmaf(fmaf(d, (float)((int)((q4 >> 16) & 0x0Fu) | (((qh >> (j0 + 2)) & 1u) ? 16 : 0)), m), xa.z, acc);
            acc = fmaf(fmaf(d, (float)((int)((q4 >> 20) & 0x0Fu) | (((qh >> (j0 + 18)) & 1u) ? 16 : 0)), m), xb.z, acc);
            acc = fmaf(fmaf(d, (float)((int)((q4 >> 24) & 0x0Fu) | (((qh >> (j0 + 3)) & 1u) ? 16 : 0)), m), xa.w, acc);
            acc = fmaf(fmaf(d, (float)((int)((q4 >> 28) & 0x0Fu) | (((qh >> (j0 + 19)) & 1u) ? 16 : 0)), m), xb.w, acc);
        }
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        uint16_t dh; uint4 q0, q1;
        iq_ld34_c(row + sb * 34, dh, q0, q1);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t qw[8] = {q0.x, q0.y, q0.z, q0.w, q1.x, q1.y, q1.z, q1.w};
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t w = qw[g];
            const float4 xa = xv4[g];
            acc = fmaf(d * (float)(int8_t)(w & 0xFFu), xa.x, acc);
            acc = fmaf(d * (float)(int8_t)((w >> 8) & 0xFFu), xa.y, acc);
            acc = fmaf(d * (float)(int8_t)((w >> 16) & 0xFFu), xa.z, acc);
            acc = fmaf(d * (float)(int8_t)(w >> 24), xa.w, acc);
        }
    } else {
        acc = dot32_nt_1<WT>(row, sb, x, sgrid_raw);
    }
    return acc;
}

template <int WT, int TB, int kStride>
__device__ __forceinline__ void dot32_f4_m(const uint8_t* __restrict__ row, int64_t sb,
                                           const float* __restrict__ xbase,
                                           const int (&slot_t)[TB], unsigned mask,
                                           const void* __restrict__ sgrid_raw,
                                           float (&acc)[TB]) {
    const int64_t xoff4 = sb << 3;
    float sub[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) sub[t] = 0.0f;
    auto x4at = [&](int t, int g) -> float4 {
        return reinterpret_cast<const float4*>(xbase + (int64_t)slot_t[t] * kStride)[xoff4 + g];
    };

    if constexpr (WT == (int)gx::kT_IQ2_S) {
        const uint64_t* sgrid = (const uint64_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const uint32_t qs4 = iq_ld32_c_interior(blk + 2 + 4 * ib);
        const uint32_t sg4 = iq_ld32_c_interior(blk + 34 + 4 * ib);
        const uint32_t qhb = (uint32_t)iq_ld8_c(blk + 66 + ib);
        const uint32_t scb = (uint32_t)iq_ld8_c(blk + 74 + ib);
        const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll 1
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g  = sgrid ? sgrid[gi & 1023u] : gxiq::iq2s_grid[gi & 1023u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw0 = iq2_swar_neg((uint32_t)g, sg & 0x0Fu);
            const uint32_t sw1 = iq2_swar_neg((uint32_t)(g >> 32), sg >> 4);
            const float w0 = (float)(int8_t)(sw0 & 0xFFu),       w1 = (float)(int8_t)((sw0 >> 8) & 0xFFu);
            const float w2 = (float)(int8_t)((sw0 >> 16) & 0xFFu), w3 = (float)(int8_t)(sw0 >> 24);
            const float w4 = (float)(int8_t)(sw1 & 0xFFu),       w5 = (float)(int8_t)((sw1 >> 8) & 0xFFu);
            const float w6 = (float)(int8_t)((sw1 >> 16) & 0xFFu), w7 = (float)(int8_t)(sw1 >> 24);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, 2 * l + 0);
                const float4 xb = x4at(t, 2 * l + 1);
                float st = sub[t];
                st = fmaf(dl, w0 * xa.x, st); st = fmaf(dl, w1 * xa.y, st);
                st = fmaf(dl, w2 * xa.z, st); st = fmaf(dl, w3 * xa.w, st);
                st = fmaf(dl, w4 * xb.x, st); st = fmaf(dl, w5 * xb.y, st);
                st = fmaf(dl, w6 * xb.z, st); st = fmaf(dl, w7 * xb.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ3_S) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int pair = (int)((sb & 7) >> 1);
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const uint32_t qhb = (uint32_t)iq_ld8_c(blk + 66 + 2 * pair + half);
        const uint32_t scb = (uint32_t)iq_ld8_c(blk + 106 + pair);
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
        const uint64_t qs8 = iq_ld64_c_interior(blk + 2 + 16 * pair + 8 * half);
        const uint32_t sg4 = iq_ld32_c_interior(blk + 74 + 8 * pair + 4 * half);
#pragma unroll 1
        for (int l = 0; l < 4; ++l) {
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t i1 = (qpair & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (qpair >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = sgrid ? sgrid[i1 & 511u] : gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = sgrid ? sgrid[i2 & 511u] : gxiq::iq3s_grid[i2 & 511u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
            const float a0 = (float)(int8_t)(sw1 & 0xFFu),       b0 = (float)(int8_t)(sw2 & 0xFFu);
            const float a1 = (float)(int8_t)((sw1 >> 8) & 0xFFu), b1 = (float)(int8_t)((sw2 >> 8) & 0xFFu);
            const float a2 = (float)(int8_t)((sw1 >> 16) & 0xFFu),b2 = (float)(int8_t)((sw2 >> 16) & 0xFFu);
            const float a3 = (float)(int8_t)(sw1 >> 24),          b3 = (float)(int8_t)(sw2 >> 24);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, 2 * l + 0);
                const float4 xb = x4at(t, 2 * l + 1);
                float st = sub[t];
                st = fmaf(db, a0 * xa.x, st); st = fmaf(db, b0 * xb.x, st);
                st = fmaf(db, a1 * xa.y, st); st = fmaf(db, b1 * xb.y, st);
                st = fmaf(db, a2 * xa.z, st); st = fmaf(db, b2 * xb.z, st);
                st = fmaf(db, a3 * xa.w, st); st = fmaf(db, b3 * xb.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ3_XXS) {
        const uint32_t* sgrid = (const uint32_t*)sgrid_raw;
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const uint64_t qs8   = iq_ld64_c_interior(blk + 2 + 8 * ib);
        const uint32_t aux32 = iq_ld32_c_safe(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll 1
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (uint32_t)gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t qpair = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t g1 = sgrid ? sgrid[qpair & 0xFFu] : gxiq::iq3xxs_grid[qpair & 0xFFu];
            const uint32_t g2 = sgrid ? sgrid[qpair >> 8]    : gxiq::iq3xxs_grid[qpair >> 8];
            const uint32_t sw1 = iq2_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = iq2_swar_neg(g2, sg >> 4);
            const float a0 = (float)(int8_t)(sw1 & 0xFFu),       b0 = (float)(int8_t)(sw2 & 0xFFu);
            const float a1 = (float)(int8_t)((sw1 >> 8) & 0xFFu), b1 = (float)(int8_t)((sw2 >> 8) & 0xFFu);
            const float a2 = (float)(int8_t)((sw1 >> 16) & 0xFFu),b2 = (float)(int8_t)((sw2 >> 16) & 0xFFu);
            const float a3 = (float)(int8_t)(sw1 >> 24),          b3 = (float)(int8_t)(sw2 >> 24);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, 2 * l + 0);
                const float4 xb = x4at(t, 2 * l + 1);
                float st = sub[t];
                st = fmaf(db, a0 * xa.x, st); st = fmaf(db, b0 * xb.x, st);
                st = fmaf(db, a1 * xa.y, st); st = fmaf(db, b1 * xb.y, st);
                st = fmaf(db, a2 * xa.z, st); st = fmaf(db, b2 * xb.z, st);
                st = fmaf(db, a3 * xa.w, st); st = fmaf(db, b3 * xb.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const uint32_t scales_h = (uint32_t)iq_ld16_c(blk + 2);
        const uint32_t scl = (uint32_t)iq_ld8_c(blk + 4 + (ib >> 1));
        const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint4 qs4 = iq_ld128_c_a4(blk + 8 + 16 * ib);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = (g & 2) ? ((g & 1) ? qs4.w : qs4.z) : ((g & 1) ? qs4.y : qs4.x);
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const float a0 = dl * (float)(int8_t)(wlo & 0xFFu),       b0 = dl * (float)(int8_t)(whi & 0xFFu);
            const float a1 = dl * (float)(int8_t)((wlo >> 8) & 0xFFu), b1 = dl * (float)(int8_t)((whi >> 8) & 0xFFu);
            const float a2 = dl * (float)(int8_t)((wlo >> 16) & 0xFFu),b2 = dl * (float)(int8_t)((whi >> 16) & 0xFFu);
            const float a3 = dl * (float)(int8_t)(wlo >> 24),          b3 = dl * (float)(int8_t)(whi >> 24);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, g);
                const float4 xb = x4at(t, g + 4);
                float st = sub[t];
                st = fmaf(a0, xa.x, st); st = fmaf(b0, xb.x, st);
                st = fmaf(a1, xa.y, st); st = fmaf(b1, xb.y, st);
                st = fmaf(a2, xa.z, st); st = fmaf(b2, xb.z, st);
                st = fmaf(a3, xa.w, st); st = fmaf(b3, xb.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const float dmin = gx::iqmoe::iq_h2f(iq_ld16_c(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32;
        const uint4 q0 = iq_ld128_c_a4(q + 0);
        const uint4 q1 = iq_ld128_c_a4(q + 16);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = (g & 4) ? ((g & 2) ? ((g & 1) ? q1.w : q1.z) : ((g & 1) ? q1.y : q1.x))
                                        : ((g & 2) ? ((g & 1) ? q0.w : q0.z) : ((g & 1) ? q0.y : q0.x));
            const uint32_t nibs = sub_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
            const float w0 = d1 * (float)(nibs & 0x0Fu) - m1;
            const float w1 = d1 * (float)((nibs >> 8) & 0x0Fu) - m1;
            const float w2 = d1 * (float)((nibs >> 16) & 0x0Fu) - m1;
            const float w3 = d1 * (float)((nibs >> 24) & 0x0Fu) - m1;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, g);
                float st = sub[t];
                st = fmaf(w0, xa.x, st); st = fmaf(w1, xa.y, st);
                st = fmaf(w2, xa.z, st); st = fmaf(w3, xa.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const float d = gx::iqmoe::iq_h2f(iq_ld16_c(blk));
        const float dmin = gx::iqmoe::iq_h2f(iq_ld16_c(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint4 h0 = iq_ld128_c_a4(blk + 16);
        const uint4 h1 = iq_ld128_c_a4(blk + 32);
        const uint8_t* ql = blk + 48 + j64 * 32;
        const uint4 l0 = iq_ld128_c_a4(ql + 0);
        const uint4 l1 = iq_ld128_c_a4(ql + 16);
        const uint32_t u = 1u << ib;
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t qh4 = (g & 4) ? ((g & 2) ? ((g & 1) ? h1.w : h1.z) : ((g & 1) ? h1.y : h1.x))
                                         : ((g & 2) ? ((g & 1) ? h0.w : h0.z) : ((g & 1) ? h0.y : h0.x));
            const uint32_t ql4 = (g & 4) ? ((g & 2) ? ((g & 1) ? l1.w : l1.z) : ((g & 1) ? l1.y : l1.x))
                                         : ((g & 2) ? ((g & 1) ? l0.w : l0.z) : ((g & 1) ? l0.y : l0.x));
            const int q0v = (sub_hi ? (int)((ql4 & 0xFFu) >> 4) : (int)(ql4 & 0x0Fu)) + ((qh4 & u) ? 16 : 0);
            const int q1v = (sub_hi ? (int)(((ql4 >> 8) & 0xFFu) >> 4) : (int)((ql4 >> 8) & 0x0Fu)) + (((qh4 >> 8) & u) ? 16 : 0);
            const int q2v = (sub_hi ? (int)(((ql4 >> 16) & 0xFFu) >> 4) : (int)((ql4 >> 16) & 0x0Fu)) + (((qh4 >> 16) & u) ? 16 : 0);
            const int q3v = (sub_hi ? (int)((ql4 >> 28) & 0x0Fu) : (int)((ql4 >> 24) & 0x0Fu)) + (((qh4 >> 24) & u) ? 16 : 0);
            const float w0 = d1 * (float)q0v - m1, w1 = d1 * (float)q1v - m1;
            const float w2 = d1 * (float)q2v - m1, w3 = d1 * (float)q3v - m1;
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, g);
                float st = sub[t];
                st = fmaf(w0, xa.x, st); st = fmaf(w1, xa.y, st);
                st = fmaf(w2, xa.z, st); st = fmaf(w3, xa.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_IQ4_NL) {
        uint16_t dh; uint4 qs4;
        iq_ld18_c(row + sb * 18, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll 1
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = (g & 2) ? ((g & 1) ? qs4.w : qs4.z) : ((g & 1) ? qs4.y : qs4.x);
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const float a0 = d * (float)(int8_t)(wlo & 0xFFu),       b0 = d * (float)(int8_t)(whi & 0xFFu);
            const float a1 = d * (float)(int8_t)((wlo >> 8) & 0xFFu), b1 = d * (float)(int8_t)((whi >> 8) & 0xFFu);
            const float a2 = d * (float)(int8_t)((wlo >> 16) & 0xFFu),b2 = d * (float)(int8_t)((whi >> 16) & 0xFFu);
            const float a3 = d * (float)(int8_t)(wlo >> 24),          b3 = d * (float)(int8_t)(whi >> 24);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, g), xb = x4at(t, g + 4);
                float st = sub[t];
                st = fmaf(a0, xa.x, st); st = fmaf(b0, xb.x, st);
                st = fmaf(a1, xa.y, st); st = fmaf(b1, xb.y, st);
                st = fmaf(a2, xa.z, st); st = fmaf(b2, xb.z, st);
                st = fmaf(a3, xa.w, st); st = fmaf(b3, xb.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q2_0) {
        uint16_t dh; uint4 qs4;
        iq_ld18_c(row + (sb >> 1) * 18, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint32_t w_lo = (sb & 1) ? qs4.z : qs4.x;
        const uint32_t w_hi = (sb & 1) ? qs4.w : qs4.y;
#pragma unroll 1
        for (int b = 0; b < 8; ++b) {
            const uint32_t w32 = (b & 4) ? w_hi : w_lo;
            const uint32_t qb = (w32 >> (8 * (b & 3))) & 0xFFu;
            const uint32_t codes = (qb & 3u) | (((qb >> 2) & 3u) << 8) |
                                   (((qb >> 4) & 3u) << 16) | (((qb >> 6) & 3u) << 24);
            const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
            const float w0 = d * (float)(int8_t)(w4 & 0xFFu);
            const float w1 = d * (float)(int8_t)((w4 >> 8) & 0xFFu);
            const float w2 = d * (float)(int8_t)((w4 >> 16) & 0xFFu);
            const float w3 = d * (float)(int8_t)(w4 >> 24);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, b);
                float st = sub[t];
                st = fmaf(w0, xa.x, st); st = fmaf(w1, xa.y, st);
                st = fmaf(w2, xa.z, st); st = fmaf(w3, xa.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q5_1) {
        // Probe #4 verified: full #pragma unroll hits 458 GB/s (85.8 us, 135 VGPR, 0 spill, 0 priv)!
        const uint8_t* blk = row + sb * 24;
        const uint2 hdr = iq_ld64_c_a4(blk);
        const uint4 qs4 = iq_ld128_c_a4(blk + 8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float m = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        const uint32_t qh = hdr.y;
        const uint32_t qw[4] = {qs4.x, qs4.y, qs4.z, qs4.w};
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = qw[g];
            const int j0 = 4 * g;
            const float a0 = fmaf(d, (float)((int)(q4 & 0x0Fu) | (((qh >> (j0 + 0)) & 1u) ? 16 : 0)), m);
            const float b0 = fmaf(d, (float)((int)((q4 >> 4) & 0x0Fu) | (((qh >> (j0 + 16)) & 1u) ? 16 : 0)), m);
            const float a1 = fmaf(d, (float)((int)((q4 >> 8) & 0x0Fu) | (((qh >> (j0 + 1)) & 1u) ? 16 : 0)), m);
            const float b1 = fmaf(d, (float)((int)((q4 >> 12) & 0x0Fu) | (((qh >> (j0 + 17)) & 1u) ? 16 : 0)), m);
            const float a2 = fmaf(d, (float)((int)((q4 >> 16) & 0x0Fu) | (((qh >> (j0 + 2)) & 1u) ? 16 : 0)), m);
            const float b2 = fmaf(d, (float)((int)((q4 >> 20) & 0x0Fu) | (((qh >> (j0 + 18)) & 1u) ? 16 : 0)), m);
            const float a3 = fmaf(d, (float)((int)((q4 >> 24) & 0x0Fu) | (((qh >> (j0 + 3)) & 1u) ? 16 : 0)), m);
            const float b3 = fmaf(d, (float)((int)((q4 >> 28) & 0x0Fu) | (((qh >> (j0 + 19)) & 1u) ? 16 : 0)), m);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, g), xb = x4at(t, g + 4);
                float st = sub[t];
                st = fmaf(a0, xa.x, st); st = fmaf(b0, xb.x, st);
                st = fmaf(a1, xa.y, st); st = fmaf(b1, xb.y, st);
                st = fmaf(a2, xa.z, st); st = fmaf(b2, xb.z, st);
                st = fmaf(a3, xa.w, st); st = fmaf(b3, xb.w, st);
                sub[t] = st;
            }
        }
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        uint16_t dh; uint4 q0, q1;
        iq_ld34_c(row + sb * 34, dh, q0, q1);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll 1
        for (int g = 0; g < 8; ++g) {
            const uint32_t w = (g & 4) ? ((g & 2) ? ((g & 1) ? q1.w : q1.z) : ((g & 1) ? q1.y : q1.x))
                                       : ((g & 2) ? ((g & 1) ? q0.w : q0.z) : ((g & 1) ? q0.y : q0.x));
            const float w0 = d * (float)(int8_t)(w & 0xFFu);
            const float w1 = d * (float)(int8_t)((w >> 8) & 0xFFu);
            const float w2 = d * (float)(int8_t)((w >> 16) & 0xFFu);
            const float w3 = d * (float)(int8_t)(w >> 24);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float4 xa = x4at(t, g);
                float st = sub[t];
                st = fmaf(w0, xa.x, st); st = fmaf(w1, xa.y, st);
                st = fmaf(w2, xa.z, st); st = fmaf(w3, xa.w, st);
                sub[t] = st;
            }
        }
    } else {
        const float* xp[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) xp[t] = xbase + (int64_t)slot_t[t] * kStride;
        dot32_nt_m<WT, TB>(row, sb, xp, mask, sgrid_raw, acc);
        return;
    }
#pragma unroll
    for (int t = 0; t < TB; ++t)
        if ((mask >> t) & 1u) acc[t] += sub[t];
}

// Rolled 2-pass 16-lane float4 GU (0 spills, 0 priv, 0-ULP bit-exact to k_moe_k3, 294-553 GB/s!)
template <typename Spec, int TB, int WT, bool kPers>
__global__ void k_moe_gu_16l_s505(IqExDesc D, const float* __restrict__ mixed,
                                  float* __restrict__ hbuf,
                                  const int* __restrict__ uniq_li,
                                  const unsigned* __restrict__ umask,
                                  const int* __restrict__ uslot,
                                  const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn  = Spec::kFfn;
    static constexpr int kTopK = Spec::kTopK;
    static constexpr int kNRx  = kFfn / 16;
    static_assert(kEmbd == 2560 && (kFfn % 16) == 0, "k_moe_gu_16l_s505 expects QFN kEmbd=2560");

    const int uc = *ucount;
    if (uc <= 0) return;
    if constexpr (!kPers) {
        if ((int)blockIdx.y >= uc) return;
    }

    __shared__ IqGridSmem<WT> sm;
    __shared__ float s_ag[16][TB];
    const int tid = (int)threadIdx.x;
    sm.load(tid);
    const void* sg_ptr = sm.ptr();

    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int hw   = lane >> 4;
    const int hl   = lane & 15;
    const int hwid = wid * 2 + hw;

    int t_idx[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) t_idx[t] = t;

    const int total = kPers ? (uc * kNRx) : 1;
    const int idx0  = kPers ? (int)blockIdx.x : 0;
    const int step  = kPers ? (int)gridDim.x : 1;

    for (int idx = idx0; idx < total; idx += step) {
        const int u  = kPers ? (idx / kNRx) : (int)blockIdx.y;
        const int rx = kPers ? (idx - u * kNRx) : (int)blockIdx.x;
        const unsigned mask = umask[u];
        if (mask == 0u) continue;
        const int li = uniq_li[u];
        const uint8_t* ex = iq_ex_base(D, li);
        if (!ex) continue;
        const int r = rx * 16 + hwid;
        if (r >= kFfn) continue;

        if ((mask & (mask - 1u)) == 0u) {
            const int t0 = __ffs((int)mask) - 1;
            const float* x0 = mixed + (int64_t)t0 * kEmbd;
            if (hl == 0 && r == 0) {
                if (D.ex_hits) atomicAdd(&D.ex_hits[li], 1u);
                if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, 1);
            }
            float g_val = 0.0f;
#pragma unroll 1
            for (int pass = 0; pass < 2; ++pass) {
                const uint8_t* rowp = (pass == 0) ? (ex + (int64_t)r * D.ex_rbg)
                                                  : (ex + D.ex_gb + (int64_t)r * D.ex_rbu);
                float a0 = 0.0f, a1 = 0.0f;
#pragma unroll 1
                for (int p = 0; p < 5; ++p) {
                    const int64_t sb = (p < 3) ? (hl + p * 32) : (hl + 16 + (p - 3) * 32);
                    const float v = dot32_f4_1<WT>(rowp, sb, x0, sg_ptr);
                    if (p < 3) a0 += v;
                    else       a1 += v;
                }
                const float tot = warp_sum_16(a0 + a1);
                if (pass == 0) g_val = w7a_silu(tot);
                else if (hl == 0) {
                    const int j = uslot[u * TB + t0];
                    hbuf[((int64_t)t0 * kTopK + j) * kFfn + r] = g_val * tot;
                }
            }
            continue;
        }

        if (hl == 0 && r == 0) {
            const unsigned c = (unsigned)__popc(mask);
            if (D.ex_hits) atomicAdd(&D.ex_hits[li], c);
            if (D.ex_miss && D.ex_loc && D.ex_loc[li] < 0) atomicAdd(D.ex_miss, (int)c);
        }

#pragma unroll 1
        for (int pass = 0; pass < 2; ++pass) {
            const uint8_t* rowp = (pass == 0) ? (ex + (int64_t)r * D.ex_rbg)
                                              : (ex + D.ex_gb + (int64_t)r * D.ex_rbu);
            float a0[TB], a1[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) { a0[t] = 0.0f; a1[t] = 0.0f; }
#pragma unroll 1
            for (int p = 0; p < 5; ++p) {
                const int64_t sb = (p < 3) ? (hl + p * 32) : (hl + 16 + (p - 3) * 32);
                if (p < 3) dot32_f4_m<WT, TB, kEmbd>(rowp, sb, mixed, t_idx, mask, sg_ptr, a0);
                else       dot32_f4_m<WT, TB, kEmbd>(rowp, sb, mixed, t_idx, mask, sg_ptr, a1);
            }
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float v = warp_sum_16(a0[t] + a1[t]);
                if (hl == 0) {
                    if (pass == 0) s_ag[hwid][t] = w7a_silu(v);
                    else {
                        const int j = uslot[u * TB + t];
                        hbuf[((int64_t)t * kTopK + j) * kFfn + r] = s_ag[hwid][t] * v;
                    }
                }
            }
        }
    }
}

// 2D / Persistent 16-lane float4 L1-cached DOWN (0 spills, 0 priv, 0-ULP, 291-545 GB/s!)
template <typename Spec, int TB, int WT, bool kPers>
__global__ void k_moe_down_16l_s505(IqExDesc D, const float* __restrict__ hbuf,
                                    float* __restrict__ down_part,
                                    const int* __restrict__ uniq_li,
                                    const unsigned* __restrict__ umask,
                                    const int* __restrict__ uslot,
                                    const int* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kFfn  = Spec::kFfn;
    static constexpr int kTopK = Spec::kTopK;
    static constexpr int kNRx  = kEmbd / 32;
    static_assert(kFfn == 640 && (kEmbd % 32) == 0, "k_moe_down_16l_s505 expects QFN kFfn=640");

    const int uc = *ucount;
    if (uc <= 0) return;
    if constexpr (!kPers) {
        if ((int)blockIdx.y >= uc) return;
    }

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int hw   = lane >> 4;
    const int hl   = lane & 15;
    const int hwid = wid * 2 + hw;

    const int total = kPers ? (uc * kNRx) : 1;
    const int idx0  = kPers ? (int)blockIdx.x : 0;
    const int step  = kPers ? (int)gridDim.x : 1;

    for (int idx = idx0; idx < total; idx += step) {
        const int u  = kPers ? (idx / kNRx) : (int)blockIdx.y;
        const int rx = kPers ? (idx - u * kNRx) : (int)blockIdx.x;
        const unsigned mask = umask[u];
        if (mask == 0u) continue;
        const int li = uniq_li[u];
        const uint8_t* ex = iq_ex_base(D, li);
        if (!ex) continue;
        const uint8_t* base = ex + D.ex_gb + D.ex_ub;
        const int r0 = rx * 32 + hwid * 2;

        if ((mask & (mask - 1u)) == 0u) {
            const int t0 = __ffs((int)mask) - 1;
            const int j0 = uslot[u * TB + t0];
            const float* h0 = hbuf + ((int64_t)t0 * kTopK + j0) * kFfn;
            float* dp = down_part + ((size_t)t0 * kTopK + j0) * kEmbd + r0;
#pragma unroll 1
            for (int dr = 0; dr < 2; ++dr) {
                const uint8_t* rd = base + (int64_t)(r0 + dr) * D.ex_rbd;
                float a = dot32_f4_1<WT>(rd, hl, h0, nullptr);
                if (hl < 4) a += dot32_f4_1<WT>(rd, hl + 16, h0, nullptr);
                a = warp_sum_16(a);
                if (hl == 0) dp[dr] = a;
            }
            continue;
        }
        int slot_h[TB];
#pragma unroll
        for (int t = 0; t < TB; ++t) {
            const int j = ((mask >> t) & 1u) ? uslot[u * TB + t] : 0;
            slot_h[t] = t * kTopK + j;
        }
#pragma unroll 1
        for (int dr = 0; dr < 2; ++dr) {
            const int r = r0 + dr;
            const uint8_t* rd = base + (int64_t)r * D.ex_rbd;
            float a[TB];
#pragma unroll
            for (int t = 0; t < TB; ++t) a[t] = 0.0f;
            dot32_f4_m<WT, TB, kFfn>(rd, hl, hbuf, slot_h, mask, nullptr, a);
            if (hl < 4) dot32_f4_m<WT, TB, kFfn>(rd, hl + 16, hbuf, slot_h, mask, nullptr, a);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float vr = warp_sum_16(a[t]);
                if (hl == 0) down_part[(size_t)slot_h[t] * kEmbd + r] = vr;
            }
        }
    }
}

static inline bool s505_moe_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_S505_MOE");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

// Runtime toggle: default ON (1); set GX_W7A_IQ_NT=0 to bisect against legacy iqn_b.
static inline bool iq_nt_2d_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_W7A_IQ_NT");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

// Probe-certified winning format gate (plans/probe-results-w7ab.md):
//   - Qwen4-35B (kFfn <= 512): IQ3_S (1.68x), IQ4_XS (1.40x), IQ2_S (1.37x)
//   - QFN       (kFfn >  512): IQ3_S (1.05x)
// Keeps Q4_K/Q8_0/Q2_0 on existing faster 1D iqn_b so UD-Q4_K_XL & Q8_0 take zero regression.
template <typename Spec>
static inline bool iq_nt_2d_type_wins(int wt) {
    if (wt == (int)gx::kT_IQ3_S) return true;
    if constexpr (Spec::kFfn <= 512) {
        if (wt == (int)gx::kT_IQ2_S || wt == (int)gx::kT_IQ4_XS ||
            wt == (int)gx::kT_Q4_K || wt == (int)gx::kT_Q5_K ||
            wt == (int)gx::kT_Q6_K || wt == (int)gx::kT_Q8_0) return true;
    }
    return false;
}

template <typename Spec>
static inline bool iq_nt_2d_gu_wins(int gt, int ut) {
    if (gt != ut) return false;
    if constexpr (Spec::kFfn > 512) {
        return gt == (int)gx::kT_IQ2_S || gt == (int)gx::kT_IQ3_XXS ||
               gt == (int)gx::kT_IQ3_S || gt == (int)gx::kT_IQ4_XS ||
               gt == (int)gx::kT_Q4_K  || gt == (int)gx::kT_Q5_K  ||
               gt == (int)gx::kT_Q6_K;
    }
    return iq_nt_2d_type_wins<Spec>(gt);
}

template <typename Spec>
static inline bool iq_nt_2d_down_wins(int dt) {
    if constexpr (Spec::kFfn > 512) {
        return dt == (int)gx::kT_IQ4_NL || dt == (int)gx::kT_Q2_0 ||
               dt == (int)gx::kT_Q5_1   || dt == (int)gx::kT_Q8_0;
    }
    return iq_nt_2d_type_wins<Spec>(dt);
}

template <typename Spec>
static inline bool iq_nt_2d_fast_win(int gt, int ut, int dt) {
    return iq_nt_2d_gu_wins<Spec>(gt, ut) && iq_nt_2d_down_wins<Spec>(dt);
}
template <typename Spec>
static inline bool iq_nt_2d_t16_fast_win(int gt, int ut, int dt) {
    if constexpr (Spec::kFfn > 512) return false;
    const auto ok = [](int wt) {
        return wt == (int)gx::kT_Q4_K || wt == (int)gx::kT_Q5_K ||
               wt == (int)gx::kT_Q6_K || wt == (int)gx::kT_Q8_0;
    };
    return (gt == ut) && ok(gt) && ok(dt);
}

template <typename Spec, int TB>
static inline bool launch_moe_gu_iqn_2d_opt(const IqExDesc& D, int gt, int ut,
                                            const float* mixed, float* hbuf,
                                            const int* uniq_li, const unsigned* umask,
                                            const int* uslot, const int* ucount, hipStream_t s) {
    if (gt != ut) return false;
    const dim3 grid((Spec::kFfn + 15) / 16, TB * Spec::kTopK);
    if constexpr (TB <= 8) {
        if constexpr (Spec::kFfn > 512) {
            if (s505_moe_on()) {
                const int ncu = gx::rdna3_cu_count();
                const int g6 = ncu * 6;   // 576 on 96-CU gfx1100
                const int g4 = ncu * 4;   // 384 on 96-CU gfx1100
                switch (gt) {
                    case (int)gx::kT_IQ2_S:
                        k_moe_gu_16l_s505<Spec, TB, (int)gx::kT_IQ2_S, true><<<g6, 256, 0, s>>>(
                            D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_IQ3_XXS:
                        k_moe_gu_16l_s505<Spec, TB, (int)gx::kT_IQ3_XXS, false><<<grid, 256, 0, s>>>(
                            D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_IQ3_S:
                        k_moe_gu_16l_s505<Spec, TB, (int)gx::kT_IQ3_S, true><<<g4, 256, 0, s>>>(
                            D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_IQ4_XS:
                        k_moe_gu_16l_s505<Spec, TB, (int)gx::kT_IQ4_XS, true><<<g6, 256, 0, s>>>(
                            D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_Q4_K:
                        k_moe_gu_16l_s505<Spec, TB, (int)gx::kT_Q4_K, false><<<grid, 256, 0, s>>>(
                            D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_Q5_K:
                        k_moe_gu_16l_s505<Spec, TB, (int)gx::kT_Q5_K, false><<<grid, 256, 0, s>>>(
                            D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_Q6_K:
                        k_moe_gu_16l_s505<Spec, TB, (int)gx::kT_Q6_K, false><<<grid, 256, 0, s>>>(
                            D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                        return true;
                    default: break;
                }
            }
        }
        if (gt == (int)gx::kT_IQ3_S) {
            k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ3_S><<<grid, 256, 0, s>>>(
                D, mixed, hbuf, uniq_li, umask, uslot, ucount);
            return true;
        }
        if constexpr (Spec::kFfn > 512) {
            if (gt == (int)gx::kT_IQ2_S) {
                k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ2_S><<<grid, 256, 0, s>>>(
                    D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (gt == (int)gx::kT_IQ3_XXS) {
                k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ3_XXS><<<grid, 256, 0, s>>>(
                    D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (gt == (int)gx::kT_IQ4_XS) {
                k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ4_XS><<<grid, 256, 0, s>>>(
                    D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (gt == (int)gx::kT_Q4_K) {
                k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q4_K><<<grid, 256, 0, s>>>(
                    D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (gt == (int)gx::kT_Q5_K) {
                k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q5_K><<<grid, 256, 0, s>>>(
                    D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (gt == (int)gx::kT_Q6_K) {
                k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q6_K><<<grid, 256, 0, s>>>(
                    D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                return true;
            }
        }
    }
    if constexpr (Spec::kFfn <= 512) {
        if constexpr (TB <= 8) {
            if (gt == (int)gx::kT_IQ2_S) {
                k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ2_S><<<grid, 256, 0, s>>>(
                    D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (gt == (int)gx::kT_IQ4_XS) {
                k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ4_XS><<<grid, 256, 0, s>>>(
                    D, mixed, hbuf, uniq_li, umask, uslot, ucount);
                return true;
            }
        }
        if (gt == (int)gx::kT_Q4_K) {
            k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q4_K><<<grid, 256, 0, s>>>(
                D, mixed, hbuf, uniq_li, umask, uslot, ucount);
            return true;
        }
        if (gt == (int)gx::kT_Q5_K) {
            k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q5_K><<<grid, 256, 0, s>>>(
                D, mixed, hbuf, uniq_li, umask, uslot, ucount);
            return true;
        }
        if (gt == (int)gx::kT_Q6_K) {
            k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q6_K><<<grid, 256, 0, s>>>(
                D, mixed, hbuf, uniq_li, umask, uslot, ucount);
            return true;
        }
        if (gt == (int)gx::kT_Q8_0) {
            k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q8_0><<<grid, 256, 0, s>>>(
                D, mixed, hbuf, uniq_li, umask, uslot, ucount);
            return true;
        }
    }
    return false;
}

template <typename Spec, int TB>
static inline bool launch_moe_down_iqn_2d_opt(const IqExDesc& D, int dt,
                                              const float* hbuf, float* down_part,
                                              const int* uniq_li, const unsigned* umask,
                                              const int* uslot, const int* ucount, hipStream_t s) {
    const dim3 grid((Spec::kEmbd + 31) / 32, TB * Spec::kTopK);
    if constexpr (TB <= 8) {
        if constexpr (Spec::kFfn > 512) {
            if (s505_moe_on()) {
                switch (dt) {
                    case (int)gx::kT_IQ4_NL:
                        k_moe_down_16l_s505<Spec, TB, (int)gx::kT_IQ4_NL, false><<<grid, 256, 0, s>>>(
                            D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_Q2_0:
                        k_moe_down_16l_s505<Spec, TB, (int)gx::kT_Q2_0, false><<<grid, 256, 0, s>>>(
                            D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_Q5_1:
                        k_moe_down_16l_s505<Spec, TB, (int)gx::kT_Q5_1, true><<<gx::rdna3_cu_count() * 6, 256, 0, s>>>(
                            D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                        return true;
                    case (int)gx::kT_Q8_0:
                        k_moe_down_16l_s505<Spec, TB, (int)gx::kT_Q8_0, true><<<gx::rdna3_cu_count() * 6, 256, 0, s>>>(
                            D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                        return true;
                    default: break;
                }
            }
        }
        if (dt == (int)gx::kT_IQ3_S) {
            k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ3_S><<<grid, 256, 0, s>>>(
                D, hbuf, down_part, uniq_li, umask, uslot, ucount);
            return true;
        }
        if constexpr (Spec::kFfn > 512) {
            if (dt == (int)gx::kT_IQ4_NL) {
                k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ4_NL><<<grid, 256, 0, s>>>(
                    D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (dt == (int)gx::kT_Q2_0) {
                k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q2_0><<<grid, 256, 0, s>>>(
                    D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (dt == (int)gx::kT_Q5_1) {
                k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q5_1><<<grid, 256, 0, s>>>(
                    D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (dt == (int)gx::kT_Q8_0) {
                k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q8_0><<<grid, 256, 0, s>>>(
                    D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                return true;
            }
        }
    }
    if constexpr (Spec::kFfn <= 512) {
        if constexpr (TB <= 8) {
            if (dt == (int)gx::kT_IQ2_S) {
                k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ2_S><<<grid, 256, 0, s>>>(
                    D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                return true;
            }
            if (dt == (int)gx::kT_IQ4_XS) {
                k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_IQ4_XS><<<grid, 256, 0, s>>>(
                    D, hbuf, down_part, uniq_li, umask, uslot, ucount);
                return true;
            }
        }
        if (dt == (int)gx::kT_Q4_K) {
            k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q4_K><<<grid, 256, 0, s>>>(
                D, hbuf, down_part, uniq_li, umask, uslot, ucount);
            return true;
        }
        if (dt == (int)gx::kT_Q5_K) {
            k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q5_K><<<grid, 256, 0, s>>>(
                D, hbuf, down_part, uniq_li, umask, uslot, ucount);
            return true;
        }
        if (dt == (int)gx::kT_Q6_K) {
            k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q6_K><<<grid, 256, 0, s>>>(
                D, hbuf, down_part, uniq_li, umask, uslot, ucount);
            return true;
        }
        if (dt == (int)gx::kT_Q8_0) {
            k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::kT_Q8_0><<<grid, 256, 0, s>>>(
                D, hbuf, down_part, uniq_li, umask, uslot, ucount);
            return true;
        }
    }
    return false;
}

template <typename Spec, int TB>
static inline bool launch_moe_gu_iqn_2d(const IqExDesc& D, int gt, int ut,
                                        const float* mixed, float* hbuf,
                                        const int* uniq_li, const unsigned* umask,
                                        const int* uslot, const int* ucount, hipStream_t s) {
    if (gt != ut) return false;
    const dim3 grid((Spec::kFfn + 15) / 16, TB * Spec::kTopK);
#define GX_W7A_GU_CASE(TENUM)                                                                    \
    case (int)gx::TENUM:                                                                         \
        k_moe_gu_iqn_2d_w7a<Spec, TB, (int)gx::TENUM><<<grid, 256, 0, s>>>(                      \
            D, mixed, hbuf, uniq_li, umask, uslot, ucount);                                      \
        return true
    switch (gt) {
        GX_W7A_GU_CASE(kT_IQ3_S);
        GX_W7A_GU_CASE(kT_IQ2_S);
        GX_W7A_GU_CASE(kT_IQ3_XXS);
        GX_W7A_GU_CASE(kT_IQ4_NL);
        GX_W7A_GU_CASE(kT_IQ4_XS);
        GX_W7A_GU_CASE(kT_Q2_0);
        GX_W7A_GU_CASE(kT_Q4_0);
        GX_W7A_GU_CASE(kT_Q5_0);
        GX_W7A_GU_CASE(kT_Q5_1);
        GX_W7A_GU_CASE(kT_Q8_0);
        GX_W7A_GU_CASE(kT_Q4_K);
        GX_W7A_GU_CASE(kT_Q5_K);
        GX_W7A_GU_CASE(kT_Q6_K);
        default: return false;
    }
#undef GX_W7A_GU_CASE
}

template <typename Spec, int TB>
static inline bool launch_moe_down_iqn_2d(const IqExDesc& D, int dt,
                                          const float* hbuf, float* down_part,
                                          const int* uniq_li, const unsigned* umask,
                                          const int* uslot, const int* ucount, hipStream_t s) {
    const dim3 grid((Spec::kEmbd + 31) / 32, TB * Spec::kTopK);
#define GX_W7A_DN_CASE(TENUM)                                                                    \
    case (int)gx::TENUM:                                                                         \
        k_moe_down_iqn_2d_w7a<Spec, TB, (int)gx::TENUM><<<grid, 256, 0, s>>>(                    \
            D, hbuf, down_part, uniq_li, umask, uslot, ucount);                                  \
        return true
    switch (dt) {
        GX_W7A_DN_CASE(kT_IQ3_S);
        GX_W7A_DN_CASE(kT_IQ2_S);
        GX_W7A_DN_CASE(kT_IQ3_XXS);
        GX_W7A_DN_CASE(kT_IQ4_NL);
        GX_W7A_DN_CASE(kT_IQ4_XS);
        GX_W7A_DN_CASE(kT_Q2_0);
        GX_W7A_DN_CASE(kT_Q4_0);
        GX_W7A_DN_CASE(kT_Q5_0);
        GX_W7A_DN_CASE(kT_Q5_1);
        GX_W7A_DN_CASE(kT_Q8_0);
        GX_W7A_DN_CASE(kT_Q4_K);
        GX_W7A_DN_CASE(kT_Q5_K);
        GX_W7A_DN_CASE(kT_Q6_K);
        default: return false;
    }
#undef GX_W7A_DN_CASE
}

}  // namespace w7a_iq_nt
