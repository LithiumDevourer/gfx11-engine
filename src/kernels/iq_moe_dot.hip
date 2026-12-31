// src/kernels/iq_moe_dot.hip - device-side single-source dot products for NATIVE IQ/K-quant expert rows.
//
// Wave 1A (s46.1): Single-source template <int TYPE> dot32_t(...) shared by gx::iqmoe::dot32()
// and src/kernels/moe_decode_lean.hip (guarantees 0-ULP parity by construction). Preserves full
// #pragma unroll on IQ/Q2/Q4/Q5_0/Q8_0 (critical for gfx1100 MLP: #pragma unroll 1 regressed
// IQ3_S moe by +1.03 ms) while using #pragma unroll 4 on Q5_K/Q6_K to keep VGPRs bounded with
// 0 spills. Unaligned 32-bit reads in IQ3_XXS (98/66 mod 4 == 2) and Q5_0 (22/2 mod 4 == 2)
// use __builtin_memcpy (UB-free).
// Wave 1B (s46.2): Integrates standalone-verified (tests/probe_vperm_unpack.hip, 0 bit diffs)
// ROCM_OCTAVE v_perm_b32 codebook unpack (lut4_iq4nl / lut2_q20) and 32-bit nibble loads for
// IQ4_NL, IQ4_XS, Q2_0, and Q4_K ONLY (excluding IQ3_S/IQ2_S per reference/GUARDRAILS.md §1.2).
#pragma once

#include <cstdint>

#include <hip/hip_fp16.h>

#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/quant_all.hpp"
#include "kernels/kacq_s50.cuh"
#include "kernels/mxfp4_rdna3.cuh"

namespace gx {
namespace iqmoe {

__device__ __forceinline__ float iq_h2f(uint16_t h) { return __half2float(*(const __half*)&h); }

__device__ __forceinline__ uint16_t iq_ld_u16_unaligned(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t iq_ld_u32_unaligned(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// Exact kvalues_iq4nl[16] = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
// packed as four little-endian uint32_t v_perm_b32 tables (octave_format.cuh:53-69).
constexpr uint32_t kIq4nlPerm0 = 0xBFAD9881u;
constexpr uint32_t kIq4nlPerm1 = 0xF6EADDCFu;
constexpr uint32_t kIq4nlPerm2 = 0x26190D01u;
constexpr uint32_t kIq4nlPerm3 = 0x71594535u;
// Exact Q2_0 4-entry LUT {-1, 0, 1, 2} = {0xFF, 0x00, 0x01, 0x02}
constexpr uint32_t kQ20Perm    = 0x020100FFu;

__device__ __forceinline__ uint32_t iq_lut4_iq4nl(uint32_t codes) {
    const uint32_t c3 = codes & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(kIq4nlPerm1, kIq4nlPerm0, c3);
    const uint32_t hi = __builtin_amdgcn_perm(kIq4nlPerm3, kIq4nlPerm2, c3);
    const uint32_t m  = ((codes >> 3) & 0x01010101u) * 0xFFu;
    return (hi & m) | (lo & ~m);
}

__device__ __forceinline__ uint32_t iq_lut2_q20(uint32_t codes) {
    return __builtin_amdgcn_perm(0u, kQ20Perm, codes);
}

// Byte offset of the scale/grid arrays inside one block, mirroring quant_blocks.hpp:
//   IQ2_S  : d(2) qs[64] qh[8]  scales[8]                     = 82 B / 256 values
//   IQ3_S  : d(2) qs[64] qh[8]  signs[32] scales[4]           = 110 B / 256 values
//   IQ3_XXS: d(2) qs[64] aux32[8]                             = 98 B / 256 values
//   IQ4_NL : d(2) qs[16]                                      = 18 B / 32 values
//   IQ4_XS : d(2) scales_h(2) scales_l[4] qs[128]             = 136 B / 256 values
//   Q5_0   : d(2) qh(4) qs[16]                                = 22 B / 32 values
//   Q2_0   : d(2) qs[16]                                      = 18 B / 64 values
//   Q4_0   : d(2) qs[16]                                      = 18 B / 32 values
//   Q8_0   : d(2) qs[32]                                      = 34 B / 32 values
//   Q4_K   : d(2) dmin(2) scales[12] qs[128]                  = 144 B / 256 values
//   Q5_K   : d(2) dmin(2) scales[12] qh[32] qs[128]           = 176 B / 256 values
//   Q6_K   : ql[128] qh[64] scales[16] d(2)                   = 210 B / 256 values
//
// `row` points at the first byte of the row, `sb` selects one 32-value sub-block, `x` at the
// activation vector; the return value is the plain float dot of that sub-block.
template <int TYPE>
__device__ __forceinline__ float dot32_t(const uint8_t* __restrict__ row, int64_t sb,
                                         const float* __restrict__ x) {
    const float* xv = x + (sb << 5);
    float acc = 0.0f;
    if constexpr (TYPE == (int)kT_IQ4_NL) {
        // One 32-value block: low nibbles are the first 16 values, high nibbles the last 16.
        // Wave 1B: 0-ULP v_perm_b32 codebook lookup (probe_vperm_unpack: -18.5%/-24.9%, 0 bit diffs).
        const uint8_t* blk = row + (sb * 18);
        const float d = iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = iq_ld_u32_unaligned(qs + 4 * g);
            const uint32_t wlo = iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t v0 = (int8_t)(wlo >> (8 * k));
                const int8_t v1 = (int8_t)(whi >> (8 * k));
                acc = fmaf(d * (float)v0, xv[j0 + k], acc);
                acc = fmaf(d * (float)v1, xv[j0 + k + 16], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_IQ2_S) {
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;          // [0,32) grid bytes, [32,64) sign bytes
        const uint8_t* qh = blk + 66;
        const uint8_t* sc = blk + 74;
        const float db0 = d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = (uint32_t)qs[4 * ib + l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
            const uint64_t g = gxiq::iq2s_grid[gi & 1023u];
            const uint8_t sg = qs[32 + 4 * ib + l];
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                const float s = (sg & (1u << j)) ? -1.0f : 1.0f;
                acc = fmaf(dl * s, w * xx[j], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_IQ3_S) {
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int pair = (int)((sb & 7) >> 1);
        const int half = (int)(sb & 1);
        const float d = iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qh = blk + 66;
        const uint8_t* signs = blk + 74;
        const uint8_t* sc = blk + 106;
        const int scb = sc[pair];
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xf) : (scb >> 4)));
        const uint32_t qhb = qh[2 * pair + half];
        const uint8_t* qs = blk + 2 + 16 * pair + 8 * half;
        const uint8_t* sgp = signs + 8 * pair + 4 * half;   // 4 sign bytes per 32-value sub-block
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i1 = (uint32_t)qs[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (uint32_t)qs[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = gxiq::iq3s_grid[i2 & 511u];
            const uint8_t sg = sgp[l];
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                const float s1 = (sg & (1u << j)) ? -1.0f : 1.0f;
                const float s2 = (sg & (1u << (j + 4))) ? -1.0f : 1.0f;
                acc = fmaf(db * s1, w1 * xx[j], acc);
                acc = fmaf(db * s2, w2 * xx[j + 4], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_IQ3_XXS) {
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
        const uint32_t aux32 = iq_ld_u32_unaligned(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint8_t sg = gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t g1 = gxiq::iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
            const uint32_t g2 = gxiq::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                const float s1 = (sg & (1u << j)) ? -1.0f : 1.0f;
                const float s2 = (sg & (1u << (j + 4))) ? -1.0f : 1.0f;
                acc = fmaf(db * s1, w1 * xx[j], acc);
                acc = fmaf(db * s2, w2 * xx[j + 4], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_IQ4_XS) {
        // 256-value block, 8 sub-blocks of 32; each sub-block has its own scale `dl`, codes are
        // the shared IQ4_NL 4-bit codebook (Wave 1B: 0-ULP v_perm_b32, -14.5%, 0 bit diffs).
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const float d = iq_h2f(*(const uint16_t*)blk);
        const uint32_t scales_h = *(const uint16_t*)(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const uint8_t* qs = blk + 8 + 16 * ib;
        const int ls = (int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = iq_ld_u32_unaligned(qs + 4 * g);
            const uint32_t wlo = iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t v0 = (int8_t)(wlo >> (8 * k));
                const int8_t v1 = (int8_t)(whi >> (8 * k));
                acc = fmaf(dl * (float)v0, xv[j0 + k], acc);
                acc = fmaf(dl * (float)v1, xv[j0 + k + 16], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_Q5_0) {
        // 32 values, 5-bit codes split as low nibble + one packed high bit in qh[4].
        const uint8_t* blk = row + sb * 22;
        const float d = iq_h2f(*(const uint16_t*)blk);
        const uint32_t qh = iq_ld_u32_unaligned(blk + 2);
        const uint8_t* qs = blk + 6;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = qs[j];
            const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
            const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
            const float w0 = (float)((int)(q & 0x0f) | xh0) - 16.0f;
            const float w1 = (float)((int)(q >> 4) | xh1) - 16.0f;
            acc = fmaf(d * w0, xv[j], acc);
            acc = fmaf(d * w1, xv[j + 16], acc);
        }
    } else if constexpr (TYPE == (int)kT_Q5_1) {
        // 32 values, 24 B/blk (4-byte aligned): d(2) m(2) qh(4) qs[16], w = d * q + m (q in 0..31).
        const uint8_t* blk = row + sb * 24;
        const float d = iq_h2f(*(const uint16_t*)blk);
        const float m = iq_h2f(*(const uint16_t*)(blk + 2));
        const uint32_t qh = iq_ld_u32_unaligned(blk + 4);
        const uint8_t* qs = blk + 8;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = qs[j];
            const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
            const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
            const float w0 = fmaf(d, (float)((int)(q & 0x0f) | xh0), m);
            const float w1 = fmaf(d, (float)((int)(q >> 4) | xh1), m);
            acc = fmaf(w0, xv[j], acc);
            acc = fmaf(w1, xv[j + 16], acc);
        }
    } else if constexpr (TYPE == (int)kT_Q2_0) {
        // 64 values per block, 2-bit codes with {-1,0,1,2} via 1-op v_perm_b32 (73->44 VGPR, 0 bit diffs).
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        const float d = iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2 + 8 * half;
#pragma unroll 4
        for (int b = 0; b < 8; ++b) {
            const uint32_t qb = qs[b];
            const uint32_t codes =
                (qb & 0x03u) |
                (((qb >> 2) & 0x03u) << 8) |
                (((qb >> 4) & 0x03u) << 16) |
                (((qb >> 6) & 0x03u) << 24);
            const uint32_t w4 = iq_lut2_q20(codes);
            const int j0 = 4 * b;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int8_t qv = (int8_t)(w4 >> (8 * k));
                acc = fmaf(d * (float)qv, xv[j0 + k], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_Q4_0) {
        const uint8_t* blk = row + sb * 18;
        const float d = iq_h2f(*(const uint16_t*)blk);
        const uint8_t* qs = blk + 2;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t q = qs[j];
            acc = fmaf(d * (float)((int)(q & 0xf) - 8), xv[j], acc);
            acc = fmaf(d * (float)((int)(q >> 4) - 8), xv[j + 16], acc);
        }
    } else if constexpr (TYPE == (int)kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        const float d = iq_h2f(*(const uint16_t*)blk);
        const int8_t* qs = (const int8_t*)(blk + 2);
#pragma unroll
        for (int j = 0; j < 32; ++j) acc = fmaf(d * (float)qs[j], xv[j], acc);
    } else if constexpr (TYPE == (int)kT_Q4_K) {
        // 256 values / 144 B: 8 sub-blocks of 32, packed 6-bit scales/mins + 4-bit codes.
        // Wave 1B: 32-bit nibble loads (probe_vperm_unpack: 91->33 VGPR, -14.5%, 0 bit diffs).
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const float d = iq_h2f(*(const uint16_t*)blk);
        const float dmin = iq_h2f(*(const uint16_t*)(blk + 2));
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32;
#pragma unroll 4
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = iq_ld_u32_unaligned(q + 4 * g);
            const uint32_t nibs = sub ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int qq = (int)((nibs >> (8 * k)) & 0x0Fu);
                acc = fmaf(d1 * (float)qq - m1, xv[j0 + k], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_Q5_K) {
        // 256 values / 176 B: Q4_K plus the qh[32] high-bit plane.
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const float d = iq_h2f(*(const uint16_t*)blk);
        const float dmin = iq_h2f(*(const uint16_t*)(blk + 2));
        uint8_t sc = 0, m = 0;
        get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48 + j64 * 32;
        const uint32_t u = 1u << ib;
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const int hi = (qh[j] & u) ? 16 : 0;
            const int qq = (sub ? (int)(ql[j] >> 4) : (int)(ql[j] & 0x0F)) + hi;
            acc = fmaf(d1 * (float)qq - m1, xv[j], acc);
        }
    } else if constexpr (TYPE == (int)kT_Q6_K) {
        // 256 values / 210 B: ql[128] qh[64] scales[16] d, 6-bit codes centered on 32.
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const int8_t* sc = (const int8_t*)(blk + 192 + n * 8 + 2 * qtr);
        const float d = iq_h2f(*(const uint16_t*)(blk + 208));
        const float d0 = d * (float)sc[0];
        const float d1 = d * (float)sc[1];
        const int qshift = 2 * qtr;
#pragma unroll 4
        for (int j = 0; j < 32; ++j) {
            const int q4 = (qtr < 2) ? (int)(ql[j] & 0x0F) : (int)(ql[j] >> 4);
            const int hi = (int)((qh[j] >> qshift) & 3);
            const int qv = (q4 | (hi << 4)) - 32;
            acc = fmaf(((j < 16) ? d0 : d1) * (float)qv, xv[j], acc);
        }
    } else if constexpr (TYPE == (int)kT_MXFP4) {
        // 32 values / 17 B (17 % 4 == 1): unaligned-safe v_perm_b32 lut4 + UE8M0 half-scale.
        return gx::mxfp4::dot32_mxfp4_f32(row + sb * 17, xv);
    } else if constexpr (TYPE == (int)kT_Q2_K) {
        // 256 values / 84 B: scales[16], qs[64], d(2), dmin(2) (strictly distinct from Q2_0 = 42!)
        const uint8_t* blk = row + (sb >> 3) * 84;
        const int ib = (int)(sb & 7);
        const int n  = ib >> 2;
        const int jj = ib & 3;
        const int shift = 2 * jj;
        const float d    = iq_h2f(iq_ld_u16_unaligned(blk + 80));
        const float dmin = iq_h2f(iq_ld_u16_unaligned(blk + 82));
        const uint8_t sc0 = blk[2 * ib];
        const uint8_t sc1 = blk[2 * ib + 1];
        const float dl0 = d * (float)(sc0 & 0x0Fu);
        const float ml0 = dmin * (float)(sc0 >> 4);
        const float dl1 = d * (float)(sc1 & 0x0Fu);
        const float ml1 = dmin * (float)(sc1 >> 4);
        const uint8_t* q = blk + 16 + n * 32;
#pragma unroll 4
        for (int l = 0; l < 16; ++l) {
            const float q0 = (float)((q[l] >> shift) & 3u);
            const float q1 = (float)((q[l + 16] >> shift) & 3u);
            acc = fmaf(fmaf(dl0, q0, -ml0), xv[l], acc);
            acc = fmaf(fmaf(dl1, q1, -ml1), xv[l + 16], acc);
        }
    } else if constexpr (TYPE == (int)kT_IQ2_XXS) {
        // 256 values / 66 B (66 % 4 == 2, GUARDRAILS §1.10 unaligned-safe!)
        const uint8_t* blk = row + (sb >> 3) * 66;
        const int ib = (int)(sb & 7);
        const float d = iq_h2f(iq_ld_u16_unaligned(blk));
        const uint32_t aux0 = iq_ld_u32_unaligned(blk + 2 + 8 * ib);
        const uint32_t aux1 = iq_ld_u32_unaligned(blk + 6 + 8 * ib);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = gxiq::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t sg = gxiq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                const float s = (sg & (1u << j)) ? -1.0f : 1.0f;
                acc = fmaf(db * (w * s), xx[j], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_IQ2_XS) {
        // 256 values / 74 B (74 % 4 == 2, unaligned-safe!)
        const uint8_t* blk = row + (sb >> 3) * 74;
        const int ib = (int)(sb & 7);
        const float d = iq_h2f(iq_ld_u16_unaligned(blk));
        const uint8_t sc = blk[66 + ib];
        const float db0 = d * (0.5f + (float)(sc & 0x0Fu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint16_t q16 = iq_ld_u16_unaligned(blk + 2 + 2 * (4 * ib + l));
            const uint64_t g = gxiq::iq2xs_grid[q16 & 511u];
            const uint8_t sg = gxiq::ksigns_iq2xs[q16 >> 9];
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                const float s = (sg & (1u << j)) ? -1.0f : 1.0f;
                acc = fmaf(dl * (w * s), xx[j], acc);
            }
        }
    } else if constexpr (TYPE == (int)kT_IQ1_S) {
        // 256 values / 50 B (50 % 4 == 2, unaligned-safe!)
        const uint8_t* blk = row + (sb >> 3) * 50;
        const int ib = (int)(sb & 7);
        const float d = iq_h2f(iq_ld_u16_unaligned(blk));
        const uint16_t qhi = iq_ld_u16_unaligned(blk + 34 + 2 * ib);
        const float dl = d * (float)(2u * ((qhi >> 12) & 7u) + 1u);
        const float delta = (qhi & 0x8000u) ? -0.125f : 0.125f;
        const uint8_t* qs = blk + 2 + 4 * ib;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t gi = (uint32_t)qs[l] | (((uint32_t)(qhi >> (3 * l)) & 7u) << 8);
            const uint16_t g16 = gxiq::iq1s_grid16[gi & 2047u];
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = (float)((int)((g16 >> (2 * j)) & 3u) - 1);
                acc = fmaf(dl * (gv + delta), xx[j], acc);
            }
        }
    } else {
        // Unknown expert format: never fall through silently (a zeroed dot would look like a
        // numerically small result). NaN propagates into the routed sum and fails the gates.
        acc = __int_as_float(0x7fc00000);
    }
    return acc;
}

// Runtime dispatcher: calls the exact same single-source dot32_t<TYPE> specializations.
__device__ __forceinline__ float dot32(const uint8_t* row, int64_t sb, int type, const float* x) {
    switch (type) {
        case (int)kT_IQ4_NL:  return dot32_t<(int)kT_IQ4_NL>(row, sb, x);
        case (int)kT_IQ2_S:   return dot32_t<(int)kT_IQ2_S>(row, sb, x);
        case (int)kT_IQ3_S:   return dot32_t<(int)kT_IQ3_S>(row, sb, x);
        case (int)kT_IQ3_XXS: return dot32_t<(int)kT_IQ3_XXS>(row, sb, x);
        case (int)kT_IQ4_XS:  return dot32_t<(int)kT_IQ4_XS>(row, sb, x);
        case (int)kT_Q5_0:    return dot32_t<(int)kT_Q5_0>(row, sb, x);
        case (int)kT_Q5_1:    return dot32_t<(int)kT_Q5_1>(row, sb, x);
        case (int)kT_Q2_0:    return dot32_t<(int)kT_Q2_0>(row, sb, x);
        case (int)kT_Q2_K:    return dot32_t<(int)kT_Q2_K>(row, sb, x);
        case (int)kT_Q4_0:    return dot32_t<(int)kT_Q4_0>(row, sb, x);
        case (int)kT_Q8_0:    return dot32_t<(int)kT_Q8_0>(row, sb, x);
        case (int)kT_Q4_K:    return dot32_t<(int)kT_Q4_K>(row, sb, x);
        case (int)kT_Q5_K:    return dot32_t<(int)kT_Q5_K>(row, sb, x);
        case (int)kT_Q6_K:    return dot32_t<(int)kT_Q6_K>(row, sb, x);
        case (int)kT_IQ2_XXS: return dot32_t<(int)kT_IQ2_XXS>(row, sb, x);
        case (int)kT_IQ2_XS:  return dot32_t<(int)kT_IQ2_XS>(row, sb, x);
        case (int)kT_IQ1_S:   return dot32_t<(int)kT_IQ1_S>(row, sb, x);
        case (int)kT_MXFP4:   return dot32_t<(int)kT_MXFP4>(row, sb, x);
        default:              return __int_as_float(0x7fc00000);
    }
}

// Helper for templated callers where TYPE > 0 selects compile-time specialization and
// TYPE == 0 dispatches dynamically at runtime via dot32().
template <int TYPE>
__device__ __forceinline__ float dot32_or_rt(const uint8_t* __restrict__ row, int64_t sb,
                                             int runtime_type, const float* __restrict__ x) {
    if constexpr (TYPE > 0) return dot32_t<TYPE>(row, sb, x);
    return dot32(row, sb, runtime_type, x);
}

// warp reduction used by the MoE kernels (kept here so the self-test and the engine share it)
// s45.4: DPP butterfly (same partners/order as warp_reduce_sum<32>); every lane ends with
// lane 0's exact bits, so the callers that use lane 0 are unchanged.
__device__ __forceinline__ float warp_sum(float v) {
    const unsigned u = __float_as_uint(v);
    v = v + __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    v = v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x168, 0xf, 0xf, true));
    v = v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x164, 0xf, 0xf, true));
    v = v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x162, 0xf, 0xf, true));
    v = v + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(v), 0x161, 0xf, 0xf, true));
    return v;
}

// Self-test kernel: one warp per row, `row_bytes` stride, dots against the same x.
__global__ void k_iq_dot_rows(const uint8_t* rows, int64_t row_bytes, int64_t nrows, int type,
                              int64_t K, const float* x, float* out) {
    GX_KACQ();
    const int warp = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    const int lane = (int)(threadIdx.x & 31);
    if (warp >= nrows) return;
    const int64_t nbs = K >> 5;
    float a = 0.0f;
    for (int64_t sb = lane; sb < nbs; sb += 32)
        a += dot32(rows + (int64_t)warp * row_bytes, sb, type, x);
    a = warp_sum(a);
    if (lane == 0) out[warp] = a;
}

}  // namespace iqmoe
}  // namespace gx
