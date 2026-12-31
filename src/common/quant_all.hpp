// src/common/quant_all.hpp — every GGML block type present in the Q2_0 model, host AND device.
//
// Derived line-for-line from Strata's own reference dequantiser
//   Strata reference: engine/src/quant/dequant.cpp   (block -> float row, scalar and exact)
// which is itself derived from ggml's ggml-quants.c, so a row dequantised here is BIT-IDENTICAL to
// strata::quant::dequant_row(). tests/test_quant_all.hip proves that against libstrata_quant.a on
// real rows of the real model file.
//
// Layout rules that matter (each one is a bug if broken):
//   * Q2_0 is a 64-element / 18-byte block (QK2_0), NOT a 256-element block. type_info(42) reports
//     {256, 72} because 4x18 == 72, which is only true for rows whose length is a multiple of 256;
//     ffn_down_exps rows are 640 long (180 B), so row_bytes() below must use the real 64/18 form.
//   * IQ4_NL is a 32-element / 18-byte block (QK4_NL == 32), not 16.
//   * No __align__(16) anywhere (see quant_blocks.hpp).
#pragma once

#include <cstdint>

#include "iq_tables.hpp"
#include "quant_blocks.hpp"
#include "quant_q2_0.hpp"

#if defined(__HIPCC__) || defined(__CUDACC__)
#define GX_HD __host__ __device__
#else
#define GX_HD
#endif

namespace gx {

// ---- GGML type ids we handle ---------------------------------------------------------------
enum : uint32_t {
    kT_F32 = 0,
    kT_F16 = 1,
    kT_Q4_0 = 2,
    kT_Q4_1 = 3,
    kT_Q5_0 = 6,
    kT_Q5_1 = 7,
    kT_Q8_0 = 8,
    kT_Q2_K = 10,
    kT_Q3_K = 11,
    kT_Q4_K = 12,
    kT_Q5_K = 13,
    kT_Q6_K = 14,
    kT_IQ2_XXS = 16,
    kT_IQ2_XS = 17,
    kT_IQ1_S = 19,
    kT_IQ4_NL = 20,
    kT_IQ4_XS = 23,
    kT_BF16 = 30,
    kT_MXFP4 = 39,
    kT_NVFP4 = 40,
    kT_Q2_0 = 42,
};

// ---- bit plumbing -------------------------------------------------------------------------
GX_HD inline float u32_as_f32(uint32_t b) {
    union { uint32_t u; float f; } v;
    v.u = b;
    return v.f;
}
GX_HD inline uint32_t f32_as_u32(float f) {
    union { uint32_t u; float f; } v;
    v.f = f;
    return v.u;
}
GX_HD inline uint16_t u16_load(const void* p) {
    union { uint16_t u; } v;
    const uint8_t* b = (const uint8_t*)p;
    v.u = (uint16_t)((uint16_t)b[0] | ((uint16_t)b[1] << 8));
    return v.u;
}
GX_HD inline uint32_t u32_load(const void* p) {
    const uint8_t* b = (const uint8_t*)p;
    return (uint32_t)b[0] | ((uint32_t)b[1] << 8) | ((uint32_t)b[2] << 16) | ((uint32_t)b[3] << 24);
}

/// f16 bits -> f32, exact for every input including denormals, NaN and Inf (matches
/// strata::quant::fp16_to_fp32, which is "exact whatever the instruction set").
GX_HD inline float f16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t man = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (man == 0) {
            bits = sign;
        } else {
            // A denormal is man * 2^-24.  Normalise so the leading 1 sits at bit 10; after s
            // shifts the value is (1 + frac) * 2^(-14 - s) (man = 0x200 -> s = 1 -> 2^-15).
            int e = -14;
            while ((man & 0x400u) == 0) { man <<= 1; --e; }
            man &= 0x3FFu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (man << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (man << 13);
    } else {
        bits = sign | ((exp + 127u - 15u) << 23) | (man << 13);
    }
    return u32_as_f32(bits);
}
/// bfloat16 bits -> f32 (exact: a bf16 is the top half of an f32).
GX_HD inline float bf16_to_f32(uint16_t b) { return u32_as_f32((uint32_t)b << 16); }

/// OCP UE8M0 biased-127 exponent -> 0.5f * 2^(x - 127), bit-identical to ggml_e8m0_to_fp32_half.
GX_HD inline float e8m0_to_f32_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    return u32_as_f32(bits);
}

/// Canonical GGML kvalues_mxfp4[16] (doubled OCP E2M1 signed int8 values {-12..+12}).
GX_HD inline int mxfp4_value(int idx) {
    switch (idx & 0xF) {
        case 0:  return 0;
        case 1:  return 1;
        case 2:  return 2;
        case 3:  return 3;
        case 4:  return 4;
        case 5:  return 6;
        case 6:  return 8;
        case 7:  return 12;
        case 8:  return 0;
        case 9:  return -1;
        case 10: return -2;
        case 11: return -3;
        case 12: return -4;
        case 13: return -6;
        case 14: return -8;
        default: return -12;
    }
}

/// ggml's kvalues_iq4nl (ggml-common.h:1120), the IQ4_NL/IQ4_XS codebook.
GX_HD inline int iq4nl_value(int idx) {
    switch (idx & 0xF) {
        case 0: return -127;
        case 1: return -104;
        case 2: return -83;
        case 3: return -65;
        case 4: return -49;
        case 5: return -35;
        case 6: return -22;
        case 7: return -10;
        case 8: return 1;
        case 9: return 13;
        case 10: return 25;
        case 11: return 38;
        case 12: return 53;
        case 13: return 69;
        case 14: return 89;
        default: return 113;
    }
}

// ---- per-type traits ----------------------------------------------------------------------
// kBE = elements per block, kBB = bytes per block, elem(block_ptr, j) = the j-th float of that block.
// Every formula below is dequant.cpp verbatim.

template <uint32_t T> struct QT;   // undefined on purpose: an unknown type must not compile

// One element per block on purpose: rows such as ssm_a [48] and ssm_dt.bias [48] are not multiples
// of 32, and a "block" the row length cannot tile is a silent truncation bug.
template <> struct QT<kT_F32> {
    static constexpr int kBE = 1, kBB = 4;
    GX_HD static float elem(const uint8_t* b, int) { return u32_as_f32(u32_load(b)); }
};

template <> struct QT<kT_F16> {
    static constexpr int kBE = 1, kBB = 2;
    GX_HD static float elem(const uint8_t* b, int) { return f16_to_f32(u16_load(b)); }
};

template <> struct QT<kT_BF16> {
    static constexpr int kBE = 1, kBB = 2;
    GX_HD static float elem(const uint8_t* b, int) { return bf16_to_f32(u16_load(b)); }
};

// y[j] = d*((qs[j]&0xF)-8), y[j+16] = d*((qs[j]>>4)-8)                       (dequant.cpp:45)
template <> struct QT<kT_Q4_0> {
    static constexpr int kBE = 32, kBB = 18;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const int q = (j < 16) ? (int)(b[2 + j] & 0x0F) : (int)(b[2 + j - 16] >> 4);
        return d * (float)(q - 8);
    }
};

// y = q*d + m                                                               (dequant.cpp:65)
template <> struct QT<kT_Q4_1> {
    static constexpr int kBE = 32, kBB = 20;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const float m = f16_to_f32(u16_load(b + 2));
        const int q = (j < 16) ? (int)(b[4 + j] & 0x0F) : (int)(b[4 + j - 16] >> 4);
        return (float)q * d + m;
    }
};

// 5-bit codes via the packed high bits in qh[4]                        (dequant.cpp:86)
template <> struct QT<kT_Q5_0> {
    static constexpr int kBE = 32, kBB = 22;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const uint32_t qh = u32_load(b + 2);
        const uint8_t* qs = b + 6;
        int x;
        if (j < 16) {
            const uint8_t xh0 = (uint8_t)(((qh >> (j + 0)) << 4) & 0x10);
            x = (int)((qs[j] & 0x0F) | xh0) - 16;
        } else {
            const int k = j - 16;
            const uint8_t xh1 = (uint8_t)(((qh >> (k + 12))) & 0x10);
            x = (int)((qs[k] >> 4) | xh1) - 16;
        }
        return (float)x * d;
    }
};

// 5-bit unsigned codes + fp16 min offset: y = q*d + m (24 B / 32 values)
template <> struct QT<kT_Q5_1> {
    static constexpr int kBE = 32, kBB = 24;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const float m = f16_to_f32(u16_load(b + 2));
        const uint32_t qh = u32_load(b + 4);
        const uint8_t* qs = b + 8;
        int q;
        if (j < 16) {
            const uint8_t xh0 = (uint8_t)(((qh >> j) << 4) & 0x10u);
            q = (int)((qs[j] & 0x0Fu) | xh0);
        } else {
            const int k = j - 16;
            const uint8_t xh1 = (uint8_t)((qh >> (k + 12)) & 0x10u);
            q = (int)((qs[k] >> 4) | xh1);
        }
        return (float)q * d + m;
    }
};

template <> struct QT<kT_Q8_0> {
    static constexpr int kBE = 32, kBB = 34;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        return (float)(int8_t)b[2 + j] * d;
    }
};

// IQ4_NL: 32 elements, non-linear codebook, low nibble then high nibble   (dequant.cpp:591)
template <> struct QT<kT_IQ4_NL> {
    static constexpr int kBE = 32, kBB = 18;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const uint8_t byte = b[2 + (j & 15)];
        const int idx = (j < 16) ? (int)(byte & 0x0F) : (int)(byte >> 4);
        return d * (float)iq4nl_value(idx);
    }
};

// MXFP4: 32 elements / 17 B (1B UE8M0 + 16B packed E2M1 nibbles; low nibble [0..15], high [16..31])
template <> struct QT<kT_MXFP4> {
    static constexpr int kBE = 32, kBB = 17;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = e8m0_to_f32_half(b[0]);
        const uint8_t byte = b[1 + (j & 15)];
        const int idx = (j < 16) ? (int)(byte & 0x0F) : (int)(byte >> 4);
        return d * (float)mxfp4_value(idx);
    }
};

// Q2_0: 64 elements, 2 bits, codes {-1,0,1,2} = (q-1)                     (dequant.cpp:25)
template <> struct QT<kT_Q2_0> {
    static constexpr int kBE = 64, kBB = 18;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const int q = (int)((b[2 + (j >> 2)] >> (2 * (j & 3))) & 0x03);
        return (float)(q - 1) * d;
    }
};

// ---- 256-element K/IQ blocks: scale unpackers ---------------------------------------------

/// get_scale_min_k4 (dequant.cpp:16) — the 12-byte packed scales of Q4_K/Q5_K.
GX_HD inline void get_scale_min_k4(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = (uint8_t)(q[j] & 63);
        *m = (uint8_t)(q[j + 4] & 63);
    } else {
        *d = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *m = (uint8_t)((q[j + 4] >> 4) | ((q[j - 0] >> 6) << 4));
    }
}

/// Q3_K scale unpacking (dequant.cpp:236-256): 12 packed bytes -> 16 signed 6-bit scales.
GX_HD inline void q3k_scales(const uint8_t* scales12, int8_t out[16]) {
    const uint32_t kmask1 = 0x03030303u;
    const uint32_t kmask2 = 0x0f0f0f0fu;
    uint32_t aux[4];
    aux[0] = u32_load(scales12 + 0);
    aux[1] = u32_load(scales12 + 4);
    aux[2] = u32_load(scales12 + 8);
    aux[3] = 0;
    const uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
    aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
    aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
    aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
    for (int i = 0; i < 16; ++i) out[i] = (int8_t)((const uint8_t*)aux)[i];
}

// Q2_K: 256 elements / 84 B: scales[16], qs[64], d(2), dmin(2) (strictly distinct from Q2_0 = 42!)
template <> struct QT<kT_Q2_K> {
    static constexpr int kBE = 256, kBB = 84;
    GX_HD static float elem(const uint8_t* b, int j) {
        const uint8_t* scales = b;          // [16]
        const uint8_t* qs     = b + 16;     // [64]
        const float d    = f16_to_f32(u16_load(b + 80));
        const float dmin = f16_to_f32(u16_load(b + 82));
        const int n    = j >> 7;            // 0 or 1
        const int e    = j & 127;
        const int jj   = e >> 5;            // 0..3 -> shift 2*jj
        const int half = (e >> 4) & 1;      // 0 or 1
        const int l    = e & 15;
        const uint8_t sc = scales[n * 8 + jj * 2 + half];
        const float dl = d * (float)(sc & 0x0Fu);
        const float ml = dmin * (float)(sc >> 4);
        const int qq = (int)((qs[n * 32 + half * 16 + l] >> (2 * jj)) & 3u);
        return dl * (float)qq - ml;
    }
};

// IQ2_XXS: 256 elements / 66 B: d(2), qs[64] (8 sub-blocks x 8 B: aux0[4] grid ids + aux1[4] scale/signs)
template <> struct QT<kT_IQ2_XXS> {
    static constexpr int kBE = 256, kBB = 66;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const int ib = j >> 5;
        const int l  = (j >> 3) & 3;
        const int k  = j & 7;
        const uint32_t aux0 = u32_load(b + 2 + 8 * ib);
        const uint32_t aux1 = u32_load(b + 6 + 8 * ib);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        const uint32_t gidx = (aux0 >> (8 * l)) & 0xFFu;
        const uint32_t sidx = (aux1 >> (7 * l)) & 127u;
#if defined(__HIP_DEVICE_COMPILE__)
        const uint64_t g = gxiq::iq2xxs_grid[gidx];
        const uint8_t sg = gxiq::ksigns_iq2xs[sidx];
#else
        const uint64_t g = gx::iq::iq2xxs_grid[gidx];
        const uint8_t sg = gx::iq::ksigns_iq2xs[sidx];
#endif
        const float w = (float)(int)((g >> (8 * k)) & 0xFFull);
        return db * w * ((sg & (1u << k)) ? -1.0f : 1.0f);
    }
};

// IQ2_XS: 256 elements / 74 B: d(2), qs[64] (32 x u16), scales[8]
template <> struct QT<kT_IQ2_XS> {
    static constexpr int kBE = 256, kBB = 74;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const int ib = j >> 5;
        const int l  = (j >> 3) & 3;
        const int k  = j & 7;
        const uint8_t sc = b[66 + ib];
        const float dl = d * (0.5f + (float)((l < 2) ? (sc & 0x0Fu) : (sc >> 4))) * 0.25f;
        const uint16_t q16 = u16_load(b + 2 + 2 * (4 * ib + l));
#if defined(__HIP_DEVICE_COMPILE__)
        const uint64_t g = gxiq::iq2xs_grid[q16 & 511u];
        const uint8_t sg = gxiq::ksigns_iq2xs[q16 >> 9];
#else
        const uint64_t g = gx::iq::iq2xs_grid[q16 & 511u];
        const uint8_t sg = gx::iq::ksigns_iq2xs[q16 >> 9];
#endif
        const float w = (float)(int)((g >> (8 * k)) & 0xFFull);
        return dl * w * ((sg & (1u << k)) ? -1.0f : 1.0f);
    }
};

// IQ1_S: 256 elements / 50 B: d(2), qs[32], qh[16] (8 x u16)
template <> struct QT<kT_IQ1_S> {
    static constexpr int kBE = 256, kBB = 50;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const int ib = j >> 5;
        const int l  = (j >> 3) & 3;
        const int k  = j & 7;
        const uint16_t qhi = u16_load(b + 34 + 2 * ib);
        const float dl = d * (float)(2u * ((qhi >> 12) & 7u) + 1u);
        const float delta = (qhi & 0x8000u) ? -0.125f : 0.125f;
        const uint32_t gi = (uint32_t)b[2 + 4 * ib + l] | (((uint32_t)(qhi >> (3 * l)) & 7u) << 8);
#if defined(__HIP_DEVICE_COMPILE__)
        const uint16_t g16 = gxiq::iq1s_grid16[gi & 2047u];
#else
        const uint16_t g16 = gx::iq::iq1s_grid16[gi & 2047u];
#endif
        const int gv = (int)((g16 >> (2 * k)) & 3u) - 1;
        return dl * ((float)gv + delta);
    }
};

// Q3_K: 256 elements, hmask[32] qs[64] scales[12] d                       (dequant.cpp:232)
template <> struct QT<kT_Q3_K> {
    static constexpr int kBE = 256, kBB = 110;
    GX_HD static float elem(const uint8_t* b, int j) {
        const uint8_t* hm = b;            // hmask[32]
        const uint8_t* q = b + 32;        // qs[64]
        const uint8_t* sc12 = b + 96;     // scales[12]
        const float d_all = f16_to_f32(u16_load(b + 108));
        int8_t sc[16];
        q3k_scales(sc12, sc);
        const int n = j >> 7;             // 0 or 1
        const int e = j & 127;
        const int jj = e >> 5;            // 0..3 -> shift 2*jj
        const int within = e & 31;
        const int l = within & 15;
        const int half = within >> 4;     // 0 -> q[l], 1 -> q[l+16]
        const int is = n * 8 + (e >> 4);
        const float dl = d_all * (float)((int)sc[is] - 32);
        const int qq = (int)((q[n * 32 + half * 16 + l] >> (2 * jj)) & 3);
        // The hmask bit walks 1,2,4,8 for the first 128 and 16,32,64,128 for the second:
        // ggml's `m` only doubles once per 32-element group over the whole 256 block.
        const int hi = (hm[half * 16 + l] & (1u << (4 * n + jj))) ? 0 : 4;
        return dl * (float)(qq - hi);
    }
};

// Q4_K: 256 elements, d/dmin/scales[12]/qs[128]                           (dequant.cpp:282)
template <> struct QT<kT_Q4_K> {
    static constexpr int kBE = 256, kBB = 144;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const float dmin = f16_to_f32(u16_load(b + 2));
        const uint8_t* scales12 = b + 4;
        const uint8_t* q = b + 16;
        const int j64 = j >> 6;                 // 0..3
        const int sub = (j >> 5) & 1;           // 0 low nibble, 1 high nibble
        const int l = j & 31;
        uint8_t sc, m;
        get_scale_min_k4(j64 * 2 + sub, scales12, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const int qq = (sub == 0) ? (int)(q[j64 * 32 + l] & 0x0F) : (int)(q[j64 * 32 + l] >> 4);
        return d1 * (float)qq - m1;
    }
};

// Q5_K: adds the 5th bit plane qh[32]                                     (dequant.cpp:306)
template <> struct QT<kT_Q5_K> {
    static constexpr int kBE = 256, kBB = 176;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const float dmin = f16_to_f32(u16_load(b + 2));
        const uint8_t* scales12 = b + 4;
        const uint8_t* qh = b + 16;
        const uint8_t* ql = b + 48;
        const int j64 = j >> 6;
        const int sub = (j >> 5) & 1;
        const int l = j & 31;
        uint8_t sc, m;
        get_scale_min_k4(j64 * 2 + sub, scales12, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t u = (uint8_t)((sub == 0) ? (1u << (2 * j64)) : (2u << (2 * j64)));
        const int hi = (qh[l] & u) ? 16 : 0;
        const int qq = ((sub == 0) ? (int)(ql[j64 * 32 + l] & 0x0F) : (int)(ql[j64 * 32 + l] >> 4)) + hi;
        return d1 * (float)qq - m1;
    }
};

// Q6_K: 256 elements, ql[128] qh[64] scales[16] d                         (dequant.cpp:333)
template <> struct QT<kT_Q6_K> {
    static constexpr int kBE = 256, kBB = 210;
    GX_HD static float elem(const uint8_t* b, int j) {
        const uint8_t* ql = b;             // ql[128]
        const uint8_t* qh = b + 128;       // qh[64]
        const int8_t* sc = (const int8_t*)(b + 192);   // scales[16]
        const float d = f16_to_f32(u16_load(b + 208));
        const int n = j >> 7;              // 0 or 1
        const int e = j & 127;
        const int l = e & 31;
        const int quarter = e >> 5;        // 0..3
        const int is = (l >> 4);           // 0 or 1
        const uint8_t qlb = ql[n * 64 + l + ((quarter & 1) ? 32 : 0)];
        const int q5 = (quarter < 2) ? (int)(qlb & 0x0F) : (int)(qlb >> 4);
        const int hi = (int)((qh[n * 32 + l] >> (2 * quarter)) & 3);
        const int q = (q5 | (hi << 4)) - 32;
        const float dsc = d * (float)sc[n * 8 + is + 2 * quarter];
        return dsc * (float)q;
    }
};

// IQ4_XS: 256 elements, d/scales_h/scales_l[4]/qs[128]                    (dequant.cpp:609)
template <> struct QT<kT_IQ4_XS> {
    static constexpr int kBE = 256, kBB = 136;
    GX_HD static float elem(const uint8_t* b, int j) {
        const float d = f16_to_f32(u16_load(b));
        const uint32_t scales_h = u16_load(b + 2);
        const uint8_t* scales_l = b + 4;
        const uint8_t* qs = b + 8;
        const int ib = j >> 5;             // 0..7
        const int eo = j & 31;
        const int ls = (int)((scales_l[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                       (int)(((scales_h >> (2 * ib)) & 3) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t byte = qs[ib * 16 + (eo & 15)];
        const int idx = (eo < 16) ? (int)(byte & 0x0F) : (int)(byte >> 4);
        return dl * (float)iq4nl_value(idx);
    }
};

// NVFP4 (GGML_TYPE_NVFP4 = 40): 64 elements, 36 bytes = d[4] (UE4M3) + qs[32] (E2M1 nibbles).
// Within each 16-elem sub-block s=0..3 (8 bytes qs[8*s .. 8*s+7]): lo nibble = elem 0..7, hi = elem 8..15.
GX_HD inline float nvfp4_ue4m3_to_f32(uint8_t e) {
    const uint32_t u    = (uint32_t)e & 0x7Fu;
    const uint32_t exp  = u >> 3;
    const uint32_t mant = u & 0x07u;
    if (exp == 0u) return (float)mant * (1.0f / 512.0f);
    return u32_as_f32(((exp + 120u) << 23) | (mant << 20));
}
GX_HD inline float nvfp4_e2m1_to_f32(uint32_t nib) {
    static constexpr float kLut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return kLut[nib & 15u];
}
template <> struct QT<kT_NVFP4> {
    static constexpr int kBE = 64, kBB = 36;
    GX_HD static float elem(const uint8_t* b, int j) {
        const int sub = j >> 4;
        const int eo  = j & 15;
        const float sc = nvfp4_ue4m3_to_f32(b[sub]);
        const uint8_t byte = b[4 + sub * 8 + (eo & 7)];
        const uint32_t nib = (eo < 8) ? (uint32_t)(byte & 0x0Fu) : (uint32_t)(byte >> 4);
        return sc * nvfp4_e2m1_to_f32(nib);
    }
};

// ---- row geometry -------------------------------------------------------------------------
/// Elements per block for a type (0 = unsupported).
constexpr int q_elems(uint32_t t) {
    switch (t) {
        case kT_F32: return QT<kT_F32>::kBE;
        case kT_F16: return QT<kT_F16>::kBE;
        case kT_BF16: return QT<kT_BF16>::kBE;
        case kT_Q4_0: return QT<kT_Q4_0>::kBE;
        case kT_Q4_1: return QT<kT_Q4_1>::kBE;
        case kT_Q5_0: return QT<kT_Q5_0>::kBE;
        case kT_Q5_1: return QT<kT_Q5_1>::kBE;
        case kT_Q8_0: return QT<kT_Q8_0>::kBE;
        case kT_IQ4_NL: return QT<kT_IQ4_NL>::kBE;
        case kT_MXFP4: return QT<kT_MXFP4>::kBE;
        case kT_Q2_0: return QT<kT_Q2_0>::kBE;
        case kT_Q2_K: return QT<kT_Q2_K>::kBE;
        case kT_Q3_K: return QT<kT_Q3_K>::kBE;
        case kT_Q4_K: return QT<kT_Q4_K>::kBE;
        case kT_Q5_K: return QT<kT_Q5_K>::kBE;
        case kT_Q6_K: return QT<kT_Q6_K>::kBE;
        case kT_IQ2_XXS: return QT<kT_IQ2_XXS>::kBE;
        case kT_IQ2_XS: return QT<kT_IQ2_XS>::kBE;
        case kT_IQ1_S: return QT<kT_IQ1_S>::kBE;
        case kT_IQ4_XS: return QT<kT_IQ4_XS>::kBE;
        case kT_NVFP4: return QT<kT_NVFP4>::kBE;
        default: return 0;
    }
}

/// Bytes per block for a type (0 = unsupported).
constexpr int q_bytes(uint32_t t) {
    switch (t) {
        case kT_F32: return QT<kT_F32>::kBB;
        case kT_F16: return QT<kT_F16>::kBB;
        case kT_BF16: return QT<kT_BF16>::kBB;
        case kT_Q4_0: return QT<kT_Q4_0>::kBB;
        case kT_Q4_1: return QT<kT_Q4_1>::kBB;
        case kT_Q5_0: return QT<kT_Q5_0>::kBB;
        case kT_Q5_1: return QT<kT_Q5_1>::kBB;
        case kT_Q8_0: return QT<kT_Q8_0>::kBB;
        case kT_IQ4_NL: return QT<kT_IQ4_NL>::kBB;
        case kT_MXFP4: return QT<kT_MXFP4>::kBB;
        case kT_Q2_0: return QT<kT_Q2_0>::kBB;
        case kT_Q2_K: return QT<kT_Q2_K>::kBB;
        case kT_Q3_K: return QT<kT_Q3_K>::kBB;
        case kT_Q4_K: return QT<kT_Q4_K>::kBB;
        case kT_Q5_K: return QT<kT_Q5_K>::kBB;
        case kT_Q6_K: return QT<kT_Q6_K>::kBB;
        case kT_IQ2_XXS: return QT<kT_IQ2_XXS>::kBB;
        case kT_IQ2_XS: return QT<kT_IQ2_XS>::kBB;
        case kT_IQ1_S: return QT<kT_IQ1_S>::kBB;
        case kT_IQ4_XS: return QT<kT_IQ4_XS>::kBB;
        case kT_NVFP4: return QT<kT_NVFP4>::kBB;
        default: return 0;
    }
}

/// Bytes of one row of `ne0` elements — 64-bit, because the expert stacks are ~236 MB each and
/// ffn_down_exps rows are 180 B (ne0 = 640 is not a multiple of 256).
inline int64_t row_bytes(uint32_t t, int64_t ne0) {
    const int be = q_elems(t);
    const int bb = q_bytes(t);
    if (be == 0 || bb == 0) return 0;
    if (ne0 % be != 0) return -1;   // not representable: caller must not proceed
    return (ne0 / be) * bb;
}

// ---- host dequantiser (bit-identical to strata::quant::dequant_row) -----------------------
template <uint32_t T>
inline void dq_row_t(const uint8_t* src, float* dst, int64_t n) {
    constexpr int BE = QT<T>::kBE, BB = QT<T>::kBB;
    const int64_t nb = n / BE;
    int64_t o = 0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + b * BB;
        for (int j = 0; j < BE; ++j) dst[o + j] = QT<T>::elem(blk, j);
        o += BE;
    }
}

inline bool dequant_row(uint32_t type, const void* src, float* dst, int64_t n) {
    const uint8_t* s = (const uint8_t*)src;
    switch (type) {
        case kT_F32: dq_row_t<kT_F32>(s, dst, n); return true;
        case kT_F16: dq_row_t<kT_F16>(s, dst, n); return true;
        case kT_BF16: dq_row_t<kT_BF16>(s, dst, n); return true;
        case kT_Q4_0: dq_row_t<kT_Q4_0>(s, dst, n); return true;
        case kT_Q4_1: dq_row_t<kT_Q4_1>(s, dst, n); return true;
        case kT_Q5_0: dq_row_t<kT_Q5_0>(s, dst, n); return true;
        case kT_Q5_1: dq_row_t<kT_Q5_1>(s, dst, n); return true;
        case kT_Q8_0: dq_row_t<kT_Q8_0>(s, dst, n); return true;
        case kT_IQ4_NL: dq_row_t<kT_IQ4_NL>(s, dst, n); return true;
        case kT_MXFP4: dq_row_t<kT_MXFP4>(s, dst, n); return true;
        case kT_Q2_0: dq_row_t<kT_Q2_0>(s, dst, n); return true;
        case kT_Q2_K: dq_row_t<kT_Q2_K>(s, dst, n); return true;
        case kT_Q3_K: dq_row_t<kT_Q3_K>(s, dst, n); return true;
        case kT_Q4_K: dq_row_t<kT_Q4_K>(s, dst, n); return true;
        case kT_Q5_K: dq_row_t<kT_Q5_K>(s, dst, n); return true;
        case kT_Q6_K: dq_row_t<kT_Q6_K>(s, dst, n); return true;
        case kT_IQ2_XXS: dq_row_t<kT_IQ2_XXS>(s, dst, n); return true;
        case kT_IQ2_XS: dq_row_t<kT_IQ2_XS>(s, dst, n); return true;
        case kT_IQ1_S: dq_row_t<kT_IQ1_S>(s, dst, n); return true;
        case kT_IQ4_XS: dq_row_t<kT_IQ4_XS>(s, dst, n); return true;
        case kT_NVFP4: dq_row_t<kT_NVFP4>(s, dst, n); return true;
        default: return false;
    }
}

/// Host reference dot product: dot(dequant(row, n), x). Sequential FP32 accumulation, the order
/// §44.1's oracle host passes use, so it is the tolerance anchor for the GPU GEMV. `abs_sum`, when
/// given, receives Σ|w_i * x_i| — the reassociation bound for a differently-ordered FP32 sum.
template <uint32_t T>
inline float dot_row_t(const uint8_t* row, const float* x, int64_t n, float* abs_sum = nullptr) {
    constexpr int BE = QT<T>::kBE, BB = QT<T>::kBB;
    const int64_t nb = n / BE;
    float acc = 0.0f, asum = 0.0f;
    int64_t o = 0;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = row + b * BB;
        for (int j = 0; j < BE; ++j) {
            const float p = QT<T>::elem(blk, j) * x[o + j];
            acc += p;
            asum += std::fabs(p);
        }
        o += BE;
    }
    if (abs_sum) *abs_sum = asum;
    return acc;
}

inline bool dot_row_host_abs(uint32_t type, const void* row, const float* x, int64_t n, float* out,
                            float* abs_sum) {
    const uint8_t* s = (const uint8_t*)row;
    switch (type) {
        case kT_F32: *out = dot_row_t<kT_F32>(s, x, n, abs_sum); return true;
        case kT_F16: *out = dot_row_t<kT_F16>(s, x, n, abs_sum); return true;
        case kT_BF16: *out = dot_row_t<kT_BF16>(s, x, n, abs_sum); return true;
        case kT_Q4_0: *out = dot_row_t<kT_Q4_0>(s, x, n, abs_sum); return true;
        case kT_Q4_1: *out = dot_row_t<kT_Q4_1>(s, x, n, abs_sum); return true;
        case kT_Q5_0: *out = dot_row_t<kT_Q5_0>(s, x, n, abs_sum); return true;
        case kT_Q5_1: *out = dot_row_t<kT_Q5_1>(s, x, n, abs_sum); return true;
        case kT_Q8_0: *out = dot_row_t<kT_Q8_0>(s, x, n, abs_sum); return true;
        case kT_IQ4_NL: *out = dot_row_t<kT_IQ4_NL>(s, x, n, abs_sum); return true;
        case kT_MXFP4: *out = dot_row_t<kT_MXFP4>(s, x, n, abs_sum); return true;
        case kT_Q2_0: *out = dot_row_t<kT_Q2_0>(s, x, n, abs_sum); return true;
        case kT_Q2_K: *out = dot_row_t<kT_Q2_K>(s, x, n, abs_sum); return true;
        case kT_Q3_K: *out = dot_row_t<kT_Q3_K>(s, x, n, abs_sum); return true;
        case kT_Q4_K: *out = dot_row_t<kT_Q4_K>(s, x, n, abs_sum); return true;
        case kT_Q5_K: *out = dot_row_t<kT_Q5_K>(s, x, n, abs_sum); return true;
        case kT_Q6_K: *out = dot_row_t<kT_Q6_K>(s, x, n, abs_sum); return true;
        case kT_IQ2_XXS: *out = dot_row_t<kT_IQ2_XXS>(s, x, n, abs_sum); return true;
        case kT_IQ2_XS: *out = dot_row_t<kT_IQ2_XS>(s, x, n, abs_sum); return true;
        case kT_IQ1_S: *out = dot_row_t<kT_IQ1_S>(s, x, n, abs_sum); return true;
        case kT_IQ4_XS: *out = dot_row_t<kT_IQ4_XS>(s, x, n, abs_sum); return true;
        case kT_NVFP4: *out = dot_row_t<kT_NVFP4>(s, x, n, abs_sum); return true;
        default: return false;
    }
}

inline bool dot_row_host(uint32_t type, const void* row, const float* x, int64_t n, float* out) {
    const uint8_t* s = (const uint8_t*)row;
    switch (type) {
        case kT_F32: *out = dot_row_t<kT_F32>(s, x, n); return true;
        case kT_F16: *out = dot_row_t<kT_F16>(s, x, n); return true;
        case kT_BF16: *out = dot_row_t<kT_BF16>(s, x, n); return true;
        case kT_Q4_0: *out = dot_row_t<kT_Q4_0>(s, x, n); return true;
        case kT_Q4_1: *out = dot_row_t<kT_Q4_1>(s, x, n); return true;
        case kT_Q5_0: *out = dot_row_t<kT_Q5_0>(s, x, n); return true;
        case kT_Q5_1: *out = dot_row_t<kT_Q5_1>(s, x, n); return true;
        case kT_Q8_0: *out = dot_row_t<kT_Q8_0>(s, x, n); return true;
        case kT_IQ4_NL: *out = dot_row_t<kT_IQ4_NL>(s, x, n); return true;
        case kT_MXFP4: *out = dot_row_t<kT_MXFP4>(s, x, n); return true;
        case kT_Q2_0: *out = dot_row_t<kT_Q2_0>(s, x, n); return true;
        case kT_Q2_K: *out = dot_row_t<kT_Q2_K>(s, x, n); return true;
        case kT_Q3_K: *out = dot_row_t<kT_Q3_K>(s, x, n); return true;
        case kT_Q4_K: *out = dot_row_t<kT_Q4_K>(s, x, n); return true;
        case kT_Q5_K: *out = dot_row_t<kT_Q5_K>(s, x, n); return true;
        case kT_Q6_K: *out = dot_row_t<kT_Q6_K>(s, x, n); return true;
        case kT_IQ2_XXS: *out = dot_row_t<kT_IQ2_XXS>(s, x, n); return true;
        case kT_IQ2_XS: *out = dot_row_t<kT_IQ2_XS>(s, x, n); return true;
        case kT_IQ1_S: *out = dot_row_t<kT_IQ1_S>(s, x, n); return true;
        case kT_IQ4_XS: *out = dot_row_t<kT_IQ4_XS>(s, x, n); return true;
        case kT_NVFP4: *out = dot_row_t<kT_NVFP4>(s, x, n); return true;
        default: return false;
    }
}

inline const char* type_name(uint32_t t) {
    switch (t) {
        case kT_F32: return "F32";
        case kT_F16: return "F16";
        case kT_BF16: return "BF16";
        case kT_Q4_0: return "Q4_0";
        case kT_Q4_1: return "Q4_1";
        case kT_Q5_0: return "Q5_0";
        case kT_Q5_1: return "Q5_1";
        case kT_Q8_0: return "Q8_0";
        case kT_IQ4_NL: return "IQ4_NL";
        case kT_MXFP4: return "MXFP4";
        case kT_Q2_0: return "Q2_0";
        case kT_Q2_K: return "Q2_K";
        case kT_Q3_K: return "Q3_K";
        case kT_Q4_K: return "Q4_K";
        case kT_Q5_K: return "Q5_K";
        case kT_Q6_K: return "Q6_K";
        case kT_IQ2_XXS: return "IQ2_XXS";
        case kT_IQ2_XS: return "IQ2_XS";
        case kT_IQ1_S: return "IQ1_S";
        case kT_IQ4_XS: return "IQ4_XS";
        case kT_NVFP4: return "NVFP4";
        default: return "?";
    }
}

}  // namespace gx
