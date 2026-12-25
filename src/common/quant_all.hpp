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
    kT_Q3_K = 11,
    kT_Q4_K = 12,
    kT_Q5_K = 13,
    kT_Q6_K = 14,
    kT_IQ4_NL = 20,
    kT_IQ4_XS = 23,
    kT_BF16 = 30,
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
        case kT_Q2_0: return QT<kT_Q2_0>::kBE;
        case kT_Q3_K: return QT<kT_Q3_K>::kBE;
        case kT_Q4_K: return QT<kT_Q4_K>::kBE;
        case kT_Q5_K: return QT<kT_Q5_K>::kBE;
        case kT_Q6_K: return QT<kT_Q6_K>::kBE;
        case kT_IQ4_XS: return QT<kT_IQ4_XS>::kBE;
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
        case kT_Q2_0: return QT<kT_Q2_0>::kBB;
        case kT_Q3_K: return QT<kT_Q3_K>::kBB;
        case kT_Q4_K: return QT<kT_Q4_K>::kBB;
        case kT_Q5_K: return QT<kT_Q5_K>::kBB;
        case kT_Q6_K: return QT<kT_Q6_K>::kBB;
        case kT_IQ4_XS: return QT<kT_IQ4_XS>::kBB;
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
        case kT_Q2_0: dq_row_t<kT_Q2_0>(s, dst, n); return true;
        case kT_Q3_K: dq_row_t<kT_Q3_K>(s, dst, n); return true;
        case kT_Q4_K: dq_row_t<kT_Q4_K>(s, dst, n); return true;
        case kT_Q5_K: dq_row_t<kT_Q5_K>(s, dst, n); return true;
        case kT_Q6_K: dq_row_t<kT_Q6_K>(s, dst, n); return true;
        case kT_IQ4_XS: dq_row_t<kT_IQ4_XS>(s, dst, n); return true;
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
        case kT_Q2_0: *out = dot_row_t<kT_Q2_0>(s, x, n, abs_sum); return true;
        case kT_Q3_K: *out = dot_row_t<kT_Q3_K>(s, x, n, abs_sum); return true;
        case kT_Q4_K: *out = dot_row_t<kT_Q4_K>(s, x, n, abs_sum); return true;
        case kT_Q5_K: *out = dot_row_t<kT_Q5_K>(s, x, n, abs_sum); return true;
        case kT_Q6_K: *out = dot_row_t<kT_Q6_K>(s, x, n, abs_sum); return true;
        case kT_IQ4_XS: *out = dot_row_t<kT_IQ4_XS>(s, x, n, abs_sum); return true;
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
        case kT_Q2_0: *out = dot_row_t<kT_Q2_0>(s, x, n); return true;
        case kT_Q3_K: *out = dot_row_t<kT_Q3_K>(s, x, n); return true;
        case kT_Q4_K: *out = dot_row_t<kT_Q4_K>(s, x, n); return true;
        case kT_Q5_K: *out = dot_row_t<kT_Q5_K>(s, x, n); return true;
        case kT_Q6_K: *out = dot_row_t<kT_Q6_K>(s, x, n); return true;
        case kT_IQ4_XS: *out = dot_row_t<kT_IQ4_XS>(s, x, n); return true;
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
        case kT_Q2_0: return "Q2_0";
        case kT_Q3_K: return "Q3_K";
        case kT_Q4_K: return "Q4_K";
        case kT_Q5_K: return "Q5_K";
        case kT_Q6_K: return "Q6_K";
        case kT_IQ4_XS: return "IQ4_XS";
        default: return "?";
    }
}

}  // namespace gx
