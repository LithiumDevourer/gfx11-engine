// Q2_0 (ggml type 42): 2.25 bpw, 64 values per 18-byte block, asymmetric {-1,0,1,2} codes.
//
// Source of truth (read-only):
//   Strata reference: engine/include/strata/quant/strata-quant-common.h:195-201
//     #define QK2_0 64
//     typedef struct { ggml_half d; uint8_t qs[QK2_0 / 4]; } block_q2_0;
//     static_assert(sizeof(block_q2_0) == 18, "block_q2_0: 18 bytes per 64 values");
//   Strata reference: engine/src/kernels/cuda/iq_kernels.cu:3348-3370  (dq_q2_0)
//     d = (float) x[b].d;  code = (x[b].qs[i/4] >> ((i%4)*2)) & 3;  y = d * (code - 1)
//
// GGUF reports 72 B per 256 elements: exactly four 18-byte blocks. The 64-value
// scale group is what makes a lossless widening to int4 legal (64 >= 16).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

namespace gx {

constexpr int kQk2_0        = 64;   // values per block
constexpr int kBlockBytes2_0 = 18;  // fp16 scale + 16 bytes of 2-bit codes

#pragma pack(push, 1)
struct BlockQ2_0 {
    uint16_t d;           // ggml_half scale
    uint8_t  qs[16];      // four codes per byte, two bits each
};
#pragma pack(pop)

static_assert(sizeof(BlockQ2_0) == kBlockBytes2_0, "BlockQ2_0 must be exactly 18 bytes");
static_assert(alignof(BlockQ2_0) == 1, "BlockQ2_0 must be byte-aligned: no __align__(16) on an 18-byte block");
static_assert(kQk2_0 == 64, "Q2_0's scale group is 64 values");

// GGUF-level superblock: four 64-value blocks = 256 values = 72 bytes.
constexpr int kSuperQ2_0      = 256;
constexpr int kSuperBytes2_0  = 72;
static_assert(kSuperBytes2_0 == 4 * kBlockBytes2_0, "GGUF's 72 B per 256 must be four 18 B blocks");

// ---------------------------------------------------------------- half <-> float
inline float half_bits_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t       exp  = (h >> 10) & 0x1Fu;
    uint32_t       mant = h & 0x3FFu;
    uint32_t       bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {                                  // subnormal: normalise
            // value = mant * 2^-24; after s shifts the leading 1 is at bit 10, so the value is
            // (1 + frac) * 2^(-14 - s) and the biased exponent is 113 - s.
            int shift = 0;
            while ((mant & 0x400u) == 0) { mant <<= 1; ++shift; }
            mant &= 0x3FFu;
            const uint32_t e = 127u - 14u - (uint32_t)shift;
            bits = sign | (e << 23) | (mant << 13);
        }
    } else if (exp == 0x1Fu) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp - 15u + 127u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t float_to_half_bits(float f) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    const uint32_t sign = (bits >> 16) & 0x8000u;
    const uint32_t abs  = bits & 0x7FFFFFFFu;
    if (abs >= 0x47800000u) {                      // overflow -> inf, or NaN
        return (uint16_t)(sign | (abs > 0x7F800000u ? 0x7E00u : 0x7C00u));
    }
    if (abs < 0x38800000u) {                       // subnormal or zero
        if (abs < 0x33000000u) return (uint16_t)sign;
        const uint32_t e = bits & 0x7F800000u;
        const uint32_t m = (bits & 0x007FFFFFu) | 0x00800000u;
        const int shift = (int)((e >> 23)) - 102;
        const uint32_t mm = m >> shift;
        return (uint16_t)(sign | (mm >> 13));
    }
    return (uint16_t)(sign | ((((bits >> 23) - 127u + 15u) << 10) | ((bits >> 13) & 0x3FFu)));
}

// ---------------------------------------------------------------- dequant
// y[i] = d * (code - 1),  code in {0,1,2,3}  =>  y in {-d, 0, d, 2d}
inline void dequant_q2_0_block(const BlockQ2_0& b, float* __restrict__ y) {
    const float d = half_bits_to_float(b.d);
    for (int i = 0; i < kQk2_0; ++i) {
        const int code = (b.qs[i >> 2] >> ((i & 3) * 2)) & 3;
        y[i] = d * (float)(code - 1);
    }
}

inline void dequant_q2_0(const BlockQ2_0* __restrict__ src, float* __restrict__ dst, int n_blocks) {
    for (int b = 0; b < n_blocks; ++b) dequant_q2_0_block(src[b], dst + (size_t)b * kQk2_0);
}

// ---------------------------------------------------------------- quantise (for round-trip tests)
// The code set is {-1,0,1,2} * d, so the representable window is [-d, 2d] and zero
// is exact at code 1. Pick the smallest d that covers [lo, hi].
inline void quantize_q2_0_block(const float* __restrict__ y, BlockQ2_0& b) {
    float lo = 0.0f, hi = 0.0f;
    for (int i = 0; i < kQk2_0; ++i) {
        if (y[i] < lo) lo = y[i];
        if (y[i] > hi) hi = y[i];
    }
    // Cover [lo, hi] with the window [-d, 2d]: d must satisfy d >= -lo and d >= hi/2.
    float d = std::fmax(-lo, hi * 0.5f);
    if (!(d > 0.0f)) d = 1.0f / 1024.0f;
    b.d = float_to_half_bits(d);
    const float dd = half_bits_to_float(b.d);
    std::memset(b.qs, 0, sizeof(b.qs));
    for (int i = 0; i < kQk2_0; ++i) {
        int code = (int)lroundf(y[i] / dd) + 1;
        if (code < 0) code = 0;
        if (code > 3) code = 3;
        b.qs[i >> 2] |= (uint8_t)(code << ((i & 3) * 2));
    }
}

}  // namespace gx
