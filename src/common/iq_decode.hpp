// src/common/iq_decode.hpp - bit-exact host decoders for the IQ-family blocks the UD/IQ3
// checkpoints use on their routed experts: IQ2_S (ggml 22), IQ3_S (21), IQ3_XXS (18) and
// IQ4_NL (20).  These mirror llama.cpp's dequantize_row_iq{2_s,3_s,3_xxs,4_nl} operation for
// operation (same grid index arithmetic, same nibble order, same scale unpacking), so a row
// decoded here equals the reference bit for bit -- tests/test_iq_units.cpp proves that against a
// verbatim copy of the reference code on both synthetic and real checkpoint rows.
//
// The kernels in src/kernels/tp2_fast_decode.hip decode the same blocks inline (see
// iq2s_rows_dot / iq3s_rows_dot / iq4nl_rows_dot); keep the two in step.
#pragma once

#include <cstdint>
#include <cstring>

#include "common/iq_tables.hpp"
#include "common/quant_all.hpp"
#include "common/quant_blocks.hpp"

namespace gx {

// GGML type ids that quant_all.hpp's enum does not carry yet (kept out of that enum so existing
// QT<> dispatchers keep working unchanged).
constexpr uint32_t kT_IQ3_XXS = 18;
constexpr uint32_t kT_IQ3_S = 21;
constexpr uint32_t kT_IQ2_S = 22;

// Elements / bytes of one block for the four IQ types above; 0 when `type` is not one of them.
constexpr int iq_block_elems(uint32_t type) {
    switch (type) {
        case kT_IQ4_NL: return 32;
        case kT_IQ2_XXS: return 256;
        case kT_IQ2_XS: return 256;
        case kT_IQ1_S: return 256;
        case kT_IQ3_XXS: return 256;
        case kT_IQ3_S: return 256;
        case kT_IQ2_S: return 256;
        default: return 0;
    }
}
constexpr int iq_block_bytes(uint32_t type) {
    switch (type) {
        case kT_IQ4_NL: return 18;
        case kT_IQ2_XXS: return 66;
        case kT_IQ2_XS: return 74;
        case kT_IQ1_S: return 50;
        case kT_IQ3_XXS: return 98;
        case kT_IQ3_S: return 110;
        case kT_IQ2_S: return 82;
        default: return 0;
    }
}

// ------------------------------------------------------------------------------ single blocks
// IQ4_NL: 32 values, d * kvalues_iq4nl[low nibble first half, high nibble second half].
inline void iq4nl_decode_block(const BlockIQ4_NL& b, float* y) {
    const float d = f16_to_f32(b.d);
    for (int j = 0; j < 16; ++j) {
        y[j] = d * (float)iq::kvalues_iq4nl[b.qs[j] & 0xf];
        y[j + 16] = d * (float)iq::kvalues_iq4nl[b.qs[j] >> 4];
    }
}

// IQ2_S: 256 values, 8 sub-blocks of 32; per sub-block 4 groups of 8 taken from iq2s_grid with a
// 2-bit high index from qh and one sign byte per group from the upper 32 bytes of qs.
inline void iq2s_decode_block(const BlockIQ2_S& b, float* y) {
    const float d = f16_to_f32(b.d);
    const uint8_t* qs = b.qs;            // [0,32) grid index bytes, [32,64) sign bytes
    const uint8_t* signs = b.qs + 32;
    for (int ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + (float)(b.scales[ib] & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(b.scales[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = (uint32_t)qs[4 * ib + l] | (((uint32_t)b.qh[ib] << (8 - 2 * l)) & 0x300u);
            const uint64_t g = iq::iq2s_grid[gi & 1023u];
            const uint8_t sg = signs[4 * ib + l];
            float* out = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                out[j] = dl * w * ((sg & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

// IQ3_S: 256 values, 8 sub-blocks of 32; two grids of 4 values each per 8-value group, one sign
// byte per group, and two 4-bit scales per 64-value pair of sub-blocks.
inline void iq3s_decode_block(const BlockIQ3_S& b, float* y) {
    const float d = f16_to_f32(b.d);
    const uint8_t* qs = b.qs;
    const uint8_t* qh = b.qh;
    const uint8_t* signs = b.signs;
    float* out = y;
    for (int ib = 0; ib < 8; ib += 2) {
        const float db1 = d * (1.0f + 2.0f * (float)(b.scales[ib / 2] & 0xf));
        const float db2 = d * (1.0f + 2.0f * (float)(b.scales[ib / 2] >> 4));
        for (int half = 0; half < 2; ++half) {
            const float db = half == 0 ? db1 : db2;
            const uint8_t qhb = qh[half];
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = (uint32_t)qs[2 * l + 0] | (((uint32_t)qhb << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (uint32_t)qs[2 * l + 1] | (((uint32_t)qhb << (7 - 2 * l)) & 256u);
                const uint64_t g1 = iq::iq3s_grid[i1 & 511u];
                const uint64_t g2 = iq::iq3s_grid[i2 & 511u];
                const uint8_t sg = signs[l];
                for (int j = 0; j < 4; ++j) {
                    const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFull);
                    const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFull);
                    out[j] = db * w1 * ((sg & (1u << j)) ? -1.0f : 1.0f);
                    out[j + 4] = db * w2 * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
                }
                out += 8;
            }
            qs += 8;
            signs += 4;
        }
        qh += 2;
    }
}

// IQ3_XXS: 256 values, 8 sub-blocks; the scale (4 bits) and the four 7-bit sign selectors of a
// sub-block share one u32 in the upper third of qs.
inline void iq3xxs_decode_block(const BlockIQ3_XXS& b, float* y) {
    const float d = f16_to_f32(b.d);
    const uint8_t* qs = b.qs;
    const uint8_t* ss = b.qs + 64;
    for (int ib = 0; ib < 8; ++ib) {
        uint32_t aux32 = 0;
        std::memcpy(&aux32, ss + 4 * ib, 4);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sg = iq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint64_t g1 = iq::iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
            const uint64_t g2 = iq::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
            float* out = y + 32 * ib + 8 * l;
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFull);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFull);
                out[j] = db * w1 * ((sg & (1u << j)) ? -1.0f : 1.0f);
                out[j + 4] = db * w2 * ((sg & (1u << (j + 4))) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void iq2xxs_decode_block(const uint8_t* blk, float* y) {
    const float d = f16_to_f32(u16_load(blk));
    for (int ib = 0; ib < 8; ++ib) {
        const uint32_t aux0 = u32_load(blk + 2 + 8 * ib);
        const uint32_t aux1 = u32_load(blk + 6 + 8 * ib);
        const float db = d * (0.5f + (float)(aux1 >> 28)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = iq::iq2xxs_grid[(aux0 >> (8 * l)) & 0xFFu];
            const uint8_t sg = iq::ksigns_iq2xs[(aux1 >> (7 * l)) & 127u];
            float* out = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                out[j] = db * w * ((sg & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void iq2xs_decode_block(const uint8_t* blk, float* y) {
    const float d = f16_to_f32(u16_load(blk));
    const uint8_t* sc = blk + 66;
    for (int ib = 0; ib < 8; ++ib) {
        const float db0 = d * (0.5f + (float)(sc[ib] & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint16_t q16 = u16_load(blk + 2 + 2 * (4 * ib + l));
            const uint64_t g = iq::iq2xs_grid[q16 & 511u];
            const uint8_t sg = iq::ksigns_iq2xs[q16 >> 9];
            float* out = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                out[j] = dl * w * ((sg & (1u << j)) ? -1.0f : 1.0f);
            }
        }
    }
}

inline void iq1s_decode_block(const uint8_t* blk, float* y) {
    const float d = f16_to_f32(u16_load(blk));
    const uint8_t* qs = blk + 2;
    const uint8_t* qh = blk + 34;
    for (int ib = 0; ib < 8; ++ib) {
        const uint16_t qhi = u16_load(qh + 2 * ib);
        const float dl = d * (float)(2u * ((qhi >> 12) & 7u) + 1u);
        const float delta = (qhi & 0x8000u) ? -0.125f : 0.125f;
        for (int l = 0; l < 4; ++l) {
            const uint32_t gi = (uint32_t)qs[4 * ib + l] | (((uint32_t)(qhi >> (3 * l)) & 7u) << 8);
            const uint16_t g16 = iq::iq1s_grid16[gi & 2047u];
            float* out = y + 32 * ib + 8 * l;
            for (int j = 0; j < 8; ++j) {
                const int gv = (int)((g16 >> (2 * j)) & 3u) - 1;
                out[j] = dl * ((float)gv + delta);
            }
        }
    }
}

// ---------------------------------------------------------------------------------- whole rows
// Decode `cols` values of one row (cols must be a multiple of the type's block size).
inline void iq_row_decode(const void* src, uint32_t type, int64_t cols, float* y) {
    const int be = iq_block_elems(type);
    const int bb = iq_block_bytes(type);
    if (be == 0 || bb == 0) {
        (void)dequant_row(type, src, y, cols);
        return;
    }
    const int64_t nb = cols / be;
    const uint8_t* p = (const uint8_t*)src;
    for (int64_t i = 0; i < nb; ++i) {
        const uint8_t* blk = p + i * (int64_t)bb;
        float* out = y + i * (int64_t)be;
        switch (type) {
            case kT_IQ4_NL: iq4nl_decode_block(*(const BlockIQ4_NL*)blk, out); break;
            case kT_IQ2_XXS: iq2xxs_decode_block(blk, out); break;
            case kT_IQ2_XS: iq2xs_decode_block(blk, out); break;
            case kT_IQ1_S: iq1s_decode_block(blk, out); break;
            case kT_IQ2_S: iq2s_decode_block(*(const BlockIQ2_S*)blk, out); break;
            case kT_IQ3_S: iq3s_decode_block(*(const BlockIQ3_S*)blk, out); break;
            case kT_IQ3_XXS: iq3xxs_decode_block(*(const BlockIQ3_XXS*)blk, out); break;
            default: for (int64_t j = 0; j < be; ++j) out[j] = 0.0f; break;
        }
    }
}

// Bytes of one row of `cols` values; 0 when the type is not handled here.
inline int64_t iq_row_bytes(uint32_t type, int64_t cols) {
    const int be = iq_block_elems(type);
    const int bb = iq_block_bytes(type);
    // §44.17: the IQ4_XS / Q5_0 / Q2_0 expert rows of IQ3_S and v3.1 UD-Q3_K_XL are ordinary
    // quant_all formats (only their dot lives in iq_moe_dot), so fall back to that dispatcher.
    if (be == 0 || bb == 0) return row_bytes(type, cols);
    if (cols % be != 0) return 0;
    return (cols / be) * (int64_t)bb;
}

}  // namespace gx
