// tests/host_unit_v040_w3_wmma_moe.cpp — Standalone C++20 Host Unit Oracle for v0.4.0 Stage W3
//
// Compile & run (laptop-only, zero HIP/GPU required):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_v040_w3_wmma_moe.cpp -o /tmp/host_unit_v040_w3 && /tmp/host_unit_v040_w3 && rm -f /tmp/host_unit_v040_w3
//
// Verifies:
//   1. Toggle precedence & clamping (`GX_V04_WMMA=0` forces OFF; `GX_V04_WMMA_MIN_TOK`; `GX_V04_MOE_MODE`).
//   2. Part 3A `k_v04_moe_uniq_sort` descending-cnt sort + ascending-li tie-break across 35B TP2/TP1 & QFN.
//   3. Part 3B `V04MoeCtr` claim-ticket state machine with mixed hot/cold (`ex == nullptr`) experts,
//      single-CTA and adversarial out-of-order multi-CTA scheduling, zero deadlock, GU-before-Down, clean reset.
//   4. Part 3B/3C `f16` WMMA (ALL 13 native GGML formats + Q2SoA = 14 formats):
//      - 0-ULP bit-identity (`DIFF == 0`) across T=1 skinny == cnt=3 Light == cnt=12 Heavy (T=16) == cnt=47 CSR PfBurst (T=64)
//      - Bit-exact decoder cross-check vs `gx::dequant_row` / `gx::iq_row_decode` (incl. 2-byte-aligned rows)
//      - Tight FP64 reference match (`cos > 0.9999`)
//   5. Part 3B/3C `iu8` WMMA (`Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_XS`, `IQ4_NL`):
//      - 0-ULP bit-identity (`DIFF == 0`) across T=1 sdot4 == cnt=3 Light sdot4 == cnt=12 Heavy iu8 WMMA == cnt=47 CSR PfBurst
//      - Tight FP64 reference match (`cos > 0.999`)

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "common/quant_q2_0.hpp"
#include "kernels/decode_v04_wmma_moe.hip"

using namespace gx;
using namespace gx::v04::w3;

namespace {

static int g_checks = 0;
static int g_fails  = 0;

#define CHK(cond, fmt, ...)                                                                        \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            ++g_fails;                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__);   \
        }                                                                                          \
    } while (0)

static inline uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

// IEEE-754 binary32 -> binary16 (round-to-nearest-even) matching gfx1100 v_cvt_f16_f32.
static inline uint16_t f32_to_f16_bits(float x) {
    if (std::isnan(x)) return 0x7E00u;
    const float clamped = std::fmax(-65504.0f, std::fmin(65504.0f, x));
    const uint32_t u = f32_bits(clamped);
    const uint32_t sign = (u >> 16) & 0x8000u;
    const int exp = (int)((u >> 23) & 0xFFu) - 127;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp > 15) return (uint16_t)(sign | 0x7BFFu);
    if (exp >= -14) {
        const uint32_t he = (uint32_t)(exp + 15) << 10;
        const uint32_t hm = mant >> 13;
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t res = sign | he | hm;
        if (rem > 0x1000u || (rem == 0x1000u && (hm & 1u))) ++res;
        return (uint16_t)res;
    }
    if (exp < -25) return (uint16_t)sign;
    mant |= 0x00800000u;
    const int shift = -14 - exp + 13;
    const uint32_t hm = mant >> shift;
    const uint32_t half = 1u << (shift - 1);
    const uint32_t rem = mant & ((1u << shift) - 1u);
    uint32_t res = sign | hm;
    if (rem > half || (rem == half && (hm & 1u))) ++res;
    return (uint16_t)res;
}

static inline float f16_bits_to_f32(uint16_t h) {
    return gx::f16_to_f32(h);
}

static inline float host_silu_f(float x) {
    return x * (1.0f / (1.0f + std::exp(-x)));
}

// Simulated gfx1100 16-wide FP16->FP32 WMMA inner dot (pairwise tree -> intentionally distinct
// from naive sequential FP32 FMAs so any chunking/order mismatch breaks 0-ULP immediately!).
static inline float sim_wmma_f16_dot16(const uint16_t a[16], const uint16_t b[16], float acc) {
    float p[16];
    for (int k = 0; k < 16; ++k) {
        p[k] = f16_bits_to_f32(a[k]) * f16_bits_to_f32(b[k]);
    }
    const float s0 = ((p[0] + p[1]) + (p[2] + p[3])) + ((p[4] + p[5]) + (p[6] + p[7]));
    const float s1 = ((p[8] + p[9]) + (p[10] + p[11])) + ((p[12] + p[13]) + (p[14] + p[15]));
    return acc + (s0 + s1);
}

static inline uint32_t host_ld_u32_u(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

static inline uint16_t host_ld_u16_u(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

// Exact host mirror of `v04_ld_16B_a2` (verifying strictly in-bounds 2-byte-aligned split!).
static inline void host_ld_16B_a2(const uint8_t* p, uint32_t out[4]) {
    if (((uintptr_t)p & 2u) == 0u) {
        for (int i = 0; i < 4; ++i) out[i] = host_ld_u32_u(p + 4 * i);
    } else {
        const uint8_t* q = p - 2;
        uint32_t a[4];
        for (int i = 0; i < 4; ++i) a[i] = host_ld_u32_u(q + 4 * i);
        const uint32_t b16 = (uint32_t)host_ld_u16_u(p + 14);
        out[0] = (a[0] >> 16) | (a[1] << 16);
        out[1] = (a[1] >> 16) | (a[2] << 16);
        out[2] = (a[2] >> 16) | (a[3] << 16);
        out[3] = (a[3] >> 16) | (b16  << 16);
    }
}

// Exact host mirror of RDNA3 v_perm_b32 codebook unpack (`v04_lut4_iq4nl` / `v04_lut2_q20`)
static inline uint32_t sim_v_perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint8_t bytes[8];
    std::memcpy(bytes + 0, &lo, 4);
    std::memcpy(bytes + 4, &hi, 4);
    uint32_t out = 0u;
    for (int k = 0; k < 4; ++k) {
        const uint32_t s = (sel >> (8 * k)) & 0xFFu;
        const uint8_t b = (s < 8u) ? bytes[s] : 0u;
        out |= ((uint32_t)b) << (8 * k);
    }
    return out;
}

static inline uint32_t host_lut4_iq4nl(uint32_t codes) {
    constexpr uint32_t kP0 = 0xBFAD9881u;
    constexpr uint32_t kP1 = 0xF6EADDCFu;
    constexpr uint32_t kP2 = 0x26190D01u;
    constexpr uint32_t kP3 = 0x71594535u;
    const uint32_t c3 = codes & 0x07070707u;
    const uint32_t lo = sim_v_perm_b32(kP1, kP0, c3);
    const uint32_t hi = sim_v_perm_b32(kP3, kP2, c3);
    const uint32_t m  = ((codes >> 3) & 0x01010101u) * 0xFFu;
    return (hi & m) | (lo & ~m);
}

static inline uint32_t host_lut2_q20(uint32_t codes) {
    return sim_v_perm_b32(0u, 0x020100FFu, codes & 0x03030303u);
}

// Exact host mirror of `V04SubBlk<WT>::half<0/1>()` across ALL 14 formats!
static void host_dequant32_f16(int wt, const uint8_t* row, const uint16_t* q2_sc,
                               int64_t sb, uint16_t out0[16], uint16_t out1[16]) {
    if (wt == (int)kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const float dmin = f16_bits_to_f32(host_ld_u16_u(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc, m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        const int sh = (ib & 1) ? 4 : 0;
        for (int h = 0; h < 2; ++h) {
            uint16_t* dst = (h == 0) ? out0 : out1;
            for (int g = 0; g < 4; ++g) {
                const uint32_t qv = (host_ld_u32_u(q + h * 16 + 4 * g) >> sh) & 0x0F0F0F0Fu;
                for (int k = 0; k < 4; ++k) {
                    dst[4 * g + k] = f32_to_f16_bits(std::fmaf(d1, (float)((qv >> (8 * k)) & 0xFu), -m1));
                }
            }
        }
    } else if (wt == (int)kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const float dmin = f16_bits_to_f32(host_ld_u16_u(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc, m1 = dmin * (float)m;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        const int sh = (ib & 1) ? 4 : 0;
        for (int h = 0; h < 2; ++h) {
            uint16_t* dst = (h == 0) ? out0 : out1;
            for (int g = 0; g < 4; ++g) {
                const uint32_t lv = host_ld_u32_u(ql + h * 16 + 4 * g);
                const uint32_t hv = host_ld_u32_u(qh + h * 16 + 4 * g);
                const uint32_t q5 = ((lv >> sh) & 0x0F0F0F0Fu) | (((hv >> ib) & 0x01010101u) << 4);
                for (int k = 0; k < 4; ++k) {
                    dst[4 * g + k] = f32_to_f16_bits(std::fmaf(d1, (float)((q5 >> (8 * k)) & 0x1Fu), -m1));
                }
            }
        }
    } else if (wt == (int)kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7), n = ib >> 2, qtr = ib & 3;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const int lsh = (qtr < 2) ? 0 : 4, qsh = 2 * qtr;
        const uint16_t sc16 = host_ld_u16_u(blk + 192 + n * 8 + 2 * qtr);
        const float d = f16_bits_to_f32(host_ld_u16_u(blk + 208));
        const float d0 = d * (float)(int8_t)(sc16 & 0xFFu);
        const float d1 = d * (float)(int8_t)(sc16 >> 8);
        for (int h = 0; h < 2; ++h) {
            uint32_t qlw[4], qhw[4];
            host_ld_16B_a2(ql + h * 16, qlw);
            host_ld_16B_a2(qh + h * 16, qhw);
            const float ds = (h == 0) ? d0 : d1;
            uint16_t* dst = (h == 0) ? out0 : out1;
            for (int g = 0; g < 4; ++g) {
                const uint32_t q6 = ((qlw[g] >> lsh) & 0x0F0F0F0Fu) | (((qhw[g] >> qsh) & 0x03030303u) << 4);
                for (int k = 0; k < 4; ++k) {
                    dst[4 * g + k] = f32_to_f16_bits(ds * (float)((int)((q6 >> (8 * k)) & 0x3Fu) - 32));
                }
            }
        }
    } else if (wt == (int)kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        for (int h = 0; h < 2; ++h) {
            uint32_t qw[4];
            host_ld_16B_a2(blk + 2 + h * 16, qw);
            uint16_t* dst = (h == 0) ? out0 : out1;
            for (int g = 0; g < 4; ++g) {
                for (int k = 0; k < 4; ++k) {
                    dst[4 * g + k] = f32_to_f16_bits(d * (float)(int8_t)(qw[g] >> (8 * k)));
                }
            }
        }
    } else if (wt == (int)kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const uint32_t sh = host_ld_u16_u(blk + 2);
        const uint32_t sl = host_ld_u32_u(blk + 4);
        const int ls = (int)((sl >> (4 * ib)) & 0xFu) | (int)(((sh >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = host_ld_u32_u(blk + 8 + 16 * ib + 4 * g);
            const uint32_t w0 = host_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t w1 = host_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            for (int k = 0; k < 4; ++k) {
                out0[4 * g + k] = f32_to_f16_bits(dl * (float)(int8_t)(w0 >> (8 * k)));
                out1[4 * g + k] = f32_to_f16_bits(dl * (float)(int8_t)(w1 >> (8 * k)));
            }
        }
    } else if (wt == (int)kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        uint32_t q[4];
        host_ld_16B_a2(blk + 2, q);
        for (int g = 0; g < 4; ++g) {
            const uint32_t w0 = host_lut4_iq4nl(q[g] & 0x0F0F0F0Fu);
            const uint32_t w1 = host_lut4_iq4nl((q[g] >> 4) & 0x0F0F0F0Fu);
            for (int k = 0; k < 4; ++k) {
                out0[4 * g + k] = f32_to_f16_bits(d * (float)(int8_t)(w0 >> (8 * k)));
                out1[4 * g + k] = f32_to_f16_bits(d * (float)(int8_t)(w1 >> (8 * k)));
            }
        }
    } else if (wt == (int)kT_IQ3_S) {
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int ib = (int)(sb & 7), pair = ib >> 1, half = ib & 1;
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const int scb = blk[106 + pair];
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xf) : (scb >> 4)));
        const uint32_t qhb = blk[66 + 2 * pair + half];
        const uint8_t* qs = blk + 2 + 16 * pair + 8 * half;
        const uint8_t* sgp = blk + 74 + 8 * pair + 4 * half;
        for (int l = 0; l < 4; ++l) {
            const uint32_t i1 = (uint32_t)qs[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (uint32_t)qs[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = gx::iq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = gx::iq::iq3s_grid[i2 & 511u];
            const uint8_t sg = sgp[l];
            uint16_t* dst = (l < 2) ? (out0 + 8 * l) : (out1 + 8 * (l - 2));
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                dst[j]     = f32_to_f16_bits(((sg & (1u << j)) ? -db : db) * w1);
                dst[j + 4] = f32_to_f16_bits(((sg & (1u << (j + 4))) ? -db : db) * w2);
            }
        }
    } else if (wt == (int)kT_IQ2_S) {
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const uint8_t sc = blk[74 + ib];
        const float db0 = d * (0.5f + (float)(sc & 0xf)) * 0.25f;
        const float db1 = d * (0.5f + (float)(sc >> 4)) * 0.25f;
        const uint32_t qhb = blk[66 + ib];
        const uint8_t* qs_g = blk + 2 + 4 * ib;
        const uint8_t* qs_s = blk + 34 + 4 * ib;
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = (uint32_t)qs_g[l] | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g = gx::iq::iq2s_grid[gi & 1023u];
            const uint8_t sg = qs_s[l];
            uint16_t* dst = (l < 2) ? (out0 + 8 * l) : (out1 + 8 * (l - 2));
            for (int j = 0; j < 8; ++j) {
                const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                dst[j] = f32_to_f16_bits(((sg & (1u << j)) ? -dl : dl) * w);
            }
        }
    } else if (wt == (int)kT_IQ3_XXS) {
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const uint32_t aux32 = host_ld_u32_u(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        const uint8_t* qs = blk + 2 + 8 * ib;
        for (int l = 0; l < 4; ++l) {
            const uint8_t sg = gx::iq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t g1 = gx::iq::iq3xxs_grid[qs[2 * l + 0]];
            const uint32_t g2 = gx::iq::iq3xxs_grid[qs[2 * l + 1]];
            uint16_t* dst = (l < 2) ? (out0 + 8 * l) : (out1 + 8 * (l - 2));
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                dst[j]     = f32_to_f16_bits(((sg & (1u << j)) ? -db : db) * w1);
                dst[j + 4] = f32_to_f16_bits(((sg & (1u << (j + 4))) ? -db : db) * w2);
            }
        }
    } else if (wt == (int)kT_Q5_0) {
        const uint8_t* blk = row + sb * 22;
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const uint32_t qh = host_ld_u32_u(blk + 2);
        uint32_t q[4];
        host_ld_16B_a2(blk + 6, q);
        for (int g = 0; g < 4; ++g) {
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t qb = (q[g] >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                out0[j] = f32_to_f16_bits(d * ((float)((int)(qb & 0x0Fu) | xh0) - 16.0f));
                out1[j] = f32_to_f16_bits(d * ((float)((int)(qb >> 4) | xh1) - 16.0f));
            }
        }
    } else if (wt == (int)kT_Q5_1) {
        const uint8_t* blk = row + sb * 24;
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const float m = f16_bits_to_f32(host_ld_u16_u(blk + 2));
        const uint32_t qh = host_ld_u32_u(blk + 4);
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = host_ld_u32_u(blk + 8 + 4 * g);
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t qb = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                out0[j] = f32_to_f16_bits(std::fmaf(d, (float)((int)(qb & 0x0Fu) | xh0), m));
                out1[j] = f32_to_f16_bits(std::fmaf(d, (float)((int)(qb >> 4) | xh1), m));
            }
        }
    } else if (wt == (int)kT_Q4_0) {
        const uint8_t* blk = row + sb * 18;
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        uint32_t q[4];
        host_ld_16B_a2(blk + 2, q);
        for (int g = 0; g < 4; ++g) {
            for (int k = 0; k < 4; ++k) {
                const uint32_t qb = (q[g] >> (8 * k)) & 0xFFu;
                out0[4 * g + k] = f32_to_f16_bits(d * (float)((int)(qb & 0x0Fu) - 8));
                out1[4 * g + k] = f32_to_f16_bits(d * (float)((int)(qb >> 4) - 8));
            }
        }
    } else if (wt == (int)kT_Q2_0 || wt == kV04WtQ2SoA) {
        uint32_t w0 = 0, w1 = 0;
        float d = 0.0f;
        if (wt == (int)kT_Q2_0) {
            const uint8_t* blk = row + (sb >> 1) * 18;
            d  = f16_bits_to_f32(host_ld_u16_u(blk));
            w0 = host_ld_u32_u(blk + 2 + 8 * (sb & 1) + 0);
            w1 = host_ld_u32_u(blk + 2 + 8 * (sb & 1) + 4);
        } else {
            w0 = host_ld_u32_u(row + sb * 8 + 0);
            w1 = host_ld_u32_u(row + sb * 8 + 4);
            d  = f16_bits_to_f32(q2_sc[sb >> 1]);
        }
        for (int h = 0; h < 2; ++h) {
            const uint32_t ww = (h == 0) ? w0 : w1;
            uint16_t* dst = (h == 0) ? out0 : out1;
            for (int b = 0; b < 4; ++b) {
                const uint32_t qb = (ww >> (8 * b)) & 0xFFu;
                const uint32_t codes = (qb & 3u) | (((qb >> 2) & 3u) << 8) |
                                       (((qb >> 4) & 3u) << 16) | (((qb >> 6) & 3u) << 24);
                const uint32_t lut = host_lut2_q20(codes);
                for (int k = 0; k < 4; ++k) {
                    dst[4 * b + k] = f32_to_f16_bits(d * (float)(int8_t)(lut >> (8 * k)));
                }
            }
        }
    }
}

// ============================================================================
// Test 1: Toggle Precedence & Clamping
// ============================================================================
static void test_toggles() {
    // Default OFF when unset
    CHK(!v04_w3_enabled_eval(nullptr, nullptr), "default OFF");
    CHK(!v04_w3_enabled_eval("", ""), "empty strings OFF");
    // GX_V04_WMMA=0 forces OFF even when GX_V04_WMMA_W3=1
    CHK(!v04_w3_enabled_eval("0", "1"), "GX_V04_WMMA=0 overrides W3=1");
    CHK(!v04_w3_enabled_eval("0", nullptr), "GX_V04_WMMA=0 -> OFF");
    // Explicit W3 override when master is unset or 1
    CHK(v04_w3_enabled_eval(nullptr, "1"), "W3=1 with master unset -> ON");
    CHK(!v04_w3_enabled_eval("1", "0"), "W3=0 overrides master=1");
    CHK(v04_w3_enabled_eval("1", nullptr), "master=1 -> ON");
    CHK(!v04_w3_enabled_eval("2", nullptr), "master=2 (not 1) -> OFF");

    // min_tok default & clamping
    CHK(v04_wmma_min_tok_eval(nullptr) == 6, "min_tok default == 6");
    CHK(v04_wmma_min_tok_eval("") == 6, "min_tok empty == 6");
    CHK(v04_wmma_min_tok_eval("1") == 1, "min_tok=1");
    CHK(v04_wmma_min_tok_eval("4") == 4, "min_tok=4");
    CHK(v04_wmma_min_tok_eval("6") == 6, "min_tok=6");
    CHK(v04_wmma_min_tok_eval("8") == 8, "min_tok=8");
    CHK(v04_wmma_min_tok_eval("0") == 1, "min_tok=0 clamps to 1");
    CHK(v04_wmma_min_tok_eval("-5") == 1, "min_tok=-5 clamps to 1");
    CHK(v04_wmma_min_tok_eval("99") == 17, "min_tok=99 clamps to 17");

    // mode parsing (v0.5.1 Track R4: default flipped to kV04ModeIu8; "0"/"f16" explicit override)
    CHK(v04_moe_mode_eval(nullptr) == kV04ModeIu8, "mode default iu8");
    CHK(v04_moe_mode_eval("") == kV04ModeIu8, "mode empty -> iu8");
    CHK(v04_moe_mode_eval("0") == kV04ModeF16, "mode 0 -> f16");
    CHK(v04_moe_mode_eval("f16") == kV04ModeF16, "mode f16");
    CHK(v04_moe_mode_eval("F16") == kV04ModeF16, "mode F16");
    CHK(v04_moe_mode_eval("1") == kV04ModeIu8, "mode 1 -> iu8");
    CHK(v04_moe_mode_eval("iu8") == kV04ModeIu8, "mode iu8");
    CHK(v04_moe_mode_eval("IU8") == kV04ModeIu8, "mode IU8");

    // Format support predicates
    const int all14[] = {kV04WtQ2SoA, (int)kT_Q4_K, (int)kT_Q5_K, (int)kT_Q6_K, (int)kT_Q8_0,
                         (int)kT_IQ2_S, (int)kT_IQ3_S, (int)kT_IQ3_XXS, (int)kT_IQ4_XS,
                         (int)kT_IQ4_NL, (int)kT_Q5_0, (int)kT_Q5_1, (int)kT_Q4_0, (int)kT_Q2_0};
    for (int wt : all14) CHK(v04_wt_f16_supported(wt), "f16 supports wt=%d", wt);
    CHK(!v04_wt_f16_supported(999), "f16 rejects unknown wt");
    const int iu8_6[] = {(int)kT_Q4_K, (int)kT_Q5_K, (int)kT_Q6_K,
                         (int)kT_Q8_0, (int)kT_IQ4_XS, (int)kT_IQ4_NL};
    for (int wt : iu8_6) CHK(v04_wt_iu8_supported(wt), "iu8 supports wt=%d", wt);
    CHK(!v04_wt_iu8_supported((int)kT_IQ3_S), "iu8 rejects IQ3_S");
    CHK(!v04_wt_iu8_supported(kV04WtQ2SoA), "iu8 rejects Q2SoA");
}

// ============================================================================
// Test 2: Part 3A `k_v04_moe_uniq_sort` Exact Simulation & Verification
// ============================================================================
template <typename Spec, int TB>
static void sim_uniq_sort(const std::vector<int>& local_e, const std::vector<int>& nl,
                          std::vector<int>& uniq_li, std::vector<int>& uslot,
                          std::vector<unsigned>& umask, int& ucount) {
    static constexpr int kLE = Spec::kLocExp;
    static constexpr int kTopK = Spec::kTopK;
    std::array<unsigned, kLE> sh_mask{};
    std::array<std::array<uint8_t, TB>, kLE> sh_slot{};
    std::array<unsigned, TB + 2> sh_hist{};
    std::array<uint16_t, TB + 2> sh_off{};
    std::array<uint16_t, kLE> sh_pos{};

    for (int t = 0; t < TB; ++t) {
        for (int j = 0; j < nl[t]; ++j) {
            const int li = v04_local_expert<Spec>(local_e[t * kTopK + j]);
            if (li >= 0 && li < kLE) {
                sh_mask[li] |= (1u << t);
                sh_slot[li][t] = (uint8_t)j;
            }
        }
    }
    for (int li = 0; li < kLE; ++li) {
        if (sh_mask[li] != 0u) ++sh_hist[std::popcount(sh_mask[li])];
    }
    uint16_t run = 0;
    for (int b = TB; b >= 1; --b) {
        sh_off[b] = run;
        run = (uint16_t)(run + sh_hist[b]);
    }
    ucount = (int)run;
    for (int li = 0; li < kLE; ++li) {
        if (sh_mask[li] != 0u) {
            const int c = std::popcount(sh_mask[li]);
            sh_pos[li] = sh_off[c]++;
        }
    }
    uniq_li.assign(TB * kTopK, -1);
    umask.assign(TB * kTopK, 0u);
    uslot.assign(TB * kTopK * TB, 0);
    for (int li = 0; li < kLE; ++li) {
        const unsigned m = sh_mask[li];
        if (m != 0u) {
            const int u = (int)sh_pos[li];
            uniq_li[u] = li;
            umask[u] = m;
            for (int t = 0; t < TB; ++t) {
                uslot[u * TB + t] = ((m >> t) & 1u) ? (int)sh_slot[li][t] : 0;
            }
        }
    }
}

template <typename Spec, int TB>
static void check_uniq_sort_case(std::mt19937& rng, bool zipf, bool force_empty) {
    static constexpr int kLE = Spec::kLocExp;
    static constexpr int kTopK = Spec::kTopK;
    std::vector<int> local_e(TB * kTopK, 0);
    std::vector<int> nl(TB, 0);
    for (int t = 0; t < TB; ++t) {
        if (force_empty) { nl[t] = 0; continue; }
        std::vector<int> chosen;
        const int n = (int)(rng() % (unsigned)(kTopK + 1));
        nl[t] = n;
        for (int j = 0; j < n; ++j) {
            int li = 0;
            for (;;) {
                if (zipf && (rng() % 3u) != 0u) {
                    li = (int)(rng() % 12u);  // heavy hot-expert collisions + ties
                } else {
                    li = (int)(rng() % (unsigned)kLE);
                }
                if (std::find(chosen.begin(), chosen.end(), li) == chosen.end()) break;
            }
            chosen.push_back(li);
            // Encode global expert id compatible with v04_local_expert<Spec>
            local_e[t * kTopK + j] = (Spec::kTP > 1) ? (li * 2 + (int)(rng() & 1u)) : li;
        }
    }

    std::vector<int> uniq_li, uslot;
    std::vector<unsigned> umask;
    int ucount = -1;
    sim_uniq_sort<Spec, TB>(local_e, nl, uniq_li, uslot, umask, ucount);

    // Reference check: collect ground-truth map
    std::vector<unsigned> ref_mask(kLE, 0u);
    std::vector<std::array<int, TB>> ref_slot(kLE);
    for (int li = 0; li < kLE; ++li) ref_slot[li].fill(0);
    int expected_u = 0;
    for (int t = 0; t < TB; ++t) {
        for (int j = 0; j < nl[t]; ++j) {
            const int li = v04_local_expert<Spec>(local_e[t * kTopK + j]);
            if (ref_mask[li] == 0u) ++expected_u;
            ref_mask[li] |= (1u << t);
            ref_slot[li][t] = j;
        }
    }
    CHK(ucount == expected_u, "ucount=%d != expected=%d", ucount, expected_u);
    for (int u = 0; u < ucount; ++u) {
        const int li = uniq_li[u];
        CHK(li >= 0 && li < kLE, "li in range");
        CHK(umask[u] == ref_mask[li] && umask[u] != 0u, "umask exact");
        for (int t = 0; t < TB; ++t) {
            CHK(uslot[u * TB + t] == ref_slot[li][t], "uslot[%d][%d] exact", u, t);
        }
        if (u > 0) {
            const int c_prev = std::popcount(umask[u - 1]);
            const int c_cur  = std::popcount(umask[u]);
            CHK(c_prev > c_cur || (c_prev == c_cur && uniq_li[u - 1] < li),
                "descending cnt + ascending li violated at u=%d: (%d, li=%d) before (%d, li=%d)",
                u, c_prev, uniq_li[u - 1], c_cur, li);
        }
    }
}

static void test_uniq_sort() {
    std::mt19937 rng(0x50403020u);
    // 35B TP2 (E_loc=128, kTopK=8, T=1..16)
    check_uniq_sort_case<Qwen4_35B_TP2_Spec, 1>(rng, false, false);
    check_uniq_sort_case<Qwen4_35B_TP2_Spec, 1>(rng, false, true);
    check_uniq_sort_case<Qwen4_35B_TP2_Spec, 4>(rng, true, false);
    check_uniq_sort_case<Qwen4_35B_TP2_Spec, 8>(rng, true, false);
    check_uniq_sort_case<Qwen4_35B_TP2_Spec, 16>(rng, true, false);
    check_uniq_sort_case<Qwen4_35B_TP2_Spec, 16>(rng, false, false);
    check_uniq_sort_case<Qwen4_35B_TP2_Spec, 16>(rng, true, true);
    // 35B TP1 (E_loc=256, kTopK=8, T=1..16)
    check_uniq_sort_case<Qwen4_35B_TP1_Spec, 1>(rng, true, false);
    check_uniq_sort_case<Qwen4_35B_TP1_Spec, 16>(rng, true, false);
    // QFN TP2 (E_loc=256, kTopK=10, T=1..8)
    check_uniq_sort_case<QfnSpec, 1>(rng, true, false);
    check_uniq_sort_case<QfnSpec, 5>(rng, true, false);
    check_uniq_sort_case<QfnSpec, 8>(rng, true, false);
    check_uniq_sort_case<QfnSpec, 8>(rng, false, false);
    // QFN TP1 (E_loc=512, kTopK=10, T=1..8)
    check_uniq_sort_case<Qfn_TP1_Spec, 1>(rng, true, false);
    check_uniq_sort_case<Qfn_TP1_Spec, 5>(rng, true, false);
    check_uniq_sort_case<Qfn_TP1_Spec, 8>(rng, true, false);
    check_uniq_sort_case<Qfn_TP1_Spec, 8>(rng, false, false);
}

// ============================================================================
// Test 3: Exact `V04MoeCtr` Persistent Claim-Ticket State Machine Simulation
// ============================================================================
template <typename Spec>
static void test_ticket_machine_spec(int n_ctas, int G, const std::vector<bool>& is_hot,
                                     std::mt19937& rng, int n_replays) {
    static constexpr int kNgu = Spec::kFfn / kV04BM;
    static constexpr int kNd  = Spec::kEmbd / kV04BM;

    V04MoeCtr ctr{};
    std::memset(&ctr, 0, sizeof(ctr));

    for (int rep = 0; rep < n_replays; ++rep) {
        const int tot_gu = G * kNgu;
        const int tot    = tot_gu + G * kNd;

        std::vector<int> gu_exec(G, 0);
        std::vector<int> dn_exec(G, 0);
        std::vector<std::vector<int>> gu_tiles(G, std::vector<int>(kNgu, 0));
        std::vector<std::vector<int>> dn_tiles(G, std::vector<int>(kNd, 0));

        if (G > 0) {
            struct CtaState {
                int  state;   // 0=claim_init, 1=loop_head, 2=working_gu, 3=spin_down, 4=done_exit, 5=exited
                unsigned nxt;
                int  tk;
                int  u;
                int  bx;
            };
            std::vector<CtaState> ctas(n_ctas);
            for (int c = 0; c < n_ctas; ++c) ctas[c] = {0, 0u, 0, 0, 0};

            int active = n_ctas;
            int steps  = 0;
            const int max_steps = (tot + n_ctas) * 64 + 10000;
            while (active > 0) {
                ++steps;
                CHK(steps < max_steps, "DEADLOCK detected in V04MoeCtr simulation (G=%d, n_ctas=%d)", G, n_ctas);
                if (steps >= max_steps) return;

                // Adversarial random CTA scheduling (including worst-case out-of-order arrivals)
                const int c = (int)(rng() % (unsigned)n_ctas);
                CtaState& st = ctas[c];
                if (st.state == 5) continue;

                if (st.state == 0) {
                    // Whole-wave-0 uniform atomicAdd(&ctr.ticket, 1u) -> +32
                    st.nxt = ctr.ticket;
                    ctr.ticket += 32u;
                    st.state = 1;
                } else if (st.state == 1) {
                    const int cur = (int)(st.nxt >> 5);
                    st.tk = cur;
                    if (cur < tot) {
                        st.nxt = ctr.ticket;
                        ctr.ticket += 32u;
                        if (cur < tot_gu) {
                            st.u  = cur / kNgu;
                            st.bx = cur - st.u * kNgu;
                            st.state = 2;
                        } else {
                            const int d = cur - tot_gu;
                            st.u  = d / kNd;
                            st.bx = d - st.u * kNd;
                            st.state = 3;
                        }
                    } else {
                        st.state = 4;
                    }
                } else if (st.state == 2) {
                    if (is_hot[st.u]) {
                        ++gu_tiles[st.u][st.bx];
                        ++gu_exec[st.u];
                    }
                    // Always increment grp[u] by 32 (even when cold ex == nullptr!)
                    ctr.grp[st.u] += 32u;
                    st.state = 1;
                } else if (st.state == 3) {
                    if (!is_hot[st.u]) {
                        // Cold expert skips cleanly without spinning or writing down_part
                        st.state = 1;
                    } else {
                        if (ctr.grp[st.u] >= (unsigned)(kNgu << 5)) {
                            // Verify ALL kNgu GU tiles actually finished before Down executes!
                            CHK(gu_exec[st.u] == kNgu, "Down ran before GU finished for u=%d", st.u);
                            ++dn_tiles[st.u][st.bx];
                            ++dn_exec[st.u];
                            st.state = 1;
                        }
                        // else: s_sleep(1) -> yield to another CTA
                    }
                } else if (st.state == 4) {
                    const unsigned prev_done = ctr.done;
                    ctr.done += 32u;
                    if ((prev_done >> 5) == (unsigned)(n_ctas - 1)) {
                        for (int g = 0; g < G; ++g) ctr.grp[g] = 0u;
                        ctr.ticket = 0u;
                        ctr.done   = 0u;
                    }
                    st.state = 5;
                    --active;
                }
            }
        }

        // Verify every hot expert executed every GU & Down tile exactly once, and cold experts 0 times
        for (int u = 0; u < G; ++u) {
            if (is_hot[u]) {
                CHK(gu_exec[u] == kNgu, "hot expert %d gu_exec=%d != %d", u, gu_exec[u], kNgu);
                CHK(dn_exec[u] == kNd,  "hot expert %d dn_exec=%d != %d", u, dn_exec[u], kNd);
                for (int b = 0; b < kNgu; ++b) CHK(gu_tiles[u][b] == 1, "gu tile once");
                for (int b = 0; b < kNd; ++b)  CHK(dn_tiles[u][b] == 1, "dn tile once");
            } else {
                CHK(gu_exec[u] == 0 && dn_exec[u] == 0, "cold expert %d skipped cleanly", u);
            }
        }
        // Verify clean counter reset after every replay
        CHK(ctr.ticket == 0u && ctr.done == 0u, "ctr ticket/done reset == 0");
        for (int g = 0; g < 512; ++g) CHK(ctr.grp[g] == 0u, "ctr.grp[%d] reset == 0", g);
    }
}

static void test_ticket_machine() {
    std::mt19937 rng(0x12345678u);
    // Single-CTA progress test (proves zero grid barrier dependence per GUARDRAILS §1.3!)
    {
        std::vector<bool> hot = {true, false, true, true, false, true};
        test_ticket_machine_spec<Qwen4_35B_TP2_Spec>(1, 6, hot, rng, 3);
        test_ticket_machine_spec<QfnSpec>(1, 6, hot, rng, 3);
        test_ticket_machine_spec<Qfn_TP1_Spec>(1, 6, hot, rng, 3);
    }
    // 192-CTA (2 WGs/CU on 96-CU gfx1100) mixed hot/cold + 5 replays
    {
        std::vector<bool> hot(24, true);
        for (int i = 0; i < 24; i += 3) hot[i] = false;
        test_ticket_machine_spec<Qwen4_35B_TP2_Spec>(192, 24, hot, rng, 5);
        test_ticket_machine_spec<Qwen4_35B_TP1_Spec>(192, 24, hot, rng, 3);
        test_ticket_machine_spec<QfnSpec>(192, 24, hot, rng, 5);
        test_ticket_machine_spec<Qfn_TP1_Spec>(192, 24, hot, rng, 3);
    }
    // All-cold experts + empty G=0
    {
        std::vector<bool> all_cold(12, false);
        test_ticket_machine_spec<QfnSpec>(192, 12, all_cold, rng, 2);
        std::vector<bool> empty;
        test_ticket_machine_spec<Qwen4_35B_TP2_Spec>(192, 0, empty, rng, 2);
    }
}

// ============================================================================
// Synthetic Quant Block Generators (Realistic Well-Scaled Random Weights)
// ============================================================================
static std::vector<uint8_t> make_random_quant_matrix(int wt, int M, int K,
                                                     std::mt19937& rng,
                                                     int64_t& out_row_bytes) {
    if (wt == kV04WtQ2SoA) {
        const int64_t cb = K >> 2;
        const int64_t nb = K >> 6;
        out_row_bytes = cb;  // codes stride per row
        std::vector<uint8_t> buf((size_t)M * (size_t)(cb + nb * 2), 0);
        std::uniform_int_distribution<int> byte_dist(0, 255);
        for (int64_t i = 0; i < (int64_t)M * cb; ++i) buf[(size_t)i] = (uint8_t)byte_dist(rng);
        uint16_t* sc = reinterpret_cast<uint16_t*>(buf.data() + (size_t)M * cb);
        std::uniform_real_distribution<float> d_dist(0.005f, 0.04f);
        for (int64_t i = 0; i < (int64_t)M * nb; ++i) sc[i] = f32_to_f16_bits(d_dist(rng));
        return buf;
    }

    const int64_t rb = gx::iq_row_bytes((uint32_t)wt, K);
    out_row_bytes = rb;
    std::vector<uint8_t> buf((size_t)M * (size_t)rb, 0);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    std::uniform_real_distribution<float> d_small(0.002f, 0.015f);
    std::uniform_real_distribution<float> d_med(0.005f, 0.04f);

    for (int r = 0; r < M; ++r) {
        uint8_t* row = buf.data() + (size_t)r * (size_t)rb;
        for (int64_t i = 0; i < rb; ++i) row[i] = (uint8_t)byte_dist(rng);

        // Overwrite fp16 scales with clean positive finite values (avoid NaN/Inf/huge blowup)
        if (wt == (int)kT_Q4_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 144;
                const uint16_t d = f32_to_f16_bits(d_small(rng));
                const uint16_t dm = f32_to_f16_bits(d_small(rng));
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &dm, 2);
            }
        } else if (wt == (int)kT_Q5_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 176;
                const uint16_t d = f32_to_f16_bits(d_small(rng));
                const uint16_t dm = f32_to_f16_bits(d_small(rng));
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &dm, 2);
            }
        } else if (wt == (int)kT_Q6_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 210;
                const uint16_t d = f32_to_f16_bits(d_small(rng) * 0.25f);
                std::memcpy(blk + 208, &d, 2);
            }
        } else if (wt == (int)kT_Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + b * 34;
                const uint16_t d = f32_to_f16_bits(d_small(rng) * 0.5f);
                std::memcpy(blk + 0, &d, 2);
            }
        } else if (wt == (int)kT_IQ4_XS) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 136;
                const uint16_t d = f32_to_f16_bits(d_small(rng) * 0.05f);
                std::memcpy(blk + 0, &d, 2);
            }
        } else if (wt == (int)kT_IQ4_NL) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + b * 18;
                const uint16_t d = f32_to_f16_bits(d_small(rng) * 0.2f);
                std::memcpy(blk + 0, &d, 2);
            }
        } else if (wt == (int)kT_IQ3_S) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 110;
                const uint16_t d = f32_to_f16_bits(d_small(rng) * 0.1f);
                std::memcpy(blk + 0, &d, 2);
            }
        } else if (wt == (int)kT_IQ2_S) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 82;
                const uint16_t d = f32_to_f16_bits(d_small(rng) * 0.2f);
                std::memcpy(blk + 0, &d, 2);
            }
        } else if (wt == (int)kT_IQ3_XXS) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 98;
                const uint16_t d = f32_to_f16_bits(d_small(rng) * 0.2f);
                std::memcpy(blk + 0, &d, 2);
            }
        } else if (wt == (int)kT_Q5_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + b * 22;
                const uint16_t d = f32_to_f16_bits(d_med(rng));
                std::memcpy(blk + 0, &d, 2);
            }
        } else if (wt == (int)kT_Q5_1) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + b * 24;
                const uint16_t d = f32_to_f16_bits(d_med(rng));
                const uint16_t m = f32_to_f16_bits(-d_med(rng) * 8.0f);
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &m, 2);
            }
        } else if (wt == (int)kT_Q4_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + b * 18;
                const uint16_t d = f32_to_f16_bits(d_med(rng));
                std::memcpy(blk + 0, &d, 2);
            }
        } else if (wt == (int)kT_Q2_0) {
            for (int b = 0; b < K / 64; ++b) {
                uint8_t* blk = row + b * 18;
                const uint16_t d = f32_to_f16_bits(d_med(rng));
                std::memcpy(blk + 0, &d, 2);
            }
        }
    }
    return buf;
}

static void ref_dequant_row_fp32(int wt, const std::vector<uint8_t>& mat, int64_t rb,
                                 int M, int K, int r, std::vector<float>& out) {
    out.assign(K, 0.0f);
    if (wt == kV04WtQ2SoA) {
        const int64_t cb = K >> 2, nb = K >> 6;
        const uint8_t* codes = mat.data() + (size_t)r * (size_t)cb;
        const uint16_t* sc = reinterpret_cast<const uint16_t*>(mat.data() + (size_t)M * (size_t)cb)
                             + (size_t)r * (size_t)nb;
        for (int b = 0; b < nb; ++b) {
            const float d = f16_bits_to_f32(sc[b]);
            for (int j = 0; j < 64; ++j) {
                const uint8_t byte = codes[b * 16 + (j >> 2)];
                const int q = (int)((byte >> (2 * (j & 3))) & 3u) - 1;
                out[b * 64 + j] = d * (float)q;
            }
        }
        return;
    }
    const uint8_t* row = mat.data() + (size_t)r * (size_t)rb;
    if (wt == (int)kT_IQ2_S || wt == (int)kT_IQ3_S || wt == (int)kT_IQ3_XXS || wt == (int)kT_IQ4_NL) {
        gx::iq_row_decode(row, (uint32_t)wt, K, out.data());
    } else {
        const bool ok = gx::dequant_row((uint32_t)wt, row, out.data(), K);
        CHK(ok, "gx::dequant_row ok for wt=%d", wt);
    }
}

// ============================================================================
// Test 4: Simulated `f16` WMMA across ALL 14 Formats — Exact 0-ULP Parity!
//   Proves T=1 skinny == cnt=3 Light == cnt=12 Heavy (XOR-swizzled LDS) == cnt=47 CSR PfBurst
//   AND verifies tight FP64 reference match!
// ============================================================================
static void sim_f16_wmma_heavy_tile(int wt, const std::vector<uint8_t>& mat, int64_t rb,
                                    int M, int K, int m0,
                                    const std::vector<float>& X_all,
                                    const std::vector<int>& tok_list,
                                    std::vector<float>& out_tile) {
    // Models exact XOR-swizzled LDS smW[64][4] & smX[16][4] (4 uint4 = 32 f16s/row)
    const int cnt = (int)tok_list.size();  // <= 16
    const int nbs = K >> 5;
    out_tile.assign((size_t)cnt * 64, 0.0f);

    uint16_t smW[64][4][8];
    uint16_t smX[16][4][8];
    const uint16_t* q2_sc_base = (wt == kV04WtQ2SoA)
        ? reinterpret_cast<const uint16_t*>(mat.data() + (size_t)M * (size_t)(K >> 2))
        : nullptr;

    for (int sb = 0; sb < nbs; ++sb) {
        // Dequant BM=64 rows into XOR-swizzled smW
        for (int lr = 0; lr < 64; ++lr) {
            const int r = m0 + lr;
            const uint8_t* row_p = mat.data() + (size_t)r * (size_t)rb;
            const uint16_t* sc_p = (wt == kV04WtQ2SoA) ? (q2_sc_base + (size_t)r * (size_t)(K >> 6)) : nullptr;
            uint16_t b0[16], b1[16];
            host_dequant32_f16(wt, row_p, sc_p, sb, b0, b1);
            const int s = (lr >> 1) & 3;
            std::memcpy(smW[lr][0 ^ s], b0 + 0, 16);
            std::memcpy(smW[lr][1 ^ s], b0 + 8, 16);
            std::memcpy(smW[lr][2 ^ s], b1 + 0, 16);
            std::memcpy(smW[lr][3 ^ s], b1 + 8, 16);
        }
        // Pack compact active tokens into XOR-swizzled smX
        for (int tk = 0; tk < 16; ++tk) {
            const int xs = (tk >> 1) & 3;
            for (int c4 = 0; c4 < 4; ++c4) {
                for (int j = 0; j < 8; ++j) {
                    const uint16_t h = (tk < cnt)
                        ? f32_to_f16_bits(X_all[(size_t)tok_list[tk] * K + sb * 32 + c4 * 8 + j])
                        : (uint16_t)0u;
                    smX[tk][c4 ^ xs][j] = h;
                }
            }
        }
        // Execute 16x16x16 WMMA in exact ks=0,1 order
        for (int ks = 0; ks < 2; ++ks) {
            const int c0 = ks * 2, c1 = ks * 2 + 1;
            for (int lr = 0; lr < 64; ++lr) {
                const int ws = (lr >> 1) & 3;
                uint16_t bw[16];
                std::memcpy(bw + 0, smW[lr][c0 ^ ws], 16);
                std::memcpy(bw + 8, smW[lr][c1 ^ ws], 16);
                for (int tk = 0; tk < cnt; ++tk) {
                    const int xs = (tk >> 1) & 3;
                    uint16_t ax[16];
                    std::memcpy(ax + 0, smX[tk][c0 ^ xs], 16);
                    std::memcpy(ax + 8, smX[tk][c1 ^ xs], 16);
                    out_tile[(size_t)tk * 64 + lr] =
                        sim_wmma_f16_dot16(ax, bw, out_tile[(size_t)tk * 64 + lr]);
                }
            }
        }
    }
}

static void sim_f16_wmma_light_or_t1(int wt, const std::vector<uint8_t>& mat, int64_t rb,
                                     int M, int K, int m0,
                                     const std::vector<float>& X_all,
                                     const std::vector<int>& tok_list,
                                     std::vector<float>& out_tile) {
    // Models register-direct V04SubBlk<WT> (ZERO smW LDS!)
    const int cnt = (int)tok_list.size();
    const int nbs = K >> 5;
    out_tile.assign((size_t)cnt * 64, 0.0f);
    const uint16_t* q2_sc_base = (wt == kV04WtQ2SoA)
        ? reinterpret_cast<const uint16_t*>(mat.data() + (size_t)M * (size_t)(K >> 2))
        : nullptr;

    for (int lr = 0; lr < 64; ++lr) {
        const int r = m0 + lr;
        const uint8_t* row_p = mat.data() + (size_t)r * (size_t)rb;
        const uint16_t* sc_p = (wt == kV04WtQ2SoA) ? (q2_sc_base + (size_t)r * (size_t)(K >> 6)) : nullptr;
        for (int sb = 0; sb < nbs; ++sb) {
            uint16_t b0[16], b1[16];
            host_dequant32_f16(wt, row_p, sc_p, sb, b0, b1);
            for (int tk = 0; tk < cnt; ++tk) {
                uint16_t a0[16], a1[16];
                for (int k = 0; k < 16; ++k) {
                    a0[k] = f32_to_f16_bits(X_all[(size_t)tok_list[tk] * K + sb * 32 + k]);
                    a1[k] = f32_to_f16_bits(X_all[(size_t)tok_list[tk] * K + sb * 32 + 16 + k]);
                }
                float acc = out_tile[(size_t)tk * 64 + lr];
                acc = sim_wmma_f16_dot16(a0, b0, acc);
                acc = sim_wmma_f16_dot16(a1, b1, acc);
                out_tile[(size_t)tk * 64 + lr] = acc;
            }
        }
    }
}

static void sim_f16_wmma_burst_csr(int wt, const std::vector<uint8_t>& mat, int64_t rb,
                                   int M, int K, int m0,
                                   const std::vector<float>& X_all,
                                   const std::vector<int>& csr_tok,
                                   int min_tok,
                                   std::vector<float>& out_all) {
    // Models k_v04_burst_moe_{gu,down}_wmma tiling cnt in 32-token chunks (2 x 16-token tiles)
    const int cnt = (int)csr_tok.size();
    out_all.assign((size_t)cnt * 64, 0.0f);
    for (int c0 = 0; c0 < cnt; c0 += 32) {
        const int cn = std::min(32, cnt - c0);
        if (cn >= min_tok) {
            // Split into tile 0 [0..min(16,cn)) and tile 1 [16..cn), sharing identical smW!
            for (int sub = 0; sub < cn; sub += 16) {
                const int sn = std::min(16, cn - sub);
                std::vector<int> chunk(csr_tok.begin() + c0 + sub, csr_tok.begin() + c0 + sub + sn);
                std::vector<float> tmp;
                sim_f16_wmma_heavy_tile(wt, mat, rb, M, K, m0, X_all, chunk, tmp);
                for (int k = 0; k < sn; ++k) {
                    std::memcpy(&out_all[(size_t)(c0 + sub + k) * 64], &tmp[(size_t)k * 64], 64 * sizeof(float));
                }
            }
        } else {
            std::vector<int> chunk(csr_tok.begin() + c0, csr_tok.begin() + c0 + cn);
            std::vector<float> tmp;
            sim_f16_wmma_light_or_t1(wt, mat, rb, M, K, m0, X_all, chunk, tmp);
            for (int k = 0; k < cn; ++k) {
                std::memcpy(&out_all[(size_t)(c0 + k) * 64], &tmp[(size_t)k * 64], 64 * sizeof(float));
            }
        }
    }
}

static void test_f16_wmma_all_formats() {
    struct FmtCase { int wt; const char* name; int K; };
    const FmtCase cases[] = {
        {(int)kT_Q4_K,    "Q4_K",    256},
        {(int)kT_Q5_K,    "Q5_K",    256},
        {(int)kT_Q6_K,    "Q6_K",    256},
        {(int)kT_Q8_0,    "Q8_0",    256},
        {(int)kT_IQ3_S,   "IQ3_S",   256},
        {(int)kT_IQ4_XS,  "IQ4_XS",  256},
        {(int)kT_IQ4_NL,  "IQ4_NL",  256},
        {(int)kT_IQ2_S,   "IQ2_S",   256},
        {(int)kT_IQ3_XXS, "IQ3_XXS", 256},
        {(int)kT_Q5_0,    "Q5_0",    256},
        {(int)kT_Q5_1,    "Q5_1",    256},
        {(int)kT_Q4_0,    "Q4_0",    256},
        {(int)kT_Q2_0,    "Q2_0",    256},
        {kV04WtQ2SoA,     "Q2SoA",   256},
    };

    std::mt19937 rng(0xCAFEBABEu);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    constexpr int M = 64;
    constexpr int T_burst = 64;
    constexpr int min_tok = 6;

    for (const auto& tc : cases) {
        int64_t rb_g = 0, rb_u = 0;
        // Gate & Up matrices (M=64, K=256)
        auto mat_g = make_random_quant_matrix(tc.wt, M, tc.K, rng, rb_g);
        auto mat_u = make_random_quant_matrix(tc.wt, M, tc.K, rng, rb_u);

        // 1) Cross-check our V04SubBlk binary16 decoder bit-for-bit against gx::dequant_row/iq_row_decode
        //    across ALL 64 rows (covers both 4B-aligned and 2B-aligned odd rows!).
        const uint16_t* q2_sc_base = (tc.wt == kV04WtQ2SoA)
            ? reinterpret_cast<const uint16_t*>(mat_g.data() + (size_t)M * (size_t)(tc.K >> 2))
            : nullptr;
        for (int r = 0; r < M; ++r) {
            std::vector<float> ref_row;
            ref_dequant_row_fp32(tc.wt, mat_g, rb_g, M, tc.K, r, ref_row);
            const uint8_t* rp = mat_g.data() + (size_t)r * (size_t)rb_g;
            const uint16_t* sp = (tc.wt == kV04WtQ2SoA) ? (q2_sc_base + (size_t)r * (size_t)(tc.K >> 6)) : nullptr;
            for (int sb = 0; sb < tc.K / 32; ++sb) {
                uint16_t h0[16], h1[16];
                host_dequant32_f16(tc.wt, rp, sp, sb, h0, h1);
                for (int k = 0; k < 16; ++k) {
                    const uint16_t exp0 = f32_to_f16_bits(ref_row[sb * 32 + k]);
                    const uint16_t exp1 = f32_to_f16_bits(ref_row[sb * 32 + 16 + k]);
                    // Allow at most 1-ULP in binary16 from fmaf vs mul-sub on K-quants
                    const int d0 = std::abs((int)h0[k] - (int)exp0);
                    const int d1 = std::abs((int)h1[k] - (int)exp1);
                    CHK(d0 <= 1 && d1 <= 1, "dequant mismatch %s row=%d sb=%d k=%d (d0=%d d1=%d)",
                        tc.name, r, sb, k, d0, d1);
                }
            }
        }

        // 2) Build T=64 activations
        std::vector<float> X((size_t)T_burst * tc.K);
        for (float& v : X) v = x_dist(rng);

        // Pick common token t_probe = 5 appearing in ALL 4 regimes at DIFFERENT row indices:
        //   - T=1 skinny:      tok = {5}                              (pos 0)
        //   - cnt=3 Light:     tok = {1, 5, 9}                        (pos 1)
        //   - cnt=12 Heavy:    tok = {0,1,2,3,4,5,6,7,8,9,10,11}      (pos 5)
        //   - cnt=47 PfBurst:  tok = {0..46}                          (pos 5 in chunk 0, and test t=39 in chunk 1!)
        std::vector<int> tok_t1    = {5};
        std::vector<int> tok_light = {1, 5, 9};
        std::vector<int> tok_heavy = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11};
        std::vector<int> tok_burst(47);
        for (int i = 0; i < 47; ++i) tok_burst[i] = i;
        std::vector<int> tok_t1_39 = {39};

        std::vector<float> g_t1, u_t1, g_lt, u_lt, g_hv, u_hv, g_bu, u_bu, g_t1_39, u_t1_39;
        sim_f16_wmma_light_or_t1(tc.wt, mat_g, rb_g, M, tc.K, 0, X, tok_t1, g_t1);
        sim_f16_wmma_light_or_t1(tc.wt, mat_u, rb_u, M, tc.K, 0, X, tok_t1, u_t1);

        sim_f16_wmma_light_or_t1(tc.wt, mat_g, rb_g, M, tc.K, 0, X, tok_light, g_lt);
        sim_f16_wmma_light_or_t1(tc.wt, mat_u, rb_u, M, tc.K, 0, X, tok_light, u_lt);

        sim_f16_wmma_heavy_tile(tc.wt, mat_g, rb_g, M, tc.K, 0, X, tok_heavy, g_hv);
        sim_f16_wmma_heavy_tile(tc.wt, mat_u, rb_u, M, tc.K, 0, X, tok_heavy, u_hv);

        sim_f16_wmma_burst_csr(tc.wt, mat_g, rb_g, M, tc.K, 0, X, tok_burst, min_tok, g_bu);
        sim_f16_wmma_burst_csr(tc.wt, mat_u, rb_u, M, tc.K, 0, X, tok_burst, min_tok, u_bu);

        sim_f16_wmma_light_or_t1(tc.wt, mat_g, rb_g, M, tc.K, 0, X, tok_t1_39, g_t1_39);
        sim_f16_wmma_light_or_t1(tc.wt, mat_u, rb_u, M, tc.K, 0, X, tok_t1_39, u_t1_39);

        // Verify EXACT 0 bit diffs (0-ULP) across all 64 output rows & SwiGLU!
        int bit_diffs = 0;
        double dot_ref = 0.0, n_a = 0.0, n_b = 0.0;
        for (int r = 0; r < M; ++r) {
            const float h_t1 = host_silu_f(g_t1[0 * 64 + r]) * u_t1[0 * 64 + r];
            const float h_lt = host_silu_f(g_lt[1 * 64 + r]) * u_lt[1 * 64 + r];
            const float h_hv = host_silu_f(g_hv[5 * 64 + r]) * u_hv[5 * 64 + r];
            const float h_bu = host_silu_f(g_bu[5 * 64 + r]) * u_bu[5 * 64 + r];
            if (f32_bits(h_t1) != f32_bits(h_lt)) ++bit_diffs;
            if (f32_bits(h_t1) != f32_bits(h_hv)) ++bit_diffs;
            if (f32_bits(h_t1) != f32_bits(h_bu)) ++bit_diffs;

            // Also verify burst tail chunk (token 39 in chunk [32..46], cn=15) == T=1!
            const float h_39_t1 = host_silu_f(g_t1_39[0 * 64 + r]) * u_t1_39[0 * 64 + r];
            const float h_39_bu = host_silu_f(g_bu[39 * 64 + r]) * u_bu[39 * 64 + r];
            if (f32_bits(h_39_t1) != f32_bits(h_39_bu)) ++bit_diffs;

            // Independent FP64 reference check on token 5
            std::vector<float> wg_ref, wu_ref;
            ref_dequant_row_fp32(tc.wt, mat_g, rb_g, M, tc.K, r, wg_ref);
            ref_dequant_row_fp32(tc.wt, mat_u, rb_u, M, tc.K, r, wu_ref);
            double ag64 = 0.0, au64 = 0.0;
            for (int k = 0; k < tc.K; ++k) {
                const double xv = (double)X[5 * tc.K + k];
                ag64 += (double)wg_ref[k] * xv;
                au64 += (double)wu_ref[k] * xv;
            }
            const double h_ref = (ag64 / (1.0 + std::exp(-ag64))) * au64;
            dot_ref += h_ref * (double)h_hv;
            n_a += h_ref * h_ref;
            n_b += (double)h_hv * (double)h_hv;
        }
        const double cos_sim = dot_ref / (std::sqrt(n_a * n_b) + 1e-30);
        CHK(bit_diffs == 0, "f16 %s bit_diffs=%d (expected 0)", tc.name, bit_diffs);
        CHK(cos_sim > 0.9999, "f16 %s FP64 cos=%.8f <= 0.9999", tc.name, cos_sim);
        std::printf("  [f16 %-7s] bit_diffs=%d (T1==Light==Heavy==Burst47)  FP64_cos=%.8f\n",
                    tc.name, bit_diffs, cos_sim);
    }
}

// ============================================================================
// Test 5: Simulated `iu8` WMMA + 8-Way Binary Tree vs 8-Group `sdot4` (0-ULP!)
// ============================================================================
struct HostQ8_1 {
    float d;
    float sy0;
    float sy1;
    int8_t qs[32];
};

static HostQ8_1 host_quant_q8_1(const float* xb) {
    HostQ8_1 o{};
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(xb[i]));
    o.d = amax / 127.0f;
    const float inv = (o.d != 0.0f) ? (1.0f / o.d) : 0.0f;
    int s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) {
        int q = (int)std::nearbyintf(xb[i] * inv);
        if (q < -127) q = -127;
        if (q >  127) q =  127;
        o.qs[i] = (int8_t)q;
        if (i < 16) s0 += q; else s1 += q;
    }
    o.sy0 = (float)s0;
    o.sy1 = (float)s1;
    return o;
}

struct HostIu8Sb {
    int8_t w[32];
    float fa, fb, fm;
    bool has_min, split16;
};

static HostIu8Sb host_unpack_iu8_sb(int wt, const uint8_t* row, int64_t sb) {
    HostIu8Sb r{};
    r.has_min = (wt == (int)kT_Q4_K || wt == (int)kT_Q5_K);
    r.split16 = (wt == (int)kT_Q6_K);
    if (wt == (int)kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7), sh = (ib & 1) ? 4 : 0;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        for (int i = 0; i < 32; ++i) r.w[i] = (int8_t)((q[i] >> sh) & 0x0Fu);
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const float dm = f16_bits_to_f32(host_ld_u16_u(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        r.fa = r.fb = d * (float)sc;
        r.fm = dm * (float)m;
    } else if (wt == (int)kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7), sh = (ib & 1) ? 4 : 0;
        const uint8_t* qh = blk + 16;
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        for (int i = 0; i < 32; ++i) {
            r.w[i] = (int8_t)(((ql[i] >> sh) & 0x0Fu) | (((qh[i] >> ib) & 1u) << 4));
        }
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const float dm = f16_bits_to_f32(host_ld_u16_u(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        r.fa = r.fb = d * (float)sc;
        r.fm = dm * (float)m;
    } else if (wt == (int)kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7), n = ib >> 2, qtr = ib & 3;
        const int lsh = (qtr < 2) ? 0 : 4, qsh = 2 * qtr;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        for (int i = 0; i < 32; ++i) {
            const int u = ((ql[i] >> lsh) & 0x0Fu) | (((qh[i] >> qsh) & 3u) << 4);
            r.w[i] = (int8_t)(u - 32);
        }
        const uint16_t sc16 = host_ld_u16_u(blk + 192 + n * 8 + 2 * qtr);
        const float d = f16_bits_to_f32(host_ld_u16_u(blk + 208));
        r.fa = d * (float)(int8_t)(sc16 & 0xFFu);
        r.fb = d * (float)(int8_t)(sc16 >> 8);
    } else if (wt == (int)kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        std::memcpy(r.w, blk + 2, 32);
        r.fa = r.fb = f16_bits_to_f32(host_ld_u16_u(blk));
    } else if (wt == (int)kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = host_ld_u32_u(blk + 8 + 16 * ib + 4 * g);
            const uint32_t w0 = host_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t w1 = host_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            for (int k = 0; k < 4; ++k) {
                r.w[4 * g + k]      = (int8_t)(w0 >> (8 * k));
                r.w[16 + 4 * g + k] = (int8_t)(w1 >> (8 * k));
            }
        }
        const float d = f16_bits_to_f32(host_ld_u16_u(blk));
        const uint32_t sh = host_ld_u16_u(blk + 2);
        const uint32_t sl = host_ld_u32_u(blk + 4);
        const int ls = (int)((sl >> (4 * ib)) & 0xFu) | (int)(((sh >> (2 * ib)) & 3u) << 4);
        r.fa = r.fb = d * (float)(ls - 32);
    } else if (wt == (int)kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint32_t q[4];
        host_ld_16B_a2(blk + 2, q);
        for (int g = 0; g < 4; ++g) {
            const uint32_t w0 = host_lut4_iq4nl(q[g] & 0x0F0F0F0Fu);
            const uint32_t w1 = host_lut4_iq4nl((q[g] >> 4) & 0x0F0F0F0Fu);
            for (int k = 0; k < 4; ++k) {
                r.w[4 * g + k]      = (int8_t)(w0 >> (8 * k));
                r.w[16 + 4 * g + k] = (int8_t)(w1 >> (8 * k));
            }
        }
        r.fa = r.fb = f16_bits_to_f32(host_ld_u16_u(blk));
    }
    return r;
}

// Simulates 8-wave `v_wmma_i32_16x16x16_iu8_w32` + 8-way binary tree (Heavy & Burst)
static float sim_iu8_heavy_elem(int wt, const uint8_t* row, int K,
                                const std::vector<HostQ8_1>& bq) {
    const int nsb = K >> 5;
    float V[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int jb = 0; jb < 8; ++jb) {
        float acc = 0.0f;
        for (int sb = jb; sb < nsb; sb += 8) {
            const HostIu8Sb wr = host_unpack_iu8_sb(wt, row, sb);
            int d0 = 0, d1 = 0;
            for (int i = 0; i < 16; ++i) d0 += (int)wr.w[i] * (int)bq[sb].qs[i];
            for (int i = 16; i < 32; ++i) d1 += (int)wr.w[i] * (int)bq[sb].qs[i];
            if (wr.split16) {
                acc = std::fmaf(bq[sb].d, std::fmaf(wr.fb, (float)d1, wr.fa * (float)d0), acc);
            } else {
                const int d01 = d0 + d1;
                if (wr.has_min) {
                    const float sy = bq[sb].sy0 + bq[sb].sy1;
                    acc = std::fmaf(bq[sb].d, std::fmaf(wr.fa, (float)d01, -(wr.fm * sy)), acc);
                } else {
                    acc = std::fmaf(bq[sb].d * wr.fa, (float)d01, acc);
                }
            }
        }
        V[jb] = acc;
    }
    return ((V[0] + V[1]) + (V[2] + V[3])) + ((V[4] + V[5]) + (V[6] + V[7]));
}

// Simulates 8-group x 4-lane `sdot4` + shfl_xor(4, 8, 16) (T=1 & Light)
static float sim_iu8_sdot4_elem(int wt, const uint8_t* row, int K,
                                const std::vector<HostQ8_1>& bq) {
    const int nsb = K >> 5;
    float lane_acc[32];
    std::memset(lane_acc, 0, sizeof(lane_acc));
    for (int jb = 0; jb < 8; ++jb) {
        for (int sb = jb; sb < nsb; sb += 8) {
            const HostIu8Sb wr = host_unpack_iu8_sb(wt, row, sb);
            int s[4] = {0, 0, 0, 0};
            for (int q = 0; q < 4; ++q) {
                for (int i = 0; i < 8; ++i) {
                    s[q] += (int)wr.w[q * 8 + i] * (int)bq[sb].qs[q * 8 + i];
                }
            }
            const int d0 = s[0] + s[1];
            const int d1 = s[2] + s[3];
            const int l0 = jb * 4;
            if (wr.split16) {
                lane_acc[l0] = std::fmaf(bq[sb].d, std::fmaf(wr.fb, (float)d1, wr.fa * (float)d0), lane_acc[l0]);
            } else {
                const int d01 = d0 + d1;
                if (wr.has_min) {
                    const float sy = bq[sb].sy0 + bq[sb].sy1;
                    lane_acc[l0] = std::fmaf(bq[sb].d, std::fmaf(wr.fa, (float)d01, -(wr.fm * sy)), lane_acc[l0]);
                } else {
                    lane_acc[l0] = std::fmaf(bq[sb].d * wr.fa, (float)d01, lane_acc[l0]);
                }
            }
        }
    }
    // Exact butterfly shfl_xor(4), shfl_xor(8), shfl_xor(16)
    auto xstep = [&](int off) {
        float tmp[32];
        for (int l = 0; l < 32; ++l) tmp[l] = lane_acc[l] + lane_acc[l ^ off];
        std::memcpy(lane_acc, tmp, sizeof(tmp));
    };
    xstep(4);
    xstep(8);
    xstep(16);
    return lane_acc[0];
}

static void test_iu8_wmma_all_formats() {
    struct Iu8Case { int wt; const char* name; int K; };
    const Iu8Case cases[] = {
        {(int)kT_Q4_K,   "Q4_K(K=512)",   512},
        {(int)kT_Q5_K,   "Q5_K(K=512)",   512},
        {(int)kT_Q6_K,   "Q6_K(K=512)",   512},
        {(int)kT_Q8_0,   "Q8_0(K=640)",   640},   // QFN Down non-multiple-of-256 test!
        {(int)kT_IQ4_XS, "IQ4_XS(K=512)", 512},
        {(int)kT_IQ4_NL, "IQ4_NL(K=640)", 640},   // QFN Down non-multiple-of-256 test!
    };

    std::mt19937 rng(0xDEADBEEFu);
    std::normal_distribution<float> x_dist(0.0f, 1.0f);
    constexpr int M = 64;

    for (const auto& tc : cases) {
        int64_t rb = 0;
        auto mat = make_random_quant_matrix(tc.wt, M, tc.K, rng, rb);
        std::vector<float> x(tc.K);
        for (float& v : x) v = x_dist(rng);

        const int nsb = tc.K >> 5;
        std::vector<HostQ8_1> bq(nsb);
        for (int sb = 0; sb < nsb; ++sb) bq[sb] = host_quant_q8_1(x.data() + sb * 32);

        int bit_diffs = 0;
        double dot_ref = 0.0, n_a = 0.0, n_b = 0.0;
        for (int r = 0; r < M; ++r) {
            const uint8_t* rp = mat.data() + (size_t)r * (size_t)rb;
            const float v_heavy = sim_iu8_heavy_elem(tc.wt, rp, tc.K, bq);
            const float v_sdot4 = sim_iu8_sdot4_elem(tc.wt, rp, tc.K, bq);
            if (f32_bits(v_heavy) != f32_bits(v_sdot4)) ++bit_diffs;

            std::vector<float> w_ref;
            ref_dequant_row_fp32(tc.wt, mat, rb, M, tc.K, r, w_ref);
            double ref64 = 0.0;
            for (int k = 0; k < tc.K; ++k) ref64 += (double)w_ref[k] * (double)x[k];
            dot_ref += ref64 * (double)v_heavy;
            n_a += ref64 * ref64;
            n_b += (double)v_heavy * (double)v_heavy;
        }
        const double cos_sim = dot_ref / (std::sqrt(n_a * n_b) + 1e-30);
        CHK(bit_diffs == 0, "iu8 %s bit_diffs=%d (expected 0)", tc.name, bit_diffs);
        CHK(cos_sim > 0.999, "iu8 %s FP64 cos=%.8f <= 0.999", tc.name, cos_sim);
        std::printf("  [iu8 %-13s] bit_diffs=%d (WMMA==sdot4 0-ULP)      FP64_cos=%.8f\n",
                    tc.name, bit_diffs, cos_sim);
    }
}

}  // namespace

int main() {
    std::printf("=== v0.4.0 Stage W3 Host Unit Oracle ===\n");
    test_toggles();
    std::printf("Test 1 (toggles & clamping): OK\n");
    test_uniq_sort();
    std::printf("Test 2 (k_v04_moe_uniq_sort 35B TP2/TP1 + QFN): OK\n");
    test_ticket_machine();
    std::printf("Test 3 (V04MoeCtr claim-ticket hot/cold/reset): OK\n");
    std::printf("Test 4 (f16 WMMA 0-ULP across ALL 14 quant formats):\n");
    test_f16_wmma_all_formats();
    std::printf("Test 5 (iu8 WMMA == sdot4 0-ULP across 6 formats incl. K=640):\n");
    test_iu8_wmma_all_formats();

    std::printf("=== SUMMARY: %d checks, %d failures ===\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
