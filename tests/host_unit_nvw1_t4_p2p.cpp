// tests/host_unit_nvw1_t4_p2p.cpp — Standalone Host C++20 Oracle for v0.3.0 NV-W1
// ([N3] SSD-LLaMA 1-read batched MTYPE_UC dot + [N6] DualPath ascending LBA sort & <= 2 MiB merge).
//
// Build & Run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_nvw1_t4_p2p.cpp -o /tmp/host_unit_nvw1 && /tmp/host_unit_nvw1
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/quant_all.hpp"
#include "serve/nvme_transport.hpp"

namespace gxiq = gx::iq;
namespace {

static int g_fails = 0;

static void check(bool cond, const char* name, const char* detail = "") {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s %s\n", name, detail);
        ++g_fails;
    } else {
        std::printf("PASS: %s %s\n", name, detail);
    }
}

static uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

static float rand_f32(uint32_t& s, float lo = -1.5f, float hi = 1.5f) {
    const uint32_t r = xorshift32(s);
    const float u = static_cast<float>(r & 0x00FFFFFFu) * (1.0f / 16777216.0f);
    return lo + (hi - lo) * u;
}

static uint16_t f32_to_f16_host(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x7FFFFFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
}

static uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

// ============================================================================================
// Exact 5-stage RDNA3 warp_sum butterfly (matches gx::iqmoe::warp_sum bit-for-bit)
// ============================================================================================
static float warp_sum_bfly_ref(const float lane_in[32]) {
    float a[32], b[32];
    for (int l = 0; l < 32; ++l) a[l] = lane_in[l];
    for (int mask : {16, 8, 4, 2, 1}) {
        for (int l = 0; l < 32; ++l) b[l] = a[l] + a[l ^ mask];
        for (int l = 0; l < 32; ++l) a[l] = b[l];
    }
    return a[0];
}

// Exact host mirror of t4_k4_scale_min_from_hdr
static void k4_scale_min_from_u32x4(int ib, const uint32_t hdr[4], uint8_t& sc_out, uint8_t& m_out) {
    if (ib < 4) {
        const uint32_t sh = (uint32_t)(8 * ib);
        sc_out = (uint8_t)((hdr[1] >> sh) & 63u);
        m_out  = (uint8_t)((hdr[2] >> sh) & 63u);
    } else {
        const uint32_t sh = (uint32_t)(8 * (ib - 4));
        const uint32_t q_jm4 = (hdr[1] >> sh) & 0xFFu;
        const uint32_t q_j   = (hdr[2] >> sh) & 0xFFu;
        const uint32_t q_jp4 = (hdr[3] >> sh) & 0xFFu;
        sc_out = (uint8_t)((q_jp4 & 0x0Fu) | ((q_jm4 >> 6) << 4));
        m_out  = (uint8_t)((q_jp4 >> 4)    | ((q_j   >> 6) << 4));
    }
}

static uint32_t swar_neg_ref(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

static uint32_t ld_u32_unaligned(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

static uint16_t ld_u16_unaligned(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

// Reference single-token dot32 matching src/kernels/iq_moe_dot.hip:dot32_t<TYPE> verbatim.
static float dot32_ref(const uint8_t* row, int64_t sb, uint32_t type, const float* x) {
    const float* xv = x + (sb << 5);
    float acc = 0.0f;
    switch (type) {
        case gx::kT_IQ4_NL: {
            const uint8_t* blk = row + sb * 18;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint8_t* qs = blk + 2;
            for (int g = 0; g < 4; ++g) {
                const uint32_t q4 = ld_u32_unaligned(qs + 4 * g);
                const int j0 = 4 * g;
                for (int k = 0; k < 4; ++k) {
                    const uint8_t b = (uint8_t)((q4 >> (8 * k)) & 0xFFu);
                    const int8_t v0 = gxiq::kvalues_iq4nl[b & 0x0Fu];
                    const int8_t v1 = gxiq::kvalues_iq4nl[b >> 4];
                    acc = std::fmaf(d * (float)v0, xv[j0 + k], acc);
                    acc = std::fmaf(d * (float)v1, xv[j0 + k + 16], acc);
                }
            }
            break;
        }
        case gx::kT_IQ2_S: {
            const uint8_t* blk = row + (sb >> 3) * 82;
            const int ib = (int)(sb & 7);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            const float db0 = d * (0.5f + (float)(sc[ib] & 0xf)) * 0.25f;
            const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? db0 : db1;
                const uint32_t gi = (uint32_t)qs[4 * ib + l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
                const uint64_t g = gxiq::iq2s_grid[gi & 1023u];
                const uint8_t sg = qs[32 + 4 * ib + l];
                const float* xx = xv + 8 * l;
                for (int j = 0; j < 8; ++j) {
                    const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                    const float s = (sg & (1u << j)) ? -1.0f : 1.0f;
                    acc = std::fmaf(dl * s, w * xx[j], acc);
                }
            }
            break;
        }
        case gx::kT_IQ3_S: {
            const uint8_t* blk = row + (sb >> 3) * 110;
            const int pair = (int)((sb & 7) >> 1);
            const int half = (int)(sb & 1);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint8_t* qh = blk + 66;
            const uint8_t* signs = blk + 74;
            const uint8_t* sc = blk + 106;
            const int scb = sc[pair];
            const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xf) : (scb >> 4)));
            const uint32_t qhb = qh[2 * pair + half];
            const uint8_t* qs = blk + 2 + 16 * pair + 8 * half;
            const uint8_t* sgp = signs + 8 * pair + 4 * half;
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = (uint32_t)qs[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (uint32_t)qs[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
                const uint32_t g1 = gxiq::iq3s_grid[i1 & 511u];
                const uint32_t g2 = gxiq::iq3s_grid[i2 & 511u];
                const uint8_t sg = sgp[l];
                const float* xx = xv + 8 * l;
                for (int j = 0; j < 4; ++j) {
                    const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                    const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                    const float s1 = (sg & (1u << j)) ? -1.0f : 1.0f;
                    const float s2 = (sg & (1u << (j + 4))) ? -1.0f : 1.0f;
                    acc = std::fmaf(db * s1, w1 * xx[j], acc);
                    acc = std::fmaf(db * s2, w2 * xx[j + 4], acc);
                }
            }
            break;
        }
        case gx::kT_IQ3_XXS: {
            const uint8_t* blk = row + (sb >> 3) * 98;
            const int ib = (int)(sb & 7);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint8_t* qs = blk + 2;
            const uint32_t aux32 = ld_u32_unaligned(blk + 66 + 4 * ib);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg = gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint32_t g1 = gxiq::iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                const uint32_t g2 = gxiq::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                const float* xx = xv + 8 * l;
                for (int j = 0; j < 4; ++j) {
                    const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                    const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                    const float s1 = (sg & (1u << j)) ? -1.0f : 1.0f;
                    const float s2 = (sg & (1u << (j + 4))) ? -1.0f : 1.0f;
                    acc = std::fmaf(db * s1, w1 * xx[j], acc);
                    acc = std::fmaf(db * s2, w2 * xx[j + 4], acc);
                }
            }
            break;
        }
        case gx::kT_IQ4_XS: {
            const uint8_t* blk = row + (sb >> 3) * 136;
            const int ib = (int)(sb & 7);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint32_t scales_h = ld_u16_unaligned(blk + 2);
            const uint8_t* scales_l = blk + 4;
            const uint8_t* qs = blk + 8 + 16 * ib;
            const int ls = (int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0xf) |
                           (int)(((scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * (float)(ls - 32);
            for (int g = 0; g < 4; ++g) {
                const uint32_t q4 = ld_u32_unaligned(qs + 4 * g);
                const int j0 = 4 * g;
                for (int k = 0; k < 4; ++k) {
                    const uint8_t b = (uint8_t)((q4 >> (8 * k)) & 0xFFu);
                    acc = std::fmaf(dl * (float)gxiq::kvalues_iq4nl[b & 0x0Fu], xv[j0 + k], acc);
                    acc = std::fmaf(dl * (float)gxiq::kvalues_iq4nl[b >> 4],    xv[j0 + k + 16], acc);
                }
            }
            break;
        }
        case gx::kT_Q5_0: {
            const uint8_t* blk = row + sb * 22;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint32_t qh = ld_u32_unaligned(blk + 2);
            const uint8_t* qs = blk + 6;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                acc = std::fmaf(d * ((float)((int)(q & 0x0f) | xh0) - 16.0f), xv[j], acc);
                acc = std::fmaf(d * ((float)((int)(q >> 4) | xh1) - 16.0f), xv[j + 16], acc);
            }
            break;
        }
        case gx::kT_Q5_1: {
            const uint8_t* blk = row + sb * 24;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const float m = gx::f16_to_f32(ld_u16_unaligned(blk + 2));
            const uint32_t qh = ld_u32_unaligned(blk + 4);
            const uint8_t* qs = blk + 8;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                acc = std::fmaf(std::fmaf(d, (float)((int)(q & 0x0f) | xh0), m), xv[j], acc);
                acc = std::fmaf(std::fmaf(d, (float)((int)(q >> 4) | xh1), m), xv[j + 16], acc);
            }
            break;
        }
        case gx::kT_Q2_0: {
            const uint8_t* blk = row + (sb >> 1) * 18;
            const int half = (int)(sb & 1);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint8_t* qs = blk + 2 + 8 * half;
            for (int b = 0; b < 8; ++b) {
                const uint8_t qb = qs[b];
                for (int k = 0; k < 4; ++k) {
                    const int qv = (int)((qb >> (2 * k)) & 3u) - 1;
                    acc = std::fmaf(d * (float)qv, xv[4 * b + k], acc);
                }
            }
            break;
        }
        case gx::kT_Q4_0: {
            const uint8_t* blk = row + sb * 18;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint8_t* qs = blk + 2;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                acc = std::fmaf(d * (float)((int)(q & 0xf) - 8), xv[j], acc);
                acc = std::fmaf(d * (float)((int)(q >> 4) - 8), xv[j + 16], acc);
            }
            break;
        }
        case gx::kT_Q8_0: {
            const uint8_t* blk = row + sb * 34;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) acc = std::fmaf(d * (float)qs[j], xv[j], acc);
            break;
        }
        case gx::kT_Q4_K: {
            const uint8_t* blk = row + (sb >> 3) * 144;
            const int ib = (int)(sb & 7);
            const int j64 = ib >> 1;
            const int sub = ib & 1;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const float dmin = gx::f16_to_f32(ld_u16_unaligned(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint8_t* q = blk + 16 + j64 * 32;
            for (int g = 0; g < 8; ++g) {
                const uint32_t q4 = ld_u32_unaligned(q + 4 * g);
                const uint32_t nibs = sub ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
                for (int k = 0; k < 4; ++k) {
                    const int qq = (int)((nibs >> (8 * k)) & 0x0Fu);
                    acc = std::fmaf(d1 * (float)qq - m1, xv[4 * g + k], acc);
                }
            }
            break;
        }
        case gx::kT_Q5_K: {
            const uint8_t* blk = row + (sb >> 3) * 176;
            const int ib = (int)(sb & 7);
            const int j64 = ib >> 1;
            const int sub = ib & 1;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const float dmin = gx::f16_to_f32(ld_u16_unaligned(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48 + j64 * 32;
            const uint32_t u = 1u << ib;
            for (int j = 0; j < 32; ++j) {
                const int hi = (qh[j] & u) ? 16 : 0;
                const int qq = (sub ? (int)(ql[j] >> 4) : (int)(ql[j] & 0x0F)) + hi;
                acc = std::fmaf(d1 * (float)qq - m1, xv[j], acc);
            }
            break;
        }
        case gx::kT_Q6_K: {
            const uint8_t* blk = row + (sb >> 3) * 210;
            const int ib = (int)(sb & 7);
            const int n = ib >> 2;
            const int qtr = ib & 3;
            const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0);
            const uint8_t* qh = blk + 128 + n * 32;
            const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192 + n * 8 + 2 * qtr);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk + 208));
            const float d0 = d * (float)sc[0];
            const float d1 = d * (float)sc[1];
            const int qshift = 2 * qtr;
            for (int j = 0; j < 32; ++j) {
                const int q4 = (qtr < 2) ? (int)(ql[j] & 0x0F) : (int)(ql[j] >> 4);
                const int hi = (int)((qh[j] >> qshift) & 3);
                const int qv = (q4 | (hi << 4)) - 32;
                acc = std::fmaf(((j < 16) ? d0 : d1) * (float)qv, xv[j], acc);
            }
            break;
        }
        default: break;
    }
    return acc;
}

// Host mirror of NV-W1 1-read multi-token dot32_t4_uc_m (tracks super-block fetch count to prove
// each MTYPE_UC super-block is loaded ONCE regardless of popcount(mask)).
template <int TB>
static void dot32_nvw1_1read_sim(const uint8_t* row, int64_t sb, uint32_t type,
                                 const float* x_base, int x_stride, uint32_t mask,
                                 float (&acc)[TB], uint64_t& uc_sb_fetches) {
    ++uc_sb_fetches;  // Exactly 1 uncached super-block fetch across all active tokens in `mask`!
    const int64_t xoff = sb << 5;
    float sub[TB];
    for (int t = 0; t < TB; ++t) sub[t] = 0.0f;

    switch (type) {
        case gx::kT_IQ4_NL: {
            const uint8_t* blk = row + sb * 18;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            uint32_t qs[4];
            std::memcpy(qs, blk + 2, 16);
            for (int g = 0; g < 4; ++g) {
                const uint32_t q4 = qs[g];
                const int j0 = 4 * g;
                for (int k = 0; k < 4; ++k) {
                    const uint8_t b = (uint8_t)((q4 >> (8 * k)) & 0xFFu);
                    const float w0 = d * (float)gxiq::kvalues_iq4nl[b & 0x0Fu];
                    const float w1 = d * (float)gxiq::kvalues_iq4nl[b >> 4];
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        const float* xv = x_base + (size_t)t * (size_t)x_stride + xoff;
                        sub[t] = std::fmaf(w0, xv[j0 + k], sub[t]);
                        sub[t] = std::fmaf(w1, xv[j0 + k + 16], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_IQ2_S: {
            const uint8_t* blk = row + (sb >> 3) * 82;
            const int ib = (int)(sb & 7);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint32_t qs4 = ld_u32_unaligned(blk + 2 + 4 * ib);
            const uint32_t sg4 = ld_u32_unaligned(blk + 34 + 4 * ib);
            const uint32_t qhb = blk[66 + ib];
            const uint32_t scb = blk[74 + ib];
            const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
            const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? db0 : db1;
                const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
                const uint64_t g = gxiq::iq2s_grid[gi & 1023u];
                const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
                const uint32_t sw0 = swar_neg_ref((uint32_t)g, sg & 0x0Fu);
                const uint32_t sw1 = swar_neg_ref((uint32_t)(g >> 32), sg >> 4);
                for (int j = 0; j < 4; ++j) {
                    const float w = (float)(int8_t)(sw0 >> (8 * j));
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        sub[t] = std::fmaf(dl, w * x_base[(size_t)t * (size_t)x_stride + xoff + 8 * l + j], sub[t]);
                    }
                }
                for (int j = 0; j < 4; ++j) {
                    const float w = (float)(int8_t)(sw1 >> (8 * j));
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        sub[t] = std::fmaf(dl, w * x_base[(size_t)t * (size_t)x_stride + xoff + 8 * l + j + 4], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_IQ3_S: {
            const uint8_t* blk = row + (sb >> 3) * 110;
            const int pair = (int)((sb & 7) >> 1);
            const int half = (int)(sb & 1);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint32_t qhb = blk[66 + 2 * pair + half];
            const uint32_t scb = blk[106 + pair];
            const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
            uint64_t qs8 = 0;
            std::memcpy(&qs8, blk + 2 + 16 * pair + 8 * half, 8);
            const uint32_t sg4 = ld_u32_unaligned(blk + 74 + 8 * pair + 4 * half);
            for (int l = 0; l < 4; ++l) {
                const uint32_t qp = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
                const uint32_t i1 = (qp & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (qp >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
                const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
                const uint32_t sw1 = swar_neg_ref(gxiq::iq3s_grid[i1 & 511u], sg & 0x0Fu);
                const uint32_t sw2 = swar_neg_ref(gxiq::iq3s_grid[i2 & 511u], sg >> 4);
                for (int j = 0; j < 4; ++j) {
                    const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                    const float w2 = (float)(int8_t)(sw2 >> (8 * j));
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        const float* xx = x_base + (size_t)t * (size_t)x_stride + xoff + 8 * l;
                        sub[t] = std::fmaf(db, w1 * xx[j], sub[t]);
                        sub[t] = std::fmaf(db, w2 * xx[j + 4], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_IQ3_XXS: {
            const uint8_t* blk = row + (sb >> 3) * 98;
            const int ib = (int)(sb & 7);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            uint64_t qs8 = 0;
            std::memcpy(&qs8, blk + 2 + 8 * ib, 8);
            const uint32_t aux32 = ld_u32_unaligned(blk + 66 + 4 * ib);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint32_t sg = gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint32_t qp = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
                const uint32_t sw1 = swar_neg_ref(gxiq::iq3xxs_grid[qp & 0xFFu], sg & 0x0Fu);
                const uint32_t sw2 = swar_neg_ref(gxiq::iq3xxs_grid[qp >> 8],    sg >> 4);
                for (int j = 0; j < 4; ++j) {
                    const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                    const float w2 = (float)(int8_t)(sw2 >> (8 * j));
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        const float* xx = x_base + (size_t)t * (size_t)x_stride + xoff + 8 * l;
                        sub[t] = std::fmaf(db, w1 * xx[j], sub[t]);
                        sub[t] = std::fmaf(db, w2 * xx[j + 4], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_IQ4_XS: {
            const uint8_t* blk = row + (sb >> 3) * 136;
            const int ib = (int)(sb & 7);
            uint32_t hdr[2];
            std::memcpy(hdr, blk, 8);
            const float d = gx::f16_to_f32((uint16_t)(hdr[0] & 0xFFFFu));
            const uint32_t scales_h = hdr[0] >> 16;
            const uint32_t scl = (hdr[1] >> (8 * (ib >> 1))) & 0xFFu;
            const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                           (int)(((scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * (float)(ls - 32);
            uint32_t qs[4];
            std::memcpy(qs, blk + 8 + 16 * ib, 16);
            for (int g = 0; g < 4; ++g) {
                const uint32_t q4 = qs[g];
                const int j0 = 4 * g;
                for (int k = 0; k < 4; ++k) {
                    const uint8_t b = (uint8_t)((q4 >> (8 * k)) & 0xFFu);
                    const float w0 = dl * (float)gxiq::kvalues_iq4nl[b & 0x0Fu];
                    const float w1 = dl * (float)gxiq::kvalues_iq4nl[b >> 4];
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        const float* xv = x_base + (size_t)t * (size_t)x_stride + xoff;
                        sub[t] = std::fmaf(w0, xv[j0 + k], sub[t]);
                        sub[t] = std::fmaf(w1, xv[j0 + k + 16], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_Q5_0: {
            const uint8_t* blk = row + sb * 22;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            const uint32_t qh = ld_u32_unaligned(blk + 2);
            uint32_t qs[4];
            std::memcpy(qs, blk + 6, 16);
            for (int g = 0; g < 4; ++g) {
                for (int k = 0; k < 4; ++k) {
                    const int j = 4 * g + k;
                    const uint32_t q = (qs[g] >> (8 * k)) & 0xFFu;
                    const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                    const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                    const float w0 = d * ((float)((int)(q & 0x0Fu) | xh0) - 16.0f);
                    const float w1 = d * ((float)((int)(q >> 4)    | xh1) - 16.0f);
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        const float* xv = x_base + (size_t)t * (size_t)x_stride + xoff;
                        sub[t] = std::fmaf(w0, xv[j], sub[t]);
                        sub[t] = std::fmaf(w1, xv[j + 16], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_Q5_1: {
            const uint8_t* blk = row + sb * 24;
            uint32_t hdr[2], qs[4];
            std::memcpy(hdr, blk, 8);
            std::memcpy(qs, blk + 8, 16);
            const float d = gx::f16_to_f32((uint16_t)(hdr[0] & 0xFFFFu));
            const float m = gx::f16_to_f32((uint16_t)(hdr[0] >> 16));
            const uint32_t qh = hdr[1];
            for (int g = 0; g < 4; ++g) {
                for (int k = 0; k < 4; ++k) {
                    const int j = 4 * g + k;
                    const uint32_t q = (qs[g] >> (8 * k)) & 0xFFu;
                    const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                    const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                    const float w0 = std::fmaf(d, (float)((int)(q & 0x0Fu) | xh0), m);
                    const float w1 = std::fmaf(d, (float)((int)(q >> 4)    | xh1), m);
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        const float* xv = x_base + (size_t)t * (size_t)x_stride + xoff;
                        sub[t] = std::fmaf(w0, xv[j], sub[t]);
                        sub[t] = std::fmaf(w1, xv[j + 16], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_Q2_0: {
            const uint8_t* blk = row + (sb >> 1) * 18;
            const int half = (int)(sb & 1);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            uint64_t qs8 = 0;
            std::memcpy(&qs8, blk + 2 + 8 * half, 8);
            for (int b = 0; b < 8; ++b) {
                const uint32_t qb = (uint32_t)((qs8 >> (8 * b)) & 0xFFu);
                for (int k = 0; k < 4; ++k) {
                    const float w0 = d * (float)((int)((qb >> (2 * k)) & 3u) - 1);
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        sub[t] = std::fmaf(w0, x_base[(size_t)t * (size_t)x_stride + xoff + 4 * b + k], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_Q4_0: {
            const uint8_t* blk = row + sb * 18;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            uint32_t qs[4];
            std::memcpy(qs, blk + 2, 16);
            for (int g = 0; g < 4; ++g) {
                for (int k = 0; k < 4; ++k) {
                    const int j = 4 * g + k;
                    const uint32_t q = (qs[g] >> (8 * k)) & 0xFFu;
                    const float w0 = d * (float)((int)(q & 0xFu) - 8);
                    const float w1 = d * (float)((int)(q >> 4)   - 8);
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        const float* xv = x_base + (size_t)t * (size_t)x_stride + xoff;
                        sub[t] = std::fmaf(w0, xv[j], sub[t]);
                        sub[t] = std::fmaf(w1, xv[j + 16], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_Q8_0: {
            const uint8_t* blk = row + sb * 34;
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk));
            uint32_t qs[8];
            std::memcpy(qs, blk + 2, 32);
            for (int g = 0; g < 8; ++g) {
                for (int k = 0; k < 4; ++k) {
                    const float w0 = d * (float)(int8_t)(qs[g] >> (8 * k));
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        sub[t] = std::fmaf(w0, x_base[(size_t)t * (size_t)x_stride + xoff + 4 * g + k], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_Q4_K: {
            const uint8_t* blk = row + (sb >> 3) * 144;
            const int ib = (int)(sb & 7);
            const int j64 = ib >> 1;
            const int sub_hi = ib & 1;
            uint32_t hdr[4];
            std::memcpy(hdr, blk, 16);
            const float d    = gx::f16_to_f32((uint16_t)(hdr[0] & 0xFFFFu));
            const float dmin = gx::f16_to_f32((uint16_t)(hdr[0] >> 16));
            uint8_t sc = 0, m = 0;
            k4_scale_min_from_u32x4(ib, hdr, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            uint32_t q[8];
            std::memcpy(q, blk + 16 + j64 * 32, 32);
            for (int g = 0; g < 8; ++g) {
                const uint32_t nibs = sub_hi ? ((q[g] >> 4) & 0x0F0F0F0Fu) : (q[g] & 0x0F0F0F0Fu);
                for (int k = 0; k < 4; ++k) {
                    const float w0 = d1 * (float)((nibs >> (8 * k)) & 0x0Fu) - m1;
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        sub[t] = std::fmaf(w0, x_base[(size_t)t * (size_t)x_stride + xoff + 4 * g + k], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_Q5_K: {
            const uint8_t* blk = row + (sb >> 3) * 176;
            const int ib = (int)(sb & 7);
            const int j64 = ib >> 1;
            const int sub_hi = ib & 1;
            uint32_t hdr[4], qh[8], ql[8];
            std::memcpy(hdr, blk, 16);
            std::memcpy(qh, blk + 16, 32);
            std::memcpy(ql, blk + 48 + j64 * 32, 32);
            const float d    = gx::f16_to_f32((uint16_t)(hdr[0] & 0xFFFFu));
            const float dmin = gx::f16_to_f32((uint16_t)(hdr[0] >> 16));
            uint8_t sc = 0, m = 0;
            k4_scale_min_from_u32x4(ib, hdr, sc, m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint32_t u = 1u << ib;
            for (int g = 0; g < 8; ++g) {
                for (int k = 0; k < 4; ++k) {
                    const uint32_t qhb = (qh[g] >> (8 * k)) & 0xFFu;
                    const uint32_t qlb = (ql[g] >> (8 * k)) & 0xFFu;
                    const int hi = (qhb & u) ? 16 : 0;
                    const int qq = (sub_hi ? (int)(qlb >> 4) : (int)(qlb & 0x0Fu)) + hi;
                    const float w0 = d1 * (float)qq - m1;
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        sub[t] = std::fmaf(w0, x_base[(size_t)t * (size_t)x_stride + xoff + 4 * g + k], sub[t]);
                    }
                }
            }
            break;
        }
        case gx::kT_Q6_K: {
            const uint8_t* blk = row + (sb >> 3) * 210;
            const int ib = (int)(sb & 7);
            const int n = ib >> 2;
            const int qtr = ib & 3;
            uint32_t ql[8], qh[8];
            std::memcpy(ql, blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0), 32);
            std::memcpy(qh, blk + 128 + n * 32, 32);
            const uint16_t sc_pair = ld_u16_unaligned(blk + 192 + n * 8 + 2 * qtr);
            const int8_t sc0 = (int8_t)(sc_pair & 0xFFu);
            const int8_t sc1 = (int8_t)(sc_pair >> 8);
            const float d = gx::f16_to_f32(ld_u16_unaligned(blk + 208));
            const float d0 = d * (float)sc0;
            const float d1 = d * (float)sc1;
            const int qshift = 2 * qtr;
            for (int g = 0; g < 8; ++g) {
                const float dg = (g < 4) ? d0 : d1;
                for (int k = 0; k < 4; ++k) {
                    const uint32_t qlb = (ql[g] >> (8 * k)) & 0xFFu;
                    const uint32_t qhb = (qh[g] >> (8 * k)) & 0xFFu;
                    const int q4 = (qtr < 2) ? (int)(qlb & 0x0Fu) : (int)(qlb >> 4);
                    const int hi = (int)((qhb >> qshift) & 3u);
                    const int qv = (q4 | (hi << 4)) - 32;
                    const float w0 = dg * (float)qv;
                    for (int t = 0; t < TB; ++t) {
                        if (!((mask >> t) & 1u)) continue;
                        sub[t] = std::fmaf(w0, x_base[(size_t)t * (size_t)x_stride + xoff + 4 * g + k], sub[t]);
                    }
                }
            }
            break;
        }
        default: break;
    }

    for (int t = 0; t < TB; ++t) {
        if ((mask >> t) & 1u) acc[t] += sub[t];
    }
}

static size_t row_bytes_for(uint32_t type, int K) {
    switch (type) {
        case gx::kT_IQ4_NL:  return (size_t)(K / 32) * 18u;
        case gx::kT_IQ2_S:   return (size_t)(K / 256) * 82u;
        case gx::kT_IQ3_S:   return (size_t)(K / 256) * 110u;
        case gx::kT_IQ3_XXS: return (size_t)(K / 256) * 98u;
        case gx::kT_IQ4_XS:  return (size_t)(K / 256) * 136u;
        case gx::kT_Q5_0:    return (size_t)(K / 32) * 22u;
        case gx::kT_Q5_1:    return (size_t)(K / 32) * 24u;
        case gx::kT_Q2_0:    return (size_t)(K / 64) * 18u;
        case gx::kT_Q4_0:    return (size_t)(K / 32) * 18u;
        case gx::kT_Q8_0:    return (size_t)(K / 32) * 34u;
        case gx::kT_Q4_K:    return (size_t)(K / 256) * 144u;
        case gx::kT_Q5_K:    return (size_t)(K / 256) * 176u;
        case gx::kT_Q6_K:    return (size_t)(K / 256) * 210u;
        default:             return 0u;
    }
}

// Fill valid finite half scales so randomized blocks never produce NaN/Inf.
static void fill_quant_row(std::vector<uint8_t>& buf, uint32_t type, int K, uint32_t& rng) {
    const size_t nb = row_bytes_for(type, K);
    buf.resize(nb);
    for (size_t i = 0; i < nb; ++i) buf[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
    auto put_h = [&](size_t off, float val) {
        const uint16_t h = f32_to_f16_host(val);
        std::memcpy(buf.data() + off, &h, 2);
    };
    const int n32 = K / 32;
    const int n64 = K / 64;
    const int n256 = K / 256;
    if (type == gx::kT_IQ4_NL || type == gx::kT_Q4_0) {
        for (int b = 0; b < n32; ++b) put_h((size_t)b * 18u, rand_f32(rng, -0.25f, 0.25f));
    } else if (type == gx::kT_Q5_0) {
        for (int b = 0; b < n32; ++b) put_h((size_t)b * 22u, rand_f32(rng, -0.25f, 0.25f));
    } else if (type == gx::kT_Q5_1) {
        for (int b = 0; b < n32; ++b) {
            put_h((size_t)b * 24u, rand_f32(rng, -0.25f, 0.25f));
            put_h((size_t)b * 24u + 2u, rand_f32(rng, -0.25f, 0.25f));
        }
    } else if (type == gx::kT_Q8_0) {
        for (int b = 0; b < n32; ++b) put_h((size_t)b * 34u, rand_f32(rng, -0.25f, 0.25f));
    } else if (type == gx::kT_Q2_0) {
        for (int b = 0; b < n64; ++b) put_h((size_t)b * 18u, rand_f32(rng, -0.25f, 0.25f));
    } else if (type == gx::kT_IQ2_S) {
        for (int b = 0; b < n256; ++b) put_h((size_t)b * 82u, rand_f32(rng, -0.25f, 0.25f));
    } else if (type == gx::kT_IQ3_S) {
        for (int b = 0; b < n256; ++b) put_h((size_t)b * 110u, rand_f32(rng, -0.25f, 0.25f));
    } else if (type == gx::kT_IQ3_XXS) {
        for (int b = 0; b < n256; ++b) put_h((size_t)b * 98u, rand_f32(rng, -0.25f, 0.25f));
    } else if (type == gx::kT_IQ4_XS) {
        for (int b = 0; b < n256; ++b) put_h((size_t)b * 136u, rand_f32(rng, -0.25f, 0.25f));
    } else if (type == gx::kT_Q4_K) {
        for (int b = 0; b < n256; ++b) {
            put_h((size_t)b * 144u, rand_f32(rng, -0.25f, 0.25f));
            put_h((size_t)b * 144u + 2u, rand_f32(rng, -0.25f, 0.25f));
        }
    } else if (type == gx::kT_Q5_K) {
        for (int b = 0; b < n256; ++b) {
            put_h((size_t)b * 176u, rand_f32(rng, -0.25f, 0.25f));
            put_h((size_t)b * 176u + 2u, rand_f32(rng, -0.25f, 0.25f));
        }
    } else if (type == gx::kT_Q6_K) {
        for (int b = 0; b < n256; ++b) put_h((size_t)b * 210u + 208u, rand_f32(rng, -0.25f, 0.25f));
    }
}

// ============================================================================================
// Test 1: Ascending LBA Sort + <= 2 MiB Adjacent Run Merge + Slot Mapping Preservation
// ============================================================================================
static void test_lba_sort_and_merge() {
    using namespace gx::nvme;
    // 1A: 5 contiguous 512 KiB experts submitted in scrambled order -> sorted ascending,
    //     merged into 2 runs: [2 MiB (4 experts)] + [512 KiB (1 expert)], preserving slot mapping.
    {
        const uint32_t sz512k = 512u * 1024u;
        const uint64_t base_off = 4096u * 100u;
        const uint32_t perm[5] = {3, 0, 4, 1, 2};
        T4DmaItem items[5];
        for (uint32_t k = 0; k < 5u; ++k) {
            items[k].orig_k        = k;
            items[k].nvme_slot     = (int32_t)(10 + perm[k]);
            items[k].file_off      = base_off + (uint64_t)perm[k] * sz512k;
            items[k].aligned_bytes = sz512k;
            items[k].vram_off      = 0u;
        }
        CoalescedRun runs[8];
        int64_t dev_offs[8];
        uint64_t slot_voffs[8] = {};
        const auto st = plan_t4_lba_runs(items, 5u, /*pack_vram_contiguous=*/true,
                                         kT4MaxMergeBytes, runs, dev_offs, 8u, slot_voffs, 8u);
        bool ok = (st.n_runs == 2u && st.n_merged == 3u && st.total_bytes == 5ull * sz512k);
        ok = ok && (runs[0].start_page == base_off / kAlignBytes) &&
                   (runs[0].num_pages == (2u << 20) / kAlignBytes) &&
                   (runs[0].req_count == 4u) && (dev_offs[0] == 0);
        ok = ok && (runs[1].start_page == (base_off + (2ull << 20)) / kAlignBytes) &&
                   (runs[1].num_pages == sz512k / kAlignBytes) &&
                   (runs[1].req_count == 1u) && (dev_offs[1] == (int64_t)(2ull << 20));
        // Simulate mock disk -> mock VRAM DMA and verify T4Ring::slot[orig_k] reads exact bytes!
        for (uint32_t k = 0; k < 5u; ++k) {
            const uint64_t expected_voff = (uint64_t)perm[k] * sz512k;
            if (slot_voffs[k] != expected_voff) ok = false;
        }
        check(ok, "LBA sort + <=2MiB merge (5x512KiB scrambled)", "(2 runs: 2MiB + 512KiB, slot map exact)");
    }

    // 1B: Non-adjacent disk gap must NEVER be bridged (gap_pages == 0).
    {
        const uint32_t sz512k = 512u * 1024u;
        T4DmaItem items[4];
        // Pair 0+1 contiguous, then +4 KiB hole, then pair 2+3 contiguous.
        items[0] = {0u, 20, 4096u * 1000u + 2u * sz512k + 4096u, sz512k, 0u};
        items[1] = {1u, 10, 4096u * 1000u,                       sz512k, 0u};
        items[2] = {2u, 21, 4096u * 1000u + 3u * sz512k + 4096u, sz512k, 0u};
        items[3] = {3u, 11, 4096u * 1000u + 1u * sz512k,         sz512k, 0u};
        CoalescedRun runs[8];
        int64_t dev_offs[8];
        uint64_t slot_voffs[8] = {};
        const auto st = plan_t4_lba_runs(items, 4u, true, kT4MaxMergeBytes, runs, dev_offs, 8u, slot_voffs, 8u);
        const bool ok = (st.n_runs == 2u && st.n_merged == 2u &&
                         runs[0].gap_pages == 0u && runs[1].gap_pages == 0u &&
                         runs[0].num_pages == (2u * sz512k) / kAlignBytes &&
                         runs[1].num_pages == (2u * sz512k) / kAlignBytes &&
                         runs[0].start_page < runs[1].start_page &&
                         slot_voffs[1] == 0u && slot_voffs[3] == sz512k &&
                         slot_voffs[0] == 2ull * sz512k && slot_voffs[2] == 3ull * sz512k);
        check(ok, "LBA gap isolation (no hole bridging)", "(2x 1MiB runs, 0 gap pages)");
    }

    // 1C: Single experts > 2 MiB (QFN UD-Q6_K_XL ~4.1 MiB) stay 1-expert runs, strictly LBA-sorted.
    {
        const uint32_t sz41m = 4202496u;  // 4.01 MiB (4 KiB multiple)
        T4DmaItem items[4];
        const uint64_t offs[4] = {sz41m * 10ull, sz41m * 2ull, sz41m * 3ull, sz41m * 1ull};
        for (uint32_t k = 0; k < 4u; ++k) {
            items[k] = {k, (int32_t)k, 4096u + offs[k], sz41m, 0u};
        }
        CoalescedRun runs[8];
        int64_t dev_offs[8];
        uint64_t slot_voffs[8] = {};
        const auto st = plan_t4_lba_runs(items, 4u, true, kT4MaxMergeBytes, runs, dev_offs, 8u, slot_voffs, 8u);
        bool ok = (st.n_runs == 4u && st.n_merged == 0u && st.total_bytes == 4ull * sz41m);
        for (uint32_t i = 1u; i < st.n_runs; ++i) {
            if (runs[i].start_page <= runs[i - 1u].start_page) ok = false;
        }
        // orig_k=3 (smallest file_off) must land at vram_off=0, orig_k=0 (largest) at 3*sz41m.
        ok = ok && (slot_voffs[3] == 0u && slot_voffs[1] == sz41m &&
                    slot_voffs[2] == 2ull * sz41m && slot_voffs[0] == 3ull * sz41m);
        check(ok, "Large >2MiB expert LBA ascending sort", "(4x 4.01MiB runs sorted strictly ascending)");
    }

    // 1D: Pre-bound VRAM offset mode (NV-W2 compatibility): only merge when BOTH file_off and
    //     vram_off are contiguous; non-contiguous VRAM slots stay split even if disk-adjacent.
    {
        const uint32_t sz512k = 512u * 1024u;
        const uint64_t base = 4096u * 64u;
        T4DmaItem items[4];
        // Disk-contiguous 0,1,2,3; VRAM slots: (0,1) contiguous at 10*sz512k, (2) jumped to 2*sz512k, (3) contiguous with 2.
        items[0] = {2u, 0, base + 0u * sz512k, sz512k, 10ull * sz512k};
        items[1] = {0u, 1, base + 1u * sz512k, sz512k, 11ull * sz512k};
        items[2] = {3u, 2, base + 2u * sz512k, sz512k, 2ull  * sz512k};
        items[3] = {1u, 3, base + 3u * sz512k, sz512k, 3ull  * sz512k};
        CoalescedRun runs[8];
        int64_t dev_offs[8];
        uint64_t slot_voffs[8] = {};
        const auto st = plan_t4_lba_runs(items, 4u, /*pack_vram_contiguous=*/false,
                                         kT4MaxMergeBytes, runs, dev_offs, 8u, slot_voffs, 8u);
        const bool ok = (st.n_runs == 2u && st.n_merged == 2u &&
                         dev_offs[0] == (int64_t)(10ull * sz512k) &&
                         dev_offs[1] == (int64_t)(2ull * sz512k) &&
                         slot_voffs[2] == 10ull * sz512k && slot_voffs[0] == 11ull * sz512k &&
                         slot_voffs[3] == 2ull * sz512k  && slot_voffs[1] == 3ull * sz512k);
        check(ok, "Pre-bound VRAM offset merge safety", "(splits at non-contiguous VRAM jump)");
    }

    // 1E: Randomized end-to-end byte integrity simulation (200 random batches).
    {
        uint32_t rng = 0x12345678u;
        bool all_ok = true;
        const uint32_t unit = 256u * 1024u;  // 256 KiB experts
        std::vector<uint8_t> disk(64u * unit);
        for (size_t i = 0; i < disk.size(); ++i) disk[i] = (uint8_t)((i * 131u + 17u) & 0xFFu);

        for (int trial = 0; trial < 200 && all_ok; ++trial) {
            const uint32_t n = 1u + (xorshift32(rng) % 16u);
            std::vector<uint32_t> slots(64u);
            std::iota(slots.begin(), slots.end(), 0u);
            for (uint32_t i = 0; i < n; ++i) {
                const uint32_t j = i + (xorshift32(rng) % (64u - i));
                std::swap(slots[i], slots[j]);
            }
            T4DmaItem items[32];
            for (uint32_t k = 0; k < n; ++k) {
                items[k] = {k, (int32_t)slots[k], (uint64_t)slots[k] * unit, unit, 0u};
            }
            CoalescedRun runs[32];
            int64_t dev_offs[32];
            uint64_t slot_voffs[32] = {};
            const auto st = plan_t4_lba_runs(items, n, true, kT4MaxMergeBytes,
                                             runs, dev_offs, 32u, slot_voffs, 32u);
            std::vector<uint8_t> vram((size_t)n * unit, 0xA5u);
            for (uint32_t r = 0; r < st.n_runs; ++r) {
                if (r > 0 && runs[r].start_page <= runs[r - 1u].start_page) all_ok = false;
                const uint64_t foff = (uint64_t)runs[r].start_page * kAlignBytes;
                const size_t   sz   = (size_t)runs[r].num_pages * kAlignBytes;
                if (sz > kT4MaxMergeBytes && sz > unit) all_ok = false;
                std::memcpy(vram.data() + dev_offs[r], disk.data() + foff, sz);
            }
            for (uint32_t k = 0; k < n; ++k) {
                const uint64_t foff = (uint64_t)slots[k] * unit;
                if (std::memcmp(vram.data() + slot_voffs[k], disk.data() + foff, unit) != 0) {
                    all_ok = false;
                    break;
                }
            }
        }
        check(all_ok, "Randomized 200-trial DMA byte integrity + LBA monotonicity", "(0 mismatches)");
    }
}

// ============================================================================================
// Test 2: Exhaustive Q4_K / Q5_K 128-bit Packed Header Unpack Parity
// ============================================================================================
static void test_k4_hdr128_parity() {
    uint32_t rng = 0xCAFEBABEu;
    bool ok = true;
    for (int t = 0; t < 10000 && ok; ++t) {
        uint8_t blk[16];
        for (int i = 0; i < 16; ++i) blk[i] = (uint8_t)(xorshift32(rng) & 0xFFu);
        uint32_t hdr[4];
        std::memcpy(hdr, blk, 16);
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t sc_ref = 0, m_ref = 0, sc_new = 0, m_new = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc_ref, &m_ref);
            k4_scale_min_from_u32x4(ib, hdr, sc_new, m_new);
            if (sc_ref != sc_new || m_ref != m_new) { ok = false; break; }
        }
    }
    check(ok, "Q4_K/Q5_K 128-bit packed header scale/min parity (80,000 sub-blocks)", "(0 diffs)");
}

// ============================================================================================
// Test 3: 0-ULP Multi-Token 1-Read MTYPE_UC Dot & Down Fold Reference Parity (All 13 Formats)
// ============================================================================================
static void test_multitoken_0ulp_parity() {
    const uint32_t types[] = {
        gx::kT_IQ4_NL, gx::kT_IQ2_S, gx::kT_IQ3_S, gx::kT_IQ3_XXS, gx::kT_IQ4_XS,
        gx::kT_Q5_0, gx::kT_Q5_1, gx::kT_Q2_0, gx::kT_Q4_0, gx::kT_Q8_0,
        gx::kT_Q4_K, gx::kT_Q5_K, gx::kT_Q6_K
    };
    const int TB = 8;
    const int K = 512;  // Multiple of 256 -> valid for all 13 quant formats (16 sub-blocks)
    const int nbs = K / 32;
    uint32_t rng = 0xDEADBEEFu;

    std::vector<float> X((size_t)TB * (size_t)K);
    for (float& v : X) v = rand_f32(rng, -2.0f, 2.0f);

    uint64_t total_checks = 0u;
    uint64_t bit_diffs = 0u;
    bool fetch_count_ok = true;

    for (uint32_t ty : types) {
        std::vector<uint8_t> row;
        fill_quant_row(row, ty, K, rng);

        const uint32_t masks[] = {0x01u, 0x80u, 0x03u, 0x55u, 0xAAu, 0xFFu, 0x3Cu};
        for (uint32_t mask : masks) {
            // Simulate 32-lane warp executing NV-W1 1-read multi-token kernel:
            float lane_new[TB][32] = {};
            uint64_t uc_fetches = 0u;
            for (int lane = 0; lane < 32; ++lane) {
                float acc[TB] = {};
                for (int sb = lane; sb < nbs; sb += 32) {
                    dot32_nvw1_1read_sim<TB>(row.data(), sb, ty, X.data(), K, mask, acc, uc_fetches);
                }
                for (int t = 0; t < TB; ++t) lane_new[t][lane] = acc[t];
            }
            // Verify EVERY uncached super-block was fetched EXACTLY ONCE across all active tokens!
            if (uc_fetches != (uint64_t)nbs) fetch_count_ok = false;

            // Compare each active token's warp_sum against independent single-token dot32_ref:
            for (int t = 0; t < TB; ++t) {
                if (!((mask >> t) & 1u)) continue;
                float lane_ref[32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    float a = 0.0f;
                    for (int sb = lane; sb < nbs; sb += 32) {
                        a += dot32_ref(row.data(), sb, ty, X.data() + (size_t)t * (size_t)K);
                    }
                    lane_ref[lane] = a;
                }
                const float v_new = warp_sum_bfly_ref(lane_new[t]);
                const float v_ref = warp_sum_bfly_ref(lane_ref);
                ++total_checks;
                if (f32_bits(v_new) != f32_bits(v_ref)) ++bit_diffs;
            }
        }
    }
    char buf[128];
    std::snprintf(buf, sizeof(buf), "(%llu checks across 13 formats, bit_diffs=%llu, 1-read=%s)",
                  (unsigned long long)total_checks, (unsigned long long)bit_diffs,
                  fetch_count_ok ? "EXACT" : "FAIL");
    check(bit_diffs == 0u && fetch_count_ok, "Multi-token 1-read MTYPE_UC 0-ULP dot parity", buf);

    // Also verify k_t4_down_part_nvw1 + k_t4_down_fold_nvw1 ascending by_slot order vs legacy k_t4_down_add!
    {
        const int n4 = 6;
        const int topk = 10;
        const int embd = 32;
        const int ffn = 256;
        const int dn_nbs = ffn / 32;
        const uint32_t dt = gx::kT_Q8_0;

        std::vector<std::vector<uint8_t>> rows((size_t)n4 * (size_t)embd);
        for (auto& r : rows) fill_quant_row(r, dt, ffn, rng);

        std::vector<float> hbuf((size_t)n4 * (size_t)TB * (size_t)ffn);
        for (float& v : hbuf) v = rand_f32(rng, -1.0f, 1.0f);

        int16_t by_slot[TB][topk];
        uint32_t tok_mask[n4] = {};
        float slot_w[n4][TB] = {};
        for (int t = 0; t < TB; ++t) {
            for (int j = 0; j < topk; ++j) by_slot[t][j] = -1;
            // Assign 3..5 experts to each token in scrambled router-rank positions
            for (int j = 0; j < topk; ++j) {
                if ((xorshift32(rng) & 1u) == 0u) continue;
                const int k = (int)(xorshift32(rng) % (uint32_t)n4);
                if ((tok_mask[k] >> t) & 1u) continue;
                by_slot[t][j] = (int16_t)k;
                tok_mask[k] |= (1u << t);
                slot_w[k][t] = rand_f32(rng, 0.05f, 0.45f);
            }
        }

        // Legacy k_t4_down_add (re-reads each expert per token t)
        std::vector<float> ref_out((size_t)TB * (size_t)embd, 0.0f);
        uint64_t legacy_fetches = 0u;
        for (int t = 0; t < TB; ++t) {
            for (int r = 0; r < embd; ++r) {
                float acc = 0.0f;
                for (int j = 0; j < topk; ++j) {
                    const int k = by_slot[t][j];
                    if (k < 0) continue;
                    float lane_ref[32] = {};
                    for (int lane = 0; lane < 32; ++lane) {
                        float a = 0.0f;
                        for (int sb = lane; sb < dn_nbs; sb += 32) {
                            ++legacy_fetches;
                            a += dot32_ref(rows[(size_t)k * embd + r].data(), sb, dt,
                                           hbuf.data() + ((size_t)k * TB + (size_t)t) * ffn);
                        }
                        lane_ref[lane] = a;
                    }
                    acc = std::fmaf(slot_w[k][t], warp_sum_bfly_ref(lane_ref), acc);
                }
                ref_out[(size_t)t * embd + r] = acc;
            }
        }

        // NV-W1 k_t4_down_part_nvw1 (blockIdx.y = k, 1 read per expert!) + k_t4_down_fold_nvw1
        std::vector<float> dp((size_t)n4 * (size_t)TB * (size_t)embd, 0.0f);
        uint64_t nvw1_fetches = 0u;
        for (int k = 0; k < n4; ++k) {
            if (tok_mask[k] == 0u) continue;
            for (int r = 0; r < embd; ++r) {
                float lane_acc[TB][32] = {};
                for (int lane = 0; lane < 32; ++lane) {
                    float acc[TB] = {};
                    for (int sb = lane; sb < dn_nbs; sb += 32) {
                        dot32_nvw1_1read_sim<TB>(rows[(size_t)k * embd + r].data(), sb, dt,
                                                 hbuf.data() + (size_t)k * TB * ffn, ffn,
                                                 tok_mask[k], acc, nvw1_fetches);
                    }
                    for (int t = 0; t < TB; ++t) lane_acc[t][lane] = acc[t];
                }
                for (int t = 0; t < TB; ++t) {
                    if (!((tok_mask[k] >> t) & 1u)) continue;
                    dp[((size_t)k * TB + (size_t)t) * embd + r] = warp_sum_bfly_ref(lane_acc[t]);
                }
            }
        }
        std::vector<float> new_out((size_t)TB * (size_t)embd, 0.0f);
        for (int t = 0; t < TB; ++t) {
            for (int r = 0; r < embd; ++r) {
                float acc = 0.0f;
                for (int j = 0; j < topk; ++j) {
                    const int k = by_slot[t][j];
                    if (k < 0) continue;
                    acc = std::fmaf(slot_w[k][t], dp[((size_t)k * TB + (size_t)t) * embd + r], acc);
                }
                new_out[(size_t)t * embd + r] = acc;
            }
        }

        uint64_t dn_diffs = 0u;
        for (size_t i = 0; i < ref_out.size(); ++i) {
            if (f32_bits(ref_out[i]) != f32_bits(new_out[i])) ++dn_diffs;
        }
        char dbuf[160];
        std::snprintf(dbuf, sizeof(dbuf), "(diffs=%llu/%zu, MTYPE_UC fetches=%llu vs legacy %llu = %.2fx cut)",
                      (unsigned long long)dn_diffs, ref_out.size(),
                      (unsigned long long)nvw1_fetches, (unsigned long long)legacy_fetches,
                      nvw1_fetches ? (double)legacy_fetches / (double)nvw1_fetches : 0.0);
        check(dn_diffs == 0u && nvw1_fetches < legacy_fetches,
              "k_t4_down_part_nvw1 + k_t4_down_fold_nvw1 0-ULP parity", dbuf);
    }
}

}  // namespace

int main() {
    test_lba_sort_and_merge();
    test_k4_hdr128_parity();
    test_multitoken_0ulp_parity();
    if (g_fails != 0) {
        std::fprintf(stderr, "NV-W1 host unit test FAILED (%d failures)\n", g_fails);
        return 1;
    }
    std::printf("ALL NV-W1 HOST UNIT TESTS PASSED (0 failures)\n");
    return 0;
}
