// tests/host_unit_v040_w1_wmma_head.cpp — gfx11-engine v0.4.0 Stage W1 Pure C++20 Host Oracle
//
// Zero HIP runtime required. Compiles cleanly under:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src
//       tests/host_unit_v040_w1_wmma_head.cpp -o /tmp/host_unit_v040_w1
//
// Verifies:
//   1. Exact gfx1100 Wave32 16x16x16 iu8 WMMA lane/tile algorithm (8-wave jb=0..7 binary tree)
//      vs. canonical T=1..3 8-lane sdot4 algorithm vs. scalar FP64 ground truth across
//      Q8_0, Q6_K, Q4_K, Q5_K, IQ4_XS, K in {2048, 2560}, non-multiple-of-16 M tails (M=37),
//      T in {1, 2, 3, 4, 7, 15, 16, 17, 32, 33, 64, 128}, with and without local_ids indirection.
//      Asserts EXACT 0 bit diffs (0-ULP) across T=1 == T=2..3 == T=4..16 == T=17..128!
//   2. DFlash-2 pack_q8_tile8_host + row-major 4-wave WMMA kernels:
//      GEMM, fused QKV, fused Gate+Up+SiLU+Q8F32 quant, fused convproj+preconv+Q8F32 quant,
//      and BF16/Q4_K/Q6_K f16/bf16 WMMA against FP32/FP64 reference (cos >= 0.999999, exact
//      int32 parity vs sdot4 reference).
//   3. GX_V04_WMMA=0 override precedence (both eval helpers and forked real getenv() checks)
//      and exhaustive 65,536-case v_perm_b32 IQ4_NL LUT exactness across all 16 nibbles.

#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/quant_all.hpp"
#include "kernels/decode_v04_wmma_head.hip"
#include "mtp/dflash2_v04_wmma.hip"

namespace {

// Deterministic SplitMix64 PRNG for reproducible tests.
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed) {}
    uint64_t next_u64() {
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return z ^ (z >> 31);
    }
    uint32_t next_u32() { return static_cast<uint32_t>(next_u64()); }
    float next_f32(float lo = -1.0f, float hi = 1.0f) {
        const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

uint32_t f32_bits(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    return u;
}

uint16_t host_f32_to_f16(float x) {
    const _Float16 h = static_cast<_Float16>(x);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return bits;
}

uint16_t host_f32_to_bf16(float x) {
    uint32_t u = f32_bits(x);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

float host_silu(float x) {
    return x * (1.0f / (1.0f + std::exp(-x)));
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double x = static_cast<double>(a[i]);
        const double y = static_cast<double>(b[i]);
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    if (na == 0.0 && nb == 0.0) return 1.0;
    if (na == 0.0 || nb == 0.0) return 0.0;
    return dot / (std::sqrt(na) * std::sqrt(nb));
}

// ============================================================================
// Host Bit-Exact Simulation of RDNA3 Primitives
// ============================================================================

inline uint32_t host_alignbit(uint32_t hi, uint32_t lo, uint32_t sh) {
    const uint32_t s = sh & 31u;
    if (s == 0u) return lo;
    return (lo >> s) | (hi << (32u - s));
}

inline void host_ld32B_a2_c(const uint8_t* p, uint32_t out[8]) {
    const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 2u);
    const uint8_t* q = p - mis;
    uint32_t a[4], b[4];
    std::memcpy(a, q + 0, 16);
    std::memcpy(b, q + 16, 16);
    uint32_t c = 0u;
    if (mis) std::memcpy(&c, q + 32, 4);
    const uint32_t sh = mis << 3;
    out[0] = host_alignbit(a[1], a[0], sh);
    out[1] = host_alignbit(a[2], a[1], sh);
    out[2] = host_alignbit(a[3], a[2], sh);
    out[3] = host_alignbit(b[0], a[3], sh);
    out[4] = host_alignbit(b[1], b[0], sh);
    out[5] = host_alignbit(b[2], b[1], sh);
    out[6] = host_alignbit(b[3], b[2], sh);
    out[7] = host_alignbit(c,    b[3], sh);
}

inline int32_t host_sdot4_i8(uint32_t a, uint32_t b, int32_t c) {
    int32_t s = c;
    for (int k = 0; k < 4; ++k) {
        const int8_t va = static_cast<int8_t>((a >> (8 * k)) & 0xFFu);
        const int8_t vb = static_cast<int8_t>((b >> (8 * k)) & 0xFFu);
        s += static_cast<int32_t>(va) * static_cast<int32_t>(vb);
    }
    return s;
}

// Exact Wave32 gfx1100 16x16x16 iu8 WMMA instruction simulation:
//   - A_lane[32][4]: lane l supplies row (l & 15), all 16 signed int8 k=0..15 (lanes 16..31 mirror 0..15).
//   - B_lane[32][4]: lane l supplies col (l & 15), all 16 signed int8 k=0..15 (lanes 16..31 mirror 0..15).
//   - C_lane[32][8] -> D_lane[32][8]: lane l receives col = (l & 15), row = 2*i + (l >> 4) for i=0..7.
inline void sim_wmma_iu8_w32(const std::array<std::array<uint32_t, 4>, 32>& A,
                             const std::array<std::array<uint32_t, 4>, 32>& B,
                             const std::array<std::array<int32_t, 8>, 32>& C,
                             std::array<std::array<int32_t, 8>, 32>& D) {
    // Assert gfx11 duplicated-half invariant on A and B!
    for (int l = 0; l < 16; ++l) {
        for (int w = 0; w < 4; ++w) {
            if (A[l][w] != A[l + 16][w] || B[l][w] != B[l + 16][w]) {
                std::fprintf(stderr, "FATAL: gfx11 WMMA duplicated half mismatch at lane %d\n", l);
                std::exit(1);
            }
        }
    }
    for (int l = 0; l < 32; ++l) {
        const int col = l & 15;
        const int hi = l >> 4;
        for (int i = 0; i < 8; ++i) {
            const int row = 2 * i + hi;
            int32_t acc = C[l][i];
            for (int w = 0; w < 4; ++w) {
                acc = host_sdot4_i8(A[row][w], B[col][w], acc);
            }
            D[l][i] = acc;
        }
    }
}

// Exact Wave32 gfx1100 16x16x16 f16/bf16 -> f32 WMMA instruction simulation.
inline void sim_wmma_f16_w32(const std::array<std::array<float, 16>, 32>& A,
                             const std::array<std::array<float, 16>, 32>& B,
                             const std::array<std::array<float, 8>, 32>& C,
                             std::array<std::array<float, 8>, 32>& D) {
    for (int l = 0; l < 32; ++l) {
        const int col = l & 15;
        const int hi = l >> 4;
        for (int i = 0; i < 8; ++i) {
            const int row = 2 * i + hi;
            float acc = C[l][i];
            for (int k = 0; k < 16; ++k) {
                acc = std::fmaf(A[row][k], B[col][k], acc);
            }
            D[l][i] = acc;
        }
    }
}

// Quantize x[T, K] -> HeadQ8View[T, K/32] using exact ibq_make_warp math.
std::vector<gx::v04::w1::HeadQ8View> quantize_head_q8(const std::vector<float>& x, int T, int K) {
    const int nb = K >> 5;
    std::vector<gx::v04::w1::HeadQ8View> out(static_cast<size_t>(T) * static_cast<size_t>(nb));
    for (int t = 0; t < T; ++t) {
        for (int b = 0; b < nb; ++b) {
            const float* xb = x.data() + static_cast<size_t>(t) * static_cast<size_t>(K) +
                              static_cast<size_t>(b) * 32u;
            float amax = 0.0f;
            for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(xb[i]));
            const float d = amax / 127.0f;
            const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
            auto& o = out[static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
            int s0 = 0, s1 = 0;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::rintf(xb[i] * inv));
                q = std::clamp(q, -127, 127);
                o.qs[i] = static_cast<int8_t>(q);
                if (i < 16) s0 += q; else s1 += q;
            }
            o.d = d;
            o.sy0 = static_cast<float>(s0);
            o.sy1 = static_cast<float>(s1);
            o.pad_ = 0u;
        }
    }
    return out;
}

// Host mirror of v04_load_head_blk<WT> (exact same bit manipulation & scale math).
struct HostHeadBlk {
    uint32_t a[4];
    uint32_t b[4];
    float fa;
    float fb;
    float fm;
};

template <uint32_t WT>
HostHeadBlk host_load_head_blk(const uint8_t* wr, int64_t sb) {
    HostHeadBlk out{};
    if constexpr (WT == gx::kT_Q8_0) {
        const uint8_t* blk = wr + sb * 34;
        uint32_t w[8];
        host_ld32B_a2_c(blk + 2, w);
        for (int i = 0; i < 4; ++i) { out.a[i] = w[i]; out.b[i] = w[i + 4]; }
        out.fa = gx::f16_to_f32(gx::u16_load(blk));
        out.fb = out.fa;
        out.fm = 0.0f;
    } else if constexpr (WT == gx::kT_Q6_K) {
        const uint8_t* blk = wr + (sb >> 3) * 210;
        const int ib = static_cast<int>(sb & 7);
        const int n = ib >> 2, qtr = ib & 3, qsh = 2 * qtr;
        const int lsh = (qtr < 2) ? 0 : 4;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        uint32_t qlw[8], qhw[8];
        host_ld32B_a2_c(ql, qlw);
        host_ld32B_a2_c(qh, qhw);
        for (int i = 0; i < 4; ++i) {
            const uint32_t q0 = ((qlw[i] >> lsh) & 0x0F0F0F0Fu) |
                                (((qhw[i] >> qsh) & 0x03030303u) << 4);
            const uint32_t q1 = ((qlw[i + 4] >> lsh) & 0x0F0F0F0Fu) |
                                (((qhw[i + 4] >> qsh) & 0x03030303u) << 4);
            out.a[i] = (((q0 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
            out.b[i] = (((q1 | 0x80808080u) - 0x20202020u) ^ 0x80808080u);
        }
        const uint16_t sc16 = gx::u16_load(blk + 192 + n * 8 + 2 * qtr);
        const float d = gx::f16_to_f32(gx::u16_load(blk + 208));
        out.fa = d * static_cast<float>(static_cast<int8_t>(sc16 & 0xFFu));
        out.fb = d * static_cast<float>(static_cast<int8_t>(sc16 >> 8));
        out.fm = 0.0f;
    } else if constexpr (WT == gx::kT_Q4_K) {
        const uint8_t* blk = wr + (sb >> 3) * 144;
        const int ib = static_cast<int>(sb & 7);
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        uint32_t qw[8];
        std::memcpy(qw, q, 32);
        const int sh = (ib & 1) ? 4 : 0;
        for (int i = 0; i < 4; ++i) {
            out.a[i] = (qw[i] >> sh) & 0x0F0F0F0Fu;
            out.b[i] = (qw[i + 4] >> sh) & 0x0F0F0F0Fu;
        }
        const float d = gx::f16_to_f32(gx::u16_load(blk + 0));
        const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        out.fa = d * static_cast<float>(sc);
        out.fb = out.fa;
        out.fm = dmin * static_cast<float>(m);
    } else if constexpr (WT == gx::kT_Q5_K) {
        const uint8_t* blk = wr + (sb >> 3) * 176;
        const int ib = static_cast<int>(sb & 7);
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        uint32_t qlw[8], qhw[8];
        std::memcpy(qlw, ql, 32);
        std::memcpy(qhw, blk + 16, 32);
        const int sh = (ib & 1) ? 4 : 0;
        for (int i = 0; i < 4; ++i) {
            out.a[i] = ((qlw[i] >> sh) & 0x0F0F0F0Fu) | (((qhw[i] >> ib) & 0x01010101u) << 4);
            out.b[i] = ((qlw[i + 4] >> sh) & 0x0F0F0F0Fu) | (((qhw[i + 4] >> ib) & 0x01010101u) << 4);
        }
        const float d = gx::f16_to_f32(gx::u16_load(blk + 0));
        const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        out.fa = d * static_cast<float>(sc);
        out.fb = out.fa;
        out.fm = dmin * static_cast<float>(m);
    } else if constexpr (WT == gx::kT_IQ4_XS) {
        const uint8_t* blk = wr + (sb >> 3) * 136;
        const int ib = static_cast<int>(sb & 7);
        uint32_t qv[4];
        std::memcpy(qv, blk + 8 + ib * 16, 16);
        for (int i = 0; i < 4; ++i) {
            out.a[i] = gx::v04::w1::v04_iq4nl_lut4_host(qv[i] & 0x0F0F0F0Fu);
            out.b[i] = gx::v04::w1::v04_iq4nl_lut4_host((qv[i] >> 4) & 0x0F0F0F0Fu);
        }
        const float d = gx::f16_to_f32(gx::u16_load(blk + 0));
        const uint32_t scales_h = static_cast<uint32_t>(gx::u16_load(blk + 2));
        const uint32_t scales_l = gx::u32_load(blk + 4);
        const int ls = static_cast<int>((scales_l >> (4 * ib)) & 0xFu) |
                       static_cast<int>(((scales_h >> (2 * ib)) & 3u) << 4);
        out.fa = d * static_cast<float>(ls - 32);
        out.fb = out.fa;
        out.fm = 0.0f;
    }
    return out;
}

// ============================================================================
// Part 1A Simulators: k_v04_head_sdot4_t13 vs k_v04_head_wmma (CT=1 & CT=2)
// ============================================================================

template <uint32_t WT>
void sim_head_sdot4_t13(const uint8_t* W, const gx::v04::w1::HeadQ8View* bq_t,
                        const int32_t* local_ids, float* logits_t,
                        int64_t M_out, int64_t K, int TB) {
    constexpr bool kHasMin = (WT == gx::kT_Q4_K || WT == gx::kT_Q5_K);
    constexpr bool kSplit16 = (WT == gx::kT_Q6_K);
    const int64_t nb = K >> 5;
    const int64_t rb = gx::v04::w1::v04_head_row_bytes(WT, K);
    const int64_t nblks = (M_out + 31) / 32;

    for (int64_t bx = 0; bx < nblks; ++bx) {
        for (int wid = 0; wid < 8; ++wid) {
            for (int sub = 0; sub < 4; ++sub) {
                const int64_t sidx = bx * 32 + wid * 4 + sub;
                if (sidx >= M_out) continue;
                const int64_t row = local_ids ? static_cast<int64_t>(local_ids[sidx]) : sidx;
                const uint8_t* wr = W + static_cast<size_t>(row) * static_cast<size_t>(rb);
                std::vector<std::array<float, 8>> lane_acc(static_cast<size_t>(TB));
                for (int t = 0; t < TB; ++t) lane_acc[static_cast<size_t>(t)].fill(0.0f);

                for (int jb = 0; jb < 8; ++jb) {
                    for (int64_t b = jb; b < nb; b += 8) {
                        const HostHeadBlk wb = host_load_head_blk<WT>(wr, b);
                        for (int t = 0; t < TB; ++t) {
                            const auto& bk = bq_t[static_cast<size_t>(t) * static_cast<size_t>(nb) +
                                                  static_cast<size_t>(b)];
                            uint32_t q0[4], q1[4];
                            std::memcpy(q0, bk.qs + 0, 16);
                            std::memcpy(q1, bk.qs + 16, 16);
                            int32_t d1 = 0;
                            for (int i = 0; i < 4; ++i) d1 = host_sdot4_i8(wb.a[i], q0[i], d1);
                            float& ac = lane_acc[static_cast<size_t>(t)][static_cast<size_t>(jb)];
                            if constexpr (kSplit16) {
                                int32_t d2 = 0;
                                for (int i = 0; i < 4; ++i) d2 = host_sdot4_i8(wb.b[i], q1[i], d2);
                                ac = std::fmaf(bk.d, std::fmaf(wb.fb, static_cast<float>(d2),
                                                               wb.fa * static_cast<float>(d1)), ac);
                            } else {
                                for (int i = 0; i < 4; ++i) d1 = host_sdot4_i8(wb.b[i], q1[i], d1);
                                if constexpr (kHasMin) {
                                    const float m_sum = bk.sy0 + bk.sy1;
                                    ac = std::fmaf(bk.d, std::fmaf(wb.fa, static_cast<float>(d1),
                                                                   -(wb.fm * m_sum)), ac);
                                } else {
                                    ac = std::fmaf(bk.d * wb.fa, static_cast<float>(d1), ac);
                                }
                            }
                        }
                    }
                }
                // Exact shfl_xor(1) -> shfl_xor(2) -> shfl_xor(4) butterfly simulation.
                for (int t = 0; t < TB; ++t) {
                    std::array<float, 8> v = lane_acc[static_cast<size_t>(t)];
                    for (int off : {1, 2, 4}) {
                        std::array<float, 8> vn{};
                        for (int j = 0; j < 8; ++j) vn[static_cast<size_t>(j)] = v[static_cast<size_t>(j)] + v[static_cast<size_t>(j ^ off)];
                        v = vn;
                    }
                    logits_t[static_cast<size_t>(t) * static_cast<size_t>(M_out) +
                             static_cast<size_t>(sidx)] = v[0];
                }
            }
        }
    }
}

template <uint32_t WT, int CT>
void sim_head_wmma(const uint8_t* W, const gx::v04::w1::HeadQ8View* bq_t,
                   const int32_t* local_ids, float* logits_t,
                   int64_t M_out, int64_t K, int nc) {
    constexpr int NC = 16 * CT;
    constexpr bool kHasMin = (WT == gx::kT_Q4_K || WT == gx::kT_Q5_K);
    constexpr bool kSplit16 = (WT == gx::kT_Q6_K);
    const int64_t nb = K >> 5;
    const int64_t rb = gx::v04::w1::v04_head_row_bytes(WT, K);
    const int64_t nblks = (M_out + 15) / 16;

    std::array<std::array<std::array<float, NC>, 16>, 8> V{};

    for (int64_t bx = 0; bx < nblks; ++bx) {
        const int64_t sidx0 = bx * 16;
        for (int jb = 0; jb < 8; ++jb) {
            std::array<std::array<std::array<float, 8>, CT>, 32> acc{};
            for (int64_t b = jb; b < nb; b += 8) {
                std::array<std::array<uint32_t, 4>, 32> wa{}, wb{};
                std::array<float, 32> fa_l{}, fb_l{}, fm_l{};
                for (int l = 0; l < 32; ++l) {
                    const int r16 = l & 15;
                    const int64_t sidx = (sidx0 + r16 < M_out) ? (sidx0 + r16) : (M_out - 1);
                    const int64_t row = local_ids ? static_cast<int64_t>(local_ids[sidx]) : sidx;
                    const uint8_t* wr = W + static_cast<size_t>(row) * static_cast<size_t>(rb);
                    const HostHeadBlk blk = host_load_head_blk<WT>(wr, b);
                    for (int k = 0; k < 4; ++k) {
                        wa[static_cast<size_t>(l)][static_cast<size_t>(k)] = blk.a[k];
                        wb[static_cast<size_t>(l)][static_cast<size_t>(k)] = blk.b[k];
                    }
                    fa_l[static_cast<size_t>(l)] = blk.fa;
                    fb_l[static_cast<size_t>(l)] = blk.fb;
                    fm_l[static_cast<size_t>(l)] = blk.fm;
                }
                for (int t = 0; t < CT; ++t) {
                    std::array<std::array<uint32_t, 4>, 32> xa{}, xb{};
                    std::array<float, 32> d8_l{}, ms_l{};
                    for (int l = 0; l < 32; ++l) {
                        const int c = t * 16 + (l & 15);
                        if (c < nc) {
                            const auto& bk = bq_t[static_cast<size_t>(c) * static_cast<size_t>(nb) +
                                                  static_cast<size_t>(b)];
                            std::memcpy(xa[static_cast<size_t>(l)].data(), bk.qs + 0, 16);
                            std::memcpy(xb[static_cast<size_t>(l)].data(), bk.qs + 16, 16);
                            d8_l[static_cast<size_t>(l)] = bk.d;
                            ms_l[static_cast<size_t>(l)] = bk.sy0 + bk.sy1;
                        }
                    }
                    std::array<std::array<int32_t, 8>, 32> z{}, D1{}, D2{};
                    if constexpr (kSplit16) {
                        sim_wmma_iu8_w32(wa, xa, z, D1);
                        sim_wmma_iu8_w32(wb, xb, z, D2);
                        for (int l = 0; l < 32; ++l) {
                            const int hi = l >> 4;
                            for (int i = 0; i < 8; ++i) {
                                const float f1 = fa_l[static_cast<size_t>(2 * i + hi)];
                                const float f2 = fb_l[static_cast<size_t>(2 * i + hi)];
                                float& a = acc[static_cast<size_t>(l)][static_cast<size_t>(t)][static_cast<size_t>(i)];
                                a = std::fmaf(d8_l[static_cast<size_t>(l)],
                                              std::fmaf(f2, static_cast<float>(D2[static_cast<size_t>(l)][static_cast<size_t>(i)]),
                                                        f1 * static_cast<float>(D1[static_cast<size_t>(l)][static_cast<size_t>(i)])),
                                              a);
                            }
                        }
                    } else {
                        sim_wmma_iu8_w32(wa, xa, z, D1);
                        sim_wmma_iu8_w32(wb, xb, D1, D2);
                        for (int l = 0; l < 32; ++l) {
                            const int hi = l >> 4;
                            for (int i = 0; i < 8; ++i) {
                                const float f1 = fa_l[static_cast<size_t>(2 * i + hi)];
                                const float fm = fm_l[static_cast<size_t>(2 * i + hi)];
                                float& a = acc[static_cast<size_t>(l)][static_cast<size_t>(t)][static_cast<size_t>(i)];
                                if constexpr (kHasMin) {
                                    a = std::fmaf(d8_l[static_cast<size_t>(l)],
                                                  std::fmaf(f1, static_cast<float>(D2[static_cast<size_t>(l)][static_cast<size_t>(i)]),
                                                            -(fm * ms_l[static_cast<size_t>(l)])),
                                                  a);
                                } else {
                                    a = std::fmaf(d8_l[static_cast<size_t>(l)] * f1,
                                                  static_cast<float>(D2[static_cast<size_t>(l)][static_cast<size_t>(i)]),
                                                  a);
                                }
                            }
                        }
                    }
                }
            }
            for (int l = 0; l < 32; ++l) {
                const int r16 = l & 15;
                const int hi = l >> 4;
                for (int t = 0; t < CT; ++t) {
                    for (int i = 0; i < 8; ++i) {
                        V[static_cast<size_t>(jb)][static_cast<size_t>(2 * i + hi)][static_cast<size_t>(t * 16 + r16)] =
                            acc[static_cast<size_t>(l)][static_cast<size_t>(t)][static_cast<size_t>(i)];
                    }
                }
            }
        }
        for (int mr = 0; mr < 16; ++mr) {
            if (sidx0 + mr >= M_out) continue;
            for (int c = 0; c < nc; ++c) {
                const float sum =
                    ((V[0][static_cast<size_t>(mr)][static_cast<size_t>(c)] + V[1][static_cast<size_t>(mr)][static_cast<size_t>(c)]) +
                     (V[2][static_cast<size_t>(mr)][static_cast<size_t>(c)] + V[3][static_cast<size_t>(mr)][static_cast<size_t>(c)])) +
                    ((V[4][static_cast<size_t>(mr)][static_cast<size_t>(c)] + V[5][static_cast<size_t>(mr)][static_cast<size_t>(c)]) +
                     (V[6][static_cast<size_t>(mr)][static_cast<size_t>(c)] + V[7][static_cast<size_t>(mr)][static_cast<size_t>(c)]));
                logits_t[static_cast<size_t>(c) * static_cast<size_t>(M_out) +
                         static_cast<size_t>(sidx0 + mr)] = sum;
            }
        }
    }
}

template <uint32_t WT>
void sim_dispatch_head(const uint8_t* W, const gx::v04::w1::HeadQ8View* bq_t,
                       const int32_t* local_ids, float* logits_t,
                       int64_t M_out, int64_t K, int T) {
    const int64_t nb = K >> 5;
    for (int c0 = 0; c0 < T; c0 += 32) {
        const int nc = std::min(32, T - c0);
        const auto* bqc = bq_t + static_cast<size_t>(c0) * static_cast<size_t>(nb);
        float* yc = logits_t + static_cast<size_t>(c0) * static_cast<size_t>(M_out);
        if (nc <= 3) {
            sim_head_sdot4_t13<WT>(W, bqc, local_ids, yc, M_out, K, nc);
        } else if (nc <= 16) {
            sim_head_wmma<WT, 1>(W, bqc, local_ids, yc, M_out, K, nc);
        } else {
            sim_head_wmma<WT, 2>(W, bqc, local_ids, yc, M_out, K, nc);
        }
    }
}

// Synthetic realistic GGML weight generator (valid finite f16 scales, non-zero codes, full nibble range).
template <uint32_t WT>
std::vector<uint8_t> make_random_weights(int64_t M, int64_t K, Rng& rng) {
    const int64_t rb = gx::v04::w1::v04_head_row_bytes(WT, K);
    std::vector<uint8_t> buf(static_cast<size_t>(M) * static_cast<size_t>(rb), 0u);
    constexpr int kBE = gx::QT<WT>::kBE;
    constexpr int kBB = gx::QT<WT>::kBB;
    const int64_t nblk_row = K / kBE;
    for (int64_t r = 0; r < M; ++r) {
        uint8_t* row = buf.data() + static_cast<size_t>(r) * static_cast<size_t>(rb);
        for (int64_t b = 0; b < nblk_row; ++b) {
            uint8_t* blk = row + static_cast<size_t>(b) * static_cast<size_t>(kBB);
            for (int j = 0; j < kBB; ++j) blk[j] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            if constexpr (WT == gx::kT_Q8_0) {
                const uint16_t d = host_f32_to_f16(rng.next_f32(0.005f, 0.08f));
                std::memcpy(blk, &d, 2);
            } else if constexpr (WT == gx::kT_Q6_K) {
                const uint16_t d = host_f32_to_f16(rng.next_f32(0.002f, 0.03f));
                std::memcpy(blk + 208, &d, 2);
                for (int s = 0; s < 16; ++s) {
                    const int8_t sc = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 61u) - 30);
                    blk[192 + s] = static_cast<uint8_t>(sc);
                }
            } else if constexpr (WT == gx::kT_Q4_K || WT == gx::kT_Q5_K) {
                const uint16_t d = host_f32_to_f16(rng.next_f32(0.002f, 0.04f));
                const uint16_t dm = host_f32_to_f16(rng.next_f32(0.001f, 0.02f));
                std::memcpy(blk + 0, &d, 2);
                std::memcpy(blk + 2, &dm, 2);
            } else if constexpr (WT == gx::kT_IQ4_XS) {
                const uint16_t d = host_f32_to_f16(rng.next_f32(0.001f, 0.02f));
                std::memcpy(blk + 0, &d, 2);
            }
        }
    }
    return buf;
}

template <uint32_t WT>
std::vector<float> ref_head_fp64(const uint8_t* W, const gx::v04::w1::HeadQ8View* bq_t,
                                 const float* x_f32, const int32_t* local_ids,
                                 int64_t M_out, int64_t K, int T, bool use_q8_x) {
    constexpr int kBE = gx::QT<WT>::kBE;
    constexpr int kBB = gx::QT<WT>::kBB;
    const int64_t rb = gx::v04::w1::v04_head_row_bytes(WT, K);
    const int64_t nb = K >> 5;
    std::vector<float> out(static_cast<size_t>(T) * static_cast<size_t>(M_out), 0.0f);
    for (int t = 0; t < T; ++t) {
        for (int64_t sidx = 0; sidx < M_out; ++sidx) {
            const int64_t row = local_ids ? static_cast<int64_t>(local_ids[sidx]) : sidx;
            const uint8_t* wr = W + static_cast<size_t>(row) * static_cast<size_t>(rb);
            double acc = 0.0;
            for (int64_t j = 0; j < K; ++j) {
                const uint8_t* blk = wr + static_cast<size_t>(j / kBE) * static_cast<size_t>(kBB);
                const double wv = static_cast<double>(gx::QT<WT>::elem(blk, static_cast<int>(j % kBE)));
                double xv = 0.0;
                if (use_q8_x) {
                    const auto& bk = bq_t[static_cast<size_t>(t) * static_cast<size_t>(nb) +
                                          static_cast<size_t>(j >> 5)];
                    xv = static_cast<double>(bk.d) * static_cast<double>(bk.qs[j & 31]);
                } else {
                    xv = static_cast<double>(x_f32[static_cast<size_t>(t) * static_cast<size_t>(K) +
                                                   static_cast<size_t>(j)]);
                }
                acc += wv * xv;
            }
            out[static_cast<size_t>(t) * static_cast<size_t>(M_out) + static_cast<size_t>(sidx)] =
                static_cast<float>(acc);
        }
    }
    return out;
}

template <uint32_t WT>
void test_head_format(const char* name, Rng& rng) {
    const int64_t M_phys = 48;
    const int64_t M_tail = 37;  // non-multiple of 16 AND non-multiple of 32!
    const int T_list[] = {1, 2, 3, 4, 7, 15, 16, 17, 32, 33, 64, 128};

    for (int64_t K : {int64_t{2048}, int64_t{2560}}) {
        const auto W = make_random_weights<WT>(M_phys, K, rng);
        std::vector<float> x_full(static_cast<size_t>(128) * static_cast<size_t>(K));
        for (float& v : x_full) v = rng.next_f32(-2.5f, 2.5f);
        const auto bq_full = quantize_head_q8(x_full, 128, static_cast<int>(K));

        // Build non-trivial local_ids subset of size M_tail = 37 referencing rows across 0..47.
        std::vector<int32_t> local_ids(static_cast<size_t>(M_tail));
        for (int64_t i = 0; i < M_tail; ++i) {
            local_ids[static_cast<size_t>(i)] = static_cast<int32_t>((i * 7 + 5) % M_phys);
        }

        for (int use_ids = 0; use_ids <= 1; ++use_ids) {
            const int32_t* ids = use_ids ? local_ids.data() : nullptr;
            const int64_t M_out = M_tail;

            // Compute T=1 canonical reference for every token t in 0..127 individually.
            std::vector<float> ref_t1(static_cast<size_t>(128) * static_cast<size_t>(M_out));
            const int64_t nb = K >> 5;
            for (int t = 0; t < 128; ++t) {
                sim_dispatch_head<WT>(W.data(),
                                      bq_full.data() + static_cast<size_t>(t) * static_cast<size_t>(nb),
                                      ids,
                                      ref_t1.data() + static_cast<size_t>(t) * static_cast<size_t>(M_out),
                                      M_out, K, 1);
            }

            // Verify EXACT 0-ULP bit-identical output across ALL T in {1,2,3,4,7,15,16,17,32,33,64,128}!
            for (int T : T_list) {
                std::vector<float> out(static_cast<size_t>(T) * static_cast<size_t>(M_out));
                sim_dispatch_head<WT>(W.data(), bq_full.data(), ids, out.data(), M_out, K, T);
                size_t bit_diffs = 0;
                for (size_t i = 0; i < out.size(); ++i) {
                    if (f32_bits(out[i]) != f32_bits(ref_t1[i])) ++bit_diffs;
                }
                if (bit_diffs != 0) {
                    std::fprintf(stderr, "FAIL %s K=%lld ids=%d T=%d: %zu bit diffs vs T=1!\n",
                                 name, static_cast<long long>(K), use_ids, T, bit_diffs);
                    std::exit(1);
                }
            }

            // Verify accuracy vs scalar FP64 ground truth (first 4 tokens to stay fast & thorough).
            std::vector<float> out4(static_cast<size_t>(4) * static_cast<size_t>(M_out));
            sim_dispatch_head<WT>(W.data(), bq_full.data(), ids, out4.data(), M_out, K, 4);
            const auto fp64_q8 = ref_head_fp64<WT>(W.data(), bq_full.data(), x_full.data(), ids, M_out, K, 4, true);
            const auto fp64_f32 = ref_head_fp64<WT>(W.data(), bq_full.data(), x_full.data(), ids, M_out, K, 4, false);
            const double cos_q8 = cosine_sim(out4, fp64_q8);
            const double cos_f32 = cosine_sim(out4, fp64_f32);
            double max_abs = 0.0;
            for (size_t i = 0; i < out4.size(); ++i) {
                max_abs = std::max(max_abs, std::fabs(static_cast<double>(out4[i]) - static_cast<double>(fp64_q8[i])));
            }
            if (cos_q8 < 0.9999999 || cos_f32 < 0.999) {
                std::fprintf(stderr, "FAIL %s K=%lld ids=%d: cos_q8=%.9f cos_f32=%.6f max_abs=%.3e\n",
                             name, static_cast<long long>(K), use_ids, cos_q8, cos_f32, max_abs);
                std::exit(1);
            }
        }
    }
    std::printf("[PASS] lm_head %-6s: 0-ULP bit-exact across T={1..128}, K={2048,2560}, M=37 tail, ids={0,1}\n", name);
}

// ============================================================================
// Part 1B Simulators: DFlash-2 Tile-8 & Row-Major WMMA + F16/BF16 WMMA
// ============================================================================

void pack_q8_tile8_host_ref(const int8_t* src_qs, const uint16_t* src_d,
                            int8_t* dst_qs, uint16_t* dst_d, int M, int K) {
    const int nb = K >> 5;
    const int steps = K >> 9;
    const int ng = M >> 3;
    for (int g = 0; g < ng; ++g) {
        for (int st = 0; st < steps; ++st) {
            const size_t base_q = (static_cast<size_t>(g) * static_cast<size_t>(steps) + static_cast<size_t>(st)) * 4096u;
            const size_t base_d = (static_cast<size_t>(g) * static_cast<size_t>(steps) + static_cast<size_t>(st)) * 128u;
            for (int r = 0; r < 8; ++r) {
                const int row = (g << 3) + r;
                std::memcpy(dst_qs + base_q + static_cast<size_t>(r) * 512u,
                            src_qs + static_cast<size_t>(row) * static_cast<size_t>(K) + static_cast<size_t>(st) * 512u,
                            512u);
                std::memcpy(dst_d + base_d + static_cast<size_t>(r) * 16u,
                            src_d + static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(st) * 16u,
                            16u * sizeof(uint16_t));
            }
        }
    }
}

void quantize_q8f32_host(const std::vector<float>& x, std::vector<int8_t>& xq,
                         std::vector<float>& xsc, int B, int K) {
    const int nb = K >> 5;
    xq.resize(static_cast<size_t>(B) * static_cast<size_t>(K));
    xsc.resize(static_cast<size_t>(B) * static_cast<size_t>(nb));
    for (int t = 0; t < B; ++t) {
        for (int b = 0; b < nb; ++b) {
            const float* p = x.data() + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u;
            float am = 0.0f;
            for (int i = 0; i < 32; ++i) am = std::max(am, std::fabs(p[i]));
            const float sc = am * (1.0f / 127.0f);
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            xsc[static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)] = sc;
            for (int i = 0; i < 32; ++i) {
                int q = static_cast<int>(std::rintf(p[i] * inv));
                q = std::clamp(q, -127, 127);
                xq[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u + static_cast<size_t>(i)] =
                    static_cast<int8_t>(q);
            }
        }
    }
}

// Simulate 4-wave DFlash-2 iu8 WMMA GEMM and also verify exact int32 dot parity vs sdot4!
void sim_df2_gemm_wmma(const int8_t* Wqs, const uint16_t* Wd,
                       const int8_t* Wqs_rm_ref,
                       const int8_t* xq, const float* xsc,
                       float* y, int M, int K, int B, bool tile8, int64_t& int32_mismatches) {
    const int nb = K >> 5;
    const int steps = tile8 ? (nb >> 4) : ((nb + 15) >> 4);
    for (int c0 = 0; c0 < B; c0 += 16) {
        const int nc = std::min(16, B - c0);
        for (int row_g = 0; row_g < M; row_g += 16) {
            std::array<std::array<std::array<float, 16>, 16>, 4> s_out{};
            for (int warp = 0; warp < 4; ++warp) {
                std::array<std::array<float, 8>, 32> acc{};
                for (int st = 0; st < steps; ++st) {
                    for (int s = 0; s < 4; ++s) {
                        const int bi = warp + s * 4;
                        const int b_glob = st * 16 + bi;
                        std::array<std::array<uint32_t, 4>, 32> fa0{}, fa1{}, fb0{}, fb1{};
                        std::array<float, 32> dw_l{}, dx_l{};
                        for (int l = 0; l < 32; ++l) {
                            const int l16 = l & 15;
                            if (tile8) {
                                const int row_in_8 = l16 & 7;
                                const bool hi8 = (l16 >= 8) && (row_g + 8 < M);
                                const int g_row0 = hi8 ? (row_g + 8) : row_g;
                                const int8_t* p = Wqs + static_cast<size_t>(g_row0) * static_cast<size_t>(K) +
                                                  static_cast<size_t>(st) * 4096u +
                                                  static_cast<size_t>(row_in_8) * 512u +
                                                  static_cast<size_t>(bi) * 32u;
                                std::memcpy(fa0[static_cast<size_t>(l)].data(), p + 0, 16);
                                std::memcpy(fa1[static_cast<size_t>(l)].data(), p + 16, 16);
                                const uint16_t dh = Wd[static_cast<size_t>(g_row0) * static_cast<size_t>(nb) +
                                                       static_cast<size_t>(st) * 128u +
                                                       static_cast<size_t>(row_in_8) * 16u +
                                                       static_cast<size_t>(bi)];
                                dw_l[static_cast<size_t>(l)] = gx::f16_to_f32(dh);
                            } else if (b_glob < nb) {
                                const int row = std::min(row_g + l16, M - 1);
                                const int8_t* p = Wqs + static_cast<size_t>(row) * static_cast<size_t>(K) +
                                                  static_cast<size_t>(b_glob) * 32u;
                                std::memcpy(fa0[static_cast<size_t>(l)].data(), p + 0, 16);
                                std::memcpy(fa1[static_cast<size_t>(l)].data(), p + 16, 16);
                                dw_l[static_cast<size_t>(l)] = gx::f16_to_f32(
                                    Wd[static_cast<size_t>(row) * static_cast<size_t>(nb) + static_cast<size_t>(b_glob)]);
                            }
                            if (l16 < nc && b_glob < nb) {
                                const int8_t* xp = xq + static_cast<size_t>(c0 + l16) * static_cast<size_t>(K) +
                                                   static_cast<size_t>(b_glob) * 32u;
                                std::memcpy(fb0[static_cast<size_t>(l)].data(), xp + 0, 16);
                                std::memcpy(fb1[static_cast<size_t>(l)].data(), xp + 16, 16);
                                dx_l[static_cast<size_t>(l)] =
                                    xsc[static_cast<size_t>(c0 + l16) * static_cast<size_t>(nb) + static_cast<size_t>(b_glob)];
                            }
                        }
                        std::array<std::array<int32_t, 8>, 32> z{}, d0{}, dot{};
                        sim_wmma_iu8_w32(fa0, fb0, z, d0);
                        sim_wmma_iu8_w32(fa1, fb1, d0, dot);

                        // Exact int32 parity check against scalar sdot4 over raw row-major weights!
                        if (Wqs_rm_ref && b_glob < nb) {
                            for (int l = 0; l < 32; ++l) {
                                const int col = l & 15;
                                const int hi = l >> 4;
                                if (col >= nc) continue;
                                for (int k = 0; k < 8; ++k) {
                                    const int r = 2 * k + hi;
                                    if (row_g + r >= M) continue;
                                    const int8_t* wr = Wqs_rm_ref + static_cast<size_t>(row_g + r) * static_cast<size_t>(K) +
                                                       static_cast<size_t>(b_glob) * 32u;
                                    const int8_t* xr = xq + static_cast<size_t>(c0 + col) * static_cast<size_t>(K) +
                                                       static_cast<size_t>(b_glob) * 32u;
                                    int32_t ref_i32 = 0;
                                    for (int j = 0; j < 32; ++j) ref_i32 += static_cast<int32_t>(wr[j]) * static_cast<int32_t>(xr[j]);
                                    if (dot[static_cast<size_t>(l)][static_cast<size_t>(k)] != ref_i32) ++int32_mismatches;
                                }
                            }
                        }

                        for (int l = 0; l < 32; ++l) {
                            const int hi = l >> 4;
                            for (int k = 0; k < 8; ++k) {
                                const float dw = dw_l[static_cast<size_t>(2 * k + hi)];
                                acc[static_cast<size_t>(l)][static_cast<size_t>(k)] = std::fmaf(
                                    dw * dx_l[static_cast<size_t>(l)],
                                    static_cast<float>(dot[static_cast<size_t>(l)][static_cast<size_t>(k)]),
                                    acc[static_cast<size_t>(l)][static_cast<size_t>(k)]);
                            }
                        }
                    }
                }
                for (int l = 0; l < 32; ++l) {
                    const int col = l & 15, hi = l >> 4;
                    if (col < nc) {
                        for (int k = 0; k < 8; ++k) {
                            s_out[static_cast<size_t>(warp)][static_cast<size_t>(2 * k + hi)][static_cast<size_t>(col)] =
                                acc[static_cast<size_t>(l)][static_cast<size_t>(k)];
                        }
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                if (row_g + r >= M) continue;
                for (int c = 0; c < nc; ++c) {
                    y[static_cast<size_t>(c0 + c) * static_cast<size_t>(M) + static_cast<size_t>(row_g + r)] =
                        (s_out[0][static_cast<size_t>(r)][static_cast<size_t>(c)] +
                         s_out[1][static_cast<size_t>(r)][static_cast<size_t>(c)]) +
                        (s_out[2][static_cast<size_t>(r)][static_cast<size_t>(c)] +
                         s_out[3][static_cast<size_t>(r)][static_cast<size_t>(c)]);
                }
            }
        }
    }
}

std::vector<float> ref_df2_gemm_f32(const int8_t* Wqs_rm, const uint16_t* Wd_rm,
                                    const int8_t* xq, const float* xsc,
                                    int M, int K, int B) {
    const int nb = K >> 5;
    std::vector<float> y(static_cast<size_t>(B) * static_cast<size_t>(M), 0.0f);
    for (int t = 0; t < B; ++t) {
        for (int r = 0; r < M; ++r) {
            double acc = 0.0;
            for (int b = 0; b < nb; ++b) {
                const double dw = static_cast<double>(gx::f16_to_f32(Wd_rm[static_cast<size_t>(r) * static_cast<size_t>(nb) + static_cast<size_t>(b)]));
                const double dx = static_cast<double>(xsc[static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(b)]);
                int32_t s = 0;
                const int8_t* wr = Wqs_rm + static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u;
                const int8_t* xr = xq + static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(b) * 32u;
                for (int j = 0; j < 32; ++j) s += static_cast<int32_t>(wr[j]) * static_cast<int32_t>(xr[j]);
                acc += (dw * dx) * static_cast<double>(s);
            }
            y[static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(r)] = static_cast<float>(acc);
        }
    }
    return y;
}

template <uint32_t WT>
void sim_df2_gemm_f16_wmma(const uint8_t* W, const float* x_f32, float* y,
                           int M, int K, int row_bytes, int B) {
    constexpr bool kIsBf16 = (WT == gx::kT_BF16);
    const int n_steps = (K + 255) >> 8;
    for (int c0 = 0; c0 < B; c0 += 16) {
        const int nc = std::min(16, B - c0);
        for (int row_g = 0; row_g < M; row_g += 16) {
            std::array<std::array<std::array<float, 16>, 16>, 4> s_out{};
            for (int warp = 0; warp < 4; ++warp) {
                std::array<std::array<float, 8>, 32> acc{};
                for (int sb = 0; sb < n_steps; ++sb) {
                    // Convert x_f32 tile [nc, 256] -> BF16 or FP16 (exact kernel semantics)
                    std::array<std::array<float, 256>, 16> s_xh{};
                    for (int c = 0; c < nc; ++c) {
                        for (int j = 0; j < 256; ++j) {
                            const int gk = sb * 256 + j;
                            const float xv = (gk < K) ? x_f32[static_cast<size_t>(c0 + c) * static_cast<size_t>(K) + static_cast<size_t>(gk)] : 0.0f;
                            if constexpr (kIsBf16) {
                                s_xh[static_cast<size_t>(c)][static_cast<size_t>(j)] = gx::bf16_to_f32(host_f32_to_bf16(xv));
                            } else {
                                s_xh[static_cast<size_t>(c)][static_cast<size_t>(j)] = gx::f16_to_f32(host_f32_to_f16(xv));
                            }
                        }
                    }
                    for (int s = 0; s < 4; ++s) {
                        const int sub16 = warp + s * 4;
                        const int k_off = sb * 256 + sub16 * 16;
                        if (k_off >= K) continue;
                        std::array<std::array<float, 16>, 32> A{}, Bmat{};
                        std::array<float, 32> ds_l{}, dm_l{};
                        for (int l = 0; l < 32; ++l) {
                            const int l16 = l & 15;
                            const int row = std::min(row_g + l16, M - 1);
                            const uint8_t* wrow = W + static_cast<size_t>(row) * static_cast<size_t>(row_bytes);
                            if constexpr (kIsBf16) {
                                const uint16_t* wp = reinterpret_cast<const uint16_t*>(wrow) + k_off;
                                for (int j = 0; j < 16; ++j) A[static_cast<size_t>(l)][static_cast<size_t>(j)] = gx::bf16_to_f32(wp[j]);
                            } else if constexpr (WT == gx::kT_Q4_K) {
                                const uint8_t* blk = wrow + static_cast<size_t>(sb) * 144u;
                                const int sub_blk = sub16 >> 1, half = sub16 & 1, j64 = sub_blk >> 1;
                                const int sh = (sub_blk & 1) ? 4 : 0;
                                const uint8_t* qp = blk + 16 + j64 * 32 + half * 16;
                                for (int j = 0; j < 16; ++j) A[static_cast<size_t>(l)][static_cast<size_t>(j)] = static_cast<float>((qp[j] >> sh) & 0x0Fu);
                                const float d = gx::f16_to_f32(gx::u16_load(blk + 0));
                                const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
                                uint8_t sc = 0, mn = 0;
                                gx::get_scale_min_k4(sub_blk, blk + 4, &sc, &mn);
                                ds_l[static_cast<size_t>(l)] = d * static_cast<float>(sc);
                                dm_l[static_cast<size_t>(l)] = dmin * static_cast<float>(mn);
                            } else if constexpr (WT == gx::kT_Q6_K) {
                                const uint8_t* blk = wrow + static_cast<size_t>(sb) * 210u;
                                const int n = sub16 >> 3, qtr = (sub16 >> 1) & 3, l0 = (sub16 & 1) << 4;
                                const uint8_t* ql_p = blk + n * 64 + ((qtr & 1) ? 32 : 0) + l0;
                                const uint8_t* qh_p = blk + 128 + n * 32 + l0;
                                const int ql_sh = (qtr < 2) ? 0 : 4, qh_sh = 2 * qtr;
                                for (int j = 0; j < 16; ++j) {
                                    const int q5 = static_cast<int>((ql_p[j] >> ql_sh) & 0x0Fu);
                                    const int hi2 = static_cast<int>((qh_p[j] >> qh_sh) & 0x03u);
                                    A[static_cast<size_t>(l)][static_cast<size_t>(j)] = static_cast<float>((q5 | (hi2 << 4)) - 32);
                                }
                                const float d = gx::f16_to_f32(gx::u16_load(blk + 208));
                                ds_l[static_cast<size_t>(l)] = d * static_cast<float>(static_cast<int8_t>(blk[192 + sub16]));
                            }
                            if (l16 < nc) {
                                for (int j = 0; j < 16; ++j) {
                                    Bmat[static_cast<size_t>(l)][static_cast<size_t>(j)] =
                                        s_xh[static_cast<size_t>(l16)][static_cast<size_t>(sub16 * 16 + j)];
                                }
                            }
                        }
                        if constexpr (kIsBf16) {
                            sim_wmma_f16_w32(A, Bmat, acc, acc);
                        } else {
                            std::array<std::array<float, 8>, 32> z{}, dot{};
                            sim_wmma_f16_w32(A, Bmat, z, dot);
                            for (int l = 0; l < 32; ++l) {
                                const int hi = l >> 4;
                                float sx = 0.0f;
                                if constexpr (WT == gx::kT_Q4_K) {
                                    for (int j = 0; j < 16; ++j) sx += Bmat[static_cast<size_t>(l)][static_cast<size_t>(j)];
                                }
                                for (int k = 0; k < 8; ++k) {
                                    const float ds = ds_l[static_cast<size_t>(2 * k + hi)];
                                    const float dm = dm_l[static_cast<size_t>(2 * k + hi)];
                                    float& ac = acc[static_cast<size_t>(l)][static_cast<size_t>(k)];
                                    if constexpr (WT == gx::kT_Q4_K) {
                                        ac = std::fmaf(ds, dot[static_cast<size_t>(l)][static_cast<size_t>(k)], ac) - dm * sx;
                                    } else {
                                        ac = std::fmaf(ds, dot[static_cast<size_t>(l)][static_cast<size_t>(k)], ac);
                                    }
                                }
                            }
                        }
                    }
                }
                for (int l = 0; l < 32; ++l) {
                    const int col = l & 15, hi = l >> 4;
                    if (col < nc) {
                        for (int k = 0; k < 8; ++k) {
                            s_out[static_cast<size_t>(warp)][static_cast<size_t>(2 * k + hi)][static_cast<size_t>(col)] =
                                acc[static_cast<size_t>(l)][static_cast<size_t>(k)];
                        }
                    }
                }
            }
            for (int r = 0; r < 16; ++r) {
                if (row_g + r >= M) continue;
                for (int c = 0; c < nc; ++c) {
                    y[static_cast<size_t>(c0 + c) * static_cast<size_t>(M) + static_cast<size_t>(row_g + r)] =
                        (s_out[0][static_cast<size_t>(r)][static_cast<size_t>(c)] +
                         s_out[1][static_cast<size_t>(r)][static_cast<size_t>(c)]) +
                        (s_out[2][static_cast<size_t>(r)][static_cast<size_t>(c)] +
                         s_out[3][static_cast<size_t>(r)][static_cast<size_t>(c)]);
                }
            }
        }
    }
}

void make_q8_soa(int M, int K, Rng& rng, std::vector<int8_t>& qs_rm, std::vector<uint16_t>& d_rm,
                 std::vector<int8_t>& qs_t8, std::vector<uint16_t>& d_t8) {
    const int nb = K >> 5;
    qs_rm.resize(static_cast<size_t>(M) * static_cast<size_t>(K));
    d_rm.resize(static_cast<size_t>(M) * static_cast<size_t>(nb));
    for (int8_t& v : qs_rm) v = static_cast<int8_t>(static_cast<int>(rng.next_u32() % 255u) - 127);
    for (uint16_t& dh : d_rm) dh = host_f32_to_f16(rng.next_f32(0.005f, 0.05f));
    if (gx::v04::df2::can_pack_t8(M, K)) {
        qs_t8.resize(qs_rm.size());
        d_t8.resize(d_rm.size());
        pack_q8_tile8_host_ref(qs_rm.data(), d_rm.data(), qs_t8.data(), d_t8.data(), M, K);
    }
}

void test_df2_wmma(Rng& rng) {
    int64_t total_i32_mismatches = 0;

    // 1. Tile-8 GEMM (B=16, M=40 [M%16==8 tail!], K=1024) + Row-Major GEMM (B=15, M=37, K=320)
    {
        const int B = 16, M = 40, K = 1024;
        std::vector<int8_t> qs_rm, qs_t8, xq;
        std::vector<uint16_t> d_rm, d_t8;
        std::vector<float> x_f32(static_cast<size_t>(B) * static_cast<size_t>(K)), xsc;
        for (float& v : x_f32) v = rng.next_f32(-2.0f, 2.0f);
        quantize_q8f32_host(x_f32, xq, xsc, B, K);
        make_q8_soa(M, K, rng, qs_rm, d_rm, qs_t8, d_t8);

        std::vector<float> y_wmma(static_cast<size_t>(B) * static_cast<size_t>(M), 0.0f);
        sim_df2_gemm_wmma(qs_t8.data(), d_t8.data(), qs_rm.data(), xq.data(), xsc.data(),
                          y_wmma.data(), M, K, B, true, total_i32_mismatches);
        const auto y_ref = ref_df2_gemm_f32(qs_rm.data(), d_rm.data(), xq.data(), xsc.data(), M, K, B);
        const double cos = cosine_sim(y_wmma, y_ref);
        if (cos < 0.9999999 || total_i32_mismatches != 0) {
            std::fprintf(stderr, "FAIL DF2 GEMM t8: cos=%.9f i32_mm=%lld\n", cos, static_cast<long long>(total_i32_mismatches));
            std::exit(1);
        }
    }
    {
        const int B = 15, M = 37, K = 320;
        std::vector<int8_t> qs_rm, qs_t8, xq;
        std::vector<uint16_t> d_rm, d_t8;
        std::vector<float> x_f32(static_cast<size_t>(B) * static_cast<size_t>(K)), xsc;
        for (float& v : x_f32) v = rng.next_f32(-2.0f, 2.0f);
        quantize_q8f32_host(x_f32, xq, xsc, B, K);
        make_q8_soa(M, K, rng, qs_rm, d_rm, qs_t8, d_t8);

        std::vector<float> y_wmma(static_cast<size_t>(B) * static_cast<size_t>(M), 0.0f);
        sim_df2_gemm_wmma(qs_rm.data(), d_rm.data(), qs_rm.data(), xq.data(), xsc.data(),
                          y_wmma.data(), M, K, B, false, total_i32_mismatches);
        const auto y_ref = ref_df2_gemm_f32(qs_rm.data(), d_rm.data(), xq.data(), xsc.data(), M, K, B);
        const double cos = cosine_sim(y_wmma, y_ref);
        if (cos < 0.9999999 || total_i32_mismatches != 0) {
            std::fprintf(stderr, "FAIL DF2 GEMM rm: cos=%.9f i32_mm=%lld\n", cos, static_cast<long long>(total_i32_mismatches));
            std::exit(1);
        }
    }

    // 2. Fused QKV (3 segments: Mq=64, Mk=32, Mv=32, K=512, B=16)
    {
        const int B = 16, Mq = 64, Mk = 32, Mv = 32, K = 512;
        std::vector<int8_t> q_rm, q_t8, k_rm, k_t8, v_rm, v_t8, xq;
        std::vector<uint16_t> qd_rm, qd_t8, kd_rm, kd_t8, vd_rm, vd_t8;
        std::vector<float> x_f32(static_cast<size_t>(B) * static_cast<size_t>(K)), xsc;
        for (float& v : x_f32) v = rng.next_f32(-1.5f, 1.5f);
        quantize_q8f32_host(x_f32, xq, xsc, B, K);
        make_q8_soa(Mq, K, rng, q_rm, qd_rm, q_t8, qd_t8);
        make_q8_soa(Mk, K, rng, k_rm, kd_rm, k_t8, kd_t8);
        make_q8_soa(Mv, K, rng, v_rm, vd_rm, v_t8, vd_t8);

        std::vector<float> yq(static_cast<size_t>(B) * static_cast<size_t>(Mq));
        std::vector<float> yk(static_cast<size_t>(B) * static_cast<size_t>(Mk));
        std::vector<float> yv(static_cast<size_t>(B) * static_cast<size_t>(Mv));
        sim_df2_gemm_wmma(q_t8.data(), qd_t8.data(), q_rm.data(), xq.data(), xsc.data(), yq.data(), Mq, K, B, true, total_i32_mismatches);
        sim_df2_gemm_wmma(k_t8.data(), kd_t8.data(), k_rm.data(), xq.data(), xsc.data(), yk.data(), Mk, K, B, true, total_i32_mismatches);
        sim_df2_gemm_wmma(v_t8.data(), vd_t8.data(), v_rm.data(), xq.data(), xsc.data(), yv.data(), Mv, K, B, true, total_i32_mismatches);
        const double cq = cosine_sim(yq, ref_df2_gemm_f32(q_rm.data(), qd_rm.data(), xq.data(), xsc.data(), Mq, K, B));
        const double ck = cosine_sim(yk, ref_df2_gemm_f32(k_rm.data(), kd_rm.data(), xq.data(), xsc.data(), Mk, K, B));
        const double cv = cosine_sim(yv, ref_df2_gemm_f32(v_rm.data(), vd_rm.data(), xq.data(), xsc.data(), Mv, K, B));
        if (cq < 0.9999999 || ck < 0.9999999 || cv < 0.9999999 || total_i32_mismatches != 0) {
            std::fprintf(stderr, "FAIL DF2 QKV: cq=%.9f ck=%.9f cv=%.9f\n", cq, ck, cv);
            std::exit(1);
        }
    }

    // 3. Fused Gate+Up -> SiLU -> per-32 Q8F32 quant (M=96, K=512, B=16)
    {
        const int B = 16, M = 96, K = 512;
        std::vector<int8_t> g_rm, g_t8, u_rm, u_t8, xq_in;
        std::vector<uint16_t> gd_rm, gd_t8, ud_rm, ud_t8;
        std::vector<float> x_f32(static_cast<size_t>(B) * static_cast<size_t>(K)), xsc_in;
        for (float& v : x_f32) v = rng.next_f32(-1.5f, 1.5f);
        quantize_q8f32_host(x_f32, xq_in, xsc_in, B, K);
        make_q8_soa(M, K, rng, g_rm, gd_rm, g_t8, gd_t8);
        make_q8_soa(M, K, rng, u_rm, ud_rm, u_t8, ud_t8);

        std::vector<float> g_wmma(static_cast<size_t>(B) * static_cast<size_t>(M));
        std::vector<float> u_wmma(static_cast<size_t>(B) * static_cast<size_t>(M));
        sim_df2_gemm_wmma(g_t8.data(), gd_t8.data(), g_rm.data(), xq_in.data(), xsc_in.data(), g_wmma.data(), M, K, B, true, total_i32_mismatches);
        sim_df2_gemm_wmma(u_t8.data(), ud_t8.data(), u_rm.data(), xq_in.data(), xsc_in.data(), u_wmma.data(), M, K, B, true, total_i32_mismatches);
        std::vector<float> mid_wmma(static_cast<size_t>(B) * static_cast<size_t>(M));
        for (size_t i = 0; i < mid_wmma.size(); ++i) mid_wmma[i] = host_silu(g_wmma[i]) * u_wmma[i];
        std::vector<int8_t> xq_out_wmma;
        std::vector<float> xsc_out_wmma;
        quantize_q8f32_host(mid_wmma, xq_out_wmma, xsc_out_wmma, B, M);

        const auto g_ref = ref_df2_gemm_f32(g_rm.data(), gd_rm.data(), xq_in.data(), xsc_in.data(), M, K, B);
        const auto u_ref = ref_df2_gemm_f32(u_rm.data(), ud_rm.data(), xq_in.data(), xsc_in.data(), M, K, B);
        std::vector<float> mid_ref(static_cast<size_t>(B) * static_cast<size_t>(M));
        for (size_t i = 0; i < mid_ref.size(); ++i) mid_ref[i] = host_silu(g_ref[i]) * u_ref[i];
        std::vector<int8_t> xq_out_ref;
        std::vector<float> xsc_out_ref;
        quantize_q8f32_host(mid_ref, xq_out_ref, xsc_out_ref, B, M);

        // Compare dequantized Q8F32 outputs & FP32 mid
        std::vector<float> dq_wmma(mid_wmma.size()), dq_ref(mid_ref.size());
        const int nbm = M >> 5;
        for (int t = 0; t < B; ++t) {
            for (int r = 0; r < M; ++r) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(r);
                const size_t si = static_cast<size_t>(t) * static_cast<size_t>(nbm) + static_cast<size_t>(r >> 5);
                dq_wmma[idx] = static_cast<float>(xq_out_wmma[idx]) * xsc_out_wmma[si];
                dq_ref[idx] = static_cast<float>(xq_out_ref[idx]) * xsc_out_ref[si];
            }
        }
        const double cos_mid = cosine_sim(mid_wmma, mid_ref);
        const double cos_q8 = cosine_sim(dq_wmma, dq_ref);
        if (cos_mid < 0.9999999 || cos_q8 < 0.999999 || total_i32_mismatches != 0) {
            std::fprintf(stderr, "FAIL DF2 GU+SiLU+Q8: cos_mid=%.9f cos_q8=%.9f\n", cos_mid, cos_q8);
            std::exit(1);
        }
    }

    // 4. Fused convproj + pre-conv + per-32 Q8F32 quant (H=512, gs=16, groups=32, M=128, B=16)
    {
        const int B = 16, H = 512, gs = 16, groups = H / gs, M = 4 * groups, nb = H >> 5;
        std::vector<int8_t> w_rm, w_t8, xq_in;
        std::vector<uint16_t> wd_rm, wd_t8;
        std::vector<float> x_f32(static_cast<size_t>(B) * static_cast<size_t>(H)), xsc_in;
        std::vector<float> base_k(static_cast<size_t>(4) * static_cast<size_t>(H));
        for (float& v : x_f32) v = rng.next_f32(-1.5f, 1.5f);
        for (float& v : base_k) v = rng.next_f32(-0.5f, 0.5f);
        quantize_q8f32_host(x_f32, xq_in, xsc_in, B, H);
        make_q8_soa(M, H, rng, w_rm, wd_rm, w_t8, wd_t8);

        std::vector<float> dyn_wmma(static_cast<size_t>(B) * static_cast<size_t>(M));
        sim_df2_gemm_wmma(w_t8.data(), wd_t8.data(), w_rm.data(), xq_in.data(), xsc_in.data(),
                          dyn_wmma.data(), M, H, B, true, total_i32_mismatches);

        // Simulate exact fused pre-conv + per-32 Q8F32 quant mapping from k_v04_df2_convproj_dyn_q8_wmma
        std::vector<int8_t> xq_out_w(static_cast<size_t>(B) * static_cast<size_t>(H));
        std::vector<float> xsc_out_w(static_cast<size_t>(B) * static_cast<size_t>(nb));
        const int g16_cnt = groups >> 4;
        for (int bx = 0; bx < g16_cnt; ++bx) {
            const int g_base = bx << 4;
            for (int c = 0; c < B; ++c) {
                for (int bi32 = 0; bi32 < 8; ++bi32) {
                    const int b_glob = (bx << 3) + bi32;
                    float vals[32];
                    float am = 0.0f;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int d = (b_glob << 5) + lane;
                        const int g_loc = (bi32 << 1) + (lane >> 4);
                        const float d0v = dyn_wmma[static_cast<size_t>(c) * static_cast<size_t>(M) + static_cast<size_t>(g_base + g_loc)];
                        const float d1v = dyn_wmma[static_cast<size_t>(c) * static_cast<size_t>(M) + static_cast<size_t>(groups + g_base + g_loc)];
                        const float xc = x_f32[static_cast<size_t>(c) * static_cast<size_t>(H) + static_cast<size_t>(d)];
                        float v = base_k[static_cast<size_t>(d)] * xc + d0v * xc;
                        if (c > 0) {
                            const float xp = x_f32[static_cast<size_t>(c - 1) * static_cast<size_t>(H) + static_cast<size_t>(d)];
                            v += base_k[static_cast<size_t>(H) + static_cast<size_t>(d)] * xp;
                            v += d1v * xp;
                        }
                        vals[lane] = v;
                        am = std::max(am, std::fabs(v));
                    }
                    const float sc = am * (1.0f / 127.0f);
                    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    xsc_out_w[static_cast<size_t>(c) * static_cast<size_t>(nb) + static_cast<size_t>(b_glob)] = sc;
                    for (int lane = 0; lane < 32; ++lane) {
                        const int d = (b_glob << 5) + lane;
                        const int qc = std::clamp(static_cast<int>(std::rintf(vals[lane] * inv)), -127, 127);
                        xq_out_w[static_cast<size_t>(c) * static_cast<size_t>(H) + static_cast<size_t>(d)] = static_cast<int8_t>(qc);
                    }
                }
            }
        }

        // Compare against scalar reference
        const auto dyn_ref = ref_df2_gemm_f32(w_rm.data(), wd_rm.data(), xq_in.data(), xsc_in.data(), M, H, B);
        std::vector<float> pre_ref(static_cast<size_t>(B) * static_cast<size_t>(H));
        for (int t = 0; t < B; ++t) {
            for (int d = 0; d < H; ++d) {
                const int g = d / gs;
                const float xc = x_f32[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(d)];
                float v = base_k[static_cast<size_t>(d)] * xc +
                          dyn_ref[static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(g)] * xc;
                if (t > 0) {
                    const float xp = x_f32[static_cast<size_t>(t - 1) * static_cast<size_t>(H) + static_cast<size_t>(d)];
                    v += base_k[static_cast<size_t>(H) + static_cast<size_t>(d)] * xp +
                         dyn_ref[static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(groups + g)] * xp;
                }
                pre_ref[static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(d)] = v;
            }
        }
        std::vector<int8_t> xq_out_ref;
        std::vector<float> xsc_out_ref;
        quantize_q8f32_host(pre_ref, xq_out_ref, xsc_out_ref, B, H);
        std::vector<float> dq_w(pre_ref.size()), dq_r(pre_ref.size());
        for (int t = 0; t < B; ++t) {
            for (int d = 0; d < H; ++d) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(H) + static_cast<size_t>(d);
                const size_t si = static_cast<size_t>(t) * static_cast<size_t>(nb) + static_cast<size_t>(d >> 5);
                dq_w[idx] = static_cast<float>(xq_out_w[idx]) * xsc_out_w[si];
                dq_r[idx] = static_cast<float>(xq_out_ref[idx]) * xsc_out_ref[si];
            }
        }
        const double cos_dyn = cosine_sim(dyn_wmma, dyn_ref);
        const double cos_pre = cosine_sim(dq_w, dq_r);
        if (cos_dyn < 0.9999999 || cos_pre < 0.999999 || total_i32_mismatches != 0) {
            std::fprintf(stderr, "FAIL DF2 convproj+dyn+Q8: cos_dyn=%.9f cos_pre=%.9f\n", cos_dyn, cos_pre);
            std::exit(1);
        }
    }

    // 5. BF16 / Q4_K / Q6_K f16/bf16 WMMA path (zero Q8 activation drift!)
    {
        const int B = 16, M = 37, K = 512;
        std::vector<float> x_f32(static_cast<size_t>(B) * static_cast<size_t>(K));
        for (float& v : x_f32) v = rng.next_f32(-2.0f, 2.0f);

        // BF16
        std::vector<uint16_t> w_bf16(static_cast<size_t>(M) * static_cast<size_t>(K));
        for (uint16_t& h : w_bf16) h = host_f32_to_bf16(rng.next_f32(-0.5f, 0.5f));
        std::vector<float> y_bf16(static_cast<size_t>(B) * static_cast<size_t>(M));
        sim_df2_gemm_f16_wmma<gx::kT_BF16>(reinterpret_cast<const uint8_t*>(w_bf16.data()),
                                           x_f32.data(), y_bf16.data(), M, K, K * 2, B);
        std::vector<float> ref_bf16(static_cast<size_t>(B) * static_cast<size_t>(M));
        for (int t = 0; t < B; ++t) {
            for (int r = 0; r < M; ++r) {
                double a = 0.0;
                for (int k = 0; k < K; ++k) {
                    a += static_cast<double>(gx::bf16_to_f32(w_bf16[static_cast<size_t>(r) * static_cast<size_t>(K) + static_cast<size_t>(k)])) *
                         static_cast<double>(x_f32[static_cast<size_t>(t) * static_cast<size_t>(K) + static_cast<size_t>(k)]);
                }
                ref_bf16[static_cast<size_t>(t) * static_cast<size_t>(M) + static_cast<size_t>(r)] = static_cast<float>(a);
            }
        }
        const double cos_bf16 = cosine_sim(y_bf16, ref_bf16);

        // Q4_K
        const auto w_q4k = make_random_weights<gx::kT_Q4_K>(M, K, rng);
        std::vector<float> y_q4k(static_cast<size_t>(B) * static_cast<size_t>(M));
        sim_df2_gemm_f16_wmma<gx::kT_Q4_K>(w_q4k.data(), x_f32.data(), y_q4k.data(), M, K, (K >> 8) * 144, B);
        const auto ref_q4k = ref_head_fp64<gx::kT_Q4_K>(w_q4k.data(), nullptr, x_f32.data(), nullptr, M, K, B, false);
        const double cos_q4k = cosine_sim(y_q4k, ref_q4k);

        // Q6_K
        const auto w_q6k = make_random_weights<gx::kT_Q6_K>(M, K, rng);
        std::vector<float> y_q6k(static_cast<size_t>(B) * static_cast<size_t>(M));
        sim_df2_gemm_f16_wmma<gx::kT_Q6_K>(w_q6k.data(), x_f32.data(), y_q6k.data(), M, K, (K >> 8) * 210, B);
        const auto ref_q6k = ref_head_fp64<gx::kT_Q6_K>(w_q6k.data(), nullptr, x_f32.data(), nullptr, M, K, B, false);
        const double cos_q6k = cosine_sim(y_q6k, ref_q6k);

        if (cos_bf16 < 0.99999 || cos_q4k < 0.999999 || cos_q6k < 0.999999) {
            std::fprintf(stderr, "FAIL DF2 F16/BF16 WMMA: bf16=%.7f q4k=%.7f q6k=%.7f\n",
                         cos_bf16, cos_q4k, cos_q6k);
            std::exit(1);
        }
    }

    std::printf("[PASS] DFlash-2 WMMA: GEMM(t8+rm), QKV, GU+SiLU+Q8, convproj+Q8 (i32_mm=0, cos>=0.999999) + BF16/Q4_K/Q6_K f16 WMMA\n");
}

// ============================================================================
// Part 3: Toggle Precedence & Exhaustive v_perm_b32 IQ4_NL LUT Oracle
// ============================================================================

void check_env_case(const char* master, const char* w1, const char* min_b,
                    int exp_master, bool exp_w1, int exp_min_b) {
    // 1. Check pure evaluators directly.
    if (gx::v04::w1::eval_v04_wmma_master(master) != exp_master ||
        gx::v04::w1::eval_v04_w1_enabled(master, w1) != exp_w1 ||
        gx::v04::w1::eval_v04_df2_wmma_min_b(min_b) != exp_min_b) {
        std::fprintf(stderr, "FAIL eval toggle: master=%s w1=%s min_b=%s\n",
                     master ? master : "<unset>", w1 ? w1 : "<unset>", min_b ? min_b : "<unset>");
        std::exit(1);
    }
    // 2. Fork a child to verify the REAL cached std::getenv() functions!
    const pid_t pid = ::fork();
    if (pid == 0) {
        if (master) ::setenv("GX_V04_WMMA", master, 1); else ::unsetenv("GX_V04_WMMA");
        if (w1) ::setenv("GX_V04_WMMA_W1", w1, 1); else ::unsetenv("GX_V04_WMMA_W1");
        if (min_b) ::setenv("GX_V04_DF2_MIN_B", min_b, 1); else ::unsetenv("GX_V04_DF2_MIN_B");
        const bool ok = (gx::v04::w1::v04_wmma_master() == exp_master) &&
                        (gx::v04::w1::v04_w1_enabled() == exp_w1) &&
                        (gx::v04::w1::v04_df2_wmma_min_b() == exp_min_b);
        ::_exit(ok ? 0 : 1);
    }
    int status = 0;
    ::waitpid(pid, &status, 0);
    if (!WIFEXITED(status) || WEXITSTATUS(status) != 0) {
        std::fprintf(stderr, "FAIL real getenv toggle: master=%s w1=%s min_b=%s\n",
                     master ? master : "<unset>", w1 ? w1 : "<unset>", min_b ? min_b : "<unset>");
        std::exit(1);
    }
}

void test_toggles_and_iq4_lut() {
    // Master unset (-1) -> v0.4.0 certified default ON; W1=0 opts out; MIN_B defaults to 9.
    check_env_case(nullptr, nullptr, nullptr, -1, true,  9);
    check_env_case(nullptr, "1",     nullptr, -1, true,  9);
    check_env_case(nullptr, "0",     "4",     -1, false, 4);
    // Master=1 -> ON unless W1=0.
    check_env_case("1",     nullptr, nullptr,  1, true,  9);
    check_env_case("1",     "1",     "16",     1, true, 16);
    check_env_case("1",     "0",     nullptr,  1, false, 9);
    // Master=0 -> ALWAYS force OFF even when W1=1!
    check_env_case("0",     nullptr, nullptr,  0, false, 9);
    check_env_case("0",     "1",     "1",      0, false, 1);
    check_env_case("0",     "0",     nullptr,  0, false, 9);

    // Exhaustive v_perm_b32 IQ4_NL LUT verification across all 16^4 = 65,536 4-nibble words!
    for (uint32_t n0 = 0; n0 < 16u; ++n0) {
        for (uint32_t n1 = 0; n1 < 16u; ++n1) {
            for (uint32_t n2 = 0; n2 < 16u; ++n2) {
                for (uint32_t n3 = 0; n3 < 16u; ++n3) {
                    const uint32_t packed = n0 | (n1 << 8) | (n2 << 16) | (n3 << 24);
                    const uint32_t got = gx::v04::w1::v04_iq4nl_lut4_host(packed);
                    const int8_t e0 = static_cast<int8_t>(gx::iq4nl_value(static_cast<int>(n0)));
                    const int8_t e1 = static_cast<int8_t>(gx::iq4nl_value(static_cast<int>(n1)));
                    const int8_t e2 = static_cast<int8_t>(gx::iq4nl_value(static_cast<int>(n2)));
                    const int8_t e3 = static_cast<int8_t>(gx::iq4nl_value(static_cast<int>(n3)));
                    const uint32_t exp =
                        static_cast<uint32_t>(static_cast<uint8_t>(e0)) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(e1)) << 8) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(e2)) << 16) |
                        (static_cast<uint32_t>(static_cast<uint8_t>(e3)) << 24);
                    if (got != exp) {
                        std::fprintf(stderr, "FAIL IQ4_NL LUT at (%u,%u,%u,%u): got=0x%08X exp=0x%08X\n",
                                     n0, n1, n2, n3, got, exp);
                        std::exit(1);
                    }
                }
            }
        }
    }
    std::printf("[PASS] Toggles (9/9 GX_V04_WMMA/W1/MIN_B cases incl. master=0 override) + IQ4_NL v_perm_b32 LUT (65,536/65,536 exact)\n");
}

}  // namespace

int main() {
    Rng rng(0x202612280401ull);
    test_toggles_and_iq4_lut();
    test_head_format<gx::kT_Q8_0>("Q8_0", rng);
    test_head_format<gx::kT_Q6_K>("Q6_K", rng);
    test_head_format<gx::kT_Q4_K>("Q4_K", rng);
    test_head_format<gx::kT_Q5_K>("Q5_K", rng);
    test_head_format<gx::kT_IQ4_XS>("IQ4_XS", rng);
    test_df2_wmma(rng);
    std::printf("ALL v0.4.0 Stage W1 HOST ORACLE TESTS PASSED (0 errors, 0 bit diffs).\n");
    return 0;
}
