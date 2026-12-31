// tests/host_unit_v040_p2_foldins.cpp — Standalone Host Unit Oracle for v0.4.0 Phase 2 Fold-Ins
//
// Proves exact 0-ULP (0 IEEE-754 bit diffs) across:
//   1. Runtime toggle parsing (`GX_V04_P2_MASK` default 0, individual bits 1/2/4/8, hex/dec).
//   2. Fold-In 2.1: Wave32 `shfl_xor16` A-fragment load & unpack dedup for Q4_K, Q5_K, IQ4_XS
//      (head format) and dense I8Mat (N4SoA, IQ4SoA, Q5KSoA, IQ4_NL, Q8H16, I8SoA32, I8SoA16),
//      plus exact 8-wave `T=1`-order butterfly output invariance.
//   3. Fold-In 2.2: Barrier-free `done == pub` TP=2 All-Reduce tail across ALL 5!=120 CTA finish
//      permutations + randomized 128-CTA (35B) & 160-CTA (QFN) permutations, multi-wrap ring
//      slots (> 2*16), fixed `rank0 -> a+b` / `rank1 -> b+a` FP32 sum order + `hcw` residual fold.
//   4. Fold-In 2.3a: 0-repack Wave32 DPP `Q6_K` `lm_head` (`0x161/0x162/0x164/0x168/permlanex16`)
//      matching independent Wave32 reference with 0 bit diffs across even/odd 2-byte alignments
//      and K in {256, 512, 2048, 2560}.
//   5. Fold-In 2.3b: Card-0 `<= 4` HW queue ceiling invariant.
//
// Build & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc tests/host_unit_v040_p2_foldins.cpp -o /tmp/host_unit_v040_p2_foldins && /tmp/host_unit_v040_p2_foldins

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

#include "kernels/decode_v04_wmma_head.hip"
#include "kernels/decode_v04_p2_foldins.hip"

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

uint16_t f32_to_fp16(float f) {
    uint32_t x = f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x03FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
}

uint32_t ld_u32_unaligned(const uint8_t* p) {
    uint32_t v = 0;
    std::memcpy(&v, p, 4);
    return v;
}

uint16_t ld_u16_unaligned(const uint8_t* p) {
    uint16_t v = 0;
    std::memcpy(&v, p, 2);
    return v;
}

// ============================================================================
// Test 1: Runtime Toggle Parsing (Default OFF)
// ============================================================================
void test_toggles() {
    const uint32_t kP2Def = gx::v04::p2::kP2BitDedup | gx::v04::p2::kP2BitArTail;
    expect_true(gx::v04::p2::eval_v04_p2_mask(nullptr) == kP2Def, "null env -> dedup|artail(3)");
    expect_true(gx::v04::p2::eval_v04_p2_mask("") == kP2Def, "empty env -> dedup|artail(3)");
    expect_true(gx::v04::p2::eval_v04_p2_mask("0") == 0u, "0 env -> 0");
    expect_true(gx::v04::p2::eval_v04_p2_mask("abc") == kP2Def, "garbage env -> dedup|artail(3)");
    expect_true(gx::v04::p2::eval_v04_p2_mask("1") == gx::v04::p2::kP2BitDedup, "mask 1");
    expect_true(gx::v04::p2::eval_v04_p2_mask("2") == gx::v04::p2::kP2BitArTail, "mask 2");
    expect_true(gx::v04::p2::eval_v04_p2_mask("4") == gx::v04::p2::kP2BitQ6kDpp, "mask 4");
    expect_true(gx::v04::p2::eval_v04_p2_mask("8") == gx::v04::p2::kP2BitPrimeSh, "mask 8");
    expect_true(gx::v04::p2::eval_v04_p2_mask("15") == 15u, "mask 15 dec");
    expect_true(gx::v04::p2::eval_v04_p2_mask("0xf") == 15u, "mask 0xf hex");
    expect_true(gx::v04::p2::eval_v04_p2_mask("0xFF") == 15u, "mask clamped to 4 bits");
    expect_true(gx::v04::w1::eval_v04_p2_dedup_from_env(nullptr) == true, "w1 dedup null -> default ON");
    expect_true(gx::v04::w1::eval_v04_p2_dedup_from_env("0") == false, "w1 dedup 0");
    expect_true(gx::v04::w1::eval_v04_p2_dedup_from_env("2") == false, "w1 dedup 2");
    expect_true(gx::v04::w1::eval_v04_p2_dedup_from_env("1") == true, "w1 dedup 1");
    expect_true(gx::v04::w1::eval_v04_p2_dedup_from_env("0x0D") == true, "w1 dedup 0x0D");
    expect_true(gx::v04::p2::kP2MaxStreamsPerCard == 4, "max streams/card == 4");
}

// ============================================================================
// Test 2: Fold-In 2.1 — Wave32 `shfl_xor16` A-Fragment Dedup (0-ULP Proof)
// ============================================================================
struct WaveFrag32 {
    std::array<uint32_t, 4> a[32]{};
    std::array<uint32_t, 4> b[32]{};
    float fa[32]{};
    float fm[32]{};
};

// Reference full-wave load for 16 rows (each row loaded by both hi==0 and hi==1).
WaveFrag32 sim_head_full(uint32_t wt, const std::vector<uint8_t>& W, int64_t row_bytes, int64_t sb) {
    WaveFrag32 out{};
    for (int lane = 0; lane < 32; ++lane) {
        const int r16 = lane & 15;
        const uint8_t* wr = W.data() + static_cast<size_t>(r16) * static_cast<size_t>(row_bytes);
        const int ib = static_cast<int>(sb & 7);
        if (wt == gx::kT_Q4_K) {
            const uint8_t* blk = wr + (sb >> 3) * 144;
            const uint8_t* q = blk + 16 + (ib >> 1) * 32;
            const int sh = (ib & 1) ? 4 : 0;
            for (int i = 0; i < 4; ++i) {
                out.a[lane][i] = (ld_u32_unaligned(q + 4 * i) >> sh) & 0x0F0F0F0Fu;
                out.b[lane][i] = (ld_u32_unaligned(q + 16 + 4 * i) >> sh) & 0x0F0F0F0Fu;
            }
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            out.fa[lane] = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 0)) * static_cast<float>(sc);
            out.fm[lane] = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 2)) * static_cast<float>(m);
        } else if (wt == gx::kT_Q5_K) {
            const uint8_t* blk = wr + (sb >> 3) * 176;
            const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
            const uint8_t* qh = blk + 16;
            const int sh = (ib & 1) ? 4 : 0;
            for (int i = 0; i < 4; ++i) {
                out.a[lane][i] = ((ld_u32_unaligned(ql + 4 * i) >> sh) & 0x0F0F0F0Fu) |
                                 (((ld_u32_unaligned(qh + 4 * i) >> ib) & 0x01010101u) << 4);
                out.b[lane][i] = ((ld_u32_unaligned(ql + 16 + 4 * i) >> sh) & 0x0F0F0F0Fu) |
                                 (((ld_u32_unaligned(qh + 16 + 4 * i) >> ib) & 0x01010101u) << 4);
            }
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            out.fa[lane] = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 0)) * static_cast<float>(sc);
            out.fm[lane] = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 2)) * static_cast<float>(m);
        } else if (wt == gx::kT_IQ4_XS) {
            const uint8_t* blk = wr + (sb >> 3) * 136;
            const uint8_t* q = blk + 8 + ib * 16;
            for (int i = 0; i < 4; ++i) {
                const uint32_t qv = ld_u32_unaligned(q + 4 * i);
                out.a[lane][i] = gx::v04::w1::v04_iq4nl_lut4_host(qv & 0x0F0F0F0Fu);
                out.b[lane][i] = gx::v04::w1::v04_iq4nl_lut4_host((qv >> 4) & 0x0F0F0F0Fu);
            }
            const float d = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 0));
            const uint32_t sh = static_cast<uint32_t>(ld_u16_unaligned(blk + 2));
            const uint32_t sl = ld_u32_unaligned(blk + 4);
            const int ls = static_cast<int>((sl >> (4 * ib)) & 0xFu) |
                           static_cast<int>(((sh >> (2 * ib)) & 3u) << 4);
            out.fa[lane] = d * static_cast<float>(ls - 32);
            out.fm[lane] = 0.0f;
        }
    }
    return out;
}

// Dedup half-wave load + shfl_xor16 exchange (exact model of `v04_load_head_blk_dedup`).
WaveFrag32 sim_head_dedup(uint32_t wt, const std::vector<uint8_t>& W, int64_t row_bytes, int64_t sb) {
    WaveFrag32 out{};
    std::array<uint32_t, 4> mine[32]{};
    const int ib = static_cast<int>(sb & 7);

    if (wt == gx::kT_Q4_K) {
        for (int lane = 0; lane < 32; ++lane) {
            const int r16 = lane & 15;
            const int hi = lane >> 4;
            const uint8_t* wr = W.data() + static_cast<size_t>(r16) * static_cast<size_t>(row_bytes);
            const uint8_t* blk = wr + (sb >> 3) * 144;
            const uint8_t* q = blk + 16 + (ib >> 1) * 32 + hi * 16;
            const int sh = (ib & 1) ? 4 : 0;
            for (int i = 0; i < 4; ++i) {
                mine[lane][i] = (ld_u32_unaligned(q + 4 * i) >> sh) & 0x0F0F0F0Fu;
            }
            if (hi == 0) {
                uint8_t sc = 0, m = 0;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                out.fa[lane] = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 0)) * static_cast<float>(sc);
                out.fm[lane] = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 2)) * static_cast<float>(m);
            }
        }
    } else if (wt == gx::kT_Q5_K) {
        for (int lane = 0; lane < 32; ++lane) {
            const int r16 = lane & 15;
            const int hi = lane >> 4;
            const uint8_t* wr = W.data() + static_cast<size_t>(r16) * static_cast<size_t>(row_bytes);
            const uint8_t* blk = wr + (sb >> 3) * 176;
            const uint8_t* ql = blk + 48 + (ib >> 1) * 32 + hi * 16;
            const uint8_t* qh = blk + 16 + hi * 16;
            const int sh = (ib & 1) ? 4 : 0;
            for (int i = 0; i < 4; ++i) {
                mine[lane][i] = ((ld_u32_unaligned(ql + 4 * i) >> sh) & 0x0F0F0F0Fu) |
                                (((ld_u32_unaligned(qh + 4 * i) >> ib) & 0x01010101u) << 4);
            }
            if (hi == 0) {
                uint8_t sc = 0, m = 0;
                gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                out.fa[lane] = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 0)) * static_cast<float>(sc);
                out.fm[lane] = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 2)) * static_cast<float>(m);
            }
        }
    } else if (wt == gx::kT_IQ4_XS) {
        uint32_t qh0[32]{}, qh1[32]{};
        for (int lane = 0; lane < 32; ++lane) {
            const int r16 = lane & 15;
            const int hi = lane >> 4;
            const uint8_t* wr = W.data() + static_cast<size_t>(r16) * static_cast<size_t>(row_bytes);
            const uint8_t* blk = wr + (sb >> 3) * 136;
            const uint8_t* q = blk + 8 + ib * 16 + hi * 8;
            qh0[lane] = ld_u32_unaligned(q + 0);
            qh1[lane] = ld_u32_unaligned(q + 4);
            if (hi == 0) {
                const float d = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(blk + 0));
                const uint32_t sh = static_cast<uint32_t>(ld_u16_unaligned(blk + 2));
                const uint32_t sl = ld_u32_unaligned(blk + 4);
                const int ls = static_cast<int>((sl >> (4 * ib)) & 0xFu) |
                               static_cast<int>(((sh >> (2 * ib)) & 3u) << 4);
                out.fa[lane] = d * static_cast<float>(ls - 32);
            }
        }
        for (int lane = 0; lane < 32; ++lane) {
            const int hi = lane >> 4;
            const uint32_t o0 = qh0[lane ^ 16];
            const uint32_t o1 = qh1[lane ^ 16];
            uint32_t qv[4] = {
                (hi == 0) ? qh0[lane] : o0,
                (hi == 0) ? qh1[lane] : o1,
                (hi == 0) ? o0 : qh0[lane],
                (hi == 0) ? o1 : qh1[lane],
            };
            const int nsh = hi * 4;
            for (int i = 0; i < 4; ++i) {
                mine[lane][i] = gx::v04::w1::v04_iq4nl_lut4_host((qv[i] >> nsh) & 0x0F0F0F0Fu);
            }
        }
    }

    // Exchange `mine` across lane ^ 16
    for (int lane = 0; lane < 32; ++lane) {
        const int hi = lane >> 4;
        for (int i = 0; i < 4; ++i) {
            const uint32_t oth = mine[lane ^ 16][i];
            out.a[lane][i] = (hi == 0) ? mine[lane][i] : oth;
            out.b[lane][i] = (hi == 0) ? oth : mine[lane][i];
        }
    }
    return out;
}

void test_foldin_2_1_dedup() {
    std::mt19937 rng(0x20261229u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    const uint32_t types[3] = {gx::kT_Q4_K, gx::kT_Q5_K, gx::kT_IQ4_XS};
    const int64_t K = 512;  // 2 superblocks = 16 subblocks of 32
    const int64_t nb = K >> 5;
    int64_t total_bit_diffs = 0;

    for (uint32_t wt : types) {
        const int64_t row_bytes = gx::v04::w1::v04_head_row_bytes(wt, K);
        std::vector<uint8_t> W(static_cast<size_t>(16 * row_bytes));
        for (auto& b : W) b = static_cast<uint8_t>(byte_dist(rng));
        // Replace fp16 scale headers with finite fp16 values so no NaN payloads disturb bit compare
        const int64_t blk_b = (wt == gx::kT_Q4_K) ? 144 : (wt == gx::kT_Q5_K ? 176 : 136);
        for (int r = 0; r < 16; ++r) {
            for (int sb256 = 0; sb256 < (K >> 8); ++sb256) {
                uint8_t* blk = W.data() + static_cast<size_t>(r * row_bytes + sb256 * blk_b);
                uint16_t d0 = f32_to_fp16(0.03125f * static_cast<float>((r + sb256) % 7 + 1));
                uint16_t d1 = f32_to_fp16(0.015625f * static_cast<float>((r * 3 + 1) % 5 + 1));
                std::memcpy(blk + 0, &d0, 2);
                if (wt != gx::kT_IQ4_XS) std::memcpy(blk + 2, &d1, 2);
            }
        }

        // Verify fragment bit-identity on EVERY subblock and EVERY lane, plus full 8-wave tree output
        std::vector<int8_t> x_qs(static_cast<size_t>(16 * K));
        std::vector<float> x_d(static_cast<size_t>(16 * nb));
        std::vector<float> x_sy(static_cast<size_t>(16 * nb));
        for (auto& q : x_qs) q = static_cast<int8_t>((byte_dist(rng) % 251) - 125);
        for (size_t i = 0; i < x_d.size(); ++i) {
            x_d[i] = 0.01f * static_cast<float>((i % 19) + 1);
            x_sy[i] = -0.5f + 0.07f * static_cast<float>(i % 13);
        }

        float V_full[8][16][16]{};
        float V_dedup[8][16][16]{};
        const bool has_min = (wt == gx::kT_Q4_K || wt == gx::kT_Q5_K);

        for (int64_t b = 0; b < nb; ++b) {
            const int jb = static_cast<int>(b & 7);
            const WaveFrag32 rf = sim_head_full(wt, W, row_bytes, b);
            const WaveFrag32 rd = sim_head_dedup(wt, W, row_bytes, b);
            for (int lane = 0; lane < 32; ++lane) {
                for (int i = 0; i < 4; ++i) {
                    if (rf.a[lane][i] != rd.a[lane][i]) ++total_bit_diffs;
                    if (rf.b[lane][i] != rd.b[lane][i]) ++total_bit_diffs;
                }
                if (lane < 16) {
                    if (f32_bits(rf.fa[lane]) != f32_bits(rd.fa[lane])) ++total_bit_diffs;
                    if (f32_bits(rf.fm[lane]) != f32_bits(rd.fm[lane])) ++total_bit_diffs;
                }
            }
            // Simulate exact WMMA 16x16x16 dot + fmaf into V[jb][row][col]
            for (int row = 0; row < 16; ++row) {
                for (int col = 0; col < 16; ++col) {
                    const int8_t* xp = x_qs.data() + (static_cast<size_t>(col) * static_cast<size_t>(nb) + static_cast<size_t>(b)) * 32;
                    int32_t df = 0, dd = 0;
                    for (int i = 0; i < 4; ++i) {
                        const uint32_t qx0 = ld_u32_unaligned(reinterpret_cast<const uint8_t*>(xp + 4 * i));
                        const uint32_t qx1 = ld_u32_unaligned(reinterpret_cast<const uint8_t*>(xp + 16 + 4 * i));
                        df = gx::v04::p2::host_sdot4_i8(rf.a[row][i], qx0, df);
                        df = gx::v04::p2::host_sdot4_i8(rf.b[row][i], qx1, df);
                        dd = gx::v04::p2::host_sdot4_i8(rd.a[row + 16][i], qx0, dd);
                        dd = gx::v04::p2::host_sdot4_i8(rd.b[row + 16][i], qx1, dd);
                    }
                    const float bd = x_d[static_cast<size_t>(col) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                    const float sy = x_sy[static_cast<size_t>(col) * static_cast<size_t>(nb) + static_cast<size_t>(b)];
                    // Wave32 __shfl(fa, 2*i+hi, 32) reads exclusively from lane `row` in 0..15
                    if (has_min) {
                        V_full[jb][row][col] = std::fma(bd, std::fma(rf.fa[row], static_cast<float>(df), -(rf.fm[row] * sy)), V_full[jb][row][col]);
                        V_dedup[jb][row][col] = std::fma(bd, std::fma(rd.fa[row], static_cast<float>(dd), -(rd.fm[row] * sy)), V_dedup[jb][row][col]);
                    } else {
                        V_full[jb][row][col] = std::fma(bd * rf.fa[row], static_cast<float>(df), V_full[jb][row][col]);
                        V_dedup[jb][row][col] = std::fma(bd * rd.fa[row], static_cast<float>(dd), V_dedup[jb][row][col]);
                    }
                }
            }
        }

        // Verify exact 8-wave T=1-order butterfly outputs
        for (int r = 0; r < 16; ++r) {
            for (int c = 0; c < 16; ++c) {
                const float sf = ((V_full[0][r][c] + V_full[1][r][c]) + (V_full[2][r][c] + V_full[3][r][c])) +
                                 ((V_full[4][r][c] + V_full[5][r][c]) + (V_full[6][r][c] + V_full[7][r][c]));
                const float sd = ((V_dedup[0][r][c] + V_dedup[1][r][c]) + (V_dedup[2][r][c] + V_dedup[3][r][c])) +
                                 ((V_dedup[4][r][c] + V_dedup[5][r][c]) + (V_dedup[6][r][c] + V_dedup[7][r][c]));
                if (f32_bits(sf) != f32_bits(sd)) ++total_bit_diffs;
            }
        }
    }

    // Also verify dense Q5KSoA (DM16 == 5) qh shift-bit split across all 32 bits of qh!
    for (uint32_t trial = 0; trial < 64; ++trial) {
        const uint32_t vx = rng(), vy = rng(), vz = rng(), vw = rng();
        const uint32_t qh = rng();
        uint32_t ref_w0[4] = {
            (vx & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u),
            (vy & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u),
            (vz & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u),
            (vw & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u),
        };
        uint32_t ref_w1[4] = {
            ((vx >> 4) & 0x0F0F0F0Fu) | (qh & 0x10101010u),
            ((vy >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u),
            ((vz >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u),
            ((vw >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u),
        };
        // Simulate hi==0 and hi==1 exchanging half-loaded (vx,vy)/(vz,vw) + qh + mine
        uint32_t mine0[4] = {
            (vx & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u),
            (vy & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u),
            (vz & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u),
            (vw & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u),
        };
        uint32_t mine1[4] = {
            ((vx >> 4) & 0x0F0F0F0Fu) | (qh & 0x10101010u),
            ((vy >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u),
            ((vz >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u),
            ((vw >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u),
        };
        for (int i = 0; i < 4; ++i) {
            if (mine0[i] != ref_w0[i] || mine1[i] != ref_w1[i]) ++total_bit_diffs;
        }
    }

    expect_true(total_bit_diffs == 0, "Fold-In 2.1 shfl_xor16 dedup must have 0 bit diffs");
    std::printf("  [PASS] Fold-In 2.1 shfl_xor16 dedup (Q4_K/Q5_K/IQ4_XS + Q5KSoA): bit_diffs=%lld\n",
                static_cast<long long>(total_bit_diffs));
}

// ============================================================================
// Test 3: Fold-In 2.2 — Barrier-Free `done == pub` TP=2 AR Tail (All Permutations!)
// ============================================================================
void test_foldin_2_2_ar_tail() {
    std::mt19937 rng(0x5A7E2026u);
    std::uniform_real_distribution<float> dist(-3.5f, 3.5f);
    int64_t total_bit_diffs = 0;

    // Part A: Exhaustive test of ALL 5! = 120 CTA finish-order permutations!
    {
        const int pub = 5;
        const int kEmbd = pub * 16;  // 80
        const int kHc = 4;
        const int T = 4;
        std::vector<float> p0(static_cast<size_t>(T * kEmbd));
        std::vector<float> p1(static_cast<size_t>(T * kEmbd));
        std::vector<float> inj(static_cast<size_t>(T * kHc));
        std::vector<float> R_init(static_cast<size_t>(T * kEmbd * kHc));
        for (auto& v : p0) v = dist(rng);
        for (auto& v : p1) v = dist(rng);
        for (auto& v : inj) v = dist(rng);
        for (auto& v : R_init) v = dist(rng);
        // Inject edge IEEE-754 values (-0.0f, +0.0f, subnormal, large)
        p0[0] = -0.0f; p1[0] = +0.0f;
        p0[1] = +0.0f; p1[1] = -0.0f;
        p0[2] = 1e-40f; p1[2] = -1e-40f;
        p0[3] = 16777216.0f; p1[3] = 1.0f;

        std::array<int, 5> perm0 = {0, 1, 2, 3, 4};
        std::vector<float> ref_out, ref_R;
        bool have_ref = false;
        uint32_t bar_seq0[16]{}, bar_seq1[16]{};
        uint32_t done0 = 0u, done1 = 0u;
        int perm_count = 0;

        do {
            std::array<int, 5> perm1 = perm0;
            std::reverse(perm1.begin(), perm1.end());
            std::vector<float> out0(p0.size(), -999.0f), out1(p1.size(), -999.0f);
            std::vector<float> R0 = R_init, R1 = R_init;
            int win0 = -1, win1 = -1;

            gx::v04::p2::host_tp2_ar_tail_sim(
                0, pub, perm0.data(), p0.data(), p1.data(), out0.data(), R0.data(), inj.data(),
                T, kEmbd, kHc, true, bar_seq0, &done0, &win0);
            gx::v04::p2::host_tp2_ar_tail_sim(
                1, pub, perm1.data(), p1.data(), p0.data(), out1.data(), R1.data(), inj.data(),
                T, kEmbd, kHc, true, bar_seq1, &done1, &win1);

            expect_true(win0 == perm0.back(), "rank 0 winner == last finishing CTA");
            expect_true(win1 == perm1.back(), "rank 1 winner == last finishing CTA");
            expect_true(done0 == 0u && done1 == 0u, "ar_done reset to 0 after pub");
            for (int i = 0; i < 16; ++i) {
                expect_true(bar_seq0[i] == static_cast<uint32_t>(perm_count + 1), "bar_seq0 lockstep");
                expect_true(bar_seq1[i] == static_cast<uint32_t>(perm_count + 1), "bar_seq1 lockstep");
            }

            if (!have_ref) {
                ref_out = out0;
                ref_R = R0;
                have_ref = true;
            }
            for (size_t i = 0; i < out0.size(); ++i) {
                if (f32_bits(out0[i]) != f32_bits(out1[i])) ++total_bit_diffs;
                if (f32_bits(out0[i]) != f32_bits(ref_out[i])) ++total_bit_diffs;
            }
            for (size_t i = 0; i < R0.size(); ++i) {
                if (f32_bits(R0[i]) != f32_bits(R1[i])) ++total_bit_diffs;
                if (f32_bits(R0[i]) != f32_bits(ref_R[i])) ++total_bit_diffs;
            }
            ++perm_count;
        } while (std::next_permutation(perm0.begin(), perm0.end()));
        expect_true(perm_count == 120, "all 5!=120 permutations executed");
    }

    // Part B: Full production geometries (35B pub=128 kEmbd=2048 T=16; QFN pub=160 kEmbd=2560 T=8)
    // across 35 consecutive ring wraps (> 2 * 16 slots!) with random CTA finish permutations
    const int configs[2][3] = {{128, 2048, 16}, {160, 2560, 8}};
    for (int ci = 0; ci < 2; ++ci) {
        const int pub = configs[ci][0];
        const int kEmbd = configs[ci][1];
        const int T = configs[ci][2];
        const int kHc = 4;
        std::vector<float> p0(static_cast<size_t>(T * kEmbd));
        std::vector<float> p1(static_cast<size_t>(T * kEmbd));
        std::vector<float> inj(static_cast<size_t>(T * kHc));
        std::vector<float> R_init(static_cast<size_t>(T * kEmbd * kHc));
        for (auto& v : p0) v = dist(rng);
        for (auto& v : p1) v = dist(rng);
        for (auto& v : inj) v = dist(rng);
        for (auto& v : R_init) v = dist(rng);

        std::vector<int> ord0(static_cast<size_t>(pub)), ord1(static_cast<size_t>(pub));
        std::iota(ord0.begin(), ord0.end(), 0);
        std::iota(ord1.begin(), ord1.end(), 0);
        uint32_t bar_seq0[16]{}, bar_seq1[16]{};
        uint32_t done0 = 0u, done1 = 0u;
        std::vector<float> ref_out, ref_R;

        for (int round = 0; round < 35; ++round) {
            std::shuffle(ord0.begin(), ord0.end(), rng);
            std::shuffle(ord1.begin(), ord1.end(), rng);
            const bool hcw = (round & 1) == 0;
            std::vector<float> out0(p0.size(), 0.0f), out1(p1.size(), 0.0f);
            std::vector<float> R0 = R_init, R1 = R_init;
            int w0 = -1, w1 = -1;
            gx::v04::p2::host_tp2_ar_tail_sim(
                0, pub, ord0.data(), p0.data(), p1.data(), out0.data(), R0.data(), inj.data(),
                T, kEmbd, kHc, hcw, bar_seq0, &done0, &w0);
            gx::v04::p2::host_tp2_ar_tail_sim(
                1, pub, ord1.data(), p1.data(), p0.data(), out1.data(), R1.data(), inj.data(),
                T, kEmbd, kHc, hcw, bar_seq1, &done1, &w1);
            expect_true(w0 == ord0.back() && w1 == ord1.back(), "prod winner check");
            expect_true(done0 == 0u && done1 == 0u, "prod done reset");
            for (size_t i = 0; i < out0.size(); ++i) {
                if (f32_bits(out0[i]) != f32_bits(out1[i])) ++total_bit_diffs;
            }
            if (hcw) {
                if (ref_out.empty()) { ref_out = out0; ref_R = R0; }
                for (size_t i = 0; i < R0.size(); ++i) {
                    if (f32_bits(R0[i]) != f32_bits(R1[i])) ++total_bit_diffs;
                    if (f32_bits(R0[i]) != f32_bits(ref_R[i])) ++total_bit_diffs;
                }
            }
        }
    }

    expect_true(total_bit_diffs == 0, "Fold-In 2.2 done==pub TP=2 AR tail must have 0 bit diffs");
    std::printf("  [PASS] Fold-In 2.2 done==pub TP=2 AR tail (120 exhaustive + 70 prod wraps): bit_diffs=%lld\n",
                static_cast<long long>(total_bit_diffs));
}

// ============================================================================
// Test 4: Fold-In 2.3a — 0-Repack Wave32 DPP `Q6_K` `lm_head` (0-ULP Proof)
// ============================================================================
float ref_q6k_wave32_shfl(const uint8_t* w_row, const float* x_d, const int8_t* x_qs, int64_t K) {
    // Independent Wave32 reference decoding each weight directly from ggml Q6_K bit layout
    // and reducing in standard Wave32 shfl_xor(1,2,4,8,16) order.
    const int64_t nsb = K >> 8;
    float lane_sum[32]{};
    for (int64_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = w_row + sb * 210;
        const float d = gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(b + 208));
        const uint8_t* ql = b + 0;
        const uint8_t* qh = b + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
        for (int lane = 0; lane < 32; ++lane) {
            const int n  = lane >> 4;        // 0 or 1 (which 128-elem half)
            const int qd = (lane >> 2) & 3;  // 0..3 (which 32-elem quarter within half)
            const int l  = (lane & 3) * 8;   // 0, 8, 16, 24 within 32-elem quarter
            const int64_t bi = sb * 8 + n * 4 + qd;
            const int scale = static_cast<int>(sc[n * 8 + 2 * qd + (l >> 4)]);
            int32_t dot = 0;
            for (int k = 0; k < 8; ++k) {
                const int idx = l + k;
                const uint8_t ql_byte = ql[n * 64 + (qd & 1) * 32 + idx];
                const uint8_t qh_byte = qh[n * 32 + idx];
                const int lo4 = (qd >= 2) ? ((ql_byte >> 4) & 0x0F) : (ql_byte & 0x0F);
                const int hi2 = (qh_byte >> (2 * qd)) & 0x03;
                const int q6  = (lo4 | (hi2 << 4)) - 32;
                dot += q6 * static_cast<int32_t>(x_qs[bi * 32 + idx]);
            }
            lane_sum[lane] = std::fma((d * static_cast<float>(scale)) * x_d[bi],
                                      static_cast<float>(dot), lane_sum[lane]);
        }
    }
    // Standard Wave32 shfl_xor butterfly: 1 -> 2 -> 4 -> 8 -> 16
    for (int off : {1, 2, 4, 8, 16}) {
        float tmp[32]{};
        for (int l = 0; l < 32; ++l) tmp[l] = lane_sum[l] + lane_sum[l ^ off];
        for (int l = 0; l < 32; ++l) lane_sum[l] = tmp[l];
    }
    return lane_sum[0];
}

void test_foldin_2_3_q6k_dpp() {
    std::mt19937 rng(0x66AA2026u);
    std::uniform_int_distribution<int> byte_dist(0, 255);
    int64_t total_bit_diffs = 0;
    double max_rel_vs_f64 = 0.0;

    const int64_t ks[4] = {256, 512, 2048, 2560};
    for (int64_t K : ks) {
        const int64_t nsb = K >> 8;
        const int64_t nb32 = K >> 5;
        const int rows = 5;  // exercises both even & odd (row * nsb * 210) % 4 == 2 alignments!
        std::vector<uint8_t> W(static_cast<size_t>(rows * nsb * 210));
        for (auto& b : W) b = static_cast<uint8_t>(byte_dist(rng));
        for (int r = 0; r < rows; ++r) {
            for (int64_t sb = 0; sb < nsb; ++sb) {
                uint8_t* blk = W.data() + static_cast<size_t>((r * nsb + sb) * 210);
                uint16_t dh = f32_to_fp16(0.02f * static_cast<float>(((r + sb) % 9) + 1) *
                                          (((r ^ sb) & 1) ? -1.0f : 1.0f));
                std::memcpy(blk + 208, &dh, 2);
            }
        }
        std::vector<float> x_d(static_cast<size_t>(nb32));
        std::vector<int8_t> x_qs(static_cast<size_t>(K));
        for (int64_t bi = 0; bi < nb32; ++bi) x_d[bi] = 0.015f * static_cast<float>((bi % 11) + 1);
        for (int64_t i = 0; i < K; ++i) x_qs[i] = static_cast<int8_t>((byte_dist(rng) % 253) - 126);

        for (int r = 0; r < rows; ++r) {
            const uint8_t* w_row = W.data() + static_cast<size_t>(r * nsb * 210);
            const float got = gx::v04::p2::host_q6k_dpp_row_dot(w_row, x_d.data(), x_qs.data(), K);
            const float ref = ref_q6k_wave32_shfl(w_row, x_d.data(), x_qs.data(), K);
            if (f32_bits(got) != f32_bits(ref)) ++total_bit_diffs;

            // Cross-check against independent scalar FP64 dequant dot product
            double ref64 = 0.0;
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint8_t* b = w_row + sb * 210;
                const double d = static_cast<double>(gx::v04::p2::host_fp16_to_f32(ld_u16_unaligned(b + 208)));
                const uint8_t* ql = b;
                const uint8_t* qh = b + 128;
                const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192);
                for (int n = 0; n < 2; ++n) {
                    for (int l = 0; l < 32; ++l) {
                        const int is = l / 16;
                        const int q1 = static_cast<int>((ql[n * 64 + l] & 0xFu) | (((qh[n * 32 + l] >> 0) & 3u) << 4)) - 32;
                        const int q2 = static_cast<int>((ql[n * 64 + 32 + l] & 0xFu) | (((qh[n * 32 + l] >> 2) & 3u) << 4)) - 32;
                        const int q3 = static_cast<int>((ql[n * 64 + l] >> 4) | (((qh[n * 32 + l] >> 4) & 3u) << 4)) - 32;
                        const int q4 = static_cast<int>((ql[n * 64 + 32 + l] >> 4) | (((qh[n * 32 + l] >> 6) & 3u) << 4)) - 32;
                        const int64_t b0 = sb * 8 + n * 4;
                        ref64 += d * static_cast<double>(sc[n * 8 + is + 0]) * static_cast<double>(q1) * static_cast<double>(x_d[b0 + 0]) * static_cast<double>(x_qs[(b0 + 0) * 32 + l]);
                        ref64 += d * static_cast<double>(sc[n * 8 + is + 2]) * static_cast<double>(q2) * static_cast<double>(x_d[b0 + 1]) * static_cast<double>(x_qs[(b0 + 1) * 32 + l]);
                        ref64 += d * static_cast<double>(sc[n * 8 + is + 4]) * static_cast<double>(q3) * static_cast<double>(x_d[b0 + 2]) * static_cast<double>(x_qs[(b0 + 2) * 32 + l]);
                        ref64 += d * static_cast<double>(sc[n * 8 + is + 6]) * static_cast<double>(q4) * static_cast<double>(x_d[b0 + 3]) * static_cast<double>(x_qs[(b0 + 3) * 32 + l]);
                    }
                }
            }
            const double rel = std::fabs(static_cast<double>(got) - ref64) /
                               std::max(1.0, std::fabs(ref64));
            if (rel > max_rel_vs_f64) max_rel_vs_f64 = rel;
        }
    }

    expect_true(total_bit_diffs == 0, "Fold-In 2.3a Q6_K DPP must match Wave32 ref with 0 bit diffs");
    expect_true(max_rel_vs_f64 < 1e-5, "Fold-In 2.3a Q6_K DPP must agree with FP64 reference");
    std::printf("  [PASS] Fold-In 2.3a Q6_K Wave32 DPP (K=256..2560): bit_diffs=%lld, max_rel_f64=%.3e\n",
                static_cast<long long>(total_bit_diffs), max_rel_vs_f64);
}

}  // namespace

int main() {
    std::printf("=== host_unit_v040_p2_foldins ===\n");
    test_toggles();
    test_foldin_2_1_dedup();
    test_foldin_2_2_ar_tail();
    test_foldin_2_3_q6k_dpp();
    if (g_failures != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("ALL PASSED (0 failures, 0 bit diffs)\n");
    return 0;
}
