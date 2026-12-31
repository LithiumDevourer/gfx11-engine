// tests/host_unit_v040_w2_dense_qsa.cpp — Pure C++20 Offline Host Unit Oracle for
// gfx11-engine v0.4.0 Stage W2 (Skinny-N WMMA Dense/Shared/GDN/HC & Head-Folded QSA).
//
// Compile & run (zero HIP runtime, zero warnings):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src
//       tests/host_unit_v040_w2_dense_qsa.cpp -o /tmp/host_unit_v040_w2 &&
//       /tmp/host_unit_v040_w2 && rm -f /tmp/host_unit_v040_w2

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/decode_v04_wmma_dense_qsa.hip"

namespace {

static int g_fails = 0;

static void check(bool cond, const char* msg) {
    if (!cond) {
        std::printf("FAIL: %s\n", msg);
        ++g_fails;
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed) {}
    uint32_t next_u32() {
        s = s * 6364136223846793005ull + 1442695040888963407ull;
        return (uint32_t)(s >> 32);
    }
    float next_f32(float lo = -1.5f, float hi = 1.5f) {
        const float u = (float)(next_u32() & 0x00FFFFFFu) / (float)0x01000000u;
        return lo + (hi - lo) * u;
    }
    int next_int(int lo, int hi) {
        return lo + (int)(next_u32() % (uint32_t)(hi - lo + 1));
    }
};

static inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline float bits_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// IEEE-754 float32 -> float16 RNE (exact match to hardware __float2half_rn)
static inline uint16_t f32_to_f16(float f) {
    const uint32_t x = f32_bits(f);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const uint32_t absx = x & 0x7FFFFFFFu;
    if (absx >= 0x7F800000u) {
        return (uint16_t)(sign | 0x7C00u | ((absx & 0x007FFFFFu) ? 0x0200u : 0u));
    }
    if (absx >= 0x47800000u) return (uint16_t)(sign | 0x7C00u);  // inf/overflow
    if (absx < 0x38800000u) {
        // Subnormal or zero
        if (absx < 0x33000000u) return (uint16_t)sign;
        const int shift = 113 - (int)(absx >> 23);
        const uint32_t mant = (absx & 0x007FFFFFu) | 0x00800000u;
        const uint32_t half_bit = 1u << (shift + 12);
        const uint32_t rem_mask = (1u << (shift + 13)) - 1u;
        uint32_t q = mant >> (shift + 13);
        const uint32_t rem = mant & rem_mask;
        if (rem > half_bit || (rem == half_bit && (q & 1u))) ++q;
        return (uint16_t)(sign | q);
    }
    const uint32_t exp = ((absx >> 23) - 112u) << 10;
    uint32_t man = (absx >> 13) & 0x03FFu;
    const uint32_t rem = absx & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (man & 1u))) {
        ++man;
        if (man == 0x0400u) {
            man = 0u;
            const uint32_t e2 = exp + 0x0400u;
            if (e2 >= 0x7C00u) return (uint16_t)(sign | 0x7C00u);
            return (uint16_t)(sign | e2);
        }
    }
    return (uint16_t)(sign | exp | man);
}

static inline float f16_round(float f) {
    return gx::f16_to_f32(f32_to_f16(f));
}

static inline float clamp_f16(float f) {
    return f16_round(std::fmax(-65000.0f, std::fmin(65000.0f, f)));
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_bits(f);
    const uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return (uint16_t)(u >> 16);
}

static inline float sigm_h(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float silu_h(float x) { return x * sigm_h(x); }

// Host exact v_perm_b32 simulation (dst byte i picks byte sel[i] from {src1[0..3], src0[0..3]}).
static inline uint32_t host_v_perm_b32(uint32_t src0_hi, uint32_t src1_lo, uint32_t sel) {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) bytes[i]     = (uint8_t)((src1_lo >> (8 * i)) & 0xFFu);
    for (int i = 0; i < 4; ++i) bytes[4 + i] = (uint8_t)((src0_hi >> (8 * i)) & 0xFFu);
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint32_t s = (sel >> (8 * i)) & 0xFFu;
        uint8_t b = 0u;
        if (s < 8u) b = bytes[s];
        else if (s == 12u) b = 0x00u;
        else if (s >= 13u) b = 0xFFu;
        out |= ((uint32_t)b << (8 * i));
    }
    return out;
}

static inline uint32_t host_iq4nl_lut4(uint32_t nibs4) {
    const uint32_t sel = nibs4 & 0x07070707u;
    const uint32_t lo = host_v_perm_b32(gx::v04::w2::kIq4LutLo1, gx::v04::w2::kIq4LutLo0, sel);
    const uint32_t hi = host_v_perm_b32(gx::v04::w2::kIq4LutHi1, gx::v04::w2::kIq4LutHi0, sel);
    const uint32_t m  = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

static inline float host_tree8(const float v[8]) {
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}

// Host exact BlockQ8_1 matching gxi::BlockQ8_1 / ibq_make_warp
struct HostBlockQ8_1 {
    float d;
    float sy0;
    float sy1;
    float pad_;
    int8_t qs[32];
};

static HostBlockQ8_1 make_bq8_1(const float* x32) {
    HostBlockQ8_1 o{};
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x32[i]));
    const float d = amax / 127.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) {
        int q = (int)std::rint(x32[i] * inv);
        if (q < -127) q = -127;
        if (q > 127) q = 127;
        o.qs[i] = (int8_t)q;
        if (i < 16) s0 += q;
        else        s1 += q;
    }
    o.d   = d;
    o.sy0 = (float)s0;
    o.sy1 = (float)s1;
    o.pad_ = 0.0f;
    return o;
}

static inline size_t align256(size_t n) { return (n + 255u) & ~(size_t)255u; }

// Host exact NVFP4 UE4M3 + E2M1 helpers matching src/kernels/kv_nvfp4.hip
static inline float host_ue4m3_to_f32(uint8_t b) {
    const uint32_t u = (uint32_t)b & 0x7Fu;
    const uint32_t exp = u >> 3;
    const uint32_t man = u & 7u;
    if (exp == 0u) return (float)man * (1.0f / 512.0f);
    return bits_f32(((exp + 120u) << 23) | (man << 20));
}

static inline uint8_t host_f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    if (v < (1.0f / 64.0f)) {
        const int q = (int)std::rint(v * 512.0f);
        if (q <= 0) return 0u;
        if (q >= 8) return 0x08u;
        return (uint8_t)q;
    }
    const uint32_t bits = f32_bits(v);
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 7;
    const uint32_t frac = bits & 0x7FFFFFu;
    uint32_t man = frac >> 20;
    const uint32_t rem = frac & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1u))) {
        ++man;
        if (man == 8u) { man = 0u; ++exp; }
    }
    if (exp <= 0) return 0x08u;
    if (exp > 15 || (exp == 15 && man >= 7u)) return 0x7Eu;
    return (uint8_t)((exp << 3) | man);
}

static inline uint8_t host_f32_to_e2m1(float x) {
    const uint8_t sgn = (x < 0.0f) ? 8u : 0u;
    const float a = std::fabs(x);
    uint8_t m = 7u;
    if      (a < 0.25f) m = 0u;
    else if (a < 0.75f) m = 1u;
    else if (a < 1.25f) m = 2u;
    else if (a < 1.75f) m = 3u;
    else if (a < 2.50f) m = 4u;
    else if (a < 3.50f) m = 5u;
    else if (a < 5.00f) m = 6u;
    return (uint8_t)(sgn | m);
}

static inline float host_e2m1_to_f32(uint8_t nib) {
    static constexpr float kTab[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float mag = kTab[nib & 7u];
    return (nib & 8u) ? -mag : mag;
}

// ============================================================================
// Exact Host Model of Wave32 `16x16x16` WMMA (iu8 and f16)
// ============================================================================
static inline void sim_wmma_iu8_16x16x16(const int8_t A[16][16], const int8_t B[16][16],
                                         int32_t C[16][16]) {
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            int32_t acc = C[m][n];
            for (int k = 0; k < 16; ++k) acc += (int32_t)A[m][k] * (int32_t)B[n][k];
            C[m][n] = acc;
        }
    }
}

// Deterministic canonical FP16->FP32 16-term dot matching identical-order hardware WMMA
static inline void sim_wmma_f16_16x16x16(const float A[16][16], const float B[16][16],
                                         float C[16][16]) {
    for (int m = 0; m < 16; ++m) {
        for (int n = 0; n < 16; ++n) {
            float acc = C[m][n];
            for (int k = 0; k < 16; ++k) acc = std::fma(A[m][k], B[n][k], acc);
            C[m][n] = acc;
        }
    }
}

// ============================================================================
// Test 1: Toggle Precedence, Spec Constants, and Bit-Exact LUT Verification
// ============================================================================
static void test_toggles_and_luts() {
    using namespace gx::v04::w2;
    // Default (all unset) -> OFF
    check(!v04_w2_enabled_from_env(nullptr, nullptr), "default w2 OFF");
    check(!v04_hc_iu8_enabled_from_env(nullptr, nullptr), "default hc_iu8 OFF");
    check(!v04_qsa_pair_enabled_from_env(nullptr, nullptr), "default qsa_pair OFF");
    check(!v04_w2_enabled_from_env("", ""), "empty w2 OFF");

    // Master=0 overrides EVERYTHING
    check(!v04_w2_enabled_from_env("0", "1"), "master=0 overrides w2=1");
    check(!v04_hc_iu8_enabled_from_env("0", "1"), "master=0 overrides hc_iu8=1");
    check(!v04_qsa_pair_enabled_from_env("0", "1"), "master=0 overrides qsa_pair=1");

    // Stage override when master unset or master=1
    check(v04_w2_enabled_from_env(nullptr, "1"), "w2=1 enables w2 when master unset");
    check(!v04_w2_enabled_from_env("1", "0"), "w2=0 disables w2 even when master=1");
    check(v04_w2_enabled_from_env("1", nullptr), "master=1 enables w2 when w2 unset");
    check(!v04_w2_enabled_from_env("2", nullptr), "master=2 requires ==1");
    check(v04_hc_iu8_enabled_from_env("1", "1"), "hc_iu8=1 enabled when master=1");
    check(v04_hc_iu8_enabled_from_env(nullptr, "1"), "hc_iu8=1 enabled when master unset");
    check(!v04_hc_iu8_enabled_from_env("1", "0"), "hc_iu8=0 disabled");
    check(v04_qsa_pair_enabled_from_env("1", "1"), "qsa_pair=1 enabled when master=1");
    check(!v04_qsa_pair_enabled_from_env("1", "0"), "qsa_pair=0 disabled");

    // Verify all 16 IQ4_NL LUT entries via exact v_perm_b32 simulation (GUARDRAILS §3.6)
    for (uint32_t i0 = 0; i0 < 16; ++i0) {
        const uint32_t i1 = (i0 + 3) & 15u;
        const uint32_t i2 = (i0 + 7) & 15u;
        const uint32_t i3 = (i0 + 11) & 15u;
        const uint32_t nibs4 = i0 | (i1 << 8) | (i2 << 16) | (i3 << 24);
        const uint32_t got = host_iq4nl_lut4(nibs4);
        const int8_t g0 = (int8_t)(got & 0xFFu);
        const int8_t g1 = (int8_t)((got >> 8) & 0xFFu);
        const int8_t g2 = (int8_t)((got >> 16) & 0xFFu);
        const int8_t g3 = (int8_t)((got >> 24) & 0xFFu);
        check(g0 == gx::iq4nl_value((int)i0), "iq4nl lut4 byte 0");
        check(g1 == gx::iq4nl_value((int)i1), "iq4nl lut4 byte 1");
        check(g2 == gx::iq4nl_value((int)i2), "iq4nl lut4 byte 2");
        check(g3 == gx::iq4nl_value((int)i3), "iq4nl lut4 byte 3");
    }

    // Verify all 4 Q2SoA FP16 v_perm_b32 entries
    static constexpr float kQ2Expected[4] = {-1.0f, 0.0f, 1.0f, 2.0f};
    for (uint32_t q0 = 0; q0 < 4; ++q0) {
        for (uint32_t q1 = 0; q1 < 4; ++q1) {
            const uint32_t sel = 0x00040004u | (q0 << 8) | (q1 << 24);
            const uint32_t u = host_v_perm_b32(0u, kQ2F16HiBytes, sel);
            const float f0 = gx::f16_to_f32((uint16_t)(u & 0xFFFFu));
            const float f1 = gx::f16_to_f32((uint16_t)(u >> 16));
            check(f32_bits(f0) == f32_bits(kQ2Expected[q0]), "q2 f16 lut lo");
            check(f32_bits(f1) == f32_bits(kQ2Expected[q1]), "q2 f16 lut hi");
        }
    }

    // Verify exact int8 -> f16 `v_perm_b32(0x64, q^0x80) - 1152.0h` across all 256 signed values
    for (int v = -128; v <= 127; ++v) {
        const uint32_t q = ((uint32_t)(uint8_t)(int8_t)v) ^ 0x80u;
        const uint32_t u = host_v_perm_b32(0x00000064u, q, 0x04010400u);
        const float got = gx::f16_to_f32((uint16_t)(u & 0xFFFFu)) - 1152.0f;
        check(got == (float)v, "i8 -> f16 exact unpack [-128..127]");
    }
    std::printf("[PASS] Test 1: Toggles, IQ4_NL v_perm_b32 LUT (16/16), Q2SoA FP16 LUT (4x4), INT8->FP16 (256/256)\n");
}

// ============================================================================
// Synthetic Dense I8Mat Builder (All dm16 Formats!) + Exact Host Simulator
// ============================================================================
struct SynthI8Mat {
    int dm16 = 0;
    int64_t M = 0, K = 0;
    std::vector<uint8_t> q;
    std::vector<uint8_t> dm;
    std::vector<double> w_fp64;  // exact dequantized [M][K] ground truth!
};

static SynthI8Mat build_synth_mat(int dm16, int64_t M, int64_t K, Rng& rng) {
    SynthI8Mat mat;
    mat.dm16 = dm16;
    mat.M = M;
    mat.K = K;
    mat.w_fp64.assign((size_t)(M * K), 0.0);
    const int64_t nb  = K >> 5;
    const int64_t nsb = K >> 8;

    if (dm16 == 10) {
        mat.q.resize((size_t)(M * K));
        mat.dm.resize((size_t)(M * nb) * 2u);
        auto* Wq = reinterpret_cast<int8_t*>(mat.q.data());
        auto* Wd = reinterpret_cast<uint16_t*>(mat.dm.data());
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                const uint16_t dh = f32_to_f16(rng.next_f32(0.002f, 0.04f));
                Wd[r * nb + b] = dh;
                const double d = (double)gx::f16_to_f32(dh);
                for (int j = 0; j < 32; ++j) {
                    const int8_t c = (int8_t)rng.next_int(-127, 127);
                    Wq[r * K + b * 32 + j] = c;
                    mat.w_fp64[(size_t)(r * K + b * 32 + j)] = d * (double)c;
                }
            }
        }
    } else if (dm16 == 0) {
        mat.q.resize((size_t)(M * K));
        mat.dm.resize((size_t)(M * nb) * 8u);
        auto* Wq = reinterpret_cast<int8_t*>(mat.q.data());
        auto* Wd = reinterpret_cast<float*>(mat.dm.data());
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                const float d = rng.next_f32(0.005f, 0.05f);
                const float m = rng.next_f32(-0.2f, 0.2f);
                Wd[(r * nb + b) * 2 + 0] = d;
                Wd[(r * nb + b) * 2 + 1] = m;
                for (int j = 0; j < 32; ++j) {
                    const int8_t c = (int8_t)rng.next_int(-64, 64);
                    Wq[r * K + b * 32 + j] = c;
                    mat.w_fp64[(size_t)(r * K + b * 32 + j)] = (double)d * (double)c - (double)m;
                }
            }
        }
    } else if (dm16 == 1) {
        const int64_t ng = K >> 4;
        mat.q.resize((size_t)(M * K));
        mat.dm.resize((size_t)(M * ng) * 8u);
        auto* Wq = reinterpret_cast<int8_t*>(mat.q.data());
        auto* Wd = reinterpret_cast<float*>(mat.dm.data());
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t g = 0; g < ng; ++g) {
                const float d = rng.next_f32(0.005f, 0.05f);
                const float m = rng.next_f32(-0.15f, 0.15f);
                Wd[(r * ng + g) * 2 + 0] = d;
                Wd[(r * ng + g) * 2 + 1] = m;
                for (int j = 0; j < 16; ++j) {
                    const int8_t c = (int8_t)rng.next_int(-32, 31);
                    Wq[r * K + g * 16 + j] = c;
                    mat.w_fp64[(size_t)(r * K + g * 16 + j)] = (double)d * (double)c - (double)m;
                }
            }
        }
    } else if (dm16 == 2) {
        mat.q.resize((size_t)(M * (K >> 1)));
        mat.dm.resize((size_t)(M * nb) * 8u);
        auto* Wd = reinterpret_cast<float*>(mat.dm.data());
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t b = 0; b < nb; ++b) {
                const float d = rng.next_f32(0.01f, 0.08f);
                const float m = rng.next_f32(0.0f, 0.5f);
                Wd[(r * nb + b) * 2 + 0] = d;
                Wd[(r * nb + b) * 2 + 1] = m;
                uint8_t* pb = mat.q.data() + (size_t)r * (size_t)(K >> 1) + (size_t)b * 16u;
                for (int j = 0; j < 16; ++j) {
                    const int lo = rng.next_int(0, 15);
                    const int hi = rng.next_int(0, 15);
                    pb[j] = (uint8_t)(lo | (hi << 4));
                    mat.w_fp64[(size_t)(r * K + b * 32 + j)]      = (double)d * (double)lo - (double)m;
                    mat.w_fp64[(size_t)(r * K + b * 32 + 16 + j)] = (double)d * (double)hi - (double)m;
                }
            }
        }
    } else if (dm16 == 4) {
        const size_t sc_b = align256((size_t)(M * nb));
        mat.q.resize((size_t)(M * (K >> 1)));
        mat.dm.assign(sc_b + (size_t)(M * nsb) * 2u, 0);
        auto* sc_p = reinterpret_cast<int8_t*>(mat.dm.data());
        auto* d_p  = reinterpret_cast<uint16_t*>(mat.dm.data() + sc_b);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint16_t dh = f32_to_f16(rng.next_f32(0.0005f, 0.004f));
                d_p[r * nsb + sb] = dh;
                const float d = gx::f16_to_f32(dh);
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t b = sb * 8 + ib;
                    const int8_t sc = (int8_t)rng.next_int(-32, 31);
                    sc_p[r * nb + b] = sc;
                    const double dl = (double)(d * (float)sc);
                    uint8_t* pb = mat.q.data() + (size_t)r * (size_t)(K >> 1) + (size_t)b * 16u;
                    for (int j = 0; j < 16; ++j) {
                        const int lo = rng.next_int(0, 15);
                        const int hi = rng.next_int(0, 15);
                        pb[j] = (uint8_t)(lo | (hi << 4));
                        mat.w_fp64[(size_t)(r * K + b * 32 + j)]      = dl * (double)gx::iq4nl_value(lo);
                        mat.w_fp64[(size_t)(r * K + b * 32 + 16 + j)] = dl * (double)gx::iq4nl_value(hi);
                    }
                }
            }
        }
    } else if (dm16 == 5) {
        const size_t qh_b  = align256(4u * (size_t)(M * nb));
        const size_t scm_b = align256(2u * (size_t)(M * nb));
        mat.q.resize((size_t)(M * (K >> 1)));
        mat.dm.assign(qh_b + scm_b + 4u * (size_t)(M * nsb), 0);
        auto* qh_p  = reinterpret_cast<uint32_t*>(mat.dm.data());
        auto* scm_p = reinterpret_cast<uint16_t*>(mat.dm.data() + qh_b);
        auto* dd_p  = reinterpret_cast<uint32_t*>(mat.dm.data() + qh_b + scm_b);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint16_t dh = f32_to_f16(rng.next_f32(0.001f, 0.01f));
                const uint16_t mh = f32_to_f16(rng.next_f32(0.001f, 0.01f));
                dd_p[r * nsb + sb] = (uint32_t)dh | ((uint32_t)mh << 16);
                const float d  = gx::f16_to_f32(dh);
                const float dm = gx::f16_to_f32(mh);
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t b = sb * 8 + ib;
                    const uint8_t sc = (uint8_t)rng.next_int(1, 63);
                    const uint8_t m  = (uint8_t)rng.next_int(0, 63);
                    scm_p[r * nb + b] = (uint16_t)sc | ((uint16_t)m << 8);
                    const double d1 = (double)(d * (float)sc);
                    const double m1 = (double)(dm * (float)m);
                    uint8_t* pb = mat.q.data() + (size_t)r * (size_t)(K >> 1) + (size_t)b * 16u;
                    uint32_t qh = 0u;
                    for (int l = 0; l < 32; ++l) {
                        const int q5 = rng.next_int(0, 31);
                        const int q4 = q5 & 15;
                        if (l < 16) pb[l] = (uint8_t)q4;
                        else        pb[l - 16] = (uint8_t)(pb[l - 16] | (q4 << 4));
                        if (q5 & 16) qh |= (1u << ((l & 3) * 8 + (l >> 2)));
                        mat.w_fp64[(size_t)(r * K + b * 32 + l)] = d1 * (double)q5 - m1;
                    }
                    qh_p[r * nb + b] = qh;
                }
            }
        }
    } else if (dm16 == 6) {
        const size_t qh_b = align256(8u * (size_t)(M * nb));
        const size_t sc_b = align256(2u * (size_t)(M * nb));
        mat.q.resize((size_t)(M * (K >> 1)));
        mat.dm.assign(qh_b + sc_b + 2u * (size_t)(M * nsb), 0);
        auto* qh_p = reinterpret_cast<uint32_t*>(mat.dm.data());  // 2 u32 per block
        auto* sc_p = reinterpret_cast<uint16_t*>(mat.dm.data() + qh_b);
        auto* d_p  = reinterpret_cast<uint16_t*>(mat.dm.data() + qh_b + sc_b);
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint16_t dh = f32_to_f16(rng.next_f32(0.0005f, 0.005f));
                d_p[r * nsb + sb] = dh;
                const float d = gx::f16_to_f32(dh);
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t b = sb * 8 + ib;
                    const int8_t s0 = (int8_t)rng.next_int(-64, 63);
                    const int8_t s1 = (int8_t)rng.next_int(-64, 63);
                    sc_p[r * nb + b] = (uint16_t)(uint8_t)s0 | ((uint16_t)(uint8_t)s1 << 8);
                    const double ds0 = (double)(d * (float)s0);
                    const double ds1 = (double)(d * (float)s1);
                    uint8_t* pb = mat.q.data() + (size_t)r * (size_t)(K >> 1) + (size_t)b * 16u;
                    uint32_t qh0 = 0u, qh1 = 0u;
                    for (int l = 0; l < 32; ++l) {
                        const int q6 = rng.next_int(0, 63);
                        const int q4 = q6 & 15;
                        const uint32_t hi2 = (uint32_t)(q6 >> 4);
                        if (l < 16) {
                            pb[l] = (uint8_t)q4;
                            qh0 |= (hi2 << ((l & 3) * 8 + (l >> 2) * 2));
                            mat.w_fp64[(size_t)(r * K + b * 32 + l)] = ds0 * (double)(q6 - 32);
                        } else {
                            const int l2 = l - 16;
                            pb[l2] = (uint8_t)(pb[l2] | (q4 << 4));
                            qh1 |= (hi2 << ((l2 & 3) * 8 + (l2 >> 2) * 2));
                            mat.w_fp64[(size_t)(r * K + b * 32 + l)] = ds1 * (double)(q6 - 32);
                        }
                    }
                    qh_p[(r * nb + b) * 2 + 0] = qh0;
                    qh_p[(r * nb + b) * 2 + 1] = qh1;
                }
            }
        }
    } else if (dm16 == 3) {
        // Q2SoA: codes[M][K/4] then fp16 scales[M][K/64] inside mat.q!
        const int64_t nb64 = K >> 6;
        const int64_t cpr  = K >> 2;
        mat.q.assign((size_t)(M * cpr) + (size_t)(M * nb64) * 2u, 0);
        uint8_t* codes = mat.q.data();
        auto* scales = reinterpret_cast<uint16_t*>(mat.q.data() + (size_t)(M * cpr));
        for (int64_t r = 0; r < M; ++r) {
            for (int64_t b = 0; b < nb64; ++b) {
                const uint16_t dh = f32_to_f16(rng.next_f32(0.005f, 0.2f));
                scales[r * nb64 + b] = dh;
                const double d = (double)gx::f16_to_f32(dh);
                uint8_t* dst = codes + (size_t)r * (size_t)cpr + (size_t)b * 16u;
                for (int j = 0; j < 64; ++j) {
                    const int q2 = rng.next_int(0, 3);
                    dst[j >> 2] |= (uint8_t)(q2 << (2 * (j & 3)));
                    mat.w_fp64[(size_t)(r * K + b * 64 + j)] = d * (double)(q2 - 1);
                }
            }
        }
    }
    return mat;
}

struct HostBlkW {
    int8_t w0[16];
    int8_t w1[16];
    float d0 = 0.0f, d1 = 0.0f, m0 = 0.0f, m1 = 0.0f;
};

static HostBlkW host_decode_blk(const SynthI8Mat& m, int64_t row, int64_t b) {
    HostBlkW out{};
    const int64_t M = m.M, K = m.K;
    const int64_t nb = K >> 5, nsb = K >> 8;
    const uint8_t* Wq = m.q.data();
    const uint8_t* Wdm = m.dm.data();

    auto unpack_u32_4 = [](uint32_t w, int8_t* dst) {
        dst[0] = (int8_t)(w & 0xFFu);
        dst[1] = (int8_t)((w >> 8) & 0xFFu);
        dst[2] = (int8_t)((w >> 16) & 0xFFu);
        dst[3] = (int8_t)((w >> 24) & 0xFFu);
    };

    if (m.dm16 == 10) {
        std::memcpy(out.w0, Wq + row * K + (b << 5), 16);
        std::memcpy(out.w1, Wq + row * K + (b << 5) + 16, 16);
        out.d0 = gx::f16_to_f32(reinterpret_cast<const uint16_t*>(Wdm)[row * nb + b]);
    } else if (m.dm16 == 0) {
        std::memcpy(out.w0, Wq + row * K + (b << 5), 16);
        std::memcpy(out.w1, Wq + row * K + (b << 5) + 16, 16);
        const float* dm = reinterpret_cast<const float*>(Wdm) + (row * nb + b) * 2;
        out.d0 = dm[0]; out.m0 = dm[1];
    } else if (m.dm16 == 1) {
        std::memcpy(out.w0, Wq + row * K + (b << 5), 16);
        std::memcpy(out.w1, Wq + row * K + (b << 5) + 16, 16);
        const float* dm = reinterpret_cast<const float*>(Wdm) + (row * (K >> 4) + (b << 1)) * 2;
        out.d0 = dm[0]; out.m0 = dm[1];
        out.d1 = dm[2]; out.m1 = dm[3];
    } else if (m.dm16 == 2) {
        const uint8_t* pb = Wq + row * (K >> 1) + (b << 4);
        for (int j = 0; j < 16; ++j) {
            out.w0[j] = (int8_t)(pb[j] & 0x0Fu);
            out.w1[j] = (int8_t)(pb[j] >> 4);
        }
        const float* dm = reinterpret_cast<const float*>(Wdm) + (row * nb + b) * 2;
        out.d0 = dm[0]; out.m0 = dm[1];
    } else if (m.dm16 == 4) {
        uint32_t v[4];
        std::memcpy(v, Wq + row * (K >> 1) + (b << 4), 16);
        for (int k = 0; k < 4; ++k) {
            unpack_u32_4(host_iq4nl_lut4(v[k] & 0x0F0F0F0Fu), out.w0 + 4 * k);
            unpack_u32_4(host_iq4nl_lut4((v[k] >> 4) & 0x0F0F0F0Fu), out.w1 + 4 * k);
        }
        const size_t sc_b = align256((size_t)(M * nb));
        const int8_t sc = reinterpret_cast<const int8_t*>(Wdm)[row * nb + b];
        const uint16_t dh = reinterpret_cast<const uint16_t*>(Wdm + sc_b)[row * nsb + (b >> 3)];
        out.d0 = gx::f16_to_f32(dh) * (float)sc;
    } else if (m.dm16 == 5) {
        uint32_t v[4];
        std::memcpy(v, Wq + row * (K >> 1) + (b << 4), 16);
        const uint32_t qh = reinterpret_cast<const uint32_t*>(Wdm)[row * nb + b];
        const size_t qh_b = align256(4u * (size_t)(M * nb));
        const size_t scm_b = align256(2u * (size_t)(M * nb));
        const uint16_t scm = reinterpret_cast<const uint16_t*>(Wdm + qh_b)[row * nb + b];
        const uint32_t ddu = reinterpret_cast<const uint32_t*>(Wdm + qh_b + scm_b)[row * nsb + (b >> 3)];
        unpack_u32_4((v[0] & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u), out.w0 + 0);
        unpack_u32_4((v[1] & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u), out.w0 + 4);
        unpack_u32_4((v[2] & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u), out.w0 + 8);
        unpack_u32_4((v[3] & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u), out.w0 + 12);
        unpack_u32_4(((v[0] >> 4) & 0x0F0F0F0Fu) | (qh & 0x10101010u), out.w1 + 0);
        unpack_u32_4(((v[1] >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u), out.w1 + 4);
        unpack_u32_4(((v[2] >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u), out.w1 + 8);
        unpack_u32_4(((v[3] >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u), out.w1 + 12);
        out.d0 = gx::f16_to_f32((uint16_t)(ddu & 0xFFFFu)) * (float)(scm & 0xFFu);
        out.m0 = gx::f16_to_f32((uint16_t)(ddu >> 16))     * (float)(scm >> 8);
    } else if (m.dm16 == 6) {
        uint32_t v[4];
        std::memcpy(v, Wq + row * (K >> 1) + (b << 4), 16);
        const uint32_t qhx = reinterpret_cast<const uint32_t*>(Wdm)[(row * nb + b) * 2 + 0];
        const uint32_t qhy = reinterpret_cast<const uint32_t*>(Wdm)[(row * nb + b) * 2 + 1];
        const size_t qh_b = align256(8u * (size_t)(M * nb));
        const size_t sc_b = align256(2u * (size_t)(M * nb));
        const uint16_t sc2 = reinterpret_cast<const uint16_t*>(Wdm + qh_b)[row * nb + b];
        const uint16_t dh  = reinterpret_cast<const uint16_t*>(Wdm + qh_b + sc_b)[row * nsb + (b >> 3)];
        unpack_u32_4((v[0] & 0x0F0F0F0Fu) | ((qhx << 4) & 0x30303030u), out.w0 + 0);
        unpack_u32_4((v[1] & 0x0F0F0F0Fu) | ((qhx << 2) & 0x30303030u), out.w0 + 4);
        unpack_u32_4((v[2] & 0x0F0F0F0Fu) | (qhx & 0x30303030u),        out.w0 + 8);
        unpack_u32_4((v[3] & 0x0F0F0F0Fu) | ((qhx >> 2) & 0x30303030u), out.w0 + 12);
        unpack_u32_4(((v[0] >> 4) & 0x0F0F0F0Fu) | ((qhy << 4) & 0x30303030u), out.w1 + 0);
        unpack_u32_4(((v[1] >> 4) & 0x0F0F0F0Fu) | ((qhy << 2) & 0x30303030u), out.w1 + 4);
        unpack_u32_4(((v[2] >> 4) & 0x0F0F0F0Fu) | (qhy & 0x30303030u),        out.w1 + 8);
        unpack_u32_4(((v[3] >> 4) & 0x0F0F0F0Fu) | ((qhy >> 2) & 0x30303030u), out.w1 + 12);
        const float d = gx::f16_to_f32(dh);
        out.d0 = d * (float)(int8_t)(sc2 & 0xFFu);
        out.d1 = d * (float)(int8_t)(sc2 >> 8);
    }
    return out;
}

static inline float host_acc_step(int dm16, float acc, int d0_i, int d1_i,
                                  const HostBlkW& bw, const HostBlockQ8_1& bk) {
    if (dm16 == 10 || dm16 == 4) {
        return std::fma(bw.d0 * bk.d, (float)d0_i, acc);
    } else if (dm16 == 0 || dm16 == 2 || dm16 == 5) {
        const float sy = bk.sy0 + bk.sy1;
        const float t = std::fma(bw.d0 * bk.d, (float)d0_i, acc);
        return std::fma(-bw.m0, bk.d * sy, t);
    } else if (dm16 == 1) {
        const float t = std::fma(-bw.m0, bk.d * bk.sy0, std::fma(bw.d0 * bk.d, (float)d0_i, acc));
        return std::fma(-bw.m1, bk.d * bk.sy1, std::fma(bw.d1 * bk.d, (float)d1_i, t));
    } else if (dm16 == 6) {
        const float t = std::fma(bw.d0 * bk.d, std::fma(-32.0f, bk.sy0, (float)d0_i), acc);
        return std::fma(bw.d1 * bk.d, std::fma(-32.0f, bk.sy1, (float)d1_i), t);
    }
    return acc;
}

// Mirrors `launch_v04_i8mat_wmma` exact dispatch:
//   - T=1..3 -> k_v04_i8mat_sdot4_t13 (8 lanes/row sdot4 + shfl_xor 1,2,4; f16 WMMA for Q2SoA)
//   - T=4..16 -> k_v04_i8mat_wmma<CT=1> (8-wave WMMA + v04_tree8)
//   - T=17..128 -> k_v04_i8mat_wmma<CT=2> tiled (8-wave WMMA + v04_tree8)
static void sim_v04_i8mat(const SynthI8Mat& m, const HostBlockQ8_1* bq_t, const float* x_t,
                          float* y, int T) {
    const int64_t M = m.M, K = m.K;
    const int64_t nb = K >> 5;

    if (m.dm16 == 3) {
        // Canonical Q2SoA f16 WMMA across ALL T=1..128
        const int64_t nb64 = K >> 6;
        const int64_t cpr  = K >> 2;
        const uint8_t* codes = m.q.data();
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(m.q.data() + (size_t)(M * cpr));
        const int CT = (T <= 16) ? 1 : 2;
        const int NC = 16 * CT;
        for (int t0 = 0; t0 < T; t0 += NC) {
            const int nc = std::min(NC, T - t0);
            for (int64_t row0 = 0; row0 < M; row0 += 16) {
                float V[8][16][32] = {};
                for (int jb = 0; jb < 8; ++jb) {
                    float acc[2][16][16] = {};
                    for (int64_t b = jb; b < nb64; b += 8) {
                        uint32_t cw[16][4] = {};
                        float d0[16] = {};
                        for (int mr = 0; mr < 16; ++mr) {
                            const int64_t r = (row0 + mr < M) ? (row0 + mr) : (M - 1);
                            std::memcpy(cw[mr], codes + r * cpr + (b << 4), 16);
                            d0[mr] = gx::f16_to_f32(scales[r * nb64 + b]);
                        }
                        float d_blk[2][16][16] = {};
                        for (int p = 0; p < 4; ++p) {
                            float A[16][16] = {};
                            for (int mr = 0; mr < 16; ++mr) {
                                const uint32_t wp = cw[mr][p];
                                for (int k = 0; k < 16; ++k) {
                                    const int q2 = (int)((wp >> (2 * k)) & 3u);
                                    A[mr][k] = (float)(q2 - 1);
                                }
                            }
                            for (int ti = 0; ti < CT; ++ti) {
                                float B[16][16] = {};
                                for (int col = 0; col < 16; ++col) {
                                    const int c = ti * 16 + col;
                                    if (c < nc) {
                                        for (int k = 0; k < 16; ++k) {
                                            B[col][k] = clamp_f16(x_t[(size_t)(t0 + c) * (size_t)K +
                                                                      (size_t)((b << 6) + (p << 4) + k)]);
                                        }
                                    }
                                }
                                sim_wmma_f16_16x16x16(A, B, d_blk[ti]);
                            }
                        }
                        for (int ti = 0; ti < CT; ++ti)
                            for (int mr = 0; mr < 16; ++mr)
                                for (int col = 0; col < 16; ++col)
                                    acc[ti][mr][col] = std::fma(d0[mr], d_blk[ti][mr][col], acc[ti][mr][col]);
                    }
                    for (int ti = 0; ti < CT; ++ti)
                        for (int mr = 0; mr < 16; ++mr)
                            for (int col = 0; col < 16; ++col)
                                V[jb][mr][ti * 16 + col] = acc[ti][mr][col];
                }
                for (int mr = 0; mr < 16 && row0 + mr < M; ++mr) {
                    for (int c = 0; c < nc; ++c) {
                        float lanes[8];
                        for (int j = 0; j < 8; ++j) lanes[j] = V[j][mr][c];
                        y[(size_t)(t0 + c) * (size_t)M + (size_t)(row0 + mr)] = host_tree8(lanes);
                    }
                }
            }
        }
        return;
    }

    const bool split16 = (m.dm16 == 1 || m.dm16 == 6);
    if (T < gx::v04::w2::kV04WmmaMinT) {
        // Exact 8-lane-per-row sdot4 (jb = lane & 7, shfl_xor 1, 2, 4)
        for (int64_t row = 0; row < M; ++row) {
            float lane_acc[3][8] = {};
            for (int jb = 0; jb < 8; ++jb) {
                for (int64_t b = jb; b < nb; b += 8) {
                    const HostBlkW bw = host_decode_blk(m, row, b);
                    for (int t = 0; t < T; ++t) {
                        const HostBlockQ8_1& bk = bq_t[(size_t)t * (size_t)nb + (size_t)b];
                        int32_t d0 = 0, d1 = 0;
                        for (int k = 0; k < 16; ++k) d0 += (int32_t)bw.w0[k] * (int32_t)bk.qs[k];
                        if (split16) {
                            for (int k = 0; k < 16; ++k) d1 += (int32_t)bw.w1[k] * (int32_t)bk.qs[16 + k];
                        } else {
                            for (int k = 0; k < 16; ++k) d0 += (int32_t)bw.w1[k] * (int32_t)bk.qs[16 + k];
                        }
                        lane_acc[t][jb] = host_acc_step(m.dm16, lane_acc[t][jb], d0, d1, bw, bk);
                    }
                }
            }
            for (int t = 0; t < T; ++t) {
                // Exact shfl_xor(1) -> shfl_xor(2) -> shfl_xor(4) butterfly
                float s[8];
                for (int j = 0; j < 8; ++j) s[j] = lane_acc[t][j];
                float s1[8], s2[8];
                for (int j = 0; j < 8; ++j) s1[j] = s[j] + s[j ^ 1];
                for (int j = 0; j < 8; ++j) s2[j] = s1[j] + s1[j ^ 2];
                y[(size_t)t * (size_t)M + (size_t)row] = s2[0] + s2[4];
            }
        }
        return;
    }

    // T = 4..128: 8-wave x 16-row iu8 WMMA + exact binary tree v04_tree8
    const int CT = (T <= 16) ? 1 : 2;
    const int NC = 16 * CT;
    for (int t0 = 0; t0 < T; t0 += NC) {
        const int nc = std::min(NC, T - t0);
        for (int64_t row0 = 0; row0 < M; row0 += 16) {
            float V[8][16][32] = {};
            for (int jb = 0; jb < 8; ++jb) {
                float acc[2][16][16] = {};
                for (int64_t b = jb; b < nb; b += 8) {
                    HostBlkW bw[16];
                    int8_t A0[16][16], A1[16][16];
                    for (int mr = 0; mr < 16; ++mr) {
                        const int64_t r = (row0 + mr < M) ? (row0 + mr) : (M - 1);
                        bw[mr] = host_decode_blk(m, r, b);
                        std::memcpy(A0[mr], bw[mr].w0, 16);
                        std::memcpy(A1[mr], bw[mr].w1, 16);
                    }
                    for (int ti = 0; ti < CT; ++ti) {
                        int8_t B0[16][16] = {}, B1[16][16] = {};
                        HostBlockQ8_1 bks[16] = {};
                        for (int col = 0; col < 16; ++col) {
                            const int c = ti * 16 + col;
                            if (c < nc) {
                                bks[col] = bq_t[(size_t)(t0 + c) * (size_t)nb + (size_t)b];
                                std::memcpy(B0[col], bks[col].qs, 16);
                                std::memcpy(B1[col], bks[col].qs + 16, 16);
                            }
                        }
                        if (split16) {
                            int32_t D0[16][16] = {}, D1[16][16] = {};
                            sim_wmma_iu8_16x16x16(A0, B0, D0);
                            sim_wmma_iu8_16x16x16(A1, B1, D1);
                            for (int mr = 0; mr < 16; ++mr)
                                for (int col = 0; col < 16; ++col)
                                    acc[ti][mr][col] = host_acc_step(
                                        m.dm16, acc[ti][mr][col], D0[mr][col], D1[mr][col], bw[mr], bks[col]);
                        } else {
                            int32_t D32[16][16] = {};
                            sim_wmma_iu8_16x16x16(A0, B0, D32);
                            sim_wmma_iu8_16x16x16(A1, B1, D32);
                            for (int mr = 0; mr < 16; ++mr)
                                for (int col = 0; col < 16; ++col)
                                    acc[ti][mr][col] = host_acc_step(
                                        m.dm16, acc[ti][mr][col], D32[mr][col], 0, bw[mr], bks[col]);
                        }
                    }
                }
                for (int ti = 0; ti < CT; ++ti)
                    for (int mr = 0; mr < 16; ++mr)
                        for (int col = 0; col < 16; ++col)
                            V[jb][mr][ti * 16 + col] = acc[ti][mr][col];
            }
            for (int mr = 0; mr < 16 && row0 + mr < M; ++mr) {
                for (int c = 0; c < nc; ++c) {
                    float lanes[8];
                    for (int j = 0; j < 8; ++j) lanes[j] = V[j][mr][c];
                    y[(size_t)(t0 + c) * (size_t)M + (size_t)(row0 + mr)] = host_tree8(lanes);
                }
            }
        }
    }
}

// ============================================================================
// Test 2: All 8 Required dm16 Formats x T in {1,2,3,4,8,15,16,17,32,64,128}
//         x K in {512, 2048, 2560, 4096} -> 0-ULP Bit-Exact + FP64 Parity
// ============================================================================
static void test_dense_all_formats() {
    static constexpr int kFormats[] = {10, 0, 1, 2, 4, 5, 6, 3};
    static constexpr int kKs[]      = {512, 2048, 2560, 4096};
    static constexpr int kTs[]      = {1, 2, 3, 4, 8, 15, 16, 17, 32, 64, 128};
    static constexpr int kMaxT      = 128;
    static constexpr int64_t kM     = 37;  // non-multiple of 16 & 32 tail stress!

    Rng rng(0x202612280001ull);
    int64_t total_bit_checks = 0;
    double worst_iu8_rel = 0.0;
    double worst_q2_rel = 0.0;
    double worst_q2_f16x_rel = 0.0;

    for (int K : kKs) {
        const int64_t nb = K >> 5;
        std::vector<float> X((size_t)(kMaxT * K));
        std::vector<HostBlockQ8_1> BQ((size_t)(kMaxT * nb));
        for (int t = 0; t < kMaxT; ++t) {
            for (int j = 0; j < K; ++j) X[(size_t)t * (size_t)K + (size_t)j] = rng.next_f32(-2.0f, 2.0f);
            for (int64_t b = 0; b < nb; ++b) {
                BQ[(size_t)t * (size_t)nb + (size_t)b] = make_bq8_1(&X[(size_t)t * (size_t)K + (size_t)(b * 32)]);
            }
        }

        for (int dm16 : kFormats) {
            const SynthI8Mat mat = build_synth_mat(dm16, kM, K, rng);

            // Compute T=1 reference for every token t = 0..127 individually
            std::vector<float> y_t1((size_t)(kMaxT * kM), 0.0f);
            for (int t = 0; t < kMaxT; ++t) {
                sim_v04_i8mat(mat, &BQ[(size_t)t * (size_t)nb], &X[(size_t)t * (size_t)K],
                              &y_t1[(size_t)t * (size_t)kM], 1);
            }

            // FP64 ground truth check on token 0..3
            for (int t = 0; t < 4; ++t) {
                for (int64_t r = 0; r < kM; ++r) {
                    double ref = 0.0;
                    double ref_f16x = 0.0;
                    if (dm16 == 3) {
                        for (int j = 0; j < K; ++j) {
                            const double w = mat.w_fp64[(size_t)r * (size_t)K + (size_t)j];
                            const float xv = X[(size_t)t * (size_t)K + (size_t)j];
                            ref      += w * (double)xv;
                            ref_f16x += w * (double)clamp_f16(xv);
                        }
                    } else {
                        for (int64_t b = 0; b < nb; ++b) {
                            const HostBlockQ8_1& bk = BQ[(size_t)t * (size_t)nb + (size_t)b];
                            for (int j = 0; j < 32; ++j) {
                                ref += mat.w_fp64[(size_t)r * (size_t)K + (size_t)(b * 32 + j)] *
                                       ((double)bk.d * (double)bk.qs[j]);
                            }
                        }
                    }
                    const double got = (double)y_t1[(size_t)t * (size_t)kM + (size_t)r];
                    const double err = std::fabs(got - ref) / (std::fabs(ref) + 1.0);
                    if (dm16 == 3) {
                        const double err_f16x = std::fabs(got - ref_f16x) / (std::fabs(ref_f16x) + 1.0);
                        if (err > worst_q2_rel) worst_q2_rel = err;
                        if (err_f16x > worst_q2_f16x_rel) worst_q2_f16x_rel = err_f16x;
                        check(err < 5e-3, "Q2SoA FP64 unquant-X parity");
                        check(err_f16x < 5e-5, "Q2SoA FP64 exact-f16-X parity");
                    } else {
                        if (err > worst_iu8_rel) worst_iu8_rel = err;
                        check(err < 5e-5, "dense iu8 FP64 reference mismatch");
                    }
                }
            }

            // Verify 0-ULP bit-identity across ALL T in {1, 2, 3, 4, 8, 15, 16, 17, 32, 64, 128}
            for (int T : kTs) {
                std::vector<float> y_bt((size_t)(T * kM), 0.0f);
                sim_v04_i8mat(mat, BQ.data(), X.data(), y_bt.data(), T);
                int bit_diffs = 0;
                for (int t = 0; t < T; ++t) {
                    for (int64_t r = 0; r < kM; ++r) {
                        const size_t idx = (size_t)t * (size_t)kM + (size_t)r;
                        if (f32_bits(y_bt[idx]) != f32_bits(y_t1[idx])) ++bit_diffs;
                        ++total_bit_checks;
                    }
                }
                if (bit_diffs != 0) {
                    std::printf("FAIL: dm16=%d K=%d T=%d bit_diffs=%d\n", dm16, K, T, bit_diffs);
                    ++g_fails;
                }
            }
        }
    }
    std::printf("[PASS] Test 2: All 8 dm16 formats x 4 K-shapes x 11 T-values (%lld elems, 0 bit diffs, iu8_rel=%.2e, q2_f16x=%.2e, q2_raw=%.2e)\n",
                (long long)total_bit_checks, worst_iu8_rel, worst_q2_f16x_rel, worst_q2_rel);
}

// ============================================================================
// Test 3: Fused Sublayers (GDN qkv+gate+conv+ab, QSA qkv, Shared SwiGLU+Q8, 4x HC f16 & iu8)
// ============================================================================
static inline float host_conv4_dot_exact(float w0, float h0, float w1, float h1,
                                         float w2, float h2, float w3, float x) {
    float s = w1 * h1;
    s = std::fma(w0, h0, s);
    s = std::fma(w2, h2, s);
    s = std::fma(w3, x, s);
    return s;
}

template <typename Spec>
static void sim_hc_read(bool use_iu8, int T,
                        const float* R_t, const float* gamma, const uint16_t* inj_w,
                        const int8_t* wd_q, const uint16_t* wd_s,
                        const int8_t* wu_q, const uint16_t* wu_s,
                        float* mdst, HostBlockQ8_1* mq8, float* inject_out, float* rs_out) {
    constexpr int kHc     = Spec::kHc;
    constexpr int kEmbd   = Spec::kEmbd;
    constexpr int kHalf   = kEmbd >> 1;
    constexpr int kD      = Spec::kD;
    constexpr int kLR     = Spec::kLR;
    constexpr int kNbHalf = kHalf >> 5;
    constexpr int kNbLr   = kLR >> 5;
    constexpr int kPartW  = kLR + kHc;
    constexpr float kInvHc = 1.0f / (float)kHc;
    const int CT = (T <= 16) ? 1 : 2;
    const int NC = 16 * CT;

    std::vector<float> scratch((size_t)T * 8u * (size_t)kPartW, 0.0f);

    // Phase 1: Down + RMS + Inject (tiled along T in NC-token chunks!)
    for (int t0 = 0; t0 < T; t0 += NC) {
        const int nc = std::min(NC, T - t0);
        for (int slice = 0; slice < 8; ++slice) {
            const int c_st  = slice >> 1;
            const int h_idx = slice & 1;
            const int e_st  = c_st * kEmbd;
            const int e_hf  = e_st + h_idx * kHalf;

            float sh_rs[32] = {};
            for (int c_tok = 0; c_tok < nc; ++c_tok) {
                const float* Rs = R_t + (size_t)(t0 + c_tok) * (size_t)kD + (size_t)e_st;
                float sm128[128];
                for (int tid = 0; tid < 128; ++tid) {
                    float s_lo = 0.0f, s_hi = 0.0f;
                    for (int j = 0; j < Spec::kHcRmsIters; ++j) {
                        const float v0 = Rs[tid + j * 256];
                        const float v1 = Rs[tid + 128 + j * 256];
                        s_lo = std::fma(v0, v0, s_lo);
                        s_hi = std::fma(v1, v1, s_hi);
                    }
                    sm128[tid] = s_lo + s_hi;
                }
                float w32[32];
                for (int l = 0; l < 32; ++l) {
                    w32[l] = (sm128[l] + sm128[l + 64]) + (sm128[l + 32] + sm128[l + 96]);
                }
                for (int off = 16; off > 0; off >>= 1)
                    for (int l = 0; l < off; ++l) w32[l] += w32[l + off];
                sh_rs[c_tok] = 1.0f / std::sqrt(w32[0] / (float)kEmbd + 1e-6f);
                if (h_idx == 0) rs_out[(size_t)(t0 + c_tok) * (size_t)kHc + (size_t)c_st] = sh_rs[c_tok];
            }

            // Inject (exact FP32 warp_sum_32 per half-stream)
            for (int jb = 0; jb < kHc; ++jb) {
                const uint16_t* irow = inj_w + (size_t)jb * (size_t)kD + (size_t)e_hf;
                for (int c_tok = 0; c_tok < nc; ++c_tok) {
                    const float* Rk = R_t + (size_t)(t0 + c_tok) * (size_t)kD + (size_t)e_hf;
                    float lane_s[32] = {};
                    for (int l = 0; l < 32; ++l) {
                        float s = 0.0f;
                        for (int e = l; e < kHalf; e += 32) {
                            const float xn = (Rk[e] * sh_rs[c_tok]) * gamma[e_hf + e];
                            s = std::fma(gx::bf16_to_f32(irow[e]), xn, s);
                        }
                        lane_s[l] = s;
                    }
                    for (int off = 16; off > 0; off >>= 1)
                        for (int l = 0; l < off; ++l) lane_s[l] += lane_s[l + off];
                    scratch[((size_t)(t0 + c_tok) * 8u + (size_t)slice) * (size_t)kPartW +
                            (size_t)kLR + (size_t)jb] = lane_s[0];
                }
            }

            // Down WMMA (f16 or iu8)
            for (int row0 = 0; row0 < kLR; row0 += 16) {
                float V[8][16][32] = {};
                for (int jb = 0; jb < 8; ++jb) {
                    float acc[2][16][16] = {};
                    for (int b = jb; b < kNbHalf; b += 8) {
                        float d0[16];
                        int8_t A0i[16][16], A1i[16][16];
                        float  A0f[16][16], A1f[16][16];
                        for (int mr = 0; mr < 16; ++mr) {
                            const int r = row0 + mr;
                            const int8_t* cr = wd_q + (size_t)r * (size_t)kD + (size_t)(e_hf + b * 32);
                            d0[mr] = gx::f16_to_f32(wd_s[(size_t)r * (size_t)(kD >> 5) + (size_t)((e_hf >> 5) + b)]);
                            for (int k = 0; k < 16; ++k) {
                                A0i[mr][k] = cr[k];      A1i[mr][k] = cr[16 + k];
                                A0f[mr][k] = (float)cr[k]; A1f[mr][k] = (float)cr[16 + k];
                            }
                        }
                        for (int ti = 0; ti < CT; ++ti) {
                            if (!use_iu8) {
                                float B0f[16][16] = {}, B1f[16][16] = {};
                                for (int col = 0; col < 16; ++col) {
                                    const int c = ti * 16 + col;
                                    if (c < nc) {
                                        const float* Rk = R_t + (size_t)(t0 + c) * (size_t)kD + (size_t)(e_hf + b * 32);
                                        for (int k = 0; k < 16; ++k) {
                                            B0f[col][k] = clamp_f16((Rk[k] * sh_rs[c]) * gamma[e_hf + b * 32 + k]);
                                            B1f[col][k] = clamp_f16((Rk[16 + k] * sh_rs[c]) * gamma[e_hf + b * 32 + 16 + k]);
                                        }
                                    }
                                }
                                float D[16][16] = {};
                                sim_wmma_f16_16x16x16(A0f, B0f, D);
                                sim_wmma_f16_16x16x16(A1f, B1f, D);
                                for (int mr = 0; mr < 16; ++mr)
                                    for (int col = 0; col < 16; ++col)
                                        acc[ti][mr][col] = std::fma(d0[mr], D[mr][col], acc[ti][mr][col]);
                            } else {
                                int8_t B0i[16][16] = {}, B1i[16][16] = {};
                                float dx[16] = {};
                                for (int col = 0; col < 16; ++col) {
                                    const int c = ti * 16 + col;
                                    if (c < nc) {
                                        float tmp[32];
                                        const float* Rk = R_t + (size_t)(t0 + c) * (size_t)kD + (size_t)(e_hf + b * 32);
                                        for (int k = 0; k < 32; ++k) tmp[k] = (Rk[k] * sh_rs[c]) * gamma[e_hf + b * 32 + k];
                                        const HostBlockQ8_1 bk = make_bq8_1(tmp);
                                        dx[col] = bk.d;
                                        std::memcpy(B0i[col], bk.qs, 16);
                                        std::memcpy(B1i[col], bk.qs + 16, 16);
                                    }
                                }
                                int32_t D[16][16] = {};
                                sim_wmma_iu8_16x16x16(A0i, B0i, D);
                                sim_wmma_iu8_16x16x16(A1i, B1i, D);
                                for (int mr = 0; mr < 16; ++mr)
                                    for (int col = 0; col < 16; ++col)
                                        acc[ti][mr][col] = std::fma(d0[mr] * dx[col], (float)D[mr][col], acc[ti][mr][col]);
                            }
                        }
                    }
                    for (int ti = 0; ti < CT; ++ti)
                        for (int mr = 0; mr < 16; ++mr)
                            for (int col = 0; col < 16; ++col)
                                V[jb][mr][ti * 16 + col] = acc[ti][mr][col];
                }
                for (int mr = 0; mr < 16; ++mr) {
                    for (int c = 0; c < nc; ++c) {
                        float lanes[8];
                        for (int j = 0; j < 8; ++j) lanes[j] = V[j][mr][c];
                        scratch[((size_t)(t0 + c) * 8u + (size_t)slice) * (size_t)kPartW + (size_t)(row0 + mr)] =
                            host_tree8(lanes);
                    }
                }
            }
        }
    }

    // Phase 2: Up + Mix + BlockQ8_1
    for (int t0 = 0; t0 < T; t0 += NC) {
        const int nc = std::min(NC, T - t0);
        // Fold inject_out & lo
        std::vector<float> lo_f((size_t)(NC * kLR), 0.0f);
        std::vector<HostBlockQ8_1> lo_q((size_t)(NC * kNbLr));
        for (int c = 0; c < nc; ++c) {
            for (int s = 0; s < kHc; ++s) {
                float lanes[8];
                for (int j = 0; j < 8; ++j)
                    lanes[j] = scratch[((size_t)(t0 + c) * 8u + (size_t)j) * (size_t)kPartW + (size_t)kLR + (size_t)s];
                inject_out[(size_t)(t0 + c) * (size_t)kHc + (size_t)s] = host_tree8(lanes);
            }
            for (int j = 0; j < kLR; ++j) {
                float lanes[8];
                for (int sl = 0; sl < 8; ++sl)
                    lanes[sl] = scratch[((size_t)(t0 + c) * 8u + (size_t)sl) * (size_t)kPartW + (size_t)j];
                const float lv = silu_h(host_tree8(lanes) * kInvHc);
                lo_f[(size_t)c * (size_t)kLR + (size_t)j] = use_iu8 ? lv : clamp_f16(lv);
            }
            if (use_iu8) {
                for (int b = 0; b < kNbLr; ++b)
                    lo_q[(size_t)c * (size_t)kNbLr + (size_t)b] = make_bq8_1(&lo_f[(size_t)c * (size_t)kLR + (size_t)(b * 32)]);
            }
        }

        for (int bx = 0; bx < Spec::kEmbdSubBlocks; ++bx) {
            const int d0 = bx * 32;
            for (int sub = 0; sub < 2; ++sub) {
                float sh_mix[32][16] = {};
                for (int cs = 0; cs < kHc; ++cs) {
                    float V[8][16][32] = {};
                    for (int jb = 0; jb < 8; ++jb) {
                        float acc[2][16][16] = {};
                        for (int b = jb; b < kNbLr; b += 8) {
                            float ds[16];
                            int8_t A0i[16][16], A1i[16][16];
                            float  A0f[16][16], A1f[16][16];
                            for (int mr = 0; mr < 16; ++mr) {
                                const size_t rid = (size_t)cs * (size_t)kEmbd + (size_t)(d0 + sub * 16 + mr);
                                const int8_t* cr = wu_q + rid * (size_t)kLR + (size_t)(b * 32);
                                ds[mr] = gx::f16_to_f32(wu_s[rid * (size_t)kNbLr + (size_t)b]);
                                for (int k = 0; k < 16; ++k) {
                                    A0i[mr][k] = cr[k]; A1i[mr][k] = cr[16 + k];
                                    A0f[mr][k] = (float)cr[k]; A1f[mr][k] = (float)cr[16 + k];
                                }
                            }
                            for (int ti = 0; ti < CT; ++ti) {
                                if (!use_iu8) {
                                    float B0f[16][16] = {}, B1f[16][16] = {};
                                    for (int col = 0; col < 16; ++col) {
                                        const int c = ti * 16 + col;
                                        if (c < nc) {
                                            for (int k = 0; k < 16; ++k) {
                                                B0f[col][k] = lo_f[(size_t)c * (size_t)kLR + (size_t)(b * 32 + k)];
                                                B1f[col][k] = lo_f[(size_t)c * (size_t)kLR + (size_t)(b * 32 + 16 + k)];
                                            }
                                        }
                                    }
                                    float D[16][16] = {};
                                    sim_wmma_f16_16x16x16(A0f, B0f, D);
                                    sim_wmma_f16_16x16x16(A1f, B1f, D);
                                    for (int mr = 0; mr < 16; ++mr)
                                        for (int col = 0; col < 16; ++col)
                                            acc[ti][mr][col] = std::fma(ds[mr], D[mr][col], acc[ti][mr][col]);
                                } else {
                                    int8_t B0i[16][16] = {}, B1i[16][16] = {};
                                    float dx[16] = {};
                                    for (int col = 0; col < 16; ++col) {
                                        const int c = ti * 16 + col;
                                        if (c < nc) {
                                            const HostBlockQ8_1& bk = lo_q[(size_t)c * (size_t)kNbLr + (size_t)b];
                                            dx[col] = bk.d;
                                            std::memcpy(B0i[col], bk.qs, 16);
                                            std::memcpy(B1i[col], bk.qs + 16, 16);
                                        }
                                    }
                                    int32_t D[16][16] = {};
                                    sim_wmma_iu8_16x16x16(A0i, B0i, D);
                                    sim_wmma_iu8_16x16x16(A1i, B1i, D);
                                    for (int mr = 0; mr < 16; ++mr)
                                        for (int col = 0; col < 16; ++col)
                                            acc[ti][mr][col] = std::fma(ds[mr] * dx[col], (float)D[mr][col], acc[ti][mr][col]);
                                }
                            }
                        }
                        for (int ti = 0; ti < CT; ++ti)
                            for (int mr = 0; mr < 16; ++mr)
                                for (int col = 0; col < 16; ++col)
                                    V[jb][mr][ti * 16 + col] = acc[ti][mr][col];
                    }
                    for (int c = 0; c < nc; ++c) {
                        const float rc = rs_out[(size_t)(t0 + c) * (size_t)kHc + (size_t)cs];
                        for (int mr = 0; mr < 16; ++mr) {
                            float lanes[8];
                            for (int j = 0; j < 8; ++j) lanes[j] = V[j][mr][c];
                            const float g = host_tree8(lanes);
                            const size_t gj = (size_t)cs * (size_t)kEmbd + (size_t)(d0 + sub * 16 + mr);
                            const float xn = (R_t[(size_t)(t0 + c) * (size_t)kD + gj] * rc) * gamma[gj];
                            sh_mix[c][mr] += xn * sigm_h(g);
                        }
                    }
                }
                for (int c = 0; c < nc; ++c) {
                    for (int mr = 0; mr < 16; ++mr) {
                        mdst[(size_t)(t0 + c) * (size_t)kEmbd + (size_t)(d0 + sub * 16 + mr)] = kInvHc * sh_mix[c][mr];
                    }
                }
            }
            for (int c = 0; c < nc; ++c) {
                mq8[(size_t)(t0 + c) * (size_t)Spec::kEmbdSubBlocks + (size_t)bx] =
                    make_bq8_1(mdst + (size_t)(t0 + c) * (size_t)kEmbd + (size_t)d0);
            }
        }
    }
}

template <typename Spec>
static void test_hc_for_spec(const char* name, uint64_t seed) {
    Rng rng(seed);
    constexpr int kTMax = 64;
    constexpr int kHc = Spec::kHc, kEmbd = Spec::kEmbd, kD = Spec::kD, kLR = Spec::kLR;
    std::vector<float> R((size_t)(kTMax * kD)), gamma((size_t)kD);
    std::vector<uint16_t> inj_w((size_t)(kHc * kD));
    std::vector<int8_t> wd_q((size_t)(kLR * kD)), wu_q((size_t)(kD * kLR));
    std::vector<uint16_t> wd_s((size_t)(kLR * (kD >> 5))), wu_s((size_t)(kD * (kLR >> 5)));

    for (auto& v : R) v = rng.next_f32(-3.0f, 3.0f);
    for (auto& v : gamma) v = rng.next_f32(0.5f, 1.5f);
    for (auto& v : inj_w) v = f32_to_bf16(rng.next_f32(-0.05f, 0.05f));
    for (auto& v : wd_q) v = (int8_t)rng.next_int(-127, 127);
    for (auto& v : wu_q) v = (int8_t)rng.next_int(-127, 127);
    for (auto& v : wd_s) v = f32_to_f16(rng.next_f32(0.0002f, 0.002f));
    for (auto& v : wu_s) v = f32_to_f16(rng.next_f32(0.001f, 0.01f));

    // FP64 ground truth (both exact unquantized AND exact Q8-activation reference) for token 0
    std::vector<double> mdst_ref((size_t)kEmbd, 0.0);
    std::vector<double> mdst_q8_ref((size_t)kEmbd, 0.0);
    double inj_ref[4] = {};
    {
        double rs[4];
        std::vector<double> xn((size_t)kD);
        std::vector<float>  xn_f32((size_t)kD);
        for (int c = 0; c < 4; ++c) {
            double ss = 0.0;
            for (int e = 0; e < kEmbd; ++e) {
                const double rv = (double)R[(size_t)(c * kEmbd + e)];
                ss += rv * rv;
            }
            rs[c] = 1.0 / std::sqrt(ss / (double)kEmbd + 1e-6);
            for (int e = 0; e < kEmbd; ++e) {
                const size_t gj = (size_t)(c * kEmbd + e);
                xn[gj] = (double)R[gj] * rs[c] * (double)gamma[gj];
                xn_f32[gj] = (float)xn[gj];
            }
        }
        for (int s = 0; s < 4; ++s) {
            double acc = 0.0;
            for (int j = 0; j < kD; ++j)
                acc += (double)gx::bf16_to_f32(inj_w[(size_t)s * (size_t)kD + (size_t)j]) * xn[(size_t)j];
            inj_ref[s] = acc;
        }
        std::vector<double> lo((size_t)kLR);
        std::vector<float>  lo_q8_f32((size_t)kLR);
        std::vector<HostBlockQ8_1> xn_q8((size_t)(kD >> 5));
        for (int b = 0; b < (kD >> 5); ++b) xn_q8[(size_t)b] = make_bq8_1(&xn_f32[(size_t)(b * 32)]);
        for (int r = 0; r < kLR; ++r) {
            double acc = 0.0, acc_q = 0.0;
            for (int b = 0; b < (kD >> 5); ++b) {
                const double d = (double)gx::f16_to_f32(wd_s[(size_t)r * (size_t)(kD >> 5) + (size_t)b]);
                const HostBlockQ8_1& xbk = xn_q8[(size_t)b];
                for (int k = 0; k < 32; ++k) {
                    const int j = b * 32 + k;
                    const double w = d * (double)wd_q[(size_t)r * (size_t)kD + (size_t)j];
                    acc   += w * xn[(size_t)j];
                    acc_q += w * ((double)xbk.d * (double)xbk.qs[k]);
                }
            }
            const double x = acc * 0.25;
            lo[(size_t)r] = x / (1.0 + std::exp(-x));
            const double xq = acc_q * 0.25;
            lo_q8_f32[(size_t)r] = (float)(xq / (1.0 + std::exp(-xq)));
        }
        std::vector<HostBlockQ8_1> lo_q8((size_t)(kLR >> 5));
        for (int b = 0; b < (kLR >> 5); ++b) lo_q8[(size_t)b] = make_bq8_1(&lo_q8_f32[(size_t)(b * 32)]);
        for (int e = 0; e < kEmbd; ++e) {
            double m = 0.0, mq = 0.0;
            for (int c = 0; c < 4; ++c) {
                const size_t rid = (size_t)(c * kEmbd + e);
                double g = 0.0, gq = 0.0;
                for (int b = 0; b < (kLR >> 5); ++b) {
                    const double d = (double)gx::f16_to_f32(wu_s[rid * (size_t)(kLR >> 5) + (size_t)b]);
                    const HostBlockQ8_1& lbk = lo_q8[(size_t)b];
                    for (int k = 0; k < 32; ++k) {
                        const int j = b * 32 + k;
                        const double w = d * (double)wu_q[rid * (size_t)kLR + (size_t)j];
                        g  += w * lo[(size_t)j];
                        gq += w * ((double)lbk.d * (double)lbk.qs[k]);
                    }
                }
                m  += xn[rid] * (1.0 / (1.0 + std::exp(-g)));
                mq += xn[rid] * (1.0 / (1.0 + std::exp(-gq)));
            }
            mdst_ref[(size_t)e]    = 0.25 * m;
            mdst_q8_ref[(size_t)e] = 0.25 * mq;
        }
    }

    double f16_rel = 0.0, iu8_rel = 0.0, iu8_qref_rel = 0.0;
    for (int mode = 0; mode < 2; ++mode) {
        const bool use_iu8 = (mode == 1);
        std::vector<float> m_t1((size_t)(kTMax * kEmbd)), inj_t1((size_t)(kTMax * 4)), rs_t1((size_t)(kTMax * 4));
        std::vector<HostBlockQ8_1> q_t1((size_t)(kTMax * Spec::kEmbdSubBlocks));
        for (int t = 0; t < kTMax; ++t) {
            sim_hc_read<Spec>(use_iu8, 1,
                              &R[(size_t)t * (size_t)kD], gamma.data(), inj_w.data(),
                              wd_q.data(), wd_s.data(), wu_q.data(), wu_s.data(),
                              &m_t1[(size_t)t * (size_t)kEmbd], &q_t1[(size_t)t * (size_t)Spec::kEmbdSubBlocks],
                              &inj_t1[(size_t)t * 4], &rs_t1[(size_t)t * 4]);
        }

        // Check FP64 parity on token 0
        double num = 0.0, den = 0.0, num_q = 0.0, den_q = 0.0;
        for (int e = 0; e < kEmbd; ++e) {
            const double diff = (double)m_t1[(size_t)e] - mdst_ref[(size_t)e];
            num += diff * diff;
            den += mdst_ref[(size_t)e] * mdst_ref[(size_t)e];
            const double diff_q = (double)m_t1[(size_t)e] - mdst_q8_ref[(size_t)e];
            num_q += diff_q * diff_q;
            den_q += mdst_q8_ref[(size_t)e] * mdst_q8_ref[(size_t)e];
        }
        const double rel_l2   = std::sqrt(num / (den + 1e-18));
        const double rel_q_l2 = std::sqrt(num_q / (den_q + 1e-18));
        if (!use_iu8) {
            f16_rel = rel_l2;
            check(rel_l2 < 5e-4, "HC f16 rel_l2 < 5e-4");
        } else {
            iu8_rel = rel_l2;
            iu8_qref_rel = rel_q_l2;
            check(rel_q_l2 < 5e-5, "HC iu8 exact Q8-activation FP64 parity < 5e-5");
            check(rel_l2 < 1.5e-2, "HC iu8 end-to-end unquantized rel_l2 < 1.5e-2");
        }
        for (int s = 0; s < 4; ++s) {
            check(std::fabs((double)inj_t1[(size_t)s] - inj_ref[s]) < 1e-4, "HC inject FP64 parity");
        }

        // Verify 0-ULP bit-identity across T=1, T=16, T=64
        for (int T : {16, 64}) {
            std::vector<float> m_bt((size_t)(T * kEmbd)), inj_bt((size_t)(T * 4)), rs_bt((size_t)(T * 4));
            std::vector<HostBlockQ8_1> q_bt((size_t)(T * Spec::kEmbdSubBlocks));
            sim_hc_read<Spec>(use_iu8, T,
                              R.data(), gamma.data(), inj_w.data(),
                              wd_q.data(), wd_s.data(), wu_q.data(), wu_s.data(),
                              m_bt.data(), q_bt.data(), inj_bt.data(), rs_bt.data());
            int diffs = 0;
            for (size_t i = 0; i < m_bt.size(); ++i)
                if (f32_bits(m_bt[i]) != f32_bits(m_t1[i])) ++diffs;
            for (size_t i = 0; i < inj_bt.size(); ++i)
                if (f32_bits(inj_bt[i]) != f32_bits(inj_t1[i])) ++diffs;
            for (size_t i = 0; i < rs_bt.size(); ++i)
                if (f32_bits(rs_bt[i]) != f32_bits(rs_t1[i])) ++diffs;
            for (size_t i = 0; i < q_bt.size(); ++i)
                if (std::memcmp(&q_bt[i], &q_t1[i], sizeof(HostBlockQ8_1)) != 0) ++diffs;
            check(diffs == 0, "HC intra-mode 0-ULP bit-identity across T=1,16,64");
        }
    }
    check(f16_rel < iu8_rel, "Precision-safe FP16 WMMA HC strictly tighter than iu8 HC");
    std::printf("[PASS] Test 3b (%s): 4x HC f16 (rel=%.2e) & iu8 (qref=%.2e, raw=%.2e), 0 bit diffs T=1==16==64\n",
                name, f16_rel, iu8_qref_rel, iu8_rel);
}

static void test_fused_sublayers() {
    Rng rng(0x202612280002ull);
    constexpr int kTMax = 64;
    constexpr int K = 2048;
    constexpr int nb = K >> 5;
    std::vector<float> X((size_t)(kTMax * K));
    std::vector<HostBlockQ8_1> BQ((size_t)(kTMax * nb));
    for (int t = 0; t < kTMax; ++t) {
        for (int j = 0; j < K; ++j) X[(size_t)t * (size_t)K + (size_t)j] = rng.next_f32(-1.5f, 1.5f);
        for (int b = 0; b < nb; ++b) BQ[(size_t)t * (size_t)nb + (size_t)b] = make_bq8_1(&X[(size_t)t * (size_t)K + (size_t)(b * 32)]);
    }

    // 3a.1: Fused GDN qkv + gate + locked conv4_dot_exact + alpha/beta
    {
        constexpr int kQkvM = 128, kGateM = 64;
        const SynthI8Mat m_qkv  = build_synth_mat(10, kQkvM, K, rng);
        const SynthI8Mat m_gate = build_synth_mat(10, kGateM, K, rng);
        std::vector<float> qkv_t1((size_t)(kTMax * kQkvM)), gate_t1((size_t)(kTMax * kGateM));
        for (int t = 0; t < kTMax; ++t) {
            sim_v04_i8mat(m_qkv,  &BQ[(size_t)t * (size_t)nb], &X[(size_t)t * (size_t)K], &qkv_t1[(size_t)t * (size_t)kQkvM], 1);
            sim_v04_i8mat(m_gate, &BQ[(size_t)t * (size_t)nb], &X[(size_t)t * (size_t)K], &gate_t1[(size_t)t * (size_t)kGateM], 1);
        }
        // Locked conv4_dot_exact sequential T=1 vs batched T=16, T=64
        std::vector<float> cw((size_t)(kQkvM * 4)), h_init((size_t)(kQkvM * 4));
        for (auto& v : cw) v = rng.next_f32(-1.0f, 1.0f);
        for (auto& v : h_init) v = rng.next_f32(-1.0f, 1.0f);
        auto run_conv = [&](const float* qkv_in, int T, std::vector<float>& y_out, std::vector<float>& h_st) {
            h_st = h_init;
            y_out.assign((size_t)(T * kQkvM), 0.0f);
            for (int c = 0; c < kQkvM; ++c) {
                float h0 = h_st[(size_t)(c * 4 + 0)], h1 = h_st[(size_t)(c * 4 + 1)], h2 = h_st[(size_t)(c * 4 + 2)];
                for (int t = 0; t < T; ++t) {
                    const float x = qkv_in[(size_t)t * (size_t)kQkvM + (size_t)c];
                    const float s = host_conv4_dot_exact(cw[(size_t)(c * 4 + 0)], h0,
                                                         cw[(size_t)(c * 4 + 1)], h1,
                                                         cw[(size_t)(c * 4 + 2)], h2,
                                                         cw[(size_t)(c * 4 + 3)], x);
                    h0 = h1; h1 = h2; h2 = x;
                    y_out[(size_t)t * (size_t)kQkvM + (size_t)c] = silu_h(s);
                }
                h_st[(size_t)(c * 4 + 0)] = h0; h_st[(size_t)(c * 4 + 1)] = h1; h_st[(size_t)(c * 4 + 2)] = h2;
            }
        };
        std::vector<float> y_seq, h_seq;
        run_conv(qkv_t1.data(), kTMax, y_seq, h_seq);

        for (int T : {16, 64}) {
            std::vector<float> qkv_bt((size_t)(T * kQkvM)), gate_bt((size_t)(T * kGateM));
            sim_v04_i8mat(m_qkv,  BQ.data(), X.data(), qkv_bt.data(), T);
            sim_v04_i8mat(m_gate, BQ.data(), X.data(), gate_bt.data(), T);
            std::vector<float> y_bt, h_bt;
            run_conv(qkv_bt.data(), T, y_bt, h_bt);
            int diffs = 0;
            for (size_t i = 0; i < qkv_bt.size(); ++i)  if (f32_bits(qkv_bt[i])  != f32_bits(qkv_t1[i]))  ++diffs;
            for (size_t i = 0; i < gate_bt.size(); ++i) if (f32_bits(gate_bt[i]) != f32_bits(gate_t1[i])) ++diffs;
            for (size_t i = 0; i < y_bt.size(); ++i)    if (f32_bits(y_bt[i])    != f32_bits(y_seq[i]))   ++diffs;
            check(diffs == 0, "Fused GDN qkv+gate+conv 0-ULP T=1==16==64");
        }
    }

    // 3a.2: Fused QSA qg+k+v
    {
        constexpr int kQ = 128, kK = 64, kV = 64;
        const SynthI8Mat mq = build_synth_mat(4, kQ, K, rng);
        const SynthI8Mat mk = build_synth_mat(4, kK, K, rng);
        const SynthI8Mat mv = build_synth_mat(4, kV, K, rng);
        std::vector<float> q1((size_t)(kTMax * kQ)), k1((size_t)(kTMax * kK)), v1((size_t)(kTMax * kV));
        for (int t = 0; t < kTMax; ++t) {
            sim_v04_i8mat(mq, &BQ[(size_t)t * (size_t)nb], &X[(size_t)t * (size_t)K], &q1[(size_t)t * (size_t)kQ], 1);
            sim_v04_i8mat(mk, &BQ[(size_t)t * (size_t)nb], &X[(size_t)t * (size_t)K], &k1[(size_t)t * (size_t)kK], 1);
            sim_v04_i8mat(mv, &BQ[(size_t)t * (size_t)nb], &X[(size_t)t * (size_t)K], &v1[(size_t)t * (size_t)kV], 1);
        }
        for (int T : {16, 64}) {
            std::vector<float> qb((size_t)(T * kQ)), kb((size_t)(T * kK)), vb((size_t)(T * kV));
            sim_v04_i8mat(mq, BQ.data(), X.data(), qb.data(), T);
            sim_v04_i8mat(mk, BQ.data(), X.data(), kb.data(), T);
            sim_v04_i8mat(mv, BQ.data(), X.data(), vb.data(), T);
            int diffs = 0;
            for (size_t i = 0; i < qb.size(); ++i) if (f32_bits(qb[i]) != f32_bits(q1[i])) ++diffs;
            for (size_t i = 0; i < kb.size(); ++i) if (f32_bits(kb[i]) != f32_bits(k1[i])) ++diffs;
            for (size_t i = 0; i < vb.size(); ++i) if (f32_bits(vb[i]) != f32_bits(v1[i])) ++diffs;
            check(diffs == 0, "Fused QSA qkv 0-ULP T=1==16==64");
        }
    }

    // 3a.3: Fused Shared Gate + Up -> SwiGLU -> BlockQ8_1 (dm16 in {10, 4, 3})
    for (int dm16 : {10, 4, 3}) {
        constexpr int kShM = 64;
        const SynthI8Mat mg = build_synth_mat(dm16, kShM, K, rng);
        const SynthI8Mat mu = build_synth_mat(dm16, kShM, K, rng);
        auto run_sh = [&](int T, std::vector<float>& sh_h, std::vector<HostBlockQ8_1>& sh_q8) {
            std::vector<float> gv((size_t)(T * kShM)), uv((size_t)(T * kShM));
            sim_v04_i8mat(mg, BQ.data(), X.data(), gv.data(), T);
            sim_v04_i8mat(mu, BQ.data(), X.data(), uv.data(), T);
            sh_h.resize((size_t)(T * kShM));
            sh_q8.resize((size_t)(T * (kShM >> 5)));
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < kShM; ++r) {
                    const size_t idx = (size_t)t * (size_t)kShM + (size_t)r;
                    sh_h[idx] = silu_h(gv[idx]) * uv[idx];
                }
                for (int b = 0; b < (kShM >> 5); ++b) {
                    sh_q8[(size_t)t * (size_t)(kShM >> 5) + (size_t)b] =
                        make_bq8_1(&sh_h[(size_t)t * (size_t)kShM + (size_t)(b * 32)]);
                }
            }
        };
        std::vector<float> sh1((size_t)(kTMax * kShM));
        std::vector<HostBlockQ8_1> sq1((size_t)(kTMax * (kShM >> 5)));
        for (int t = 0; t < kTMax; ++t) {
            std::vector<float> gv(kShM), uv(kShM);
            sim_v04_i8mat(mg, &BQ[(size_t)t * (size_t)nb], &X[(size_t)t * (size_t)K], gv.data(), 1);
            sim_v04_i8mat(mu, &BQ[(size_t)t * (size_t)nb], &X[(size_t)t * (size_t)K], uv.data(), 1);
            for (int r = 0; r < kShM; ++r) sh1[(size_t)t * (size_t)kShM + (size_t)r] = silu_h(gv[(size_t)r]) * uv[(size_t)r];
            for (int b = 0; b < (kShM >> 5); ++b)
                sq1[(size_t)t * (size_t)(kShM >> 5) + (size_t)b] = make_bq8_1(&sh1[(size_t)t * (size_t)kShM + (size_t)(b * 32)]);
        }
        for (int T : {3, 4, 16, 64}) {
            std::vector<float> shb;
            std::vector<HostBlockQ8_1> sqb;
            run_sh(T, shb, sqb);
            int diffs = 0;
            for (size_t i = 0; i < shb.size(); ++i) if (f32_bits(shb[i]) != f32_bits(sh1[i])) ++diffs;
            for (size_t i = 0; i < sqb.size(); ++i) if (std::memcmp(&sqb[i], &sq1[i], sizeof(HostBlockQ8_1)) != 0) ++diffs;
            check(diffs == 0, "Fused Shared GU+SwiGLU+Q8 0-ULP T=1==3==4==16==64");
        }
    }
    std::printf("[PASS] Test 3a: Fused GDN qkv+gate+conv, QSA qkv, Shared GU+SwiGLU+Q8 (0 bit diffs T=1..64)\n");

    // 3b: 4x HC (both Qwen4_35B & QfnSpec, both f16 & iu8)
    test_hc_for_spec<gx::Qwen4_35B_TP2_Spec>("Qwen4_35B", 0x202612280003ull);
    test_hc_for_spec<gx::QfnSpec>("QfnSpec", 0x202612280004ull);
}

// ============================================================================
// Test 4: Head-Folded Wave32 WMMA QSA (GQA-8 & GQA-12, FP16 / INT8 / NVFP4,
//         Paged kv_page_slot Indirection, Dense + Sparse + Paired 2x8!)
// ============================================================================
struct HostPagedKv {
    static constexpr int HD = 256;
    int kv_mode = 1;       // 0=fp16, 1=int8, 2=nvfp4
    int n_cells = 0;
    int n_pages = 0;
    std::vector<int32_t> page_slot;   // non-identity permuted physical slots!

    // FP16 storage
    std::vector<uint16_t> kc, vc;
    // INT8 storage (paged physical slots)
    std::vector<int8_t> k8, v8;
    std::vector<uint16_t> ks, vs;     // [n_cells][4]
    // NVFP4 storage (paged physical slots: 128B codes + 20B scales)
    std::vector<uint8_t> k4, v4;
    std::vector<uint8_t> k4s, v4s;    // [n_cells][20] = 16 UE4M3 + 4B float gsc

    // Exact FP64 dequantized K & V [n_cells][256] for ground-truth reference
    std::vector<double> kf64, vf64;

    void build(int mode, int cells, Rng& rng) {
        kv_mode = mode;
        n_cells = cells;
        n_pages = (cells + 7) / 8;
        page_slot.resize((size_t)n_pages);
        std::iota(page_slot.begin(), page_slot.end(), 0);
        // Deterministic Fisher-Yates permutation so page_slot is strictly non-identity!
        for (int i = n_pages - 1; i > 0; --i) {
            const int j = rng.next_int(0, i);
            std::swap(page_slot[(size_t)i], page_slot[(size_t)j]);
        }
        kf64.assign((size_t)(cells * HD), 0.0);
        vf64.assign((size_t)(cells * HD), 0.0);

        if (mode == 0) {
            kc.resize((size_t)(cells * HD));
            vc.resize((size_t)(cells * HD));
            for (int c = 0; c < cells; ++c) {
                for (int d = 0; d < HD; ++d) {
                    const uint16_t kh = f32_to_f16(rng.next_f32(-1.5f, 1.5f));
                    const uint16_t vh = f32_to_f16(rng.next_f32(-1.5f, 1.5f));
                    kc[(size_t)(c * HD + d)] = kh;
                    vc[(size_t)(c * HD + d)] = vh;
                    kf64[(size_t)(c * HD + d)] = (double)gx::f16_to_f32(kh);
                    vf64[(size_t)(c * HD + d)] = (double)gx::f16_to_f32(vh);
                }
            }
        } else if (mode == 1) {
            k8.assign((size_t)(n_pages * 8 * HD), 0);
            v8.assign((size_t)(n_pages * 8 * HD), 0);
            ks.assign((size_t)(cells * 4), 0);
            vs.assign((size_t)(cells * 4), 0);
            for (int c = 0; c < cells; ++c) {
                const int phys = page_slot[(size_t)(c >> 3)] * 8 + (c & 7);
                for (int sg = 0; sg < 4; ++sg) {
                    const uint16_t ksh = f32_to_f16(rng.next_f32(0.005f, 0.03f));
                    const uint16_t vsh = f32_to_f16(rng.next_f32(0.005f, 0.03f));
                    ks[(size_t)(c * 4 + sg)] = ksh;
                    vs[(size_t)(c * 4 + sg)] = vsh;
                    const double ks_f = (double)gx::f16_to_f32(ksh);
                    const double vs_f = (double)gx::f16_to_f32(vsh);
                    for (int i = 0; i < 64; ++i) {
                        const int d = sg * 64 + i;
                        const int8_t kq = (int8_t)rng.next_int(-127, 127);
                        const int8_t vq = (int8_t)rng.next_int(-127, 127);
                        k8[(size_t)(phys * HD + d)] = kq;
                        v8[(size_t)(phys * HD + d)] = vq;
                        kf64[(size_t)(c * HD + d)] = ks_f * (double)kq;
                        vf64[(size_t)(c * HD + d)] = vs_f * (double)vq;
                    }
                }
            }
        } else {
            k4.assign((size_t)(n_pages * 8 * 128), 0);
            v4.assign((size_t)(n_pages * 8 * 128), 0);
            k4s.assign((size_t)(cells * 20), 0);
            v4s.assign((size_t)(cells * 20), 0);
            auto pack_vec = [&](const std::vector<float>& src, uint8_t* codes, uint8_t* sp, double* dst64) {
                float cmax = 0.0f;
                for (int d = 0; d < HD; ++d) cmax = std::fmax(cmax, std::fabs(src[(size_t)d]));
                const float gsc = (cmax > 0.0f) ? (cmax / (6.0f * 448.0f)) : 0.0f;
                std::memcpy(sp + 16, &gsc, 4);
                const float inv_g = (gsc > 0.0f) ? (1.0f / gsc) : 0.0f;
                for (int g = 0; g < 16; ++g) {
                    float gmax = 0.0f;
                    for (int i = 0; i < 16; ++i) gmax = std::fmax(gmax, std::fabs(src[(size_t)(g * 16 + i)]));
                    const uint8_t bs = host_f32_to_ue4m3((gmax / 6.0f) * inv_g);
                    sp[g] = bs;
                    const float eff = gsc * host_ue4m3_to_f32(bs);
                    const float inv_e = (eff > 0.0f) ? (1.0f / eff) : 0.0f;
                    for (int i = 0; i < 8; ++i) {
                        const uint8_t q0 = host_f32_to_e2m1(src[(size_t)(g * 16 + 2 * i + 0)] * inv_e);
                        const uint8_t q1 = host_f32_to_e2m1(src[(size_t)(g * 16 + 2 * i + 1)] * inv_e);
                        codes[g * 8 + i] = (uint8_t)(q0 | (q1 << 4));
                        dst64[g * 16 + 2 * i + 0] = (double)eff * (double)host_e2m1_to_f32(q0);
                        dst64[g * 16 + 2 * i + 1] = (double)eff * (double)host_e2m1_to_f32(q1);
                    }
                }
            };
            std::vector<float> tmp_k(HD), tmp_v(HD);
            for (int c = 0; c < cells; ++c) {
                const int phys = page_slot[(size_t)(c >> 3)] * 8 + (c & 7);
                for (int d = 0; d < HD; ++d) {
                    tmp_k[(size_t)d] = rng.next_f32(-1.5f, 1.5f);
                    tmp_v[(size_t)d] = rng.next_f32(-1.5f, 1.5f);
                }
                pack_vec(tmp_k, &k4[(size_t)(phys * 128)], &k4s[(size_t)(c * 20)], &kf64[(size_t)(c * HD)]);
                pack_vec(tmp_v, &v4[(size_t)(phys * 128)], &v4s[(size_t)(c * 20)], &vf64[(size_t)(c * HD)]);
            }
        }
    }

    int phys_cell(int pos) const { return page_slot[(size_t)(pos >> 3)] * 8 + (pos & 7); }

    float kv4_eff_sc(const uint8_t* sp, int grp16) const {
        float gsc = 0.0f;
        std::memcpy(&gsc, sp + 16, 4);
        return gsc * host_ue4m3_to_f32(sp[grp16]);
    }
};

// Exact host model of `k_v04_qsa_gqa_wmma` (single-token full-group GQA-8/12) + `k_qsa_attn_merge_s50`
static void sim_qsa_gqa_wmma(int KGR, const HostPagedKv& kv, int T,
                             const float* qg_t, const int* pos_t,
                             const int* sel_base, const int* nsel_t, int sel_stride,
                             float* attn_o_t) {
    constexpr int HD = 256;
    constexpr int kSplits = gx::v04::w2::kV04QsaSplits;
    const int kQLoc = KGR * 2 * HD;
    const int kOutLoc = KGR * HD;
    std::vector<float> part((size_t)T * (size_t)KGR * (size_t)kSplits * (size_t)(2 + HD), 0.0f);

    for (int t = 0; t < T; ++t) {
        const float* qg = qg_t + (size_t)t * (size_t)kQLoc;
        const int nsel = (nsel_t != nullptr) ? nsel_t[t] : -1;
        const bool sparse = (nsel > 0);
        const int n = sparse ? nsel : (pos_t[t] + 1);
        const int* sel = sparse ? (sel_base + (size_t)t * (size_t)sel_stride) : nullptr;
        const int span = (n + kSplits - 1) / kSplits;
        const int n_act = (span > 0) ? ((n + span - 1) / span) : 0;

        float smQ[16][HD] = {};
        for (int h = 0; h < KGR; ++h)
            for (int d = 0; d < HD; ++d)
                smQ[h][d] = clamp_f16(qg[(size_t)h * (2 * HD) + (size_t)d]);

        for (int si = 0; si < kSplits; ++si) {
            if (si >= n_act) {
                for (int h = 0; h < KGR; ++h) {
                    float* p = &part[((size_t)t * (size_t)KGR + (size_t)h) * (size_t)kSplits * (2 + HD) +
                                     (size_t)si * (2 + HD)];
                    p[0] = -1e30f; p[1] = 0.0f;
                    std::memset(p + 2, 0, HD * sizeof(float));
                }
                continue;
            }
            const int s0 = si * span;
            const int s1 = std::min(n, s0 + span);
            float sm_m[16], sm_l[16] = {};
            for (int h = 0; h < 16; ++h) sm_m[h] = -1e30f;
            float accO[16][HD] = {};

            for (int t0 = s0; t0 < s1; t0 += 128) {
                const int cnt128 = std::min(128, s1 - t0);
                int cells[128] = {};
                for (int j = 0; j < cnt128; ++j) cells[j] = sparse ? sel[t0 + j] : (t0 + j);

                // Step 1: Q @ K^T via 16x16x16 FP16 WMMA with exact FP32 K scale fma
                float S[16][128] = {};
                for (int ksub = 0; ksub < 8; ++ksub) {
                    float s_sub[16][16] = {};
                    if (kv.kv_mode == 2) {
                        for (int kg = 0; kg < 16; ++kg) {
                            float aq[16][16], bk[16][16] = {};
                            for (int h = 0; h < 16; ++h)
                                for (int d = 0; d < 16; ++d) aq[h][d] = smQ[h][kg * 16 + d];
                            float ksc[16] = {};
                            for (int j = 0; j < 16; ++j) {
                                const int jj = ksub * 16 + j;
                                if (jj < cnt128) {
                                    const int cell = cells[jj];
                                    const int phys = kv.phys_cell(cell);
                                    const uint8_t* kp = &kv.k4[(size_t)(phys * 128 + kg * 8)];
                                    for (int i = 0; i < 8; ++i) {
                                        bk[j][2 * i + 0] = host_e2m1_to_f32(kp[i] & 0xFu);
                                        bk[j][2 * i + 1] = host_e2m1_to_f32(kp[i] >> 4);
                                    }
                                    ksc[j] = kv.kv4_eff_sc(&kv.k4s[(size_t)(cell * 20)], kg);
                                }
                            }
                            float g_acc[16][16] = {};
                            sim_wmma_f16_16x16x16(aq, bk, g_acc);
                            for (int h = 0; h < 16; ++h)
                                for (int j = 0; j < 16; ++j)
                                    s_sub[h][j] = std::fma(g_acc[h][j], ksc[j], s_sub[h][j]);
                        }
                    } else if (kv.kv_mode == 1) {
                        float half_acc[2][16][16] = {};
                        for (int wd = 0; wd < 2; ++wd) {
                            for (int sg_i = 0; sg_i < 2; ++sg_i) {
                                const int sg = wd * 2 + sg_i;
                                float ksc[16] = {};
                                for (int j = 0; j < 16; ++j) {
                                    const int jj = ksub * 16 + j;
                                    if (jj < cnt128) ksc[j] = gx::f16_to_f32(kv.ks[(size_t)(cells[jj] * 4 + sg)]);
                                }
                                float g_acc[16][16] = {};
                                for (int sub = 0; sub < 4; ++sub) {
                                    const int kg = sg * 4 + sub;
                                    float aq[16][16], bk[16][16] = {};
                                    for (int h = 0; h < 16; ++h)
                                        for (int d = 0; d < 16; ++d) aq[h][d] = smQ[h][kg * 16 + d];
                                    for (int j = 0; j < 16; ++j) {
                                        const int jj = ksub * 16 + j;
                                        if (jj < cnt128) {
                                            const int phys = kv.phys_cell(cells[jj]);
                                            for (int d = 0; d < 16; ++d)
                                                bk[j][d] = (float)kv.k8[(size_t)(phys * HD + kg * 16 + d)];
                                        }
                                    }
                                    sim_wmma_f16_16x16x16(aq, bk, g_acc);
                                }
                                for (int h = 0; h < 16; ++h)
                                    for (int j = 0; j < 16; ++j)
                                        half_acc[wd][h][j] = std::fma(g_acc[h][j], ksc[j], half_acc[wd][h][j]);
                            }
                        }
                        for (int h = 0; h < 16; ++h)
                            for (int j = 0; j < 16; ++j)
                                s_sub[h][j] = half_acc[0][h][j] + half_acc[1][h][j];
                    } else {
                        for (int kg = 0; kg < 16; ++kg) {
                            float aq[16][16], bk[16][16] = {};
                            for (int h = 0; h < 16; ++h)
                                for (int d = 0; d < 16; ++d) aq[h][d] = smQ[h][kg * 16 + d];
                            for (int j = 0; j < 16; ++j) {
                                const int jj = ksub * 16 + j;
                                if (jj < cnt128) {
                                    for (int d = 0; d < 16; ++d)
                                        bk[j][d] = gx::f16_to_f32(kv.kc[(size_t)(cells[jj] * HD + kg * 16 + d)]);
                                }
                            }
                            sim_wmma_f16_16x16x16(aq, bk, s_sub);
                        }
                    }
                    for (int h = 0; h < 16; ++h)
                        for (int j = 0; j < 16; ++j)
                            S[h][ksub * 16 + j] = (h < KGR && ksub * 16 + j < cnt128) ? (s_sub[h][j] * 0.0625f) : -1e30f;
                }

                // Step 2: Separate w_max / w_sum online softmax
                float w_max[8][16], w_sum[8][16];
                for (int w = 0; w < 8; ++w) {
                    for (int h = 0; h < 16; ++h) {
                        float mx = -1e30f;
                        for (int j = 0; j < 16; ++j) mx = std::fmax(mx, S[h][w * 16 + j]);
                        w_max[w][h] = mx;
                    }
                }
                float mnew[16], alpha[16];
                for (int h = 0; h < 16; ++h) {
                    const float tmax = std::fmax(
                        std::fmax(std::fmax(w_max[0][h], w_max[1][h]), std::fmax(w_max[2][h], w_max[3][h])),
                        std::fmax(std::fmax(w_max[4][h], w_max[5][h]), std::fmax(w_max[6][h], w_max[7][h])));
                    mnew[h]  = std::fmax(sm_m[h], tmax);
                    alpha[h] = (t0 == s0 || h >= KGR) ? 0.0f : std::exp(sm_m[h] - mnew[h]);
                }
                float P[8][16][16] = {};
                for (int w = 0; w < 8; ++w) {
                    for (int h = 0; h < 16; ++h) {
                        float rs[16];
                        for (int j = 0; j < 16; ++j) {
                            const float e = (h < KGR && w * 16 + j < cnt128) ? std::exp(S[h][w * 16 + j] - mnew[h]) : 0.0f;
                            P[w][h][j] = f16_round(e);
                            rs[j] = e;
                        }
                        // Exact shfl_xor(8,4,2,1) sum
                        for (int off = 8; off > 0; off >>= 1)
                            for (int j = 0; j < off; ++j) rs[j] += rs[j + off];
                        w_sum[w][h] = rs[0];
                    }
                }
                if (t0 > s0) {
                    for (int h = 0; h < 16; ++h)
                        for (int d = 0; d < HD; ++d) accO[h][d] *= alpha[h];
                }
                for (int h = 0; h < 16; ++h) {
                    float ls[8];
                    for (int w = 0; w < 8; ++w) ls[w] = w_sum[w][h];
                    sm_m[h] = mnew[h];
                    sm_l[h] = sm_l[h] * alpha[h] + host_tree8(ls);
                }

                // Step 3: P @ V via 16x16x16 FP16 WMMA
                const int nsub = (cnt128 + 15) >> 4;
                for (int s = 0; s < nsub; ++s) {
                    for (int dt = 0; dt < 16; ++dt) {
                        float bv[16][16] = {};  // B[col_d][k_key]
                        for (int j = 0; j < 16; ++j) {
                            const int jj = s * 16 + j;
                            if (jj < cnt128) {
                                const int cell = cells[jj];
                                if (kv.kv_mode == 2) {
                                    const int phys = kv.phys_cell(cell);
                                    const float sc = kv.kv4_eff_sc(&kv.v4s[(size_t)(cell * 20)], dt);
                                    const uint8_t* vp = &kv.v4[(size_t)(phys * 128 + dt * 8)];
                                    for (int i = 0; i < 8; ++i) {
                                        bv[2 * i + 0][j] = f16_round(sc * host_e2m1_to_f32(vp[i] & 0xFu));
                                        bv[2 * i + 1][j] = f16_round(sc * host_e2m1_to_f32(vp[i] >> 4));
                                    }
                                } else if (kv.kv_mode == 1) {
                                    const int phys = kv.phys_cell(cell);
                                    const float sc = gx::f16_to_f32(kv.vs[(size_t)(cell * 4 + (dt >> 2))]);
                                    for (int d = 0; d < 16; ++d)
                                        bv[d][j] = f16_round(sc * (float)kv.v8[(size_t)(phys * HD + dt * 16 + d)]);
                                } else {
                                    for (int d = 0; d < 16; ++d)
                                        bv[d][j] = gx::f16_to_f32(kv.vc[(size_t)(cell * HD + dt * 16 + d)]);
                                }
                            }
                        }
                        float out_tile[16][16];
                        for (int h = 0; h < 16; ++h)
                            for (int d = 0; d < 16; ++d) out_tile[h][d] = accO[h][dt * 16 + d];
                        sim_wmma_f16_16x16x16(P[s], bv, out_tile);
                        for (int h = 0; h < 16; ++h)
                            for (int d = 0; d < 16; ++d) accO[h][dt * 16 + d] = out_tile[h][d];
                    }
                }
            }

            for (int h = 0; h < KGR; ++h) {
                float* p = &part[((size_t)t * (size_t)KGR + (size_t)h) * (size_t)kSplits * (2 + HD) +
                                 (size_t)si * (2 + HD)];
                p[0] = sm_m[h];
                p[1] = sm_l[h];
                for (int d = 0; d < HD; ++d) p[2 + d] = accO[h][d];
            }
        }
    }

    // Exact k_qsa_attn_merge_s50
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < KGR; ++h) {
            const float* base = &part[((size_t)t * (size_t)KGR + (size_t)h) * (size_t)kSplits * (2 + HD)];
            float m = -1e30f;
            for (int s = 0; s < kSplits; ++s) m = std::fmax(m, base[(size_t)s * (2 + HD)]);
            const float* q = qg_t + (size_t)t * (size_t)kQLoc + (size_t)h * (2 * HD);
            for (int d = 0; d < HD; ++d) {
                float acc = 0.0f, l = 0.0f;
                for (int s = 0; s < kSplits; ++s) {
                    const float* p = base + (size_t)s * (2 + HD);
                    const float wgt = std::exp(p[0] - m);
                    l   = std::fma(wgt, p[1], l);
                    acc = std::fma(wgt, p[2 + d], acc);
                }
                attn_o_t[(size_t)t * (size_t)kOutLoc + (size_t)(h * HD + d)] = (acc / l) * sigm_h(q[HD + d]);
            }
        }
    }
}

// Exact host model of `k_v04_qsa_pair_wmma` (2 tokens x 8 heads = 16 active WMMA rows) + merge
static void sim_qsa_pair_wmma(const HostPagedKv& kv, int T,
                              const float* qg_t, const int* pos_t,
                              const int* sel_base, const int* nsel_t, int sel_stride,
                              float* attn_o_t) {
    constexpr int KGR = 8, HD = 256;
    constexpr int kSplits = gx::v04::w2::kV04QsaSplits;
    const int kQLoc = KGR * 2 * HD;
    const int kOutLoc = KGR * HD;
    std::vector<float> part((size_t)T * (size_t)KGR * (size_t)kSplits * (size_t)(2 + HD), 0.0f);

    for (int pi = 0; pi < (T + 1) / 2; ++pi) {
        const int ta = 2 * pi, tb = ta + 1;
        const bool has_b = (tb < T);
        const int pos_a = pos_t[ta];
        const int pos_b = has_b ? pos_t[tb] : pos_a;
        const int nsel_a = (nsel_t != nullptr) ? nsel_t[ta] : -1;
        const int nsel_b = (has_b && nsel_t != nullptr) ? nsel_t[tb] : -1;
        const bool sp_a = (nsel_a > 0), sp_b = (has_b && nsel_b > 0), any_sp = sp_a || sp_b;
        const int* sel_a = sp_a ? (sel_base + (size_t)ta * (size_t)sel_stride) : nullptr;
        const int* sel_b = sp_b ? (sel_base + (size_t)tb * (size_t)sel_stride) : nullptr;

        const int n_a = sp_a ? nsel_a : (pos_a + 1);
        const int n_b = has_b ? (sp_b ? nsel_b : (pos_b + 1)) : 0;
        const int n_max = std::max(n_a, n_b);
        const int span_d = (n_max + kSplits - 1) / kSplits;
        const int span_a = (n_a + kSplits - 1) / kSplits;
        const int span_b = has_b ? ((n_b + kSplits - 1) / kSplits) : 0;

        float smQ[16][HD] = {};
        const float* qA = qg_t + (size_t)ta * (size_t)kQLoc;
        const float* qB = has_b ? (qg_t + (size_t)tb * (size_t)kQLoc) : nullptr;
        for (int h = 0; h < KGR; ++h) {
            for (int d = 0; d < HD; ++d) {
                smQ[h][d] = clamp_f16(qA[(size_t)h * (2 * HD) + (size_t)d]);
                smQ[KGR + h][d] = has_b ? clamp_f16(qB[(size_t)h * (2 * HD) + (size_t)d]) : 0.0f;
            }
        }

        for (int si = 0; si < kSplits; ++si) {
            const int s0_d = si * span_d, s1_d = std::min(n_max, s0_d + span_d);
            const int s0_a = si * span_a, s1_a = std::min(n_a, s0_a + span_a);
            const int s0_b = has_b ? (si * span_b) : 0, s1_b = has_b ? std::min(n_b, s0_b + span_b) : 0;
            const bool active_split = any_sp ? ((s0_a < s1_a) || (s0_b < s1_b)) : (s0_d < s1_d);
            if (!active_split) {
                for (int h = 0; h < KGR; ++h) {
                    float* pa = &part[((size_t)ta * (size_t)KGR + (size_t)h) * (size_t)kSplits * (2 + HD) +
                                      (size_t)si * (2 + HD)];
                    pa[0] = -1e30f; pa[1] = 0.0f;
                    if (has_b) {
                        float* pb = &part[((size_t)tb * (size_t)KGR + (size_t)h) * (size_t)kSplits * (2 + HD) +
                                          (size_t)si * (2 + HD)];
                        pb[0] = -1e30f; pb[1] = 0.0f;
                    }
                }
                continue;
            }

            float sm_m[16], sm_l[16] = {};
            for (int r = 0; r < 16; ++r) sm_m[r] = -1e30f;
            float accO[16][HD] = {};
            int dense_t0 = s0_d, ia = s0_a, ib = s0_b;
            bool is_first = true;

            while (true) {
                int cells[128] = {};
                uint8_t fl[128] = {};
                int cnt128 = 0;
                if (!any_sp) {
                    if (dense_t0 >= s1_d) break;
                    cnt128 = std::min(128, s1_d - dense_t0);
                    for (int j = 0; j < cnt128; ++j) {
                        const int idx = dense_t0 + j;
                        cells[j] = idx;
                        fl[j] = (uint8_t)((idx <= pos_a ? 1u : 0u) | ((has_b && idx <= pos_b) ? 2u : 0u));
                    }
                    dense_t0 += cnt128;
                } else {
                    while (cnt128 < 128 && (ia < s1_a || ib < s1_b)) {
                        const int ca = (ia < s1_a) ? (sp_a ? sel_a[ia] : ia) : 0x7FFFFFFF;
                        const int cb = (ib < s1_b) ? (sp_b ? sel_b[ib] : ib) : 0x7FFFFFFF;
                        if (ca == cb)      { cells[cnt128] = ca; fl[cnt128] = 3u; ++ia; ++ib; }
                        else if (ca < cb)  { cells[cnt128] = ca; fl[cnt128] = 1u; ++ia; }
                        else               { cells[cnt128] = cb; fl[cnt128] = 2u; ++ib; }
                        ++cnt128;
                    }
                    if (cnt128 <= 0) break;
                }

                float S[16][128] = {};
                for (int ksub = 0; ksub < 8; ++ksub) {
                    float s_sub[16][16] = {};
                    if (kv.kv_mode == 2) {
                        for (int kg = 0; kg < 16; ++kg) {
                            float aq[16][16], bk[16][16] = {};
                            for (int r = 0; r < 16; ++r)
                                for (int d = 0; d < 16; ++d) aq[r][d] = smQ[r][kg * 16 + d];
                            float ksc[16] = {};
                            for (int j = 0; j < 16; ++j) {
                                const int jj = ksub * 16 + j;
                                if (jj < cnt128) {
                                    const int cell = cells[jj], phys = kv.phys_cell(cell);
                                    const uint8_t* kp = &kv.k4[(size_t)(phys * 128 + kg * 8)];
                                    for (int i = 0; i < 8; ++i) {
                                        bk[j][2 * i + 0] = host_e2m1_to_f32(kp[i] & 0xFu);
                                        bk[j][2 * i + 1] = host_e2m1_to_f32(kp[i] >> 4);
                                    }
                                    ksc[j] = kv.kv4_eff_sc(&kv.k4s[(size_t)(cell * 20)], kg);
                                }
                            }
                            float g_acc[16][16] = {};
                            sim_wmma_f16_16x16x16(aq, bk, g_acc);
                            for (int r = 0; r < 16; ++r)
                                for (int j = 0; j < 16; ++j)
                                    s_sub[r][j] = std::fma(g_acc[r][j], ksc[j], s_sub[r][j]);
                        }
                    } else if (kv.kv_mode == 1) {
                        float half_acc[2][16][16] = {};
                        for (int wd = 0; wd < 2; ++wd) {
                            for (int sg_i = 0; sg_i < 2; ++sg_i) {
                                const int sg = wd * 2 + sg_i;
                                float ksc[16] = {};
                                for (int j = 0; j < 16; ++j) {
                                    const int jj = ksub * 16 + j;
                                    if (jj < cnt128) ksc[j] = gx::f16_to_f32(kv.ks[(size_t)(cells[jj] * 4 + sg)]);
                                }
                                float g_acc[16][16] = {};
                                for (int sub = 0; sub < 4; ++sub) {
                                    const int kg = sg * 4 + sub;
                                    float aq[16][16], bk[16][16] = {};
                                    for (int r = 0; r < 16; ++r)
                                        for (int d = 0; d < 16; ++d) aq[r][d] = smQ[r][kg * 16 + d];
                                    for (int j = 0; j < 16; ++j) {
                                        const int jj = ksub * 16 + j;
                                        if (jj < cnt128) {
                                            const int phys = kv.phys_cell(cells[jj]);
                                            for (int d = 0; d < 16; ++d)
                                                bk[j][d] = (float)kv.k8[(size_t)(phys * HD + kg * 16 + d)];
                                        }
                                    }
                                    sim_wmma_f16_16x16x16(aq, bk, g_acc);
                                }
                                for (int r = 0; r < 16; ++r)
                                    for (int j = 0; j < 16; ++j)
                                        half_acc[wd][r][j] = std::fma(g_acc[r][j], ksc[j], half_acc[wd][r][j]);
                            }
                        }
                        for (int r = 0; r < 16; ++r)
                            for (int j = 0; j < 16; ++j) s_sub[r][j] = half_acc[0][r][j] + half_acc[1][r][j];
                    } else {
                        for (int kg = 0; kg < 16; ++kg) {
                            float aq[16][16], bk[16][16] = {};
                            for (int r = 0; r < 16; ++r)
                                for (int d = 0; d < 16; ++d) aq[r][d] = smQ[r][kg * 16 + d];
                            for (int j = 0; j < 16; ++j) {
                                const int jj = ksub * 16 + j;
                                if (jj < cnt128) {
                                    for (int d = 0; d < 16; ++d)
                                        bk[j][d] = gx::f16_to_f32(kv.kc[(size_t)(cells[jj] * HD + kg * 16 + d)]);
                                }
                            }
                            sim_wmma_f16_16x16x16(aq, bk, s_sub);
                        }
                    }
                    for (int r = 0; r < 16; ++r) {
                        const bool row_on = (r < KGR) || has_b;
                        const uint8_t qbit = (r < KGR) ? 1u : 2u;
                        for (int j = 0; j < 16; ++j) {
                            const int jj = ksub * 16 + j;
                            S[r][jj] = (row_on && jj < cnt128 && (fl[jj] & qbit) != 0u) ? (s_sub[r][j] * 0.0625f) : -1e30f;
                        }
                    }
                }

                float w_max[8][16], w_sum[8][16];
                for (int w = 0; w < 8; ++w)
                    for (int r = 0; r < 16; ++r) {
                        float mx = -1e30f;
                        for (int j = 0; j < 16; ++j) mx = std::fmax(mx, S[r][w * 16 + j]);
                        w_max[w][r] = mx;
                    }
                float mnew[16], alpha[16];
                for (int r = 0; r < 16; ++r) {
                    const float tmax = std::fmax(
                        std::fmax(std::fmax(w_max[0][r], w_max[1][r]), std::fmax(w_max[2][r], w_max[3][r])),
                        std::fmax(std::fmax(w_max[4][r], w_max[5][r]), std::fmax(w_max[6][r], w_max[7][r])));
                    mnew[r] = std::fmax(sm_m[r], tmax);
                    const bool row_on = (r < KGR) || has_b;
                    alpha[r] = (is_first || !row_on || sm_m[r] <= -1e29f) ? 0.0f : std::exp(sm_m[r] - mnew[r]);
                }
                float P[8][16][16] = {};
                for (int w = 0; w < 8; ++w)
                    for (int r = 0; r < 16; ++r) {
                        float rs[16];
                        for (int j = 0; j < 16; ++j) {
                            const float e = (S[r][w * 16 + j] > -1e29f) ? std::exp(S[r][w * 16 + j] - mnew[r]) : 0.0f;
                            P[w][r][j] = f16_round(e);
                            rs[j] = e;
                        }
                        for (int off = 8; off > 0; off >>= 1)
                            for (int j = 0; j < off; ++j) rs[j] += rs[j + off];
                        w_sum[w][r] = rs[0];
                    }
                if (!is_first) {
                    for (int r = 0; r < 16; ++r)
                        for (int d = 0; d < HD; ++d) accO[r][d] *= alpha[r];
                }
                for (int r = 0; r < 16; ++r) {
                    float ls[8];
                    for (int w = 0; w < 8; ++w) ls[w] = w_sum[w][r];
                    sm_m[r] = mnew[r];
                    sm_l[r] = sm_l[r] * alpha[r] + host_tree8(ls);
                }
                is_first = false;

                const int nsub = (cnt128 + 15) >> 4;
                for (int s = 0; s < nsub; ++s) {
                    for (int dt = 0; dt < 16; ++dt) {
                        float bv[16][16] = {};
                        for (int j = 0; j < 16; ++j) {
                            const int jj = s * 16 + j;
                            if (jj < cnt128) {
                                const int cell = cells[jj];
                                if (kv.kv_mode == 2) {
                                    const int phys = kv.phys_cell(cell);
                                    const float sc = kv.kv4_eff_sc(&kv.v4s[(size_t)(cell * 20)], dt);
                                    const uint8_t* vp = &kv.v4[(size_t)(phys * 128 + dt * 8)];
                                    for (int i = 0; i < 8; ++i) {
                                        bv[2 * i + 0][j] = f16_round(sc * host_e2m1_to_f32(vp[i] & 0xFu));
                                        bv[2 * i + 1][j] = f16_round(sc * host_e2m1_to_f32(vp[i] >> 4));
                                    }
                                } else if (kv.kv_mode == 1) {
                                    const int phys = kv.phys_cell(cell);
                                    const float sc = gx::f16_to_f32(kv.vs[(size_t)(cell * 4 + (dt >> 2))]);
                                    for (int d = 0; d < 16; ++d)
                                        bv[d][j] = f16_round(sc * (float)kv.v8[(size_t)(phys * HD + dt * 16 + d)]);
                                } else {
                                    for (int d = 0; d < 16; ++d)
                                        bv[d][j] = gx::f16_to_f32(kv.vc[(size_t)(cell * HD + dt * 16 + d)]);
                                }
                            }
                        }
                        float out_tile[16][16];
                        for (int r = 0; r < 16; ++r)
                            for (int d = 0; d < 16; ++d) out_tile[r][d] = accO[r][dt * 16 + d];
                        sim_wmma_f16_16x16x16(P[s], bv, out_tile);
                        for (int r = 0; r < 16; ++r)
                            for (int d = 0; d < 16; ++d) accO[r][dt * 16 + d] = out_tile[r][d];
                    }
                }
            }

            for (int r = 0; r < 16; ++r) {
                if (r < KGR) {
                    float* pa = &part[((size_t)ta * (size_t)KGR + (size_t)r) * (size_t)kSplits * (2 + HD) +
                                      (size_t)si * (2 + HD)];
                    pa[0] = sm_m[r]; pa[1] = sm_l[r];
                    for (int d = 0; d < HD; ++d) pa[2 + d] = accO[r][d];
                } else if (has_b) {
                    const int hb = r - KGR;
                    float* pb = &part[((size_t)tb * (size_t)KGR + (size_t)hb) * (size_t)kSplits * (2 + HD) +
                                      (size_t)si * (2 + HD)];
                    pb[0] = sm_m[r]; pb[1] = sm_l[r];
                    for (int d = 0; d < HD; ++d) pb[2 + d] = accO[r][d];
                }
            }
        }
    }

    // Exact k_qsa_attn_merge_s50
    for (int t = 0; t < T; ++t) {
        for (int h = 0; h < KGR; ++h) {
            const float* base = &part[((size_t)t * (size_t)KGR + (size_t)h) * (size_t)kSplits * (2 + HD)];
            float m = -1e30f;
            for (int s = 0; s < kSplits; ++s) m = std::fmax(m, base[(size_t)s * (2 + HD)]);
            const float* q = qg_t + (size_t)t * (size_t)kQLoc + (size_t)h * (2 * HD);
            for (int d = 0; d < HD; ++d) {
                float acc = 0.0f, l = 0.0f;
                for (int s = 0; s < kSplits; ++s) {
                    const float* p = base + (size_t)s * (2 + HD);
                    const float wgt = std::exp(p[0] - m);
                    l   = std::fma(wgt, p[1], l);
                    acc = std::fma(wgt, p[2 + d], acc);
                }
                attn_o_t[(size_t)t * (size_t)kOutLoc + (size_t)(h * HD + d)] = (acc / l) * sigm_h(q[HD + d]);
            }
        }
    }
}

static void ref_qsa_fp64(int KGR, const HostPagedKv& kv, const float* qg,
                         const int* cells, int n, double* out) {
    constexpr int HD = 256;
    for (int h = 0; h < KGR; ++h) {
        const float* q = qg + (size_t)h * (2 * HD);
        std::vector<double> sc((size_t)n);
        double mx = -1e300;
        for (int i = 0; i < n; ++i) {
            const int cell = cells[i];
            double dot = 0.0;
            for (int d = 0; d < HD; ++d)
                dot += (double)q[d] * kv.kf64[(size_t)(cell * HD + d)];
            sc[(size_t)i] = dot * 0.0625;
            if (sc[(size_t)i] > mx) mx = sc[(size_t)i];
        }
        double sum = 0.0;
        for (int i = 0; i < n; ++i) {
            sc[(size_t)i] = std::exp(sc[(size_t)i] - mx);
            sum += sc[(size_t)i];
        }
        for (int d = 0; d < HD; ++d) {
            double acc = 0.0;
            for (int i = 0; i < n; ++i)
                acc += sc[(size_t)i] * kv.vf64[(size_t)(cells[i] * HD + d)];
            out[(size_t)(h * HD + d)] = (acc / sum) * (1.0 / (1.0 + std::exp(-(double)q[HD + d])));
        }
    }
}

static void test_qsa_wmma() {
    Rng rng(0x202612280005ull);
    constexpr int HD = 256;
    constexpr int kTMax = 64;
    constexpr int kCells = 2400;
    constexpr int kSelStride = 2051;

    double worst_fp64_err = 0.0;
    double worst_pair_dense_err = 0.0;
    double worst_pair_sparse_err = 0.0;

    for (int KGR : {8, 12}) {
        const int max_mode = (KGR == 8) ? 2 : 1;  // 35B: fp16, int8, nvfp4; QFN: fp16, int8
        for (int kv_mode = 0; kv_mode <= max_mode; ++kv_mode) {
            HostPagedKv kv;
            kv.build(kv_mode, kCells, rng);

            std::vector<float> qg_t((size_t)(kTMax * KGR * 2 * HD));
            for (auto& v : qg_t) v = rng.next_f32(-1.2f, 1.2f);

            // --- Case A: Dense causal prefix (pos = 180 + t < 2051) across T=1, 16, 64 ---
            std::vector<int> pos_dense((size_t)kTMax);
            for (int t = 0; t < kTMax; ++t) pos_dense[(size_t)t] = 180 + t;

            std::vector<float> o_t1((size_t)(kTMax * KGR * HD));
            for (int t = 0; t < kTMax; ++t) {
                sim_qsa_gqa_wmma(KGR, kv, 1, &qg_t[(size_t)t * (size_t)(KGR * 2 * HD)],
                                 &pos_dense[(size_t)t], nullptr, nullptr, 0,
                                 &o_t1[(size_t)t * (size_t)(KGR * HD)]);
            }

            // FP64 ground truth on token 0
            {
                std::vector<int> dense_cells((size_t)(pos_dense[0] + 1));
                std::iota(dense_cells.begin(), dense_cells.end(), 0);
                std::vector<double> ref((size_t)(KGR * HD));
                ref_qsa_fp64(KGR, kv, qg_t.data(), dense_cells.data(), (int)dense_cells.size(), ref.data());
                for (int i = 0; i < KGR * HD; ++i) {
                    const double err = std::fabs((double)o_t1[(size_t)i] - ref[(size_t)i]);
                    if (err > worst_fp64_err) worst_fp64_err = err;
                    check(err < 2e-3, "QSA dense FP64 parity");
                }
            }

            for (int T : {16, 64}) {
                std::vector<float> o_bt((size_t)(T * KGR * HD));
                sim_qsa_gqa_wmma(KGR, kv, T, qg_t.data(), pos_dense.data(), nullptr, nullptr, 0, o_bt.data());
                int diffs = 0;
                for (size_t i = 0; i < o_bt.size(); ++i)
                    if (f32_bits(o_bt[i]) != f32_bits(o_t1[i])) ++diffs;
                check(diffs == 0, "QSA dense 0-ULP bit-identity T=1==16==64");
            }

            // Paired 2x8 QSA check on dense causal prefix (including odd T=15 and T=16!)
            if (KGR == 8) {
                for (int T : {15, 16}) {
                    std::vector<float> o_pair((size_t)(T * KGR * HD));
                    sim_qsa_pair_wmma(kv, T, qg_t.data(), pos_dense.data(), nullptr, nullptr, 0, o_pair.data());
                    for (int t = 0; t < T; ++t) {
                        for (int i = 0; i < KGR * HD; ++i) {
                            const size_t idx = (size_t)t * (size_t)(KGR * HD) + (size_t)i;
                            const double err = std::fabs((double)o_pair[idx] - (double)o_t1[idx]);
                            if (err > worst_pair_dense_err) worst_pair_dense_err = err;
                            check(err < 1e-5, "QSA paired 2x8 dense causal match vs single-token");
                        }
                    }
                }
            }

            // --- Case B: Sparse GVR edge lengths nsel in {1, 17, 129, 2051} across T=1, 16, 64 ---
            static constexpr int kEdgeNsel[] = {1, 17, 129, 2051};
            std::vector<int> nsel_arr((size_t)kTMax);
            std::vector<int> sel_buf((size_t)(kTMax * kSelStride), 0);
            for (int t = 0; t < kTMax; ++t) {
                const int ns = kEdgeNsel[t & 3];
                nsel_arr[(size_t)t] = ns;
                // Strictly ascending selected cell IDs in [0, kCells - 1]
                for (int j = 0; j < ns; ++j) {
                    const int cell = (ns == 2051) ? (j + (t & 7)) : (j * 11 + (t & 3));
                    sel_buf[(size_t)t * (size_t)kSelStride + (size_t)j] = std::min(cell, kCells - 1);
                }
            }
            std::vector<float> os_t1((size_t)(kTMax * KGR * HD));
            for (int t = 0; t < kTMax; ++t) {
                sim_qsa_gqa_wmma(KGR, kv, 1, &qg_t[(size_t)t * (size_t)(KGR * 2 * HD)],
                                 &pos_dense[(size_t)t],
                                 &sel_buf[(size_t)t * (size_t)kSelStride], &nsel_arr[(size_t)t],
                                 kSelStride, &os_t1[(size_t)t * (size_t)(KGR * HD)]);
            }

            // FP64 parity across all 4 edge nsel lengths {1, 17, 129, 2051}
            for (int t = 0; t < 4; ++t) {
                std::vector<double> ref((size_t)(KGR * HD));
                ref_qsa_fp64(KGR, kv, &qg_t[(size_t)t * (size_t)(KGR * 2 * HD)],
                             &sel_buf[(size_t)t * (size_t)kSelStride], nsel_arr[(size_t)t], ref.data());
                for (int i = 0; i < KGR * HD; ++i) {
                    const double err = std::fabs((double)os_t1[(size_t)t * (size_t)(KGR * HD) + (size_t)i] - ref[(size_t)i]);
                    if (err > worst_fp64_err) worst_fp64_err = err;
                    check(err < 2e-3, "QSA sparse edge nsel FP64 parity");
                }
            }

            for (int T : {16, 64}) {
                std::vector<float> os_bt((size_t)(T * KGR * HD));
                sim_qsa_gqa_wmma(KGR, kv, T, qg_t.data(), pos_dense.data(),
                                 sel_buf.data(), nsel_arr.data(), kSelStride, os_bt.data());
                int diffs = 0;
                for (size_t i = 0; i < os_bt.size(); ++i)
                    if (f32_bits(os_bt[i]) != f32_bits(os_t1[i])) ++diffs;
                check(diffs == 0, "QSA sparse 0-ULP bit-identity T=1==16==64");
            }

            // Paired 2x8 QSA check on sparse union (mixed edge nsel pairs + 2051 overlap!)
            if (KGR == 8) {
                std::vector<float> os_pair((size_t)(16 * KGR * HD));
                sim_qsa_pair_wmma(kv, 16, qg_t.data(), pos_dense.data(),
                                  sel_buf.data(), nsel_arr.data(), kSelStride, os_pair.data());
                for (size_t i = 0; i < os_pair.size(); ++i) {
                    const double err = std::fabs((double)os_pair[i] - (double)os_t1[i]);
                    if (err > worst_pair_sparse_err) worst_pair_sparse_err = err;
                    // Union chunking reorders online-softmax rescaling vs single-token (~1e-5 FP16 P rounding)
                    check(err < 5e-5, "QSA paired 2x8 sparse union match vs single-token");
                }
            }
        }
    }
    std::printf("[PASS] Test 4: GQA-8 (FP16/INT8/NVFP4) & GQA-12 (FP16/INT8) Paged QSA WMMA "
                "(0 bit diffs T=1==16==64, fp64_max=%.2e, pair_dense=%.2e, pair_sparse=%.2e)\n",
                worst_fp64_err, worst_pair_dense_err, worst_pair_sparse_err);
}

}  // namespace

int main() {
    test_toggles_and_luts();
    test_dense_all_formats();
    test_fused_sublayers();
    test_qsa_wmma();
    if (g_fails == 0) {
        std::printf("ALL STAGE W2 HOST UNIT ORACLE TESTS PASSED (0 failures)\n");
        return 0;
    }
    std::printf("STAGE W2 HOST UNIT ORACLE FAILED (%d failures)\n", g_fails);
    return 1;
}
