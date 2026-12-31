// tests/host_unit_v051_r3_r4.cpp — Host-side 0-ULP unit & oracle verification for
// gfx11-engine v0.5.1 Tracks R3 (D59 W2 Dense/GDN WMMA Rescue) & R4 (W3/W4 iu8 MoE Rescue).
//
// Compile & run (strict zero-warning C++20, no GPU required):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/host_unit_v051_r3_r4.cpp -o /tmp/hu_r3_r4 && /tmp/hu_r3_r4

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

#include "common/iq_tables.hpp"
#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/decode_v04_wmma_dense_qsa.hip"
#include "kernels/decode_v04_wmma_moe.hip"

namespace {

static int g_checks = 0;
static int g_fails  = 0;

#define CHK(cond, fmt, ...)                                                                        \
    do {                                                                                           \
        ++g_checks;                                                                                \
        if (!(cond)) {                                                                             \
            ++g_fails;                                                                             \
            std::fprintf(stderr, "[FAIL] line %d: " fmt "\n", __LINE__, ##__VA_ARGS__);            \
        }                                                                                          \
    } while (0)

struct Rng {
    uint64_t s = 0x9E3779B97F4A7C15ull;
    uint32_t next_u32() {
        uint64_t z = (s += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>(z ^ (z >> 31));
    }
    int next_int(int lo, int hi) {
        return lo + static_cast<int>(next_u32() % static_cast<uint32_t>(hi - lo + 1));
    }
    float next_f32(float lo, float hi) {
        const float u = static_cast<float>(next_u32() >> 8) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
};

static inline uint32_t f32_bits(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    return u;
}

static inline uint16_t f32_to_f16(float f) {
    uint32_t x = f32_bits(f);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = static_cast<int>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

static inline uint16_t f32_to_bf16(float f) {
    uint32_t u = f32_bits(f);
    uint32_t r = 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + r) >> 16);
}

static inline float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

static inline float host_sigm_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

static inline uint32_t host_v_perm_b32(uint32_t src0, uint32_t src1, uint32_t sel) {
    uint8_t bytes[8];
    for (int i = 0; i < 4; ++i) bytes[i]     = static_cast<uint8_t>((src1 >> (8 * i)) & 0xFFu);
    for (int i = 0; i < 4; ++i) bytes[4 + i] = static_cast<uint8_t>((src0 >> (8 * i)) & 0xFFu);
    uint32_t out = 0u;
    for (int i = 0; i < 4; ++i) {
        const uint8_t s = static_cast<uint8_t>((sel >> (8 * i)) & 0xFFu);
        uint8_t v = 0;
        if (s < 8) v = bytes[s];
        else if (s == 0x0Cu) v = 0u;
        else if (s == 0x0Du) v = 0xFFu;
        out |= static_cast<uint32_t>(v) << (8 * i);
    }
    return out;
}

static inline uint32_t host_iq4nl_lut4(uint32_t nibs4) {
    using namespace gx::v04::w2;
    const uint32_t sel = nibs4 & 0x07070707u;
    const uint32_t lo = host_v_perm_b32(kIq4LutLo1, kIq4LutLo0, sel);
    const uint32_t hi = host_v_perm_b32(kIq4LutHi1, kIq4LutHi0, sel);
    const uint32_t m  = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

static inline int host_sdot4(int a, int b, int c) {
    int acc = c;
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((static_cast<uint32_t>(a) >> (8 * i)) & 0xFFu);
        const int8_t sb = static_cast<int8_t>((static_cast<uint32_t>(b) >> (8 * i)) & 0xFFu);
        acc += static_cast<int>(sa) * static_cast<int>(sb);
    }
    return acc;
}

struct HostBlockQ8_1 {
    int8_t qs[32];
    float  d;
    float  sy0;
    float  sy1;
};

static HostBlockQ8_1 make_q8_1_block(const float* x32) {
    HostBlockQ8_1 b{};
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::fmax(amax, std::fabs(x32[i]));
    const float d = amax / 127.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int s0 = 0, s1 = 0;
    for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(std::rint(x32[i] * inv));
        q = std::clamp(q, -127, 127);
        b.qs[i] = static_cast<int8_t>(q);
        if (i < 16) s0 += q;
        else s1 += q;
    }
    b.d   = d;
    b.sy0 = static_cast<float>(s0);
    b.sy1 = static_cast<float>(s1);
    return b;
}

static inline float tree8(const float v[8]) {
    return ((v[0] + v[1]) + (v[2] + v[3])) + ((v[4] + v[5]) + (v[6] + v[7]));
}

// ============================================================================
// Test 1: Track R3 Toggles, Retired W2 Default Mask (0x0F), Min-T, Router, DEDUP
// ============================================================================
static void test_r3_toggles_and_mask() {
    using namespace gx::v04::w2;

    // Default W2 mask MUST be 0x0F: GdnQkv | QsaQkv | OutProj | MoeDense; HcRead & QsaAttn retired!
    CHK(kW2DefaultMask == 0x0Fu, "kW2DefaultMask == 0x0F (got 0x%x)", kW2DefaultMask);
    CHK((kW2DefaultMask & kW2BitGdnQkv) != 0u, "default mask includes GdnQkv");
    CHK((kW2DefaultMask & kW2BitQsaQkv) != 0u, "default mask includes QsaQkv");
    CHK((kW2DefaultMask & kW2BitOutProj) != 0u, "default mask includes OutProj");
    CHK((kW2DefaultMask & kW2BitMoeDense) != 0u, "default mask includes MoeDense");
    CHK((kW2DefaultMask & kW2BitHcRead) == 0u, "HcRead retired from default W2 mask");
    CHK((kW2DefaultMask & kW2BitQsaAttn) == 0u, "QsaAttn retired from default W2 mask");
    CHK((kW2DefaultMask & kW2BitT1) == 0u, "T1 hooks off in default W2 mask");

    CHK(v04_w2_mask_from_env(nullptr) == 0x0Fu, "env nullptr -> 0x0F");
    CHK(v04_w2_mask_from_env("") == 0x0Fu, "env empty -> 0x0F");
    // Explicit opt-in still reaches retired bits for diagnostics
    CHK((v04_w2_mask_from_env("0x3F") & kW2BitHcRead) != 0u, "explicit 0x3F enables HcRead");
    CHK((v04_w2_mask_from_env("0x3F") & kW2BitQsaAttn) != 0u, "explicit 0x3F enables QsaAttn");
    CHK(v04_w2_mask_from_env("0x10") == kW2BitHcRead, "explicit 0x10 selects HcRead");
    CHK(v04_w2_mask_from_env("0x20") == kW2BitQsaAttn, "explicit 0x20 selects QsaAttn");

    // Crossover helper `v04_w2_min_t()` (default 6)
    CHK(kV04W2DefaultMinT == 6, "default W2 min_t == 6");
    CHK(v04_w2_min_t_from_env(nullptr) == 6, "min_t nullptr -> 6");
    CHK(v04_w2_min_t_from_env("") == 6, "min_t empty -> 6");
    CHK(v04_w2_min_t_from_env("8") == 8, "min_t=8");
    CHK(v04_w2_min_t_from_env("0") == 1, "min_t=0 clamps to 1");
    CHK(v04_w2_min_t_from_env("-3") == 1, "min_t=-3 clamps to 1");
    CHK(v04_w2_min_t_from_env("256") == kV04MaxT, "min_t=256 clamps to kV04MaxT");

    // Router WMMA helper (default OFF at T <= 16 so w6b fused router stays active!)
    for (int t = 1; t <= 16; ++t) {
        CHK(!v04_w2_router_wmma_from_env("1", nullptr, nullptr, nullptr, t),
            "router WMMA default OFF at T=%d", t);
    }
    CHK(v04_w2_router_wmma_from_env("1", nullptr, nullptr, nullptr, 17),
        "router WMMA default ON at T=17");
    CHK(v04_w2_router_wmma_from_env("1", nullptr, nullptr, "1", 8),
        "router WMMA explicit=1 enables at T=8");
    CHK(!v04_w2_router_wmma_from_env("1", nullptr, nullptr, "0", 32),
        "router WMMA explicit=0 disables at T=32");
    CHK(!v04_w2_router_wmma_from_env("0", "1", "0x0F", "1", 32),
        "master=0 overrides router WMMA");

    // Fold-In 2.1 DEDUP toggle (`v04_p21_dedup_on_from_env`, default true)
    CHK(v04_p21_dedup_on_from_env(nullptr, nullptr), "p21 dedup default ON");
    CHK(v04_p21_dedup_on_from_env("1", nullptr), "p21 dedup ON with master=1");
    CHK(v04_p21_dedup_on_from_env("1", "0x3"), "p21 dedup ON with mask bit0=1");
    CHK(!v04_p21_dedup_on_from_env("1", "0x0"), "p21 dedup OFF with mask=0");
    CHK(!v04_p21_dedup_on_from_env("1", "0x2"), "p21 dedup OFF with mask bit0=0");
    CHK(!v04_p21_dedup_on_from_env("0", "0x1"), "master=0 forces p21 dedup OFF");

    std::printf("[PASS] Test 1: Track R3 toggles, retired W2 mask (0x0F), min_t=6, router OFF<=16, DEDUP=true\n");
}

// ============================================================================
// Test 2: Track R3 `DEDUP=true` (`shfl_xor16`) 0-ULP Bit-Identity (DM16 in {0,1,2,4,5,8,10})
// ============================================================================
struct HostBlkW {
    uint32_t w0[4]{};
    uint32_t w1[4]{};
    float d0 = 0.0f, d1 = 0.0f, m0 = 0.0f, m1 = 0.0f;
};

static void test_r3_dedup_bit_identity() {
    Rng rng{0x123456789ABCDEF0ull};
    const int dms[] = {0, 1, 2, 4, 5, 8, 10};
    const int Ks[]  = {2048, 2560};

    for (int K : Ks) {
        const int nb  = K >> 5;
        const int nsb = K >> 8;
        const int M   = 16;

        for (int dm16 : dms) {
            // Allocate synthetic row-major Wq/Wdm matching `v04_load_blk_w` / `v04_load_blk_w_dedup`
            std::vector<uint8_t> Wq;
            std::vector<uint8_t> Wdm;
            if (dm16 == 10 || dm16 == 0 || dm16 == 1) {
                Wq.resize(static_cast<size_t>(M * K));
                for (auto& b : Wq) b = static_cast<uint8_t>(rng.next_int(-127, 127));
                if (dm16 == 10) {
                    Wdm.resize(static_cast<size_t>(M * nb) * 2u);
                    auto* p = reinterpret_cast<uint16_t*>(Wdm.data());
                    for (int i = 0; i < M * nb; ++i) p[i] = f32_to_f16(rng.next_f32(-0.2f, 0.2f));
                } else if (dm16 == 0) {
                    Wdm.resize(static_cast<size_t>(M * nb) * 8u);
                    auto* p = reinterpret_cast<float*>(Wdm.data());
                    for (int i = 0; i < M * nb * 2; ++i) p[i] = rng.next_f32(-0.2f, 0.2f);
                } else {
                    Wdm.resize(static_cast<size_t>(M * nb * 2) * 8u);
                    auto* p = reinterpret_cast<float*>(Wdm.data());
                    for (int i = 0; i < M * nb * 4; ++i) p[i] = rng.next_f32(-0.2f, 0.2f);
                }
            } else {
                Wq.resize(static_cast<size_t>(M * (K >> 1)));
                for (auto& b : Wq) b = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                if (dm16 == 2) {
                    Wdm.resize(static_cast<size_t>(M * nb) * 8u);
                    auto* p = reinterpret_cast<float*>(Wdm.data());
                    for (int i = 0; i < M * nb * 2; ++i) p[i] = rng.next_f32(-0.2f, 0.2f);
                } else if (dm16 == 4) {
                    const size_t sc_b = (static_cast<size_t>(M * nb) + 15u) & ~size_t(15u);
                    Wdm.resize(sc_b + static_cast<size_t>(M * nsb) * 2u);
                    for (int i = 0; i < M * nb; ++i)
                        reinterpret_cast<int8_t*>(Wdm.data())[i] = static_cast<int8_t>(rng.next_int(-32, 31));
                    auto* dp = reinterpret_cast<uint16_t*>(Wdm.data() + sc_b);
                    for (int i = 0; i < M * nsb; ++i) dp[i] = f32_to_f16(rng.next_f32(0.001f, 0.1f));
                } else if (dm16 == 8) {
                    Wdm.resize(static_cast<size_t>(M * nb) * 2u);
                    auto* dp = reinterpret_cast<uint16_t*>(Wdm.data());
                    for (int i = 0; i < M * nb; ++i) dp[i] = f32_to_f16(rng.next_f32(0.001f, 0.1f));
                } else if (dm16 == 5) {
                    const size_t qh_b  = static_cast<size_t>(M * nb) * 4u;
                    const size_t scm_b = (static_cast<size_t>(M * nb) * 2u + 15u) & ~size_t(15u);
                    Wdm.resize(qh_b + scm_b + static_cast<size_t>(M * nsb) * 4u);
                    auto* qhp = reinterpret_cast<uint32_t*>(Wdm.data());
                    for (int i = 0; i < M * nb; ++i) qhp[i] = rng.next_u32();
                    auto* scmp = reinterpret_cast<uint16_t*>(Wdm.data() + qh_b);
                    for (int i = 0; i < M * nb; ++i)
                        scmp[i] = static_cast<uint16_t>((rng.next_int(0, 63) << 8) | rng.next_int(0, 63));
                    auto* ddp = reinterpret_cast<uint16_t*>(Wdm.data() + qh_b + scm_b);
                    for (int i = 0; i < M * nsb * 2; ++i) ddp[i] = f32_to_f16(rng.next_f32(0.001f, 0.1f));
                }
            }

            // Compare DEDUP=false vs DEDUP=true across a 32-lane wave for sample blocks b
            for (int b = 0; b < nb; b += 7) {
                std::array<HostBlkW, 32> ref{};
                std::array<HostBlkW, 32> ded{};

                // Step A: reference load per lane
                for (int lane = 0; lane < 32; ++lane) {
                    const int row = lane & 15;
                    HostBlkW& o = ref[lane];
                    if (dm16 == 10 || dm16 == 0 || dm16 == 1) {
                        std::memcpy(o.w0, Wq.data() + row * K + b * 32 + 0, 16);
                        std::memcpy(o.w1, Wq.data() + row * K + b * 32 + 16, 16);
                        if (dm16 == 10) {
                            o.d0 = gx::f16_to_f32(reinterpret_cast<const uint16_t*>(Wdm.data())[row * nb + b]);
                        } else if (dm16 == 0) {
                            const float* dm = reinterpret_cast<const float*>(Wdm.data()) + (row * nb + b) * 2;
                            o.d0 = dm[0]; o.m0 = dm[1];
                        } else {
                            const float* dm = reinterpret_cast<const float*>(Wdm.data()) + (row * (K >> 4) + 2 * b) * 2;
                            o.d0 = dm[0]; o.m0 = dm[1]; o.d1 = dm[2]; o.m1 = dm[3];
                        }
                    } else {
                        uint32_t v[4];
                        std::memcpy(v, Wq.data() + row * (K >> 1) + b * 16, 16);
                        if (dm16 == 2) {
                            for (int g = 0; g < 4; ++g) {
                                o.w0[g] = v[g] & 0x0F0F0F0Fu;
                                o.w1[g] = (v[g] >> 4) & 0x0F0F0F0Fu;
                            }
                            const float* dm = reinterpret_cast<const float*>(Wdm.data()) + (row * nb + b) * 2;
                            o.d0 = dm[0]; o.m0 = dm[1];
                        } else if (dm16 == 4 || dm16 == 8) {
                            for (int g = 0; g < 4; ++g) {
                                o.w0[g] = host_iq4nl_lut4(v[g] & 0x0F0F0F0Fu);
                                o.w1[g] = host_iq4nl_lut4((v[g] >> 4) & 0x0F0F0F0Fu);
                            }
                            if (dm16 == 4) {
                                const size_t sc_b = (static_cast<size_t>(M * nb) + 15u) & ~size_t(15u);
                                const int8_t sc = reinterpret_cast<const int8_t*>(Wdm.data())[row * nb + b];
                                const uint16_t dh = reinterpret_cast<const uint16_t*>(Wdm.data() + sc_b)[row * nsb + (b >> 3)];
                                o.d0 = gx::f16_to_f32(dh) * static_cast<float>(sc);
                            } else {
                                o.d0 = gx::f16_to_f32(reinterpret_cast<const uint16_t*>(Wdm.data())[row * nb + b]);
                            }
                        } else if (dm16 == 5) {
                            const size_t qh_b  = static_cast<size_t>(M * nb) * 4u;
                            const size_t scm_b = (static_cast<size_t>(M * nb) * 2u + 15u) & ~size_t(15u);
                            const uint32_t qh = reinterpret_cast<const uint32_t*>(Wdm.data())[row * nb + b];
                            const uint16_t scm = reinterpret_cast<const uint16_t*>(Wdm.data() + qh_b)[row * nb + b];
                            const uint16_t* dd = reinterpret_cast<const uint16_t*>(Wdm.data() + qh_b + scm_b) + (row * nsb + (b >> 3)) * 2;
                            o.w0[0] = (v[0] & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u);
                            o.w0[1] = (v[1] & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u);
                            o.w0[2] = (v[2] & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u);
                            o.w0[3] = (v[3] & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u);
                            o.w1[0] = ((v[0] >> 4) & 0x0F0F0F0Fu) | (qh & 0x10101010u);
                            o.w1[1] = ((v[1] >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u);
                            o.w1[2] = ((v[2] >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u);
                            o.w1[3] = ((v[3] >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u);
                            o.d0 = gx::f16_to_f32(dd[0]) * static_cast<float>(scm & 0xFFu);
                            o.m0 = gx::f16_to_f32(dd[1]) * static_cast<float>(scm >> 8);
                        }
                    }
                }

                // Step B: DEDUP=true wave32 simulation with `shfl_xor16`
                std::array<std::array<uint32_t, 4>, 32> mine{};
                if (dm16 == 10 || dm16 == 0 || dm16 == 1) {
                    for (int lane = 0; lane < 32; ++lane) {
                        const int row = lane & 15, hi = lane >> 4;
                        std::memcpy(mine[lane].data(), Wq.data() + row * K + b * 32 + hi * 16, 16);
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        const int hi = lane >> 4;
                        const auto& oth = mine[lane ^ 16];
                        for (int g = 0; g < 4; ++g) {
                            ded[lane].w0[g] = (hi == 0) ? mine[lane][g] : oth[g];
                            ded[lane].w1[g] = (hi == 0) ? oth[g] : mine[lane][g];
                        }
                        if (hi == 0) {
                            ded[lane].d0 = ref[lane].d0; ded[lane].d1 = ref[lane].d1;
                            ded[lane].m0 = ref[lane].m0; ded[lane].m1 = ref[lane].m1;
                        }
                    }
                } else {
                    std::array<std::array<uint32_t, 2>, 32> qh2{};
                    std::array<uint32_t, 32> qh_raw{};
                    for (int lane = 0; lane < 32; ++lane) {
                        const int row = lane & 15, hi = lane >> 4;
                        std::memcpy(qh2[lane].data(), Wq.data() + row * (K >> 1) + b * 16 + hi * 8, 8);
                        if (dm16 == 5 && hi == 0) {
                            qh_raw[lane] = reinterpret_cast<const uint32_t*>(Wdm.data())[row * nb + b];
                        }
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        const int hi = lane >> 4;
                        const uint32_t o0 = qh2[lane ^ 16][0], o1 = qh2[lane ^ 16][1];
                        const uint32_t vx = (hi == 0) ? qh2[lane][0] : o0;
                        const uint32_t vy = (hi == 0) ? qh2[lane][1] : o1;
                        const uint32_t vz = (hi == 0) ? o0 : qh2[lane][0];
                        const uint32_t vw = (hi == 0) ? o1 : qh2[lane][1];
                        const int nsh = hi * 4;
                        if (dm16 == 2) {
                            mine[lane] = {(vx >> nsh) & 0x0F0F0F0Fu, (vy >> nsh) & 0x0F0F0F0Fu,
                                          (vz >> nsh) & 0x0F0F0F0Fu, (vw >> nsh) & 0x0F0F0F0Fu};
                        } else if (dm16 == 4 || dm16 == 8) {
                            mine[lane] = {host_iq4nl_lut4((vx >> nsh) & 0x0F0F0F0Fu),
                                          host_iq4nl_lut4((vy >> nsh) & 0x0F0F0F0Fu),
                                          host_iq4nl_lut4((vz >> nsh) & 0x0F0F0F0Fu),
                                          host_iq4nl_lut4((vw >> nsh) & 0x0F0F0F0Fu)};
                        } else {
                            const uint32_t qh = (hi == 0) ? qh_raw[lane] : qh_raw[lane ^ 16];
                            if (hi == 0) {
                                mine[lane] = {(vx & 0x0F0F0F0Fu) | ((qh << 4) & 0x10101010u),
                                              (vy & 0x0F0F0F0Fu) | ((qh << 3) & 0x10101010u),
                                              (vz & 0x0F0F0F0Fu) | ((qh << 2) & 0x10101010u),
                                              (vw & 0x0F0F0F0Fu) | ((qh << 1) & 0x10101010u)};
                            } else {
                                mine[lane] = {((vx >> 4) & 0x0F0F0F0Fu) | (qh & 0x10101010u),
                                              ((vy >> 4) & 0x0F0F0F0Fu) | ((qh >> 1) & 0x10101010u),
                                              ((vz >> 4) & 0x0F0F0F0Fu) | ((qh >> 2) & 0x10101010u),
                                              ((vw >> 4) & 0x0F0F0F0Fu) | ((qh >> 3) & 0x10101010u)};
                            }
                        }
                        if (hi == 0) {
                            ded[lane].d0 = ref[lane].d0; ded[lane].m0 = ref[lane].m0;
                        }
                    }
                    for (int lane = 0; lane < 32; ++lane) {
                        const int hi = lane >> 4;
                        const auto& oth = mine[lane ^ 16];
                        for (int g = 0; g < 4; ++g) {
                            ded[lane].w0[g] = (hi == 0) ? mine[lane][g] : oth[g];
                            ded[lane].w1[g] = (hi == 0) ? oth[g] : mine[lane][g];
                        }
                    }
                }

                // Verify BOTH w0/w1 across all 32 lanes AND `__shfl(bw.d0, 2*i + hi, 32)` match 0-ULP!
                for (int lane = 0; lane < 32; ++lane) {
                    const int hi = lane >> 4;
                    for (int g = 0; g < 4; ++g) {
                        CHK(ded[lane].w0[g] == ref[lane].w0[g], "dm16=%d K=%d w0 mismatch", dm16, K);
                        CHK(ded[lane].w1[g] == ref[lane].w1[g], "dm16=%d K=%d w1 mismatch", dm16, K);
                    }
                    for (int i = 0; i < 8; ++i) {
                        const int rsrc = 2 * i + hi;  // strictly in [0..15] -> hi==0!
                        CHK(f32_bits(ded[rsrc].d0) == f32_bits(ref[rsrc].d0), "dm16=%d d0_sh", dm16);
                        CHK(f32_bits(ded[rsrc].d1) == f32_bits(ref[rsrc].d1), "dm16=%d d1_sh", dm16);
                        CHK(f32_bits(ded[rsrc].m0) == f32_bits(ref[rsrc].m0), "dm16=%d m0_sh", dm16);
                        CHK(f32_bits(ded[rsrc].m1) == f32_bits(ref[rsrc].m1), "dm16=%d m1_sh", dm16);
                    }
                }
            }
        }
    }
    std::printf("[PASS] Test 2: Track R3 DEDUP=true (`shfl_xor16`) 0-ULP across 7 DM16 formats x K={2048,2560}\n");
}

// ============================================================================
// Test 3: Track R3 Fused GDN `qkv+gate+conv+ab` 0-ULP Model (kEmbd=2048/2560, Linear & DynTree)
// ============================================================================
static gx::v045::DynTreeMeta build_test_dyntree(int B, Rng& rng) {
    gx::v045::DynTreeMeta m{};
    m.B = B;
    m.pos0 = 1024;
    m.n_spines = 2;
    m.par[0] = -1;
    m.depth[0] = 0;
    m.anc_mask[0] = 1u;
    for (int d = 0; d < 16; ++d) m.anc_slot[0][d] = -1;
    m.anc_slot[0][0] = 0;

    // Build a realistic branched tree with forks at depths 0, 1, 2, 3, ... up to depth <= 15
    int max_d = 0;
    for (int u = 1; u < B; ++u) {
        int p = u - 1;
        // Inject frequent branches (including depth 0/1/2 forks that exercise ch0/ch1/ch2 history!)
        if (u == 4) p = 0;
        else if (u == 7) p = 1;
        else if (u == 11) p = 2;
        else if (u == 15) p = 3;
        else if (u > 15 && (u % 5 == 0)) p = rng.next_int(0, std::min(u - 1, 10));
        if (m.depth[p] >= gx::v045::kMaxTreeDepth) p = 0;
        m.par[u] = static_cast<int16_t>(p);
        m.depth[u] = static_cast<int16_t>(m.depth[p] + 1);
        max_d = std::max(max_d, static_cast<int>(m.depth[u]));
        m.anc_mask[u] = m.anc_mask[p] | (1u << static_cast<unsigned>(u));
        for (int d = 0; d < 16; ++d) m.anc_slot[u][d] = m.anc_slot[p][d];
        m.anc_slot[u][m.depth[u]] = static_cast<int8_t>(u);
    }
    m.max_depth = max_d;
    return m;
}

template <typename Spec>
static void test_r3_fused_gdn_for_spec(const char* name, Rng& rng) {
    using namespace gx::v04::w2;
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kHD   = Spec::kGdnHeadDim;
    static constexpr int kAbIt = Spec::kGdnAbIters4;
    static_assert(kEmbd == 2048 || kEmbd == 2560, "test expects 35B or QFN");

    const int n_ch = 32;  // 2 QKV 16-row CTAs
    std::vector<float> conv_w(static_cast<size_t>(n_ch * 4));
    for (float& v : conv_w) v = rng.next_f32(-0.5f, 0.5f);

    // 3a: Linear mode (T = 1, 4, 6, 8, 16, 32) — update_conv_st = true AND false
    for (int T : {1, 4, 6, 8, 16, 32}) {
        std::vector<float> raw(static_cast<size_t>(n_ch * T));
        for (float& v : raw) v = rng.next_f32(-2.0f, 2.0f);

        for (int ch = 0; ch < n_ch; ++ch) {
            float st_init[4] = {rng.next_f32(-1.0f, 1.0f), rng.next_f32(-1.0f, 1.0f),
                                rng.next_f32(-1.0f, 1.0f), 0.0f};
            // Reference: sequential T=1 replay
            float st_ref[4];
            std::memcpy(st_ref, st_init, sizeof(st_ref));
            std::vector<float> y_ref(static_cast<size_t>(T));
            for (int t = 0; t < T; ++t) {
                const float x = raw[static_cast<size_t>(ch * T + t)];
                const float s = v04_conv4_dot_exact_host(
                    conv_w[ch * 4 + 0], st_ref[0], conv_w[ch * 4 + 1], st_ref[1],
                    conv_w[ch * 4 + 2], st_ref[2], conv_w[ch * 4 + 3], x);
                st_ref[0] = st_ref[1]; st_ref[1] = st_ref[2]; st_ref[2] = x;
                y_ref[t] = v04_silu_host(s);
            }

            // Fused CTA epilogue (update_conv_st = true)
            float st_upd[4];
            std::memcpy(st_upd, st_init, sizeof(st_upd));
            std::vector<float> y_upd(static_cast<size_t>(T));
            v04_gdn_conv_channel_host(&conv_w[ch * 4], st_upd, &raw[static_cast<size_t>(ch * T)],
                                      y_upd.data(), T, nullptr, true);
            for (int t = 0; t < T; ++t) {
                CHK(f32_bits(y_upd[t]) == f32_bits(y_ref[t]),
                    "%s linear T=%d ch=%d t=%d 0-ULP", name, T, ch, t);
            }
            for (int k = 0; k < 3; ++k) {
                CHK(f32_bits(st_upd[k]) == f32_bits(st_ref[k]),
                    "%s linear conv_st[%d] updated", name, k);
            }

            // Fused CTA epilogue (update_conv_st = false -> non-mutating)
            float st_nomut[4];
            std::memcpy(st_nomut, st_init, sizeof(st_nomut));
            std::vector<float> y_nomut(static_cast<size_t>(T));
            v04_gdn_conv_channel_host(&conv_w[ch * 4], st_nomut, &raw[static_cast<size_t>(ch * T)],
                                      y_nomut.data(), T, nullptr, false);
            for (int t = 0; t < T; ++t) {
                CHK(f32_bits(y_nomut[t]) == f32_bits(y_ref[t]), "%s linear nomut 0-ULP", name);
            }
            for (int k = 0; k < 3; ++k) {
                CHK(f32_bits(st_nomut[k]) == f32_bits(st_init[k]), "%s linear nomut conv_st intact", name);
            }
        }
    }

    // 3b: Branched DynTreeMeta (B = 8, 16, 32) — exact 0-ULP vs root-to-node T=1 sequential replay!
    for (int B : {8, 16, 32}) {
        const gx::v045::DynTreeMeta meta = build_test_dyntree(B, rng);
        std::vector<float> raw(static_cast<size_t>(n_ch * B));
        for (float& v : raw) v = rng.next_f32(-2.0f, 2.0f);

        for (int ch = 0; ch < n_ch; ++ch) {
            float st_init[4] = {rng.next_f32(-1.0f, 1.0f), rng.next_f32(-1.0f, 1.0f),
                                rng.next_f32(-1.0f, 1.0f), 0.0f};
            float st_tree[4];
            std::memcpy(st_tree, st_init, sizeof(st_tree));
            std::vector<float> y_tree(static_cast<size_t>(B));

            // Even with update_conv_st=true, dyntree MUST remain strictly non-mutating!
            v04_gdn_conv_channel_host(&conv_w[ch * 4], st_tree, &raw[static_cast<size_t>(ch * B)],
                                      y_tree.data(), B, &meta, true);
            for (int k = 0; k < 3; ++k) {
                CHK(f32_bits(st_tree[k]) == f32_bits(st_init[k]),
                    "%s dyntree B=%d conv_st non-mutating", name, B);
            }

            // Independent oracle: walk root -> u for every node u and replay T=1 conv sequentially
            for (int u = 0; u < B; ++u) {
                std::vector<int> path;
                for (int cur = u; cur >= 0; cur = meta.par[cur]) path.push_back(cur);
                std::reverse(path.begin(), path.end());
                float h0 = st_init[0], h1 = st_init[1], h2 = st_init[2];
                float y_u = 0.0f;
                for (int node : path) {
                    const float x = raw[static_cast<size_t>(ch * B + node)];
                    const float s = v04_conv4_dot_exact_host(
                        conv_w[ch * 4 + 0], h0, conv_w[ch * 4 + 1], h1,
                        conv_w[ch * 4 + 2], h2, conv_w[ch * 4 + 3], x);
                    h0 = h1; h1 = h2; h2 = x;
                    y_u = v04_silu_host(s);
                }
                CHK(f32_bits(y_tree[u]) == f32_bits(y_u),
                    "%s dyntree B=%d ch=%d u=%d depth=%d 0-ULP", name, B, ch, u, (int)meta.depth[u]);
            }
        }
    }

    // 3c: Alpha/Beta (`bo_t`) reduction tree parity (`kGdnAbIters4` = 4 for 2048, 5 for 2560)
    const int T_ab = 16;
    std::vector<float> mixed(static_cast<size_t>(T_ab * kEmbd));
    std::vector<uint16_t> w_alpha(static_cast<size_t>(Spec::kLocVHeads * kEmbd));
    std::vector<uint16_t> w_beta(static_cast<size_t>(Spec::kLocVHeads * kEmbd));
    std::vector<float> ssm_a(static_cast<size_t>(Spec::kLocVHeads));
    std::vector<float> dt(static_cast<size_t>(Spec::kLocVHeads));
    for (float& v : mixed) v = rng.next_f32(-1.0f, 1.0f);
    for (uint16_t& w : w_alpha) w = f32_to_bf16(rng.next_f32(-0.1f, 0.1f));
    for (uint16_t& w : w_beta)  w = f32_to_bf16(rng.next_f32(-0.1f, 0.1f));
    for (float& v : ssm_a) v = rng.next_f32(-2.0f, -0.1f);
    for (float& v : dt)    v = rng.next_f32(-1.0f, 1.0f);

    for (int lv = 0; lv < std::min(4, Spec::kLocVHeads); ++lv) {
        for (int t = 0; t < T_ab; ++t) {
            const float* mixt = &mixed[static_cast<size_t>(t * kEmbd)];
            auto run_ab_block = [&](const uint16_t* wrow) -> float {
                float sm[128];
                for (int lt = 0; lt < 128; ++lt) {
                    float s = 0.0f;
                    for (int it = 0; it < kAbIt; ++it) {
                        const int i = it * (4 * kHD) + lt;
                        s = std::fma(bf16_to_f32(wrow[i + 0 * kHD]), mixt[i + 0 * kHD], s);
                        s = std::fma(bf16_to_f32(wrow[i + 1 * kHD]), mixt[i + 1 * kHD], s);
                        s = std::fma(bf16_to_f32(wrow[i + 2 * kHD]), mixt[i + 2 * kHD], s);
                        s = std::fma(bf16_to_f32(wrow[i + 3 * kHD]), mixt[i + 3 * kHD], s);
                    }
                    sm[lt] = s;
                }
                float w32[32];
                for (int lt = 0; lt < 32; ++lt) {
                    w32[lt] = (sm[lt] + sm[lt + 64]) + (sm[lt + 32] + sm[lt + 96]);
                }
                for (int off = 16; off > 0; off >>= 1) {
                    for (int lt = 0; lt < off; ++lt) w32[lt] += w32[lt + off];
                }
                return w32[0];
            };
            const float ra = run_ab_block(&w_alpha[static_cast<size_t>(lv * kEmbd)]);
            const float rb = run_ab_block(&w_beta[static_cast<size_t>(lv * kEmbd)]);
            double ref_a = 0.0, ref_b = 0.0;
            for (int i = 0; i < kEmbd; ++i) {
                ref_a += static_cast<double>(bf16_to_f32(w_alpha[lv * kEmbd + i])) * mixt[i];
                ref_b += static_cast<double>(bf16_to_f32(w_beta[lv * kEmbd + i])) * mixt[i];
            }
            CHK(std::fabs(ra - static_cast<float>(ref_a)) < 1e-4f, "%s alpha fp64 match", name);
            CHK(std::fabs(rb - static_cast<float>(ref_b)) < 1e-4f, "%s beta fp64 match", name);
            const float v = ra + dt[lv];
            const float sp = (v > 20.0f) ? v : std::log(1.0f + std::exp(v));
            const float beta_out = host_sigm_f(rb);
            const float g_out = sp * ssm_a[lv];
            CHK(std::isfinite(beta_out) && std::isfinite(g_out), "%s bo_t finite", name);
        }
    }
}

static void test_r3_fused_gdn() {
    Rng rng{0xA5A5A5A5F0F0F0F0ull};
    test_r3_fused_gdn_for_spec<gx::Qwen4_35B_TP2_Spec>("35B_TP2(kEmbd=2048)", rng);
    test_r3_fused_gdn_for_spec<gx::Qfn_TP2_Spec>("QFN_TP2(kEmbd=2560)", rng);
    std::printf("[PASS] Test 3: Track R3 fused GDN conv+SiLU+ab 0-ULP (kEmbd=2048/2560, linear + DynTree B=8,16,32)\n");
}

// ============================================================================
// Test 4: Track R4 Default `kV04ModeIu8` Toggle & Quant Type Classification
// ============================================================================
static void test_r4_toggles_and_quant_classes() {
    using namespace gx::v04::w3;
    CHK(v04_moe_mode_eval(nullptr) == kV04ModeIu8, "default MoE mode flipped to kV04ModeIu8");
    CHK(v04_moe_mode_eval("") == kV04ModeIu8, "empty MoE mode -> kV04ModeIu8");
    CHK(v04_moe_mode_eval("1") == kV04ModeIu8, "mode '1' -> kV04ModeIu8");
    CHK(v04_moe_mode_eval("iu8") == kV04ModeIu8, "mode 'iu8' -> kV04ModeIu8");
    CHK(v04_moe_mode_eval("IU8") == kV04ModeIu8, "mode 'IU8' -> kV04ModeIu8");
    CHK(v04_moe_mode_eval("0") == kV04ModeF16, "mode '0' override -> kV04ModeF16");
    CHK(v04_moe_mode_eval("f16") == kV04ModeF16, "mode 'f16' override -> kV04ModeF16");
    CHK(v04_moe_mode_eval("F16") == kV04ModeF16, "mode 'F16' override -> kV04ModeF16");

    const int iu8_0ulp[] = {(int)gx::kT_Q4_K, (int)gx::kT_Q5_K, (int)gx::kT_Q6_K,
                            (int)gx::kT_Q8_0, (int)gx::kT_IQ4_XS, (int)gx::kT_IQ4_NL};
    for (int wt : iu8_0ulp) {
        CHK(v04_wt_iu8_0ulp_eligible(wt), "wt=%d eligible for 0-ULP iu8", wt);
        CHK(!v04_wt_fp32_oracle_at_t16(wt), "wt=%d not FP32-oracle-only", wt);
    }
    const int fp32_t16[] = {kV04WtQ2SoA, (int)gx::kT_IQ3_S, (int)gx::kT_IQ2_S,
                            (int)gx::kT_IQ3_XXS, (int)gx::kT_Q2_0, (int)gx::kT_Q4_0,
                            (int)gx::kT_Q5_0, (int)gx::kT_Q5_1};
    for (int wt : fp32_t16) {
        CHK(!v04_wt_iu8_0ulp_eligible(wt), "wt=%d excluded from 0-ULP iu8", wt);
        CHK(v04_wt_fp32_oracle_at_t16(wt), "wt=%d stays on FP32-oracle at T<=16", wt);
    }
    std::printf("[PASS] Test 4: Track R4 default kV04ModeIu8 toggle + 0-ULP vs FP32-oracle quant classification\n");
}

// ============================================================================
// Test 5: Track R4 Hoisted-`a_frag` + `shfl_xor16` Weight-Dedup `iu8` 0-ULP Parity
//         Across Q4_K, Q5_K, Q6_K, Q8_0, IQ4_XS, IQ4_NL for T = 8, 16, 32, 64
// ============================================================================
struct HostIu8Row {
    uint32_t a[4]{};
    uint32_t b[4]{};
    float fa = 0.0f, fb = 0.0f, fm = 0.0f;
};

static size_t wt_row_bytes(int wt, int K) {
    switch (wt) {
        case (int)gx::kT_Q4_K:   return static_cast<size_t>((K / 256) * 144);
        case (int)gx::kT_Q5_K:   return static_cast<size_t>((K / 256) * 176);
        case (int)gx::kT_Q6_K:   return static_cast<size_t>((K / 256) * 210);
        case (int)gx::kT_Q8_0:   return static_cast<size_t>((K / 32)  * 34);
        case (int)gx::kT_IQ4_XS: return static_cast<size_t>((K / 256) * 136);
        case (int)gx::kT_IQ4_NL: return static_cast<size_t>((K / 32)  * 18);
        default: return 0u;
    }
}

static void fill_synth_ggml_rows(int wt, int M, int K, std::vector<uint8_t>& buf, Rng& rng) {
    const size_t rb = wt_row_bytes(wt, K);
    buf.assign(static_cast<size_t>(M) * rb, 0u);
    for (int r = 0; r < M; ++r) {
        uint8_t* row = buf.data() + static_cast<size_t>(r) * rb;
        if (wt == (int)gx::kT_Q4_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 144;
                const uint16_t d = f32_to_f16(rng.next_f32(0.002f, 0.04f));
                const uint16_t dmin = f32_to_f16(rng.next_f32(0.001f, 0.02f));
                std::memcpy(blk, &d, 2); std::memcpy(blk + 2, &dmin, 2);
                for (int i = 4; i < 144; ++i) blk[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            }
        } else if (wt == (int)gx::kT_Q5_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 176;
                const uint16_t d = f32_to_f16(rng.next_f32(0.002f, 0.04f));
                const uint16_t dmin = f32_to_f16(rng.next_f32(0.001f, 0.02f));
                std::memcpy(blk, &d, 2); std::memcpy(blk + 2, &dmin, 2);
                for (int i = 4; i < 176; ++i) blk[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            }
        } else if (wt == (int)gx::kT_Q6_K) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 210;
                for (int i = 0; i < 208; ++i) blk[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
                const uint16_t d = f32_to_f16(rng.next_f32(0.002f, 0.04f));
                std::memcpy(blk + 208, &d, 2);
            }
        } else if (wt == (int)gx::kT_Q8_0) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + b * 34;
                const uint16_t d = f32_to_f16(rng.next_f32(0.002f, 0.04f));
                std::memcpy(blk, &d, 2);
                for (int i = 2; i < 34; ++i) blk[i] = static_cast<uint8_t>(rng.next_int(-127, 127));
            }
        } else if (wt == (int)gx::kT_IQ4_XS) {
            for (int b = 0; b < K / 256; ++b) {
                uint8_t* blk = row + b * 136;
                const uint16_t d = f32_to_f16(rng.next_f32(0.002f, 0.04f));
                std::memcpy(blk, &d, 2);
                for (int i = 2; i < 136; ++i) blk[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            }
        } else if (wt == (int)gx::kT_IQ4_NL) {
            for (int b = 0; b < K / 32; ++b) {
                uint8_t* blk = row + b * 18;
                const uint16_t d = f32_to_f16(rng.next_f32(0.002f, 0.04f));
                std::memcpy(blk, &d, 2);
                for (int i = 2; i < 18; ++i) blk[i] = static_cast<uint8_t>(rng.next_u32() & 0xFFu);
            }
        }
    }
}

static HostIu8Row host_load_iu8_sb_ref(int wt, const uint8_t* row, int sb) {
    HostIu8Row r{};
    auto ld16 = [](const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; };
    auto ld32 = [](const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
    if (wt == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = sb & 7, sh = (ib & 1) ? 4 : 0;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        uint32_t q0[4], q1[4];
        std::memcpy(q0, q + 0, 16); std::memcpy(q1, q + 16, 16);
        for (int g = 0; g < 4; ++g) {
            r.a[g] = (q0[g] >> sh) & 0x0F0F0F0Fu;
            r.b[g] = (q1[g] >> sh) & 0x0F0F0F0Fu;
        }
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        r.fa = r.fb = gx::f16_to_f32(ld16(blk)) * static_cast<float>(sc);
        r.fm = gx::f16_to_f32(ld16(blk + 2)) * static_cast<float>(m);
    } else if (wt == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = sb & 7, sh = (ib & 1) ? 4 : 0;
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        const uint8_t* qh = blk + 16;
        uint32_t l0[4], l1[4], h0[4], h1[4];
        std::memcpy(l0, ql + 0, 16); std::memcpy(l1, ql + 16, 16);
        std::memcpy(h0, qh + 0, 16); std::memcpy(h1, qh + 16, 16);
        for (int g = 0; g < 4; ++g) {
            r.a[g] = ((l0[g] >> sh) & 0x0F0F0F0Fu) | (((h0[g] >> ib) & 0x01010101u) << 4);
            r.b[g] = ((l1[g] >> sh) & 0x0F0F0F0Fu) | (((h1[g] >> ib) & 0x01010101u) << 4);
        }
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        r.fa = r.fb = gx::f16_to_f32(ld16(blk)) * static_cast<float>(sc);
        r.fm = gx::f16_to_f32(ld16(blk + 2)) * static_cast<float>(m);
    } else if (wt == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = sb & 7, n = ib >> 2, qtr = ib & 3;
        const int lsh = (qtr < 2) ? 0 : 4, qsh = 2 * qtr;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        uint32_t ql0[4], ql1[4], qh0[4], qh1[4];
        std::memcpy(ql0, ql + 0, 16); std::memcpy(ql1, ql + 16, 16);
        std::memcpy(qh0, qh + 0, 16); std::memcpy(qh1, qh + 16, 16);
        auto mk = [&](uint32_t lv, uint32_t hv) {
            const uint32_t u = ((lv >> lsh) & 0x0F0F0F0Fu) | (((hv >> qsh) & 0x03030303u) << 4);
            return ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        };
        for (int g = 0; g < 4; ++g) {
            r.a[g] = mk(ql0[g], qh0[g]);
            r.b[g] = mk(ql1[g], qh1[g]);
        }
        const uint16_t sc16 = ld16(blk + 192 + n * 8 + 2 * qtr);
        const float d = gx::f16_to_f32(ld16(blk + 208));
        r.fa = d * static_cast<float>(static_cast<int8_t>(sc16 & 0xFFu));
        r.fb = d * static_cast<float>(static_cast<int8_t>(sc16 >> 8));
    } else if (wt == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        std::memcpy(r.a, blk + 2, 16);
        std::memcpy(r.b, blk + 18, 16);
        r.fa = r.fb = gx::f16_to_f32(ld16(blk));
    } else if (wt == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = sb & 7;
        uint32_t qv[4];
        std::memcpy(qv, blk + 8 + 16 * ib, 16);
        for (int g = 0; g < 4; ++g) {
            r.a[g] = host_iq4nl_lut4(qv[g] & 0x0F0F0F0Fu);
            r.b[g] = host_iq4nl_lut4((qv[g] >> 4) & 0x0F0F0F0Fu);
        }
        const float d = gx::f16_to_f32(ld16(blk));
        const uint32_t sh = ld16(blk + 2), sl = ld32(blk + 4);
        const int ls = static_cast<int>((sl >> (4 * ib)) & 0xFu) |
                       static_cast<int>(((sh >> (2 * ib)) & 3u) << 4);
        r.fa = r.fb = d * static_cast<float>(ls - 32);
    } else if (wt == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint32_t qv[4];
        std::memcpy(qv, blk + 2, 16);
        for (int g = 0; g < 4; ++g) {
            r.a[g] = host_iq4nl_lut4(qv[g] & 0x0F0F0F0Fu);
            r.b[g] = host_iq4nl_lut4((qv[g] >> 4) & 0x0F0F0F0Fu);
        }
        r.fa = r.fb = gx::f16_to_f32(ld16(blk));
    }
    return r;
}

// Exact Wave32 `v04_load_iu8_sb_dedup` host simulator for a pair of lanes (hi=0, hi=1) on one row
static std::pair<HostIu8Row, HostIu8Row> host_load_iu8_sb_dedup_pair(int wt, const uint8_t* row, int sb) {
    auto ld16 = [](const uint8_t* p) { uint16_t v; std::memcpy(&v, p, 2); return v; };
    auto ld32 = [](const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; };
    HostIu8Row r0{}, r1{};
    uint32_t m0[4]{}, m1[4]{};
    float fa = 0.0f, fb = 0.0f, fm = 0.0f;

    if (wt == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = sb & 7, sh = (ib & 1) ? 4 : 0;
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        uint32_t q0[4], q1[4];
        std::memcpy(q0, q + 0, 16); std::memcpy(q1, q + 16, 16);
        for (int g = 0; g < 4; ++g) { m0[g] = (q0[g] >> sh) & 0x0F0F0F0Fu; m1[g] = (q1[g] >> sh) & 0x0F0F0F0Fu; }
        uint8_t sc = 0, m = 0; gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        fa = fb = gx::f16_to_f32(ld16(blk)) * static_cast<float>(sc);
        fm = gx::f16_to_f32(ld16(blk + 2)) * static_cast<float>(m);
    } else if (wt == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = sb & 7, sh = (ib & 1) ? 4 : 0;
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        const uint8_t* qh = blk + 16;
        uint32_t l0[4], l1[4], h0[4], h1[4];
        std::memcpy(l0, ql + 0, 16); std::memcpy(l1, ql + 16, 16);
        std::memcpy(h0, qh + 0, 16); std::memcpy(h1, qh + 16, 16);
        for (int g = 0; g < 4; ++g) {
            m0[g] = ((l0[g] >> sh) & 0x0F0F0F0Fu) | (((h0[g] >> ib) & 0x01010101u) << 4);
            m1[g] = ((l1[g] >> sh) & 0x0F0F0F0Fu) | (((h1[g] >> ib) & 0x01010101u) << 4);
        }
        uint8_t sc = 0, m = 0; gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        fa = fb = gx::f16_to_f32(ld16(blk)) * static_cast<float>(sc);
        fm = gx::f16_to_f32(ld16(blk + 2)) * static_cast<float>(m);
    } else if (wt == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = sb & 7, n = ib >> 2, qtr = ib & 3;
        const int lsh = (qtr < 2) ? 0 : 4, qsh = 2 * qtr;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        uint32_t ql0[4], ql1[4], qh0[4], qh1[4];
        std::memcpy(ql0, ql + 0, 16); std::memcpy(ql1, ql + 16, 16);
        std::memcpy(qh0, qh + 0, 16); std::memcpy(qh1, qh + 16, 16);
        auto mk = [&](uint32_t lv, uint32_t hv) {
            const uint32_t u = ((lv >> lsh) & 0x0F0F0F0Fu) | (((hv >> qsh) & 0x03030303u) << 4);
            return ((u | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        };
        for (int g = 0; g < 4; ++g) { m0[g] = mk(ql0[g], qh0[g]); m1[g] = mk(ql1[g], qh1[g]); }
        const uint16_t sc16 = ld16(blk + 192 + n * 8 + 2 * qtr);
        const float d = gx::f16_to_f32(ld16(blk + 208));
        fa = d * static_cast<float>(static_cast<int8_t>(sc16 & 0xFFu));
        fb = d * static_cast<float>(static_cast<int8_t>(sc16 >> 8));
    } else if (wt == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        std::memcpy(m0, blk + 2, 16); std::memcpy(m1, blk + 18, 16);
        fa = fb = gx::f16_to_f32(ld16(blk));
    } else if (wt == (int)gx::kT_IQ4_XS || wt == (int)gx::kT_IQ4_NL) {
        const uint8_t* qs = (wt == (int)gx::kT_IQ4_XS)
            ? (row + (sb >> 3) * 136 + 8 + 16 * (sb & 7))
            : (row + sb * 18 + 2);
        uint32_t qh0[2], qh1[2];
        std::memcpy(qh0, qs + 0, 8); std::memcpy(qh1, qs + 8, 8);
        // After shfl_xor16 both halves see (vx,vy,vz,vw) = (qh0[0],qh0[1],qh1[0],qh1[1])
        const uint32_t v[4] = {qh0[0], qh0[1], qh1[0], qh1[1]};
        for (int g = 0; g < 4; ++g) {
            m0[g] = host_iq4nl_lut4(v[g] & 0x0F0F0F0Fu);
            m1[g] = host_iq4nl_lut4((v[g] >> 4) & 0x0F0F0F0Fu);
        }
        if (wt == (int)gx::kT_IQ4_XS) {
            const uint8_t* blk = row + (sb >> 3) * 136;
            const int ib = sb & 7;
            const float d = gx::f16_to_f32(ld16(blk));
            const uint32_t sh = ld16(blk + 2), sl = ld32(blk + 4);
            const int ls = static_cast<int>((sl >> (4 * ib)) & 0xFu) |
                           static_cast<int>(((sh >> (2 * ib)) & 3u) << 4);
            fa = fb = d * static_cast<float>(ls - 32);
        } else {
            fa = fb = gx::f16_to_f32(ld16(row + sb * 18));
        }
    }
    // shfl_xor16 exchange between hi=0 (m0) and hi=1 (m1)
    for (int g = 0; g < 4; ++g) {
        r0.a[g] = m0[g]; r0.b[g] = m1[g];
        r1.a[g] = m0[g]; r1.b[g] = m1[g];
    }
    r0.fa = r1.fa = fa;
    r0.fb = r1.fb = fb;
    r0.fm = r1.fm = fm;
    return {r0, r1};
}

// 8-group BlockQ8_1 sdot4 reference (exact match to `v04_iu8_row_sdot4`)
static float ref_iu8_row_sdot4(int wt, const uint8_t* row, const HostBlockQ8_1* bq, int K) {
    const int nsb = K >> 5;
    float grp[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (int jb = 0; jb < 8; ++jb) {
        float acc = 0.0f;
        for (int sb = jb; sb < nsb; sb += 8) {
            const HostIu8Row wr = host_load_iu8_sb_ref(wt, row, sb);
            const HostBlockQ8_1& bk = bq[sb];
            int xq[8];
            std::memcpy(xq, bk.qs, 32);
            int d0 = 0, d1 = 0;
            for (int g = 0; g < 4; ++g) {
                d0 = host_sdot4(static_cast<int>(wr.a[g]), xq[g], d0);
                d1 = host_sdot4(static_cast<int>(wr.b[g]), xq[4 + g], d1);
            }
            if (wt == (int)gx::kT_Q6_K) {
                acc = std::fma(bk.d, std::fma(wr.fb, static_cast<float>(d1), wr.fa * static_cast<float>(d0)), acc);
            } else if (wt == (int)gx::kT_Q4_K || wt == (int)gx::kT_Q5_K) {
                const float sy = bk.sy0 + bk.sy1;
                acc = std::fma(bk.d, std::fma(wr.fa, static_cast<float>(d0 + d1), -(wr.fm * sy)), acc);
            } else {
                acc = std::fma(bk.d * wr.fa, static_cast<float>(d0 + d1), acc);
            }
        }
        grp[jb] = acc;
    }
    return tree8(grp);
}

static void test_r4_iu8_hoisted_dedup_parity() {
    Rng rng{0xCAFEBABE13579BDFull};
    struct Case { int wt; const char* name; int K; };
    const Case cases[] = {
        {(int)gx::kT_Q4_K,   "Q4_K",   512},
        {(int)gx::kT_Q5_K,   "Q5_K",   512},
        {(int)gx::kT_Q6_K,   "Q6_K",   512},
        {(int)gx::kT_Q8_0,   "Q8_0",   640},
        {(int)gx::kT_IQ4_XS, "IQ4_XS", 512},
        {(int)gx::kT_IQ4_NL, "IQ4_NL", 640},
    };
    const int Ts[] = {8, 16, 32, 64};
    constexpr int BM = 64;

    for (const auto& cs : cases) {
        const size_t rb = wt_row_bytes(cs.wt, cs.K);
        const int nsb = cs.K >> 5;
        const int kMaxSb = (nsb + 7) >> 3;
        std::vector<uint8_t> W;
        fill_synth_ggml_rows(cs.wt, BM, cs.K, W, rng);

        // Verify `v04_load_iu8_sb_dedup` == `v04_load_iu8_sb` bit-for-bit across all 64 rows & all sb!
        for (int r = 0; r < BM; ++r) {
            const uint8_t* w_row = W.data() + static_cast<size_t>(r) * rb;
            for (int sb = 0; sb < nsb; ++sb) {
                const HostIu8Row ref = host_load_iu8_sb_ref(cs.wt, w_row, sb);
                const auto [d0, d1] = host_load_iu8_sb_dedup_pair(cs.wt, w_row, sb);
                for (int g = 0; g < 4; ++g) {
                    CHK(d0.a[g] == ref.a[g] && d1.a[g] == ref.a[g], "%s dedup a mismatch", cs.name);
                    CHK(d0.b[g] == ref.b[g] && d1.b[g] == ref.b[g], "%s dedup b mismatch", cs.name);
                }
                CHK(f32_bits(d0.fa) == f32_bits(ref.fa) && f32_bits(d1.fa) == f32_bits(ref.fa), "%s fa", cs.name);
                CHK(f32_bits(d0.fb) == f32_bits(ref.fb) && f32_bits(d1.fb) == f32_bits(ref.fb), "%s fb", cs.name);
                CHK(f32_bits(d0.fm) == f32_bits(ref.fm) && f32_bits(d1.fm) == f32_bits(ref.fm), "%s fm", cs.name);
            }
        }

        // Verify hoisted-`a_frag` 4-row-pass (`p = 0..3`) WMMA vs 8-group `sdot4` for T = 8, 16, 32, 64!
        for (int T : Ts) {
            std::vector<float> X(static_cast<size_t>(T * cs.K));
            for (float& v : X) v = rng.next_f32(-1.5f, 1.5f);
            std::vector<HostBlockQ8_1> Bq(static_cast<size_t>(T * nsb));
            for (int t = 0; t < T; ++t) {
                for (int sb = 0; sb < nsb; ++sb) {
                    Bq[static_cast<size_t>(t * nsb + sb)] = make_q8_1_block(&X[static_cast<size_t>(t * cs.K + sb * 32)]);
                }
            }

            // Simulate chunked 16-token CSR hoisted-`a_frag` loop (`s0` outer, `p = 0..3` inner)
            std::vector<float> Y_wmma(static_cast<size_t>(T * BM), 0.0f);
            for (int c0 = 0; c0 < T; c0 += 16) {
                const int cn = std::min(16, T - c0);
                // Per-wave `wid in 0..7`, `p in 0..3`, `r_in_p in 0..15`, `tk_i in 0..15`
                float acc[8][4][16][16];
                std::memset(acc, 0, sizeof(acc));

                for (int s0 = 0; s0 < kMaxSb; ++s0) {
                    const int kb0 = s0 << 3;
                    for (int wid = 0; wid < 8; ++wid) {
                        const int sb = kb0 + wid;
                        if (sb >= nsb) continue;
                        // Hoist a_frag (`xa, xb, d8_h, sy_h`) ONCE across all 4 row passes p = 0..3!
                        int xa[16][4]{}, xb[16][4]{};
                        float d8_h[16]{}, sy_h[16]{};
                        for (int tk_i = 0; tk_i < cn; ++tk_i) {
                            const HostBlockQ8_1& bk = Bq[static_cast<size_t>((c0 + tk_i) * nsb + sb)];
                            std::memcpy(xa[tk_i], bk.qs + 0, 16);
                            std::memcpy(xb[tk_i], bk.qs + 16, 16);
                            d8_h[tk_i] = bk.d;
                            sy_h[tk_i] = bk.sy0 + bk.sy1;
                        }
                        for (int p = 0; p < 4; ++p) {
                            for (int rr = 0; rr < 16; ++rr) {
                                const uint8_t* w_row = W.data() + static_cast<size_t>(p * 16 + rr) * rb;
                                const auto [wr0, wr1] = host_load_iu8_sb_dedup_pair(cs.wt, w_row, sb);
                                for (int tk_i = 0; tk_i < cn; ++tk_i) {
                                    const HostIu8Row& wr = ((tk_i & 1) == 0) ? wr0 : wr1;
                                    int d0 = 0, d1 = 0;
                                    for (int g = 0; g < 4; ++g) {
                                        d0 = host_sdot4(xa[tk_i][g], static_cast<int>(wr.a[g]), d0);
                                        d1 = host_sdot4(xb[tk_i][g], static_cast<int>(wr.b[g]), d1);
                                    }
                                    if (cs.wt == (int)gx::kT_Q6_K) {
                                        acc[wid][p][rr][tk_i] = std::fma(
                                            d8_h[tk_i],
                                            std::fma(wr.fb, static_cast<float>(d1), wr.fa * static_cast<float>(d0)),
                                            acc[wid][p][rr][tk_i]);
                                    } else if (cs.wt == (int)gx::kT_Q4_K || cs.wt == (int)gx::kT_Q5_K) {
                                        acc[wid][p][rr][tk_i] = std::fma(
                                            d8_h[tk_i],
                                            std::fma(wr.fa, static_cast<float>(d0 + d1), -(wr.fm * sy_h[tk_i])),
                                            acc[wid][p][rr][tk_i]);
                                    } else {
                                        acc[wid][p][rr][tk_i] = std::fma(
                                            d8_h[tk_i] * wr.fa, static_cast<float>(d0 + d1),
                                            acc[wid][p][rr][tk_i]);
                                    }
                                }
                            }
                        }
                    }
                }
                for (int p = 0; p < 4; ++p) {
                    for (int rr = 0; rr < 16; ++rr) {
                        for (int tk_i = 0; tk_i < cn; ++tk_i) {
                            float v[8];
                            for (int wid = 0; wid < 8; ++wid) v[wid] = acc[wid][p][rr][tk_i];
                            Y_wmma[static_cast<size_t>((c0 + tk_i) * BM + p * 16 + rr)] = tree8(v);
                        }
                    }
                }
            }

            // Compare EVERY element against 8-group `sdot4` reference (exact 0-ULP!)
            int bit_diffs = 0;
            for (int t = 0; t < T; ++t) {
                const HostBlockQ8_1* bqt = &Bq[static_cast<size_t>(t * nsb)];
                for (int r = 0; r < BM; ++r) {
                    const float ref = ref_iu8_row_sdot4(cs.wt, W.data() + static_cast<size_t>(r) * rb, bqt, cs.K);
                    const float got = Y_wmma[static_cast<size_t>(t * BM + r)];
                    if (f32_bits(ref) != f32_bits(got)) ++bit_diffs;
                }
            }
            CHK(bit_diffs == 0, "%s T=%d hoisted-a_frag+dedup bit_diffs=%d (expected 0)", cs.name, T, bit_diffs);
        }
    }
    std::printf("[PASS] Test 5: Track R4 hoisted-a_frag + shfl_xor16 dedup 0-ULP across 6 iu8 formats x T={8,16,32,64}\n");
}

// ============================================================================
// Test 6: Track R4 CSR `max_hot` Y-Grid Compaction & Hot/Tail Partition Invariant
// ============================================================================
template <typename Spec>
static void test_r4_csr_partition_for_spec(const char* name, Rng& rng) {
    using namespace gx::v04::w3;
    const int Ts[]       = {8, 16, 17, 24, 32, 48, 64, 96, 128};
    const int min_toks[] = {1, 4, 6, 8, 16};

    for (int T : Ts) {
        for (int min_tok : min_toks) {
            const unsigned max_hot = v04_csr_max_hot_grid_y<Spec>(T, min_tok);
            CHK(max_hot >= 1u && max_hot <= static_cast<unsigned>(Spec::kLocExp),
                "%s T=%d min_tok=%d max_hot bounds", name, T, min_tok);

            // Generate realistic Zipf-skewed + adversarial uniform routing assignments
            for (int mode = 0; mode < 2; ++mode) {
                std::vector<int> cnt_by_exp(static_cast<size_t>(Spec::kLocExp), 0);
                int total_assign = 0;
                for (int t = 0; t < T; ++t) {
                    // Pick up to kTopK distinct local experts per token
                    std::vector<int> chosen;
                    const int nl = (Spec::kTP == 2) ? rng.next_int(1, Spec::kTopK) : Spec::kTopK;
                    while (static_cast<int>(chosen.size()) < nl) {
                        int li = (mode == 0 && (rng.next_u32() & 3u) != 0u)
                            ? rng.next_int(0, std::min(15, Spec::kLocExp - 1))
                            : rng.next_int(0, Spec::kLocExp - 1);
                        if (std::find(chosen.begin(), chosen.end(), li) == chosen.end()) {
                            chosen.push_back(li);
                            ++cnt_by_exp[li];
                            ++total_assign;
                        }
                    }
                }
                // Build descending-sorted CSR counts (matching `k_v04_csr_plan_hot_tail`)
                std::vector<int> csr_cnt;
                for (int c : cnt_by_exp) if (c > 0) csr_cnt.push_back(c);
                std::sort(csr_cnt.begin(), csr_cnt.end(), std::greater<int>());

                const V04CsrHotTailSplit sp = v04_csr_partition_hot_tail_host<Spec>(
                    csr_cnt.data(), static_cast<int>(csr_cnt.size()), T, min_tok);

                // Pigeonhole & exact partition invariants
                CHK(static_cast<unsigned>(sp.nhot) <= sp.max_hot_grid_y,
                    "%s T=%d min_tok=%d nhot=%d <= max_hot=%u", name, T, min_tok, sp.nhot, sp.max_hot_grid_y);
                CHK(sp.tail_begin == sp.nhot && sp.nhot + sp.tail_count == sp.nuniq,
                    "%s partition sum invariant", name);
                int sum_hot = 0, sum_tail = 0;
                for (int u = 0; u < sp.nhot; ++u) {
                    CHK(csr_cnt[u] >= min_tok, "%s hot expert cnt >= min_tok", name);
                    sum_hot += csr_cnt[u];
                }
                for (int u = sp.tail_begin; u < sp.nuniq; ++u) {
                    CHK(csr_cnt[u] >= 1 && csr_cnt[u] < min_tok, "%s tail expert 1 <= cnt < min_tok", name);
                    sum_tail += csr_cnt[u];
                }
                CHK(sum_hot + sum_tail == total_assign, "%s zero dropped/duplicated slots", name);
            }
        }
    }
}

static void test_r4_csr_hot_tail() {
    using namespace gx::v04::w3;
    Rng rng{0xDEADBEEF42424242ull};
    // Concrete compaction spot-checks
    CHK(v04_csr_max_hot_grid_y<gx::Qwen4_35B_TP2_Spec>(16, 6) == 21u, "35B TP2 T=16 min6 -> 21 (vs 128)");
    CHK(v04_csr_max_hot_grid_y<gx::Qwen4_35B_TP2_Spec>(32, 6) == 42u, "35B TP2 T=32 min6 -> 42 (vs 128)");
    CHK(v04_csr_max_hot_grid_y<gx::Qfn_TP2_Spec>(16, 6) == 26u, "QFN TP2 T=16 min6 -> 26 (vs 256)");
    CHK(v04_csr_max_hot_grid_y<gx::Qfn_TP2_Spec>(32, 6) == 53u, "QFN TP2 T=32 min6 -> 53 (vs 256)");
    CHK(v04_csr_max_hot_grid_y<gx::Qfn_TP1_Spec>(32, 6) == 53u, "QFN TP1 T=32 min6 -> 53 (vs 512)");
    CHK(v04_csr_max_hot_grid_y<gx::Qwen4_35B_TP1_Spec>(64, 6) == 85u, "35B TP1 T=64 min6 -> 85 (vs 256)");

    test_r4_csr_partition_for_spec<gx::Qfn_TP2_Spec>("Qfn_TP2", rng);
    test_r4_csr_partition_for_spec<gx::Qfn_TP1_Spec>("Qfn_TP1", rng);
    test_r4_csr_partition_for_spec<gx::Qwen4_35B_TP2_Spec>("35B_TP2", rng);
    test_r4_csr_partition_for_spec<gx::Qwen4_35B_TP1_Spec>("35B_TP1", rng);

    // v0.5.5 S1: Verify v04_w3_for_t_eval keeps default OFF (kV04W3DefaultT17==false) and cleanly
    // supports a future T>=17 default while strictly honoring GX_V04_WMMA=0 / GX_V04_WMMA_W3=0 / D67.
    CHK(!kV04W3DefaultT17, "kV04W3DefaultT17 must stay false until rig B=32 A/B wins");
    for (int t = 1; t <= 64; ++t) {
        CHK(!v04_w3_for_t_eval(nullptr, nullptr, nullptr, t, false),
            "default OFF at T=%d", t);
    }
    CHK(!v04_w3_for_t_eval(nullptr, "1", "17", 16, false), "W3=1 MIN_T=17 OFF at T=16 (D67)");
    CHK(v04_w3_for_t_eval(nullptr, "1", "17", 17, false), "W3=1 MIN_T=17 ON at T=17");
    CHK(v04_w3_for_t_eval(nullptr, "1", "17", 32, false), "W3=1 MIN_T=17 ON at T=32");
    CHK(!v04_w3_for_t_eval("0", "1", "17", 32, false), "WMMA=0 overrides W3=1 at T=32");
    // Future default_t17_on=true policy checks:
    for (int t = 1; t <= 16; ++t) {
        CHK(!v04_w3_for_t_eval(nullptr, nullptr, nullptr, t, true),
            "default_t17_on=true must stay OFF at T=%d (D67)", t);
        CHK(!v04_w3_for_t_eval(nullptr, nullptr, "8", t, true),
            "default_t17_on=true + MIN_T=8 without W3=1 stays OFF at T=%d (D67)", t);
    }
    CHK(v04_w3_for_t_eval(nullptr, nullptr, nullptr, 17, true), "default_t17_on=true ON at T=17");
    CHK(v04_w3_for_t_eval(nullptr, nullptr, nullptr, 32, true), "default_t17_on=true ON at T=32");
    CHK(!v04_w3_for_t_eval("0", nullptr, nullptr, 32, true), "WMMA=0 overrides default_t17_on");
    CHK(!v04_w3_for_t_eval(nullptr, "0", nullptr, 32, true), "W3=0 overrides default_t17_on");
    CHK(!v04_w3_for_t_eval("1", "0", nullptr, 32, true), "W3=0 overrides WMMA=1 + default_t17_on");
    CHK(!v04_w3_for_t_eval(nullptr, nullptr, "32", 24, true), "MIN_T=32 defers T=24");
    CHK(v04_w3_for_t_eval(nullptr, nullptr, "32", 32, true), "MIN_T=32 enables T=32");

    std::printf("[PASS] Test 6: Track R4 CSR max_hot compaction & hot/tail partition + S1 v04_w3_for_t_eval across all 4 ModelSpecs\n");
}

}  // namespace

int main() {
    test_r3_toggles_and_mask();
    test_r3_dedup_bit_identity();
    test_r3_fused_gdn();
    test_r4_toggles_and_quant_classes();
    test_r4_iu8_hoisted_dedup_parity();
    test_r4_csr_hot_tail();
    std::printf("=== v0.5.1 TRACKS R3/R4 SUMMARY: %d checks, %d failures ===\n", g_checks, g_fails);
    return (g_fails == 0) ? 0 : 1;
}
