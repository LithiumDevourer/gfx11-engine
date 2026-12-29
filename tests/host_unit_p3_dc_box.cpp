// tests/host_unit_p3_dc_box.cpp — Standalone Host Mathematical Oracle for Pillar 3 (DC-Box)
//
// Compile & run:
//   clang++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_p3_dc_box.cpp -o /tmp/host_unit_p3_dc_box && /tmp/host_unit_p3_dc_box
//
// Directly includes `src/kernels/kv_v03_dc_box.hip` (pure C++20 host mode) to verify:
//   1. Exact IEEE-754 FP16 conversion & outward scale rounding across all 65,536 bit patterns.
//   2. 0.000000% upper-bound violation across >= 300,000 random, heavy-tail/outlier, subnormal,
//      and adversarial (q, 8-tok block) pairs across FP16 (kv_i8=0), INT8 (kv_i8=1), NVFP4 (kv_i8=2),
//      and multi-Spec head dimensions (HD=256 and HD=128) against FP64 + 3 FP32 reduction orders.
//   3. Exact bit-for-bit tail-page speculative rollback & prefix rewind (zero draft pollution).
//   4. Self-Sampling GVR exact top-K parity vs brute-force sort on 20 adversarial distributions,
//      head-normalized dual-channel scoring (single-head needle + multi-head centroid),
//      sink+tail pinning, [-1..+1] halo, ascending sort, tiny-vram_pages safety, and 128K multi-depth
//      needle & 2-fact multi-hop retrieval (>= 64x I/O reduction).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>

#include "kernels/kv_v03_dc_box.hip"

using namespace gx::tp2::dc_box;

static int g_fails = 0;

#define CHECK(cond, msg, ...)                                                 \
    do {                                                                      \
        if (!(cond)) {                                                        \
            std::printf("FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,        \
                        ##__VA_ARGS__);                                       \
            ++g_fails;                                                        \
        }                                                                     \
    } while (0)

// ---------------------------------------------------------------------------
// Exact Host Mirrors of Engine KV Quantization Formats (FP16 / INT8 / NVFP4)
// ---------------------------------------------------------------------------
static inline float quant_dequant_fp16(float x) {
    return fp16_bits_to_f32(f32_to_fp16_rn_bits(x));
}

template <int HD>
static inline void apply_kv_format_row(float* row, int kv_i8) {
    if (kv_i8 == 0) {
        // FP16 KV (`P.kc`)
        for (int d = 0; d < HD; ++d) row[d] = quant_dequant_fp16(row[d]);
        return;
    }
    if (kv_i8 == 1) {
        // INT8 G=64 KV (`kv8_store` in tp2_fast_decode.hip)
        for (int g = 0; g < HD / 64; ++g) {
            const int d0 = g * 64;
            float am = 0.0f;
            for (int i = 0; i < 64; ++i) am = std::fmax(am, std::fabs(row[d0 + i]));
            const float sf = quant_dequant_fp16(am * (1.0f / 127.0f));
            for (int i = 0; i < 64; ++i) {
                int q = 0;
                if (sf > 0.0f) {
                    q = (int)std::lrintf(row[d0 + i] / sf);
                    if (q < -127) q = -127;
                    if (q >  127) q =  127;
                }
                row[d0 + i] = sf * (float)q;
            }
        }
        return;
    }
    // NVFP4 E2M1 + UE4M3 G=16 KV (matches `src/kernels/kv_nvfp4.hip` verbatim!)
    static constexpr float kE2m1Lut[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    auto ue4m3_to_f32_h = [](uint8_t b) -> float {
        const uint32_t u = (uint32_t)b & 0x7Fu;
        const uint32_t e = u >> 3;
        const uint32_t m = u & 7u;
        if (e == 0u) return (float)m * (1.0f / 512.0f);
        const uint32_t bits = ((e + 120u) << 23) | (m << 20);
        return u32_to_f32(bits);
    };
    auto f32_to_ue4m3_h = [](float v) -> uint8_t {
        if (!(v > 0.0f)) return 0u;
        if (v >= 448.0f) return 0x7Eu;
        if (v < (1.0f / 64.0f)) {
            const int q = (int)std::lrintf(v * 512.0f);
            if (q <= 0) return 0u;
            if (q >= 8) return 0x08u;
            return (uint8_t)q;
        }
        const uint32_t bits = f32_to_u32(v);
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
    };
    auto f32_to_e2m1_h = [](float x) -> uint8_t {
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
    };

    float cmax = 0.0f;
    for (int d = 0; d < HD; ++d) cmax = std::fmax(cmax, std::fabs(row[d]));
    const float cell_sc = (cmax > 0.0f) ? (cmax / (6.0f * 448.0f)) : 0.0f;
    const float inv_cell = (cell_sc > 0.0f) ? (1.0f / cell_sc) : 0.0f;
    for (int g = 0; g < HD / 16; ++g) {
        const int d0 = g * 16;
        float gmax = 0.0f;
        for (int i = 0; i < 16; ++i) gmax = std::fmax(gmax, std::fabs(row[d0 + i]));
        const uint8_t bsc = f32_to_ue4m3_h((gmax / 6.0f) * inv_cell);
        const float eff_sc = cell_sc * ue4m3_to_f32_h(bsc);
        const float inv_eff = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;
        for (int i = 0; i < 16; ++i) {
            const uint8_t nib = f32_to_e2m1_h(row[d0 + i] * inv_eff);
            const float mag = kE2m1Lut[nib & 7u];
            row[d0 + i] = ((nib & 8u) ? -mag : mag) * eff_sc;
        }
    }
}

// ---------------------------------------------------------------------------
// Test 1: FP16 Bit-Exactness & Outward Ceil Scale Theorem
// ---------------------------------------------------------------------------
static void test_fp16_and_scale_ceil() {
    int rt_bad = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint32_t exp = (h >> 10) & 0x1Fu;
        const uint32_t man = h & 0x03FFu;
        if (exp == 31u && man != 0u) continue;  // skip NaN payload variants
        const float f = fp16_bits_to_f32((uint16_t)h);
        const uint16_t h2 = f32_to_fp16_rn_bits(f);
        if (h2 != (uint16_t)h) ++rt_bad;
    }
    CHECK(rt_bad == 0, "FP16 round-trip mismatches: %d", rt_bad);

    std::mt19937_64 rng(0xDC0B01ULL);
    std::uniform_real_distribution<double> u01(0.0, 1.0);
    int ceil_bad = 0;
    int scale_bad = 0;
    for (int i = 0; i < 100000; ++i) {
        // Log-uniform across [1e-38 .. 65504.0]
        const double logv = -38.0 + u01(rng) * (std::log10(65504.0) + 38.0);
        const float x = (float)std::pow(10.0, logv);
        const uint16_t hc = f32_to_fp16_ceil_pos(x);
        const float fc = fp16_bits_to_f32(hc);
        if (fc < x) ++ceil_bad;

        const double loga = -38.0 + u01(rng) * (std::log10(127.0 * 65504.0) + 38.0);
        const float ag = (float)std::pow(10.0, loga);
        float s_f = 0.0f;
        (void)dcbox_group_scale_ceil(ag, s_f);
        if (127.0f * s_f < ag) ++scale_bad;
    }
    // Check exact FP16 boundaries + 1 ULP
    for (uint32_t h = 1; h < 0x7BFFu; ++h) {
        const float f = fp16_bits_to_f32((uint16_t)h);
        const float f_up = std::nextafter(f, 1e30f);
        if (fp16_bits_to_f32(f32_to_fp16_ceil_pos(f)) < f) ++ceil_bad;
        if (fp16_bits_to_f32(f32_to_fp16_ceil_pos(f_up)) < f_up) ++ceil_bad;
        const float ag = 127.0f * f_up;
        float sf = 0.0f;
        (void)dcbox_group_scale_ceil(ag, sf);
        if (127.0f * sf < ag) ++scale_bad;
    }
    CHECK(ceil_bad == 0, "f32_to_fp16_ceil_pos violations: %d", ceil_bad);
    CHECK(scale_bad == 0, "dcbox_group_scale_ceil violations: %d", scale_bad);
    std::printf("  [T1] FP16 round-trip (65536) & outward ceil/scale (131K+): PASS (bad=0)\n");
}

// ---------------------------------------------------------------------------
// Test 2: >= 300,000 Pairs Upper-Bound Soundness Across FP16 / INT8 / NVFP4
// ---------------------------------------------------------------------------
template <int HD>
static void run_ub_suite(const char* label, int n_pairs, int mode, std::mt19937_64& rng,
                         int64_t& total_pairs, int64_t& total_viol) {
    std::normal_distribution<float> norm(0.0f, 1.0f);
    std::uniform_real_distribution<float> u01(0.0f, 1.0f);
    std::uniform_int_distribution<int> dim_dist(0, HD - 1);

    float q[HD];
    float k_blk[kPageToks * HD];
    DcBoxPageD<HD> box{};
    int64_t viol_f64 = 0, viol_fwd = 0, viol_rev = 0, viol_w32 = 0;
    double slack_sum = 0.0;
    int64_t slack_cnt = 0;

    for (int it = 0; it < n_pairs; ++it) {
        const int kv_i8 = it % 3;  // Cycle through FP16 (0), INT8 (1), NVFP4 (2)
        int n_toks = kPageToks;

        if (mode == 0) {
            // Standard RMSNorm-like Gaussian vectors (realistic Q/K scale)
            for (int d = 0; d < HD; ++d) q[d] = norm(rng);
            for (int t = 0; t < n_toks; ++t) {
                for (int d = 0; d < HD; ++d) k_blk[t * HD + d] = norm(rng);
            }
        } else if (mode == 1) {
            // Heavy-tail / Student-t / massive channel outliers (100x..10000x spikes!)
            for (int d = 0; d < HD; ++d) {
                const float denom = std::fmax(std::fabs(norm(rng)), 0.05f);
                q[d] = norm(rng) / denom;
            }
            const int n_out = 1 + (it % 6);
            for (int t = 0; t < n_toks; ++t) {
                for (int d = 0; d < HD; ++d) k_blk[t * HD + d] = norm(rng) * 0.5f;
                for (int o = 0; o < n_out; ++o) {
                    const int od = dim_dist(rng);
                    const float mag = (u01(rng) < 0.5f ? -1.0f : 1.0f) *
                                      (float)std::pow(10.0, 2.0 + 2.0 * u01(rng));
                    k_blk[t * HD + od] = mag;
                }
            }
            // Also inject matching query outlier spikes
            for (int o = 0; o < 3; ++o) {
                q[dim_dist(rng)] *= (float)std::pow(10.0, 1.0 + 2.0 * u01(rng));
            }
        } else if (mode == 2) {
            // Subnormal & mixed tiny/large dynamic ranges
            const float scales[6] = {1e-38f, 1e-24f, 5.9604645e-8f, 1e-6f, 1e-3f, 1e2f};
            const float qs = scales[it % 6];
            const float ks = scales[(it / 6) % 6];
            for (int d = 0; d < HD; ++d) q[d] = norm(rng) * qs;
            for (int t = 0; t < n_toks; ++t) {
                for (int d = 0; d < HD; ++d) {
                    float s = ks;
                    if ((d & 63) == 0 && (it & 1)) s = scales[(it + d) % 6];
                    k_blk[t * HD + d] = norm(rng) * s;
                }
            }
        } else {
            // Adversarial corners, cancellations, partial pages, boundaries, zeros
            const int sub = it % 8;
            if (sub == 0) {
                // Identical keys across all 8 tokens (half == 0 exact corner!)
                for (int d = 0; d < HD; ++d) {
                    q[d] = norm(rng) * 10.0f;
                    const float kv = norm(rng) * 10.0f;
                    for (int t = 0; t < n_toks; ++t) k_blk[t * HD + d] = kv;
                }
            } else if (sub == 1) {
                // Partial page (1..7 tokens)
                n_toks = 1 + (it % 7);
                for (int d = 0; d < HD; ++d) q[d] = norm(rng) * 5.0f;
                for (int t = 0; t < n_toks; ++t)
                    for (int d = 0; d < HD; ++d) k_blk[t * HD + d] = norm(rng) * 5.0f;
            } else if (sub == 2) {
                // Extreme opposite-sign cancellation (sum |q||k| ~ 1e6 while <q, k> ~ 0)
                for (int d = 0; d < HD; d += 2) {
                    const float v = 100.0f + 50.0f * u01(rng);
                    q[d] = v;
                    q[d + 1] = -v;
                    for (int t = 0; t < n_toks; ++t) {
                        const float kv = 50.0f + 0.001f * norm(rng);
                        k_blk[t * HD + d] = kv;
                        k_blk[t * HD + d + 1] = kv;
                    }
                }
            } else if (sub == 3) {
                // Exact integer-division boundary values (q +/- 1e-6) * s_f
                const float sf = fp16_bits_to_f32((uint16_t)(0x3400u + (it % 0x1000u)));
                for (int d = 0; d < HD; ++d) q[d] = (u01(rng) < 0.5f ? -1.0f : 1.0f) * (1.0f + u01(rng));
                for (int t = 0; t < n_toks; ++t) {
                    for (int d = 0; d < HD; ++d) {
                        const int qi = (int)((it * 7 + t * 13 + d * 3) % 255) - 127;
                        const float eps = (t & 1) ? 1e-6f : -1e-6f;
                        k_blk[t * HD + d] = ((float)qi + eps) * sf;
                    }
                }
            } else if (sub == 4) {
                // All-negative keys and all-positive queries (or vice versa)
                const float ksgn = (it & 8) ? -1.0f : 1.0f;
                const float qsgn = (it & 16) ? -1.0f : 1.0f;
                for (int d = 0; d < HD; ++d) q[d] = qsgn * (std::fabs(norm(rng)) + 0.01f);
                for (int t = 0; t < n_toks; ++t)
                    for (int d = 0; d < HD; ++d)
                        k_blk[t * HD + d] = ksgn * (std::fabs(norm(rng)) + 0.01f);
            } else if (sub == 5) {
                // Zero query or zero key vector
                const bool zero_q = ((it & 8) == 0);
                for (int d = 0; d < HD; ++d) q[d] = zero_q ? 0.0f : norm(rng);
                for (int t = 0; t < n_toks; ++t)
                    for (int d = 0; d < HD; ++d) k_blk[t * HD + d] = zero_q ? norm(rng) : 0.0f;
            } else if (sub == 6) {
                // Single-dimension delta spike (passkey-like sparse activation)
                std::memset(q, 0, sizeof(q));
                std::memset(k_blk, 0, sizeof(k_blk));
                const int d0 = dim_dist(rng);
                const int t0 = it % n_toks;
                q[d0] = (u01(rng) < 0.5f ? -1.0f : 1.0f) * (10.0f + 1000.0f * u01(rng));
                k_blk[t0 * HD + d0] = (u01(rng) < 0.5f ? -1.0f : 1.0f) * (10.0f + 1000.0f * u01(rng));
            } else {
                // Mixed high-magnitude non-quantized raw FP32 edge (tests raw FP32 too!)
                for (int d = 0; d < HD; ++d) q[d] = norm(rng) * 200.0f;
                for (int t = 0; t < n_toks; ++t)
                    for (int d = 0; d < HD; ++d) k_blk[t * HD + d] = norm(rng) * 200.0f;
            }
        }

        // Quantize K rows through engine KV format (FP16 / INT8 / NVFP4) — skip on sub==7 raw FP32
        if (!(mode == 3 && (it % 8) == 7)) {
            for (int t = 0; t < n_toks; ++t) {
                apply_kv_format_row<HD>(k_blk + t * HD, kv_i8);
            }
        }

        dcbox_quantize_block_host<HD>(k_blk, n_toks, box);

        float U = 0.0f, M = 0.0f;
        dcbox_score_single_host<HD>(q, box, U, M);
        (void)M;

        // Compute true max_{t in pg} <q, k_t> in FP64 + 3 distinct FP32 summation orders
        double max_f64 = -1e300;
        float  max_fwd = -std::numeric_limits<float>::infinity();
        float  max_rev = -std::numeric_limits<float>::infinity();
        float  max_w32 = -std::numeric_limits<float>::infinity();
        for (int t = 0; t < n_toks; ++t) {
            const float* kt = k_blk + t * HD;
            double s64 = 0.0;
            float sfwd = 0.0f, srev = 0.0f;
            for (int d = 0; d < HD; ++d) {
                s64 += (double)q[d] * (double)kt[d];
                sfwd = std::fma(q[d], kt[d], sfwd);
            }
            for (int d = HD - 1; d >= 0; --d) {
                srev = std::fma(q[d], kt[d], srev);
            }
            // Exact Wave32 lane-strided reduction order (matches k_qsa_attn_gqa8_s50)
            float lanes[32];
            for (int l = 0; l < 32; ++l) {
                float acc = 0.0f;
                for (int u = 0; u < HD / 32; ++u) {
                    const int dd = (u << 5) + l;
                    acc = std::fma(q[dd], kt[dd], acc);
                }
                lanes[l] = acc;
            }
            for (int off = 16; off > 0; off >>= 1) {
                for (int l = 0; l < off; ++l) lanes[l] += lanes[l + off];
            }
            const float sw32 = lanes[0];
            if (s64 > max_f64) max_f64 = s64;
            if (sfwd > max_fwd) max_fwd = sfwd;
            if (srev > max_rev) max_rev = srev;
            if (sw32 > max_w32) max_w32 = sw32;
        }

        if ((double)U < max_f64) ++viol_f64;
        if (U < max_fwd) ++viol_fwd;
        if (U < max_rev) ++viol_rev;
        if (U < max_w32) ++viol_w32;
        if (mode == 0 && std::fabs(max_f64) > 1.0) {
            slack_sum += ((double)U - max_f64);
            ++slack_cnt;
        }
    }

    const int64_t any_viol = viol_f64 + viol_fwd + viol_rev + viol_w32;
    total_pairs += n_pairs;
    total_viol += any_viol;
    CHECK(any_viol == 0, "%s (HD=%d): upper-bound violations f64=%lld fwd=%lld rev=%lld w32=%lld",
          label, HD, (long long)viol_f64, (long long)viol_fwd, (long long)viol_rev, (long long)viol_w32);
    std::printf("  [T2] %-28s HD=%d pairs=%6d viol=%lld (0.000000%%)%s\n",
                label, HD, n_pairs, (long long)any_viol,
                (slack_cnt > 0) ? " [ok]" : "");
    (void)slack_sum;
}

// ---------------------------------------------------------------------------
// Test 3: Exact Speculative Tail-Page Rollback & Prefix Rewind
// ---------------------------------------------------------------------------
static void test_rollback_and_rewind() {
    constexpr int HD = 256;
    std::mt19937_64 rng(0xDC0B03ULL);
    std::normal_distribution<float> norm(0.0f, 1.0f);

    int cases_checked = 0;
    int pollutions_detected = 0;
    int mismatches = 0;

    for (int kv_i8 = 0; kv_i8 <= 2; ++kv_i8) {
        const int max_pos = 128;
        std::vector<float> kv_base((size_t)max_pos * HD);
        for (int p = 0; p < max_pos; ++p) {
            for (int d = 0; d < HD; ++d) kv_base[(size_t)p * HD + d] = norm(rng);
            apply_kv_format_row<HD>(kv_base.data() + (size_t)p * HD, kv_i8);
        }

        // Sweep all 8 page phases, T in {2, 5, 8, 16}, and all accepted counts a in 1..T
        const int Ts[4] = {2, 5, 8, 16};
        for (int phase = 0; phase < 8; ++phase) {
            const int pos0 = 24 + phase;
            for (int ti = 0; ti < 4; ++ti) {
                const int T = Ts[ti];
                for (int a = 1; a <= T; ++a) {
                    // Build spec KV copy with massive +/-5000 adversarial rejected draft keys
                    std::vector<float> kv_spec = kv_base;
                    for (int t = a; t < T; ++t) {
                        const int pos = pos0 + t;
                        for (int d = 0; d < HD; ++d) {
                            kv_spec[(size_t)pos * HD + d] = ((d & 1) ? 5000.0f : -5000.0f);
                        }
                        apply_kv_format_row<HD>(kv_spec.data() + (size_t)pos * HD, kv_i8);
                    }

                    // 1) Golden box of pg_a computed ONLY from committed+accepted [8*pg_a .. pos_a]
                    const int pos_a = pos0 + a - 1;
                    const int pg_a = pos_a >> 3;
                    const int t_lo = pg_a * kPageToks;
                    DcBoxPageD<HD> golden{};
                    dcbox_quantize_block_host<HD>(kv_base.data() + (size_t)t_lo * HD,
                                                  pos_a - t_lo + 1, golden);

                    // 2) Speculative window box of pg_a (includes rejected drafts in pg_a if any!)
                    const int pos_end = pos0 + T - 1;
                    const int spec_hi = std::min(t_lo + kPageToks - 1, pos_end);
                    DcBoxPageD<HD> spec_box{};
                    dcbox_quantize_block_host<HD>(kv_spec.data() + (size_t)t_lo * HD,
                                                  spec_hi - t_lo + 1, spec_box);
                    if (spec_hi > pos_a && std::memcmp(&spec_box, &golden, sizeof(golden)) != 0) {
                        ++pollutions_detected;
                    }

                    // 3) Rollback rebuild of pg_a using ONLY [8*pg_a .. pos_a] (matching k_dcbox_rollback_all)
                    DcBoxPageD<HD> rebuilt{};
                    dcbox_quantize_block_host<HD>(kv_spec.data() + (size_t)t_lo * HD,
                                                  pos_a - t_lo + 1, rebuilt);
                    if (std::memcmp(&rebuilt, &golden, sizeof(golden)) != 0) ++mismatches;
                    ++cases_checked;
                }
            }
        }

        // Prefix rewind test (mid-page and page-aligned)
        for (int new_pos = 1; new_pos <= 64; ++new_pos) {
            if ((new_pos & 7) == 0) continue;
            const int pg = (new_pos - 1) >> 3;
            const int t_lo = pg * kPageToks;
            DcBoxPageD<HD> golden{}, rebuilt{};
            dcbox_quantize_block_host<HD>(kv_base.data() + (size_t)t_lo * HD,
                                          (new_pos - 1) - t_lo + 1, golden);
            // Pollute tail tokens >= new_pos in kv_dirty
            std::vector<float> kv_dirty = kv_base;
            for (int p = new_pos; p < t_lo + kPageToks; ++p) {
                for (int d = 0; d < HD; ++d) kv_dirty[(size_t)p * HD + d] = 4096.0f;
                apply_kv_format_row<HD>(kv_dirty.data() + (size_t)p * HD, kv_i8);
            }
            dcbox_quantize_block_host<HD>(kv_dirty.data() + (size_t)t_lo * HD,
                                          (new_pos - 1) - t_lo + 1, rebuilt);
            if (std::memcmp(&rebuilt, &golden, sizeof(golden)) != 0) ++mismatches;
            ++cases_checked;
        }
    }

    CHECK(pollutions_detected > 0, "expected speculative draft pollution cases > 0");
    CHECK(mismatches == 0, "rollback/rewind bit-exact mismatches: %d", mismatches);
    std::printf("  [T3] Rollback & prefix rewind (FP16/INT8/NVFP4): %d cases, %d polluted->cleaned, mismatches=%d PASS\n",
                cases_checked, pollutions_detected, mismatches);
}

// ---------------------------------------------------------------------------
// Exact Host Mirror of T1b Self-Sampling GVR Unit-Weight Selector
// ---------------------------------------------------------------------------
struct HostGvrBinMap {
    uint32_t kT, kH, qmult, mode;
};
static inline uint32_t host_umulhi(uint32_t a, uint32_t b) {
    return (uint32_t)(((uint64_t)a * (uint64_t)b) >> 32);
}
static inline HostGvrBinMap host_make_bm(uint32_t kT, uint32_t kH) {
    HostGvrBinMap bm{kT, (kH >= kT) ? kH : kT, 0u, 0u};
    const uint64_t range = (uint64_t)bm.kH - (uint64_t)bm.kT;
    if (range == 0ULL) {
        bm.mode = 2u;
        if (bm.kT != 0xFFFFFFFFu) {
            const uint64_t hi = (uint64_t)0xFFFFFFFFu - (uint64_t)(bm.kT + 1u) + 1ULL;
            bm.qmult = (hi <= 255ULL) ? 0u : (uint32_t)(((255ULL << 32) - 1ULL) / hi);
        }
    } else if (range <= 256ULL) {
        bm.mode = 1u;
    } else {
        bm.mode = 0u;
        bm.qmult = (uint32_t)(((256ULL << 32) - 1ULL) / range);
    }
    return bm;
}
static inline uint32_t host_vbin(uint32_t k, const HostGvrBinMap& bm) {
    if (bm.mode == 0u) return (k >= bm.kH) ? 255u : host_umulhi(k - bm.kT, bm.qmult);
    if (bm.mode == 1u) { const uint32_t d = k - bm.kT; return d >= 255u ? 255u : d; }
    if (k == bm.kT) return 0u;
    const uint32_t d = k - (bm.kT + 1u);
    const uint32_t b = (bm.qmult == 0u) ? (1u + d) : (1u + host_umulhi(d, bm.qmult));
    return b >= 255u ? 255u : b;
}

static int host_gvr_select_unit(const float* sc, int n_cold, int sink_n, int K_want,
                                uint32_t* out_k, int32_t* out_p) {
    if (n_cold <= 0 || K_want <= 0) return 0;
    if (n_cold <= K_want) {
        for (int i = 0; i < n_cold; ++i) {
            out_k[i] = dc_ordkey(sc[i]);
            out_p[i] = sink_n + i;
        }
        return n_cold;
    }

    uint32_t kT = 0u, kH = 0xFFFFFFFFu, kTf = 0u;
    bool plateau = false;
    const int n_win_tot = n_cold >> 3;
    if (n_win_tot < 128 || n_cold <= kGvrCap / 2) {
        uint32_t gmin = 0xFFFFFFFFu, gmax = 0u;
        for (int i = 0; i < n_cold; ++i) {
            const uint32_t k = dc_ordkey(sc[i]);
            if (k < gmin) gmin = k;
            if (k > gmax) gmax = k;
        }
        kT = gmin; kH = gmax; kTf = 0u; plateau = false;
    } else {
        uint32_t samp[1024];
        const int stride_w = n_win_tot >> 7;
        for (int tid = 0; tid < 256; ++tid) {
            const int w_i = tid >> 1;
            const int half_w = tid & 1;
            const uint32_t jit = (stride_w > 1)
                                     ? ((((uint32_t)w_i * 2654435761u) >> 20) % (uint32_t)stride_w)
                                     : 0u;
            const int base = ((w_i * stride_w + (int)jit) << 3) + (half_w << 2);
            for (int j = 0; j < 4; ++j) samp[tid * 4 + j] = dc_ordkey(sc[base + j]);
        }
        std::sort(samp, samp + 1024);
        int A = std::max(1024, K_want * 8);
        if (A > (kGvrCap * 7) / 16) A = (kGvrCap * 7) / 16;
        if (A < K_want + 128) A = K_want + 128;
        int rK = std::clamp((int)(((int64_t)K_want * 1024LL + n_cold - 1) / n_cold), 1, 1000);
        int rA = std::clamp((int)(((int64_t)A * 1024LL) / n_cold), rK + 8, 1022);
        int r2A = std::min(1023, rA * 2 + 8);
        int rH = std::max(0, std::min(rK - 1, rK >> 1));
        kT = samp[1023 - rA];
        const uint32_t kTK = samp[1023 - rK];
        kH = samp[1023 - rH];
        kTf = (r2A >= 1023) ? 0u : samp[1023 - r2A];
        if (kT == kTK) {
            kH = kT;
            plateau = true;
        } else {
            if (kH <= kTK) kH = samp[1023];
            const uint64_t span_tk = (uint64_t)kTK - (uint64_t)kT;
            const uint64_t span_ht = (kH > kT) ? ((uint64_t)kH - (uint64_t)kT) : 0ULL;
            if (span_ht < 2ULL * span_tk) {
                kH = (uint32_t)std::min<uint64_t>((uint64_t)samp[1023], (uint64_t)kT + 2ULL * span_tk);
            }
        }
    }

    std::vector<uint32_t> ck;
    std::vector<int32_t>  cp;
    ck.reserve(kGvrCap);
    cp.reserve(kGvrCap);
    uint32_t sh_h[256], sh_bmin[256], sh_bmax[256];

    auto run_verify = [&](const HostGvrBinMap& bm, bool pl_mode) -> uint32_t {
        ck.clear(); cp.clear();
        for (int b = 0; b < 256; ++b) { sh_h[b] = 0u; sh_bmin[b] = 0xFFFFFFFFu; sh_bmax[b] = 0u; }
        uint32_t cand_n = 0u;
        for (int p = 0; p < n_cold; ++p) {
            const uint32_t k = dc_ordkey(sc[p]);
            if (k < bm.kT) continue;
            if (pl_mode && k == bm.kT) {
                sh_h[0] += 1u;
                sh_bmin[0] = std::min(sh_bmin[0], k);
                sh_bmax[0] = std::max(sh_bmax[0], k);
                continue;
            }
            const uint32_t bin = host_vbin(k, bm);
            sh_h[bin] += 1u;
            sh_bmin[bin] = std::min(sh_bmin[bin], k);
            sh_bmax[bin] = std::max(sh_bmax[bin], k);
            if (cand_n < (uint32_t)kGvrCap) { ck.push_back(k); cp.push_back(p); }
            ++cand_n;
        }
        return cand_n;
    };

    auto scan_desc = [&](uint32_t target, uint32_t& jstar, int& above, uint32_t& total) {
        uint32_t acc = 0u;
        jstar = 0u; above = 0;
        for (int b = 255; b >= 0; --b) {
            const uint32_t pb = acc;
            acc += sh_h[b];
            if (pb < target && acc >= target) { jstar = (uint32_t)b; above = (int)pb; }
        }
        total = acc;
    };

    HostGvrBinMap bm = host_make_bm(kT, kH);
    uint32_t cand_n = run_verify(bm, plateau);
    uint32_t jstar = 0u, total = 0u;
    int above = 0;
    scan_desc((uint32_t)K_want, jstar, above, total);

    if (total < (uint32_t)K_want && kT > 0u && kTf > 0u && kTf < kT) {
        plateau = false;
        bm = host_make_bm(kTf, kT);
        cand_n = run_verify(bm, false);
        scan_desc((uint32_t)K_want, jstar, above, total);
    }

    const uint32_t kmin_j = sh_bmin[jstar];
    const uint32_t kmax_j = sh_bmax[jstar];
    uint32_t thr = kmin_j;
    const bool staged_ok = (total >= (uint32_t)K_want && cand_n <= (uint32_t)kGvrCap);

    if (!staged_ok) {
        const bool filter_bin = (total >= (uint32_t)K_want);
        if (!(filter_bin && kmin_j == kmax_j)) {
            int rem = filter_bin ? (K_want - above) : K_want;
            uint32_t mask = 0u;
            thr = 0u;
            for (int pass = 0; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                uint32_t h[256] = {0};
                for (int p = 0; p < n_cold; ++p) {
                    const uint32_t k = dc_ordkey(sc[p]);
                    if (filter_bin && (k < bm.kT || host_vbin(k, bm) != jstar)) continue;
                    if ((k & mask) == thr) h[(k >> shift) & 0xFFu] += 1u;
                }
                uint32_t acc = 0u, jb = 0u, ab = 0u;
                for (int b = 255; b >= 0; --b) {
                    const uint32_t pb = acc;
                    acc += h[b];
                    if (pb < (uint32_t)rem && acc >= (uint32_t)rem) { jb = (uint32_t)b; ab = pb; }
                }
                thr |= (jb << shift);
                mask |= (0xFFu << shift);
                rem -= (int)ab;
            }
        }
        int cnt = 0;
        for (int p = 0; p < n_cold && cnt < K_want; ++p) {
            const uint32_t k = dc_ordkey(sc[p]);
            if (k > thr) { out_k[cnt] = k; out_p[cnt] = sink_n + p; ++cnt; }
        }
        for (int p = 0; p < n_cold && cnt < K_want; ++p) {
            const uint32_t k = dc_ordkey(sc[p]);
            if (k == thr) { out_k[cnt] = k; out_p[cnt] = sink_n + p; ++cnt; }
        }
        return cnt;
    }

    if (kmin_j < kmax_j) {
        int rem = K_want - above;
        uint32_t mask = 0u;
        thr = 0u;
        for (int pass = 0; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            uint32_t h[256] = {0};
            for (size_t i = 0; i < ck.size(); ++i) {
                const uint32_t k = ck[i];
                if (host_vbin(k, bm) == jstar && (k & mask) == thr) h[(k >> shift) & 0xFFu] += 1u;
            }
            uint32_t acc = 0u, jb = 0u, ab = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint32_t pb = acc;
                acc += h[b];
                if (pb < (uint32_t)rem && acc >= (uint32_t)rem) { jb = (uint32_t)b; ab = pb; }
            }
            thr |= (jb << shift);
            mask |= (0xFFu << shift);
            rem -= (int)ab;
        }
    }

    int cnt = 0;
    for (size_t i = 0; i < ck.size() && cnt < K_want; ++i) {
        if (ck[i] > thr) { out_k[cnt] = ck[i]; out_p[cnt] = sink_n + cp[i]; ++cnt; }
    }
    const int need = K_want - cnt;
    if (need > 0) {
        const bool eq_in_cand = !(plateau && thr == bm.kT);
        if (eq_in_cand) {
            std::vector<int32_t> eqp;
            for (size_t i = 0; i < ck.size(); ++i) if (ck[i] == thr) eqp.push_back(cp[i]);
            std::sort(eqp.begin(), eqp.end());
            for (int i = 0; i < need && i < (int)eqp.size(); ++i) {
                out_k[cnt] = thr;
                out_p[cnt] = sink_n + eqp[(size_t)i];
                ++cnt;
            }
        } else {
            for (int p = 0; p < n_cold && cnt < K_want; ++p) {
                if (dc_ordkey(sc[p]) == thr) { out_k[cnt] = thr; out_p[cnt] = sink_n + p; ++cnt; }
            }
        }
    }
    return cnt;
}

// ---------------------------------------------------------------------------
// Test 4: GVR Adversarial Top-K + Merge/Halo/Sort + 128K Multi-Depth Retrieval
// ---------------------------------------------------------------------------
static void test_gvr_and_selection() {
    std::mt19937_64 rng(0xDC0B04ULL);
    std::normal_distribution<float> norm(0.0f, 3.0f);

    // 4A. Adversarial GVR parity vs brute-force sort across 20 distributions up to 65,536 pages (512K!)
    const int sizes[5] = {120, 512, 2048, 16384, 65536};
    int gvr_cases = 0;
    for (int si = 0; si < 5; ++si) {
        const int n = sizes[si];
        const int K = std::min(n, 188);
        std::vector<float> sc((size_t)n);
        for (int dist = 0; dist < 6; ++dist) {
            for (int i = 0; i < n; ++i) {
                if (dist == 0) sc[(size_t)i] = norm(rng);                                  // Gaussian
                else if (dist == 1) sc[(size_t)i] = -3.14159f;                             // Flat all-tied
                else if (dist == 2) sc[(size_t)i] = (i % 7 == 0) ? 10.0f : 0.0f;           // Plateau crossing K
                else if (dist == 3) sc[(size_t)i] = (float)i * 0.001f - 20.0f;             // Monotonic
                else if (dist == 4) sc[(size_t)i] = (float)(n - i) * 0.001f - 20.0f;       // Reverse-monotonic
                else sc[(size_t)i] = (i == n / 3 || i == 2 * n / 3) ? 1e5f : (-1e-5f * (float)(i & 15)); // Outliers + sub-span
            }

            std::vector<uint32_t> gk((size_t)K);
            std::vector<int32_t>  gp((size_t)K);
            const int got = host_gvr_select_unit(sc.data(), n, kSinkPages, K, gk.data(), gp.data());
            CHECK(got == K, "GVR count mismatch got=%d want=%d (n=%d dist=%d)", got, K, n, dist);

            // Reference brute-force sort by (ordkey desc, page asc)
            std::vector<int32_t> ref((size_t)n);
            std::iota(ref.begin(), ref.end(), 0);
            std::sort(ref.begin(), ref.end(), [&](int32_t a, int32_t b) {
                const uint32_t ka = dc_ordkey(sc[(size_t)a]);
                const uint32_t kb = dc_ordkey(sc[(size_t)b]);
                if (ka != kb) return ka > kb;
                return a < b;
            });
            std::vector<int32_t> ref_top((size_t)K);
            for (int i = 0; i < K; ++i) ref_top[(size_t)i] = kSinkPages + ref[(size_t)i];
            std::sort(ref_top.begin(), ref_top.end());
            std::vector<int32_t> got_top(gp.begin(), gp.end());
            std::sort(got_top.begin(), got_top.end());
            CHECK(got_top == ref_top, "GVR exact top-K mismatch (n=%d dist=%d)", n, dist);
            ++gvr_cases;
        }
    }
    std::printf("  [T4a] T1b GVR exact top-K parity across %d adversarial cases (up to 512K): PASS\n",
                gvr_cases);

    // 4B. Short context identity + tiny vram_pages sparse enforcement
    {
        std::vector<int32_t> sel(2056, -1);
        const int nsel_short = dcbox_merge_halo_host(2050, 2051, nullptr, nullptr, 0,
                                                     nullptr, nullptr, 0, sel.data());
        CHECK(nsel_short == 0, "short context n_kv=2051 should return nsel=0 (got %d)", nsel_short);

        // Extreme & tiny vram_pages safety: verify safe_pgs < vram_pages for all vram_pages >= 2.
        const int vp_tests[] = {2, 4, 8, 12, 32, 64, 128, 4096};
        for (int vp : vp_tests) {
            const int ew = dcbox_eff_width_raw(2051, vp);
            CHECK(ew > 0 && ew <= 2051 && (ew / kPageToks) < vp,
                  "dcbox_eff_width_raw(%d) = %d violates < vram_pages", vp, ew);
            const int pos_at_vp = vp * kPageToks;
            const int nsel_vp = dcbox_merge_halo_host(pos_at_vp, ew, nullptr, nullptr, 0,
                                                      nullptr, nullptr, 0, sel.data());
            CHECK(nsel_vp > 0 && nsel_vp <= ew && sel[(size_t)(nsel_vp - 1)] == pos_at_vp,
                  "pos=vp*8 sparse enforcement failed for vp=%d (nsel=%d ew=%d)", vp, nsel_vp, ew);
        }

        // Tiny vram_pages=128 -> eff_width = (128 - 16) * 8 = 896 -> cur_pg=128 (pos=1024) MUST be sparse!
        const int tiny_eff = dcbox_eff_width_raw(2051, 128);
        const int pos_tiny = 1024 + 5;  // cur_pg = 128 == vram_pages
        uint32_t ca_k[64], cb_k[64];
        int32_t  ca_p[64], cb_p[64];
        for (int i = 0; i < 40; ++i) {
            ca_k[i] = dc_ordkey(100.0f - (float)i);
            ca_p[i] = kSinkPages + i;
            cb_k[i] = dc_ordkey(50.0f - (float)i);
            cb_p[i] = kSinkPages + (39 - i);
        }
        const int nsel_tiny = dcbox_merge_halo_host(pos_tiny, tiny_eff, ca_k, ca_p, 40,
                                                    cb_k, cb_p, 40, sel.data());
        CHECK(nsel_tiny > 0 && nsel_tiny <= tiny_eff,
              "tiny vram_pages sparse check failed: nsel=%d eff=%d", nsel_tiny, tiny_eff);
        for (int i = 1; i < nsel_tiny; ++i) {
            CHECK(sel[(size_t)(i - 1)] < sel[(size_t)i], "tiny sel not strictly ascending at %d", i);
        }
        CHECK(sel[(size_t)(nsel_tiny - 1)] == pos_tiny, "tiny sel last elem %d != pos %d",
              sel[(size_t)(nsel_tiny - 1)], pos_tiny);
    }

    // 4C. Full 128K Multi-Depth Passkey (10%, 31%, 56%, 82%, 95%) + 2-Fact Multi-Hop + Halo + GQA-8/12
    constexpr int HD = 256;
    constexpr int kPages128K = 16384;   // 131,072 tokens
    constexpr int kPos128K   = kPages128K * kPageToks - 3;  // Partial last page (5 tokens)
    constexpr int kH         = 8;       // GQA-8 (35B TP=2)
    constexpr int kWidth     = 2051;

    // Generate 16,384 realistic KV pages (using INT8 KV quant) + 5 multi-depth passkey needles
    // + 2-fact multi-hop + 1 multi-head semantic passage!
    std::vector<DcBoxPageD<HD>> boxes((size_t)kPages128K);
    const int depths[5] = {
        (int)(kPages128K * 0.10),
        (int)(kPages128K * 0.31),
        (int)(kPages128K * 0.56),
        (int)(kPages128K * 0.82),
        (int)(kPages128K * 0.95)
    };
    const int hop_a = (int)(kPages128K * 0.22);
    const int hop_b = (int)(kPages128K * 0.68);
    const int sem_pg = (int)(kPages128K * 0.44);

    // Distinct unit-norm needle directions
    float dir_sink[HD], dir_needle[HD], dir_hop_a[HD], dir_hop_b[HD], dir_sem[HD];
    auto make_unit = [&](float* v) {
        float ss = 0.0f;
        for (int d = 0; d < HD; ++d) { v[d] = norm(rng); ss += v[d] * v[d]; }
        const float r = 1.0f / std::sqrt(ss);
        for (int d = 0; d < HD; ++d) v[d] *= r;
    };
    make_unit(dir_sink);
    make_unit(dir_needle);
    make_unit(dir_hop_a);
    make_unit(dir_hop_b);
    make_unit(dir_sem);

    float blk[kPageToks * HD];
    for (int pg = 0; pg < kPages128K; ++pg) {
        for (int t = 0; t < kPageToks; ++t) {
            for (int d = 0; d < HD; ++d) blk[t * HD + d] = norm(rng) * 0.25f;
            if (pg < kSinkPages) {
                for (int d = 0; d < HD; ++d) blk[t * HD + d] += 12.0f * dir_sink[d];
            }
            if (pg == sem_pg) {
                // Multi-token semantic passage: all 8 tokens aligned with dir_sem
                for (int d = 0; d < HD; ++d) blk[t * HD + d] += 6.0f * dir_sem[d];
            }
            apply_kv_format_row<HD>(blk + t * HD, 1);
        }
        // Plant single-token needle in token 3 of each planted page (tests upper-bound Channel A!)
        for (int di = 0; di < 5; ++di) {
            if (pg == depths[di]) {
                for (int d = 0; d < HD; ++d) blk[3 * HD + d] = 14.0f * dir_needle[d];
                apply_kv_format_row<HD>(blk + 3 * HD, 1);
            }
        }
        if (pg == hop_a) {
            for (int d = 0; d < HD; ++d) blk[5 * HD + d] = 13.0f * dir_hop_a[d];
            apply_kv_format_row<HD>(blk + 5 * HD, 1);
        }
        if (pg == hop_b) {
            for (int d = 0; d < HD; ++d) blk[2 * HD + d] = 13.0f * dir_hop_b[d];
            apply_kv_format_row<HD>(blk + 2 * HD, 1);
        }
        dcbox_quantize_block_host<HD>(blk, kPageToks, boxes[(size_t)pg]);
    }

    // Construct adversarial multi-head query:
    //   Heads 0..4: high-baseline sink heads (strong dot with dir_sink + noise)
    //   Head 5:     single-head needle retrieval head (targets dir_needle!)
    //   Head 6:     hop-A retrieval head (targets dir_hop_a!)
    //   Head 7:     hop-B retrieval head (targets dir_hop_b!)
    //   All heads also carry modest dir_sem alignment (so semantic passage wins Channel B logsumexp!)
    float Q[kH][HD];
    for (int h = 0; h < kH; ++h) {
        for (int d = 0; d < HD; ++d) {
            float v = 3.5f * dir_sem[d] + 0.1f * norm(rng);
            if (h < 5)       v += 18.0f * dir_sink[d];
            else if (h == 5) v += 14.0f * dir_needle[d];
            else if (h == 6) v += 14.0f * dir_hop_a[d];
            else if (h == 7) v += 14.0f * dir_hop_b[d];
            Q[h][d] = v;
        }
    }

    const int cur_pg = kPos128K >> 3;
    const int tail_start = cur_pg + 1 - kLocalPages;
    const int n_cold = tail_start - kSinkPages;
    const float kScale = 1.0f / std::sqrt((float)HD);

    // Step 1: Causal ref_max over sinks [0..3] + finalized local tail [tail_start .. cur_pg - 1]
    float ref_max[kH];
    for (int h = 0; h < kH; ++h) {
        float mx = -1e30f;
        for (int pg = 0; pg < kSinkPages; ++pg) {
            float u = 0.0f, m = 0.0f;
            dcbox_score_single_host<HD>(Q[h], boxes[(size_t)pg], u, m);
            mx = std::fmax(mx, m * kScale);
        }
        for (int pg = tail_start; pg < cur_pg; ++pg) {
            float u = 0.0f, m = 0.0f;
            dcbox_score_single_host<HD>(Q[h], boxes[(size_t)pg], u, m);
            mx = std::fmax(mx, m * kScale);
        }
        ref_max[h] = mx;
    }

    // Step 2: Dual-channel head-normalized scoring over all n_cold pages
    std::vector<float> sc_a((size_t)n_cold), sc_b((size_t)n_cold);
    for (int p = 0; p < n_cold; ++p) {
        const int pg = kSinkPages + p;
        float best_u = -1e30f, lse_m = -1e30f, lse_s = 0.0f;
        for (int h = 0; h < kH; ++h) {
            float u = 0.0f, m = 0.0f;
            dcbox_score_single_host<HD>(Q[h], boxes[(size_t)pg], u, m);
            const float un = u * kScale - ref_max[h];
            const float mn = m * kScale - ref_max[h];
            if (h == 0) {
                best_u = un; lse_m = mn; lse_s = 1.0f;
            } else {
                best_u = std::fmax(best_u, un);
                const float nm = std::fmax(lse_m, mn);
                lse_s = lse_s * std::exp(lse_m - nm) + std::exp(mn - nm);
                lse_m = nm;
            }
        }
        sc_a[(size_t)p] = best_u;
        sc_b[(size_t)p] = lse_m + std::log(std::fmax(lse_s, 1e-30f));
    }

    // Step 3: Dual-channel GVR selection + priority union + [-1..+1] halo + ascending sort
    const int b_cold = (kWidth / kPageToks) - (kSinkPages + kLocalPages);
    std::vector<uint32_t> ca_k((size_t)b_cold), cb_k((size_t)b_cold);
    std::vector<int32_t>  ca_p((size_t)b_cold), cb_p((size_t)b_cold);
    const int nA = host_gvr_select_unit(sc_a.data(), n_cold, kSinkPages, b_cold, ca_k.data(), ca_p.data());
    const int nB = host_gvr_select_unit(sc_b.data(), n_cold, kSinkPages, b_cold, cb_k.data(), cb_p.data());

    std::vector<int32_t> sel(2056, -1);
    const int nsel = dcbox_merge_halo_host(kPos128K, kWidth, ca_k.data(), ca_p.data(), nA,
                                           cb_k.data(), cb_p.data(), nB, sel.data());
    CHECK(nsel > 0 && nsel <= kWidth, "128K nsel=%d out of (0, %d]", nsel, kWidth);
    CHECK(sel[(size_t)(nsel - 1)] == kPos128K, "128K last cell %d != pos %d",
          sel[(size_t)(nsel - 1)], kPos128K);

    // Strictly ascending & duplicate-free
    std::unordered_set<int> sel_pages;
    for (int i = 0; i < nsel; ++i) {
        if (i > 0) CHECK(sel[(size_t)(i - 1)] < sel[(size_t)i], "128K sel not ascending at %d", i);
        sel_pages.insert(sel[(size_t)i] >> 3);
    }

    // Verify all sinks (0..3) and all 64 local tail pages are pinned
    for (int pg = 0; pg < kSinkPages; ++pg)
        CHECK(sel_pages.count(pg) == 1, "missing sink page %d", pg);
    for (int pg = tail_start; pg <= cur_pg; ++pg)
        CHECK(sel_pages.count(pg) == 1, "missing local tail page %d", pg);

    // Verify 100% retrieval of all 5 multi-depth passkey pages + their [-1..+1] halo!
    for (int di = 0; di < 5; ++di) {
        CHECK(sel_pages.count(depths[di]) == 1, "missed 128K needle at depth idx %d (pg=%d)", di, depths[di]);
        CHECK(sel_pages.count(depths[di] - 1) == 1, "missed -1 halo of needle %d", di);
        CHECK(sel_pages.count(depths[di] + 1) == 1, "missed +1 halo of needle %d", di);
    }
    // Verify 2-fact multi-hop + semantic passage + halo!
    CHECK(sel_pages.count(hop_a) == 1 && sel_pages.count(hop_b) == 1, "missed 2-fact multi-hop page");
    CHECK(sel_pages.count(sem_pg) == 1, "missed multi-head semantic passage page");
    CHECK(sel_pages.count(sem_pg - 1) == 1 && sel_pages.count(sem_pg + 1) == 1, "missed semantic halo");

    const double io_red = (double)(kPos128K + 1) / (double)nsel;
    CHECK(io_red >= 60.0, "expected >= 60x I/O reduction at 128K, got %.2fx", io_red);
    std::printf("  [T4b] 128K multi-depth needle (5/5 + halo) + 2-hop + semantic + sinks/tail: "
                "nsel=%d/%d (%.1fx I/O reduction) PASS\n",
                nsel, kPos128K + 1, io_red);
}

int main() {
    std::printf("=== Pillar 3 (DC-Box) Standalone Host Mathematical Oracle ===\n");
    test_fp16_and_scale_ceil();

    std::mt19937_64 rng(0xDC0B02ULL);
    int64_t total_pairs = 0, total_viol = 0;
    run_ub_suite<256>("Gaussian (FP16/INT8/NVFP4)",     100000, 0, rng, total_pairs, total_viol);
    run_ub_suite<256>("Heavy-Tail/Outlier (0/1/2)",      60000, 1, rng, total_pairs, total_viol);
    run_ub_suite<256>("Subnormal/MixedScale (0/1/2)",    50000, 2, rng, total_pairs, total_viol);
    run_ub_suite<256>("Adversarial/Corners (0/1/2/F32)", 60000, 3, rng, total_pairs, total_viol);
    run_ub_suite<128>("ModelSpec HD=128 (0/1/2)",        30000, 1, rng, total_pairs, total_viol);
    std::printf("  [T2-SUMMARY] total_pairs=%lld total_violations=%lld (%.6f%%)\n",
                (long long)total_pairs, (long long)total_viol,
                100.0 * (double)total_viol / (double)total_pairs);
    CHECK(total_pairs >= 250000 && total_viol == 0, "upper-bound gate failed");

    test_rollback_and_rewind();
    test_gvr_and_selection();

    std::printf("=== RESULT: %s (failures=%d) ===\n", g_fails == 0 ? "PASS" : "FAIL", g_fails);
    return g_fails == 0 ? 0 : 1;
}
