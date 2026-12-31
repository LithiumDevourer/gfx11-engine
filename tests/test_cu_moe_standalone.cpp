// tests/test_cu_moe_standalone.cpp — v4 Standalone Parity + Hardware Reg/Spill + 4070 Ti BW Microbench.
// Zero HIP dependency; loads build/libgx_cuda_moe.so via dlopen(), verifies all 32 kernels have
// 0 local/spill bytes via cuFuncGetAttribute, tests all 13 GGML quant formats across T={1,4,8,16}
// with strict cos >= 0.999999 & absolute maxabs <= 5e-4, benchmarks both IQ3_S/IQ4_NL and Q4_K/Q5_1
// (end-to-end PCIe+GPU AND pure GDDR6X kernel BW), and runs the full 10.5 GiB static upload test.

#include "cu_moe_api.h"
#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/quant_all.hpp"
#include "common/quant_blocks.hpp"
#include "common/quant_q2_0.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <vector>

static inline uint64_t now_ns() {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
    return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
}

static inline uint32_t xorshift32(uint32_t& s) {
    s ^= s << 13; s ^= s >> 17; s ^= s << 5;
    return s;
}

static uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = (int)((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13) & 0x3FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7C00u);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void fill_quant_bytes(std::vector<uint8_t>& buf, int type, int nrows, int K, uint32_t& rng) {
    const int be = gx::block_elems(type);
    const int bb = gx::block_bytes(type);
    const size_t nblk_row = (size_t)(K / be);
    const size_t rb = nblk_row * (size_t)bb;
    buf.resize((size_t)nrows * rb);
    for (size_t i = 0; i < buf.size(); ++i) buf[i] = (uint8_t)(xorshift32(rng) & 0xFFu);

    // Choose realistic LLM weight scales per format so output activations stay O(0.1..2.0)
    float df = 0.001f;
    float mf = 0.0005f;
    if (type == 14) { df = 0.0001f; }       // Q6_K: d * sc[-128..127] * q[-32..31]
    else if (type == 12 || type == 13) { df = 0.0005f; mf = 0.0002f; } // Q4_K / Q5_K
    else if (type == 8) { df = 0.0005f; }   // Q8_0: d * qs[-128..127]
    else if (type == 20 || type == 23) { df = 0.0005f; } // IQ4_NL / IQ4_XS
    else if (type == 39) {
        // MXFP4: 1B UE8M0 exponent + 16B nibbles (17 B / 32 weights, 17 % 4 == 1).
        for (int r = 0; r < nrows; ++r) {
            uint8_t* row = buf.data() + (size_t)r * rb;
            for (size_t b = 0; b < nblk_row; ++b) {
                uint8_t* blk = row + b * (size_t)bb;
                blk[0] = (uint8_t)(119u + (xorshift32(rng) & 3u));  // 0.5 * 2^(-8..-5)
            }
        }
        return;
    }

    const uint16_t d_pos = f32_to_f16(df);
    const uint16_t m_pos = f32_to_f16(mf);
    for (int r = 0; r < nrows; ++r) {
        uint8_t* row = buf.data() + (size_t)r * rb;
        for (size_t b = 0; b < nblk_row; ++b) {
            uint8_t* blk = row + b * (size_t)bb;
            if (type == 14) {
                std::memcpy(blk + 208, &d_pos, 2);
            } else if (type == 12 || type == 13 || type == 7) {
                std::memcpy(blk + 0, &d_pos, 2);
                std::memcpy(blk + 2, &m_pos, 2);
            } else {
                std::memcpy(blk + 0, &d_pos, 2);
            }
        }
    }
}

static float ref_dot_row(const uint8_t* row, int K, int type, const float* x) {
    std::vector<float> w((size_t)K, 0.0f);
    if (type == 42) {
        const int nb = K / 64;
        for (int b = 0; b < nb; ++b) {
            gx::dequant_q2_0_block(*(const gx::BlockQ2_0*)(row + b * 18), w.data() + b * 64);
        }
    } else if (type == 18 || type == 20 || type == 21 || type == 22) {
        gx::iq_row_decode(row, (uint32_t)type, K, w.data());
    } else {
        gx::dequant_row((uint32_t)type, row, w.data(), K);
    }
    double acc = 0.0;
    for (int i = 0; i < K; ++i) acc += (double)w[(size_t)i] * (double)x[i];
    return (float)acc;
}

static inline float silu_ref(float x) { return x / (1.0f + std::exp(-x)); }
static inline float relu2_clamp_ref(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    const float c = (clamp > 0.0f) ? (clamp * std::tanh(x / clamp)) : x;
    return (c > 0.0f) ? (c * c) : 0.0f;
}
static inline float swiglu_clamp_ref(float g, float u, float lim) {
    if (lim > 0.0f) {
        if (g > lim) g = lim;
        if (u < -lim) u = -lim;
        else if (u > lim) u = lim;
    }
    return silu_ref(g) * u;
}

struct CuSym {
    int  (*init)(int, uint64_t, const GxCuModelDesc*) = nullptr;
    void (*shutdown)(void) = nullptr;
    int  (*alloc_slot)(int, const void*, size_t, int, int, const void*, size_t, int, int, const void*, size_t, int, int, int32_t*) = nullptr;
    int  (*finalize)(void) = nullptr;
    int  (*dispatch_sync)(int, int, int, const float*, int, const GxCuTask*, int, float*, int, int) = nullptr;
    void (*query_stats)(GxCuStats*) = nullptr;
    void (*query_stage_ns)(uint64_t*, uint64_t*) = nullptr;
    void (*dump_attrs)(void) = nullptr;
    const char* (*last_error)(void) = nullptr;
};

static void run_bw_suite(const CuSym& cu, const char* label, int gu_t, int dn_t,
                         int embd, int moe_inter, const std::vector<float>& x_in, uint32_t& rng)
{
    std::printf("\n=== RTX 4070 Ti BW & Latency (%s, embd=%d, inter=%d) ===\n", label, embd, moe_inter);
    const int rbg = (embd / gx::block_elems(gu_t)) * gx::block_bytes(gu_t);
    const int rbd = (moe_inter / gx::block_elems(dn_t)) * gx::block_bytes(dn_t);
    const size_t exp_bytes = (size_t)moe_inter * rbg * 2 + (size_t)embd * rbd;
    std::vector<uint8_t> g_b, u_b, d_b;
    fill_quant_bytes(g_b, gu_t, moe_inter, embd, rng);
    fill_quant_bytes(u_b, gu_t, moe_inter, embd, rng);
    fill_quant_bytes(d_b, dn_t, embd, moe_inter, rng);

    std::vector<int32_t> bench_slots(32);
    for (int i = 0; i < 32; ++i) {
        if (cu.alloc_slot(0, g_b.data(), g_b.size(), gu_t, rbg,
                          u_b.data(), u_b.size(), gu_t, rbg,
                          d_b.data(), d_b.size(), dn_t, rbd, &bench_slots[(size_t)i]) != 0) {
            std::fprintf(stderr, "FAIL: bench upload %s\n", label);
            std::exit(1);
        }
    }
    cu.finalize();

    const int n_exps_list[] = {1, 2, 4, 8, 16, 32};
    const int bench_Ts[] = {1, 8};
    for (int T : bench_Ts) {
        for (int ne : n_exps_list) {
            std::vector<GxCuTask> tasks((size_t)ne);
            for (int i = 0; i < ne; ++i) {
                tasks[(size_t)i].cu_slot = bench_slots[(size_t)i];
                tasks[(size_t)i].tok_mask = (1u << T) - 1u;
                for (int t = 0; t < T; ++t) tasks[(size_t)i].weights[t] = 0.1f;
            }
            std::vector<float> y_out((size_t)T * embd, 0.0f);
            for (int w = 0; w < 20; ++w)
                cu.dispatch_sync(0, 0, T, x_in.data(), embd, tasks.data(), ne, y_out.data(), embd, 0);

            GxCuStats s0{}, s1{};
            uint64_t gu0 = 0, dn0 = 0, gu1 = 0, dn1 = 0;
            cu.query_stats(&s0);
            if (cu.query_stage_ns) cu.query_stage_ns(&gu0, &dn0);
            const int reps = 100;
            const uint64_t t0 = now_ns();
            for (int r = 0; r < reps; ++r)
                cu.dispatch_sync(0, 0, T, x_in.data(), embd, tasks.data(), ne, y_out.data(), embd, 0);
            const double avg_e2e_us = (double)(now_ns() - t0) / (1000.0 * reps);
            cu.query_stats(&s1);
            if (cu.query_stage_ns) cu.query_stage_ns(&gu1, &dn1);
            const double avg_kern_us = (double)(s1.total_kernel_ns - s0.total_kernel_ns) / (1000.0 * reps);
            const double avg_gu_us   = (double)(gu1 - gu0) / (1000.0 * reps);
            const double avg_dn_us   = (double)(dn1 - dn0) / (1000.0 * reps);
            const double w_bytes = (double)ne * (double)exp_bytes;
            const double e2e_bw  = w_bytes / (avg_e2e_us * 1000.0);
            const double kern_bw = (avg_kern_us > 0.0) ? (w_bytes / (avg_kern_us * 1000.0)) : 0.0;
            std::printf("  T=%2d exps=%2d e2e=%6.1f us (%5.1f GB/s) kern=%6.1f us (%5.1f GB/s) [gu=%5.1f dn=%5.1f]\n",
                        T, ne, avg_e2e_us, e2e_bw, avg_kern_us, kern_bw, avg_gu_us, avg_dn_us);
        }
    }
}

int main(int argc, char** argv) {
    setenv("GX_CUDA_MOE_PROFILE", "1", 1);
    const char* so_path = (argc > 1) ? argv[1] : "./build/libgx_cuda_moe.so";
    const int dev_id = (argc > 2) ? std::atoi(argv[2]) : 0;
    void* lib = dlopen(so_path, RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::fprintf(stderr, "FAIL: dlopen(%s): %s\n", so_path, dlerror());
        return 1;
    }
    CuSym cu{};
    cu.init          = (decltype(cu.init))dlsym(lib, "gx_cu_init");
    cu.shutdown      = (decltype(cu.shutdown))dlsym(lib, "gx_cu_shutdown");
    cu.alloc_slot    = (decltype(cu.alloc_slot))dlsym(lib, "gx_cu_alloc_expert_slot");
    cu.finalize      = (decltype(cu.finalize))dlsym(lib, "gx_cu_finalize_uploads");
    cu.dispatch_sync = (decltype(cu.dispatch_sync))dlsym(lib, "gx_cu_dispatch_sync");
    cu.query_stats    = (decltype(cu.query_stats))dlsym(lib, "gx_cu_query_stats");
    cu.query_stage_ns = (decltype(cu.query_stage_ns))dlsym(lib, "gx_cu_query_stage_ns");
    cu.dump_attrs     = (decltype(cu.dump_attrs))dlsym(lib, "gx_cu_dump_kernel_attrs");
    cu.last_error    = (decltype(cu.last_error))dlsym(lib, "gx_cu_last_error");
    if (!cu.init || !cu.shutdown || !cu.alloc_slot || !cu.finalize ||
        !cu.dispatch_sync || !cu.query_stats || !cu.dump_attrs) {
        std::fprintf(stderr, "FAIL: missing symbols in %s\n", so_path);
        return 1;
    }

    const int embd = 2560;
    const int moe_inter = 640;
    GxCuModelDesc desc{48, embd, moe_inter, 10, 16, GX_CU_ACT_SWIGLU, 0.0f};
    if (cu.init(dev_id, 2ull * 1024ull * 1024ull * 1024ull, &desc) != 0) {
        std::fprintf(stderr, "FAIL: gx_cu_init(dev=%d): %s\n", dev_id, cu.last_error());
        return 1;
    }

    GxCuStats st{};
    cu.query_stats(&st);
    std::printf("=== RTX 4070 Ti CUDA MoE Standalone Test (v2 Audit-Hardened) ===\n");
    std::printf("Device: %s (sm_%d%d), VRAM: %.2f GiB total, %.2f GiB budget\n",
                st.device_name, st.sm_major, st.sm_minor,
                (double)st.vram_total_bytes / 1073741824.0,
                (double)st.vram_budget_bytes / 1073741824.0);
    cu.dump_attrs();
    std::printf("Hardware cuFuncGetAttribute summary: max_kernel_regs=%d, total_spill_bytes=%d\n",
                st.max_kernel_regs, st.total_spill_bytes);
    if (st.max_kernel_regs <= 0) {
        std::fprintf(stderr, "FAIL: max_kernel_regs == 0 (attribute query broken!)\n");
        cu.shutdown();
        return 1;
    }
    if (st.total_spill_bytes != 0) {
        std::fprintf(stderr, "FAIL: non-zero hardware local/spill bytes (%d)\n", st.total_spill_bytes);
        cu.shutdown();
        return 1;
    }

    // 1. Strict parity test across all 13 quant types & T = {1, 4, 8, 16}
    struct QCase { const char* name; int gu_t; int dn_t; };
    const QCase cases[] = {
        {"IQ3_XXS/IQ4_NL", 18, 20},
        {"IQ2_S/Q2_0",     22, 42},
        {"IQ3_S/IQ4_NL",   21, 20},
        {"IQ4_XS/Q2_0",    23, 42},
        {"Q4_K/Q5_1",      12, 7},
        {"Q5_K/Q8_0",      13, 8},
        {"Q6_K/Q8_0",      14, 8},
        {"Q8_0/Q5_1",      8,  7},
        {"Q5_0/Q4_0",      6,  2},
    };
    const int Ts[] = {1, 4, 8, 16};
    uint32_t rng = 0x12345678u;
    std::vector<float> x_in(16 * embd);
    for (float& v : x_in) v = ((float)(int)(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;

    int fails = 0;
    for (const auto& c : cases) {
        const int rbg = (embd / gx::block_elems(c.gu_t)) * gx::block_bytes(c.gu_t);
        const int rbd = (moe_inter / gx::block_elems(c.dn_t)) * gx::block_bytes(c.dn_t);
        std::vector<uint8_t> g0, u0, d0, g1, u1, d1;
        fill_quant_bytes(g0, c.gu_t, moe_inter, embd, rng);
        fill_quant_bytes(u0, c.gu_t, moe_inter, embd, rng);
        fill_quant_bytes(d0, c.dn_t, embd, moe_inter, rng);
        fill_quant_bytes(g1, c.gu_t, moe_inter, embd, rng);
        fill_quant_bytes(u1, c.gu_t, moe_inter, embd, rng);
        fill_quant_bytes(d1, c.dn_t, embd, moe_inter, rng);

        int32_t s0 = -1, s1 = -1;
        if (cu.alloc_slot(0, g0.data(), g0.size(), c.gu_t, rbg, u0.data(), u0.size(), c.gu_t, rbg, d0.data(), d0.size(), c.dn_t, rbd, &s0) != 0 ||
            cu.alloc_slot(0, g1.data(), g1.size(), c.gu_t, rbg, u1.data(), u1.size(), c.gu_t, rbg, d1.data(), d1.size(), c.dn_t, rbd, &s1) != 0 ||
            cu.finalize() != 0) {
            std::fprintf(stderr, "FAIL: upload for %s: %s\n", c.name, cu.last_error());
            return 1;
        }

        for (int T : Ts) {
            GxCuTask tasks[2]{};
            tasks[0].cu_slot = s0; tasks[0].tok_mask = (1u << T) - 1u;
            tasks[1].cu_slot = s1; tasks[1].tok_mask = ((1u << T) - 1u) & 0x5555u;
            if (tasks[1].tok_mask == 0) tasks[1].tok_mask = 1u;
            for (int t = 0; t < T; ++t) {
                tasks[0].weights[t] = 0.35f + 0.01f * t;
                tasks[1].weights[t] = 0.25f + 0.02f * t;
                tasks[0].rank_plus1[t] = 1u;
                tasks[1].rank_plus1[t] = 2u;
            }
            std::vector<float> y_cu((size_t)T * embd, 0.0f);
            if (cu.dispatch_sync(0, 0, T, x_in.data(), embd, tasks, 2, y_cu.data(), embd, 0) != 0) {
                std::fprintf(stderr, "FAIL: dispatch %s T=%d: %s\n", c.name, T, cu.last_error());
                return 1;
            }

            std::vector<float> y_ref((size_t)T * embd, 0.0f);
            for (int t = 0; t < T; ++t) {
                const float* xt = x_in.data() + (size_t)t * embd;
                for (int u = 0; u < 2; ++u) {
                    if (!((tasks[u].tok_mask >> t) & 1u)) continue;
                    const auto& gg = (u == 0) ? g0 : g1;
                    const auto& uu = (u == 0) ? u0 : u1;
                    const auto& dd = (u == 0) ? d0 : d1;
                    std::vector<float> h(moe_inter);
                    for (int r = 0; r < moe_inter; ++r) {
                        float gv = ref_dot_row(gg.data() + (size_t)r * rbg, embd, c.gu_t, xt);
                        float uv = ref_dot_row(uu.data() + (size_t)r * rbg, embd, c.gu_t, xt);
                        h[(size_t)r] = silu_ref(gv) * uv;
                    }
                    for (int r = 0; r < embd; ++r) {
                        float dv = ref_dot_row(dd.data() + (size_t)r * rbd, moe_inter, c.dn_t, h.data());
                        y_ref[(size_t)t * embd + r] += tasks[u].weights[t] * dv;
                    }
                }
            }

            double dot = 0, na = 0, nb = 0, maxabs = 0;
            int nans = 0;
            for (size_t i = 0; i < y_cu.size(); ++i) {
                if (!std::isfinite(y_cu[i])) { ++nans; continue; }
                double a = y_cu[i], b = y_ref[i];
                dot += a * b; na += a * a; nb += b * b;
                double d = std::fabs(a - b);
                if (d > maxabs) maxabs = d;
            }
            double cos_v = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
            bool ok = (nans == 0 && cos_v >= 0.999999 && maxabs <= 5e-4);
            if (!ok) ++fails;
            if (T == 1 || T == 8 || T == 16 || !ok) {
                std::printf("  [parity] %-15s T=%2d  cos=%.9f  maxabs=%.2e  nans=%d  %s\n",
                            c.name, T, cos_v, maxabs, nans, ok ? "PASS" : "FAIL");
            }
        }
        // 1b. Strict 0-ULP _t1 == _bt permuted-rank bit-identity test (guarantees DIFF==0 for --spec 7 == --spec 0!)
        {
            std::vector<uint8_t> g2, u2, d2;
            fill_quant_bytes(g2, c.gu_t, moe_inter, embd, rng);
            fill_quant_bytes(u2, c.gu_t, moe_inter, embd, rng);
            fill_quant_bytes(d2, c.dn_t, embd, moe_inter, rng);
            int32_t s2 = -1;
            if (cu.alloc_slot(0, g2.data(), g2.size(), c.gu_t, rbg, u2.data(), u2.size(), c.gu_t, rbg, d2.data(), d2.size(), c.dn_t, rbd, &s2) != 0 ||
                cu.finalize() != 0) {
                std::fprintf(stderr, "FAIL: upload s2 for %s\n", c.name);
                return 1;
            }
            const int T8 = 8;
            const int32_t slots3[3] = {s0, s1, s2};
            // Permute router ranks differently per token so cross-token dedup order u != router rank order!
            static const uint8_t kPerm[8][3] = {
                {1, 2, 3}, {3, 1, 2}, {2, 3, 1}, {3, 2, 1},
                {2, 1, 3}, {1, 3, 2}, {3, 1, 0}, {0, 3, 1}
            };
            GxCuTask bt_tasks[3]{};
            for (int u = 0; u < 3; ++u) {
                bt_tasks[u].cu_slot = slots3[u];
                bt_tasks[u].tok_mask = 0u;
                for (int t = 0; t < T8; ++t) {
                    if (kPerm[t][u] > 0u) {
                        bt_tasks[u].tok_mask |= (1u << t);
                        bt_tasks[u].weights[t] = 0.15f + 0.07f * (float)u + 0.013f * (float)t;
                        bt_tasks[u].rank_plus1[t] = kPerm[t][u];
                    }
                }
            }
            std::vector<float> y_bt((size_t)T8 * embd, 0.0f);
            if (cu.dispatch_sync(0, 0, T8, x_in.data(), embd, bt_tasks, 3, y_bt.data(), embd, 0) != 0) {
                std::fprintf(stderr, "FAIL: bt0ulp dispatch %s\n", c.name);
                return 1;
            }
            int bit_diffs = 0;
            for (int t = 0; t < T8; ++t) {
                // Build T=1 task list in strictly ascending router rank order (matching T=1 decode!)
                GxCuTask t1_tasks[3]{};
                int n1 = 0;
                for (uint8_t rk = 1; rk <= 3; ++rk) {
                    for (int u = 0; u < 3; ++u) {
                        if (kPerm[t][u] == rk) {
                            t1_tasks[n1].cu_slot = slots3[u];
                            t1_tasks[n1].tok_mask = 1u;
                            t1_tasks[n1].weights[0] = bt_tasks[u].weights[t];
                            t1_tasks[n1].rank_plus1[0] = rk;
                            ++n1;
                        }
                    }
                }
                std::vector<float> y_t1((size_t)embd, 0.0f);
                if (cu.dispatch_sync(0, 0, 1, x_in.data() + (size_t)t * embd, embd, t1_tasks, n1, y_t1.data(), embd, 0) != 0) {
                    std::fprintf(stderr, "FAIL: t10ulp dispatch %s t=%d\n", c.name, t);
                    return 1;
                }
                for (int r = 0; r < embd; ++r) {
                    uint32_t b_bt = 0, b_t1 = 0;
                    std::memcpy(&b_bt, &y_bt[(size_t)t * embd + (size_t)r], 4);
                    std::memcpy(&b_t1, &y_t1[(size_t)r], 4);
                    if (b_bt != b_t1) ++bit_diffs;
                }
            }
            if (bit_diffs != 0) ++fails;
            std::printf("  [0-ULP t1==bt] %-15s T=8 permuted-ranks  bit_diffs=%d  %s\n",
                        c.name, bit_diffs, bit_diffs == 0 ? "PASS" : "FAIL");
        }
    }
    if (fails > 0) {
        std::fprintf(stderr, "PARITY FAILED (%d cases)\n", fails);
        cu.shutdown();
        return 1;
    }
    std::printf("PARITY: ALL 36 + 9 (0-ULP T1==BT) CASES PASS\n");

    // 2. Bandwidth & Latency Microbench on BOTH IQ3_S/IQ4_NL and Q4_K/Q5_1
    run_bw_suite(cu, "IQ3_S/IQ4_NL", 21, 20, embd, moe_inter, x_in, rng);
    run_bw_suite(cu, "Q4_K/Q5_1",    12, 7,  embd, moe_inter, x_in, rng);
    cu.shutdown();

    // 2b. Wave N1 (GX_CU_API_VERSION=3): NemoChonk MXFP4 (type=39, embd=768, inter=4096, rbu=408, rbd=2176,
    //     act_kind=1 non-gated relu2_clamp=16.0f, gate_raw=nullptr) parity + 0-ULP T=1==T=8 + BW!
    {
        const int nc_embd = 768;
        const int nc_inter = 4096;
        const int rbu = (nc_embd / 32) * 17;   // 408 B
        const int rbd = (nc_inter / 32) * 17;  // 2176 B
        GxCuModelDesc nc_desc{40, nc_embd, nc_inter, 10, 16, GX_CU_ACT_RELU2_CLAMP, 16.0f};
        if (cu.init(dev_id, 2ull * 1024ull * 1024ull * 1024ull, &nc_desc) != 0) {
            std::fprintf(stderr, "FAIL: NemoChonk MXFP4 gx_cu_init: %s\n", cu.last_error());
            return 1;
        }
        GxCuStats nst{};
        cu.query_stats(&nst);
        if (nst.total_spill_bytes != 0) {
            std::fprintf(stderr, "FAIL: NemoChonk MXFP4 non-zero spill bytes (%d)\n", nst.total_spill_bytes);
            cu.shutdown();
            return 1;
        }
        std::vector<float> nx_in(16 * nc_embd);
        for (float& v : nx_in) v = ((float)(int)(xorshift32(rng) & 0xFFFFu) / 32768.0f - 1.0f) * 0.5f;
        std::vector<uint8_t> u0, d0, u1, d1, u2, d2;
        fill_quant_bytes(u0, 39, nc_inter, nc_embd, rng);
        fill_quant_bytes(d0, 39, nc_embd, nc_inter, rng);
        fill_quant_bytes(u1, 39, nc_inter, nc_embd, rng);
        fill_quant_bytes(d1, 39, nc_embd, nc_inter, rng);
        fill_quant_bytes(u2, 39, nc_inter, nc_embd, rng);
        fill_quant_bytes(d2, 39, nc_embd, nc_inter, rng);
        int32_t s0 = -1, s1 = -1, s2 = -1;
        // Explicitly pass gate_raw == nullptr, gate_b == 0 (33% less VRAM!)
        if (cu.alloc_slot(0, nullptr, 0, 0, 0, u0.data(), u0.size(), 39, rbu, d0.data(), d0.size(), 39, rbd, &s0) != 0 ||
            cu.alloc_slot(0, nullptr, 0, 0, 0, u1.data(), u1.size(), 39, rbu, d1.data(), d1.size(), 39, rbd, &s1) != 0 ||
            cu.alloc_slot(0, nullptr, 0, 0, 0, u2.data(), u2.size(), 39, rbu, d2.data(), d2.size(), 39, rbd, &s2) != 0 ||
            cu.finalize() != 0) {
            std::fprintf(stderr, "FAIL: NemoChonk MXFP4 upload: %s\n", cu.last_error());
            cu.shutdown();
            return 1;
        }
        int nc_fails = 0;
        for (int T : {1, 8}) {
            GxCuTask tasks[2]{};
            tasks[0].cu_slot = s0; tasks[0].tok_mask = (1u << T) - 1u;
            tasks[1].cu_slot = s1; tasks[1].tok_mask = ((1u << T) - 1u) & 0x5555u;
            if (tasks[1].tok_mask == 0) tasks[1].tok_mask = 1u;
            for (int t = 0; t < T; ++t) {
                tasks[0].weights[t] = 0.35f + 0.01f * t; tasks[0].rank_plus1[t] = 1u;
                tasks[1].weights[t] = 0.25f + 0.02f * t; tasks[1].rank_plus1[t] = 2u;
            }
            std::vector<float> y_cu((size_t)T * nc_embd, 0.0f), y_ref((size_t)T * nc_embd, 0.0f);
            if (cu.dispatch_sync(0, 0, T, nx_in.data(), nc_embd, tasks, 2, y_cu.data(), nc_embd, 0) != 0) {
                std::fprintf(stderr, "FAIL: NemoChonk MXFP4 dispatch T=%d: %s\n", T, cu.last_error());
                cu.shutdown();
                return 1;
            }
            for (int t = 0; t < T; ++t) {
                const float* xt = nx_in.data() + (size_t)t * nc_embd;
                for (int u = 0; u < 2; ++u) {
                    if (!((tasks[u].tok_mask >> t) & 1u)) continue;
                    const auto& uu = (u == 0) ? u0 : u1;
                    const auto& dd = (u == 0) ? d0 : d1;
                    std::vector<float> h((size_t)nc_inter);
                    for (int r = 0; r < nc_inter; ++r) {
                        float uv = ref_dot_row(uu.data() + (size_t)r * rbu, nc_embd, 39, xt);
                        h[(size_t)r] = relu2_clamp_ref(uv, 16.0f);
                    }
                    for (int r = 0; r < nc_embd; ++r) {
                        float dv = ref_dot_row(dd.data() + (size_t)r * rbd, nc_inter, 39, h.data());
                        y_ref[(size_t)t * nc_embd + r] += tasks[u].weights[t] * dv;
                    }
                }
            }
            double dot = 0, na = 0, nb = 0, maxabs = 0;
            int nans = 0;
            for (size_t i = 0; i < y_cu.size(); ++i) {
                if (!std::isfinite(y_cu[i])) { ++nans; continue; }
                double a = y_cu[i], b = y_ref[i];
                dot += a * b; na += a * a; nb += b * b;
                double d = std::fabs(a - b);
                if (d > maxabs) maxabs = d;
            }
            double cos_v = (na > 0 && nb > 0) ? dot / std::sqrt(na * nb) : 0.0;
            const char* dp4a_env = std::getenv("GX_MXFP4_DP4A");
            const bool dp4a_on = (dp4a_env && dp4a_env[0] == '1');
            bool ok = dp4a_on ? (nans == 0 && cos_v >= 0.999) : (nans == 0 && cos_v >= 0.999999 && maxabs <= 5e-4);
            if (!ok) ++nc_fails;
            std::printf("  [parity] MXFP4/relu2(16) T=%2d  cos=%.9f  maxabs=%.2e  dp4a=%d  %s\n",
                        T, cos_v, maxabs, dp4a_on ? 1 : 0, ok ? "PASS" : "FAIL");
        }
        // Strict 0-ULP T=1 == T=8 permuted ascending rank_plus1 check for MXFP4 non-gated!
        {
            const int T8 = 8;
            const int32_t slots3[3] = {s0, s1, s2};
            static const uint8_t kPerm[8][3] = {
                {1, 2, 3}, {3, 1, 2}, {2, 3, 1}, {3, 2, 1},
                {2, 1, 3}, {1, 3, 2}, {3, 1, 0}, {0, 3, 1}
            };
            GxCuTask bt_tasks[3]{};
            for (int u = 0; u < 3; ++u) {
                bt_tasks[u].cu_slot = slots3[u];
                for (int t = 0; t < T8; ++t) {
                    if (kPerm[t][u] > 0u) {
                        bt_tasks[u].tok_mask |= (1u << t);
                        bt_tasks[u].weights[t] = 0.15f + 0.07f * (float)u + 0.013f * (float)t;
                        bt_tasks[u].rank_plus1[t] = kPerm[t][u];
                    }
                }
            }
            std::vector<float> y_bt((size_t)T8 * nc_embd, 0.0f);
            cu.dispatch_sync(0, 0, T8, nx_in.data(), nc_embd, bt_tasks, 3, y_bt.data(), nc_embd, 0);
            int bit_diffs = 0;
            for (int t = 0; t < T8; ++t) {
                GxCuTask t1_tasks[3]{};
                int n1 = 0;
                for (uint8_t rk = 1; rk <= 3; ++rk) {
                    for (int u = 0; u < 3; ++u) {
                        if (kPerm[t][u] == rk) {
                            t1_tasks[n1].cu_slot = slots3[u];
                            t1_tasks[n1].tok_mask = 1u;
                            t1_tasks[n1].weights[0] = bt_tasks[u].weights[t];
                            t1_tasks[n1].rank_plus1[0] = rk;
                            ++n1;
                        }
                    }
                }
                std::vector<float> y_t1((size_t)nc_embd, 0.0f);
                cu.dispatch_sync(0, 0, 1, nx_in.data() + (size_t)t * nc_embd, nc_embd, t1_tasks, n1, y_t1.data(), nc_embd, 0);
                for (int r = 0; r < nc_embd; ++r) {
                    uint32_t b_bt = 0, b_t1 = 0;
                    std::memcpy(&b_bt, &y_bt[(size_t)t * nc_embd + (size_t)r], 4);
                    std::memcpy(&b_t1, &y_t1[(size_t)r], 4);
                    if (b_bt != b_t1) ++bit_diffs;
                }
            }
            if (bit_diffs != 0) ++nc_fails;
            std::printf("  [0-ULP t1==bt] MXFP4/relu2(16) T=8 permuted-ranks  bit_diffs=%d  %s\n",
                        bit_diffs, bit_diffs == 0 ? "PASS" : "FAIL");
        }
        cu.shutdown();
        if (nc_fails > 0) {
            std::fprintf(stderr, "NEMOCHONK MXFP4 PARITY FAILED (%d cases)\n", nc_fails);
            return 1;
        }
        // Quick act_kind=2 (asymmetric clamped SwiGLU limit=10.0) smoke check (Hy4.1 / DS-V4.1 ready!)
        GxCuModelDesc c2_desc{40, 768, 512, 16, 16, GX_CU_ACT_SWIGLU_CLAMP, 10.0f};
        if (cu.init(dev_id, 512ull * 1024ull * 1024ull, &c2_desc) != 0) {
            std::fprintf(stderr, "FAIL: ClampedSwiGLU gx_cu_init: %s\n", cu.last_error());
            return 1;
        }
        std::vector<uint8_t> cg, cuw, cd;
        fill_quant_bytes(cg, 39, 512, 768, rng);
        fill_quant_bytes(cuw, 39, 512, 768, rng);
        fill_quant_bytes(cd, 39, 768, 512, rng);
        int32_t cs0 = -1;
        const int rbg2 = (768 / 32) * 17, rbd2 = (512 / 32) * 17;
        if (cu.alloc_slot(0, cg.data(), cg.size(), 39, rbg2, cuw.data(), cuw.size(), 39, rbg2,
                          cd.data(), cd.size(), 39, rbd2, &cs0) != 0 || cu.finalize() != 0) {
            std::fprintf(stderr, "FAIL: ClampedSwiGLU upload\n");
            cu.shutdown();
            return 1;
        }
        GxCuTask c2t{};
        c2t.cu_slot = cs0; c2t.tok_mask = 1u; c2t.weights[0] = 0.5f; c2t.rank_plus1[0] = 1u;
        std::vector<float> y_c2(768, 0.0f), y_c2ref(768, 0.0f);
        cu.dispatch_sync(0, 0, 1, nx_in.data(), 768, &c2t, 1, y_c2.data(), 768, 0);
        std::vector<float> h2(512);
        for (int r = 0; r < 512; ++r) {
            float gv = ref_dot_row(cg.data() + (size_t)r * rbg2, 768, 39, nx_in.data());
            float uv = ref_dot_row(cuw.data() + (size_t)r * rbg2, 768, 39, nx_in.data());
            h2[(size_t)r] = swiglu_clamp_ref(gv, uv, 10.0f);
        }
        double maxabs2 = 0.0, dot2 = 0.0, na2 = 0.0, nb2 = 0.0;
        int nans2 = 0;
        for (int r = 0; r < 768; ++r) {
            y_c2ref[(size_t)r] = 0.5f * ref_dot_row(cd.data() + (size_t)r * rbd2, 512, 39, h2.data());
            if (!std::isfinite(y_c2[(size_t)r])) { ++nans2; continue; }
            double a = y_c2[(size_t)r], b = y_c2ref[(size_t)r];
            dot2 += a * b; na2 += a * a; nb2 += b * b;
            double d = std::fabs(a - b);
            if (d > maxabs2) maxabs2 = d;
        }
        cu.shutdown();
        const double cos2 = (na2 > 0 && nb2 > 0) ? dot2 / std::sqrt(na2 * nb2) : 0.0;
        const char* dp4a_env2 = std::getenv("GX_MXFP4_DP4A");
        const bool dp4a_on2 = (dp4a_env2 && dp4a_env2[0] == '1');
        const bool ok2 = dp4a_on2 ? (nans2 == 0 && cos2 >= 0.999 && maxabs2 <= 2e-2)
                                  : (nans2 == 0 && cos2 >= 0.999999 && maxabs2 <= 5e-4);
        if (!ok2) {
            std::fprintf(stderr, "FAIL: ClampedSwiGLU cos=%.9f maxabs=%.2e dp4a=%d\n",
                         cos2, maxabs2, dp4a_on2 ? 1 : 0);
            return 1;
        }
        std::printf("  [parity] MXFP4/swiglu_clamp(10) T=1  cos=%.9f  maxabs=%.2e  dp4a=%d  PASS\n",
                    cos2, maxabs2, dp4a_on2 ? 1 : 0);
    }

    // 3. Full 10.5 GiB Static Pool Upload Test
    std::printf("\n=== Full 10.5 GiB Static Pool Upload Test ===\n");
    const uint64_t target_bytes = (uint64_t)(10.5 * 1024.0 * 1024.0 * 1024.0);
    if (cu.init(dev_id, target_bytes, &desc) != 0) {
        std::fprintf(stderr, "FAIL: 10.5 GiB gx_cu_init(dev=%d): %s\n", dev_id, cu.last_error());
        return 1;
    }
    const int rbg_iq3 = (embd / 256) * 110;
    const int rbd_iq4 = (moe_inter / 32) * 18;
    std::vector<uint8_t> g_b, u_b, d_b;
    fill_quant_bytes(g_b, 21, moe_inter, embd, rng);
    fill_quant_bytes(u_b, 21, moe_inter, embd, rng);
    fill_quant_bytes(d_b, 20, embd, moe_inter, rng);
    const uint64_t t_up0 = now_ns();
    int uploaded = 0;
    while (true) {
        int32_t sl = -1;
        int rc = cu.alloc_slot(uploaded % 48, g_b.data(), g_b.size(), 21, rbg_iq3,
                               u_b.data(), u_b.size(), 21, rbg_iq3,
                               d_b.data(), d_b.size(), 20, rbd_iq4, &sl);
        if (rc != 0) break;
        ++uploaded;
    }
    cu.finalize();
    const double up_s = (double)(now_ns() - t_up0) / 1e9;
    cu.query_stats(&st);
    std::printf("  Uploaded %d IQ3_S experts (%.2f GiB / %.2f GiB budget) in %.2f s (%.2f GB/s)\n",
                uploaded, (double)st.vram_used_bytes / 1073741824.0,
                (double)st.vram_budget_bytes / 1073741824.0,
                up_s, (double)st.vram_used_bytes / (up_s * 1e9));
    cu.shutdown();
    std::printf("TEST_CU_MOE_STANDALONE: ALL PASS\n");
    return 0;
}
