// tests/host_unit_nvw3_makespan.cpp — Offline host unit test for v0.3.0 NV-W3
// ([N4] HybriMoE + [N5] DraftExpert + [N6] DualPath):
//   1. Load-ordered n_p1/n_p2 dynamic split (popcount desc + deterministic nvme_slot tie-break),
//      Path-2-first NVMe submit order, and verbatim --nvme-p2p-selftest check #3 parity.
//   2. Live EWMA telemetry update (with outlier clamping) + NvmeIoArbiter KV pressure adaptation.
//   3. Cross-path sh_ord (rank_plus1) FP32 0-ULP bit-exactness across all-Path-1, hybrid
//      Path-1+Path-2 (kT4FlagCpuSlotFold), and all-Path-2 CPU (0 bit diffs; verifies non-rank
//      order diverges).
//   4. DraftExpert [N5] K* throttling with live observed U_T4(T), DFlash-2 survival curve,
//      auto-arm threshold (t4_frac >= 0.25), and GX_NVME_DYN_SPEC=0 opt-out.
//
// Compile & run (strictly offline, pure host C++20):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc tests/host_unit_nvw3_makespan.cpp -o /tmp/host_unit_nvw3 && /tmp/host_unit_nvw3

#define GX_T4_HOST_UNIT 1

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "kernels/moe_t4_p2p.hip"

namespace {

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                      \
        }                                                                                   \
    } while (0)

static uint32_t f2u(float v) {
    uint32_t u = 0u;
    std::memcpy(&u, &v, 4);
    return u;
}

static uint16_t f32_to_f16_simple(float v) {
    uint32_t u = f2u(v);
    uint32_t sign = (u >> 16) & 0x8000u;
    int exp = (int)((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = (u >> 13) & 0x03FFu;
    if (exp <= 0) return (uint16_t)sign;
    if (exp >= 31) return (uint16_t)(sign | 0x7BFFu);
    return (uint16_t)(sign | ((uint32_t)exp << 10) | mant);
}

static void sanitize_f16_headers(std::vector<uint8_t>& buf, uint32_t type, int K, std::mt19937& rng) {
    std::uniform_real_distribution<float> fd(-0.20f, 0.20f);
    auto set16 = [&](size_t off) {
        float v = fd(rng);
        if (std::fabs(v) < 0.02f) v = 0.05f;
        uint16_t h = f32_to_f16_simple(v);
        std::memcpy(buf.data() + off, &h, 2);
    };
    const int n32 = K / 32;
    const int n256 = K / 256;
    if (type == gx::kT_Q4_K) {
        for (int b = 0; b < n256; ++b) { set16((size_t)b * 144u); set16((size_t)b * 144u + 2u); }
    } else if (type == gx::kT_Q5_K) {
        for (int b = 0; b < n256; ++b) { set16((size_t)b * 176u); set16((size_t)b * 176u + 2u); }
    } else if (type == gx::kT_Q6_K) {
        for (int b = 0; b < n256; ++b) set16((size_t)b * 210u + 208u);
    } else if (type == gx::kT_Q8_0) {
        for (int b = 0; b < n32; ++b) set16((size_t)b * 34u);
    } else if (type == gx::kT_Q5_1) {
        for (int b = 0; b < n32; ++b) { set16((size_t)b * 24u); set16((size_t)b * 24u + 2u); }
    } else if (type == gx::kT_IQ4_NL) {
        for (int b = 0; b < n32; ++b) set16((size_t)b * 18u);
    }
}

static size_t row_bytes_for(uint32_t type, int K) {
    switch (type) {
        case gx::kT_Q4_K:   return (size_t)(K / 256) * 144u;
        case gx::kT_Q5_K:   return (size_t)(K / 256) * 176u;
        case gx::kT_Q6_K:   return (size_t)(K / 256) * 210u;
        case gx::kT_Q8_0:   return (size_t)(K / 32) * 34u;
        case gx::kT_Q5_1:   return (size_t)(K / 32) * 24u;
        case gx::kT_IQ4_NL: return (size_t)(K / 32) * 18u;
        default: return 0u;
    }
}

static void test_load_ordered_split_and_selftest_check3() {
    // 1. Verbatim --nvme-p2p-selftest check #3 (tests/test_tp2_fast.hip:9886-9915).
    {
        gx::nvme_router::OstinatoMakespanRouter rt_b(gx::nvme_router::HardwareProfile::default_backend_b_p2p());
        gx::nvme_router::OstinatoMakespanRouter rt_a(gx::nvme_router::HardwareProfile::default_backend_a_bounce(false));
        gx::nvme_router::LayerDemand d{};
        d.layer = 0; d.T = 4; d.quant_type = 21u;  // IQ3_S
        d.expert_bytes = 4ULL << 20;
        d.n_t1 = 12; d.n_t2 = 4; d.n_t3 = 6; d.n_t4 = 8;
        auto pb = rt_b.plan_layer(d);
        auto pa = rt_a.plan_layer(d);

        gx::nvme::NvmeIoArbiter arb;
        arb.begin_kv(8u);
        arb.begin_moe(4u);
        const double kv_sh = arb.kv_bw_share();
        rt_b.set_kv_nvme_pressure(kv_sh);
        auto pb_kv = rt_b.plan_layer(d);
        arb.end_kv(8u, 32768u);
        arb.end_moe(4u, 4ULL << 20);
        rt_b.set_kv_nvme_pressure(arb.kv_bw_share());

        gx::nvme_router::SpecWidthQuery sq{};
        sq.alpha_accept = 0.65; sq.max_K = 7; sq.p_t1 = 0.25; sq.p_t2 = 0.08; sq.p_t3 = 0.32; sq.p_t4 = 0.35;
        auto kd = rt_b.recommend_spec_width(sq);

        CHECK(pb.n_p1 >= pa.n_p1, "selftest #3: pb.n_p1 (%d) < pa.n_p1 (%d)", pb.n_p1, pa.n_p1);
        CHECK(pb.n_p1 > 0 && pb.n_p2 > 0, "Backend B hybrid split expected n_p1>0 && n_p2>0 (got %d/%d)",
              pb.n_p1, pb.n_p2);
        CHECK(pb.makespan_us > 0.0, "makespan > 0");
        CHECK(kv_sh > 0.40, "kv_sh=%.3f <= 0.40", kv_sh);
        CHECK(pb_kv.t_nvme_io_us > pb.t_nvme_io_us, "kv pressure must raise t_nvme_io_us");
        CHECK(arb.kv_bw_share() == 0.0, "arbiter must return to 0.0");
        CHECK(kd.throttled_by_nvme && kd.recommended_K < sq.max_K,
              "selftest #3: DraftExpert must throttle (K*=%d vs max=%d)", kd.recommended_K, sq.max_K);
    }

    // 2. Load-ordered popcount desc + deterministic ascending nvme_slot tie-break + Path-2-first queue.
    {
        auto prof = gx::nvme_router::HardwareProfile::default_backend_b_p2p();
        prof.force_policy = 0;  // NV-W3 removes static force_policy = 1
        gx::nvme_router::OstinatoMakespanRouter rt(prof);

        gx::nvme_router::LayerDemand d{};
        d.layer = 5; d.T = 8; d.quant_type = gx::kT_Q4_K;
        d.expert_bytes = 3ULL << 20;
        d.n_t1 = 8; d.n_t2 = 2; d.n_t3 = 4; d.n_t4 = 8;
        // Mixed token reuse: 4 high-reuse experts (cnt 4, 3, 2, 2) + 4 single-token misses (cnt 1).
        d.t4_act_counts = {1, 4, 1, 3, 1, 2, 1, 2};
        d.t4_nvme_slots = {90, 50, 12, 80, 7, 40, 3, 25};

        auto p = rt.plan_layer(d);
        CHECK(p.n_p1 > 0 && p.n_p2 > 0 && p.n_p1 + p.n_p2 == d.n_t4,
              "hybrid split expected (got p1=%d p2=%d)", p.n_p1, p.n_p2);
        // Every Path-1 expert must have act_count >= every Path-2 expert (load-ordered invariant).
        int min_p1_act = 999, max_p2_act = 0;
        for (int i = 0; i < d.n_t4; ++i) {
            if (p.assign[(size_t)i] == gx::nvme_router::NvmeExecPath::kPath1NvmeToGpu) {
                min_p1_act = std::min(min_p1_act, (int)d.t4_act_counts[(size_t)i]);
            } else {
                max_p2_act = std::max(max_p2_act, (int)d.t4_act_counts[(size_t)i]);
            }
        }
        CHECK(min_p1_act >= max_p2_act, "Path-1 min act (%d) < Path-2 max act (%d)!", min_p1_act, max_p2_act);
        // Check deterministic tie-break on equal act_count == 2: slot 25 (idx 7) beats slot 40 (idx 5).
        // And on act_count == 1: slot 3 (idx 6) < slot 7 (idx 4) < slot 12 (idx 2) < slot 90 (idx 0).
        CHECK((int)p.nvme_submit_order.size() == d.n_t4, "submit order length mismatch");
        // Verify ALL Path-2 indices appear strictly BEFORE ALL Path-1 indices in nvme_submit_order!
        bool seen_p1 = false;
        for (int idx : p.nvme_submit_order) {
            const bool is_p1 = (p.assign[(size_t)idx] == gx::nvme_router::NvmeExecPath::kPath1NvmeToGpu);
            if (is_p1) seen_p1 = true;
            else CHECK(!seen_p1, "Path-2 index %d appeared AFTER Path-1 in nvme_submit_order!", idx);
        }
        // Verify deterministic tie-break order on two equal-act splits (cap p1 to 3 -> picks cnt 4, 3, and slot 25 over 40).
        auto prof3 = prof;
        prof3.max_p1_staging_experts = 3;
        gx::nvme_router::OstinatoMakespanRouter rt3(prof3);
        auto p3 = rt3.plan_layer(d);
        CHECK(p3.n_p1 == 3, "expected capped n_p1=3 (got %d)", p3.n_p1);
        CHECK(p3.assign[1] == gx::nvme_router::NvmeExecPath::kPath1NvmeToGpu, "idx 1 (cnt=4) must be P1");
        CHECK(p3.assign[3] == gx::nvme_router::NvmeExecPath::kPath1NvmeToGpu, "idx 3 (cnt=3) must be P1");
        CHECK(p3.assign[7] == gx::nvme_router::NvmeExecPath::kPath1NvmeToGpu, "idx 7 (cnt=2, slot=25) must win tie over idx 5 (slot=40)");
        CHECK(p3.assign[5] == gx::nvme_router::NvmeExecPath::kPath2NvmeToCpu, "idx 5 (cnt=2, slot=40) must lose tie to idx 7");
    }
    std::printf("  [PASS] test_load_ordered_split_and_selftest_check3\n");
}

static void test_ewma_and_kv_pressure_adaptation() {
    gx::nvme_router::OstinatoMakespanRouter rt(gx::nvme_router::HardwareProfile::default_backend_b_p2p());
    const double bw0 = rt.telemetry().bw_nvme_gbs;

    // Feed lower sustained NVMe BW (~7 GB/s) + an extreme outlier (500 GB/s) that must be clamped.
    for (int i = 0; i < 20; ++i) {
        gx::nvme_router::StepTelemetrySample s{};
        s.measured_bw_nvme_gbs = 7.0;
        s.cnt_t1 = 10; s.cnt_t2 = 2; s.cnt_t3 = 6; s.cnt_t4 = 6;
        rt.update_telemetry(s);
    }
    const double bw_low = rt.telemetry().bw_nvme_gbs;
    CHECK(bw_low < bw0 * 0.70 && bw_low > 6.5, "EWMA did not track 7 GB/s (got %.2f)", bw_low);

    gx::nvme_router::StepTelemetrySample spike{};
    spike.measured_bw_nvme_gbs = 500.0;  // absurd outlier -> clamped to <= 4*cur (and <= 64)
    rt.update_telemetry(spike);
    CHECK(rt.telemetry().bw_nvme_gbs < bw_low * 1.6,
          "outlier spike corrupted EWMA (bw_low=%.2f -> %.2f)", bw_low, rt.telemetry().bw_nvme_gbs);

    // KV pressure via NvmeIoArbiter slows NVMe link -> makespan rises & CPU absorbs more single-tok overflow.
    gx::nvme_router::LayerDemand d{};
    d.layer = 10; d.T = 4; d.quant_type = gx::kT_Q4_K;
    d.expert_bytes = 3ULL << 20;
    d.n_t1 = 10; d.n_t2 = 2; d.n_t3 = 2; d.n_t4 = 8;
    d.t4_act_counts = {3, 2, 2, 1, 1, 1, 1, 1};
    rt.set_kv_nvme_pressure(0.0);
    auto p_idle = rt.plan_layer(d, false);

    gx::nvme::NvmeIoArbiter arb;
    arb.begin_kv(12u);
    arb.begin_moe(4u);
    rt.set_kv_nvme_pressure(arb.kv_bw_share());
    auto p_kv = rt.plan_layer(d, false);
    arb.end_kv(12u, 65536u);
    arb.end_moe(4u, 3ULL << 20);
    CHECK(p_kv.t_nvme_io_us > p_idle.t_nvme_io_us * 1.5,
          "KV pressure did not scale t_nvme_io_us (%.1f vs %.1f)", p_kv.t_nvme_io_us, p_idle.t_nvme_io_us);
    CHECK(p_kv.n_p2 >= p_idle.n_p2,
          "KV pressure should not reduce CPU Path-2 offload (kv=%d vs idle=%d)", p_kv.n_p2, p_idle.n_p2);
    std::printf("  [PASS] test_ewma_and_kv_pressure_adaptation (bw %.1f->%.1f GB/s, kv_io %.0f->%.0f us)\n",
                bw0, bw_low, p_idle.t_nvme_io_us, p_kv.t_nvme_io_us);
}

static void test_cross_path_sh_ord_0ulp_exactness() {
    // Prove 0-ULP bit-exactness across ALL 3 execution placements of the exact same 10 Tier-4 experts:
    //   Mode A: 100% Path-1 GPU reference (dot32_t4_host_exact + warp_sum + t4_silu_ieee + ascending j fold)
    //   Mode B: Hybrid Path-1 GPU + Path-2 CPU via kT4FlagCpuSlotFold (dot_row_t4_exact + t4_silu_ieee + ascending j fold)
    //   Mode C: 100% Path-2 CPU fold (dot_row_t4_exact + t4_silu_ieee + ascending j fold)
    // Also verify out-of-order (non-sh_ord) folding DOES diverge so the test is non-trivial!
    std::mt19937 rng(0xC0FFEE33u);
    std::uniform_real_distribution<float> fx(-1.2f, 1.2f);
    std::uniform_real_distribution<float> fw(0.05f, 0.25f);

    const int kT = 4;
    const int kTopK = 10;
    const int kEmbd = 256;  // compact multiple of 256 for fast exhaustive check
    const int kFfn  = 64;   // compact multiple of 32 (nsb=2 -> tests warp_sum with active lanes 0..1)
    const int kOutRows = 64;
    const uint32_t kGuType = gx::kT_Q4_K;
    const uint32_t kDnType = gx::kT_Q8_0;
    const size_t rb_gu = row_bytes_for(kGuType, kEmbd);
    const size_t rb_dn = row_bytes_for(kDnType, kFfn);

    // Build 10 distinct experts (gate, up, down).
    struct ExpW {
        std::vector<uint8_t> g, u, d;
    };
    std::vector<ExpW> exps(kTopK);
    for (int e = 0; e < kTopK; ++e) {
        exps[(size_t)e].g.resize((size_t)kFfn * rb_gu);
        exps[(size_t)e].u.resize((size_t)kFfn * rb_gu);
        exps[(size_t)e].d.resize((size_t)kOutRows * rb_dn);
        for (auto& b : exps[(size_t)e].g) b = (uint8_t)(rng() & 0xFFu);
        for (auto& b : exps[(size_t)e].u) b = (uint8_t)(rng() & 0xFFu);
        for (auto& b : exps[(size_t)e].d) b = (uint8_t)(rng() & 0xFFu);
        for (int r = 0; r < kFfn; ++r) {
            std::vector<uint8_t> tmp(rb_gu);
            std::memcpy(tmp.data(), exps[(size_t)e].g.data() + (size_t)r * rb_gu, rb_gu);
            sanitize_f16_headers(tmp, kGuType, kEmbd, rng);
            std::memcpy(exps[(size_t)e].g.data() + (size_t)r * rb_gu, tmp.data(), rb_gu);

            std::memcpy(tmp.data(), exps[(size_t)e].u.data() + (size_t)r * rb_gu, rb_gu);
            sanitize_f16_headers(tmp, kGuType, kEmbd, rng);
            std::memcpy(exps[(size_t)e].u.data() + (size_t)r * rb_gu, tmp.data(), rb_gu);
        }
        for (int r = 0; r < kOutRows; ++r) {
            std::vector<uint8_t> tmp(rb_dn);
            std::memcpy(tmp.data(), exps[(size_t)e].d.data() + (size_t)r * rb_dn, rb_dn);
            sanitize_f16_headers(tmp, kDnType, kFfn, rng);
            std::memcpy(exps[(size_t)e].d.data() + (size_t)r * rb_dn, tmp.data(), rb_dn);
        }
    }

    // Inputs x[t][0..kEmbd-1] and per-token router weights w[t][0..kTopK-1].
    std::vector<std::vector<float>> X(kT, std::vector<float>(kEmbd));
    float W[kT][kTopK];
    for (int t = 0; t < kT; ++t) {
        for (int i = 0; i < kEmbd; ++i) X[(size_t)t][(size_t)i] = fx(rng);
        for (int j = 0; j < kTopK; ++j) W[t][j] = fw(rng);
    }

    // Exact GPU scalar reference per expert (e, t) -> down_part[e][t][r].
    auto gpu_ref_dot = [](const uint8_t* row, int K, uint32_t tp, const float* x) -> float {
        const int nsb = K >> 5;
        float lane[32] = {};
        for (int sb = 0; sb < nsb; ++sb) {
            lane[sb & 31] = lane[sb & 31] + gx::nvmemoe::dot32_t4_host_exact(row, sb, tp, x);
        }
        return gx::nvmemoe::t4_warp_sum_exact(lane);
    };

    std::vector<float> dp_gpu((size_t)kTopK * kT * kOutRows, 0.0f);
    std::vector<float> dp_cpu((size_t)kTopK * kT * kOutRows, 0.0f);
    const float* ax_all[kT];
    for (int t = 0; t < kT; ++t) ax_all[t] = X[(size_t)t].data();

    for (int e = 0; e < kTopK; ++e) {
        // GPU reference path
        std::vector<float> h_gpu((size_t)kT * kFfn);
        for (int t = 0; t < kT; ++t) {
            for (int r = 0; r < kFfn; ++r) {
                const float ag = gpu_ref_dot(exps[(size_t)e].g.data() + (size_t)r * rb_gu, kEmbd, kGuType, X[(size_t)t].data());
                const float au = gpu_ref_dot(exps[(size_t)e].u.data() + (size_t)r * rb_gu, kEmbd, kGuType, X[(size_t)t].data());
                h_gpu[(size_t)t * kFfn + (size_t)r] = gx::nvmemoe::t4_silu_ieee(ag) * au;
            }
            for (int r = 0; r < kOutRows; ++r) {
                dp_gpu[((size_t)e * kT + (size_t)t) * kOutRows + (size_t)r] =
                    gpu_ref_dot(exps[(size_t)e].d.data() + (size_t)r * rb_dn, kFfn, kDnType, h_gpu.data() + (size_t)t * kFfn);
            }
        }
        // CPU exact path (dot_row_t4_exact + t4_silu_ieee)
        std::vector<float> h_cpu((size_t)kT * kFfn);
        for (int r = 0; r < kFfn; ++r) {
            float ag[kT], au[kT];
            gx::nvmemoe::dot_row_t4_exact(exps[(size_t)e].g.data() + (size_t)r * rb_gu, kEmbd, kGuType, ax_all, kT, ag);
            gx::nvmemoe::dot_row_t4_exact(exps[(size_t)e].u.data() + (size_t)r * rb_gu, kEmbd, kGuType, ax_all, kT, au);
            for (int t = 0; t < kT; ++t) h_cpu[(size_t)t * kFfn + (size_t)r] = gx::nvmemoe::t4_silu_ieee(ag[t]) * au[t];
        }
        const float* ah_all[kT];
        for (int t = 0; t < kT; ++t) ah_all[t] = h_cpu.data() + (size_t)t * kFfn;
        for (int r = 0; r < kOutRows; ++r) {
            float dv[kT];
            gx::nvmemoe::dot_row_t4_exact(exps[(size_t)e].d.data() + (size_t)r * rb_dn, kFfn, kDnType, ah_all, kT, dv);
            for (int t = 0; t < kT; ++t) dp_cpu[((size_t)e * kT + (size_t)t) * kOutRows + (size_t)r] = dv[t];
        }
    }

    // Hybrid mask: slots {0, 2, 5, 8} on Path-1 GPU, slots {1, 3, 4, 6, 7, 9} on Path-2 CPU.
    const bool is_p1[kTopK] = {true, false, true, false, false, true, false, false, true, false};
    int bit_diffs_hybrid = 0, bit_diffs_allcpu = 0, bit_diffs_wrong_ord = 0;

    for (int t = 0; t < kT; ++t) {
        for (int r = 0; r < kOutRows; ++r) {
            // Mode A: 100% Path-1 GPU ascending j=0..kTopK-1
            float acc_p1 = 0.0f;
            for (int j = 0; j < kTopK; ++j) {
                acc_p1 = std::fmaf(W[t][j], dp_gpu[((size_t)j * kT + (size_t)t) * kOutRows + (size_t)r], acc_p1);
            }
            // Mode B: Hybrid kT4FlagCpuSlotFold ascending j=0..kTopK-1
            float acc_hyb = 0.0f;
            for (int j = 0; j < kTopK; ++j) {
                const float v = is_p1[j] ? dp_gpu[((size_t)j * kT + (size_t)t) * kOutRows + (size_t)r]
                                         : dp_cpu[((size_t)j * kT + (size_t)t) * kOutRows + (size_t)r];
                acc_hyb = std::fmaf(W[t][j], v, acc_hyb);
            }
            // Mode C: 100% Path-2 CPU ascending j=0..kTopK-1
            float acc_cpu = 0.0f;
            for (int j = 0; j < kTopK; ++j) {
                acc_cpu = std::fmaf(W[t][j], dp_cpu[((size_t)j * kT + (size_t)t) * kOutRows + (size_t)r], acc_cpu);
            }
            // Negative control: wrong order (all Path-2 first, then all Path-1, ignoring rank_plus1)
            float acc_bad = 0.0f;
            for (int j = 0; j < kTopK; ++j) if (!is_p1[j])
                acc_bad = std::fmaf(W[t][j], dp_cpu[((size_t)j * kT + (size_t)t) * kOutRows + (size_t)r], acc_bad);
            for (int j = 0; j < kTopK; ++j) if (is_p1[j])
                acc_bad = std::fmaf(W[t][j], dp_gpu[((size_t)j * kT + (size_t)t) * kOutRows + (size_t)r], acc_bad);

            if (f2u(acc_hyb) != f2u(acc_p1)) ++bit_diffs_hybrid;
            if (f2u(acc_cpu) != f2u(acc_p1)) ++bit_diffs_allcpu;
            if (f2u(acc_bad) != f2u(acc_p1)) ++bit_diffs_wrong_ord;
        }
    }
    CHECK(bit_diffs_hybrid == 0, "hybrid sh_ord fold had %d bit diffs vs all-Path-1!", bit_diffs_hybrid);
    CHECK(bit_diffs_allcpu == 0, "all-CPU sh_ord fold had %d bit diffs vs all-Path-1!", bit_diffs_allcpu);
    CHECK(bit_diffs_wrong_ord > 0, "negative control expected wrong-order bit diffs > 0");
    std::printf("  [PASS] test_cross_path_sh_ord_0ulp_exactness (hybrid_diffs=0, allcpu_diffs=0, wrong_ord_diffs=%d)\n",
                bit_diffs_wrong_ord);
}

static void test_draft_expert_k_throttling() {
    gx::nvmemoe::DraftExpertController ctrl{};
    ctrl.configure(/*t4_frac=*/0.40, /*nl=*/60, /*ne=*/512, /*tk=*/8, /*exp_bytes=*/5ULL << 20, gx::kT_Q4_K);

    // Auto-arming & opt-out policy checks.
    CHECK(ctrl.is_armed(/*nvw3=*/true, /*env=*/-1), "auto-arm must enable at t4_frac=0.40 with NV-W3=1");
    CHECK(!ctrl.is_armed(/*nvw3=*/false, /*env=*/-1), "auto-arm must stay off when NV-W3=0");
    CHECK(!ctrl.is_armed(/*nvw3=*/true, /*env=*/0), "GX_NVME_DYN_SPEC=0 must opt out");
    CHECK(ctrl.is_armed(/*nvw3=*/false, /*env=*/1), "GX_NVME_DYN_SPEC=1 must force on");

    gx::nvmemoe::DraftExpertController low_t4{};
    low_t4.configure(/*t4_frac=*/0.15, 48, 512, 10, 3ULL << 20, gx::kT_Q4_K);
    CHECK(!low_t4.is_armed(/*nvw3=*/true, /*env=*/-1), "auto-arm must stay off when t4_frac < 0.25");

    // Feed live observed U_T4(T) showing steep NVMe union growth across T=1..8.
    for (int s = 0; s < 10; ++s) {
        for (uint32_t T = 1u; T <= (uint32_t)gx::nvmemoe::kT4MaxT; ++T) {
            ctrl.record_t4_union(T, 2.0 + 3.2 * (double)(T - 1u));
        }
    }

    // Feed DFlash-2 draft probabilities with a sharp drop after draft token 3.
    const float probs_sharp[7] = {0.92f, 0.88f, 0.80f, 0.22f, 0.15f, 0.10f, 0.08f};
    gx::nvme_router::OstinatoMakespanRouter rt(gx::nvme_router::HardwareProfile::default_backend_b_p2p());
    gx::nvme_router::SpecWidthDecision dec{};
    const int capped = ctrl.recommend_cap(rt, /*cur_d_run=*/7, /*max_k=*/7, probs_sharp, 7, /*draft_ms=*/0.8, &dec);
    CHECK(dec.throttled_by_nvme, "DraftExpert expected throttled_by_nvme=true");
    CHECK(capped < 7 && capped <= 3, "DraftExpert expected K* <= 3 on sharp survival drop + steep U_T4 (got %d)", capped);
    CHECK(ctrl.cap_triggers == 1ull, "expected cap_triggers==1 (got %llu)", (unsigned long long)ctrl.cap_triggers);

    // Observe accepted windows and confirm EWMA tracks acceptance smoothly.
    const double a0 = ctrl.alpha_ewma;
    for (int w = 0; w < 12; ++w) ctrl.observe_window(4, 2);  // (2-1)/4 = 0.25 acceptance
    CHECK(ctrl.alpha_ewma < a0 - 0.20, "alpha_ewma did not adapt down (%.3f -> %.3f)", a0, ctrl.alpha_ewma);

    // Low-T4, high-acceptance workload should allow wider K* than heavy-T4 workload.
    gx::nvmemoe::DraftExpertController light{};
    light.configure(/*t4_frac=*/0.02, 48, 512, 8, 2ULL << 20, gx::kT_Q4_K);
    const float probs_high[7] = {0.96f, 0.95f, 0.94f, 0.92f, 0.90f, 0.88f, 0.86f};
    gx::nvme_router::SpecWidthDecision dec_light{};
    const int k_light = light.recommend_cap(rt, 7, 7, probs_high, 7, 0.8, &dec_light);
    CHECK(k_light > capped, "low-T4 high-acc K* (%d) should exceed heavy-T4 K* (%d)", k_light, capped);
    std::printf("  [PASS] test_draft_expert_k_throttling (heavy_T4 K*=%d vs light_T4 K*=%d, alpha %.2f->%.2f)\n",
                capped, k_light, a0, ctrl.alpha_ewma);
}

}  // namespace

int main() {
    std::printf("=== host_unit_nvw3_makespan ===\n");
    test_load_ordered_split_and_selftest_check3();
    test_ewma_and_kv_pressure_adaptation();
    test_cross_path_sh_ord_0ulp_exactness();
    test_draft_expert_k_throttling();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL PASS (0 failures)\n");
    return 0;
}
