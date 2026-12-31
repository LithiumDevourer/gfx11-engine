// tests/host_unit_v045_tree_evict.cpp — Offline host unit oracle for gfx11-engine v0.4.5 Stage T3:
//   1. Pure-VRAM tier profiles (35B TP=2, 35B TP=1, QFN IQ3_S TP=2, dense Muse Glimmer 1.5):
//      full B=16 tile packing (0 wasted WMMA lanes), opt-in B=32, dense default B=32 / 32 spines.
//   2. DDR5 cold spill (cpu_moe_layer_mask != 0, t4 == 0): tau_cold >= 0.18 escalation, B <= 12
//      (<= 14 w/ CUDA sidecar), low-prob leaf pruning, 5-sample sliding-median TreeEvictTracker
//      jitter immunity, and strict throughput-monotonicity.
//   3. Tier-4 NVMe spill (t4_layer_mask != 0, light < 30% vs heavy >= 30%): tau_cold >= 0.28,
//      arXiv:2612.32635 Routing the Speculation footprint model E(B) & Zipfian coupon-collector +
//      live U_T4(B) EWMA integration, B <= 10..12 cap, 0% cold-spill regression vs linear chain
//      across deterministic & 100 randomized heavy-T4 trials.
//   4. Forward-compatible v0.5.0 Track S3 bridge (build_ddtree_for_slot & pack_ddtree_slices):
//      n_dec=1 (B=16 & 32 kFullDDTree), n_dec=2 (2x8 kMiniDDTree packing 8+8=16 with non-overlapping
//      batch_offset), n_dec=3/4/8 (kRaggedChain ForeSpark linear par[u]=u-1 & exact anc_mask),
//      bilinear fork re-ranking + DForkTree tail-mass retention, SAM prefix grafting, 0 heap allocs.
//   5. Fail-closed CLI / env contract (DdTreeCliCfg, parse_ddtree_cli_arg, ddtree_cfg_from_env):
//      --ddtree, --no-ddtree, --ddtree-budget 2..32, --ddtree-selftest, invalid budgets (0,1,33,-5),
//      GX_V045_DDTREE=0/1 precedence, all GX_V045_* knobs, and unknown flags untouched.
//
// Compile & run (strictly offline, pure host C++20):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc tests/host_unit_v045_tree_evict.cpp -o /tmp/test_v045_t3 && /tmp/test_v045_t3

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <new>
#include <random>
#include <string>
#include <unordered_map>

#include "mtp/tree_evict_v045.hpp"

// Global operator new hook for verifying 0 heap allocations inside hot tree-building paths.
static std::atomic<bool>     g_count_allocs{false};
static std::atomic<uint64_t> g_alloc_count{0};

__attribute__((noinline)) void* operator new(std::size_t sz) {
    if (g_count_allocs.load(std::memory_order_relaxed)) {
        g_alloc_count.fetch_add(1, std::memory_order_relaxed);
    }
    void* p = std::malloc(sz == 0 ? 1 : sz);
    if (!p) throw std::bad_alloc();
    return p;
}
__attribute__((noinline)) void operator delete(void* p) noexcept { std::free(p); }
__attribute__((noinline)) void operator delete(void* p, std::size_t) noexcept { std::free(p); }

namespace {

using namespace gx::v045;

static int g_checks = 0;
static int g_fails  = 0;

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        ++g_checks;                                                                         \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                      \
        }                                                                                   \
    } while (0)

// Helper: populate synthetic top-16 unary logits and exact full-vocab LSE for `L` rows.
// `top_probs[r][j]` are desired probabilities summing to <= 1.0 (remaining mass = tail rho_r).
static void fill_slot_logits_from_probs(SlotTreeCtx& ctx, int L,
                                        const double top_probs[][kMaxTopK],
                                        int n_cand, int32_t tok_base = 1000) {
    ctx.max_depth      = L;
    ctx.n_cand_per_row = n_cand;
    for (int r = 0; r < L; ++r) {
        ctx.lse_rows[r] = 0.0f;  // with lse == 0, unary logit == log(p)
        for (int j = 0; j < kMaxTopK; ++j) {
            if (j < n_cand && top_probs[r][j] > 0.0) {
                ctx.cand_top16[r * kMaxTopK + j]  = tok_base + r * 100 + j;
                ctx.unary_top16[r * kMaxTopK + j] = static_cast<float>(std::log(top_probs[r][j]));
            } else {
                ctx.cand_top16[r * kMaxTopK + j]  = -1;
                ctx.unary_top16[r * kMaxTopK + j] = -1e9f;
            }
        }
    }
}

// Helper: populate a typical skewed distribution (strong spine + weak outer leaves).
static void make_skewed_spine_ctx(SlotTreeCtx& ctx, int L, double spine_p,
                                  double fork1_p, double tail_p) {
    double probs[kMaxTreeDepth][kMaxTopK] = {};
    for (int r = 0; r < L; ++r) {
        probs[r][0] = spine_p;
        probs[r][1] = fork1_p;
        for (int j = 2; j < 8; ++j) {
            probs[r][j] = tail_p * std::pow(0.85, static_cast<double>(j - 2));
        }
    }
    fill_slot_logits_from_probs(ctx, L, probs, 8);
}

// Helper: compute optimal linear chain TPS under `gov` for a given SlotTreeCtx (for regression proof).
static double best_linear_chain_tps(const SlotTreeCtx& base_ctx, const ColdTierGovernor& gov,
                                    int max_B_chain) {
    // Baseline B=1 (non-spec)
    DynTreeMeta m1{};
    m1.B = 1;
    m1.pos0 = base_ctx.pos_anchor;
    m1.tok[0] = base_ctx.anchor_tok;
    DynTreeMeta c1{};
    canonicalize_dyntree_meta_v045(m1, true, c1);
    double best = gov.evaluate_tree_expected_tps(c1);

    // Evaluate every unpruned linear chain length B in [2..max_B_chain]
    SlotTreeCtx lin = base_ctx;
    lin.n_active_decode_slots = 4;  // forces pure 1-spine kRaggedChain
    for (int b = 2; b <= max_B_chain && b <= base_ctx.max_depth + 1; ++b) {
        DynTreeMetaSlice sl{};
        build_ddtree_for_slot(lin, b, sl, nullptr);  // unpruned linear chain of exact length b
        const double tps = gov.evaluate_tree_expected_tps(sl.meta);
        if (tps > best) best = tps;
    }
    return best;
}

// ============================================================================
// Test 1: Pure-VRAM Profiles (35B TP=2, 35B TP=1, QFN IQ3_S TP=2, Dense Muse Glimmer)
// ============================================================================
static void test_pure_vram_profiles() {
    // 1A. Qwen4-35B-A3B TP=2 (40L, 30 GDN, MoE, pure VRAM, max_batch_vram_t=32)
    const TreeTierProfile tp_35b_tp2 = classify_tier_profile(
        /*cpu_mask=*/0ull, /*t4_mask=*/0ull, /*n_layers=*/40, /*is_moe=*/true,
        /*gdn_layers=*/30, /*has_cuda_sidecar=*/false, /*max_batch_vram_t=*/32);
    CHECK(tp_35b_tp2.kind == TreeTierKind::kPureVramMoe, "35B TP=2 must be kPureVramMoe");
    CHECK(tp_35b_tp2.default_budget == 16, "35B TP=2 default B must be 16 (got %d)", tp_35b_tp2.default_budget);
    CHECK(tp_35b_tp2.max_budget == 32, "35B TP=2 opt-in max B must be 32 (got %d)", tp_35b_tp2.max_budget);
    CHECK(tp_35b_tp2.max_spines == 2, "35B TP=2 GDN max_spines must be 2");
    CHECK(tp_35b_tp2.tau_base == 0.0f, "35B TP=2 tau_base must be 0.0f");

    ColdTierGovernor gov_35b{};
    gov_35b.configure(tp_35b_tp2);
    CHECK(gov_35b.tau_cold(1) == 0.0f && gov_35b.tau_cold(16) == 0.0f,
          "Pure-VRAM tau_cold must stay 0.0f across all B");

    // Even with very low outer-leaf probabilities, pure-VRAM MUST pack full B=16 tile (0 wasted lanes!).
    SlotTreeCtx ctx{};
    ctx.slot_id = 0;
    ctx.n_active_decode_slots = 1;
    ctx.anchor_tok = 42;
    ctx.pos_anchor = 127;
    ctx.tier = tp_35b_tp2;
    make_skewed_spine_ctx(ctx, /*L=*/7, /*spine_p=*/0.65, /*fork1_p=*/0.05, /*tail_p=*/0.01);

    DynTreeMetaSlice sl16{};
    build_ddtree_for_slot(ctx, 16, sl16, &gov_35b);
    std::string verr;
    CHECK(sl16.mode == SlotSpecMode::kFullDDTree, "35B TP=2 mode must be kFullDDTree");
    CHECK(sl16.B_out == 16 && sl16.meta.B == 16, "35B TP=2 must pack full B=16 (got %d)", sl16.B_out);
    CHECK(validate_dyntree_meta_v045(sl16.meta, true, &verr), "35B B=16 invalid: %s", verr.c_str());

    // Opt-in B=32 via tree_budget_override AND via ColdTierGovernor budget_override=32
    ColdTierGovernor gov_35b_32{};
    gov_35b_32.configure(tp_35b_tp2, /*budget_override=*/32);
    CHECK(gov_35b_32.max_budget == 32, "35B TP=2 opt-in gov max_budget must be 32");
    ctx.max_depth = 15;
    make_skewed_spine_ctx(ctx, /*L=*/15, /*spine_p=*/0.65, /*fork1_p=*/0.12, /*tail_p=*/0.02);
    DynTreeMetaSlice sl32{};
    build_ddtree_for_slot(ctx, 32, sl32, &gov_35b_32);
    CHECK(sl32.B_out == 32 && sl32.meta.B == 32, "35B TP=2 opt-in must pack full B=32 (got %d)", sl32.B_out);
    CHECK(sl32.meta.n_spines <= 2, "35B TP=2 B=32 must stay <= 2 GDN spines (got %d)", sl32.meta.n_spines);
    CHECK(validate_dyntree_meta_v045(sl32.meta, true, &verr), "35B B=32 invalid: %s", verr.c_str());

    // 1B. Qwen4-35B-A3B TP=1 (max_batch_vram_t=16)
    const TreeTierProfile tp_35b_tp1 = classify_tier_profile(0ull, 0ull, 40, true, 30, false, 16);
    CHECK(tp_35b_tp1.kind == TreeTierKind::kPureVramMoe && tp_35b_tp1.default_budget == 16 &&
          tp_35b_tp1.max_budget == 16, "35B TP=1 must cap at B=16");
    ColdTierGovernor gov_tp1{};
    gov_tp1.configure(tp_35b_tp1, 32);  // clamped to 16
    CHECK(gov_tp1.max_budget == 16, "35B TP=1 opt-in 32 must clamp safely to 16");
    ctx.tier = tp_35b_tp1;
    DynTreeMetaSlice sl_tp1{};
    build_ddtree_for_slot(ctx, 32, sl_tp1, &gov_tp1);
    CHECK(sl_tp1.B_out == 16, "35B TP=1 must pack full B=16 (got %d)", sl_tp1.B_out);

    // 1C. QFN 125B IQ3_S TP=2 (48L, 36 GDN, pure VRAM, kMaxT=16, and VRAM-starved fallback 8)
    const TreeTierProfile tp_qfn_iq3s = classify_tier_profile(0ull, 0ull, 48, true, 36, false, 16);
    CHECK(tp_qfn_iq3s.kind == TreeTierKind::kPureVramMoe && tp_qfn_iq3s.default_budget == 16 &&
          tp_qfn_iq3s.max_spines == 2, "QFN IQ3_S TP=2 must be kPureVramMoe B=16 spines=2");
    ColdTierGovernor gov_qfn{};
    gov_qfn.configure(tp_qfn_iq3s);
    ctx.tier = tp_qfn_iq3s;
    DynTreeMetaSlice sl_qfn{};
    build_ddtree_for_slot(ctx, 16, sl_qfn, &gov_qfn);
    CHECK(sl_qfn.B_out == 16 && validate_dyntree_meta_v045(sl_qfn.meta, true, &verr),
          "QFN IQ3_S must pack full B=16 cleanly: %s", verr.c_str());

    const TreeTierProfile tp_qfn_lowvram = classify_tier_profile(0ull, 0ull, 48, true, 36, false, 8);
    CHECK(tp_qfn_lowvram.default_budget == 8 && tp_qfn_lowvram.max_budget == 8,
          "VRAM-starved QFN must fall back cleanly to B=8");

    // 1D. Dense Muse Glimmer 1.5 30B (!is_moe, gdn_layers=0, max_batch_vram_t=32)
    const TreeTierProfile tp_dense = classify_tier_profile(0ull, 0ull, 60, false, 0, false, 32);
    CHECK(tp_dense.kind == TreeTierKind::kPureVramDense, "Muse Glimmer must be kPureVramDense");
    CHECK(tp_dense.default_budget == 32 && tp_dense.max_budget == 32,
          "Dense Muse Glimmer must default B=32 (got %d/%d)", tp_dense.default_budget, tp_dense.max_budget);
    CHECK(tp_dense.max_spines == 32, "Dense non-GDN must allow max_spines=32 (got %d)", tp_dense.max_spines);
    CHECK(tp_dense.tau_base == 0.0f, "Dense pure-VRAM tau_base must be 0.0f");

    ColdTierGovernor gov_dense{};
    gov_dense.configure(tp_dense);
    SlotTreeCtx dense_ctx{};
    dense_ctx.slot_id = 0;
    dense_ctx.n_active_decode_slots = 1;
    dense_ctx.anchor_tok = 77;
    dense_ctx.pos_anchor = 256;
    dense_ctx.tier = tp_dense;
    // Multi-way high-entropy forks so unrestricted dense tree uses >2 spines!
    double dense_p[kMaxTreeDepth][kMaxTopK] = {};
    for (int r = 0; r < 15; ++r) {
        dense_p[r][0] = 0.30;
        dense_p[r][1] = 0.25;
        dense_p[r][2] = 0.20;
        dense_p[r][3] = 0.15;
    }
    fill_slot_logits_from_probs(dense_ctx, 15, dense_p, 4);
    DynTreeMetaSlice sl_dense{};
    build_ddtree_for_slot(dense_ctx, 32, sl_dense, &gov_dense);
    CHECK(sl_dense.B_out == 32, "Dense Muse Glimmer must pack full B=32 (got %d)", sl_dense.B_out);
    CHECK(sl_dense.meta.n_spines > 2, "Dense non-GDN tree expected >2 spines (got %d)", sl_dense.meta.n_spines);
    CHECK(validate_dyntree_meta_v045(sl_dense.meta, /*check_2spine_gdn=*/false, &verr),
          "Dense B=32 topological validation failed: %s", verr.c_str());

    std::printf("  [PASS] test_pure_vram_profiles (35B TP2 B=16/32, 35B TP1 B=16, QFN IQ3_S B=16, Dense B=32 spines=%d)\n",
                sl_dense.meta.n_spines);
}

// ============================================================================
// Test 2: DDR5 Cold Spill + 5-Sample Median TreeEvictTracker + Throughput Monotonicity
// ============================================================================
static void test_ddr5_cold_spill_and_evict_tracker() {
    // Half of 48 layers spilled to DDR5 (24/48 -> f_cpu = 0.50), zero Tier-4 NVMe
    const uint64_t cpu_mask_half = (1ull << 24) - 1ull;
    const uint64_t cpu_mask_full = (1ull << 48) - 1ull;

    const TreeTierProfile tp_half = classify_tier_profile(cpu_mask_half, 0ull, 48, true, 36, false, 16);
    const TreeTierProfile tp_full = classify_tier_profile(cpu_mask_full, 0ull, 48, true, 36, false, 16);
    const TreeTierProfile tp_cuda = classify_tier_profile(cpu_mask_full, 0ull, 48, true, 36, /*has_cuda_sidecar=*/true, 16);

    CHECK(tp_half.kind == TreeTierKind::kDdr5ColdSpill, "DDR5 mask must classify kDdr5ColdSpill");
    CHECK(std::fabs(tp_half.f_cpu - 0.50f) < 1e-5f, "f_cpu expected 0.50 (got %.3f)", tp_half.f_cpu);
    CHECK(std::fabs(tp_half.tau_base - 0.18f) < 1e-6f, "DDR5 tau_base expected 0.18 (got %.3f)", tp_half.tau_base);
    CHECK(tp_half.default_budget <= 12 && tp_half.max_budget <= 12,
          "DDR5 without sidecar must cap B <= 12 (got %d)", tp_half.max_budget);
    CHECK(tp_cuda.default_budget <= 14 && tp_cuda.max_budget == 14,
          "DDR5 with CUDA sidecar expected B <= 14 (got %d)", tp_cuda.max_budget);

    ColdTierGovernor gov_half{}, gov_full{}, gov_cuda{};
    gov_half.configure(tp_half);
    gov_full.configure(tp_full);
    gov_cuda.configure(tp_cuda);

    // Check tau_cold >= 0.18, monotonic in B_cur and f_cpu, gentler with sidecar
    for (int b = 1; b <= 12; ++b) {
        CHECK(gov_half.tau_cold(b) >= 0.18f - 1e-6f, "DDR5 tau_cold(%d) < 0.18", b);
        CHECK(gov_full.tau_cold(b) >= gov_half.tau_cold(b) - 1e-6f,
              "higher f_cpu must not reduce tau_cold");
        if (b > 1) {
            CHECK(gov_half.tau_cold(b) >= gov_half.tau_cold(b - 1) - 1e-6f,
                  "tau_cold must be non-decreasing in B_cur");
        }
    }
    CHECK(gov_full.tau_cold(10) > gov_full.tau_cold(4), "tau_cold must escalate with B_cur");
    CHECK(gov_cuda.tau_cold(10) < gov_full.tau_cold(10), "CUDA sidecar should ease DDR5 tau escalation");

    // 5-sample sliding median TreeEvictTracker jitter-immunity check:
    // Inject 2 huge latency spikes (190 ms, 240 ms) alongside 3 normal samples -> median rejects spikes!
    gov_full.tracker.observe_draft(1.20);
    gov_full.tracker.observe_draft(1.25);
    gov_full.tracker.observe_draft(9.99);  // outlier spike
    gov_full.tracker.observe_draft(1.22);
    gov_full.tracker.observe_draft(1.21);
    CHECK(std::fabs(gov_full.tracker.draft_ms - 1.22) < 1e-6,
          "med5 draft_ms did not reject spike (got %.3f)", gov_full.tracker.draft_ms);

    gov_full.tracker.observe_commit(0.40);
    gov_full.tracker.observe_commit(0.42);
    gov_full.tracker.observe_commit(4.50);  // outlier spike
    gov_full.tracker.observe_commit(0.41);
    gov_full.tracker.observe_commit(0.39);
    CHECK(std::fabs(gov_full.tracker.commit_ms - 0.41) < 1e-6,
          "med5 commit_ms did not reject spike (got %.3f)", gov_full.tracker.commit_ms);

    // Feed rising verify_ms[1..12] with injected jitter spikes on every B
    for (int b = 1; b <= 12; ++b) {
        const double base_ms = 14.0 + 3.2 * static_cast<double>(b - 1);
        gov_full.tracker.observe_verify(b, base_ms - 0.2);
        gov_full.tracker.observe_verify(b, base_ms + 180.0);  // huge OS pause spike!
        gov_full.tracker.observe_verify(b, base_ms);
        gov_full.tracker.observe_verify(b, base_ms + 0.1);
        gov_full.tracker.observe_verify(b, base_ms + 95.0);   // second spike!
        CHECK(std::fabs(gov_full.tracker.verify_ms[b] - (base_ms + 0.1)) < 0.25,
              "med5 verify_ms[%d] failed jitter immunity (got %.2f vs %.2f)",
              b, gov_full.tracker.verify_ms[b], base_ms);
        gov_full.tracker.observe_unique_cold(b, 2.5 + 1.4 * static_cast<double>(b - 1));
    }

    // Build tree on DDR5 spill with 5 strong spine nodes + weak outer leaves (p <= 0.12)
    SlotTreeCtx ctx{};
    ctx.slot_id = 0;
    ctx.n_active_decode_slots = 1;
    ctx.anchor_tok = 100;
    ctx.pos_anchor = 512;
    ctx.tier = tp_full;
    double p_ddr5[kMaxTreeDepth][kMaxTopK] = {};
    const double spine_step[7] = {0.94, 0.92, 0.90, 0.88, 0.85, 0.25, 0.20};
    for (int r = 0; r < 7; ++r) {
        p_ddr5[r][0] = spine_step[r];
        p_ddr5[r][1] = 0.04;  // below tau_cold 0.18 -> MUST be pruned!
        p_ddr5[r][2] = 0.015;
    }
    fill_slot_logits_from_probs(ctx, 7, p_ddr5, 3);

    DynTreeMetaSlice sl{};
    build_ddtree_for_slot(ctx, 16, sl, &gov_full);
    std::string verr;
    CHECK(sl.B_out <= 12 && sl.B_out < 10, "DDR5 must prune weak outer leaves (got B=%d)", sl.B_out);
    CHECK(validate_dyntree_meta_v045(sl.meta, true, &verr), "DDR5 tree invalid: %s", verr.c_str());

    // Verify every admitted draft node strictly cleared tau_cold >= 0.18 AND throughput monotonicity!
    for (int u = 1; u < sl.meta.B; ++u) {
        const double pu = std::exp(static_cast<double>(sl.meta.score[u]));
        CHECK(pu >= 0.18 - 1e-6, "DDR5 admitted node u=%d with p=%.4f < 0.18!", u, pu);
    }

    // Explicit step-by-step throughput monotonicity check on ColdAdmitSession
    ColdAdmitSession sess{};
    sess.reset(&gov_full, gov_full.max_budget);
    double prev_tps = 1.0 / gov_full.predict_window_ms(1, 0);
    const double cand_probs[6] = {0.94, 0.86, 0.77, 0.68, 0.22, 0.12};
    int cur_b = 1;
    for (int k = 0; k < 6; ++k) {
        const float sig = static_cast<float>(std::log(cand_probs[k]));
        const bool ok = gov_full.try_admit_node(sig, cur_b, k + 1, sess);
        if (ok) {
            ++cur_b;
            const double new_tps = sess.e_acc_cur / gov_full.predict_window_ms(cur_b, sess.max_depth);
            CHECK(new_tps > prev_tps,
                  "throughput monotonicity violated at k=%d (%.5f <= %.5f)", k, new_tps, prev_tps);
            prev_tps = new_tps;
        }
    }
    CHECK(sess.admitted >= 2 && sess.pruned >= 1,
          "DDR5 governor expected both admitted (%d) and pruned (%d) nodes", sess.admitted, sess.pruned);

    std::printf("  [PASS] test_ddr5_cold_spill_and_evict_tracker (B_pruned=%d <= 12, med5 spike-immune, monotone TPS)\n",
                sl.B_out);
}

// ============================================================================
// Test 3: Tier-4 NVMe Spill + arXiv:2612.32635 Footprint Cost E(B) + 0% Regression Proof
// ============================================================================
static void test_nvme_t4_spill_and_footprint_model() {
    const uint64_t t4_light_mask = (1ull << 8)  - 1ull;  // 8/48 = 16.7% < 30%
    const uint64_t t4_heavy_mask = (1ull << 24) - 1ull;  // 24/48 = 50.0% >= 30%
    const uint64_t cpu_all_mask  = (1ull << 48) - 1ull;

    const TreeTierProfile tp_light = classify_tier_profile(cpu_all_mask, t4_light_mask, 48, true, 36, false, 16);
    const TreeTierProfile tp_heavy = classify_tier_profile(cpu_all_mask, t4_heavy_mask, 48, true, 36, false, 16);

    CHECK(tp_light.kind == TreeTierKind::kNvmeT4Spill && !tp_light.heavy_t4_spill,
          "Light T4 must classify kNvmeT4Spill heavy=false");
    CHECK(tp_heavy.kind == TreeTierKind::kNvmeT4Spill && tp_heavy.heavy_t4_spill,
          "Heavy T4 (>=30%%) must classify kNvmeT4Spill heavy=true");
    CHECK(tp_light.default_budget == 12 && tp_light.max_budget == 12,
          "Light T4 must cap B <= 12 (got %d)", tp_light.max_budget);
    CHECK(tp_heavy.default_budget == 10 && tp_heavy.max_budget == 10,
          "Heavy T4 must cap B <= 10 (got %d)", tp_heavy.max_budget);
    CHECK(std::fabs(tp_heavy.tau_base - 0.28f) < 1e-6f, "NVMe tau_base expected 0.28");

    ColdTierGovernor gov_light{}, gov_heavy{};
    gov_light.configure(tp_light);
    gov_heavy.configure(tp_heavy);

    for (int b = 1; b <= 12; ++b) {
        CHECK(gov_light.tau_cold(b) >= 0.28f - 1e-6f, "Light T4 tau_cold(%d) < 0.28", b);
        CHECK(gov_heavy.tau_cold(b) >= gov_light.tau_cold(b) - 1e-6f,
              "Heavy T4 tau_cold must be >= Light T4");
    }

    // Verify exact Zipfian coupon-collector formula E[E(B)] = sum_e (1 - (1 - p_e)^B) (arXiv:2612.32635 Eq. 6)
    {
        const int E = gov_heavy.cost.n_experts;
        const int tk = gov_heavy.cost.top_k;
        const double sk = gov_heavy.cost.zipf_skew;
        double sum_w = 0.0;
        for (int e = 0; e < E; ++e) sum_w += 1.0 / std::pow(static_cast<double>(e + 1), sk);
        double ref_tot_8 = 0.0;
        for (int e = 0; e < E; ++e) {
            const double pe = std::min(0.999, static_cast<double>(tk) * (1.0 / std::pow(static_cast<double>(e + 1), sk)) / sum_w);
            ref_tot_8 += 1.0 - std::pow(1.0 - pe, 8.0);
        }
        CHECK(std::fabs(gov_heavy.zipf_u_tot[8] - ref_tot_8) < 1e-9,
              "Zipf coupon-collector E[U(8)] mismatch (%.9f vs %.9f)", gov_heavy.zipf_u_tot[8], ref_tot_8);
        // Monotonicity & concavity of E(B): E(B+1) - E(B) > 0 and non-increasing in B
        for (int b = 1; b < 16; ++b) {
            const double d1 = gov_heavy.zipf_u_cold[b + 1] - gov_heavy.zipf_u_cold[b];
            const double d2 = gov_heavy.zipf_u_cold[b + 2] - gov_heavy.zipf_u_cold[b + 1];
            CHECK(d1 > 0.0 && d2 <= d1 + 1e-12,
                  "Zipf E_cold(B) must be strictly increasing & concave at b=%d", b);
        }
        // Verify exact linear cost equation T_step(B, D) = C0 + Cd*D + Cw*W + Ce*E(B)
        const double e6 = gov_heavy.expected_footprint_E(6);
        const double exp_ms = gov_heavy.cost.C0_ms + gov_heavy.cost.Cd_ms * 4.0 +
                              gov_heavy.cost.Cw_ms * 6.0 + gov_heavy.cost.Ce_ms * e6;
        CHECK(std::fabs(gov_heavy.model_verify_ms(6, 4) - exp_ms) < 1e-12,
              "T_step(6,4) did not match C0+Cd*D+Cw*W+Ce*E(B)");
    }

    // Sync live observed U_T4(1..8) EWMA (physically submodular NVMe tail union growth
    // matching DraftExpertController: U_T4(1) = 2.0, diminishing marginal union <= 1.15/tok).
    double live_u4[17] = {};
    uint64_t live_cnt[17] = {};
    for (int t = 1; t <= 8; ++t) {
        live_u4[t]  = (t == 1) ? 2.0 : (2.0 + 1.15 * std::pow(static_cast<double>(t - 1), 0.88));
        live_cnt[t] = 10ull;
    }
    gov_heavy.sync_live_u_t4(live_u4, live_cnt, 8);
    CHECK(std::fabs(gov_heavy.expected_footprint_E(5) - live_u4[5]) < 1e-9,
          "Live U_T4(5) EWMA override did not take effect");
    CHECK(gov_heavy.expected_footprint_E(10) > live_u4[8],
          "Anchored Zipf extrapolation for U_T4(10) must exceed U_T4(8)");

    // 3A. Skewed spine + weak outer leaves: unpruned B=16 MUST regress vs linear chain,
    //     while ColdTierGovernor prunes all weak outer leaves -> 0% regression!
    {
        SlotTreeCtx ctx{};
        ctx.slot_id = 0;
        ctx.n_active_decode_slots = 1;
        ctx.anchor_tok = 500;
        ctx.pos_anchor = 1024;
        ctx.tier = tp_heavy;
        double probs[kMaxTreeDepth][kMaxTopK] = {};
        const double sp[7] = {0.95, 0.92, 0.88, 0.82, 0.30, 0.20, 0.15};
        for (int r = 0; r < 7; ++r) {
            probs[r][0] = sp[r];
            for (int j = 1; j < 8; ++j) {
                probs[r][j] = 0.04 * std::pow(0.8, static_cast<double>(j - 1));
            }
        }
        fill_slot_logits_from_probs(ctx, 7, probs, 8);

        // Unpruned pure-VRAM B=16 tree evaluated under heavy-T4 cost model -> regresses badly!
        SlotTreeCtx unpruned_ctx = ctx;
        unpruned_ctx.tier = classify_tier_profile(0ull, 0ull, 48, true, 36, false, 16);
        DynTreeMetaSlice sl_unpruned{};
        build_ddtree_for_slot(unpruned_ctx, 16, sl_unpruned, nullptr);

        // Pruned heavy-T4 tree
        DynTreeMetaSlice sl_pruned{};
        build_ddtree_for_slot(ctx, 16, sl_pruned, &gov_heavy);

        const double tps_unpruned = gov_heavy.evaluate_tree_expected_tps(sl_unpruned.meta);
        const double tps_pruned   = gov_heavy.evaluate_tree_expected_tps(sl_pruned.meta);
        const double tps_linear   = best_linear_chain_tps(ctx, gov_heavy, 10);

        CHECK(sl_unpruned.B_out == 16, "unpruned control expected B=16");
        CHECK(sl_pruned.B_out <= 10 && sl_pruned.B_out < sl_unpruned.B_out,
              "heavy T4 must cap & prune weak outer leaves (got B=%d)", sl_pruned.B_out);
        CHECK(tps_unpruned < tps_linear, "control check: naive B=16 should regress under heavy T4 (%.2f vs %.2f)",
              tps_unpruned, tps_linear);
        CHECK(tps_pruned >= tps_linear - 1e-6,
              "heavy T4 pruned tree regressed vs linear chain (%.3f < %.3f)!", tps_pruned, tps_linear);
        CHECK(tps_pruned > tps_unpruned * 1.40,
              "heavy T4 pruning should beat naive B=16 decisively (%.2f vs %.2f)", tps_pruned, tps_unpruned);
        for (int u = 1; u < sl_pruned.meta.B; ++u) {
            CHECK(std::exp(static_cast<double>(sl_pruned.meta.score[u])) >= 0.28 - 1e-6,
                  "heavy T4 admitted node below tau_nvme 0.28");
        }
    }

    // 3B. Genuine high-confidence depth-1 fork (0.48 / 0.46) beats linear chain even on heavy NVMe!
    {
        SlotTreeCtx ctx{};
        ctx.slot_id = 0;
        ctx.n_active_decode_slots = 1;
        ctx.anchor_tok = 600;
        ctx.pos_anchor = 2048;
        ctx.tier = tp_heavy;
        double probs[kMaxTreeDepth][kMaxTopK] = {};
        probs[0][0] = 0.48;
        probs[0][1] = 0.46;  // strong second branch (> 0.28 & throughput-positive!)
        probs[0][2] = 0.03;
        for (int r = 1; r < 7; ++r) {
            probs[r][0] = 0.85;
            probs[r][1] = 0.05;
        }
        fill_slot_logits_from_probs(ctx, 7, probs, 3);

        DynTreeMetaSlice sl_fork{};
        build_ddtree_for_slot(ctx, 16, sl_fork, &gov_heavy);
        const double tps_fork   = gov_heavy.evaluate_tree_expected_tps(sl_fork.meta);
        const double tps_linear = best_linear_chain_tps(ctx, gov_heavy, 10);
        // Verify fork branch was actually admitted alongside spine!
        int depth1_children = 0;
        for (int u = 1; u < sl_fork.meta.B; ++u) {
            if (sl_fork.meta.par[u] == 0) ++depth1_children;
        }
        CHECK(depth1_children >= 2, "high-confidence 0.48/0.46 fork should be admitted (got %d d1 children)",
              depth1_children);
        CHECK(tps_fork > tps_linear,
              "high-confidence fork on heavy T4 should beat linear chain (%.3f vs %.3f)",
              tps_fork, tps_linear);
    }

    // 3C. 100 randomized heavy-T4 stress trials: prove 0/100 cold-spill regressions & 100/100 valid trees!
    {
        std::mt19937 rng(0x45045033u);
        std::uniform_real_distribution<double> u01(0.0, 1.0);
        int regressions = 0;
        int valid_trees = 0;
        for (int trial = 0; trial < 100; ++trial) {
            SlotTreeCtx ctx{};
            ctx.slot_id = 0;
            ctx.n_active_decode_slots = 1;
            ctx.anchor_tok = 10 + trial;
            ctx.pos_anchor = trial * 17;
            ctx.tier = tp_heavy;

            double probs[kMaxTreeDepth][kMaxTopK] = {};
            for (int r = 0; r < 7; ++r) {
                double rem = 0.96;
                const double p0 = std::clamp(0.20 + 0.72 * u01(rng), 0.10, rem);
                probs[r][0] = p0;
                rem -= p0;
                const double p1 = std::min(rem * (0.1 + 0.7 * u01(rng)), p0);
                probs[r][1] = p1;
                rem -= p1;
                for (int j = 2; j < 6; ++j) {
                    const double pj = std::min(rem * 0.35, p1);
                    probs[r][j] = pj;
                    rem -= pj;
                }
            }
            fill_slot_logits_from_probs(ctx, 7, probs, 6);

            DynTreeMetaSlice sl{};
            build_ddtree_for_slot(ctx, 16, sl, &gov_heavy);
            std::string verr;
            if (validate_dyntree_meta_v045(sl.meta, true, &verr)) ++valid_trees;
            CHECK(sl.B_out <= 10, "trial %d exceeded heavy T4 cap B<=10 (got %d)", trial, sl.B_out);

            // Compare against linear chain built under the SAME tau_nvme floor AND B=1 baseline!
            const double tps_tree = gov_heavy.evaluate_tree_expected_tps(sl.meta);
            SlotTreeCtx lin = ctx;
            lin.n_active_decode_slots = 4;
            DynTreeMetaSlice sl_lin{};
            build_ddtree_for_slot(lin, 10, sl_lin, &gov_heavy);
            const double tps_lin = gov_heavy.evaluate_tree_expected_tps(sl_lin.meta);

            DynTreeMeta m1{};
            m1.B = 1; m1.pos0 = ctx.pos_anchor; m1.tok[0] = ctx.anchor_tok;
            DynTreeMeta c1{};
            canonicalize_dyntree_meta_v045(m1, true, c1);
            const double tps_b1 = gov_heavy.evaluate_tree_expected_tps(c1);

            if (tps_tree + 1e-6 < std::max(tps_lin, tps_b1)) {
                ++regressions;
            }
        }
        CHECK(valid_trees == 100, "randomized heavy-T4 valid trees %d/100", valid_trees);
        CHECK(regressions == 0, "randomized heavy-T4 had %d/100 regressions!", regressions);
    }

    std::printf("  [PASS] test_nvme_t4_spill_and_footprint_model (light<=12, heavy<=10, Zipf exact, 0/100 regressions)\n");
}

// ============================================================================
// Test 4: v0.5.0 Track S3 Bridge (build_ddtree_for_slot & pack_ddtree_slices)
// ============================================================================
static void mock_bilinear_boost_rank1(int depth_1based, int32_t parent_tok,
                                      const int32_t* cand_toks, int n_cand,
                                      float* out_delta, void* user_ctx) {
    (void)parent_tok;
    const int32_t target_tok = *static_cast<const int32_t*>(user_ctx);
    for (int j = 0; j < n_cand; ++j) {
        if (depth_1based == 2 && cand_toks[j] == target_tok) {
            out_delta[j] = 4.0f;  // strongly favor specific parent->child transition
        } else {
            out_delta[j] = 0.0f;
        }
    }
}

static void test_v050_track_s3_bridge() {
    const TreeTierProfile tp_35b = classify_tier_profile(0ull, 0ull, 40, true, 30, false, 32);
    ColdTierGovernor gov16{}, gov32{};
    gov16.configure(tp_35b, 16);
    gov32.configure(tp_35b, 32);

    // 4A. n_dec = 1 (B=16 & B=32 kFullDDTree) across all pos0 % 4 in {0..3}
    for (int mod4 = 0; mod4 < 4; ++mod4) {
        SlotTreeCtx ctx{};
        ctx.slot_id = 0;
        ctx.n_active_decode_slots = 1;
        ctx.anchor_tok = 50 + mod4;
        ctx.pos_anchor = 100 + mod4;
        ctx.tier = tp_35b;
        make_skewed_spine_ctx(ctx, 15, 0.52, 0.28, 0.04);

        DynTreeMetaSlice s16{}, s32{};
        build_ddtree_for_slot(ctx, 16, s16, &gov16);
        build_ddtree_for_slot(ctx, 32, s32, &gov32);
        std::string verr;
        CHECK(s16.mode == SlotSpecMode::kFullDDTree && s16.B_out == 16 &&
              validate_dyntree_meta_v045(s16.meta, true, &verr),
              "n_dec=1 B=16 mod4=%d failed: %s", mod4, verr.c_str());
        CHECK(s32.mode == SlotSpecMode::kFullDDTree && s32.B_out == 32 &&
              validate_dyntree_meta_v045(s32.meta, true, &verr),
              "n_dec=1 B=32 mod4=%d failed: %s", mod4, verr.c_str());
    }

    // 4B. n_dec = 2 (2 x 8 kMiniDDTree, non-overlapping batch_offset packing 8 + 8 = 16!)
    {
        SlotTreeCtx slots[2]{};
        for (int s = 0; s < 2; ++s) {
            slots[s].slot_id = s + 10;
            slots[s].n_active_decode_slots = 2;
            slots[s].anchor_tok = 200 + s;
            slots[s].pos_anchor = 300 + s * 3;
            slots[s].tier = tp_35b;
            make_skewed_spine_ctx(slots[s], 7, 0.55, 0.25, 0.04);
        }
        const int budgets[2] = {16, 16};  // kMiniDDTree must cap each slot to 8 -> 8 + 8 = 16!
        DynTreeMetaSlice out[2]{};

        // Also assert ZERO heap allocations during pack_ddtree_slices / build_ddtree_for_slot!
        g_alloc_count.store(0, std::memory_order_relaxed);
        g_count_allocs.store(true, std::memory_order_relaxed);
        const int tot = pack_ddtree_slices(slots, budgets, 2, 16, out, &gov16);
        g_count_allocs.store(false, std::memory_order_relaxed);
        const uint64_t allocs = g_alloc_count.load(std::memory_order_relaxed);

        CHECK(allocs == 0ull, "pack_ddtree_slices performed %llu heap allocs (expected 0!)",
              static_cast<unsigned long long>(allocs));
        CHECK(tot == 16, "2x8 mini-tree pack expected total 16 (got %d)", tot);
        CHECK(out[0].mode == SlotSpecMode::kMiniDDTree && out[1].mode == SlotSpecMode::kMiniDDTree,
              "n_dec=2 must select kMiniDDTree");
        CHECK(out[0].slot_id == 10 && out[0].batch_offset == 0 && out[0].B_out == 8,
              "slot 0 expected off=0 B=8 (got off=%d B=%d)", out[0].batch_offset, out[0].B_out);
        CHECK(out[1].slot_id == 11 && out[1].batch_offset == 8 && out[1].B_out == 8,
              "slot 1 expected off=8 B=8 (got off=%d B=%d)", out[1].batch_offset, out[1].B_out);
        std::string verr;
        for (int s = 0; s < 2; ++s) {
            CHECK(out[s].meta.n_spines <= 2, "mini-tree %d n_spines=%d > 2", s, out[s].meta.n_spines);
            CHECK(validate_dyntree_meta_v045(out[s].meta, true, &verr),
                  "mini-tree %d invalid: %s", s, verr.c_str());
        }
    }

    // 4C. n_dec = 3, 4, 8 (kRaggedChain ForeSpark-compatible: strictly par[u]=u-1, exact anc_mask)
    for (int n_dec : {3, 4, 8}) {
        SlotTreeCtx slots[8]{};
        int budgets[8] = {};
        const int tile_cap = (n_dec <= 4) ? 16 : 32;
        const int per_slot = tile_cap / n_dec;
        for (int s = 0; s < n_dec; ++s) {
            slots[s].slot_id = s;
            slots[s].n_active_decode_slots = n_dec;
            slots[s].anchor_tok = 400 + s;
            slots[s].pos_anchor = 60 + s;
            slots[s].tier = tp_35b;
            make_skewed_spine_ctx(slots[s], 7, 0.60, 0.25, 0.03);
            budgets[s] = per_slot;
        }
        DynTreeMetaSlice out[8]{};
        const int tot = pack_ddtree_slices(slots, budgets, n_dec, tile_cap, out, &gov32);
        CHECK(tot == n_dec * per_slot && tot <= tile_cap,
              "n_dec=%d ragged chain pack expected %d (got %d)", n_dec, n_dec * per_slot, tot);
        int expect_off = 0;
        for (int s = 0; s < n_dec; ++s) {
            CHECK(out[s].mode == SlotSpecMode::kRaggedChain, "n_dec=%d must use kRaggedChain", n_dec);
            CHECK(out[s].batch_offset == expect_off, "non-overlapping offset mismatch on slot %d", s);
            CHECK(out[s].B_out == per_slot, "slot %d expected B_out=%d (got %d)", s, per_slot, out[s].B_out);
            CHECK(out[s].meta.n_spines == 1, "kRaggedChain must have n_spines == 1");
            for (int u = 0; u < out[s].meta.B; ++u) {
                CHECK(out[s].meta.par[u] == u - 1, "kRaggedChain par[%d] != %d", u, u - 1);
                CHECK(out[s].meta.depth[u] == u, "kRaggedChain depth[%d] != %d", u, u);
                const uint32_t exp_m = (u == 31) ? 0xFFFFFFFFu : ((1u << (u + 1)) - 1u);
                CHECK(out[s].meta.anc_mask[u] == exp_m, "kRaggedChain anc_mask[%d] mismatch", u);
            }
            std::string verr;
            CHECK(validate_dyntree_meta_v045(out[s].meta, true, &verr),
                  "kRaggedChain slot %d invalid: %s", s, verr.c_str());
            expect_off += out[s].B_out;
        }
    }

    // 4D. kDisabled mode (allow_spec=false or B_slot_budget=1) -> valid 1-node root slice
    {
        SlotTreeCtx dis{};
        dis.slot_id = 7;
        dis.n_active_decode_slots = 1;
        dis.anchor_tok = 999;
        dis.pos_anchor = 15;  // (15 & 3) == 3 -> completes block 0 at root!
        dis.tier = tp_35b;
        dis.allow_spec = false;
        DynTreeMetaSlice out{};
        build_ddtree_for_slot(dis, 16, out, &gov16);
        std::string verr;
        CHECK(out.mode == SlotSpecMode::kDisabled && out.B_out == 1 && out.meta.tok[0] == 999,
              "kDisabled expected 1-node root");
        CHECK(out.meta.blk_node[0][0] == 0, "pos0=15 root must complete blk_node[0][0]==0");
        CHECK(validate_dyntree_meta_v045(out.meta, true, &verr), "kDisabled root invalid: %s", verr.c_str());
    }

    // 4E. Bilinear callback re-ranking + DForkTree tail-mass retention + SAM prefix grafting
    {
        SlotTreeCtx ctx{};
        ctx.slot_id = 0;
        ctx.n_active_decode_slots = 1;
        ctx.anchor_tok = 11;
        ctx.pos_anchor = 40;
        ctx.tier = tp_35b;
        double probs[kMaxTreeDepth][kMaxTopK] = {};
        // Row 0: high-conf token 1000. Row 1: token 1100 (0.35), token 1101 (0.25), tail rho=0.40!
        probs[0][0] = 0.80; probs[0][1] = 0.10;
        probs[1][0] = 0.35; probs[1][1] = 0.25;
        for (int r = 2; r < 7; ++r) { probs[r][0] = 0.50; probs[r][1] = 0.20; }
        fill_slot_logits_from_probs(ctx, 7, probs, 2);

        int32_t boosted_tok = 1101;
        ctx.lambda_sel   = 0.50f;
        ctx.bilinear_fn  = &mock_bilinear_boost_rank1;
        ctx.bilinear_ctx = &boosted_tok;

        DynTreeMetaSlice sl{};
        build_ddtree_for_slot(ctx, 4, sl, &gov16);
        std::string verr;
        CHECK(validate_dyntree_meta_v045(sl.meta, true, &verr), "bilinear tree invalid: %s", verr.c_str());
        // With delta=4.0 and lambda_sel=0.50, token 1101 must outrank 1100 at depth 2 while keeping edge_logp <= 0!
        bool found_1101 = false;
        for (int u = 1; u < sl.meta.B; ++u) {
            if (sl.meta.depth[u] == 2 && sl.meta.tok[u] == 1101) {
                found_1101 = true;
                CHECK(sl.meta.score[u] <= sl.meta.score[sl.meta.par[u]],
                      "DForkTree tail-mass edge score must stay <= 0");
            }
        }
        CHECK(found_1101, "bilinear callback did not promote token 1101 into depth-2 tree!");

        // SAM prefix grafting (4 tokens grafted on Spine 0 + 11 DDTree fork/tip slack lanes = 16)
        const int32_t sam_chain[4] = {1000, 1100, 1200, 1300};
        ctx.bilinear_fn = nullptr;
        ctx.sam_toks = sam_chain;
        ctx.sam_n    = 4;
        ctx.sam_mlen = 8;
        DynTreeMetaSlice sl_sam{};
        build_ddtree_for_slot(ctx, 16, sl_sam, &gov16);
        CHECK(sl_sam.B_out == 16 && validate_dyntree_meta_v045(sl_sam.meta, true, &verr),
              "SAM-grafted B=16 tree invalid: %s", verr.c_str());
        // Confirm all 4 SAM tokens appear along depths 1..4
        for (int d = 1; d <= 4; ++d) {
            bool found_sam = false;
            for (int u = 1; u < sl_sam.meta.B; ++u) {
                if (sl_sam.meta.depth[u] == d && sl_sam.meta.tok[u] == sam_chain[d - 1]) {
                    found_sam = true;
                }
            }
            CHECK(found_sam, "SAM token at depth %d missing from grafted tree", d);
        }
    }

    std::printf("  [PASS] test_v050_track_s3_bridge (n_dec=1 B=16/32, n_dec=2 2x8=16, n_dec=3/4/8 chain, bilinear, SAM, 0 allocs)\n");
}

// ============================================================================
// Test 5: CLI & Environment Control Contract (Fail-Closed & Precedence)
// ============================================================================
static std::unordered_map<std::string, std::string> g_mock_env;
static const char* mock_getenv(const char* k) {
    auto it = g_mock_env.find(k);
    return (it == g_mock_env.end()) ? nullptr : it->second.c_str();
}

static void test_cli_and_env_contract() {
    // 5A. Clean default (no env, no CLI) -> v0.3.0 default invariant (enabled=false)
    g_mock_env.clear();
    {
        std::string err;
        const DdTreeCliCfg cfg = ddtree_cfg_from_getter(&mock_getenv, &err);
        CHECK(cfg.env_valid && err.empty(), "empty env must be valid");
        CHECK(!cfg.enabled && !cfg.dyn_treewy && cfg.budget == 0 && !cfg.selftest,
              "default cfg must leave DDTree disabled & budget=0 (auto)");
        CHECK(std::fabs(cfg.lambda_sel - 0.50f) < 1e-6f, "default lambda_sel != 0.50");
        CHECK(std::fabs(cfg.lambda_pmi - 0.15f) < 1e-6f, "default lambda_pmi != 0.15");
        CHECK(std::fabs(cfg.lambda_tri_spine - 0.15f) < 1e-6f, "default lambda_tri_spine != 0.15");
        CHECK(std::fabs(cfg.lambda_tri_fork - 0.35f) < 1e-6f, "default lambda_tri_fork != 0.35");
        CHECK(std::fabs(cfg.tau_ddr5 - 0.18f) < 1e-6f, "default tau_ddr5 != 0.18");
        CHECK(std::fabs(cfg.tau_nvme - 0.28f) < 1e-6f, "default tau_nvme != 0.28");
    }

    // 5B. CLI flags: --ddtree, --no-ddtree, --ddtree-budget 16/32/=12, --ddtree-selftest, unknown untouched
    {
        DdTreeCliCfg cfg{};
        const char* argv[] = {
            "gfx11-35b-tp2", "--model", "foo.gguf", "--ddtree",
            "--ddtree-budget", "16", "--ddtree-selftest", "--treewy", "--ddtree-budget=32"
        };
        const int argc = static_cast<int>(sizeof(argv) / sizeof(argv[0]));
        int unknown_seen = 0;
        for (int i = 1; i < argc; ++i) {
            std::string err;
            const int prev_i = i;
            const int rc = parse_ddtree_cli_arg(i, argc, argv, cfg, &err);
            if (rc == kCliNotHandled) {
                CHECK(i == prev_i && err.empty(), "unknown flag mutated i or err!");
                ++unknown_seen;
            } else {
                CHECK(rc == kCliHandledOk && err.empty(), "valid flag failed: %s", err.c_str());
            }
        }
        CHECK(unknown_seen == 3, "expected 3 unknown args untouched (--model, foo.gguf, --treewy), got %d",
              unknown_seen);
        CHECK(cfg.enabled && cfg.dyn_treewy && cfg.budget == 32 && cfg.budget_explicit && cfg.selftest,
              "CLI parse state mismatch");

        // Now --no-ddtree disables cleanly
        const char* argv_off[] = {"prog", "--no-ddtree"};
        int idx = 1;
        std::string err;
        CHECK(parse_ddtree_cli_arg(idx, 2, argv_off, cfg, &err) == kCliHandledOk, "--no-ddtree failed");
        CHECK(!cfg.enabled && !cfg.dyn_treewy, "--no-ddtree must disable enabled & dyn_treewy");
    }

    // 5C. Invalid budgets (0, 1, 33, -5, abc, 16x, missing value) -> ALL fail-closed!
    const char* bad_budgets[] = {"0", "1", "33", "-5", "abc", "16x", " 16", ""};
    for (const char* bad : bad_budgets) {
        DdTreeCliCfg cfg{};
        cfg.cli_ddtree = 1;
        cfg.reconcile_flags();
        CHECK(cfg.enabled, "precondition enabled");

        const char* argv[] = {"prog", "--ddtree-budget", bad};
        int i = 1;
        std::string err;
        const int rc = parse_ddtree_cli_arg(i, 3, argv, cfg, &err);
        CHECK(rc == kCliParseError, "bad budget '%s' must return kCliParseError (got %d)", bad, rc);
        CHECK(!err.empty(), "bad budget '%s' must populate err", bad);
        CHECK(!cfg.enabled && !cfg.dyn_treewy && cfg.budget == 0,
              "bad budget '%s' must fail-closed!", bad);
    }
    // Missing argument after --ddtree-budget
    {
        DdTreeCliCfg cfg{};
        cfg.cli_ddtree = 1;
        cfg.reconcile_flags();
        const char* argv[] = {"prog", "--ddtree-budget"};
        int i = 1;
        std::string err;
        CHECK(parse_ddtree_cli_arg(i, 2, argv, cfg, &err) == kCliParseError && !err.empty() && !cfg.enabled,
              "missing value for --ddtree-budget must fail-closed");
    }

    // 5D. GX_V045_DDTREE=0/1 precedence & all env overrides (including real setenv/unsetenv check!)
    {
        // GX_V045_DDTREE=1 alone -> activates v0.4.5
        g_mock_env.clear();
        g_mock_env["GX_V045_DDTREE"]           = "1";
        g_mock_env["GX_V045_DDTREE_BUDGET"]    = "24";
        g_mock_env["GX_V045_LAMBDA_SEL"]       = "0.65";
        g_mock_env["GX_V045_LAMBDA_PMI"]       = "0.20";
        g_mock_env["GX_V045_LAMBDA_TRI_SPINE"] = "0.10";
        g_mock_env["GX_V045_LAMBDA_TRI_FORK"]  = "0.45";
        g_mock_env["GX_V045_TAU_DDR5"]         = "0.22";
        g_mock_env["GX_V045_TAU_NVME"]         = "0.31";
        DdTreeCliCfg c1 = ddtree_cfg_from_getter(&mock_getenv);
        CHECK(c1.env_valid && c1.enabled && c1.dyn_treewy && c1.budget == 24,
              "GX_V045_DDTREE=1 env load mismatch");
        CHECK(std::fabs(c1.lambda_sel - 0.65f) < 1e-5f && std::fabs(c1.tau_nvme - 0.31f) < 1e-5f,
              "env float knobs mismatch");

        // GX_V045_DDTREE=1 + CLI --no-ddtree -> disabled!
        const char* argv_no[] = {"prog", "--no-ddtree"};
        int i = 1;
        CHECK(parse_ddtree_cli_arg(i, 2, argv_no, c1) == kCliHandledOk && !c1.enabled,
              "--no-ddtree must disable GX_V045_DDTREE=1");

        // GX_V045_DDTREE=0 + CLI --ddtree -> GX_V045_DDTREE=0 kill-switch overrides & disables cleanly!
        g_mock_env.clear();
        g_mock_env["GX_V045_DDTREE"] = "0";
        DdTreeCliCfg c0 = ddtree_cfg_from_getter(&mock_getenv);
        const char* argv_yes[] = {"prog", "--ddtree"};
        i = 1;
        CHECK(parse_ddtree_cli_arg(i, 2, argv_yes, c0) == kCliHandledOk && !c0.enabled && !c0.dyn_treewy,
              "GX_V045_DDTREE=0 kill-switch must override --ddtree cleanly!");

        // GX_V045_DYN_TREEWY=0 with GX_V045_DDTREE=1
        g_mock_env.clear();
        g_mock_env["GX_V045_DDTREE"]     = "1";
        g_mock_env["GX_V045_DYN_TREEWY"] = "0";
        DdTreeCliCfg c_notwy = ddtree_cfg_from_getter(&mock_getenv);
        CHECK(c_notwy.enabled && !c_notwy.dyn_treewy, "GX_V045_DYN_TREEWY=0 must disable dyn_treewy");

        // Invalid env budget (1, 33, -5) -> fail-closed!
        for (const char* bad_eb : {"1", "33", "-5", "nan"}) {
            g_mock_env.clear();
            g_mock_env["GX_V045_DDTREE"]        = "1";
            g_mock_env["GX_V045_DDTREE_BUDGET"] = bad_eb;
            std::string eerr;
            DdTreeCliCfg cb = ddtree_cfg_from_getter(&mock_getenv, &eerr);
            CHECK(!cb.env_valid && !cb.enabled && cb.budget == 0 && !eerr.empty(),
                  "invalid GX_V045_DDTREE_BUDGET='%s' must fail-closed", bad_eb);
        }

        // Real process env check via ddtree_cfg_from_env()
        ::setenv("GX_V045_DDTREE", "1", 1);
        ::setenv("GX_V045_DDTREE_BUDGET", "16", 1);
        DdTreeCliCfg real_c = ddtree_cfg_from_env();
        ::unsetenv("GX_V045_DDTREE");
        ::unsetenv("GX_V045_DDTREE_BUDGET");
        CHECK(real_c.env_valid && real_c.enabled && real_c.dyn_treewy && real_c.budget == 16,
              "real ddtree_cfg_from_env() check failed");
    }

    // 5E. Verify char** overload explicitly (matching main(int argc, char** argv))
    {
        char a0[] = "prog";
        char a1[] = "--ddtree";
        char a2[] = "--ddtree-budget";
        char a3[] = "16";
        char* argv_mut[] = {a0, a1, a2, a3};
        DdTreeCliCfg cfg{};
        int i = 1;
        CHECK(parse_ddtree_cli_arg(i, 4, argv_mut, cfg) == kCliHandledOk && cfg.enabled, "char** --ddtree");
        i = 2;
        CHECK(parse_ddtree_cli_arg(i, 4, argv_mut, cfg) == kCliHandledOk && i == 3 && cfg.budget == 16,
              "char** --ddtree-budget 16");
    }

    std::printf("  [PASS] test_cli_and_env_contract (fail-closed budgets, GX_V045_DDTREE=0/1 precedence, unknown untouched)\n");
}

}  // namespace

int main() {
    std::printf("=== host_unit_v045_tree_evict ===\n");
    test_pure_vram_profiles();
    test_ddr5_cold_spill_and_evict_tracker();
    test_nvme_t4_spill_and_footprint_model();
    test_v050_track_s3_bridge();
    test_cli_and_env_contract();

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s) out of %d checks\n", g_fails, g_checks);
        return 1;
    }
    std::printf("ALL PASS (%d checks, 0 failures)\n", g_checks);
    return 0;
}
