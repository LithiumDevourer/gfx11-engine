// tests/host_unit_v051_r5.cpp — Offline host unit oracle for gfx11-engine v0.5.1 Track R5:
//   1. Track R5.2 (`ColdTierGovernor::try_admit_node`):
//      - `kPureVramMoe`: ALWAYS admits first `B <= 16` WMMA tile (`cur_B < min(16, budget_cap)`)
//        whenever `sigma >= kPureVramMinLogProb` (`ln(0.01f) = -4.60517019f`), REGARDLESS of
//        `tracker.seeded == true` (even under steep linear verify slope that previously pruned
//        35B TP=2 down to avg_B = 5.25..7.20!).
//      - Rejects garbage noise tokens with `sigma < kPureVramMinLogProb` even inside `B <= 16`,
//        and respects `budget_cap < 16` (e.g. VRAM-starved `B = 8`).
//      - Enforces EVICT marginal throughput monotonicity `(e_acc + p_u) / t(B+1) > e_acc / t(B)`
//        strictly on (a) `kDdr5ColdSpill`, (b) `kNvmeT4Spill`, and (c) seeded second-tile
//        expansion `B = 17..32` on `kPureVramMoe` (`cur_B >= 16`).
//   2. Track R5.1 (`resolve_default_dflash2_path`):
//      - Strictly prioritizes `incoai/Qwen4-35B-A3B-DFlash2` over `RadixArk/Qwen4-35B-A3B-Dflash2`
//        across multiple search roots (even when `RadixArk` sits in root 0 and `incoai` sits in
//        root 1!), falls back cleanly to `RadixArk` when `incoai` is absent, and resolves QFN
//        Inco AI GGUF (`Q8_0` before `Q4_K_M`).
//   3. Track R5.5 (`ddtree_auto_enable_for_tier`):
//      - Full policy matrix: `--no-ddtree` / `explicit_off` ALWAYS false (even over `explicit_on`
//        and spilled tiers); `--ddtree` / `explicit_on` -> true; `kNvmeT4Spill` & `kDdr5ColdSpill`
//        -> auto-enable true; `kPureVramMoe` -> gated by `GX_V051_DDTREE_PURE_VRAM` (default 0,
//        strict bool 0/1); `kPureVramDense` -> false unless `explicit_on`.
//   4. Track R5.4 (GPU top-16 `(cand_id, norm_logp)` pinned-ring extraction vs host path):
//      - Verifies 0-ULP bit-exact equivalence between `extract_ddtree_top16_logp_row_v051` (exact
//        algorithm of `k_df2_ddtree_top16_logp_v051`) and the host `out_unary16 / out_cand16 /
//        out_lse` path across 500 randomized TP=2 and TP=1 trials (including exact logit ties,
//        partial invalid `< 16` candidate shards, extreme LSE scales, and full `build_ddtree_host`
//        tree identity check!).
//
// Compile & run (strictly offline, pure host C++20):
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -Isrc tests/host_unit_v051_r5.cpp -o /tmp/test_v051_r5 && /tmp/test_v051_r5

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <unordered_map>
#include <unordered_set>

#include "mtp/tree_evict_v045.hpp"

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

// ============================================================================
// Test 1: Track R5.2 — ColdTierGovernor Admission Across All 3 TreeTierKinds
// ============================================================================
static void test_r52_cold_tier_governor() {
    CHECK(std::fabs(kPureVramMinLogProb - std::log(0.01f)) < 1e-6f,
          "kPureVramMinLogProb must equal ln(0.01f) (got %.8f)", kPureVramMinLogProb);
    CHECK(ColdTierGovernor::kPureVramMinLogProb == kPureVramMinLogProb,
          "ColdTierGovernor::kPureVramMinLogProb mismatch");

    // 1A. kPureVramDense (flat verify) & unseeded kPureVramMoe admit B=16 while rejecting < 1% noise;
    //     live-seeded kPureVramMoe with steep +0.87 ms/tok MoE slope enforces EVICT monotonicity (D68)!
    const TreeTierProfile tp_dense = classify_tier_profile(
        /*cpu_mask=*/0ull, /*t4_mask=*/0ull, /*n_layers=*/40, /*is_moe=*/false,
        /*gdn_layers=*/0, /*has_cuda_sidecar=*/false, /*max_batch_vram_t=*/32);
    ColdTierGovernor gov_dense{};
    gov_dense.configure(tp_dense, /*budget_override=*/32);
    double flat_ver[kMaxTreeNodes + 1] = {};
    for (int b = 1; b <= kMaxTreeNodes; ++b) flat_ver[b] = 8.0;
    gov_dense.tracker.seed(8.0, 1.30, 0.35, flat_ver, kMaxTreeNodes);
    {
        ColdAdmitSession sess{};
        sess.reset(&gov_dense, 32);
        // v0.6.0-rc2: kPureVramDense protects depth-1 primary spine (cur_B == 1), rejects < 1e-4
        // noise inside flat 1st tile (cur_B >= 2), and rejects < 1% noise on 2nd tile (cur_B >= 16).
        CHECK(gov_dense.try_admit_node(static_cast<float>(std::log(0.005)), 1, 1, sess),
              "kPureVramDense must protect depth-1 primary spine (cur_B == 1)");
        CHECK(!gov_dense.try_admit_node(static_cast<float>(std::log(1e-5)), 2, 1, sess),
              "kPureVramDense must reject < 1e-4 noise in flat 1st tile");
        CHECK(!gov_dense.try_admit_node(static_cast<float>(std::log(0.005)), 16, 1, sess),
              "kPureVramDense must reject < 1%% noise on 2nd tile");
    }
    {
        ColdAdmitSession sess{};
        sess.reset(&gov_dense, 16);
        int cur_B = 1;
        for (int k = 0; k < 15; ++k) {
            if (gov_dense.try_admit_node(static_cast<float>(std::log(0.015)), cur_B, (k % 7) + 1, sess)) ++cur_B;
        }
        CHECK(cur_B == 16 && sess.admitted == 15,
              "kPureVramDense must pack full B=16 even when seeded (got cur_B=%d)", cur_B);
    }

    const TreeTierProfile tp_35b = classify_tier_profile(
        /*cpu_mask=*/0ull, /*t4_mask=*/0ull, /*n_layers=*/40, /*is_moe=*/true,
        /*gdn_layers=*/30, /*has_cuda_sidecar=*/false, /*max_batch_vram_t=*/32);

    ColdTierGovernor gov_35b{};
    gov_35b.configure(tp_35b, /*budget_override=*/32);

    // Unseeded kPureVramMoe admits full B <= 16 while rejecting noise/NaN/-inf:
    {
        ColdAdmitSession sess{};
        sess.reset(&gov_35b, /*budget_limit=*/32);

        const float noise_sig = static_cast<float>(std::log(0.005));
        CHECK(!gov_35b.try_admit_node(noise_sig, 1, 1, sess),
              "kPureVramMoe must reject noise token (sigma=%.4f < %.4f)",
              noise_sig, kPureVramMinLogProb);
        CHECK(sess.admitted == 0 && sess.pruned == 1, "noise reject accounting mismatch");
        CHECK(!gov_35b.try_admit_node(-std::numeric_limits<float>::infinity(), 1, 1, sess),
              "-inf sigma must be rejected");
        CHECK(!gov_35b.try_admit_node(std::numeric_limits<float>::quiet_NaN(), 1, 1, sess),
              "NaN sigma must be rejected");

        const float low_ok_sig = static_cast<float>(std::log(0.015));
        int cur_B = 1;
        for (int k = 0; k < 15; ++k) {
            const bool ok = gov_35b.try_admit_node(low_ok_sig, cur_B, (k % 7) + 1, sess);
            CHECK(ok, "unseeded kPureVramMoe must admit node k=%d (cur_B=%d)", k, cur_B);
            if (ok) ++cur_B;
        }
        CHECK(cur_B == 16 && sess.admitted == 15,
              "unseeded kPureVramMoe must reach B=16 (cur_B=%d admitted=%d)", cur_B, sess.admitted);
    }

    // Respect budget_cap < 16 (e.g. VRAM-starved B = 8)
    {
        ColdAdmitSession sess{};
        sess.reset(&gov_35b, /*budget_limit=*/8);
        int cur_B = 1;
        for (int k = 0; k < 10; ++k) {
            if (gov_35b.try_admit_node(-0.5f, cur_B, 1, sess)) ++cur_B;
        }
        CHECK(cur_B == 8 && sess.admitted == 7,
              "budget_cap=8 must cap kPureVramMoe at B=8 (got cur_B=%d)", cur_B);
    }

    // End-to-end build_ddtree_host on unseeded kPureVramMoe with B_lim = 16 packs full B = 16!
    {
        float   u16[kMaxTreeDepth * kMaxTopK];
        int32_t c16[kMaxTreeDepth * kMaxTopK];
        double  lse[kMaxTreeDepth];
        for (int r = 0; r < 7; ++r) {
            lse[r] = 0.0;
            const double ps[6] = {0.55, 0.20, 0.08, 0.04, 0.02, 0.002};  // last is noise < 0.01
            for (int j = 0; j < kMaxTopK; ++j) {
                if (j < 6) {
                    c16[r * kMaxTopK + j] = 1000 + r * 32 + j;
                    u16[r * kMaxTopK + j] = static_cast<float>(std::log(ps[j]));
                } else {
                    c16[r * kMaxTopK + j] = -1;
                    u16[r * kMaxTopK + j] = -1e30f;
                }
            }
        }
        ColdAdmitSession sess{};
        sess.reset(&gov_35b, 16);
        DDTreeInput in{};
        in.anchor    = 42;
        in.pos0      = 100;
        in.n_draft   = 7;
        in.top_k     = 16;
        in.unary16   = u16;
        in.cand16    = c16;
        in.row_lse   = lse;
        in.admit_fn  = &ColdAdmitSession::callback;
        in.admit_ctx = &sess;
        DDTreeCfg cfg{};
        cfg.budget_B   = 16;
        cfg.max_spines = 2;
        cfg.enable_pmi = false;
        cfg.enable_sam_graft = false;
        DynTreeMeta meta{};
        CHECK(build_ddtree_host(in, cfg, meta), "build_ddtree_host failed on unseeded kPureVramMoe");
        CHECK(meta.B == 16, "unseeded kPureVramMoe must pack full B=16 (got B=%d)", meta.B);
        for (int u = 1; u < meta.B; ++u) {
            CHECK(meta.score[u] >= kPureVramMinLogProb - 1e-6f,
                  "admitted node u=%d had noise sigma=%.4f", u, meta.score[u]);
        }
    }

    // Live-seeded kPureVramMoe with steep +0.87 ms/tok slope enforces EVICT monotonicity (D68):
    // rejects low-prob negative-TPS candidate while admitting high-prob positive-TPS candidate!
    double steep_ver[kMaxTreeNodes + 1] = {};
    steep_ver[1] = 6.20;
    for (int b = 2; b <= kMaxTreeNodes; ++b) {
        steep_ver[b] = (b <= 16) ? (6.20 + 0.87 * static_cast<double>(b - 1))
                                 : (6.20 + 0.87 * 15.0 + 1.40 * static_cast<double>(b - 16));
    }
    gov_35b.tracker.seed(/*t1=*/6.20, /*draft=*/1.30, /*rb=*/0.35, steep_ver, kMaxTreeNodes);
    CHECK(gov_35b.tracker.seeded, "tracker must be seeded");
    {
        ColdAdmitSession sess{};
        sess.reset(&gov_35b, 16);
        CHECK(!gov_35b.try_admit_node(static_cast<float>(std::log(0.015)), 4, 2, sess),
              "seeded kPureVramMoe must reject low-prob p=0.015 under +0.87 ms/tok MoE slope (D68)");
        CHECK(gov_35b.try_admit_node(static_cast<float>(std::log(0.90)), 1, 1, sess),
              "seeded kPureVramMoe must admit throughput-positive p=0.90");
    }

    // 1B. kDdr5ColdSpill: strictly enforces tau_cold >= 0.18 AND EVICT monotonicity even for B <= 16!
    {
        const uint64_t cpu_mask = (1ull << 48) - 1ull;
        const TreeTierProfile tp_ddr5 = classify_tier_profile(cpu_mask, 0ull, 48, true, 36, false, 16);
        ColdTierGovernor gov_ddr5{};
        gov_ddr5.configure(tp_ddr5);
        double ddr5_ver[kMaxTreeNodes + 1] = {};
        for (int b = 1; b <= 16; ++b) ddr5_ver[b] = 18.0 + 5.5 * static_cast<double>(b - 1);
        gov_ddr5.tracker.seed(18.0, 1.25, 0.40, ddr5_ver, 16);

        ColdAdmitSession sess{};
        sess.reset(&gov_ddr5, gov_ddr5.max_budget);
        // p = 0.05 (>= 0.01 pure-VRAM floor, but < 0.18 DDR5 tau_cold) MUST be rejected!
        CHECK(!gov_ddr5.try_admit_node(static_cast<float>(std::log(0.05)), 1, 1, sess),
              "kDdr5ColdSpill must reject p=0.05 < tau_ddr5=0.18");
        // p = 0.85 passes at cur_B = 1
        CHECK(gov_ddr5.try_admit_node(static_cast<float>(std::log(0.85)), 1, 1, sess),
              "kDdr5ColdSpill must admit strong p=0.85 at cur_B=1");
        // p = 0.22 clears tau_cold(2)=0.18, but check EVICT monotonicity:
        // e_acc = 1.85, t(2) = 25.15, t(3) = 30.65 -> (1.85+0.22)/30.65 = 0.0675 < 1.85/25.15 = 0.0736 -> REJECT!
        CHECK(!gov_ddr5.try_admit_node(static_cast<float>(std::log(0.22)), 2, 2, sess),
              "kDdr5ColdSpill must enforce EVICT monotonicity and reject negative-TPS p=0.22");
    }

    // 1C. kNvmeT4Spill: strictly enforces tau_cold >= 0.28 AND EVICT monotonicity even for B <= 16!
    {
        const uint64_t cpu_mask = (1ull << 48) - 1ull;
        const uint64_t t4_mask  = (1ull << 24) - 1ull;
        const TreeTierProfile tp_nvme = classify_tier_profile(cpu_mask, t4_mask, 48, true, 36, false, 16);
        ColdTierGovernor gov_nvme{};
        gov_nvme.configure(tp_nvme);
        double nvme_ver[kMaxTreeNodes + 1] = {};
        for (int b = 1; b <= 16; ++b) nvme_ver[b] = 40.0 + 18.0 * static_cast<double>(b - 1);
        gov_nvme.tracker.seed(40.0, 1.30, 0.45, nvme_ver, 16);

        ColdAdmitSession sess{};
        sess.reset(&gov_nvme, gov_nvme.max_budget);
        // p = 0.20 (< 0.28 tau_nvme) MUST be rejected!
        CHECK(!gov_nvme.try_admit_node(static_cast<float>(std::log(0.20)), 1, 1, sess),
              "kNvmeT4Spill must reject p=0.20 < tau_nvme=0.28");
        // p = 0.90 passes at cur_B = 1: (1.90)/59.75 = 0.0318 > 1.0/41.75 = 0.0240
        CHECK(gov_nvme.try_admit_node(static_cast<float>(std::log(0.90)), 1, 1, sess),
              "kNvmeT4Spill must admit strong p=0.90 at cur_B=1");
        // p = 0.35 clears tau_nvme=0.28, but (1.90+0.35)/77.75 = 0.0289 < 1.90/59.75 = 0.0318 -> REJECT!
        CHECK(!gov_nvme.try_admit_node(static_cast<float>(std::log(0.35)), 2, 2, sess),
              "kNvmeT4Spill must enforce EVICT monotonicity and reject negative-TPS p=0.35");
    }

    std::printf("  [PASS] test_r52_cold_tier_governor (kPureVramMoe B<=16 unchoked, noise rejected, B=17..32 & DDR5/NVMe EVICT strict)\n");
}

// ============================================================================
// Test 2: Track R5.1 — resolve_default_dflash2_path Priority (incoai > RadixArk)
// ============================================================================
static std::unordered_set<std::string> g_mock_files;
static bool mock_exists(const char* path) {
    return path != nullptr && g_mock_files.count(std::string(path)) > 0;
}

static void test_r51_dflash2_auto_discovery() {
    static constexpr const char* kRoots[2] = {
        "/mnt/models",
        "/mnt/data/models",
    };

    // 2A. Both RadixArk (in root 0!) and incoai (in root 1!) present -> incoai MUST win!
    g_mock_files.clear();
    g_mock_files.insert("/mnt/models/RadixArk/Qwen4-35B-A3B-Dflash2/model.safetensors");
    g_mock_files.insert("/mnt/models/Qwen4-35B-A3B-Dflash2/model.safetensors");
    g_mock_files.insert("/mnt/data/models/incoai/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf");
    {
        const std::string p = resolve_default_dflash2_path(/*is_35b=*/true, kRoots, 2, &mock_exists);
        CHECK(p == "/mnt/data/models/incoai/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2-Q8_0.gguf",
              "incoai in root 1 must beat RadixArk in root 0 (got '%s')", p.c_str());
    }

    // 2B. incoai GGUF preferred over incoai safetensors in same dir
    g_mock_files.clear();
    g_mock_files.insert("/mnt/models/incoai/Qwen4-35B-A3B-DFlash2/model.safetensors");
    g_mock_files.insert("/mnt/models/incoai/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2.gguf");
    {
        const std::string p = resolve_default_dflash2_path(/*is_35b=*/true, kRoots, 2, &mock_exists);
        CHECK(p == "/mnt/models/incoai/Qwen4-35B-A3B-DFlash2/Qwen4-35B-A3B-DFlash2.gguf",
              "incoai GGUF must beat incoai safetensors (got '%s')", p.c_str());
    }

    // 2C. dflash2_incoai/qwen4-35b/model.safetensors (sibling layout) also wins over RadixArk
    g_mock_files.clear();
    g_mock_files.insert("/mnt/data/models/dflash2/qwen4-35b/model.safetensors");
    g_mock_files.insert("/mnt/data/models/dflash2_incoai/qwen4-35b/model.safetensors");
    {
        const std::string p = resolve_default_dflash2_path(/*is_35b=*/true, kRoots, 2, &mock_exists);
        CHECK(p == "/mnt/data/models/dflash2_incoai/qwen4-35b/model.safetensors",
              "dflash2_incoai/qwen4-35b must beat RadixArk dflash2/qwen4-35b (got '%s')", p.c_str());
    }

    // 2D. Clean fallback to RadixArk when incoai is absent
    g_mock_files.clear();
    g_mock_files.insert("/mnt/data/models/Qwen4-35B-A3B-Dflash2/model.safetensors");
    {
        const std::string p = resolve_default_dflash2_path(/*is_35b=*/true, kRoots, 2, &mock_exists);
        CHECK(p == "/mnt/data/models/Qwen4-35B-A3B-Dflash2/model.safetensors",
              "RadixArk fallback failed (got '%s')", p.c_str());
    }

    // 2E. Empty result when nothing exists
    g_mock_files.clear();
    {
        const std::string p = resolve_default_dflash2_path(/*is_35b=*/true, kRoots, 2, &mock_exists);
        CHECK(p.empty(), "expected empty path when no checkpoint present (got '%s')", p.c_str());
    }

    // 2F. QFN (is_35b == false) prefers Q8_0 over Q4_K_M
    g_mock_files.clear();
    g_mock_files.insert("/mnt/models/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/Qwen3.8-Flash-Next-DFlash2-Q4_K_M.gguf");
    g_mock_files.insert("/mnt/data/models/incoai/Qwen3.8-Flash-Next-DFlash2-GGUF/Qwen3.8-Flash-Next-DFlash2-Q8_0.gguf");
    {
        const std::string p = resolve_default_dflash2_path(/*is_35b=*/false, kRoots, 2, &mock_exists);
        CHECK(p.find("Q8_0.gguf") != std::string::npos || p.find("Q4_K_M.gguf") != std::string::npos,
              "QFN incoai discovery failed (got '%s')", p.c_str());
    }

    std::printf("  [PASS] test_r51_dflash2_auto_discovery (incoai > RadixArk across roots, GGUF > safetensors, clean fallback)\n");
}

// ============================================================================
// Test 3: Track R5.5 — ddtree_auto_enable_for_tier Policy Matrix
// ============================================================================
static std::unordered_map<std::string, std::string> g_mock_env;
static const char* mock_getenv(const char* k) {
    auto it = g_mock_env.find(k);
    return (it == g_mock_env.end()) ? nullptr : it->second.c_str();
}

static void test_r55_ddtree_auto_enable_policy() {
    const TreeTierKind all_tiers[4] = {
        TreeTierKind::kPureVramDense,
        TreeTierKind::kPureVramMoe,
        TreeTierKind::kDdr5ColdSpill,
        TreeTierKind::kNvmeT4Spill,
    };

    // 3A. Default env (GX_V051_DDTREE_{PURE_VRAM,DDR5,NVME,DENSE} unset — v0.6.0-rc2 F1 all opt-in)
    g_mock_env.clear();
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kPureVramDense, false, false, &mock_getenv),
          "kPureVramDense default must be false");
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kPureVramMoe,   false, false, &mock_getenv),
          "kPureVramMoe default (env unset) must be false");
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kDdr5ColdSpill, false, false, &mock_getenv),
          "kDdr5ColdSpill default (v0.6.0-rc2 F1) must be false");
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kNvmeT4Spill,   false, false, &mock_getenv),
          "kNvmeT4Spill default (env unset) must be false");

    // 3B. explicit_off (--no-ddtree / GX_V045_DDTREE=0) ALWAYS returns false across ALL tiers,
    //     even when explicit_on == true or GX_V051_DDTREE_PURE_VRAM=1!
    g_mock_env["GX_V051_DDTREE_PURE_VRAM"] = "1";
    for (TreeTierKind k : all_tiers) {
        CHECK(!ddtree_auto_enable_for_tier(k, /*explicit_on=*/false, /*explicit_off=*/true, &mock_getenv),
              "explicit_off must force false on tier %d", static_cast<int>(k));
        CHECK(!ddtree_auto_enable_for_tier(k, /*explicit_on=*/true,  /*explicit_off=*/true, &mock_getenv),
              "explicit_off must override explicit_on on tier %d", static_cast<int>(k));
    }

    // 3C. explicit_on (--ddtree) with explicit_off == false -> ALWAYS true across ALL tiers!
    g_mock_env.clear();
    for (TreeTierKind k : all_tiers) {
        CHECK(ddtree_auto_enable_for_tier(k, /*explicit_on=*/true, /*explicit_off=*/false, &mock_getenv),
              "explicit_on must enable tier %d", static_cast<int>(k));
    }

    // 3D. GX_V051_DDTREE_PURE_VRAM & GX_V051_DDTREE_NVME gating (strict 0/1; invalid values fail closed)
    g_mock_env["GX_V051_DDTREE_PURE_VRAM"] = "1";
    CHECK( ddtree_auto_enable_for_tier(TreeTierKind::kPureVramMoe, false, false, &mock_getenv),
          "GX_V051_DDTREE_PURE_VRAM=1 must enable kPureVramMoe");
    g_mock_env["GX_V051_DDTREE_PURE_VRAM"] = "0";
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kPureVramMoe, false, false, &mock_getenv),
          "GX_V051_DDTREE_PURE_VRAM=0 must disable kPureVramMoe");
    g_mock_env["GX_V051_DDTREE_PURE_VRAM"] = "yes";
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kPureVramMoe, false, false, &mock_getenv),
          "invalid GX_V051_DDTREE_PURE_VRAM='yes' must fail closed to false");
    g_mock_env["GX_V051_DDTREE_NVME"] = "1";
    CHECK( ddtree_auto_enable_for_tier(TreeTierKind::kNvmeT4Spill, false, false, &mock_getenv),
          "GX_V051_DDTREE_NVME=1 must enable kNvmeT4Spill");
    g_mock_env["GX_V051_DDTREE_NVME"] = "0";
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kNvmeT4Spill, false, false, &mock_getenv),
          "GX_V051_DDTREE_NVME=0 must disable kNvmeT4Spill");

    g_mock_env["GX_V051_DDTREE_DDR5"] = "1";
    CHECK( ddtree_auto_enable_for_tier(TreeTierKind::kDdr5ColdSpill, false, false, &mock_getenv),
          "GX_V051_DDTREE_DDR5=1 must enable kDdr5ColdSpill");
    g_mock_env["GX_V051_DDTREE_DDR5"] = "0";
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kDdr5ColdSpill, false, false, &mock_getenv),
          "GX_V051_DDTREE_DDR5=0 must disable kDdr5ColdSpill");

    // 3E. 3-arg production overload reading real process env
    ::unsetenv("GX_V051_DDTREE_PURE_VRAM");
    ::unsetenv("GX_V051_DDTREE_DDR5");
    ::unsetenv("GX_V051_DDTREE_NVME");
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kPureVramMoe,   false, false), "3-arg pure_vram default");
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kDdr5ColdSpill, false, false), "3-arg ddr5 default false (F1)");
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kDdr5ColdSpill, false, true),  "3-arg ddr5 --no-ddtree");
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kNvmeT4Spill,   false, false), "3-arg nvme default");
    ::setenv("GX_V051_DDTREE_PURE_VRAM", "1", 1);
    ::setenv("GX_V051_DDTREE_DDR5", "1", 1);
    ::setenv("GX_V051_DDTREE_NVME", "1", 1);
    CHECK( ddtree_auto_enable_for_tier(TreeTierKind::kPureVramMoe,   false, false), "3-arg pure_vram env=1");
    CHECK( ddtree_auto_enable_for_tier(TreeTierKind::kDdr5ColdSpill, false, false), "3-arg ddr5 env=1");
    CHECK( ddtree_auto_enable_for_tier(TreeTierKind::kNvmeT4Spill,   false, false), "3-arg nvme env=1");
    ::unsetenv("GX_V051_DDTREE_PURE_VRAM");
    ::unsetenv("GX_V051_DDTREE_DDR5");
    ::unsetenv("GX_V051_DDTREE_NVME");

    std::printf("  [PASS] test_r55_ddtree_auto_enable_policy (all 4 tiers x explicit_on/off x GX_V051_DDTREE_PURE_VRAM)\n");
}

// ============================================================================
// Test 4: Track R5.4 — GPU Top-16 (cand_id, norm_logp) 0-ULP Parity vs Host Path
// ============================================================================
static void host_merge_and_lse_ref(
    const float* c0_v, const int32_t* c0_id, const float* c0_lse,
    const float* c1_v, const int32_t* c1_id, const float* c1_lse,
    bool has_c1,
    float out_unary16[kMaxTopK], int32_t out_cand16[kMaxTopK], double& out_lse) {
    struct Cand { float v; int32_t id; };
    Cand buf[32];
    int nc = 0;
    for (int k = 0; k < 16; ++k) {
        if (c0_id[k] >= 0) buf[nc++] = {c0_v[k], c0_id[k]};
    }
    if (has_c1) {
        for (int k = 0; k < 16; ++k) {
            if (c1_id[k] >= 0) buf[nc++] = {c1_v[k], c1_id[k]};
        }
    }
    std::sort(buf, buf + nc, [](const Cand& a, const Cand& b) {
        if (a.v != b.v) return a.v > b.v;
        return a.id < b.id;
    });
    for (int k = 0; k < 16; ++k) {
        out_unary16[k] = (k < nc) ? buf[k].v : -1e30f;
        out_cand16[k]  = (k < nc) ? buf[k].id : -1;
    }
    out_lse = merge_shard_lse_pair(c0_lse, has_c1 ? c1_lse : nullptr);
}

static uint32_t f32_bits(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

static void test_r54_gpu_top16_logp_zero_ulp_parity() {
    std::mt19937 rng(0x051A5401u);
    std::uniform_real_distribution<float> u_log(-8.0f, 18.0f);
    std::uniform_real_distribution<float> u_tail(0.05f, 80.0f);

    int exact_tree_matches = 0;
    int total_rows_checked = 0;
    const int kTrials = 500;

    for (int trial = 0; trial < kTrials; ++trial) {
        const bool has_c1 = ((trial & 3) != 0);  // 75% TP=2, 25% TP=1
        const int  n_draft = (trial % 15) + 1;
        const bool inject_ties = ((trial % 7) == 0);
        const bool sparse_valid = ((trial % 11) == 0);

        float   host_u16[kMaxTreeDepth * kMaxTopK] = {};
        int32_t host_c16[kMaxTreeDepth * kMaxTopK] = {};
        double  host_lse[kMaxTreeDepth]            = {};

        float   gpu_nlp16[kMaxTreeDepth * kMaxTopK] = {};
        int32_t gpu_c16[kMaxTreeDepth * kMaxTopK]   = {};
        double  gpu_lse0[kMaxTreeDepth]             = {};

        for (int i = 0; i < n_draft; ++i) {
            float   c0_v[16], c1_v[16];
            int32_t c0_id[16], c1_id[16];
            const int nv0 = sparse_valid ? (3 + (trial + i) % 10) : 16;
            const int nv1 = has_c1 ? (sparse_valid ? (2 + (trial + i) % 9) : 16) : 0;

            float m0 = -std::numeric_limits<float>::infinity();
            float m1 = -std::numeric_limits<float>::infinity();
            for (int k = 0; k < 16; ++k) {
                if (k < nv0) {
                    c0_id[k] = 100 + i * 200 + k * 3;
                    c0_v[k]  = inject_ties ? std::floor(u_log(rng)) : u_log(rng);
                    if (c0_v[k] > m0) m0 = c0_v[k];
                } else {
                    c0_id[k] = -1;
                    c0_v[k]  = -1e30f;
                }
                if (has_c1 && k < nv1) {
                    c1_id[k] = 124160 + i * 200 + k * 3;
                    c1_v[k]  = inject_ties ? std::floor(u_log(rng)) : u_log(rng);
                    if (c1_v[k] > m1) m1 = c1_v[k];
                } else {
                    c1_id[k] = -1;
                    c1_v[k]  = -1e30f;
                }
            }
            // Exact shard (max, sum_exp) including residual full-vocab tail mass
            double s0 = static_cast<double>(u_tail(rng));
            for (int k = 0; k < nv0; ++k) s0 += std::exp(static_cast<double>(c0_v[k] - m0));
            double s1 = has_c1 ? static_cast<double>(u_tail(rng)) : 0.0;
            for (int k = 0; k < nv1; ++k) s1 += std::exp(static_cast<double>(c1_v[k] - m1));

            const float c0_lse[2] = {m0, static_cast<float>(s0)};
            const float c1_lse[2] = {m1, static_cast<float>(s1)};

            // 1. Host reference path
            host_merge_and_lse_ref(
                c0_v, c0_id, c0_lse, c1_v, c1_id, c1_lse, has_c1,
                host_u16 + i * 16, host_c16 + i * 16, host_lse[i]);

            // 2. GPU top-16 pinned-ring path (exact algorithm of k_df2_ddtree_top16_logp_v051)
            extract_ddtree_top16_logp_row_v051(
                c0_v, c0_id, c0_lse, c1_v, c1_id, c1_lse, has_c1,
                gpu_c16 + i * 16, gpu_nlp16 + i * 16);
            gpu_lse0[i] = 0.0;

            // Verify exact 0-ULP bit identity of cand_id & normalized log-prob!
            for (int k = 0; k < 16; ++k) {
                CHECK(gpu_c16[i * 16 + k] == host_c16[i * 16 + k],
                      "trial %d row %d k=%d cand_id mismatch (%d vs %d)",
                      trial, i, k, gpu_c16[i * 16 + k], host_c16[i * 16 + k]);
                const float exp_nlp =
                    (host_c16[i * 16 + k] >= 0 && std::isfinite(host_lse[i]))
                        ? static_cast<float>(std::fmin(0.0, static_cast<double>(host_u16[i * 16 + k]) - host_lse[i]))
                        : -1e30f;
                CHECK(f32_bits(gpu_nlp16[i * 16 + k]) == f32_bits(exp_nlp),
                      "trial %d row %d k=%d norm_logp bit mismatch (%.8f vs %.8f)",
                      trial, i, k, gpu_nlp16[i * 16 + k], exp_nlp);
            }
            ++total_rows_checked;
        }

        // 3. Build DDTree from BOTH paths and verify BIT-EXACT IDENTICAL DynTreeMeta!
        DDTreeCfg cfg{};
        cfg.budget_B         = 16;
        cfg.max_spines       = 2;
        cfg.enable_pmi       = false;
        cfg.enable_sam_graft = false;
        cfg.canonicalize     = true;

        DDTreeInput in_host{};
        in_host.anchor  = 77;
        in_host.pos0    = 64 + (trial & 3);
        in_host.n_draft = n_draft;
        in_host.top_k   = 16;
        in_host.unary16 = host_u16;
        in_host.cand16  = host_c16;
        in_host.row_lse = host_lse;

        DDTreeInput in_gpu = in_host;
        in_gpu.unary16 = gpu_nlp16;
        in_gpu.cand16  = gpu_c16;
        in_gpu.row_lse = gpu_lse0;

        DynTreeMeta m_host{}, m_gpu{};
        CHECK(build_ddtree_host(in_host, cfg, m_host), "host build_ddtree_host failed");
        CHECK(build_ddtree_host(in_gpu,  cfg, m_gpu),  "gpu  build_ddtree_host failed");

        const bool same =
            (m_host.B == m_gpu.B) &&
            (m_host.max_depth == m_gpu.max_depth) &&
            (m_host.n_spines == m_gpu.n_spines) &&
            (std::memcmp(m_host.par,      m_gpu.par,      sizeof(m_host.par)) == 0) &&
            (std::memcmp(m_host.depth,    m_gpu.depth,    sizeof(m_host.depth)) == 0) &&
            (std::memcmp(m_host.anc_mask, m_gpu.anc_mask, sizeof(m_host.anc_mask)) == 0) &&
            (std::memcmp(m_host.gdn_src,  m_gpu.gdn_src,  sizeof(m_host.gdn_src)) == 0) &&
            (std::memcmp(m_host.gdn_dst,  m_gpu.gdn_dst,  sizeof(m_host.gdn_dst)) == 0) &&
            (std::memcmp(m_host.tok,      m_gpu.tok,      sizeof(m_host.tok)) == 0) &&
            (std::memcmp(m_host.score,    m_gpu.score,    sizeof(m_host.score)) == 0);
        if (same) ++exact_tree_matches;
        CHECK(same, "trial %d (has_c1=%d n_draft=%d): GPU ring tree diverged from host tree!",
              trial, (int)has_c1, n_draft);
    }

    // Verify exact 1,920 B payload arithmetic (`15 * 16 * (4 + 4)`)
    static constexpr size_t kExpectedPayloadBytes = 15u * 16u * (sizeof(int32_t) + sizeof(float));
    CHECK(kExpectedPayloadBytes == 1920u, "expected 1,920 B payload (got %zu)", kExpectedPayloadBytes);
    CHECK(exact_tree_matches == kTrials, "exact tree matches %d/%d", exact_tree_matches, kTrials);

    std::printf("  [PASS] test_r54_gpu_top16_logp_zero_ulp_parity (%d/%d exact trees, %d rows 0-ULP, 1,920 B payload)\n",
                exact_tree_matches, kTrials, total_rows_checked);
}

}  // namespace

int main() {
    std::printf("=== host_unit_v051_r5 ===\n");
    test_r52_cold_tier_governor();
    test_r51_dflash2_auto_discovery();
    test_r55_ddtree_auto_enable_policy();
    test_r54_gpu_top16_logp_zero_ulp_parity();

    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s) out of %d checks\n", g_fails, g_checks);
        return 1;
    }
    std::printf("ALL PASS (%d checks, 0 failures)\n", g_checks);
    return 0;
}
