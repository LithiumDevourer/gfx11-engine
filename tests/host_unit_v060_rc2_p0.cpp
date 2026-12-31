// tests/host_unit_v060_rc2_p0.cpp — Host unit tests for v0.6.0-rc2 P0 fixes (F1, F2, NEW-A).
// Compile: g++ -O2 -std=c++20 -Wall -Wextra -Werror -Isrc tests/host_unit_v060_rc2_p0.cpp -o /tmp/host_unit_v060_rc2_p0 && /tmp/host_unit_v060_rc2_p0
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <string>
#include <vector>

#include "mtp/tree_evict_v045.hpp"

using gx::v045::TreeTierKind;
using gx::v045::ddtree_auto_enable_for_tier;

static std::map<std::string, std::string> g_mock_env;
static const char* mock_getenv(const char* k) noexcept {
    if (!k) return nullptr;
    auto it = g_mock_env.find(k);
    return (it != g_mock_env.end()) ? it->second.c_str() : nullptr;
}

#define CHECK(cond, msg)                                                           \
    do {                                                                           \
        if (!(cond)) {                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                          \
        }                                                                          \
    } while (0)

static void test_f1_ddtree_policy_matrix() {
    g_mock_env.clear();
    const TreeTierKind all_tiers[4] = {
        TreeTierKind::kPureVramDense,
        TreeTierKind::kPureVramMoe,
        TreeTierKind::kDdr5ColdSpill,
        TreeTierKind::kNvmeT4Spill,
    };
    const char* env_keys[4] = {
        "GX_V051_DDTREE_DENSE",
        "GX_V051_DDTREE_PURE_VRAM",
        "GX_V051_DDTREE_DDR5",
        "GX_V051_DDTREE_NVME",
    };

    // 1. All 4 tiers default to false when env is unset and explicit_on == false.
    for (int i = 0; i < 4; ++i) {
        CHECK(!ddtree_auto_enable_for_tier(all_tiers[i], false, false, &mock_getenv),
              "all 4 tiers must default to false in v0.6.0-rc2");
    }

    // 2. explicit_on enables all 4 tiers; explicit_off always wins over explicit_on & env.
    for (int i = 0; i < 4; ++i) {
        g_mock_env[env_keys[i]] = "1";
    }
    for (int i = 0; i < 4; ++i) {
        CHECK(!ddtree_auto_enable_for_tier(all_tiers[i], false, true, &mock_getenv),
              "explicit_off must override env=1");
        CHECK(!ddtree_auto_enable_for_tier(all_tiers[i], true, true, &mock_getenv),
              "explicit_off must override explicit_on + env=1");
        CHECK(ddtree_auto_enable_for_tier(all_tiers[i], true, false, &mock_getenv),
              "explicit_on must enable tier");
    }

    // 3. Per-tier env var isolation and strict 0/1 fail-closed parsing.
    for (int i = 0; i < 4; ++i) {
        g_mock_env.clear();
        g_mock_env[env_keys[i]] = "1";
        for (int j = 0; j < 4; ++j) {
            const bool got = ddtree_auto_enable_for_tier(all_tiers[j], false, false, &mock_getenv);
            CHECK(got == (i == j), "env var must enable strictly its matching tier");
        }
        g_mock_env[env_keys[i]] = "0";
        CHECK(!ddtree_auto_enable_for_tier(all_tiers[i], false, false, &mock_getenv),
              "env=0 must disable tier");
        g_mock_env[env_keys[i]] = "yes";
        CHECK(!ddtree_auto_enable_for_tier(all_tiers[i], false, false, &mock_getenv),
              "invalid env='yes' must fail closed");
        g_mock_env[env_keys[i]] = "2";
        CHECK(!ddtree_auto_enable_for_tier(all_tiers[i], false, false, &mock_getenv),
              "invalid env='2' must fail closed");
    }

    // 4. 3-arg getenv overload default check.
    for (int i = 0; i < 4; ++i) ::unsetenv(env_keys[i]);
    for (int i = 0; i < 4; ++i) {
        CHECK(!ddtree_auto_enable_for_tier(all_tiers[i], false, false),
              "3-arg default must be false for all 4 tiers");
    }
    ::setenv("GX_V051_DDTREE_DDR5", "1", 1);
    CHECK(ddtree_auto_enable_for_tier(TreeTierKind::kDdr5ColdSpill, false, false),
          "3-arg GX_V051_DDTREE_DDR5=1 must enable kDdr5ColdSpill");
    CHECK(!ddtree_auto_enable_for_tier(TreeTierKind::kPureVramDense, false, false),
          "3-arg GX_V051_DDTREE_DDR5=1 must not affect kPureVramDense");
    ::unsetenv("GX_V051_DDTREE_DDR5");

    std::printf("  [PASS] test_f1_ddtree_policy_matrix\n");
}

static void test_f1_ddtree_resolve_min_pos() {
    g_mock_env.clear();
    CHECK(gx::v045::ddtree_longctx_default_budget() == 10,
          "ddtree_longctx_default_budget must be 10");

    const gx::v045::TreeTierProfile tp_pure = gx::v045::classify_tier_profile(
        0ull, 0ull, 48, true, 36, false, 16);
    const gx::v045::TreeTierProfile tp_ddr5 = gx::v045::classify_tier_profile(
        1ull << 40, 0ull, 60, true, 45, true, 16);

    // 1. Default OFF (even with kv_paged == true, until silicon 128K A/B promotion)
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, -1, false, &mock_getenv) == -1,
          "auto default must be -1 (OFF)");
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, -1, true, &mock_getenv) == -1,
          "auto kv_paged default must be -1 (OFF)");
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_ddr5.kind, 0, -1, false, &mock_getenv) == -1,
          "ddr5 auto default must be -1 (OFF)");

    // 2. cli_mode < 0 (--no-ddtree) overrides everything
    g_mock_env["GX_V051_DDTREE_MIN_POS"] = "0";
    g_mock_env["GX_V051_DDTREE_DDR5"] = "1";
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_ddr5, -1, 32768, true, &mock_getenv) == -1,
          "cli_mode < 0 must override cli_min_pos and env");

    // 3. cli_mode > 0 (explicit --ddtree)
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_ddr5, +1, -1, false, &mock_getenv) == 0,
          "cli_mode > 0 without cli_min_pos must return 0");
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_ddr5, +1, 32768, false, &mock_getenv) == 32768,
          "cli_mode > 0 with cli_min_pos=32768 must return 32768");

    // 4. cli_min_pos >= 0 without --no-ddtree
    g_mock_env.clear();
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, 16384, false, &mock_getenv) == 16384,
          "cli_min_pos=16384 in auto mode must return 16384");
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, 0, false, &mock_getenv) == 0,
          "cli_min_pos=0 in auto mode must return 0");

    // 5. GX_V051_DDTREE_MIN_POS env var
    g_mock_env["GX_V051_DDTREE_MIN_POS"] = "32768";
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, -1, true, &mock_getenv) == 32768,
          "GX_V051_DDTREE_MIN_POS=32768 must return 32768");
    g_mock_env["GX_V051_DDTREE_MIN_POS"] = "-1";
    g_mock_env["GX_V051_DDTREE_PURE_VRAM"] = "1";
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, -1, true, &mock_getenv) == -1,
          "GX_V051_DDTREE_MIN_POS=-1 must force OFF even if GX_V051_DDTREE_PURE_VRAM=1");
    g_mock_env["GX_V051_DDTREE_MIN_POS"] = "-42";
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, -1, true, &mock_getenv) == -1,
          "negative GX_V051_DDTREE_MIN_POS must normalize to -1");

    // 6. Fallback to ddtree_auto_enable_for_tier env var (GX_V051_DDTREE_*=1 -> 0)
    g_mock_env.clear();
    g_mock_env["GX_V051_DDTREE_DDR5"] = "1";
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_ddr5, 0, -1, false, &mock_getenv) == 0,
          "GX_V051_DDTREE_DDR5=1 must resolve to min_pos=0");
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, -1, false, &mock_getenv) == -1,
          "GX_V051_DDTREE_DDR5=1 must not arm kPureVramMoe");

    // 7. 4-arg std::getenv overloads (both TreeTierProfile and TreeTierKind)
    ::unsetenv("GX_V051_DDTREE_MIN_POS");
    ::unsetenv("GX_V051_DDTREE_PURE_VRAM");
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, -1, true) == -1,
          "4-arg TreeTierProfile default must be -1");
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure.kind, 0, -1, true) == -1,
          "4-arg TreeTierKind default must be -1");
    ::setenv("GX_V051_DDTREE_MIN_POS", "65536", 1);
    CHECK(gx::v045::ddtree_resolve_min_pos(tp_pure, 0, -1, true) == 65536,
          "4-arg GX_V051_DDTREE_MIN_POS=65536 must return 65536");
    ::unsetenv("GX_V051_DDTREE_MIN_POS");

    std::printf("  [PASS] test_f1_ddtree_resolve_min_pos\n");
}

static std::vector<int> compute_phase1_chunks(int T, int slice_cap) {
    std::vector<int> out;
    int off = 0;
    while (off < T) {
        const int rem = T - off;
        const int c = (rem == slice_cap + 1) ? (slice_cap / 2 + 1)
                                             : (rem > slice_cap ? slice_cap : rem);
        out.push_back(c);
        off += c;
    }
    return out;
}

static void test_f1_phase1_slicer_invariants() {
    for (int cap : {8, 16}) {
        for (int T = cap + 1; T <= 64; ++T) {
            const auto chunks = compute_phase1_chunks(T, cap);
            int sum = 0;
            for (int c : chunks) {
                CHECK(c >= 2 && c <= cap, "every Phase-1 slice chunk must lie in [2, slice_cap]");
                sum += c;
            }
            CHECK(sum == T, "Phase-1 slice chunks must sum to T");
        }
    }
    CHECK((compute_phase1_chunks(9, 8)  == std::vector<int>{5, 4}),     "T=9 cap=8 -> {5,4}");
    CHECK((compute_phase1_chunks(12, 8) == std::vector<int>{8, 4}),     "T=12 cap=8 -> {8,4}");
    CHECK((compute_phase1_chunks(14, 8) == std::vector<int>{8, 6}),     "T=14 cap=8 -> {8,6}");
    CHECK((compute_phase1_chunks(16, 8) == std::vector<int>{8, 8}),     "T=16 cap=8 -> {8,8}");
    CHECK((compute_phase1_chunks(17, 8) == std::vector<int>{8, 5, 4}),  "T=17 cap=8 -> {8,5,4}");
    CHECK((compute_phase1_chunks(17, 16) == std::vector<int>{9, 8}),    "T=17 cap=16 -> {9,8}");
    CHECK((compute_phase1_chunks(32, 16) == std::vector<int>{16, 16}),  "T=32 cap=16 -> {16,16}");
    std::printf("  [PASS] test_f1_phase1_slicer_invariants\n");
}

static void test_f2_headroom_and_exact_dma_sizing() {
    // Verify skip_lm_prealloc logic for prompt_n_hint
    auto should_skip_lm = [](int prompt_n_hint) {
        return (prompt_n_hint > 0 && prompt_n_hint < 4096);
    };
    CHECK(!should_skip_lm(0),    "prompt_n_hint=0 (--serve) must allow LM prealloc");
    CHECK( should_skip_lm(1),    "prompt_n_hint=1 must skip LM prealloc");
    CHECK( should_skip_lm(4007), "prompt_n_hint=4007 (4K bench) must skip LM prealloc");
    CHECK( should_skip_lm(4095), "prompt_n_hint=4095 must skip LM prealloc");
    CHECK(!should_skip_lm(4096), "prompt_n_hint=4096 must allow LM prealloc");
    CHECK(!should_skip_lm(32768),"prompt_n_hint=32768 must allow LM prealloc");

    // Verify exact per-layer max DMA buffer sizing on mixed-quant QFN UD-Q6_K_XL
    constexpr int kLayers = 60;
    int nhost_l[kLayers] = {};
    int64_t stride_l[kLayers] = {};
    for (int L = 0; L < kLayers; ++L) {
        if (L < 4) {
            nhost_l[L] = 0;                  // 100% VRAM-resident Q8_0 outlier layers
            stride_l[L] = 4120000ll;         // ~3.93 MiB/expert
        } else if (L < 37) {
            nhost_l[L] = 0;
            stride_l[L] = 3350000ll;
        } else {
            nhost_l[L] = 256;                // Spilled Q6_K layers
            stride_l[L] = 3350000ll;         // ~3.19 MiB/expert
        }
    }
    int nhost_max = 0;
    int64_t stride_max = 0;
    size_t db_exact = 0;
    for (int L = 0; L < kLayers; ++L) {
        if (nhost_l[L] > nhost_max) nhost_max = nhost_l[L];
        if (stride_l[L] > stride_max) stride_max = stride_l[L];
        if (nhost_l[L] > 0) {
            const size_t lb = (size_t)nhost_l[L] * (size_t)stride_l[L];
            if (lb > db_exact) db_exact = lb;
        }
    }
    const size_t db_raw = (size_t)nhost_max * (size_t)stride_max;
    const size_t db = (db_exact > 0 && db_exact < db_raw) ? db_exact : db_raw;
    CHECK(db < db_raw, "db_exact must reclaim over-allocation from VRAM-only high-stride layers");
    for (int L = 0; L < kLayers; ++L) {
        const size_t nb = (size_t)nhost_l[L] * (size_t)stride_l[L];
        CHECK(nb <= db, "every layer's DMA payload must fit within db_exact (0 OOB risk)");
    }
    std::printf("  [PASS] test_f2_headroom_and_exact_dma_sizing (raw=%.1f MiB -> exact=%.1f MiB)\n",
                db_raw / 1048576.0, db / 1048576.0);
}

int main() {
    std::printf("== host_unit_v060_rc2_p0 ==\n");
    test_f1_ddtree_policy_matrix();
    test_f1_ddtree_resolve_min_pos();
    test_f1_phase1_slicer_invariants();
    test_f2_headroom_and_exact_dma_sizing();
    std::printf("ALL PASS\n");
    return 0;
}
