// tests/host_unit_nv1_alloc.cpp — Offline host unit test for v0.3.0-NV1 Phase 1:
//   T1 (1A): RssAnon-anchored Tier-3 DDR5 budgeting (60.6 GiB Q6_K_XL sim, 0/3 GiB KV reserve,
//            underflow guard, MemAvailable fallback, live /proc parse, T35HotRing slack cap).
//   T2 (1B): Straggler-aware Tier-1 VRAM Ostinato solver (alpha=0.35 cuts worst-layer DDR5 mass
//            on heterogeneous Unsloth Q8_0-promoted layers L2/L4/L30/L46/L47; alpha=0.0 matches
//            legacy hits/lstride knapsack bit-for-bit).
//   T3 (1C): Shadow-Under-DDR5 makespan-aware Tier-4 eviction packer (~6 GiB small spill keeps
//            VRAM-peaked layers at 0 T4 experts & hides 100% of T4 under DDR5 shadow; heavy 400B
//            65% spill relaxes smoothly and meets exact ddr5_budget_bytes).
//
// Compile & run (strictly offline, pure host C++20):
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -Isrc tests/host_unit_nv1_alloc.cpp -o /tmp/host_unit_nv1 && /tmp/host_unit_nv1

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <set>
#include <tuple>
#include <vector>

#include "loader/ostinato_ep2.hpp"

namespace {

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_fails;                                                                      \
        }                                                                                   \
    } while (0)

static void test_1a_rss_anon_budgeting() {
    using namespace gx::nv1;
    const uint64_t kQ6TotalT3 = (uint64_t)(60.5 * (double)kGiB);

    // 1. 60.6 GiB host simulating QFN UD-Q6_K_XL with 3.5 GiB RssAnon, 2.5 GiB headroom,
    //    and MemAvailable polluted down to 48.0 GiB by faulted GGUF RssFile pages.
    Nv1BudgetInput in{};
    in.have_mem_total       = true;
    in.mem_total_bytes      = (uint64_t)(60.6 * (double)kGiB);
    in.have_rss_anon        = true;
    in.rss_anon_bytes       = (uint64_t)(3.5 * (double)kGiB);
    in.have_mem_avail       = true;
    in.mem_avail_bytes      = (uint64_t)(48.0 * (double)kGiB);
    in.kv_ram_reserve_bytes = 0ull;
    in.headroom_gib         = 2.5;
    in.os_floor_gib         = 2.0;
    in.max_t35_gib          = 2.5;

    const auto br0 = compute_nv1_ddr5_budget(in);
    CHECK(br0.used_rss_anon_anchor, "expected RssAnon anchor");
    const double bud0_gib = (double)br0.ddr5_budget_bytes / (double)kGiB;
    const double spill0_gib = (double)(kQ6TotalT3 - br0.ddr5_budget_bytes) / (double)kGiB;
    CHECK(std::fabs(bud0_gib - 54.6) < 0.02, "0-KV budget expected ~54.6 GiB (got %.3f)", bud0_gib);
    CHECK(spill0_gib >= 5.0 && spill0_gib <= 7.0,
          "0-KV true spill expected in [5, 7] GiB (got %.2f GiB)", spill0_gib);

    // Compare against legacy MemAvailable - 8.0 GiB = 40.0 GiB -> 20.5 GiB artificial spill.
    const double old_spill_gib = (double)(kQ6TotalT3 - (in.mem_avail_bytes - 8ull * kGiB)) / (double)kGiB;
    CHECK(old_spill_gib > 18.0 && spill0_gib < old_spill_gib - 12.0,
          "NV1 spill (%.2f) must crush legacy inflated spill (%.2f)", spill0_gib, old_spill_gib);

    // T35HotRing slack with 2.0 GiB OS floor when rem_t3 == budget: 0.5 GiB slack (>= 256 MiB, 0 swap).
    const uint64_t t35_0 = compute_nv1_t35_budget(in, br0, br0.ddr5_budget_bytes, kQ6TotalT3 - br0.ddr5_budget_bytes, true);
    CHECK(t35_0 >= 256ull * kMiB && t35_0 <= (uint64_t)(0.51 * (double)kGiB),
          "T35 slack expected ~0.5 GiB (got %.3f GiB)", (double)t35_0 / (double)kGiB);
    // Verify total committed + T35 leaves >= 2.0 GiB OS floor.
    const uint64_t committed_0 = in.rss_anon_bytes + in.kv_ram_reserve_bytes + br0.ddr5_budget_bytes + t35_0;
    CHECK(in.mem_total_bytes >= committed_0 + 2ull * kGiB - 1024ull,
          "T35 violated 2.0 GiB OS floor!");

    // 2. Active 3.0 GiB MoE-first KV DRAM reserve reduces DDR5 budget by exactly 3.0 GiB.
    in.kv_ram_reserve_bytes = 3ull * kGiB;
    const auto br3 = compute_nv1_ddr5_budget(in);
    const double bud3_gib = (double)br3.ddr5_budget_bytes / (double)kGiB;
    CHECK(std::fabs(bud3_gib - 51.6) < 0.02, "3-GiB KV budget expected ~51.6 GiB (got %.3f)", bud3_gib);

    // 3. Underflow safety: deductions exceeding MemTotal clamp strictly to 0 (no wraparound, 0 swap).
    Nv1BudgetInput uf = in;
    uf.rss_anon_bytes = 58ull * kGiB;
    uf.kv_ram_reserve_bytes = 4ull * kGiB;
    uf.headroom_gib = 4.0;
    const auto bru = compute_nv1_ddr5_budget(uf);
    CHECK(bru.ddr5_budget_bytes == 0ull, "underflow must clamp budget to 0 (got %llu)",
          (unsigned long long)bru.ddr5_budget_bytes);
    CHECK(compute_nv1_t35_budget(uf, bru, 0ull, 10ull * kGiB, true) == 0ull,
          "underflow must clamp T35 to 0");

    // 4. Graceful fallback to MemAvailable if RssAnon unavailable.
    Nv1BudgetInput fb = in;
    fb.have_rss_anon = false;
    fb.kv_ram_reserve_bytes = 0ull;
    const auto brf = compute_nv1_ddr5_budget(fb);
    CHECK(!brf.used_rss_anon_anchor, "expected MemAvailable fallback");
    CHECK(std::fabs((double)brf.ddr5_budget_bytes / (double)kGiB - 45.5) < 0.02,
          "MemAvailable fallback expected ~45.5 GiB (got %.3f)", (double)brf.ddr5_budget_bytes / (double)kGiB);

    // 5. Live Linux /proc parse smoke check.
    uint64_t live_mt = 0ull, live_ra = 0ull;
    CHECK(read_mem_total_bytes(live_mt) && live_mt > 512ull * kMiB, "live /proc/meminfo MemTotal failed");
    CHECK(read_self_rss_anon_bytes(live_ra), "live /proc/self/status RssAnon failed");
    std::printf("  [PASS] T1 (1A): 60.6 GiB Q6XL budget=%.2f GiB (spill=%.2f vs old %.2f GiB), 3G-KV=%.2f GiB, T35=%.2f GiB\n",
                bud0_gib, spill0_gib, old_spill_gib, bud3_gib, (double)t35_0 / (double)kGiB);
}

static void test_1b_straggler_aware_ostinato() {
    const int nlayers = gx::ost::kMaxLayers;  // 48 (QFN)
    const int kLoc    = gx::ost::kLocExp;     // 256
    const int kNExp   = gx::ost::kNExperts;   // 512

    auto ep2 = gx::ost::make_identity_ep2(nlayers);
    gx::ost::CalStats cal;
    cal.init(nlayers);
    cal.tokens = 100000ull;

    // Heterogeneous Unsloth UD-Q6_K_XL strides: heavy Q8_0-promoted layers L2, L4, L30, L46, L47
    // are 1.40x larger (~5.8 MiB vs ~4.1 MiB) — naive hits/stride starves them into DDR5 stragglers!
    const int heavy_layers[5] = {2, 4, 30, 46, 47};
    auto is_heavy = [&](int L) {
        for (int h : heavy_layers) if (h == L) return true;
        return false;
    };

    std::vector<int64_t> lstride((size_t)nlayers);
    int64_t tot_card_bytes = 0;
    for (int L = 0; L < nlayers; ++L) {
        lstride[(size_t)L] = is_heavy(L) ? 5800000ll : 4100000ll;
        tot_card_bytes += lstride[(size_t)L] * kLoc;
        // Realistic Zipfian hit distribution per layer (slightly flatter on heavy layers).
        const double skew = is_heavy(L) ? 0.90 : 1.05;
        double sumw = 0.0;
        std::vector<double> w((size_t)kNExp);
        for (int e = 0; e < kNExp; ++e) {
            w[(size_t)e] = 1.0 / std::pow((double)(e + 1), skew);
            sumw += w[(size_t)e];
        }
        uint64_t* hl = cal.hits.data() + (size_t)L * kNExp;
        for (int e = 0; e < kNExp; ++e) {
            hl[(size_t)e] = (uint64_t)std::llround((w[(size_t)e] / sumw) * (double)cal.tokens * gx::ost::kTopK);
        }
    }

    const int64_t budget = (int64_t)((double)tot_card_bytes * 0.42);
    const auto plan0 = gx::ost::solve_ostinato_pool(0, nlayers, lstride, budget, ep2, cal, 8, /*alpha=*/0.0);
    const auto plan1 = gx::ost::solve_ostinato_pool(0, nlayers, lstride, budget, ep2, cal, 8, /*alpha=*/0.35);

    CHECK(plan0.vram_bytes <= budget && plan1.vram_bytes <= budget, "VRAM budget exceeded");

    // Verify alpha=0.0 matches exact independent legacy hits/lstride knapsack bit-for-bit!
    {
        std::vector<uint8_t> ref_res((size_t)nlayers * kLoc, 0u);
        int64_t rem = budget;
        int64_t ssum = 0;
        for (int L = 0; L < nlayers; ++L) ssum += lstride[(size_t)L];
        const int fk = std::min(8, (int)(budget / ssum));
        for (int L = 0; L < nlayers; ++L) {
            std::vector<int> ord((size_t)kLoc);
            for (int li = 0; li < kLoc; ++li) ord[(size_t)li] = li;
            std::sort(ord.begin(), ord.end(), [&](int a, int b) {
                const uint64_t ha = cal.hits[(size_t)L * kNExp + (size_t)ep2.inv_map[0][(size_t)L * kLoc + a]];
                const uint64_t hb = cal.hits[(size_t)L * kNExp + (size_t)ep2.inv_map[0][(size_t)L * kLoc + b]];
                return ha != hb ? ha > hb : a < b;
            });
            for (int k = 0; k < fk && lstride[(size_t)L] <= rem; ++k) {
                ref_res[(size_t)L * kLoc + ord[(size_t)k]] = 1u;
                rem -= lstride[(size_t)L];
            }
        }
        struct RefIt { double d; uint64_t h; int L; int li; };
        std::vector<RefIt> its;
        for (int L = 0; L < nlayers; ++L) {
            for (int li = 0; li < kLoc; ++li) {
                if (ref_res[(size_t)L * kLoc + li]) continue;
                const uint64_t h = cal.hits[(size_t)L * kNExp + (size_t)ep2.inv_map[0][(size_t)L * kLoc + li]];
                its.push_back({(double)h / (double)lstride[(size_t)L], h, L, li});
            }
        }
        std::sort(its.begin(), its.end(), [](const RefIt& a, const RefIt& b) {
            if (a.d != b.d) return a.d > b.d;
            if (a.h != b.h) return a.h > b.h;
            if (a.L != b.L) return a.L < b.L;
            return a.li < b.li;
        });
        for (const auto& it : its) {
            if (lstride[(size_t)it.L] <= rem) {
                ref_res[(size_t)it.L * kLoc + it.li] = 1u;
                rem -= lstride[(size_t)it.L];
            }
        }
        int bit_diffs = 0;
        for (int L = 0; L < nlayers; ++L) {
            for (int li = 0; li < kLoc; ++li) {
                const bool got = (plan0.init_loc[(size_t)L * kLoc + li] >= 0);
                if (got != (ref_res[(size_t)L * kLoc + li] != 0u)) ++bit_diffs;
            }
        }
        CHECK(bit_diffs == 0, "alpha=0.0 differed from legacy knapsack on %d experts!", bit_diffs);
    }

    // Measure worst-layer DDR5 expected mass and heavy-layer residency for alpha=0.0 vs alpha=0.35.
    auto eval_worst_ddr5_mass = [&](const gx::ost::OstinatoPoolPlan& P, int& heavy_res_sum) {
        double worst = 0.0;
        heavy_res_sum = 0;
        for (int L = 0; L < nlayers; ++L) {
            if (is_heavy(L)) heavy_res_sum += P.nres_l[(size_t)L];
            double m = 0.0;
            for (int li = 0; li < kLoc; ++li) {
                if (P.init_loc[(size_t)L * kLoc + li] < 0) {
                    const uint64_t h = cal.hits[(size_t)L * kNExp + (size_t)ep2.inv_map[0][(size_t)L * kLoc + li]];
                    m += ((double)h + 0.5) * (double)lstride[(size_t)L];
                }
            }
            if (m > worst) worst = m;
        }
        return worst;
    };

    int heavy_res0 = 0, heavy_res1 = 0;
    const double worst0 = eval_worst_ddr5_mass(plan0, heavy_res0);
    const double worst1 = eval_worst_ddr5_mass(plan1, heavy_res1);
    const double cut_pct = 100.0 * (1.0 - worst1 / worst0);
    CHECK(worst1 < worst0 * 0.85,
          "alpha=0.35 did not substantially cut worst-layer DDR5 mass (%.3e -> %.3e, -%.1f%%)",
          worst0, worst1, cut_pct);
    CHECK(heavy_res1 > heavy_res0 + 50,
          "alpha=0.35 did not rescue heavy Q8_0 layers (heavy_res %d -> %d)", heavy_res0, heavy_res1);
    std::printf("  [PASS] T2 (1B): worst-layer DDR5 mass -%.1f%%, heavy-layer VRAM slots %d->%d, hit=%.2f%% vs %.2f%%, alpha=0 exact\n",
                cut_pct, heavy_res0, heavy_res1, plan1.ostinato_cal_hit_pct, plan0.ostinato_cal_hit_pct);
}

static void test_1c_shadow_under_ddr5() {
    using namespace gx::nv1;

    // Verify smooth linear cap_ratio curve.
    CHECK(std::fabs(shadow_cap_ratio_for(0.05) - 0.80) < 1e-9, "cap(0.05) != 0.80");
    CHECK(std::fabs(shadow_cap_ratio_for(0.20) - 0.80) < 1e-9, "cap(0.20) != 0.80");
    CHECK(std::fabs(shadow_cap_ratio_for(0.35) - 1.20) < 1e-9, "cap(0.35) != 1.20");
    CHECK(std::fabs(shadow_cap_ratio_for(0.50) - 1.60) < 1e-9, "cap(0.50) != 1.60");
    CHECK(std::fabs(shadow_cap_ratio_for(0.75) - 1.60) < 1e-9, "cap(0.75) != 1.60");

    // 1. Small ~6 GiB spill on 48-layer QFN q6xl:
    //    - 12 VRAM-peaked layers (L=0..11): only ~1.0 hit/tok in DDR5 (~75 us E[T_DDR5], < 180 us floor!)
    //    - 36 DDR5-heavy layers (L=12..47): ~6.0 hits/tok in DDR5 (~455 us E[T_DDR5], big shadow!)
    //    - Deliberately place hits==0 cold experts in peaked layers too so naive hits-sort would pollute them!
    const int nlayers = 48;
    const uint64_t cal_tokens = 100000ull;
    const uint64_t exp_bytes = 4456448ull;  // ~4.25 MiB (QFN UD-Q6_K_XL)
    std::vector<ShadowCand> cands;
    uint64_t tot_bytes = 0ull;

    for (int L = 0; L < nlayers; ++L) {
        const bool peaked = (L < 12);
        const int nh_per_rank = peaked ? 110 : 165;
        for (int r = 0; r < 2; ++r) {
            for (int hs = 0; hs < nh_per_rank; ++hs) {
                uint64_t h = 0ull;
                if (peaked) {
                    // Total hits across both ranks ~ 1.0 * cal_tokens = 100,000 (~450/expert avg, some 0!)
                    h = (hs < 10) ? 0ull : (uint64_t)(200 + (hs * 5));
                } else {
                    // Total hits across both ranks ~ 6.2 * cal_tokens = 620,000 (~1880/expert avg, cold tail ~10..200)
                    h = (hs < 30) ? (uint64_t)(5 + hs * 3) : (uint64_t)(1800 + hs * 4);
                }
                cands.push_back({h, r, L, hs, hs, exp_bytes});
                tot_bytes += exp_bytes;
            }
        }
    }

    const uint64_t spill_target = 6ull * kGiB;
    const uint64_t budget_small = tot_bytes - spill_target;
    const ShadowPackConfig cfg{};
    const auto sr = pack_shadow_under_ddr5(cands, nlayers, budget_small, cal_tokens, cfg);

    CHECK(sr.rem_t3_bytes <= budget_small, "small spill exceeded budget (%llu > %llu)",
          (unsigned long long)sr.rem_t3_bytes, (unsigned long long)budget_small);
    CHECK(sr.est_t4_frac < 0.20 && std::fabs(sr.cap_ratio - 0.80) < 1e-9,
          "small spill expected cap_ratio=0.80 (frac=%.3f cap=%.2f)", sr.est_t4_frac, sr.cap_ratio);
    CHECK(sr.uncapped_picks == 0, "small spill should fit 100%% under shadow cap (uncapped=%d)", sr.uncapped_picks);

    int peaked_t4_total = 0;
    for (int L = 0; L < 12; ++L) peaked_t4_total += sr.t4_count_per_layer[(size_t)L];
    CHECK(peaked_t4_total == 0,
          "VRAM-peaked layers MUST have 0 T4 experts on small spill (got %d!)", peaked_t4_total);
    CHECK(sr.t4_layers_touched > 0 && sr.t4_layers_touched <= 36,
          "expected T4 packed only in DDR5-heavy layers (touched=%d/48)", sr.t4_layers_touched);

    // Verify every layer that received T4 experts strictly satisfies E[T_NVMe(L)] <= 0.80 * E[T_DDR5(L)]!
    for (int L = 0; L < nlayers; ++L) {
        if (sr.t4_count_per_layer[(size_t)L] == 0) continue;
        const double e_ddr5 = (sr.rem_ddr5_mass[(size_t)L] / (double)cal_tokens) / cfg.bw_ddr5_bps;
        const double e_nvme = cfg.lat_p2p_s + (sr.t4_mass[(size_t)L] / (double)cal_tokens) / cfg.bw_nvme_bps;
        CHECK(e_nvme <= sr.cap_ratio * e_ddr5 + 1e-12,
              "layer %d violated shadow cap: E_nvme=%.1fus > %.2f * E_ddr5=%.1fus",
              L, e_nvme * 1e6, sr.cap_ratio, e_ddr5 * 1e6);
    }

    // 2. Heavy 400B 65% spill: relaxes to cap_ratio=1.60 + uncapped fallback, meets exact budget, 0 duplicates.
    const uint64_t budget_heavy = (uint64_t)((double)tot_bytes * 0.35);
    const auto sh = pack_shadow_under_ddr5(cands, nlayers, budget_heavy, cal_tokens, cfg);
    CHECK(sh.rem_t3_bytes <= budget_heavy, "heavy 65%% spill exceeded budget");
    CHECK(sh.est_t4_frac >= 0.50 && std::fabs(sh.cap_ratio - 1.60) < 1e-9,
          "heavy spill expected cap_ratio=1.60 (got %.2f)", sh.cap_ratio);
    std::set<std::tuple<int, int, int>> seen;
    for (int r = 0; r < 2; ++r) {
        for (const auto& c : sh.t4_sel[r]) {
            CHECK(c.r == r, "rank mismatch in t4_sel");
            CHECK(seen.insert({c.r, c.L, c.li}).second, "duplicate eviction (%d,%d,%d)", c.r, c.L, c.li);
        }
    }
    std::printf("  [PASS] T3 (1C): small 6GiB spill -> peaked_t4=0 (touched=%d/48, uncapped=0); heavy 65%% spill -> cap=%.2f, rem<=budget, 0 dups\n",
                sr.t4_layers_touched, sh.cap_ratio);
}

}  // namespace

int main() {
    std::printf("=== host_unit_nv1_alloc ===\n");
    test_1a_rss_anon_budgeting();
    test_1b_straggler_aware_ostinato();
    test_1c_shadow_under_ddr5();
    if (g_fails != 0) {
        std::fprintf(stderr, "FAILED: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("ALL PASS (0 failures)\n");
    return 0;
}
