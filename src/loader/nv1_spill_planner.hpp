// src/loader/nv1_spill_planner.hpp — v0.3.0-NV1 Phase 1 Pure-C++20 Allocator & Spill Planner.
//
// Zero HIP dependencies (100% host unit-testable). Gated behind GX_V03_NV1_ALLOC=1 (default 0):
//   1A: RssAnon-anchored Tier-3 DDR5 budgeting (MemTotal - RssAnon - kv_ram_reserve - os_headroom)
//       avoiding /proc/meminfo MemAvailable double-counting of faulted GGUF RssFile pages prior to
//       MADV_DONTNEED, plus safe T35HotRing slack sizing above a 2.0 GiB OS floor.
//   1B: GX_OST_MAKESPAN_ALPHA helper (default 0.35 when GX_V03_NV1_ALLOC=1, 0.0 when OFF) for
//       straggler-aware iterative greedy Tier-1 VRAM Ostinato placement in ostinato_ep2.hpp.
//   1C: "Shadow-Under-DDR5" makespan-aware Tier-4 eviction packer: tracks per-layer rem_ddr5_mass[L]
//       and t4_mass[L], enforces soft shadow cap E[T_NVMe(L)] <= cap_ratio * E[T_DDR5(L)] (0.80 for
//       est_t4_frac <= 0.20 relaxing linearly to 1.60 at >= 0.50, smooth uncapped fallback for heavy
//       400B spills), and evicts ascending (hits + 0.1) / sqrt(rem_ddr5_mass[L]).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <string>
#include <vector>

namespace gx {
namespace nv1 {

static constexpr uint64_t kGiB = 1073741824ull;
static constexpr uint64_t kMiB = 1048576ull;

static inline bool nv1_alloc_enabled() noexcept {
    static const bool v = []() {
        const char* e = std::getenv("GX_V03_NV1_ALLOC");
        return !(e && e[0] == '0');
    }();
    return v;
}

// 1B knob: opt-in via GX_OST_MAKESPAN_ALPHA (default 0.0; live QFN UD-Q6_K_XL mmap A/B showed
// uniform Q6_K layers lose -0.9% at 0.35, so keep 0.0 by default for zero mmap placement shift).
static inline double ost_makespan_alpha() noexcept {
    static const double v = []() {
        if (const char* e = std::getenv("GX_OST_MAKESPAN_ALPHA"); e && *e) {
            const double x = std::atof(e);
            return std::clamp(x, 0.0, 2.0);
        }
        return 0.0;
    }();
    return v;
}

static inline uint64_t sat_add_u64(uint64_t a, uint64_t b) noexcept {
    return (b > (std::numeric_limits<uint64_t>::max() - a))
               ? std::numeric_limits<uint64_t>::max()
               : (a + b);
}

// ============================================================================================
// 1A: RssAnon-Anchored Tier-3 DDR5 Budgeting & T35HotRing Slack Sizing
// ============================================================================================
static inline bool parse_proc_kib_field(const char* path, const char* key, uint64_t& out_bytes) noexcept {
    out_bytes = 0ull;
    if (!path || !key) return false;
    std::ifstream in(path);
    if (!in.is_open()) return false;
    const size_t klen = std::strlen(key);
    std::string line;
    while (std::getline(in, line)) {
        if (line.size() >= klen && line.compare(0u, klen, key) == 0) {
            const char* p = line.c_str() + klen;
            while (*p == ' ' || *p == '\t') ++p;
            char* endp = nullptr;
            const unsigned long long kib = std::strtoull(p, &endp, 10);
            if (endp != p) {
                out_bytes = (uint64_t)kib * 1024ull;
                return true;
            }
            return false;
        }
    }
    return false;
}

static inline bool read_mem_total_bytes(uint64_t& out_bytes) noexcept {
    return parse_proc_kib_field("/proc/meminfo", "MemTotal:", out_bytes);
}

static inline bool read_self_rss_anon_bytes(uint64_t& out_bytes) noexcept {
    return parse_proc_kib_field("/proc/self/status", "RssAnon:", out_bytes);
}

struct Nv1BudgetInput {
    bool     have_mem_total       = false;
    uint64_t mem_total_bytes      = 0ull;
    bool     have_rss_anon        = false;
    uint64_t rss_anon_bytes       = 0ull;
    bool     have_mem_avail       = false;
    uint64_t mem_avail_bytes      = 0ull;
    uint64_t kv_ram_reserve_bytes = 0ull;
    double   headroom_gib         = 3.0;   // Default 3.0 GiB under NV1 (override GX_NVME_MOE_HEADROOM_GIB)
    double   os_floor_gib         = 2.5;   // Safe 2.5 GiB OS floor for T35HotRing slack (SwapDelta == 0)
    double   max_t35_gib          = 2.5;   // Max Tier-3.5 plain-anon ring cap (override GX_NVME_T35_GIB)
    uint64_t min_t35_bytes        = 256ull * kMiB;
};

struct Nv1BudgetResult {
    uint64_t ddr5_budget_bytes    = 0ull;
    uint64_t headroom_bytes       = 0ull;
    bool     used_rss_anon_anchor = false;
};

static inline Nv1BudgetResult compute_nv1_ddr5_budget(const Nv1BudgetInput& in) noexcept {
    Nv1BudgetResult r{};
    const double hr_clamped = std::clamp(in.headroom_gib, 1.0, 48.0);
    r.headroom_bytes = (uint64_t)(hr_clamped * (double)kGiB);

    if (in.have_mem_total && in.have_rss_anon && in.mem_total_bytes > 0ull) {
        r.used_rss_anon_anchor = true;
        const uint64_t deduct = sat_add_u64(
            sat_add_u64(in.rss_anon_bytes, in.kv_ram_reserve_bytes), r.headroom_bytes);
        r.ddr5_budget_bytes = (in.mem_total_bytes > deduct) ? (in.mem_total_bytes - deduct) : 0ull;
    } else if (in.have_mem_avail) {
        r.used_rss_anon_anchor = false;
        const uint64_t deduct = sat_add_u64(in.kv_ram_reserve_bytes, r.headroom_bytes);
        r.ddr5_budget_bytes = (in.mem_avail_bytes > deduct) ? (in.mem_avail_bytes - deduct) : 0ull;
    }
    return r;
}

// Size T35HotRing cleanly from remaining headroom above safe 2.0 GiB OS floor without ever
// exceeding ddr5_budget + os_headroom slack (0 B GPU-pinned, 0 swap).
static inline uint64_t compute_nv1_t35_budget(const Nv1BudgetInput& in, const Nv1BudgetResult& br,
                                              uint64_t rem_t3_bytes, uint64_t t4_bytes,
                                              bool t35_enabled) noexcept {
    if (!t35_enabled || t4_bytes == 0ull || in.max_t35_gib <= 0.0) return 0ull;
    const uint64_t os_floor = (uint64_t)(std::max(1.0, in.os_floor_gib) * (double)kGiB);
    const uint64_t max_cap  = (uint64_t)(std::clamp(in.max_t35_gib, 0.0, 2.5) * (double)kGiB);

    uint64_t safe_slack = 0ull;
    if (br.used_rss_anon_anchor) {
        const uint64_t committed = sat_add_u64(
            sat_add_u64(in.rss_anon_bytes, in.kv_ram_reserve_bytes), rem_t3_bytes);
        const uint64_t floor_need = sat_add_u64(committed, os_floor);
        const uint64_t ram_slack = (in.mem_total_bytes > floor_need) ? (in.mem_total_bytes - floor_need) : 0ull;
        const uint64_t budget_ceil = sat_add_u64(br.ddr5_budget_bytes, br.headroom_bytes);
        const uint64_t budget_need = sat_add_u64(rem_t3_bytes, os_floor);
        const uint64_t b_slack = (budget_ceil > budget_need) ? (budget_ceil - budget_need) : 0ull;
        safe_slack = std::min(ram_slack, b_slack);
    } else if (in.have_mem_avail) {
        const uint64_t need = sat_add_u64(sat_add_u64(in.kv_ram_reserve_bytes, rem_t3_bytes), os_floor);
        safe_slack = (in.mem_avail_bytes > need) ? (in.mem_avail_bytes - need) : 0ull;
    }

    const uint64_t cand = std::min(safe_slack, std::min(max_cap, t4_bytes));
    return (cand >= in.min_t35_bytes) ? cand : 0ull;
}

// ============================================================================================
// 1C: "Shadow-Under-DDR5" Makespan-Aware Tier-4 Eviction Packer
// ============================================================================================
struct ShadowCand {
    uint64_t hits  = 0ull;
    int      r     = 0;
    int      L     = 0;
    int      li    = 0;
    int      hs    = 0;
    uint64_t bytes = 0ull;
};

struct ShadowPackConfig {
    double bw_ddr5_bps  = 56.0e9;    // 56.0 GB/s practical DDR5-6000 AVX-512 read
    double bw_nvme_bps  = 13.86e9;   // 13.86 GB/s dual-GPU Crucial T710 HipFile P2P
    double lat_p2p_s    = 180.0e-6;  // 180 us TLC NAND + P2P QD=1 latency floor
    double cap_lo       = 0.80;      // Soft shadow cap ratio for est_t4_frac <= 0.20
    double cap_hi       = 1.60;      // Relaxed shadow cap ratio for est_t4_frac >= 0.50
    double frac_lo      = 0.20;
    double frac_hi      = 0.50;
};

struct ShadowPackResult {
    std::vector<ShadowCand> t4_sel[2];
    uint64_t rem_t3_bytes      = 0ull;
    uint64_t t4_bytes          = 0ull;
    double   est_t4_frac       = 0.0;
    double   cap_ratio         = 0.80;
    int      t4_layers_touched = 0;
    int      uncapped_picks    = 0;
    std::vector<double> rem_ddr5_mass;
    std::vector<double> t4_mass;
    std::vector<int>    t4_count_per_layer;
};

static inline double shadow_cap_ratio_for(double est_t4_frac, const ShadowPackConfig& cfg = ShadowPackConfig{}) noexcept {
    if (est_t4_frac <= cfg.frac_lo) return cfg.cap_lo;
    if (est_t4_frac >= cfg.frac_hi) return cfg.cap_hi;
    const double t = (est_t4_frac - cfg.frac_lo) / std::max(1e-9, cfg.frac_hi - cfg.frac_lo);
    return cfg.cap_lo + t * (cfg.cap_hi - cfg.cap_lo);
}

static inline ShadowPackResult pack_shadow_under_ddr5(
    const std::vector<ShadowCand>& cands, int nlayers, uint64_t ddr5_budget_bytes,
    uint64_t cal_tokens, const ShadowPackConfig& cfg = ShadowPackConfig{}) {
    ShadowPackResult res{};
    if (nlayers <= 0) return res;
    res.rem_ddr5_mass.assign((size_t)nlayers, 0.0);
    res.t4_mass.assign((size_t)nlayers, 0.0);
    res.t4_count_per_layer.assign((size_t)nlayers, 0);

    uint64_t total_t3_bytes = 0ull;
    std::vector<std::vector<ShadowCand>> by_layer((size_t)nlayers);
    uint64_t sum_hits = 0ull;
    for (const auto& c : cands) {
        if (c.L < 0 || c.L >= nlayers) continue;
        by_layer[(size_t)c.L].push_back(c);
        total_t3_bytes += c.bytes;
        sum_hits += c.hits;
        res.rem_ddr5_mass[(size_t)c.L] += ((double)c.hits + 0.5) * (double)c.bytes;
    }
    res.rem_t3_bytes = total_t3_bytes;
    if (total_t3_bytes <= ddr5_budget_bytes) return res;

    res.est_t4_frac = (total_t3_bytes > 0ull)
                          ? ((double)(total_t3_bytes - ddr5_budget_bytes) / (double)total_t3_bytes)
                          : 0.0;
    res.cap_ratio = shadow_cap_ratio_for(res.est_t4_frac, cfg);

    // Ensure positive token denominator even for hits-only / STRP calibration profiles.
    const double norm_tok = (cal_tokens > 0ull)
                                ? (double)cal_tokens
                                : std::max(1.0, (double)sum_hits / std::max(1.0, (double)nlayers * 8.0));

    // Sort each layer's stack ascending by hits (deterministic tie-break: r asc, li desc).
    for (int L = 0; L < nlayers; ++L) {
        auto& v = by_layer[(size_t)L];
        std::sort(v.begin(), v.end(), [](const ShadowCand& a, const ShadowCand& b) {
            if (a.hits != b.hits) return a.hits < b.hits;
            if (a.r != b.r) return a.r < b.r;
            return a.li > b.li;
        });
    }

    std::vector<size_t> ptr((size_t)nlayers, 0u);
    auto better_cand = [](double sa, const ShadowCand& a, double sb, const ShadowCand& b) noexcept {
        if (sa != sb) return sa < sb;
        if (a.L != b.L) return a.L > b.L;
        if (a.r != b.r) return a.r < b.r;
        return a.li > b.li;
    };

    while (res.rem_t3_bytes > ddr5_budget_bytes) {
        int best_cap_L = -1;
        double best_cap_sc = std::numeric_limits<double>::infinity();
        ShadowCand best_cap_c{};

        int best_any_L = -1;
        double best_any_sc = std::numeric_limits<double>::infinity();
        ShadowCand best_any_c{};

        for (int L = 0; L < nlayers; ++L) {
            const auto& v = by_layer[(size_t)L];
            if (ptr[(size_t)L] >= v.size()) continue;
            const ShadowCand& c = v[ptr[(size_t)L]];
            const double rem_m = res.rem_ddr5_mass[(size_t)L];
            const double sc = ((double)c.hits + 0.1) / std::sqrt(std::max(1.0, rem_m));

            if (best_any_L < 0 || better_cand(sc, c, best_any_sc, best_any_c)) {
                best_any_L = L;
                best_any_sc = sc;
                best_any_c = c;
            }

            const double delta_m = ((double)c.hits + 0.5) * (double)c.bytes;
            const double new_ddr5_m = std::max(0.0, rem_m - delta_m);
            const double new_t4_m   = res.t4_mass[(size_t)L] + delta_m;
            const double e_t_ddr5   = (new_ddr5_m / norm_tok) / cfg.bw_ddr5_bps;
            const double e_t_nvme   = cfg.lat_p2p_s + (new_t4_m / norm_tok) / cfg.bw_nvme_bps;
            if (e_t_nvme <= res.cap_ratio * e_t_ddr5) {
                if (best_cap_L < 0 || better_cand(sc, c, best_cap_sc, best_cap_c)) {
                    best_cap_L = L;
                    best_cap_sc = sc;
                    best_cap_c = c;
                }
            }
        }

        if (best_any_L < 0) break;
        const int pick_L = (best_cap_L >= 0) ? best_cap_L : best_any_L;
        if (best_cap_L < 0) ++res.uncapped_picks;

        const ShadowCand c = by_layer[(size_t)pick_L][ptr[(size_t)pick_L]++];
        const double delta_m = ((double)c.hits + 0.5) * (double)c.bytes;
        res.rem_ddr5_mass[(size_t)pick_L] = std::max(0.0, res.rem_ddr5_mass[(size_t)pick_L] - delta_m);
        res.t4_mass[(size_t)pick_L] += delta_m;
        if (res.t4_count_per_layer[(size_t)pick_L] == 0) ++res.t4_layers_touched;
        ++res.t4_count_per_layer[(size_t)pick_L];

        if (c.r >= 0 && c.r < 2) res.t4_sel[c.r].push_back(c);
        res.rem_t3_bytes = (res.rem_t3_bytes >= c.bytes) ? (res.rem_t3_bytes - c.bytes) : 0ull;
        res.t4_bytes += c.bytes;
    }
    return res;
}

}  // namespace nv1
}  // namespace gx
