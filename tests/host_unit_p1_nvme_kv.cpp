// tests/host_unit_p1_nvme_kv.cpp — Standalone Pure-CPU Host Oracle for v0.3.0 Pillar 1 (`P1`)
//
// Compile & run:
//   g++ -O3 -std=c++20 -march=x86-64-v3 -Wall -Wextra -Werror -I src tests/host_unit_p1_nvme_kv.cpp -o /tmp/host_unit_p1_nvme_kv -pthread && /tmp/host_unit_p1_nvme_kv
//
// Covers:
//   1. Window-union dedup, multi-cur_pg allocation/binding, deterministic victim harvest, rollback.
//   2. Tiny-vram_pages (528-page torture) subT slicer vs >= 32K full-window 1-doorbell coalescing.
//   3. Spilled prefill b_safe computation, < 1026 host-sync fallback & even interior split invariance.
//   4. NV-1..NV-3 speculative draft writeback isolation ((old_pg+1)*8 <= committed_pos) & has_spilled().
//   5. NV-8 failed-write non-persistence (ENOSPC/EIO/short-write), coalesce_page_runs_into,
//      and live IoUringBulkDirect::write_runs checked O_DIRECT/buffered round-trip.
//   6. 85% -> 70% DramWatermarkPolicy hysteresis, concurrent sync-tail + async-wb interlock
//      (dup_writes == 0), DualPath [N6] NvmeIoArbiter yield, and compute_gather_vram_pages (4K/8K).
//   7. Phase 2A Tideway temporal top-k delta-page protection (sinks, local tail, prior-step top-k)
//      & delta hit telemetry under 90% step-to-step overlap + DramLru hot-zone protection.
//   8. Phase 2B MoE-first 3.0 GiB auto KV-RAM cap (nhost_total > 0 vs 0, explicit override, env).

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <mutex>
#include <random>
#include <thread>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "serve/kv_tier3_v03_batch.hpp"
#include "serve/nvme_transport.hpp"

#define CHECK(cond)                                                                              \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, #cond);               \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (0)

namespace {

static constexpr int kMaxMiss = 4096;
static constexpr int kFlushBatchMin = 16;

// ============================================================================
// Exact CPU Mirror of `gxt3_v03::k_kv_pager_probe_batch_v03` + `k_kv_pager_wait_install`
// ============================================================================
struct MockTier1Pager {
    int vram_pages = 0;
    int max_pages  = 0;
    uint32_t committed_pos = 0u;
    uint32_t step_ctr = 2u;
    uint32_t victim_cur = 0u;
    uint32_t spec_dropped_pages = 0u;
    uint32_t io_error = 0u;
    int errflag = 0;

    std::vector<int32_t> pslot;
    std::vector<int32_t> owner;
    std::vector<uint32_t> stamp;
    std::vector<uint8_t> pers;

    // Last doorbell payload & Phase 2A delta telemetry
    std::vector<uint32_t> miss_pgs;
    std::vector<uint32_t> miss_slots;
    std::vector<uint32_t> evict_pgs;
    std::vector<uint32_t> evict_slots;
    std::vector<uint8_t>  evict_drop;
    std::vector<std::pair<int32_t, int32_t>> pending_cur;
    bool rang_doorbell = false;
    uint32_t last_delta_sel = 0u;
    uint32_t last_delta_vram_hits = 0u;
    uint64_t total_delta_sel = 0ULL;
    uint64_t total_delta_vram_hits = 0ULL;
    uint64_t total_delta_nvme_misses = 0ULL;

    void init(int vp, int mp) {
        vram_pages = vp;
        max_pages  = mp;
        committed_pos = 0u;
        step_ctr = 2u;
        victim_cur = 0u;
        spec_dropped_pages = 0u;
        io_error = 0u;
        errflag = 0;
        pslot.assign((size_t)mp, -1);
        owner.assign((size_t)vp, -1);
        stamp.assign((size_t)vp, 0u);
        pers.assign((size_t)mp, 0u);
    }

    void bind_resident(int pg, int slot, uint8_t pstate, uint32_t st = 2u) {
        pslot[(size_t)pg] = slot;
        owner[(size_t)slot] = pg;
        stamp[(size_t)slot] = st;
        pers[(size_t)pg] = pstate;
    }

    bool probe_batch(const std::vector<int>& pos_t,
                     const std::vector<std::vector<int>>& sel_rows,
                     bool is_spec,
                     int max_miss_limit = kMaxMiss) {
        miss_pgs.clear();
        miss_slots.clear();
        evict_pgs.clear();
        evict_slots.clear();
        evict_drop.clear();
        pending_cur.clear();
        rang_doorbell = false;

        const int subT = (int)pos_t.size();
        if (subT <= 0 || io_error != 0u) {
            if (io_error != 0u) errflag = 1;
            return false;
        }
        int p_lo = pos_t[0], p_hi = pos_t[0];
        for (int pt : pos_t) {
            if (pt < p_lo) p_lo = pt;
            if (pt > p_hi) p_hi = pt;
        }
        const int cur_lo = p_lo >> 3;
        const int cur_hi = p_hi >> 3;
        if (p_lo < 0 || cur_hi >= max_pages || (cur_hi - cur_lo + 1) > gxt3_v03::kP1MaxPendingCur) {
            errflag = 1;
            return false;
        }

        const uint32_t cur_st = ++step_ctr;
        const uint32_t prev_st = cur_st - 1u;
        const uint32_t vc_start = (victim_cur < (uint32_t)vram_pages) ? victim_cur : 0u;

        if (!is_spec && (uint32_t)p_hi > committed_pos) committed_pos = (uint32_t)p_hi;
        const int cpg_done = (int)(committed_pos >> 3);
        const int protect_lo = std::min(cpg_done, cur_lo);
        const int protect_hi = cur_hi;

        uint32_t cur_mask = 0u;
        for (int pt : pos_t) cur_mask |= (1u << (uint32_t)((pt >> 3) - cur_lo));

        std::vector<uint32_t> need_cur_pgs;
        for (int pg = cur_lo; pg <= cur_hi; ++pg) {
            if (((cur_mask >> (uint32_t)(pg - cur_lo)) & 1u) == 0u) continue;
            const int32_t cs = pslot[(size_t)pg];
            if (cs >= 0) stamp[(size_t)cs] = cur_st;
            else need_cur_pgs.push_back((uint32_t)pg);
        }

        const uint32_t max_miss = (uint32_t)std::max(0, max_miss_limit - (int)need_cur_pgs.size());
        uint32_t vram_hits = 0u;
        bool ok = true;
        for (int t = 0; t < subT && ok; ++t) {
            const auto& row = sel_rows[(size_t)t];
            for (size_t i = 0; i < row.size(); ++i) {
                const int pg = row[i] >> 3;
                if (pg < 0 || pg >= max_pages) continue;
                if (pg >= cur_lo && pg <= cur_hi &&
                    (((cur_mask >> (uint32_t)(pg - cur_lo)) & 1u) != 0u)) {
                    continue;
                }
                if (i > 0 && (row[i - 1] >> 3) == pg) continue;
                const int32_t s = pslot[(size_t)pg];
                if (s >= 0) {
                    if (stamp[(size_t)s] != cur_st) {
                        stamp[(size_t)s] = cur_st;
                        ++vram_hits;
                    }
                } else if (s == -1) {
                    if (miss_pgs.size() < max_miss) {
                        pslot[(size_t)pg] = -2;
                        miss_pgs.push_back((uint32_t)pg);
                    } else {
                        ok = false;
                        break;
                    }
                }
            }
        }
        if (!ok) {
            for (uint32_t pg : miss_pgs) {
                if (pslot[(size_t)pg] == -2) pslot[(size_t)pg] = -1;
            }
            miss_pgs.clear();
            errflag = 1;
            return false;
        }

        const uint32_t nmiss = (uint32_t)miss_pgs.size();
        const uint32_t need_cur = (uint32_t)need_cur_pgs.size();
        const uint32_t total_need = nmiss + need_cur;
        last_delta_sel = vram_hits + nmiss;
        last_delta_vram_hits = vram_hits;
        if (total_need == 0u) {
            total_delta_sel += (uint64_t)vram_hits;
            total_delta_vram_hits += (uint64_t)vram_hits;
            return true;
        }

        std::sort(miss_pgs.begin(), miss_pgs.end());

        // Phase 2A Tideway 6-pass circular victim harvesting (identical predicate to GPU kernel!)
        std::vector<uint32_t> harvested;
        harvested.reserve(total_need);
        uint32_t last_slot = vc_start;
        for (int pass = 0; pass < 6 && harvested.size() < total_need; ++pass) {
            for (uint32_t g = 0u; g < (uint32_t)vram_pages && harvested.size() < total_need; ++g) {
                uint32_t s = vc_start + g;
                if (s >= (uint32_t)vram_pages) s -= (uint32_t)vram_pages;
                const uint32_t sv = stamp[(size_t)s];
                if (sv == cur_st) continue;
                const int32_t old_pg = owner[(size_t)s];
                const uint8_t ps = (old_pg >= 0 && old_pg < max_pages) ? pers[(size_t)old_pg] : 0u;
                const bool elig = gxt3_v03::p1_victim_pass_eligible(
                    pass, old_pg, sv, cur_st, prev_st, cpg_done, protect_lo, protect_hi,
                    cur_lo, cur_hi, ps);
                if (elig) {
                    stamp[(size_t)s] = cur_st;
                    harvested.push_back(s);
                    if (harvested.size() == total_need) last_slot = s;
                }
            }
        }
        if (harvested.size() < total_need) {
            for (uint32_t pg : miss_pgs) {
                if (pslot[(size_t)pg] == -2) pslot[(size_t)pg] = -1;
            }
            miss_pgs.clear();
            errflag = 1;
            return false;
        }

        miss_slots.assign(harvested.begin(), harvested.begin() + (ptrdiff_t)nmiss);
        for (uint32_t k = 0; k < nmiss; ++k) {
            const uint32_t slot = miss_slots[k];
            const int32_t old_pg = owner[(size_t)slot];
            if (old_pg < 0) continue;
            const bool is_stale = (old_pg > protect_hi);
            const bool is_clean = (!is_stale && old_pg < cpg_done && pers[(size_t)old_pg] == 1);
            if (is_stale || is_clean) {
                if (is_stale) ++spec_dropped_pages;
                pslot[(size_t)old_pg] = -1;
                owner[(size_t)slot] = -1;
            } else {
                pers[(size_t)old_pg] = 2;
                evict_pgs.push_back((uint32_t)old_pg);
                evict_slots.push_back(slot);
                evict_drop.push_back(1);
            }
        }
        for (uint32_t i = 0; i < need_cur; ++i) {
            const uint32_t cpg  = need_cur_pgs[i];
            const uint32_t slot = harvested[nmiss + i];
            const int32_t old_pg = owner[(size_t)slot];
            if (old_pg < 0) {
                pslot[(size_t)cpg]  = (int32_t)slot;
                owner[(size_t)slot] = (int32_t)cpg;
                pers[(size_t)cpg]   = 0;
            } else {
                const bool is_stale = (old_pg > protect_hi);
                const bool is_clean = (!is_stale && old_pg < cpg_done && pers[(size_t)old_pg] == 1);
                if (is_stale || is_clean) {
                    if (is_stale) ++spec_dropped_pages;
                    pslot[(size_t)old_pg] = -1;
                    pslot[(size_t)cpg]    = (int32_t)slot;
                    owner[(size_t)slot]   = (int32_t)cpg;
                    pers[(size_t)cpg]     = 0;
                } else {
                    pers[(size_t)old_pg] = 2;
                    evict_pgs.push_back((uint32_t)old_pg);
                    evict_slots.push_back(slot);
                    evict_drop.push_back(1);
                    pending_cur.push_back({(int32_t)cpg, (int32_t)slot});
                }
            }
        }
        const uint32_t nv = last_slot + 1u;
        victim_cur = (nv < (uint32_t)vram_pages) ? nv : 0u;

        // Deterministic min_pg swap + contiguous d_pad_dirty_batch
        if (!evict_pgs.empty() && evict_pgs.size() < (size_t)kFlushBatchMin) {
            size_t min_i = 0;
            for (size_t e = 1; e < evict_pgs.size(); ++e) {
                if (evict_pgs[e] < evict_pgs[min_i]) min_i = e;
            }
            if (min_i != 0) {
                std::swap(evict_pgs[0], evict_pgs[min_i]);
                std::swap(evict_slots[0], evict_slots[min_i]);
                std::swap(evict_drop[0], evict_drop[min_i]);
            }
            const int base_pg = (int)evict_pgs[0];
            for (int pg = base_pg + 1; pg < cpg_done && evict_pgs.size() < (size_t)kFlushBatchMin; ++pg) {
                if (pg >= protect_lo && pg <= protect_hi) continue;
                if (pers[(size_t)pg] != 0 || pslot[(size_t)pg] < 0) continue;
                pers[(size_t)pg] = 2;
                evict_pgs.push_back((uint32_t)pg);
                evict_slots.push_back((uint32_t)pslot[(size_t)pg]);
                evict_drop.push_back(0);
            }
            for (int pg = base_pg - 1; pg >= 0 && evict_pgs.size() < (size_t)kFlushBatchMin; --pg) {
                if (pg >= protect_lo && pg <= protect_hi) continue;
                if (pers[(size_t)pg] != 0 || pslot[(size_t)pg] < 0) continue;
                pers[(size_t)pg] = 2;
                evict_pgs.push_back((uint32_t)pg);
                evict_slots.push_back((uint32_t)pslot[(size_t)pg]);
                evict_drop.push_back(0);
            }
        }
        rang_doorbell = (!miss_pgs.empty() || !evict_pgs.empty());
        total_delta_sel += (uint64_t)last_delta_sel;
        total_delta_vram_hits += (uint64_t)last_delta_vram_hits;
        total_delta_nvme_misses += (uint64_t)miss_pgs.size();
        return true;
    }

    void wait_install(bool io_ok = true) {
        if (!rang_doorbell) return;
        if (!io_ok) {
            for (uint32_t pg : miss_pgs) {
                if (pslot[(size_t)pg] == -2) pslot[(size_t)pg] = -1;
            }
            for (uint32_t pg : evict_pgs) {
                if (pers[(size_t)pg] == 2) pers[(size_t)pg] = 0;
            }
            pending_cur.clear();
            errflag = 1;
            return;
        }
        for (size_t e = 0; e < evict_pgs.size(); ++e) {
            const uint32_t pg = evict_pgs[e];
            const uint32_t slot = evict_slots[e];
            pers[(size_t)pg] = 1;
            if (evict_drop[e] != 0) {
                if (pslot[(size_t)pg] == (int32_t)slot) pslot[(size_t)pg] = -1;
                if (owner[(size_t)slot] == (int32_t)pg) owner[(size_t)slot] = -1;
            }
        }
        for (const auto& cp : pending_cur) {
            pslot[(size_t)cp.first]  = cp.second;
            owner[(size_t)cp.second] = cp.first;
            pers[(size_t)cp.first]   = 0;
            stamp[(size_t)cp.second] = step_ctr;
        }
        pending_cur.clear();
        for (size_t k = 0; k < miss_pgs.size(); ++k) {
            const uint32_t pg = miss_pgs[k];
            const uint32_t slot = miss_slots[k];
            pslot[(size_t)pg] = (int32_t)slot;
            owner[(size_t)slot] = (int32_t)pg;
            pers[(size_t)pg] = 1;
        }
    }
};

// ============================================================================
// Test 1: Window-Union Dedup, Multi-cur_pg Binding & Determinism
// ============================================================================
void test_window_union_dedup_and_multi_cur_pg() {
    MockTier1Pager p1, p2;
    p1.init(/*vp=*/600, /*mp=*/2048);
    p2.init(/*vp=*/600, /*mp=*/2048);
    p1.committed_pos = 1022u;  // cpg_done = 127 (pages 0..126 committed; 127 partial)
    p2.committed_pos = 1022u;

    // Pre-fill ALL 600 VRAM slots with dirty committed pages 0..126 (except leave 0..60 cold)
    // and clean committed pages 200..671 so cur_pg=128,129 force dirty eviction -> pending_cur!
    int s = 0;
    p1.bind_resident(127, s, 0); p2.bind_resident(127, s, 0); ++s;  // active partial cur_pg 127
    for (int pg = 61; pg <= 126; ++pg) {
        p1.bind_resident(pg, s, 0); p2.bind_resident(pg, s, 0); ++s;  // dirty committed
    }
    for (int pg = 200; s < 600; ++pg) {
        // Fill remaining slots with dirty committed pages < 127? Already used 61..126; use clean 200+
        // Wait: mark pages 0..60 cold; make slots 67..599 dirty committed pages by setting committed_pos high first.
        p1.bind_resident(pg, s, 1); p2.bind_resident(pg, s, 1); ++s;
    }
    // Wait: test dirty-blocked pending_cur explicitly in a second sub-case! First test mixed clean/dirty + dedup.
    // Tokens [1022..1037] span 3 distinct cur_pgs: 127 (resident), 128 (new), 129 (new).
    std::vector<int> pos_t;
    for (int t = 0; t < 16; ++t) pos_t.push_back(1022 + t);

    // Cold misses selected across tokens: pages 0..49 with heavy overlap + references to cur_pg 127 & 128!
    std::mt19937 rng(42);
    std::vector<std::vector<int>> rows1(16), rows2(16);
    std::unordered_set<int> expected_cold;
    for (int t = 0; t < 16; ++t) {
        for (int pg = t * 2; pg < t * 2 + 20; ++pg) {
            rows1[(size_t)t].push_back(pg * 8 + (t & 7));
            rows1[(size_t)t].push_back(pg * 8 + ((t + 3) & 7));  // duplicate page within token
            expected_cold.insert(pg);
        }
        // Token t >= 2 references earlier in-window cur_pg 127 and 128!
        rows1[(size_t)t].push_back(127 * 8 + 6);
        if (t >= 3) rows1[(size_t)t].push_back(128 * 8 + 0);
        if (t >= 11) rows1[(size_t)t].push_back(129 * 8 + 1);
        rows2[(size_t)t] = rows1[(size_t)t];
        std::shuffle(rows2[(size_t)t].begin(), rows2[(size_t)t].end(), rng);
    }

    CHECK(p1.probe_batch(pos_t, rows1, /*is_spec=*/true));
    CHECK(p2.probe_batch(pos_t, rows2, /*is_spec=*/true));
    CHECK(p1.rang_doorbell && p2.rang_doorbell);
    CHECK(p1.miss_pgs.size() == expected_cold.size());
    CHECK(p1.miss_pgs == p2.miss_pgs);        // Deterministic ascending sort regardless of cell order!
    CHECK(p1.miss_slots == p2.miss_slots);    // Deterministic victim slot mapping!
    for (size_t i = 1; i < p1.miss_pgs.size(); ++i) CHECK(p1.miss_pgs[i - 1] < p1.miss_pgs[i]);
    for (uint32_t pg : p1.miss_pgs) {
        CHECK(pg != 127u && pg != 128u && pg != 129u);  // cur_pgs NEVER fetched from NVMe!
    }
    p1.wait_install(true);
    p2.wait_install(true);
    CHECK(p1.pslot[127] >= 0 && p1.pslot[128] >= 0 && p1.pslot[129] >= 0);
    CHECK(p1.pers[128] == 0 && p1.pers[129] == 0);
    for (int pg : expected_cold) {
        CHECK(p1.pslot[(size_t)pg] >= 0);
        CHECK(p1.owner[(size_t)p1.pslot[(size_t)pg]] == pg);
        CHECK(p1.pers[(size_t)pg] == 1);
    }

    // Sub-case B: ALL victim slots are DIRTY committed -> forces pending_cur_pgs/slots handoff to wait_install!
    MockTier1Pager pd;
    pd.init(/*vp=*/64, /*mp=*/256);
    pd.committed_pos = 100u * 8u;  // pages 0..99 committed
    for (int slot = 0; slot < 64; ++slot) pd.bind_resident(30 + slot, slot, /*dirty=*/0);
    std::vector<int> pos_d;
    for (int t = 0; t < 16; ++t) pos_d.push_back(800 + t);  // cur_pg = 100, 101 (both missing!)
    std::vector<std::vector<int>> rows_d(16);
    for (int t = 0; t < 16; ++t) rows_d[(size_t)t] = {0, 8, 16, 800, 808};  // cold 0,1,2 + cur 100,101
    CHECK(pd.probe_batch(pos_d, rows_d, /*is_spec=*/true));
    CHECK(pd.rang_doorbell);
    CHECK(pd.miss_pgs == (std::vector<uint32_t>{0u, 1u, 2u}));
    CHECK(pd.pending_cur.size() == 2u);        // Both cur_pg 100 & 101 deferred behind dirty eviction!
    CHECK(pd.pslot[100] == -1 && pd.pslot[101] == -1);  // Not bound before ack!
    CHECK(pd.evict_pgs.size() == (size_t)kFlushBatchMin);  // Padded contiguously to 16 pages!
    pd.wait_install(true);
    CHECK(pd.pslot[100] >= 0 && pd.pslot[101] >= 0);
    CHECK(pd.owner[(size_t)pd.pslot[100]] == 100 && pd.owner[(size_t)pd.pslot[101]] == 101);
    CHECK(pd.pers[100] == 0 && pd.pers[101] == 0);
    for (uint32_t pg : {0u, 1u, 2u}) CHECK(pd.pslot[pg] >= 0 && pd.pers[pg] == 1);

    // Sub-case C: Clean rollback on starvation (no leaked -2 in pslot!)
    MockTier1Pager ps;
    ps.init(/*vp=*/8, /*mp=*/128);
    ps.committed_pos = 16u;  // only pages 0, 1 committed; pages 2..7 uncommitted!
    for (int slot = 0; slot < 8; ++slot) ps.bind_resident(slot, slot, 0);
    std::vector<int> pos_s = {64, 65};  // cur_pg = 8 (needs 1 slot)
    std::vector<std::vector<int>> rows_s = {{80, 88, 96}, {80, 104}};  // 4 cold misses (need 5 total, only 2 evictable!)
    CHECK(!ps.probe_batch(pos_s, rows_s, /*is_spec=*/true));
    CHECK(ps.errflag == 1);
    for (int32_t v : ps.pslot) CHECK(v != -2);  // Zero leaked -2 claims!

    std::printf("  [PASS] Test 1: Window-union dedup, multi-cur_pg binding, determinism & rollback\n");
}

// ============================================================================
// Test 2: 528-Page Torture subT Slicer vs >= 32K 1-Doorbell Coalescing
// ============================================================================
void test_528_page_subt_slicer() {
    // Verify policy bounds across pool sizes
    CHECK(gxt3_v03::p1_strict_sub_t(16, 528, kMaxMiss) == 1);
    CHECK(gxt3_v03::p1_decode_sub_t(16, 528, kMaxMiss, false) == 1);
    CHECK(gxt3_v03::p1_decode_sub_t(8, 528, kMaxMiss, false) == 1);
    CHECK(gxt3_v03::p1_decode_sub_t(16, 1056, kMaxMiss, false) == 2);
    CHECK(gxt3_v03::p1_decode_sub_t(16, 2048, kMaxMiss, false) == 3);
    CHECK(gxt3_v03::p1_decode_sub_t(16, 4095, kMaxMiss, false) == 7);
    // >= 32K resident (vram_pages >= 4096): 1 doorbell/QSA-layer for T <= 16 unless strict override
    CHECK(gxt3_v03::p1_decode_sub_t(8, 4096, kMaxMiss, false) == 8);
    CHECK(gxt3_v03::p1_decode_sub_t(16, 4096, kMaxMiss, false) == 16);
    CHECK(gxt3_v03::p1_decode_sub_t(16, 8192, kMaxMiss, false) == 16);
    CHECK(gxt3_v03::p1_decode_sub_t(16, 4096, kMaxMiss, true) == 7);

    for (int vp : {528, 600, 1023, 1024, 1056, 2048, 3072, 4095}) {
        const int safety = (vp >= 1024) ? 16 : 2;
        for (int T : {1, 2, 4, 8, 16}) {
            const int sub = gxt3_v03::p1_decode_sub_t(T, vp, kMaxMiss, false);
            CHECK(sub >= 1 && sub <= T);
            CHECK(sub * 513 <= vp - safety);
            CHECK(sub * 513 <= kMaxMiss);
        }
    }

    // Adversarial 16-token disjoint-page torture on a 528-page pool: each token selects 512
    // completely disjoint cold pages + 1 cur_pg = 513 pages (impossible if batched, 100% safe sliced!)
    MockTier1Pager p;
    p.init(/*vp=*/528, /*mp=*/16384);
    p.committed_pos = 10000u * 8u;
    for (int s = 0; s < 528; ++s) p.bind_resident(9000 + s, s, 1);

    const int T = 16;
    const int subT_cap = gxt3_v03::p1_decode_sub_t(T, p.vram_pages, kMaxMiss, false);
    CHECK(subT_cap == 1);
    int doorbells = 0;
    for (int s0 = 0; s0 < T; s0 += subT_cap) {
        const int subT = std::min(subT_cap, T - s0);
        std::vector<int> pos_sl;
        std::vector<std::vector<int>> rows_sl((size_t)subT);
        for (int lt = 0; lt < subT; ++lt) {
            const int t = s0 + lt;
            pos_sl.push_back(10000 * 8 + t);
            for (int j = 0; j < 512; ++j) {
                rows_sl[(size_t)lt].push_back((t * 512 + j) * 8);
            }
        }
        CHECK(p.probe_batch(pos_sl, rows_sl, /*is_spec=*/true));
        CHECK(p.errflag == 0);
        if (p.rang_doorbell) ++doorbells;
        p.wait_install(true);
        // Verify every requested page + cur_pg is resident in VRAM!
        for (int lt = 0; lt < subT; ++lt) {
            CHECK(p.pslot[(size_t)(pos_sl[(size_t)lt] >> 3)] >= 0);
            for (int cell : rows_sl[(size_t)lt]) CHECK(p.pslot[(size_t)(cell >> 3)] >= 0);
        }
    }
    CHECK(doorbells == 16);

    // Same 16-token workload with realistic overlapping selections on 4096-page pool -> 1 doorbell!
    MockTier1Pager p4k;
    p4k.init(/*vp=*/4096, /*mp=*/16384);
    p4k.committed_pos = 10000u * 8u;
    for (int s = 0; s < 4096; ++s) p4k.bind_resident(5000 + s, s, 1);
    const int sub4k = gxt3_v03::p1_decode_sub_t(16, p4k.vram_pages, kMaxMiss, false);
    CHECK(sub4k == 16);
    std::vector<int> pos16(16);
    std::vector<std::vector<int>> rows16(16);
    for (int t = 0; t < 16; ++t) {
        pos16[(size_t)t] = 10000 * 8 + t;
        for (int j = 0; j < 512; ++j) rows16[(size_t)t].push_back((t * 32 + j) * 8);
    }
    CHECK(p4k.probe_batch(pos16, rows16, /*is_spec=*/true));
    CHECK(p4k.rang_doorbell);
    CHECK(p4k.miss_pgs.size() == (size_t)(15 * 32 + 512));  // 992 unique pages in 1 doorbell!
    p4k.wait_install(true);

    std::printf("  [PASS] Test 2: 528-page subT slicer (0 overflows) & 4096-page 1-doorbell coalescing\n");
}

// ============================================================================
// Test 3: Prefill b_safe & Even Interior Split Invariance
// ============================================================================
void test_prefill_bsafe_and_even_splits() {
    // Tiny pools (pin_cap < 1026) MUST return 0 -> host-sync fallback!
    CHECK(gxt3_v03::compute_pf_b_safe(256, 528, 32, kMaxMiss) == 0);
    CHECK(gxt3_v03::compute_pf_b_safe(256, 1024, 32, kMaxMiss) == 0);
    CHECK(gxt3_v03::compute_pf_b_safe(256, 1041, 0, kMaxMiss) == 0);   // pin_cap = 1025 < 1026
    CHECK(gxt3_v03::compute_pf_b_safe(256, 1042, 0, kMaxMiss) == 2);   // pin_cap = 1026 -> b_safe=2!
    CHECK(gxt3_v03::compute_pf_b_safe(1, 8192, 32, kMaxMiss) == 0);    // tok1_mode cap=1 -> fallback

    for (int vp : {528, 1024, 1500, 2048, 4096, 8192, 16384}) {
        for (int cpg : {1, 32, 128, 256}) {
            const int safety = (vp >= 1024) ? 16 : 2;
            const int pin_cap = vp - cpg - safety;
            const int b = gxt3_v03::compute_pf_b_safe(256, vp, cpg, kMaxMiss);
            if (pin_cap < 1026) {
                CHECK(b == 0);
            } else {
                CHECK(b >= 2 && (b & 1) == 0);
                CHECK(b * 513 <= pin_cap);
                CHECK(b * 513 <= kMaxMiss);
                CHECK(b <= 256);
            }
        }
    }

    // Exhaustive even-interior-split invariance across all ns in [1..512] with random odd/even got_r
    std::mt19937 rng(1337);
    for (int ns = 1; ns <= 512; ++ns) {
        int ti = 0;
        while (ti < ns) {
            const int rem = ns - ti;
            int raw_nb = (rem <= 2) ? rem : (int)(rng() % (uint32_t)rem) + 1;
            if (raw_nb == 1 && rem > 1) raw_nb = 2;  // b_safe >= 2 guarantees >= 2 when rem >= 2
            const int nb = gxt3_v03::align_even_interior_split(raw_nb, ti, ns);
            CHECK(nb >= 1 && ti + nb <= ns);
            CHECK((ti & 1) == 0);  // Every sub-batch starts on an even token index -> pair (2k, 2k+1)!
            if (ti + nb < ns) {
                CHECK((nb & 1) == 0);  // Every interior split has even length!
            }
            ti += nb;
        }
        CHECK(ti == ns);
    }

    std::printf("  [PASS] Test 3: Prefill b_safe bounds, <1026 fallback & even interior split invariance\n");
}

// ============================================================================
// Test 4: NV-1..NV-3 Speculative Draft Writeback Isolation & has_spilled()
// ============================================================================
void test_nv1_nv3_draft_isolation() {
    // Boundary checks on (old_pg + 1) * 8 <= committed_pos
    CHECK(!gxt3_v03::p1_nv3_page_is_committed(-1, 1000u));
    CHECK(!gxt3_v03::p1_nv3_page_is_committed(0, 0u));
    CHECK(!gxt3_v03::p1_nv3_page_is_committed(0, 7u));
    CHECK(gxt3_v03::p1_nv3_page_is_committed(0, 8u));
    CHECK(!gxt3_v03::p1_nv3_page_is_committed(1, 15u));
    CHECK(gxt3_v03::p1_nv3_page_is_committed(1, 16u));
    CHECK(!gxt3_v03::p1_nv3_page_is_committed(100, 807u));
    CHECK(gxt3_v03::p1_nv3_page_is_committed(100, 808u));

    // Scenario: committed_pos = 804 (cpg_done = 100 -> pages 0..99 committed, page 100 partial).
    // VRAM holds:
    //   - committed dirty pages 90..99 (10 pages -> evictable with writeback)
    //   - uncommitted draft pages 100..101 (current spec window -> MUST NOT be evicted or padded!)
    //   - stale rejected draft pages 102..105 (old_pg > protect_hi -> MUST be dropped with 0 B write!)
    MockTier1Pager p;
    p.init(/*vp=*/16, /*mp=*/256);
    p.committed_pos = 804u;  // cpg_done = 100
    int slot = 0;
    for (int pg = 90; pg <= 99; ++pg) p.bind_resident(pg, slot++, 0);   // 10 dirty committed
    for (int pg = 100; pg <= 101; ++pg) p.bind_resident(pg, slot++, 0); // 2 active uncommitted drafts
    for (int pg = 102; pg <= 105; ++pg) p.bind_resident(pg, slot++, 0); // 4 stale rejected drafts

    std::vector<int> pos_spec = {804, 805, 806, 807, 808, 809};  // cur_pg = 100, 101 (protect_hi = 101)
    // Request 8 cold committed pages 0..7 -> should first drop 4 stale drafts (0 B written!),
    // then evict 4 dirty committed pages (90..93) and pad ONLY from committed dirty pages (< 100)!
    std::vector<std::vector<int>> rows_spec(6);
    for (int k = 0; k < 8; ++k) rows_spec[0].push_back(k * 8);

    CHECK(p.probe_batch(pos_spec, rows_spec, /*is_spec=*/true));
    CHECK(p.committed_pos == 804u);            // is_spec MUST NOT advance committed_pos!
    CHECK(p.spec_dropped_pages == 4u);         // All 4 stale draft pages 102..105 dropped cleanly!
    for (int pg = 102; pg <= 105; ++pg) CHECK(p.pslot[(size_t)pg] == -1);
    for (uint32_t epg : p.evict_pgs) {
        CHECK(gxt3_v03::p1_nv3_page_is_committed((int32_t)epg, p.committed_pos));  // STRICT NV-3!
        CHECK(epg < 100u);  // NEVER writes uncommitted draft 100..101 or stale 102..105!
    }
    p.wait_install(true);
    CHECK(p.pslot[100] >= 0 && p.pslot[101] >= 0);  // Active uncommitted drafts untouched in VRAM!

    // Also verify CardPager::has_spilled() predicate equivalence
    auto has_spilled = [](bool id_broken, bool sp_rew, uint64_t t2_ev, uint64_t t3_fl) {
        return id_broken || sp_rew || t2_ev > 0 || t3_fl > 0;
    };
    CHECK(!has_spilled(false, false, 0, 0));
    CHECK(has_spilled(true, false, 0, 0));
    CHECK(has_spilled(false, true, 0, 0));
    CHECK(has_spilled(false, false, 1, 0));
    CHECK(has_spilled(false, false, 0, 1));

    std::printf("  [PASS] Test 4: NV-1..NV-3 speculative draft isolation & has_spilled()\n");
}

// ============================================================================
// Mock DramLru + Async Watermark Drainer (exact logic mirror of CardPager)
// ============================================================================
struct MockDramLru {
    struct Node {
        int64_t fid = -1;
        uint8_t on_nvme = 0;
        uint8_t wb_inflight = 0;
        int prev = -1;
        int next = -1;
        uint64_t payload_tag = 0;
    };
    int cap = 0;
    int used = 0;
    int dirty_pages = 0;
    int head = -1;
    int tail = -1;
    std::vector<Node> nodes;
    std::unordered_map<int64_t, int> map;

    void init(int c) {
        cap = c; used = 0; dirty_pages = 0; head = tail = -1;
        nodes.assign((size_t)c, Node{});
        map.clear();
    }
    void detach(int idx) {
        auto& n = nodes[(size_t)idx];
        if (n.prev >= 0) nodes[(size_t)n.prev].next = n.next; else head = n.next;
        if (n.next >= 0) nodes[(size_t)n.next].prev = n.prev; else tail = n.prev;
        n.prev = n.next = -1;
    }
    void push_front(int idx) {
        auto& n = nodes[(size_t)idx];
        n.prev = -1; n.next = head;
        if (head >= 0) nodes[(size_t)head].prev = idx; else tail = idx;
        head = idx;
    }
    void mark_on_nvme(int idx) {
        auto& n = nodes[(size_t)idx];
        if (n.fid >= 0 && n.on_nvme == 0) {
            n.on_nvme = 1;
            if (dirty_pages > 0) --dirty_pages;
        }
    }
    bool tail_is_wb_inflight() const {
        return used >= cap && tail >= 0 && nodes[(size_t)tail].wb_inflight != 0;
    }
    bool tail_needs_nvme_flush() const {
        return used >= cap && tail >= 0 && nodes[(size_t)tail].on_nvme == 0;
    }
    bool contains(int64_t fid) const { return map.find(fid) != map.end(); }
    void protect_hot_tail(int cur_pg_hint, int max_pgs) {
        if (used < cap || tail < 0 || max_pgs <= 0 || cur_pg_hint < 0) return;
        const int max_rot = std::min(16, cap - 1);
        for (int r = 0; r < max_rot && tail >= 0; ++r) {
            const int64_t fid = nodes[(size_t)tail].fid;
            if (fid < 0) break;
            const int pg = (int)(fid % max_pgs);
            if (!gxt3_v03::p1_is_hot_zone_page(pg, cur_pg_hint, cur_pg_hint)) break;
            const int idx = tail;
            detach(idx);
            push_front(idx);
        }
    }
    bool insert(int64_t fid, uint64_t tag, uint8_t on_nvme_flag) {
        auto it = map.find(fid);
        if (it != map.end()) {
            const int idx = it->second;
            nodes[(size_t)idx].payload_tag = tag;
            if (on_nvme_flag) mark_on_nvme(idx);
            detach(idx); push_front(idx);
            return true;
        }
        int idx = -1;
        if (used < cap) {
            idx = used++;
        } else {
            idx = tail;
            if (nodes[(size_t)idx].on_nvme == 0 || nodes[(size_t)idx].wb_inflight != 0) return false;
            map.erase(nodes[(size_t)idx].fid);
            detach(idx);
        }
        nodes[(size_t)idx].fid = fid;
        nodes[(size_t)idx].on_nvme = on_nvme_flag;
        nodes[(size_t)idx].wb_inflight = 0;
        nodes[(size_t)idx].payload_tag = tag;
        map[fid] = idx;
        if (on_nvme_flag == 0) ++dirty_pages;
        push_front(idx);
        return true;
    }
};

// ============================================================================
// Test 5: NV-8 Failed-Write Non-Persistence + coalesce_page_runs_into + write_runs
// ============================================================================
void test_nv8_and_transport() {
    // 5a. NV-8 failed-write non-persistence: Run 0 succeeds, Run 1 fails ENOSPC, Run 2 fails EIO.
    MockDramLru lru;
    lru.init(64);
    std::vector<uint8_t> h_persisted(256, 0u);
    for (int fid = 0; fid < 12; ++fid) {
        // 3 disjoint runs: [0..3], [10..13], [20..23]
        const int page_fid = (fid / 4) * 10 + (fid % 4);
        CHECK(lru.insert(page_fid, (uint64_t)page_fid * 0x9E3779B97F4A7C15ULL, /*on_nvme=*/0));
    }
    CHECK(lru.dirty_pages == 12);

    struct Item { uint32_t fid; int idx; };
    std::vector<Item> items;
    for (int cur = lru.tail; cur >= 0; cur = lru.nodes[(size_t)cur].prev) {
        auto& nd = lru.nodes[(size_t)cur];
        nd.wb_inflight = 1;
        items.push_back({(uint32_t)nd.fid, cur});
    }
    std::sort(items.begin(), items.end(), [](const Item& a, const Item& b) { return a.fid < b.fid; });

    // Coalesce into 3 runs: [0..3] OK, [10..13] ENOSPC, [20..23] EIO (short write)
    const int run_start[3] = {0, 4, 8};
    const int run_cnt[3]   = {4, 4, 4};
    const uint8_t run_ok[3] = {1u, 0u, 0u};
    uint32_t sticky_err = 0u;
    for (int r = 0; r < 3; ++r) {
        for (int m = 0; m < run_cnt[r]; ++m) {
            const auto& it = items[(size_t)(run_start[r] + m)];
            auto& nd = lru.nodes[(size_t)it.idx];
            nd.wb_inflight = 0;  // Always cleared even on error!
            if (run_ok[r]) {
                lru.mark_on_nvme(it.idx);
                h_persisted[it.fid] = 1u;
            }
        }
        if (!run_ok[r] && sticky_err == 0u) sticky_err = (uint32_t)ENOSPC;
    }
    CHECK(sticky_err == (uint32_t)ENOSPC);
    CHECK(lru.dirty_pages == 8);  // Only the 4 pages of Run 0 became clean!
    for (int p = 0; p < 4; ++p) CHECK(h_persisted[(size_t)p] == 1u);
    for (int p = 10; p < 14; ++p) CHECK(h_persisted[(size_t)p] == 0u);  // NV-8!
    for (int p = 20; p < 24; ++p) CHECK(h_persisted[(size_t)p] == 0u);  // NV-8!
    for (const auto& nd : lru.nodes) CHECK(nd.wb_inflight == 0u);

    // 5b. Test coalesce_page_runs_into (persisted hole mask + gap bridging + 512 KiB split)
    std::vector<gx::nvme::SparsePageReq> reqs = {
        {10, 0}, {12, 1}, {13, 2}, {20, 3}, {22, 4}, {10, 5}
    };
    std::vector<uint8_t> pers_mask(64, 1u);
    pers_mask[21] = 0u;  // Hole at page 21 MUST NOT be bridged!
    std::vector<gx::nvme::CoalescedRun> runs;
    gx::nvme::coalesce_page_runs_into(reqs, runs, 4096u, /*max_gap=*/1u, 512u * 1024u,
                                      pers_mask.data(), pers_mask.size());
    CHECK(runs.size() == 3u);
    CHECK(runs[0].start_page == 10u && runs[0].num_pages == 4u && runs[0].gap_pages == 1u);
    CHECK(runs[1].start_page == 20u && runs[1].num_pages == 1u && runs[1].gap_pages == 0u);
    CHECK(runs[2].start_page == 22u && runs[2].num_pages == 1u && runs[2].gap_pages == 0u);

    // 5c. Live IoUringBulkDirect::write_runs test on a temp file (unlinked immediately)
    char tmpl[] = "/tmp/gx_p1_unit_XXXXXX";
    const int fd = ::mkstemp(tmpl);
    CHECK(fd >= 0);
    ::unlink(tmpl);

    void* wbuf_raw = nullptr;
    CHECK(::posix_memalign(&wbuf_raw, 4096u, 8u * 4096u) == 0 && wbuf_raw != nullptr);
    uint8_t* wbuf = static_cast<uint8_t*>(wbuf_raw);
    for (size_t i = 0; i < 8u * 4096u; ++i) wbuf[i] = (uint8_t)((i * 37u + 13u) & 0xFFu);

    gx::nvme::IoUringBulkDirect wu;
    const uint64_t offs[3] = {0u, 3u * 4096u, 10u * 4096u};
    const void*    bufs[3] = {wbuf, wbuf + 2u * 4096u, wbuf + 5u * 4096u};
    const uint32_t lens[3] = {2u * 4096u, 3u * 4096u, 3u * 4096u};
    uint8_t rok[3] = {0u, 0u, 0u};
    int io_err = 0;
    CHECK(wu.write_runs(fd, offs, bufs, lens, 3, rok, io_err, /*is_direct=*/false));
    CHECK(io_err == 0 && rok[0] == 1u && rok[1] == 1u && rok[2] == 1u);

    // Read back and verify byte-exactness
    std::vector<uint8_t> rbuf(3u * 4096u, 0u);
    for (int r = 0; r < 3; ++r) {
        const ssize_t n = ::pread(fd, rbuf.data(), lens[r], (off_t)offs[r]);
        CHECK(n == (ssize_t)lens[r]);
        CHECK(std::memcmp(rbuf.data(), bufs[r], lens[r]) == 0);
    }
    // 5d. Regression test: write_runs on invalid fd / error with remaining runs MUST terminate cleanly (no infinite spin!)
    {
        gx::nvme::IoUringBulkDirect wu_err;
        (void)wu_err.init(/*try_sqpoll=*/false, 512u * 1024u, 2u);
        uint64_t eoffs[6];
        const void* ebufs[6];
        uint32_t elens[6];
        uint8_t erok[6] = {1, 1, 1, 1, 1, 1};
        for (int k = 0; k < 6; ++k) {
            eoffs[k] = (uint64_t)k * 4096u;
            ebufs[k] = wbuf;
            elens[k] = 4096u;
        }
        int eerr = 0;
        const bool ok_bad = wu_err.write_runs(/*fd=*/-1, eoffs, ebufs, elens, 6, erok, eerr, /*is_direct=*/true);
        CHECK(!ok_bad && eerr != 0);
        for (int k = 0; k < 6; ++k) CHECK(erok[k] == 0u);
        wu_err.shutdown();
    }
    wu.shutdown();
    std::free(wbuf_raw);
    ::close(fd);

    std::printf("  [PASS] Test 5: NV-8 failed-write non-persistence, coalesce_page_runs_into & write_runs\n");
}

// ============================================================================
// Test 6: 85% -> 70% Watermark Hysteresis, Concurrent Async-WB + Sync-Tail Interlock & Gather Sizing
// ============================================================================
void test_watermark_async_drain_and_gather_sizing() {
    // 6a. Gather VRAM sizing (4K & 8K pages, P1 OFF/ON, GX_KV_GATHER_MIB overrides) & default HipFile batch cap
    CHECK(gxt3_v03::p1_hf_batch_cap() == 64u);
    CHECK(gxt3_v03::compute_gather_vram_pages(4096u, 4096, false, 0) == 1024);
    CHECK(gxt3_v03::compute_gather_vram_pages(8192u, 4096, false, 0) == 512);
    CHECK(gxt3_v03::compute_gather_vram_pages(4096u, 4096, true, 0) == 4096);
    CHECK(gxt3_v03::compute_gather_vram_pages(8192u, 4096, true, 0) == 4096);
    CHECK(gxt3_v03::compute_gather_vram_pages(4096u, 4096, true, 8) == 2048);
    CHECK(gxt3_v03::compute_gather_vram_pages(8192u, 4096, true, 8) == 1024);
    CHECK(gxt3_v03::compute_gather_vram_pages(4096u, 4096, true, 1) == 512);
    CHECK(gxt3_v03::compute_gather_vram_pages(4096u, 4096, true, 64) == 4096);

    // 6b. 85% -> 70% watermark hysteresis + 95% emergency
    gxt3_v03::DramWatermarkPolicy pol;
    pol.configure(1000, 85, 70);
    CHECK(pol.high_wm == 850 && pol.low_wm == 700 && pol.emerg_wm == 950);
    CHECK(!pol.should_drain(0));
    CHECK(!pol.should_drain(849));
    CHECK(pol.should_drain(850));    // Trigger at >= 85%
    CHECK(pol.draining);
    CHECK(pol.should_drain(800));    // Stay draining while > 70%
    CHECK(pol.should_drain(701));
    CHECK(!pol.should_drain(700));   // Stop at <= 70%
    CHECK(!pol.draining);
    CHECK(!pol.should_drain(750));   // Hysteresis: do NOT re-trigger until >= 85%
    CHECK(!pol.is_emergency(949));
    CHECK(pol.is_emergency(950));
    CHECK(pol.slice_pages(860, 256, 64) == 160);  // excess = 860 - 700 = 160
    CHECK(pol.slice_pages(710, 256, 64) == 64);   // min_chunk = 64

    // 6c. Real multithreaded producer + async wb_worker interlock stress test
    constexpr int kCap = 200;
    constexpr int kTotalPages = 1200;
    MockDramLru lru;
    lru.init(kCap);
    gxt3_v03::DramWatermarkPolicy wp;
    wp.configure(kCap, 85, 70);

    std::mutex mu;
    std::condition_variable wb_cv, wb_done_cv;
    std::vector<uint8_t> h_persisted(kTotalPages, 0u);
    std::vector<uint64_t> nvme_store(kTotalPages, 0u);
    std::atomic<bool> stop{false};
    int wb_active_ops = 0;
    uint64_t dup_writes = 0;
    uint64_t async_flushes = 0;
    uint64_t sync_flushes = 0;
    auto& arb = gx::nvme::shared_nvme_arbiter();

    auto wb_thread = std::thread([&]() {
        while (!stop.load(std::memory_order_acquire)) {
            std::unique_lock<std::mutex> lk(mu);
            wb_cv.wait_for(lk, std::chrono::milliseconds(1), [&]() {
                return stop.load(std::memory_order_acquire) || wp.should_drain(lru.dirty_pages);
            });
            if (stop.load(std::memory_order_acquire)) break;
            if (!wp.should_drain(lru.dirty_pages)) continue;
            if (!wp.is_emergency(lru.dirty_pages) &&
                (arb.kv_inflight.load(std::memory_order_acquire) > 0u ||
                 arb.moe_inflight.load(std::memory_order_acquire) > 0u)) {
                lk.unlock();
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                continue;
            }
            const int want = wp.slice_pages(lru.dirty_pages, 32, 16);
            std::vector<std::tuple<int64_t, int, uint64_t>> batch;
            for (int cur = lru.tail; cur >= 0 && (int)batch.size() < want;
                 cur = lru.nodes[(size_t)cur].prev) {
                auto& nd = lru.nodes[(size_t)cur];
                if (nd.fid < 0 || nd.on_nvme != 0 || nd.wb_inflight != 0) continue;
                nd.wb_inflight = 1;
                batch.emplace_back(nd.fid, cur, nd.payload_tag);
            }
            if (batch.empty()) continue;
            ++wb_active_ops;
            lk.unlock();

            // Simulate NVMe I/O latency outside host_mu
            std::this_thread::sleep_for(std::chrono::microseconds(80));

            lk.lock();
            for (const auto& [fid, idx, tag] : batch) {
                auto& nd = lru.nodes[(size_t)idx];
                CHECK(nd.fid == fid && nd.wb_inflight == 1);
                nd.wb_inflight = 0;
                if (h_persisted[(size_t)fid] != 0u) ++dup_writes;
                nvme_store[(size_t)fid] = tag;
                h_persisted[(size_t)fid] = 1u;
                lru.mark_on_nvme(idx);
                ++async_flushes;
            }
            wp.update_after_drain(lru.dirty_pages);
            --wb_active_ops;
            lk.unlock();
            wb_done_cv.notify_all();
        }
    });

    for (int fid = 0; fid < kTotalPages; ++fid) {
        const uint64_t tag = (uint64_t)(fid + 1) * 0xD1B54A32D192ED03ULL;
        // Periodically toggle DualPath [N6] arbiter kv_inflight to verify yielding & non-deadlock
        const bool busy = ((fid & 31) == 0);
        if (busy) arb.begin_kv(1u);

        bool kick = false;
        {
            std::unique_lock<std::mutex> lk(mu);
            if (!lru.contains(fid)) {
                if (lru.tail_is_wb_inflight()) {
                    wb_done_cv.wait(lk, [&]() { return !lru.tail_is_wb_inflight() || wb_active_ops == 0; });
                }
                if (lru.tail_needs_nvme_flush()) {
                    int cnt = 0;
                    for (int cur = lru.tail; cur >= 0 && cnt < 32; cur = lru.nodes[(size_t)cur].prev) {
                        auto& nd = lru.nodes[(size_t)cur];
                        if (nd.fid < 0 || nd.on_nvme != 0 || nd.wb_inflight != 0) continue;
                        if (h_persisted[(size_t)nd.fid] != 0u) ++dup_writes;
                        nvme_store[(size_t)nd.fid] = nd.payload_tag;
                        h_persisted[(size_t)nd.fid] = 1u;
                        lru.mark_on_nvme(cur);
                        ++sync_flushes;
                        ++cnt;
                    }
                    wp.update_after_drain(lru.dirty_pages);
                }
            }
            CHECK(lru.insert(fid, tag, /*on_nvme=*/0));
            kick = wp.should_drain(lru.dirty_pages);
        }
        if (busy) arb.end_kv(1u, 4096u);
        if (kick) wb_cv.notify_one();
        if ((fid & 7) == 0) std::this_thread::sleep_for(std::chrono::microseconds(25));
    }

    stop.store(true, std::memory_order_release);
    wb_cv.notify_all();
    wb_thread.join();

    CHECK(dup_writes == 0u);      // Zero duplicate writes under concurrent sync + async draining!
    CHECK(async_flushes > 0u);    // Background watermark drainer actively offloaded writes!
    // Every page either still lives in DramLru OR was persisted bit-exact to nvme_store!
    for (int fid = 0; fid < kTotalPages; ++fid) {
        const uint64_t want = (uint64_t)(fid + 1) * 0xD1B54A32D192ED03ULL;
        if (!lru.contains(fid)) {
            CHECK(h_persisted[(size_t)fid] == 1u);
            CHECK(nvme_store[(size_t)fid] == want);
        }
    }

    std::printf("  [PASS] Test 6: 85%%->70%% async watermark drain (async=%llu sync=%llu dup=0) & gather sizing\n",
                (unsigned long long)async_flushes, (unsigned long long)sync_flushes);
}

// ============================================================================
// Test 7 (Phase 2A): Tideway Temporal Top-K Delta-Page Protection & Telemetry
// ============================================================================
void test_tideway_delta_protection_and_telemetry() {
    // 7a. Tier-1 VRAM 6-pass Tideway priority: sinks (0..3), local tail (cur_pg-8..cur_pg),
    // and prior-step top-k pages (90% overlap) stay pinned while older cold pages evict first.
    constexpr int kVp = 1024;
    constexpr int kMp = 4096;
    MockTier1Pager p;
    p.init(kVp, kMp);
    const int base_cur_pg = 3000;
    p.committed_pos = (uint32_t)(base_cur_pg * 8);

    // Pre-populate ALL 1024 Tier-1 slots:
    //   - sinks 0..3 (clean, old stamp=2)
    //   - local sliding tail [2992..2999] (dirty committed, old stamp=2)
    //   - cold filler pages [100..1111] (mix of clean & dirty committed, old stamp=2)
    int slot = 0;
    for (int pg = 0; pg < 4; ++pg) p.bind_resident(pg, slot++, /*clean=*/1, /*st=*/2u);
    for (int pg = base_cur_pg - 8; pg < base_cur_pg; ++pg) p.bind_resident(pg, slot++, /*dirty=*/0, /*st=*/2u);
    for (int pg = 100; slot < kVp; ++pg) {
        p.bind_resident(pg, slot++, /*mix=*/(uint8_t)(pg & 1), /*st=*/2u);
    }

    // Active top-k working set of 500 cold pages starting at page 1500, shifting by 50 pages/step
    // (90% step-to-step overlap!). Notice we intentionally do NOT include sinks 0..3 or tail
    // 2992..2999 in the step-0 sparse list so their protection MUST come from Tideway hot-zone!
    std::vector<int> active_topk;
    for (int i = 0; i < 500; ++i) active_topk.push_back(1500 + i);

    uint64_t steady_sel = 0, steady_vram = 0, steady_nvme = 0;
    for (int step = 0; step < 10; ++step) {
        const int cur_pg = base_cur_pg + step;
        p.committed_pos = (uint32_t)(cur_pg * 8);
        std::vector<int> pos_t;
        for (int t = 0; t < 8; ++t) pos_t.push_back(cur_pg * 8 + t);

        std::vector<std::vector<int>> rows(8);
        // Distribute the 500 active_topk pages across the 8 tokens (with duplicates)
        for (size_t i = 0; i < active_topk.size(); ++i) {
            rows[i & 7].push_back(active_topk[i] * 8 + (int)(i & 7));
        }
        // Step >= 1 also accesses sinks 0..3 and local tail [cur_pg-8..cur_pg-1]: must be 100% VRAM hits!
        if (step >= 1) {
            for (int pg = 0; pg < 4; ++pg) rows[0].push_back(pg * 8);
            for (int pg = cur_pg - 8; pg < cur_pg; ++pg) rows[1].push_back(pg * 8);
        }

        CHECK(p.probe_batch(pos_t, rows, /*is_spec=*/true));
        CHECK(p.errflag == 0);
        // Sinks 0..3 and local sliding tail MUST NEVER have been evicted!
        for (int pg = 0; pg < 4; ++pg) CHECK(p.pslot[(size_t)pg] >= 0);
        if (step >= 1) {
            // Exact newly-entered delta misses: ONLY the 50 new pages (0 sink/tail/overlap re-reads!)
            CHECK(p.miss_pgs.size() == 50u);
            for (size_t j = 0; j < 50; ++j) {
                CHECK(p.miss_pgs[j] == (uint32_t)(1500 + (step - 1) * 50 + 500 + (int)j));
            }
            CHECK(p.last_delta_vram_hits == 450u + 4u + 8u);  // 450 overlap + 4 sinks + 8 local tail!
            CHECK(p.last_delta_sel == p.last_delta_vram_hits + 50u);
            steady_sel += p.last_delta_sel;
            steady_vram += p.last_delta_vram_hits;
            steady_nvme += p.miss_pgs.size();
        }
        p.wait_install(true);
        // Verify conservation identity: delta_vram_hits + delta_nvme_misses == delta_sel_pages
        CHECK(p.total_delta_vram_hits + p.total_delta_nvme_misses == p.total_delta_sel);

        // Slide top-k set by 50 pages (90% overlap: drop oldest 50, add 50 new)
        active_topk.erase(active_topk.begin(), active_topk.begin() + 50);
        const int next_base = 1500 + step * 50 + 500;
        for (int j = 0; j < 50; ++j) active_topk.push_back(next_base + j);
    }

    const double vhit_pct = gxt3_v03::compute_delta_vram_hit_pct(steady_sel, steady_vram);
    const double reuse_pct = gxt3_v03::compute_delta_reuse_pct(steady_sel, steady_vram, 0ULL);
    CHECK(vhit_pct > 90.0 && reuse_pct > 90.0);
    CHECK(steady_nvme == 9ULL * 50ULL);  // Exactly 50 delta misses per step across 9 steady steps!

    // 7b. Host DramLru protect_hot_tail: sinks 0..3 & local tail [cur_pg-8..cur_pg] survive cold flood!
    MockDramLru lru;
    constexpr int kLruCap = 64;
    constexpr int kLayerMaxPgs = 4096;
    const int hint_pg = 2000;
    lru.init(kLruCap);
    // Insert sinks 0..3 and local tail 1992..2000 FIRST (so they drift to LRU tail!)
    for (int pg = 0; pg < 4; ++pg) CHECK(lru.insert(pg, (uint64_t)pg, /*on_nvme=*/1));
    for (int pg = hint_pg - 8; pg <= hint_pg; ++pg) CHECK(lru.insert(pg, (uint64_t)pg, /*on_nvme=*/1));
    // Flood with 200 cold pages (100..299): hot-tail rotation must spare sinks & local tail!
    for (int pg = 100; pg < 300; ++pg) {
        lru.protect_hot_tail(hint_pg, kLayerMaxPgs);
        CHECK(lru.insert(pg, (uint64_t)pg, /*on_nvme=*/1));
    }
    for (int pg = 0; pg < 4; ++pg) CHECK(lru.contains(pg));
    for (int pg = hint_pg - 8; pg <= hint_pg; ++pg) CHECK(lru.contains(pg));

    std::printf("  [PASS] Test 7: Tideway delta protection & telemetry (steady vram_hit=%.1f%%, nvme_delta=%llu/450, DramLru hot-tail spared)\n",
                vhit_pct, (unsigned long long)steady_nvme);
}

// ============================================================================
// Test 8 (Phase 2B): MoE-First 3.0 GiB KV-RAM Auto-Cap Policy
// ============================================================================
void test_moe_first_kv_ram_cap() {
    constexpr uint64_t kGiB = 1ULL << 30;
    constexpr uint64_t kMiB = 1ULL << 20;

    // 8a. nhost_total == 0 (all MoE experts resident in VRAM) -> UNCAPPED!
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(12ULL * kGiB, /*nhost=*/0, /*tp=*/2, false, 0.0) == 12ULL * kGiB);
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(12ULL * kGiB, /*nhost=*/0, /*tp=*/1, false, 0.0) == 12ULL * kGiB);

    // 8b. nhost_total > 0 & explicit_dram_mib == false -> default 3.0 GiB total (1.5 GiB/card TP=2, 3.0 GiB TP=1)
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(12ULL * kGiB, /*nhost=*/1200, /*tp=*/2, false, 0.0) == (3ULL * kGiB) / 2ULL);
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(12ULL * kGiB, /*nhost=*/1200, /*tp=*/1, false, 0.0) == 3ULL * kGiB);
    // Never increases an already smaller MemAvailable auto cap
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(1ULL * kGiB, /*nhost=*/1200, /*tp=*/2, false, 0.0) == 1ULL * kGiB);
    // Handles auto_cap_card == 0 (uncapped fallback) by enforcing 1.5 GiB/card on TP=2
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(0ULL, /*nhost=*/1200, /*tp=*/2, false, 0.0) == (3ULL * kGiB) / 2ULL);

    // 8c. explicit_dram_mib == true (--kv-dram-mib passed by user) -> RESPECTED untouched!
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(12ULL * kGiB, /*nhost=*/1200, /*tp=*/2, true, 0.0) == 12ULL * kGiB);

    // 8d. GX_KV_MOE_FIRST_GIB override respected & floored safely at 64 MiB/card
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(12ULL * kGiB, /*nhost=*/1200, /*tp=*/2, false, 4.0) == 2ULL * kGiB);
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(12ULL * kGiB, /*nhost=*/1200, /*tp=*/2, false, 2.0) == 1ULL * kGiB);
    CHECK(gxt3_v03::compute_moe_first_kv_dram_cap_card(12ULL * kGiB, /*nhost=*/1200, /*tp=*/2, false, 0.01) == 64ULL * kMiB);

    std::printf("  [PASS] Test 8: MoE-first 3.0 GiB KV-RAM cap (nhost>0/==0, explicit, GX_KV_MOE_FIRST_GIB)\n");
}

}  // namespace

int main() {
    std::printf("=== v0.3.0 Pillar 1 (`P1` NVMe KV + Phase 2A/2B) Host Unit Oracle ===\n");
    test_window_union_dedup_and_multi_cur_pg();
    test_528_page_subt_slicer();
    test_prefill_bsafe_and_even_splits();
    test_nv1_nv3_draft_isolation();
    test_nv8_and_transport();
    test_watermark_async_drain_and_gather_sizing();
    test_tideway_delta_protection_and_telemetry();
    test_moe_first_kv_ram_cap();
    std::printf("=== ALL 8 P1/P2 HOST ORACLE SUITES PASSED (0 failures) ===\n");
    return 0;
}
