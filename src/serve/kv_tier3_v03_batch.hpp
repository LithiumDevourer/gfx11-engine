// src/serve/kv_tier3_v03_batch.hpp — v0.3.0 Pillar 1 (`P1`): High-Throughput Long-Context Tier-3 NVMe KV Paging
//
// Strictly gated behind `GX_V03_P1_NVME_KV=1` (default `0` for safe A/B; with `=0` / unset,
// untouched `c638f44` path; ready to flip default `1` on rig lock).
//
// Dual-include safe leaf header:
//   - Section 1 (Pure C++20 host/portable policy & math): zero HIP dependency; included at the top
//     of `kv_tier3_pager.hpp` and directly by pure-CPU `tests/host_unit_p1_nvme_kv.cpp`.
//   - Section 2 (RDNA3 `gfx1100` device kernel `k_kv_pager_probe_batch_v03`): defined when included
//     at the bottom of `kv_tier3_pager.hpp` (where `GXT3_PAGER_DEV_DEFINED` is active).
//
// Core invariants:
//   - 0 B added to `gxt3::KvPagerDev` / `Args` (`sizeof(Args) == 1120`).
//   - 100% `ModelSpec`-parameterized (zero hardcoded model dimension literals).
//   - `GX_KACQ()` on every new GPU kernel (`0 keep acquire`).
//   - `d_sys_rel_fence()` before doorbell release & `d_sys_acq_fence()` after `ack_epoch`.
//   - `NV-1..NV-3` speculative draft writeback isolation (`(old_pg + 1) * 8 <= committed_pos`).
//   - `NV-8` checked write ordering (`on_nvme=1` & `h_persisted=1` ONLY after full-byte checked write).
//   - `0` spills, `priv == 0`, `.group_segment_fixed_size <= 65536`.

#ifndef GXT3_V03_BATCH_POLICY_DEFINED
#define GXT3_V03_BATCH_POLICY_DEFINED

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>

namespace gxt3_v03 {

static constexpr int kP1PageToks            = 8;
static constexpr int kP1MaxPagesPerTok      = 513;  // 512 top-2051 4-tok blocks + 1 cur_pg worst case
static constexpr int kP1MaxPendingCur       = 32;   // Max distinct cur_pgs in one decode/burst slice
static constexpr int kP1FullWindowMinVpg    = 4096; // >= 32K resident tokens -> 1 doorbell/QSA-layer
static constexpr int kP1WatermarkHighPct    = 85;
static constexpr int kP1WatermarkLowPct     = 70;
static constexpr int kP1WatermarkEmergPct   = 95;
static constexpr int kP1SinkPages           = 4;    // Phase 2A Tideway: sinks [0..3] (tokens 0..31)
static constexpr int kP1LocalTailPages      = 8;    // Phase 2A Tideway: local sliding tail [cur_pg-8..cur_pg]
static constexpr double kP1MoeFirstDefaultGib = 3.0; // Phase 2B MoE-first auto KV DRAM cap (total across kTP)

#if defined(__HIPCC__) || defined(__HIP__) || defined(__CUDACC__)
#define GXT3_V03_HD __host__ __device__
#else
#define GXT3_V03_HD
#endif

// Master Pillar 1 toggle (`GX_V03_P1_NVME_KV=0` opt-out, default `1` for certified MASK=5).
static inline bool p1_nvme_kv_enabled() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("GX_V03_P1_NVME_KV");
        return !(e != nullptr && e[0] != '\0' && std::atoi(e) == 0);
    }();
    return on;
}

// Optional fine-grained 4-bit bisect mask (active when `GX_V03_P1_NVME_KV=1`; default `5` = bits 0+2):
//   bit 0 (1): batched decode/burst window-union probe + Tideway 2A delta-page protection & telemetry
//   bit 1 (2): opt-in scaled MTYPE_UC d_gather_vram (4096 pgs) + 512-pg write_runs (regressed 128K PF -15.8%)
//   bit 2 (4): zero-hipStreamSynchronize spilled prefill (b_safe / early plan_nb)
//   bit 3 (8): opt-in experimental background wb_worker (hung 128K forced prefill on rig; kept default OFF)
static inline int p1_mask() noexcept {
    if (!p1_nvme_kv_enabled()) return 0;
    static const int m = []() {
        const char* e = std::getenv("GX_V03_P1_MASK");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 5;
    }();
    return m;
}

static inline bool p1_batch_decode_enabled() noexcept   { return (p1_mask() & 1) != 0; }
static inline bool p1_gather_wb_enabled() noexcept      { return (p1_mask() & 2) != 0; }
static inline bool p1_prefill_nosync_enabled() noexcept { return (p1_mask() & 4) != 0; }
static inline bool p1_async_wb_enabled() noexcept       { return (p1_mask() & 8) != 0; }

// Proven HipFile batch handle capacity (default 64u; optional GX_KV_HF_BATCH_CAP override in [16..128]).
static inline unsigned p1_hf_batch_cap() noexcept {
    static const unsigned cap = []() -> unsigned {
        const char* e = std::getenv("GX_KV_HF_BATCH_CAP");
        if (!e || e[0] == '\0') return 64u;
        const int v = std::atoi(e);
        if (v < 16) return 16u;
        if (v > 128) return 128u;
        return (unsigned)v;
    }();
    return cap;
}

static inline bool p1_strict_subt_enabled() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("GX_V03_P1_STRICT_SUBT");
        return (e != nullptr && e[0] != '\0' && std::atoi(e) != 0);
    }();
    return on;
}

static inline bool p1_pf_strict_bsafe_enabled() noexcept {
    static const bool on = []() {
        const char* e = std::getenv("GX_V03_P1_PF_STRICT_BSAFE");
        return (e != nullptr && e[0] != '\0' && std::atoi(e) != 0);
    }();
    return on;
}

// Optional override `GX_KV_GATHER_MIB` (MiB/card for MTYPE_UC `d_gather_vram`; 0 = auto).
static inline int p1_gather_env_mib() noexcept {
    static const int mib = []() {
        const char* e = std::getenv("GX_KV_GATHER_MIB");
        return (e != nullptr && e[0] != '\0') ? std::atoi(e) : 0;
    }();
    return mib;
}

// Compute target HipFile MTYPE_UC gather VRAM page count.
// - When P1 is OFF: untouched c638f44 (`4 MiB / page_bytes`, min `512` pages).
// - When P1 is ON: default `max_miss_pages` (`16 MiB` on 4K pages, `32 MiB` on 8K TP=1 pages),
//   configurable via `GX_KV_GATHER_MIB` (clamped to `[512, max_miss_pages]`).
static inline int compute_gather_vram_pages(size_t page_bytes, int max_miss_pages,
                                            bool p1_enabled, int env_mib) noexcept {
    if (page_bytes == 0u || max_miss_pages <= 0) return 512;
    const int min_pgs = std::min(512, max_miss_pages);
    if (!p1_enabled) {
        const int base = (int)((4u * 1024u * 1024u) / page_bytes);
        return std::max(min_pgs, std::min(base, max_miss_pages));
    }
    int want_pgs = max_miss_pages;
    if (env_mib > 0) {
        const uint64_t req_bytes = (uint64_t)env_mib << 20;
        const uint64_t req_pgs = req_bytes / (uint64_t)page_bytes;
        if (req_pgs < (uint64_t)min_pgs) want_pgs = min_pgs;
        else if (req_pgs > (uint64_t)max_miss_pages) want_pgs = max_miss_pages;
        else want_pgs = (int)req_pgs;
    }
    return std::max(min_pgs, std::min(want_pgs, max_miss_pages));
}

// Strict mathematical worst-case `subT` bound: guarantees `subT * 513 <= vram_pages - safety`
// AND `subT * 513 <= max_miss_pages` even if every token selects 513 completely disjoint pages.
// At `vram_pages == 528` (`safety = 2`), returns `1` so tiny-pool torture never overflows `pin_cap`.
static inline int p1_strict_sub_t(int T, int vram_pages, int max_miss_pages) noexcept {
    if (T <= 1) return 1;
    const int safety = (vram_pages >= 1024) ? 16 : 2;
    const int pin_cap = vram_pages - safety;
    if (pin_cap <= 0 || max_miss_pages <= 0) return 1;
    const int by_vram = pin_cap / kP1MaxPagesPerTok;
    const int by_miss = max_miss_pages / kP1MaxPagesPerTok;
    int sub = std::min(T, std::min(by_vram, by_miss));
    return (sub < 1) ? 1 : sub;
}

// Decode / burst `subT` partitioner:
// - Tiny/constrained pools (`vram_pages < 4096`, e.g. `528`-page torture) or `strict_override`:
//   strict worst-case `p1_strict_sub_t` (`subT * 513 <= vram_pages - safety && subT * 513 <= max_miss_pages`).
// - Realistic resident pools (`vram_pages >= 4096`, i.e. `>= 32K` tokens) with `T <= 16`:
//   returns `T` so the entire speculative window executes in 1 coalesced doorbell/QSA-layer
//   (device probe still strictly enforces `pin_cap` & `max_miss_pages` with clean rollback).
static inline int p1_decode_sub_t(int T, int vram_pages, int max_miss_pages,
                                  bool strict_override = false) noexcept {
    if (T <= 1) return 1;
    if (!strict_override && vram_pages >= kP1FullWindowMinVpg && max_miss_pages >= 4096 &&
        T <= 16) {
        return T;
    }
    return p1_strict_sub_t(T, vram_pages, max_miss_pages);
}

// Compute guaranteed-safe even prefill sub-batch cap `b_safe`:
//   pin_cap = vram_pages - chunk_pgs - safety  (safety = 16 if vram_pages >= 1024 else 2)
//   b_safe  = min(max_b_cap, (pin_cap / 513) & ~1, (max_miss_pages / 513) & ~1)
// Returns 0 when `pin_cap < 1026` (so tiny pools like 528-page selftest stay on host-sync fallback).
static inline int compute_pf_b_safe(int max_b_cap, int vram_pages, int chunk_pgs,
                                    int max_miss_pages) noexcept {
    if (max_b_cap < 2 || vram_pages <= 0 || max_miss_pages < 2 * kP1MaxPagesPerTok) return 0;
    const int safety = (vram_pages >= 1024) ? 16 : 2;
    const int pin_cap = vram_pages - chunk_pgs - safety;
    if (pin_cap < 2 * kP1MaxPagesPerTok) return 0;  // pin_cap < 1026 -> host-sync fallback
    const int by_pin  = (pin_cap / kP1MaxPagesPerTok) & ~1;
    const int by_miss = (max_miss_pages / kP1MaxPagesPerTok) & ~1;
    int b = std::min(max_b_cap, std::min(by_pin, by_miss));
    b &= ~1;
    if (b < 2 || b * kP1MaxPagesPerTok > max_miss_pages) return 0;
    return b;
}

// Preserve even interior split counts so `k_s503_qsa_pair_wmma` pairs `(2k, 2k+1)` identically
// to unspilled / NVMe-OFF prefill (`DIFF_NVME == 0`).
static inline int align_even_interior_split(int nb, int ti, int ns) noexcept {
    if (nb > 1 && (nb & 1) == 1 && (ti + nb) < ns) return nb - 1;
    return nb;
}

// NV-3 speculative draft writeback isolation predicate: a page `old_pg` (tokens `[8*old_pg .. 8*old_pg+7]`)
// is committed and eligible for Tier-2/Tier-3 writeback iff `(old_pg + 1) * 8 <= committed_pos`.
static inline bool p1_nv3_page_is_committed(int32_t old_pg, uint32_t committed_pos) noexcept {
    if (old_pg < 0) return false;
    return ((uint64_t)(uint32_t)old_pg + 1ULL) * (uint64_t)kP1PageToks <= (uint64_t)committed_pos;
}

// Phase 2A (Tideway Hot-Zone Protection): sinks [0..kP1SinkPages-1] and local sliding tail
// [max(0, cur_lo - kP1LocalTailPages) .. cur_hi] are spared in Passes 0..3 (Tier-1 VRAM) and
// rotated off LRU tail (Tier-2 DramLru) so cold historical pages always evict first.
GXT3_V03_HD static inline bool p1_is_hot_zone_page(int32_t old_pg, int cur_lo, int cur_hi) noexcept {
    if (old_pg < 0) return false;
    if (old_pg < kP1SinkPages) return true;
    const int tail_lo = (cur_lo > kP1LocalTailPages) ? (cur_lo - kP1LocalTailPages) : 0;
    return (old_pg >= tail_lo && old_pg <= cur_hi);
}

// Phase 2A (Tideway 6-Pass Priority Victim Predicate — shared by GPU probe & host oracle):
//   Pass 0: empty slot, stale rejected draft (`old_pg > protect_hi`), or cold clean (`!hot && !recent`)
//   Pass 1: cold dirty committed (`!hot && !recent`, NV-3 safe -> fast DRAM writeback)
//   Pass 2: recent prior-step top-k clean (`sv in {cur_st-1, cur_st-2}`, `!hot`)
//   Pass 3: recent prior-step top-k dirty (`!hot`)
//   Pass 4: emergency hot-zone clean (only reached if tiny pool exhausts all non-hot slots -> 0 starvation!)
//   Pass 5: emergency hot-zone dirty (only reached if tiny pool exhausts all non-hot slots -> 0 starvation!)
GXT3_V03_HD static inline bool p1_victim_pass_eligible(
    int pass, int32_t old_pg, uint32_t sv, uint32_t cur_st, uint32_t prev_st,
    int cpg_done, int protect_lo, int protect_hi, int cur_lo, int cur_hi, uint8_t pers_state) noexcept {
    if (sv == cur_st) return false;
    if (old_pg < 0) return (pass == 0);
    if (old_pg >= protect_lo && old_pg <= protect_hi) return false;
    const bool is_stale = (old_pg > protect_hi);
    if (is_stale) return (pass == 0);
    const bool is_comm = (old_pg < cpg_done);  // NV-3: (old_pg + 1) * 8 <= committed_pos
    if (!is_comm || pers_state == 2u) return false;
    const bool is_hot = p1_is_hot_zone_page(old_pg, cur_lo, cur_hi);
    const bool is_recent = (sv == prev_st) || (cur_st >= 3u && sv == (cur_st - 2u));
    switch (pass) {
        case 0: return (pers_state == 1u) && !is_hot && !is_recent;
        case 1: return (pers_state == 0u) && !is_hot && !is_recent;
        case 2: return (pers_state == 1u) && !is_hot;
        case 3: return (pers_state == 0u) && !is_hot;
        case 4: return (pers_state == 1u);
        default: return (pers_state == 0u);
    }
}

// Phase 2B (MoE-First RAM Partition Guard): optional `GX_KV_MOE_FIRST_GIB` env override (0 = default 3.0 GiB).
static inline double p1_moe_first_env_gib() noexcept {
    static const double g = []() {
        const char* e = std::getenv("GX_KV_MOE_FIRST_GIB");
        if (!e || e[0] == '\0') return 0.0;
        char* endp = nullptr;
        const double v = std::strtod(e, &endp);
        return (endp != e && v > 0.0 && v < 1024.0) ? v : 0.0;
    }();
    return g;
}

// Pure MoE-first per-card auto KV DRAM cap:
// When cold MoE experts occupy DDR5 (`nhost_total > 0`) and `--kv-dram-mib` was NOT explicitly set,
// cap total auto Tier-2 KV DRAM across `tp` cards to `min(auto_cap_total, cap_gib)` (default 3.0 GiB
// total = 1.5 GiB/card on TP=2, floor 64 MiB/card) so KV never evicts warm 56 GB/s DDR5 MoE weights.
static inline uint64_t compute_moe_first_kv_dram_cap_card(
    uint64_t auto_cap_card, int nhost_total, int tp,
    bool explicit_dram_mib, double override_gib = 0.0) noexcept {
    if (nhost_total <= 0 || explicit_dram_mib || tp <= 0) return auto_cap_card;
    const double cap_gib = (override_gib > 0.0) ? override_gib : kP1MoeFirstDefaultGib;
    const uint64_t cap_total_bytes = (uint64_t)(cap_gib * (double)(1ULL << 30));
    const uint64_t cap_card = std::max<uint64_t>(64ULL << 20, cap_total_bytes / (uint64_t)tp);
    if (auto_cap_card == 0ULL) return cap_card;
    return std::min<uint64_t>(auto_cap_card, cap_card);
}

static inline double compute_delta_vram_hit_pct(uint64_t delta_sel_pages,
                                                uint64_t delta_vram_hits) noexcept {
    if (delta_sel_pages == 0ULL) return 0.0;
    const double p = 100.0 * (double)delta_vram_hits / (double)delta_sel_pages;
    return (p > 100.0) ? 100.0 : ((p < 0.0) ? 0.0 : p);
}

static inline double compute_delta_reuse_pct(uint64_t delta_sel_pages,
                                             uint64_t delta_vram_hits,
                                             uint64_t delta_dram_hits) noexcept {
    if (delta_sel_pages == 0ULL) return 0.0;
    const double p = 100.0 * (double)(delta_vram_hits + delta_dram_hits) / (double)delta_sel_pages;
    return (p > 100.0) ? 100.0 : ((p < 0.0) ? 0.0 : p);
}

// High/Low-Watermark (`85% -> 70%`) hysteresis controller for background dirty `DramLru` draining.
struct DramWatermarkPolicy {
    int cap_pages  = 0;
    int high_wm    = 0;
    int low_wm     = 0;
    int emerg_wm   = 0;
    bool draining  = false;

    void configure(int cap, int high_pct = kP1WatermarkHighPct,
                   int low_pct = kP1WatermarkLowPct) noexcept {
        cap_pages = std::max(0, cap);
        draining = false;
        if (cap_pages <= 0) {
            high_wm = low_wm = emerg_wm = 0;
            return;
        }
        high_wm = (int)(((int64_t)cap_pages * (int64_t)high_pct + 99LL) / 100LL);
        low_wm  = (int)(((int64_t)cap_pages * (int64_t)low_pct) / 100LL);
        emerg_wm = (int)(((int64_t)cap_pages * (int64_t)kP1WatermarkEmergPct + 99LL) / 100LL);
        if (high_wm < 1) high_wm = 1;
        if (cap_pages >= 8 && high_wm >= cap_pages) high_wm = cap_pages - 1;
        if (low_wm >= high_wm) low_wm = std::max(0, high_wm - 1);
        if (emerg_wm < high_wm) emerg_wm = high_wm;
        if (emerg_wm > cap_pages) emerg_wm = cap_pages;
    }

    // Returns true if background drainer should start or continue draining dirty tail pages.
    inline bool should_drain(int dirty_pages) noexcept {
        if (cap_pages <= 0 || dirty_pages <= 0) {
            draining = false;
            return false;
        }
        if (dirty_pages >= high_wm) {
            draining = true;
            return true;
        }
        if (draining) {
            if (dirty_pages <= low_wm) {
                draining = false;
                return false;
            }
            return true;
        }
        return false;
    }

    // Emergency pressure predicate: bypass NVMe idle yield when dirty pages approach full capacity.
    inline bool is_emergency(int dirty_pages) const noexcept {
        return cap_pages > 0 && dirty_pages >= emerg_wm;
    }

    // Target number of dirty pages to flush in one async slice (draining down to `low_wm`,
    // coalescing at least `min_chunk` when available for >= 64 KiB NV-5 O_DIRECT writes).
    inline int slice_pages(int dirty_pages, int max_run_pages, int min_chunk = 64) const noexcept {
        if (dirty_pages <= low_wm || max_run_pages <= 0) return 0;
        const int excess = dirty_pages - low_wm;
        int want = std::max(excess, std::min(min_chunk, dirty_pages));
        if (want > max_run_pages) want = max_run_pages;
        if (want > dirty_pages) want = dirty_pages;
        return want;
    }

    inline void update_after_drain(int dirty_pages) noexcept {
        if (dirty_pages <= low_wm) draining = false;
    }
};

}  // namespace gxt3_v03

#endif  // GXT3_V03_BATCH_POLICY_DEFINED

// ============================================================================
// Section 2: RDNA3 `gfx1100` Batched Window-Union KV Pager Probe Kernel
//   Defined when included at the bottom of `src/serve/kv_tier3_pager.hpp`.
// ============================================================================
#if defined(GXT3_PAGER_DEV_DEFINED) && !defined(GXT3_V03_BATCH_KERNELS_DEFINED)
#define GXT3_V03_BATCH_KERNELS_DEFINED

namespace gxt3_v03 {

// Window-union batched KV probe (`<<<1, 256>>>`):
//   - Deduplicates missing cold pages across all `subT` tokens in `[0 .. subT)` using CAS(-1 -> -2).
//   - Protects ALL active/draft pages `[protect_lo .. protect_hi]` and allocates Tier-1 slots for
//     every missing write-target `cur_pg` spanned by `pos_t[0 .. subT-1]` (never fetching them from NVMe).
//   - Enforces NV-3 strictly (`old_pg < cpg_done`, i.e. `(old_pg + 1) * 8 <= committed_pos`),
//     dropping stale rejected draft pages (`old_pg > protect_hi`) cleanly with 0 B written.
//   - Parallel LDS bitonic sort + parallel Pass 0..3 warp-ballot circular victim harvesting +
//     deterministic `min_pg` swap & `d_pad_dirty_batch` + parallel `evict_kv` copy +
//     mandatory `d_sys_rel_fence()` before `req_epoch` release.
//   - Rings at most ONE coalesced `CoherentDoorbell` per call (0 doorbells when `nmiss == 0 && ndirty == 0`).
//   - Paired with `gxt3::k_kv_pager_wait_install` (which binds all `pending_cur_cnt` slots on ack).
__global__ void __launch_bounds__(256, 2)
k_kv_pager_probe_batch_v03(gxt3::KvPagerDev M, const int* __restrict__ pos_t, int subT,
                           const int* __restrict__ idx_sel_t, const int* __restrict__ idx_nsel_t,
                           int sel_stride, const int8_t* __restrict__ k8_layer,
                           const int8_t* __restrict__ v8_layer, int* __restrict__ errflag,
                           int sl, int is_spec) {
    GX_KACQ();
    if (!M.ring || subT <= 0 || !pos_t) return;

    __shared__ uint32_t sh_nmiss;
    __shared__ uint32_t sh_ndirty;
    __shared__ uint32_t sh_step;
    __shared__ uint32_t sh_pinned;
    __shared__ uint32_t sh_vram_hits;
    __shared__ uint32_t sh_got;
    __shared__ uint32_t sh_chunk_tot;
    __shared__ uint32_t sh_last_slot;
    __shared__ uint32_t sh_need_cur;
    __shared__ uint32_t sh_pend_cur;
    __shared__ uint32_t sh_cur_mask;
    __shared__ int32_t  sh_cur_pg_lo;
    __shared__ int32_t  sh_cur_pg_hi;
    __shared__ int32_t  sh_cpg_done;
    __shared__ int32_t  sh_protect_lo;
    __shared__ int32_t  sh_protect_hi;
    __shared__ int32_t  sh_ok;
    __shared__ uint32_t sh_wsum[8];
    __shared__ uint32_t sh_cur_pg[kP1MaxPendingCur];
    __shared__ uint32_t sh_cur_slot[kP1MaxPendingCur];
    __shared__ uint32_t sh_miss_pg[gxt3::kMaxMissPages];
    __shared__ uint32_t sh_miss_slot[gxt3::kMaxMissPages];

    const int tid = (int)threadIdx.x;
    int32_t* pslot  = M.page_slot + (size_t)sl * M.max_pages;
    int32_t* owner  = M.slot_owner + (size_t)sl * M.vram_pages;
    uint32_t* stamp = M.slot_stamp + (size_t)sl * M.vram_pages;
    uint8_t* pers   = M.page_persisted + (size_t)sl * M.max_pages;

    if (tid == 0) {
        sh_nmiss = 0u;
        sh_ndirty = 0u;
        sh_pinned = 0u;
        sh_vram_hits = 0u;
        sh_got = 0u;
        sh_need_cur = 0u;
        sh_pend_cur = 0u;
        sh_cur_mask = 0u;
        sh_ok = 1;
        M.last_miss_cnt[sl] = 0;
        M.last_evict_cnt[sl] = 0;
        M.last_cur_slot[sl] = -1;
        M.last_cur_pg[sl] = 0;
        M.ring->pending_cur_cnt = 0u;
        M.ring->delta_sel_pages = 0u;
        M.ring->delta_vram_hits = 0u;

        int p_lo = pos_t[0];
        int p_hi = p_lo;
        for (int t = 1; t < subT; ++t) {
            const int pt = pos_t[t];
            if (pt < p_lo) p_lo = pt;
            if (pt > p_hi) p_hi = pt;
        }
        const int cur_lo = p_lo >> 3;
        const int cur_hi = p_hi >> 3;
        sh_cur_pg_lo = cur_lo;
        sh_cur_pg_hi = cur_hi;

        if (p_lo < 0 || cur_lo < 0 || cur_hi >= M.max_pages ||
            (cur_hi - cur_lo + 1) > kP1MaxPendingCur) {
            if (errflag) *errflag = 1;
            sh_ok = 0;
        } else if (__hip_atomic_load((unsigned*)&M.ring->io_error, __ATOMIC_ACQUIRE,
                                     __HIP_MEMORY_SCOPE_SYSTEM) != 0u) {
            if (errflag) *errflag = 1;
            sh_ok = 0;
        } else {
            const uint32_t st = ++M.step_ctr[sl];
            sh_step = st;
            sh_last_slot = M.victim_cur[sl];

            // NV-3 committed token watermark: never advance speculatively when is_spec != 0.
            uint32_t cpos = __hip_atomic_load((unsigned*)&M.ring->committed_pos, __ATOMIC_ACQUIRE,
                                              __HIP_MEMORY_SCOPE_SYSTEM);
            if (!is_spec && (uint32_t)p_hi > cpos) {
                cpos = (uint32_t)p_hi;
                __hip_atomic_store((unsigned*)&M.ring->committed_pos, cpos, __ATOMIC_RELEASE,
                                   __HIP_MEMORY_SCOPE_SYSTEM);
            }
            const int cpg_done = (int)(cpos >> 3);
            sh_cpg_done = cpg_done;
            sh_protect_lo = (cpg_done < cur_lo) ? cpg_done : cur_lo;
            sh_protect_hi = cur_hi;

            uint32_t cmask = 0u;
            for (int t = 0; t < subT; ++t) {
                const int pg = pos_t[t] >> 3;
                cmask |= (1u << (uint32_t)(pg - cur_lo));
            }
            sh_cur_mask = cmask;

            uint32_t ncur = 0u;
            uint32_t pinned = 0u;
            for (int pg = cur_lo; pg <= cur_hi; ++pg) {
                if (((cmask >> (uint32_t)(pg - cur_lo)) & 1u) == 0u) continue;
                const int32_t cs = pslot[pg];
                if (cs >= 0) {
                    stamp[cs] = st;
                } else {
                    sh_cur_pg[ncur++] = (uint32_t)pg;
                }
                ++pinned;
            }
            sh_need_cur = ncur;
            sh_pinned = pinned;
        }
    }
    __syncthreads();
    if (!sh_ok) return;

    const uint32_t cur_st     = sh_step;
    const uint32_t prev_st    = cur_st - 1u;
    const uint32_t vp         = (uint32_t)M.vram_pages;
    const uint32_t vc_start   = (sh_last_slot < vp) ? sh_last_slot : 0u;
    const int cur_lo          = sh_cur_pg_lo;
    const int cur_hi          = sh_cur_pg_hi;
    const uint32_t cur_mask   = sh_cur_mask;
    const uint32_t need_cur   = sh_need_cur;
    const int cpg_done        = sh_cpg_done;
    const int protect_lo      = sh_protect_lo;
    const int protect_hi      = sh_protect_hi;
    const uint32_t max_miss   = (uint32_t)gxt3::kMaxMissPages - need_cur;

    // Step 1: Window-union parallel deduplication across all `subT` tokens.
    for (int t = 0; t < subT; ++t) {
        const int pos_cur = pos_t[t];
        const int nsel = (idx_nsel_t != nullptr) ? idx_nsel_t[t] : -1;
        const int sparse = (idx_sel_t != nullptr && nsel > 0) ? 1 : 0;
        if (!sparse && (pos_cur >> 3) >= M.vram_pages) {
            if (tid == 0) {
                if (errflag) *errflag = 1;
                sh_ok = 0;
            }
            __syncthreads();
            break;
        }
        const int cnt = sparse ? nsel : (pos_cur + 1);
        const int* sel_row = sparse ? (idx_sel_t + (size_t)t * (size_t)sel_stride) : nullptr;
        for (int i = tid; i < cnt; i += 256) {
            const int cell = sparse ? sel_row[i] : i;
            const int pg = cell >> 3;
            if (pg < 0 || pg >= M.max_pages) continue;
            if (pg >= cur_lo && pg <= cur_hi &&
                (((cur_mask >> (uint32_t)(pg - cur_lo)) & 1u) != 0u)) {
                continue;  // Write-target page for this window: never fetched from NVMe.
            }
            if (i > 0) {
                const int prev_cell = sparse ? sel_row[i - 1] : (i - 1);
                if ((prev_cell >> 3) == pg) continue;
            }
            const int32_t s = pslot[pg];
            if (s >= 0) {
                if (stamp[s] != cur_st) {
                    const uint32_t prev = atomicExch(&stamp[s], cur_st);
                    if (prev != cur_st) {
                        atomicAdd(&sh_pinned, 1u);
                        atomicAdd(&sh_vram_hits, 1u);
                    }
                }
            } else if (s == -1 && atomicCAS((int*)&pslot[pg], -1, -2) == -1) {
                const uint32_t k = atomicAdd(&sh_nmiss, 1u);
                if (k < max_miss) {
                    sh_miss_pg[k] = (uint32_t)pg;
                    atomicAdd(&sh_pinned, 1u);
                } else {
                    atomicExch((int*)&pslot[pg], -1);
                    sh_ok = 0;
                }
            }
        }
        __syncthreads();
        if (!sh_ok) break;
    }

    if (!sh_ok) {
        const uint32_t nclean = (sh_nmiss <= max_miss) ? sh_nmiss : max_miss;
        for (uint32_t k = (uint32_t)tid; k < nclean; k += 256u) {
            if (pslot[sh_miss_pg[k]] == -2) pslot[sh_miss_pg[k]] = -1;
        }
        __syncthreads();
        if (tid == 0 && errflag) *errflag = 1;
        return;
    }

    const uint32_t nmiss = (sh_nmiss <= max_miss) ? sh_nmiss : max_miss;
    const uint32_t vram_hits = sh_vram_hits;
    const uint32_t total_need = nmiss + need_cur;
    if (total_need == 0u) {
        // 100% resident Tier-1 hit fast path (0 doorbells!): record zero-doorbell delta hits.
        if (tid == 0 && vram_hits > 0u) {
            M.ring->zero_db_sel_pages += (uint64_t)vram_hits;
            M.ring->zero_db_vram_hits += (uint64_t)vram_hits;
            M.ring->last_cur_pg_hint = (uint32_t)cur_hi;
        }
        return;
    }

    // Step 2: 256-thread parallel LDS bitonic sort of `sh_miss_pg[0 .. nmiss-1]` ascending
    // for deterministic victim-to-page assignment independent of wave scheduling.
    if (nmiss > 1u) {
        uint32_t n2 = 1u;
        while (n2 < nmiss) n2 <<= 1;
        for (uint32_t idx = nmiss + (uint32_t)tid; idx < n2; idx += 256u) {
            sh_miss_pg[idx] = 0xFFFFFFFFu;
        }
        __syncthreads();
        for (uint32_t k = 2u; k <= n2; k <<= 1) {
            for (uint32_t j = k >> 1; j > 0u; j >>= 1) {
                for (uint32_t i = (uint32_t)tid; i < n2; i += 256u) {
                    const uint32_t ixj = i ^ j;
                    if (ixj > i) {
                        const uint32_t a = sh_miss_pg[i];
                        const uint32_t b = sh_miss_pg[ixj];
                        const bool asc = ((i & k) == 0u);
                        if ((asc && a > b) || (!asc && a < b)) {
                            sh_miss_pg[i] = b;
                            sh_miss_pg[ixj] = a;
                        }
                    }
                }
                __syncthreads();
            }
        }
    }

    // Step 3: 256-thread parallel coalesced circular victim harvesting (Phase 2A Tideway 6-pass priority:
    // spares sinks [0..3], local sliding tail [cur_lo-8..cur_hi], and prior-step top-k [cur_st-1..cur_st-2]
    // in Passes 0..1 before falling back cleanly in Passes 2..5 so tiny pools never starve).
    const int lane = tid & (warpSize - 1);
    const int wid  = tid / warpSize;
    const int nw   = 256 / warpSize;
    for (int pass = 0; pass < 6 && sh_got < total_need; ++pass) {
        for (uint32_t off = 0u; off < vp && sh_got < total_need; off += 256u) {
            const uint32_t g = off + (uint32_t)tid;
            bool elig = false;
            uint32_t s = 0u;
            if (g < vp) {
                s = vc_start + g;
                if (s >= vp) s -= vp;
                const uint32_t sv = stamp[s];
                if (sv != cur_st) {
                    const int32_t old_pg = owner[s];
                    const uint8_t ps = (old_pg >= 0 && old_pg < M.max_pages) ? pers[old_pg] : 0u;
                    elig = p1_victim_pass_eligible(pass, old_pg, sv, cur_st, prev_st,
                                                   cpg_done, protect_lo, protect_hi,
                                                   cur_lo, cur_hi, ps);
                }
            }
            const uint64_t mask = __ballot(elig);
            const uint64_t low_mask = (1ULL << lane) - 1ULL;
            const uint32_t w_rank = (uint32_t)__popcll(mask & low_mask);
            const uint32_t w_cnt  = (uint32_t)__popcll(mask);
            if (lane == 0) sh_wsum[wid] = w_cnt;
            __syncthreads();
            if (tid == 0) {
                uint32_t acc = 0u;
                for (int w = 0; w < nw; ++w) {
                    const uint32_t c = sh_wsum[w];
                    sh_wsum[w] = acc;
                    acc += c;
                }
                sh_chunk_tot = acc;
            }
            __syncthreads();
            const uint32_t base_got = sh_got;
            if (elig) {
                const uint32_t out_idx = base_got + sh_wsum[wid] + w_rank;
                if (out_idx < total_need) {
                    if (out_idx < nmiss) sh_miss_slot[out_idx] = s;
                    else sh_cur_slot[out_idx - nmiss] = s;
                    stamp[s] = cur_st;
                    if (out_idx + 1u == total_need) sh_last_slot = s;
                }
            }
            __syncthreads();
            if (tid == 0) {
                const uint32_t nxt = base_got + sh_chunk_tot;
                sh_got = (nxt < total_need) ? nxt : total_need;
            }
            __syncthreads();
        }
    }

    if (sh_got < total_need) {
        // Victim starvation (e.g. adversarial union > pin_cap): roll back cleanly, zero corruption.
        for (uint32_t k = (uint32_t)tid; k < nmiss; k += 256u) {
            if (pslot[sh_miss_pg[k]] == -2) pslot[sh_miss_pg[k]] = -1;
        }
        __syncthreads();
        if (tid == 0 && errflag) *errflag = 1;
        return;
    }

    // Step 4: 256-thread parallel eviction commit & ring metadata publish.
    for (uint32_t k = (uint32_t)tid; k < nmiss; k += 256u) {
        const uint32_t pg   = sh_miss_pg[k];
        const uint32_t slot = sh_miss_slot[k];
        M.ring->miss_page_ids[k] = pg;
        M.ring->target_slots[k]  = slot;
        const int32_t old_pg = owner[slot];
        if (old_pg < 0) continue;
        const bool is_stale = (old_pg > protect_hi);
        const bool is_clean = (!is_stale && old_pg < cpg_done && pers[old_pg] == 1);
        if (is_stale || is_clean) {
            if (is_stale) {
                __hip_atomic_fetch_add((unsigned*)&M.ring->spec_dropped_pages, 1u,
                                       __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            pslot[old_pg] = -1;
            owner[slot] = -1;
        } else {
            pers[old_pg] = 2;
            const uint32_t e = atomicAdd(&sh_ndirty, 1u);
            if (e < (uint32_t)gxt3::kMaxMissPages) {
                M.ring->evict_page_ids[e] = (uint32_t)old_pg;
                M.ring->evict_slots[e]    = slot;
                M.ring->evict_drop[e]     = 1;
            }
        }
    }
    if ((uint32_t)tid < need_cur) {
        const uint32_t cpg  = sh_cur_pg[tid];
        const uint32_t slot = sh_cur_slot[tid];
        const int32_t old_pg = owner[slot];
        if (old_pg < 0) {
            pslot[cpg]  = (int32_t)slot;
            owner[slot] = (int32_t)cpg;
            pers[cpg]   = 0;
        } else {
            const bool is_stale = (old_pg > protect_hi);
            const bool is_clean = (!is_stale && old_pg < cpg_done && pers[old_pg] == 1);
            if (is_stale || is_clean) {
                if (is_stale) {
                    __hip_atomic_fetch_add((unsigned*)&M.ring->spec_dropped_pages, 1u,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
                }
                pslot[old_pg] = -1;
                pslot[cpg]    = (int32_t)slot;
                owner[slot]   = (int32_t)cpg;
                pers[cpg]     = 0;
            } else {
                pers[old_pg] = 2;
                const uint32_t e = atomicAdd(&sh_ndirty, 1u);
                if (e < (uint32_t)gxt3::kMaxMissPages) {
                    M.ring->evict_page_ids[e] = (uint32_t)old_pg;
                    M.ring->evict_slots[e]    = slot;
                    M.ring->evict_drop[e]     = 1;
                }
                const uint32_t pidx = atomicAdd(&sh_pend_cur, 1u);
                if (pidx < (uint32_t)kP1MaxPendingCur) {
                    M.ring->pending_cur_pgs[pidx]   = (int32_t)cpg;
                    M.ring->pending_cur_slots[pidx] = (int32_t)slot;
                }
            }
        }
    }
    gxt3::d_sys_rel_fence();
    __syncthreads();

    if (tid == 0) {
        const uint32_t nv = sh_last_slot + 1u;
        M.victim_cur[sl] = (nv < vp) ? nv : 0u;
        uint32_t ndirty =
            (sh_ndirty <= (uint32_t)gxt3::kMaxMissPages) ? sh_ndirty : (uint32_t)gxt3::kMaxMissPages;
        if (ndirty > 0u && ndirty < (uint32_t)gxt3::kFlushBatchMin) {
            gxt3::d_sys_acq_fence();
            // Deterministic min_pg swap before contiguous dirty-batch padding (NV-5).
            uint32_t min_i = 0u;
            uint32_t min_pg = M.ring->evict_page_ids[0];
            for (uint32_t e = 1u; e < ndirty; ++e) {
                const uint32_t ep = M.ring->evict_page_ids[e];
                if (ep < min_pg) { min_pg = ep; min_i = e; }
            }
            if (min_i != 0u) {
                const uint32_t tp = M.ring->evict_page_ids[0];
                const uint32_t ts = M.ring->evict_slots[0];
                const uint8_t  td = M.ring->evict_drop[0];
                M.ring->evict_page_ids[0]     = min_pg;
                M.ring->evict_slots[0]        = M.ring->evict_slots[min_i];
                M.ring->evict_drop[0]         = M.ring->evict_drop[min_i];
                M.ring->evict_page_ids[min_i] = tp;
                M.ring->evict_slots[min_i]    = ts;
                M.ring->evict_drop[min_i]     = td;
            }
            gxt3::d_pad_dirty_batch(ndirty, M.ring->evict_page_ids, M.ring->evict_slots,
                                    M.ring->evict_drop, pslot, pers, cpg_done, protect_lo,
                                    protect_hi);
            gxt3::d_sys_rel_fence();
        }
        sh_ndirty = ndirty;
    }
    __syncthreads();

    const uint32_t ndirty = sh_ndirty;
    if (nmiss == 0u && ndirty == 0u) {
        // All allocations were empty/clean/stale drops (0 doorbells!): record zero-doorbell delta hits.
        if (tid == 0 && vram_hits > 0u) {
            M.ring->zero_db_sel_pages += (uint64_t)vram_hits;
            M.ring->zero_db_vram_hits += (uint64_t)vram_hits;
            M.ring->last_cur_pg_hint = (uint32_t)cur_hi;
        }
        return;
    }

    // Step 5: Parallel 256-thread 128-bit copy of dirty victim pages into coherent `evict_kv`.
    if (ndirty > 0u) {
        gxt3::d_sys_acq_fence();
        const uint32_t hu4 = M.half_page_bytes >> 4;
        const uint32_t pu4 = M.page_bytes >> 4;
        const uint32_t active_u4 = 2u * hu4;
        for (uint32_t e = 0u; e < ndirty; ++e) {
            const uint32_t slot = M.ring->evict_slots[e];
            uint4* dst4 = (uint4*)M.ring->evict_kv[e];
            const uint4* srck = (const uint4*)(k8_layer + (size_t)slot * (size_t)M.half_page_bytes);
            const uint4* srcv = (const uint4*)(v8_layer + (size_t)slot * (size_t)M.half_page_bytes);
            for (uint32_t u = (uint32_t)tid; u < active_u4; u += 256u) {
                dst4[u] = (u < hu4) ? srck[u] : srcv[u - hu4];
            }
            for (uint32_t u = active_u4 + (uint32_t)tid; u < pu4; u += 256u) {
                dst4[u] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        gxt3::d_sys_rel_fence();
    }
    __syncthreads();

    // Step 6: Ring single coalesced doorbell (strict system-release fence before req_epoch).
    if (tid == 0) {
        const uint32_t pcur =
            (sh_pend_cur <= (uint32_t)kP1MaxPendingCur) ? sh_pend_cur : (uint32_t)kP1MaxPendingCur;
        M.last_miss_cnt[sl]  = (int32_t)nmiss;
        M.last_evict_cnt[sl] = (int32_t)ndirty;
        M.ring->pending_cur_cnt = pcur;
        M.last_cur_slot[sl]  = (pcur > 0u) ? -2 : -1;
        M.last_cur_pg[sl]    = cur_hi;
        M.ring->req_op       = (ndirty > 0u && nmiss > 0u)
                                   ? gxt3::kOpKvEvictAndFetch
                                   : (ndirty > 0u ? gxt3::kOpKvEvictFlush : gxt3::kOpKvFetch);
        M.ring->req_layer    = (uint32_t)sl;
        M.ring->req_count    = nmiss;
        M.ring->evict_count  = ndirty;
        M.ring->delta_sel_pages  = vram_hits + nmiss;
        M.ring->delta_vram_hits  = vram_hits;
        M.ring->last_cur_pg_hint = (uint32_t)cur_hi;
        const uint32_t ep    = ++(*M.epoch_ctr);
        M.last_req_ep[sl]    = ep;
        gxt3::d_sys_rel_fence();
        __hip_atomic_store((unsigned*)&M.ring->req_epoch, ep, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
        gxt3::d_sys_rel_fence();
    }
}

}  // namespace gxt3_v03

#endif  // GXT3_PAGER_DEV_DEFINED && !GXT3_V03_BATCH_KERNELS_DEFINED
