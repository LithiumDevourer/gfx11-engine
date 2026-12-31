// src/kernels/hot_ring_v055.hpp — v0.5.5 Track P3: Bounded <= 1.5 GiB Accepted-Path Hot-Swap Ring
//
// Clean-room MIT adaptation of Strata-rdna3 ForesightSwap + ExpertCache tailored for gfx11-engine:
//   - Bounded adaptive VRAM ring capped strictly at <= 1.5 GiB/card (--hot-ring-mib <0..1536>,
//     GX_V055_HOT_RING_MIB=0 default OFF), auto-shrinking or cleanly disabling under KV pressure.
//   - Tracks expert heat strictly from ACCEPTED-PATH tokens PathDesc32.idx[0..a-1], ignoring all
//     rejected DDTree sibling forks so speculative branches never pollute VRAM residency.
//   - Enforces ForesightSwap depth-guarded slot reuse: a slot may be reused ONLY when
//     !loading && (last_ref + depth <= completed_windows) && (pin_step != t35_step[rank]).
//   - Enforces GUARDRAILS §3.19 once-per-layer pin guard: increments t35_step[r] strictly ONCE
//     per layer via begin_t35_layer(r), never per expert.
//   - Reuses existing R.dma_st[r] (0 new Card-0 HIP streams per §3.16) and existing R.dma_pin[r][0..1]
//     (0 B permanent pinned cold-expert RAM per §2.6).
//   - Commits pointer swaps atomically at exact COMMITTED-TOKEN boundaries with deterministic
//     (det_score, li) tie-breaking (§3.17) and hold()/unhold() tearing protection.
//   - RAII PoolDetDrainGuard (§3.20) drains pending async swaps on every exit path.
//   - Zero changes to gx::tp2::Args (sizeof == 1120) and 0-ULP decode invariance (DIFF == 0).
#pragma once

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

namespace gx {
namespace v055 {
namespace hotring {

static constexpr int      kMaxRingMiB        = 1536;          // Hard 1.5 GiB/card ceiling
static constexpr size_t   kKvHeadroomBytes   = 512ull << 20;  // 512 MiB KV safety floor
static constexpr int      kDefaultDepth      = 4;             // ForesightSwap reuse depth
static constexpr double   kDefaultDeltaHeat  = 1.5;           // Hysteresis threshold
static constexpr double   kDefaultDecay      = 0.60;
static constexpr int      kMaxRanks          = 2;
static constexpr int      kMaxPathTokens     = 32;            // Matches PathDesc32::idx[32]
static constexpr int32_t  kSlotHeld          = -2;
static constexpr int32_t  kSlotDropped       = -2;

static inline int hot_ring_env_mib() noexcept {
    const char* v = std::getenv("GX_V055_HOT_RING_MIB");
    if (!v || !*v) return 0;
    const int m = std::atoi(v);
    if (m <= 0) return 0;
    return std::min(m, kMaxRingMiB);
}

static inline double hot_ring_env_delta() noexcept {
    const char* v = std::getenv("GX_V055_HOT_RING_DELTA");
    if (!v || !*v) return kDefaultDeltaHeat;
    const double d = std::atof(v);
    return (d > 0.0) ? d : kDefaultDeltaHeat;
}

static inline int hot_ring_env_depth() noexcept {
    const char* v = std::getenv("GX_V055_HOT_RING_DEPTH");
    if (!v || !*v) return kDefaultDepth;
    const int d = std::atoi(v);
    return (d >= 1 && d <= 32) ? d : kDefaultDepth;
}

// Compute effective bounded ring bytes for one GPU under live KV VRAM pressure.
// Strictly <= 1.5 GiB/card; shrinks or cleanly disables (returns 0) when free_vram <= kv_headroom.
static inline size_t compute_bounded_ring_bytes(int requested_mib,
                                                size_t free_vram_bytes,
                                                size_t kv_headroom_bytes = kKvHeadroomBytes) noexcept {
    if (requested_mib <= 0) return 0u;
    const size_t capped_mib = static_cast<size_t>(std::min(requested_mib, kMaxRingMiB));
    const size_t want_bytes = capped_mib << 20;
    if (free_vram_bytes <= kv_headroom_bytes) return 0u;
    const size_t avail = free_vram_bytes - kv_headroom_bytes;
    return std::min(want_bytes, avail);
}

struct RingConfig {
    int    ring_mib       = 0;                 // 0 = disabled (default OFF), max 1536 MiB/card
    int    n_ranks        = 1;                 // 1 (TP=1) or 2 (TP=2)
    int    n_layers       = 0;
    int    n_local_exp    = 0;                 // active local experts per layer (kLocExp)
    size_t slot_stride    = 0;                 // max expert blob stride in bytes
    int    depth          = kDefaultDepth;     // reuse safety window depth
    double delta_heat     = kDefaultDeltaHeat; // heat(cold) > heat(victim) + delta_heat
    double decay          = kDefaultDecay;
    size_t kv_headroom_b  = kKvHeadroomBytes;
    int    max_swaps_step = 32;                // max promotions per committed boundary per card
};

struct RingSlot {
    int32_t  expert      = -1;     // local expert id, -1 empty, kSlotDropped dropped by hold()
    int32_t  layer       = -1;
    bool     ready       = false;  // H2D landed and committed at committed-token boundary
    bool     loading     = false;  // async H2D staged on R.dma_st[r], awaiting boundary commit
    uint64_t last_ref    = 0;      // completed window count when last referenced
    uint64_t t35_pin_step = 0;     // once-per-layer pin guard (§3.19)
    uint64_t vram_off    = 0;      // byte offset within card's bounded hot-ring slab
    double   cached_heat = 0.0;
};

struct PendingSwap {
    int     rank         = 0;
    int     layer        = 0;
    int     slot_idx     = -1;
    int32_t cold_expert  = -1;     // expert being promoted into slot_idx
    int32_t victim_exp   = -1;     // previous expert evicted from slot_idx (or -1 if empty)
    double  promote_score = 0.0;
    uint64_t issued_step = 0;
};

struct HotRingStats {
    uint64_t accepted_tokens_observed = 0;
    uint64_t rejected_tokens_ignored  = 0;
    uint64_t ring_hits                = 0;
    uint64_t ring_misses              = 0;
    uint64_t swaps_staged             = 0;
    uint64_t swaps_committed          = 0;
    uint64_t swaps_blocked_depth      = 0;
    uint64_t swaps_blocked_t35_pin    = 0;
    uint64_t swaps_blocked_held       = 0;
    uint64_t drops_from_hold          = 0;
    uint64_t drains_executed          = 0;
    size_t   effective_bytes[kMaxRanks] = {0u, 0u};
    int      slots_per_layer[kMaxRanks] = {0, 0};
    size_t   perm_pinned_cold_bytes   = 0;  // MUST remain == 0 (§2.6)
    int      new_streams_created      = 0;  // MUST remain == 0 (§3.16)
};

// Transport hooks reusing caller's R.dma_st[r] (0 new streams) and R.dma_pin[r][0..1]
// (0 B permanent pinned cold-expert RAM).
struct HotRingDmaOps {
    // Existing caller-owned copy stream handle (opaque, never created or destroyed here).
    void*    dma_stream[kMaxRanks]       = {nullptr, nullptr};
    // Existing caller-owned 2-slot pinned bounce buffers (R.dma_pin[r][0..1]).
    uint8_t* dma_pin[kMaxRanks][2]       = {{nullptr, nullptr}, {nullptr, nullptr}};
    size_t   dma_pin_bytes[kMaxRanks]    = {0u, 0u};
    // Enqueue async H2D copy of (layer, cold_expert) -> ring_vram_off using R.dma_pin + R.dma_st[r].
    std::function<bool(int rank, int layer, int cold_expert, uint64_t ring_vram_off, size_t nbytes)> stage_h2d;
    // Wait for pending async swaps on R.dma_st[r] to complete before atomic pointer publication or drain.
    std::function<bool(int rank)> sync_dma_stream;
    // Atomic same-layer pointer/ex_loc publication strictly at committed-token boundary.
    std::function<void(int rank, int layer, int32_t old_victim, int32_t new_expert,
                       int slot_idx, uint64_t ring_vram_off)> publish_swap;
};

class AcceptedPathHotRing {
public:
    AcceptedPathHotRing() = default;
    ~AcceptedPathHotRing() { drain_all(); }

    AcceptedPathHotRing(const AcceptedPathHotRing&) = delete;
    AcceptedPathHotRing& operator=(const AcceptedPathHotRing&) = delete;

    bool init(const RingConfig& cfg,
              const size_t free_vram_bytes[kMaxRanks],
              const HotRingDmaOps& ops) {
        std::lock_guard<std::mutex> lk(mu_);
        shutdown_locked();

        cfg_ = cfg;
        ops_ = ops;
        stats_ = HotRingStats{};
        stats_.perm_pinned_cold_bytes = 0;
        stats_.new_streams_created    = 0;

        if (cfg_.ring_mib <= 0 || cfg_.n_ranks < 1 || cfg_.n_ranks > kMaxRanks ||
            cfg_.n_layers <= 0 || cfg_.n_local_exp <= 0 || cfg_.slot_stride == 0u) {
            enabled_ = false;
            return true;
        }

        bool any_slots = false;
        for (int r = 0; r < cfg_.n_ranks; ++r) {
            CardState& C = card_[r];
            C.t35_step = 0;
            C.completed_windows = 0;
            C.eff_bytes = compute_bounded_ring_bytes(cfg_.ring_mib, free_vram_bytes[r], cfg_.kv_headroom_b);
            stats_.effective_bytes[r] = C.eff_bytes;

            const size_t total_slots = (cfg_.slot_stride > 0u) ? (C.eff_bytes / cfg_.slot_stride) : 0u;
            const int per_layer = static_cast<int>(total_slots / static_cast<size_t>(cfg_.n_layers));
            C.slots_per_layer = per_layer;
            stats_.slots_per_layer[r] = per_layer;

            const size_t flat_exp = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_local_exp);
            C.where.assign(flat_exp, -1);
            C.comm_epoch_hits.assign(flat_exp, 0u);
            C.det_score.assign(flat_exp, 0.0);
            C.is_static_vram.assign(flat_exp, 0u);

            if (per_layer > 0) {
                any_slots = true;
                C.slots.resize(static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(per_layer));
                for (int L = 0; L < cfg_.n_layers; ++L) {
                    for (int s = 0; s < per_layer; ++s) {
                        const size_t gidx = static_cast<size_t>(L) * static_cast<size_t>(per_layer) +
                                            static_cast<size_t>(s);
                        RingSlot& rs = C.slots[gidx];
                        rs = RingSlot{};
                        rs.layer = L;
                        rs.vram_off = static_cast<uint64_t>(gidx) * static_cast<uint64_t>(cfg_.slot_stride);
                    }
                }
            }
        }

        enabled_ = any_slots;
        return true;
    }

    void mark_static_resident(int rank, int layer, int local_exp, bool resident) {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank < 0 || rank >= cfg_.n_ranks || layer < 0 || layer >= cfg_.n_layers ||
            local_exp < 0 || local_exp >= cfg_.n_local_exp) return;
        const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.n_local_exp) +
                           static_cast<size_t>(local_exp);
        if (idx < card_[rank].is_static_vram.size()) {
            card_[rank].is_static_vram[idx] = resident ? 1u : 0u;
        }
    }

    bool enabled() const noexcept { return enabled_; }
    const RingConfig& config() const noexcept { return cfg_; }

    HotRingStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        return stats_;
    }

    // GUARDRAILS §3.19: Increment t35_step strictly ONCE per layer (NEVER per expert).
    void begin_t35_layer(int rank) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank >= 0 && rank < cfg_.n_ranks) {
            ++card_[rank].t35_step;
        }
    }

    uint64_t current_t35_step(int rank) const noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank >= 0 && rank < cfg_.n_ranks) return card_[rank].t35_step;
        return 0u;
    }

    // Check if (layer, local_exp) currently lives in a committed ready hot-ring slot.
    // Stamps last_ref = completed_windows AND pins slot for current t35_step (§3.19).
    bool lookup_ready(int rank, int layer, int local_exp, uint64_t& out_vram_off, int& out_slot_idx) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || rank < 0 || rank >= cfg_.n_ranks ||
            layer < 0 || layer >= cfg_.n_layers ||
            local_exp < 0 || local_exp >= cfg_.n_local_exp) {
            return false;
        }
        CardState& C = card_[rank];
        if (C.slots_per_layer <= 0) return false;
        const size_t widx = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.n_local_exp) +
                            static_cast<size_t>(local_exp);
        const int32_t sl = C.where[widx];
        if (sl < 0) {
            ++stats_.ring_misses;
            return false;
        }
        RingSlot& rs = C.slots[static_cast<size_t>(layer) * static_cast<size_t>(C.slots_per_layer) +
                               static_cast<size_t>(sl)];
        if (!rs.ready || rs.loading || rs.expert != local_exp) {
            ++stats_.ring_misses;
            return false;
        }
        rs.last_ref     = C.completed_windows;
        rs.t35_pin_step = C.t35_step;
        out_vram_off    = rs.vram_off;
        out_slot_idx    = sl;
        ++stats_.ring_hits;
        return true;
    }

    // Strictly observe ONLY accepted-path tokens PathDesc32.idx[0..a-1] from a B-node DDTree
    // verify window (`total_window_nodes` includes rejected sibling forks which are ignored!).
    // `get_tok_experts(tok_slot, layer, out_li, out_nl)` reads routed local experts for `tok_slot`.
    template <typename IdxT, typename GetTokExpertsFn>
    void observe_accepted_path32(int rank,
                                 const IdxT* path_idx,
                                 int accepted_a,
                                 int total_window_nodes,
                                 GetTokExpertsFn&& get_tok_experts) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || rank < 0 || rank >= cfg_.n_ranks || accepted_a <= 0) return;
        const int a = std::min(accepted_a, kMaxPathTokens);
        CardState& C = card_[rank];

        if (total_window_nodes > a) {
            stats_.rejected_tokens_ignored += static_cast<uint64_t>(total_window_nodes - a);
        }
        stats_.accepted_tokens_observed += static_cast<uint64_t>(a);

        int li_buf[32];
        for (int k = 0; k < a; ++k) {
            const int tok_slot = (path_idx != nullptr) ? static_cast<int>(path_idx[k]) : k;
            if (tok_slot < 0 || tok_slot >= kMaxPathTokens) continue;
            for (int L = 0; L < cfg_.n_layers; ++L) {
                int nl = 0;
                get_tok_experts(tok_slot, L, li_buf, nl);
                const size_t base = static_cast<size_t>(L) * static_cast<size_t>(cfg_.n_local_exp);
                for (int j = 0; j < nl && j < 32; ++j) {
                    const int li = li_buf[j];
                    if (li >= 0 && li < cfg_.n_local_exp) {
                        C.comm_epoch_hits[base + static_cast<size_t>(li)] += 1u;
                    }
                }
            }
        }
    }

    // Convenience overload accepting any PathDesc32-shaped struct `{uint8_t a; uint8_t idx[32];}`.
    template <typename Path32T, typename GetTokExpertsFn>
    void observe_accepted_path(int rank,
                               const Path32T& path,
                               int total_window_nodes,
                               GetTokExpertsFn&& get_tok_experts) {
        observe_accepted_path32(rank, path.idx, static_cast<int>(path.a),
                                total_window_nodes, std::forward<GetTokExpertsFn>(get_tok_experts));
    }

    // Advance completed verify window count (drives depth-guarded slot reuse).
    void on_verify_window_completed(int rank) noexcept {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank >= 0 && rank < cfg_.n_ranks) {
            ++card_[rank].completed_windows;
        }
    }

    // ForesightSwap #2134 tearing guard: prevent copying an expert while its backing host copy moves.
    void hold(int rank, int layer, int local_exp) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || rank < 0 || rank >= cfg_.n_ranks ||
            layer < 0 || layer >= cfg_.n_layers ||
            local_exp < 0 || local_exp >= cfg_.n_local_exp) return;
        CardState& C = card_[rank];
        const size_t widx = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.n_local_exp) +
                            static_cast<size_t>(local_exp);
        const int32_t sl = C.where[widx];
        if (sl >= 0 && C.slots_per_layer > 0) {
            RingSlot& rs = C.slots[static_cast<size_t>(layer) * static_cast<size_t>(C.slots_per_layer) +
                                   static_cast<size_t>(sl)];
            rs.expert = kSlotDropped;
            rs.ready  = false;
            ++stats_.drops_from_hold;
        }
        C.where[widx] = kSlotHeld;
    }

    void unhold(int rank, int layer, int local_exp) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || rank < 0 || rank >= cfg_.n_ranks ||
            layer < 0 || layer >= cfg_.n_layers ||
            local_exp < 0 || local_exp >= cfg_.n_local_exp) return;
        CardState& C = card_[rank];
        const size_t widx = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.n_local_exp) +
                            static_cast<size_t>(local_exp);
        if (C.where[widx] == kSlotHeld) C.where[widx] = -1;
    }

    // Committed-token boundary step:
    //   Step A: Sync R.dma_st[r] and atomically publish previously staged async swaps.
    //   Step B: Decay det_score using ONLY accepted-path comm_epoch_hits.
    //   Step C: Select next deterministic promotions using (det_score, li) tie-breaking (§3.17),
    //           enforcing heat(cold) > heat(victim) + delta_heat, depth reuse guard
    //           (last_ref + depth <= completed), and same-layer t35_step pin guard (§3.19).
    // Returns number of swaps committed at this boundary.
    int step_committed_boundary(int rank) {
        std::lock_guard<std::mutex> lk(mu_);
        if (!enabled_ || rank < 0 || rank >= cfg_.n_ranks) return 0;
        CardState& C = card_[rank];
        if (C.slots_per_layer <= 0) return 0;

        // Step A: Commit previously staged swaps atomically AFTER DMA lands.
        int committed = 0;
        if (!C.pending.empty()) {
            if (ops_.sync_dma_stream) (void)ops_.sync_dma_stream(rank);
            for (const auto& op : C.pending) {
                RingSlot& rs = C.slots[static_cast<size_t>(op.layer) * static_cast<size_t>(C.slots_per_layer) +
                                       static_cast<size_t>(op.slot_idx)];
                const size_t new_widx = static_cast<size_t>(op.layer) * static_cast<size_t>(cfg_.n_local_exp) +
                                        static_cast<size_t>(op.cold_expert);
                rs.loading = false;
                if (C.where[new_widx] == kSlotHeld) {
                    // Held mid-flight -> drop cleanly without exposing stale bytes.
                    rs.expert = kSlotDropped;
                    rs.ready  = false;
                    ++stats_.drops_from_hold;
                    continue;
                }
                if (op.victim_exp >= 0) {
                    const size_t old_widx = static_cast<size_t>(op.layer) * static_cast<size_t>(cfg_.n_local_exp) +
                                            static_cast<size_t>(op.victim_exp);
                    if (C.where[old_widx] == op.slot_idx) C.where[old_widx] = -1;
                }
                rs.expert       = op.cold_expert;
                rs.ready        = true;
                rs.last_ref     = C.completed_windows;
                rs.t35_pin_step = op.issued_step;
                rs.cached_heat  = op.promote_score;
                C.where[new_widx] = op.slot_idx;
                if (ops_.publish_swap) {
                    ops_.publish_swap(rank, op.layer, op.victim_exp, op.cold_expert,
                                      op.slot_idx, rs.vram_off);
                }
                ++committed;
                ++stats_.swaps_committed;
            }
            C.pending.clear();
        }

        // Step B: Update decaying committed-token scores from strictly accepted-path hits.
        const size_t flat_exp = static_cast<size_t>(cfg_.n_layers) * static_cast<size_t>(cfg_.n_local_exp);
        for (size_t i = 0; i < flat_exp; ++i) {
            C.det_score[i] = cfg_.decay * C.det_score[i] + static_cast<double>(C.comm_epoch_hits[i]);
            C.comm_epoch_hits[i] = 0u;
        }
        // Refresh cached heat of live ring slots.
        for (auto& rs : C.slots) {
            if (rs.ready && rs.expert >= 0) {
                const size_t widx = static_cast<size_t>(rs.layer) * static_cast<size_t>(cfg_.n_local_exp) +
                                    static_cast<size_t>(rs.expert);
                rs.cached_heat = C.det_score[widx];
            }
        }

        // Step C: Deterministic (det_score, li) promotion planning & async staging on R.dma_st[r].
        struct Cand {
            int    layer;
            int    li;
            double score;
        };
        std::vector<Cand> cands;
        cands.reserve(256);
        for (int L = 0; L < cfg_.n_layers; ++L) {
            const size_t base = static_cast<size_t>(L) * static_cast<size_t>(cfg_.n_local_exp);
            for (int li = 0; li < cfg_.n_local_exp; ++li) {
                const size_t idx = base + static_cast<size_t>(li);
                if (C.is_static_vram[idx] != 0u) continue;
                if (C.where[idx] >= 0) continue;  // already in hot ring
                if (C.where[idx] == kSlotHeld) {
                    if (C.det_score[idx] > 0.0) ++stats_.swaps_blocked_held;
                    continue;
                }
                if (C.det_score[idx] > 0.0) {
                    cands.push_back(Cand{L, li, C.det_score[idx]});
                }
            }
        }

        // Deterministic sort: higher det_score first, ties strictly by smaller (layer, li) (§3.17).
        std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
            if (a.score != b.score) return a.score > b.score;
            if (a.layer != b.layer) return a.layer < b.layer;
            return a.li < b.li;
        });

        int staged = 0;
        for (const auto& c : cands) {
            if (staged >= cfg_.max_swaps_step) break;

            // Find best reusable slot in layer `c.layer`:
            //   1. Prefer empty/dropped slot first (no eviction, still respecting depth + t35_pin_step).
            //   2. Otherwise pick coldest reusable victim with heat(cold) > heat(victim) + delta_heat,
            //      breaking ties deterministically by larger expert id then smaller slot index.
            int best_sl = -1;
            bool best_empty = false;
            double best_vic_heat = 0.0;
            int32_t best_vic_exp = -1;

            const size_t lbase = static_cast<size_t>(c.layer) * static_cast<size_t>(C.slots_per_layer);
            for (int s = 0; s < C.slots_per_layer; ++s) {
                const RingSlot& rs = C.slots[lbase + static_cast<size_t>(s)];
                if (rs.loading) continue;

                const bool is_unoccupied = (rs.expert == -1 && !rs.ready);
                const bool is_dropped    = (rs.expert == kSlotDropped);

                // Same-layer t35_step pin guard (§3.19): NEVER clobber a slot touched in this layer step!
                if (!is_unoccupied && C.t35_step > 0 && rs.t35_pin_step == C.t35_step) {
                    ++stats_.swaps_blocked_t35_pin;
                    continue;
                }
                // ForesightSwap depth-guarded reuse: last_ref + depth <= completed_windows.
                if (!is_unoccupied &&
                    (rs.last_ref + static_cast<uint64_t>(cfg_.depth) > C.completed_windows)) {
                    ++stats_.swaps_blocked_depth;
                    continue;
                }

                if (is_unoccupied || is_dropped) {
                    if (!best_empty) {
                        best_empty    = true;
                        best_sl       = s;
                        best_vic_heat = -1.0;
                        best_vic_exp  = -1;
                        break;  // deterministic smallest slot index
                    }
                } else {
                    if (c.score <= rs.cached_heat + cfg_.delta_heat) continue;
                    if (best_sl < 0 ||
                        rs.cached_heat < best_vic_heat ||
                        (rs.cached_heat == best_vic_heat && rs.expert > best_vic_exp)) {
                        best_sl       = s;
                        best_vic_heat = rs.cached_heat;
                        best_vic_exp  = rs.expert;
                    }
                }
            }

            if (best_sl < 0) continue;

            RingSlot& target = C.slots[lbase + static_cast<size_t>(best_sl)];
            if (ops_.stage_h2d) {
                if (!ops_.stage_h2d(rank, c.layer, c.li, target.vram_off, cfg_.slot_stride)) {
                    continue;
                }
            }
            target.loading = true;
            PendingSwap ps;
            ps.rank          = rank;
            ps.layer         = c.layer;
            ps.slot_idx      = best_sl;
            ps.cold_expert   = c.li;
            ps.victim_exp    = best_empty ? -1 : best_vic_exp;
            ps.promote_score = c.score;
            ps.issued_step   = C.t35_step;
            C.pending.push_back(ps);
            ++staged;
            ++stats_.swaps_staged;
        }
        return committed;
    }

    // Drain all pending async swaps cleanly (called by RAII PoolDetDrainGuard on every exit path).
    void drain_all() {
        std::lock_guard<std::mutex> lk(mu_);
        for (int r = 0; r < cfg_.n_ranks; ++r) {
            CardState& C = card_[r];
            if (!C.pending.empty()) {
                if (ops_.sync_dma_stream) (void)ops_.sync_dma_stream(r);
                for (const auto& op : C.pending) {
                    if (C.slots_per_layer > 0) {
                        RingSlot& rs = C.slots[static_cast<size_t>(op.layer) *
                                                   static_cast<size_t>(C.slots_per_layer) +
                                               static_cast<size_t>(op.slot_idx)];
                        rs.loading = false;
                    }
                }
                C.pending.clear();
            }
        }
        ++stats_.drains_executed;
    }

    size_t pending_count(int rank) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank < 0 || rank >= cfg_.n_ranks) return 0u;
        return card_[rank].pending.size();
    }

    double score_of(int rank, int layer, int local_exp) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank < 0 || rank >= cfg_.n_ranks || layer < 0 || layer >= cfg_.n_layers ||
            local_exp < 0 || local_exp >= cfg_.n_local_exp) return 0.0;
        const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.n_local_exp) +
                           static_cast<size_t>(local_exp);
        return (idx < card_[rank].det_score.size()) ? card_[rank].det_score[idx] : 0.0;
    }

    uint32_t epoch_hits_of(int rank, int layer, int local_exp) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (rank < 0 || rank >= cfg_.n_ranks || layer < 0 || layer >= cfg_.n_layers ||
            local_exp < 0 || local_exp >= cfg_.n_local_exp) return 0u;
        const size_t idx = static_cast<size_t>(layer) * static_cast<size_t>(cfg_.n_local_exp) +
                           static_cast<size_t>(local_exp);
        return (idx < card_[rank].comm_epoch_hits.size()) ? card_[rank].comm_epoch_hits[idx] : 0u;
    }

    void reset_scores() {
        std::lock_guard<std::mutex> lk(mu_);
        for (int r = 0; r < cfg_.n_ranks; ++r) {
            std::fill(card_[r].comm_epoch_hits.begin(), card_[r].comm_epoch_hits.end(), 0u);
            std::fill(card_[r].det_score.begin(), card_[r].det_score.end(), 0.0);
        }
    }

private:
    struct CardState {
        size_t               eff_bytes         = 0;
        int                  slots_per_layer   = 0;
        uint64_t             t35_step          = 0;
        uint64_t             completed_windows = 0;
        std::vector<RingSlot>    slots;
        std::vector<int32_t>     where;
        std::vector<uint32_t>    comm_epoch_hits;
        std::vector<double>      det_score;
        std::vector<uint8_t>     is_static_vram;
        std::vector<PendingSwap> pending;
    };

    void shutdown_locked() {
        for (int r = 0; r < kMaxRanks; ++r) {
            card_[r] = CardState{};
        }
        enabled_ = false;
    }

    mutable std::mutex mu_;
    bool               enabled_ = false;
    RingConfig         cfg_;
    HotRingDmaOps      ops_;
    CardState          card_[kMaxRanks];
    HotRingStats       stats_;
};

// GUARDRAILS §3.20: RAII drain guard guaranteeing all pending hot-ring async DMAs (and optional
// base-pool det-adapt DMAs) are drained cleanly on every exit path.
struct PoolDetDrainGuard {
    AcceptedPathHotRing* ring = nullptr;
    std::function<void()> extra_drain;

    explicit PoolDetDrainGuard(AcceptedPathHotRing* r,
                               std::function<void()> extra = nullptr) noexcept
        : ring(r), extra_drain(std::move(extra)) {}

    ~PoolDetDrainGuard() {
        if (ring) ring->drain_all();
        if (extra_drain) extra_drain();
    }

    PoolDetDrainGuard(const PoolDetDrainGuard&) = delete;
    PoolDetDrainGuard& operator=(const PoolDetDrainGuard&) = delete;
};

}  // namespace hotring
}  // namespace v055
}  // namespace gx
