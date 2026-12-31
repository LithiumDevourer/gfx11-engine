// src/prefill/prefill_loan_v055.hpp — v0.5.5 Track P1: Borrowed-Slot Dual-PCIe Cold-MoE Prefill
//
// Clean-room MIT architecture (Strata-rdna3 prefill borrow/ring contract adapted to gfx11-engine):
//   - Borrows 128..384 tail static decode expert slots per GPU during prefill chunks (C=2048..8192)
//     into a double-buffered GPU staging ring (DDR5 -> IOD -> PCIe, 12.1 GB/s TP=1 / 24.2 GB/s TP=2).
//   - Streams active (ecnt[li] > 0) Tier-3 cold experts strictly through existing 128 MiB tiled
//     PfPinDmaPipe pinned bounce buffers (R.dma_pin[r][0..1], GUARDRAILS §2.6, 0 B permanent pinned
//     cold-expert RAM, 0 new Card-0 HIP streams per §3.16).
//   - Tier-4 NVMe experts stay strictly on NV-W4 MTYPE_UC (hipDeviceMallocUncached) HipFile P2P
//     (GUARDRAILS §1.17), invoking notify_uc_staging_used(r) to invalidate T4VramCache (§3.19).
//   - Restores every borrowed tail decode expert asynchronously via SDMA BEFORE decode token 1,
//     with RAII LoanRestoreGuard and byte-for-byte FNV-1a 64-bit verification (--pf-loan-selftest)
//     preserving strict 0-ULP decode invariance (DIFF == 0, sym_KLD == 0.0).
//   - Deterministic slot selection (zero wall-clock probe_ms branching per §3.20).
//   - Default OFF (GX_V055_PF_LOAN=0) until rig-certified.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#endif

namespace gx {
namespace v055 {
namespace loan {

static constexpr int    kMinBorrowSlots            = 128;
static constexpr int    kMinBorrowSlotsLarge       = 32;  // M32 DeepSeek-V4.1: 11.8-17.9 MiB/expert slots
static constexpr size_t kLargeSlotStrideThreshold  = 8u * 1024u * 1024u;
static constexpr int    kMaxBorrowSlots            = 384;
static constexpr int    kDefBorrowSlots            = 256;
static constexpr int    kRingBuffers      = 2;
static constexpr int    kMaxRanks         = 2;
static constexpr size_t kAlign256         = 256u;

// 64-bit FNV-1a checksum (deterministic byte-for-byte restoration oracle).
static inline uint64_t fnv1a_64_update(uint64_t h, const void* data, size_t nbytes) noexcept {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    for (size_t i = 0; i < nbytes; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

static inline uint64_t fnv1a_64(const void* data, size_t nbytes) noexcept {
    return fnv1a_64_update(14695981039346656037ull, data, nbytes);
}

static inline bool pf_loan_env_enabled() noexcept {
    const char* v = std::getenv("GX_V055_PF_LOAN");
    return (v != nullptr && *v != '\0' && std::atoi(v) != 0);
}

static inline int pf_loan_env_slots() noexcept {
    const char* v = std::getenv("GX_V055_PF_LOAN_SLOTS");
    if (!v || !*v) return kDefBorrowSlots;
    const int n = std::atoi(v);
    if (n <= 0) return 0;
    return std::clamp(n, kMinBorrowSlots, kMaxBorrowSlots);
}

struct BorrowedSlot {
    int      rank          = 0;
    int      layer         = 0;
    int      local_exp     = -1;   // local expert index (0..kLocExp-1)
    int      vram_slot     = -1;   // static decode slot index within layer
    uint64_t vram_byte_off = 0;    // byte offset inside static decode VRAM pool
    size_t   byte_len      = 0;    // expert blob size in bytes
    uint64_t fnv1a_before  = 0;    // pre-loan byte-for-byte checksum
    // Restoration source: either read-only mmap pointer (0 B extra host RAM) or
    // temporary host backup index (freed immediately after restore -> 0 B permanent RAM).
    const uint8_t* mmap_src     = nullptr;
    size_t         backup_off   = 0;
    bool           uses_backup  = false;
};

struct LayerPoolSlice {
    int      layer         = 0;
    int      n_res_slots   = 0;     // static VRAM resident slots in this layer
    uint64_t vram_base_off = 0;     // byte offset of layer's resident slots in pool VRAM
    size_t   slot_stride   = 0;     // byte stride per expert slot
    // Optional per-slot local expert IDs & read-only mmap pointers (length == n_res_slots).
    std::vector<int>            slot_to_local_exp;
    std::vector<const uint8_t*> slot_mmap_src;
};

struct ActiveColdJob {
    int            layer     = 0;
    int            local_exp = 0;
    size_t         byte_len  = 0;
    bool           is_tier4  = false;  // true -> stays on NV-W4 MTYPE_UC P2P (§1.17)
    const uint8_t* host_src  = nullptr;
};

struct LoanPlan {
    int rank                    = 0;
    int requested_slots         = 0;
    int borrowed_slots          = 0;
    int ring_slots_per_buf      = 0;   // double-buffered half (borrowed_slots / 2)
    size_t max_slot_stride      = 0;
    size_t total_borrowed_bytes = 0;
    bool   contiguous_slab      = false;
    uint64_t slab_base_vram_off = 0;
    std::vector<BorrowedSlot> slots;
    std::vector<uint64_t>     slot_vram_offs; // direct indirection table for Mo.ex_host_vram
};

struct LoanStats {
    uint64_t borrows_started         = 0;
    uint64_t restores_completed      = 0;
    uint64_t t3_experts_streamed     = 0;
    uint64_t t3_experts_skipped_idle = 0;  // ecnt[li] == 0 skipped
    uint64_t t4_experts_deferred_uc  = 0;  // stayed on MTYPE_UC P2P
    uint64_t uc_invalidations        = 0;  // notify_uc_staging_used(r) calls
    uint64_t pin_bounce_chunks       = 0;  // strictly through R.dma_pin[r][0..1]
    uint64_t fnv_verified_ok         = 0;
    uint64_t fnv_verified_bad        = 0;
    size_t   perm_pinned_cold_bytes  = 0;  // MUST stay == 0
    int      new_streams_created     = 0;  // MUST stay == 0 (§3.16)
};

// Pure-C++ deterministic tail-slot borrow planner (zero wall-clock branching per §3.20).
// Walks layers from highest to lowest and borrows tail slots [n_res_slots - take .. n_res_slots)
// so low-layer hot experts remain untouched while yielding 128..384 contiguous/near-contiguous
// staging slots for double-buffered cold-MoE prefill.
inline LoanPlan build_tail_loan_plan(int rank,
                                     const std::vector<LayerPoolSlice>& layers,
                                     int requested_slots) {
    LoanPlan plan;
    plan.rank = rank;
    if (requested_slots <= 0 || layers.empty()) return plan;

    size_t max_layer_stride = 0;
    for (const auto& lay : layers) {
        if (lay.n_res_slots > 0 && lay.slot_stride > max_layer_stride) {
            max_layer_stride = lay.slot_stride;
        }
    }
    const int min_slots = (max_layer_stride >= kLargeSlotStrideThreshold)
                              ? kMinBorrowSlotsLarge
                              : kMinBorrowSlots;
    const int clamped_req = std::clamp(requested_slots, min_slots, kMaxBorrowSlots);
    plan.requested_slots = clamped_req;

    int total_avail = 0;
    for (const auto& lay : layers) {
        if (lay.n_res_slots > 0 && lay.slot_stride > 0) total_avail += lay.n_res_slots;
    }
    const int target = std::min(clamped_req, total_avail);
    if (target < 2) return plan;

    // Even count for exact 2-buffer double-buffered ring symmetry.
    const int target_even = target & ~1;
    plan.slots.reserve(static_cast<size_t>(target_even));

    // Deterministic round-robin tail harvest from highest layer downward (up to 1/2 of each
    // layer's resident slots first, then remaining tail slots if needed).
    std::vector<int> taken(layers.size(), 0);
    auto harvest_pass = [&](int max_frac_den) {
        while (static_cast<int>(plan.slots.size()) < target_even) {
            bool any = false;
            for (int li = static_cast<int>(layers.size()) - 1;
                 li >= 0 && static_cast<int>(plan.slots.size()) < target_even; --li) {
                const auto& lay = layers[static_cast<size_t>(li)];
                if (lay.n_res_slots <= 0 || lay.slot_stride == 0) continue;
                const int cap = (max_frac_den > 1)
                                    ? std::max(1, lay.n_res_slots / max_frac_den)
                                    : lay.n_res_slots;
                if (taken[static_cast<size_t>(li)] >= cap) continue;
                if (taken[static_cast<size_t>(li)] >= lay.n_res_slots) continue;

                const int vs = lay.n_res_slots - 1 - taken[static_cast<size_t>(li)];
                ++taken[static_cast<size_t>(li)];
                BorrowedSlot bs;
                bs.rank          = rank;
                bs.layer         = lay.layer;
                bs.vram_slot     = vs;
                bs.vram_byte_off = lay.vram_base_off +
                                   static_cast<uint64_t>(vs) * static_cast<uint64_t>(lay.slot_stride);
                bs.byte_len      = lay.slot_stride;
                if (static_cast<size_t>(vs) < lay.slot_to_local_exp.size()) {
                    bs.local_exp = lay.slot_to_local_exp[static_cast<size_t>(vs)];
                }
                if (static_cast<size_t>(vs) < lay.slot_mmap_src.size()) {
                    bs.mmap_src = lay.slot_mmap_src[static_cast<size_t>(vs)];
                }
                plan.max_slot_stride = std::max(plan.max_slot_stride, bs.byte_len);
                plan.total_borrowed_bytes += bs.byte_len;
                plan.slots.push_back(bs);
                any = true;
            }
            if (!any) break;
        }
    };

    harvest_pass(2);
    if (static_cast<int>(plan.slots.size()) < target_even) {
        harvest_pass(1);
    }

    // Ensure even slot count if partial.
    if ((plan.slots.size() & 1u) != 0u) {
        plan.total_borrowed_bytes -= plan.slots.back().byte_len;
        plan.slots.pop_back();
    }
    plan.borrowed_slots     = static_cast<int>(plan.slots.size());
    plan.ring_slots_per_buf = plan.borrowed_slots / kRingBuffers;
    plan.slot_vram_offs.resize(plan.slots.size());
    for (size_t i = 0; i < plan.slots.size(); ++i) {
        plan.slot_vram_offs[i] = plan.slots[i].vram_byte_off;
    }
    return plan;
}

// M32 DeepSeek-V4.1 Low-VRAM Contiguous Tail-Slab Planner:
// Harvests a strictly contiguous tail slab [slab_base .. slab_base + borrowed*stride) from the
// flat vram_pool tail so BOTH Tier-3 (PfLoanSession) and Tier-4 NV-W4 (MTYPE_UC -> D2D calling
// notify_uc_staging_used(r)) address borrowed slots via contiguous `hs * stride` OR `slot_vram_offs`.
inline LoanPlan build_contiguous_tail_slab_plan(int rank,
                                                const std::vector<LayerPoolSlice>& layers,
                                                int requested_slots) {
    LoanPlan plan;
    plan.rank = rank;
    if (requested_slots <= 0 || layers.empty()) return plan;

    // Locate the highest layer(s) with uniform stride whose tail forms a contiguous VRAM region.
    size_t stride = 0;
    for (int li = static_cast<int>(layers.size()) - 1; li >= 0; --li) {
        if (layers[static_cast<size_t>(li)].n_res_slots > 0 &&
            layers[static_cast<size_t>(li)].slot_stride > 0) {
            stride = layers[static_cast<size_t>(li)].slot_stride;
            break;
        }
    }
    if (stride == 0) return plan;

    const int min_slots = (stride >= kLargeSlotStrideThreshold)
                              ? kMinBorrowSlotsLarge
                              : kMinBorrowSlots;
    const int clamped_req = std::clamp(requested_slots, min_slots, kMaxBorrowSlots);
    plan.requested_slots = clamped_req;

    // Collect contiguous tail slots from the highest layer downward.
    std::vector<BorrowedSlot> rev_slots;
    uint64_t expected_end = 0;
    bool have_end = false;
    for (int li = static_cast<int>(layers.size()) - 1;
         li >= 0 && static_cast<int>(rev_slots.size()) < clamped_req; --li) {
        const auto& lay = layers[static_cast<size_t>(li)];
        if (lay.n_res_slots <= 0 || lay.slot_stride != stride) continue;
        const uint64_t lay_end = lay.vram_base_off +
                                 static_cast<uint64_t>(lay.n_res_slots) * static_cast<uint64_t>(stride);
        if (have_end && lay_end != expected_end) break;
        for (int vs = lay.n_res_slots - 1;
             vs >= 0 && static_cast<int>(rev_slots.size()) < clamped_req; --vs) {
            BorrowedSlot bs;
            bs.rank          = rank;
            bs.layer         = lay.layer;
            bs.vram_slot     = vs;
            bs.vram_byte_off = lay.vram_base_off +
                               static_cast<uint64_t>(vs) * static_cast<uint64_t>(stride);
            bs.byte_len      = stride;
            if (static_cast<size_t>(vs) < lay.slot_to_local_exp.size()) {
                bs.local_exp = lay.slot_to_local_exp[static_cast<size_t>(vs)];
            }
            if (static_cast<size_t>(vs) < lay.slot_mmap_src.size()) {
                bs.mmap_src = lay.slot_mmap_src[static_cast<size_t>(vs)];
            }
            expected_end = bs.vram_byte_off;
            have_end = true;
            rev_slots.push_back(bs);
        }
    }

    if (rev_slots.size() < 2u) return plan;
    if ((rev_slots.size() & 1u) != 0u) rev_slots.pop_back();
    std::reverse(rev_slots.begin(), rev_slots.end());

    plan.contiguous_slab    = true;
    plan.slab_base_vram_off = rev_slots.front().vram_byte_off;
    plan.max_slot_stride    = stride;
    plan.borrowed_slots     = static_cast<int>(rev_slots.size());
    plan.ring_slots_per_buf = plan.borrowed_slots / kRingBuffers;
    plan.total_borrowed_bytes = static_cast<size_t>(plan.borrowed_slots) * stride;
    plan.slots              = std::move(rev_slots);
    plan.slot_vram_offs.resize(plan.slots.size());
    for (size_t i = 0; i < plan.slots.size(); ++i) {
        plan.slot_vram_offs[i] = plan.slots[i].vram_byte_off;
    }
    return plan;
}

// Abstract transport callbacks so the exact same borrow/stream/restore state machine runs in
// both pure-C++20 host unit tests and live HIP prefill (strictly via R.dma_pin[r][0..1] + R.dma_st[r]).
struct LoanTransportOps {
    // Copy from device pool offset into caller's pinned bounce buffer (D2H via pinned bounce, §1.9).
    std::function<bool(int rank, void* pin_dst, uint64_t vram_off, size_t nbytes)> d2h_to_pin;
    // Copy from caller's pinned bounce buffer into device pool offset (H2D via R.dma_st[r], §2.6).
    std::function<bool(int rank, uint64_t vram_off, const void* pin_src, size_t nbytes, int pin_slot)> h2d_from_pin;
    // Sync existing R.dma_st[r] stream before reusing a pinned bounce slot or entering decode token 1.
    std::function<bool(int rank)> sync_dma_stream;
    // Required whenever Tier-4 NV-W4 MTYPE_UC staging is touched (GUARDRAILS §1.17, §3.19).
    std::function<void(int rank)> notify_uc_staging_used;
    // Existing 2-slot pinned host bounce buffers R.dma_pin[r][0..1] (0 B permanent cold-expert RAM).
    uint8_t* dma_pin[kMaxRanks][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    size_t   dma_pin_bytes[kMaxRanks] = {0u, 0u};
};

// Borrowed-slot dual-PCIe cold-MoE prefill session with RAII restore before decode token 1.
class PfLoanSession {
public:
    PfLoanSession() = default;
    ~PfLoanSession() {
        // Failsafe restore if caller forgot to call restore_before_decode().
        if (active_) {
            (void)restore_before_decode(false);
        }
    }

    PfLoanSession(const PfLoanSession&) = delete;
    PfLoanSession& operator=(const PfLoanSession&) = delete;

    bool active() const noexcept { return active_; }
    const LoanStats& stats() const noexcept { return stats_; }
    const LoanPlan& plan(int r) const noexcept { return plans_[r & 1]; }

    // Begin borrowing tail decode slots across `n_ranks` GPUs.
    // Captures FNV-1a checksums and temporary host backups (0 B backup for mmap-backed slots).
    bool begin_borrow(int n_ranks,
                      const LoanPlan plans_in[kMaxRanks],
                      const LoanTransportOps& ops,
                      bool compute_fnv1a) {
        if (active_) return false;
        if (n_ranks < 1 || n_ranks > kMaxRanks) return false;
        if (!ops.h2d_from_pin || !ops.sync_dma_stream) return false;

        n_ranks_ = n_ranks;
        ops_ = ops;
        stats_.perm_pinned_cold_bytes = 0;
        stats_.new_streams_created    = 0;

        for (int r = 0; r < n_ranks_; ++r) {
            plans_[r] = plans_in[r];
            backup_buf_[r].clear();
            ring_cursor_[r] = 0;
            if (plans_[r].borrowed_slots <= 0) continue;

            if (!ops_.dma_pin[r][0] || !ops_.dma_pin[r][1] || ops_.dma_pin_bytes[r] == 0u) {
                // GUARDRAILS §2.6: NEVER fall back to unpinned pageable hipMemcpyAsync!
                return false;
            }

            // Compute required non-mmap temporary backup bytes (pageable host RAM, freed at restore).
            size_t need_backup = 0;
            for (const auto& bs : plans_[r].slots) {
                if (bs.mmap_src == nullptr) need_backup += bs.byte_len;
            }
            backup_buf_[r].resize(need_backup);
            size_t bk_cur = 0;

            for (auto& bs : plans_[r].slots) {
                if (bs.mmap_src != nullptr) {
                    bs.uses_backup = false;
                    bs.backup_off  = 0;
                    if (compute_fnv1a) {
                        bs.fnv1a_before = fnv1a_64(bs.mmap_src, bs.byte_len);
                    }
                } else {
                    if (!ops_.d2h_to_pin) return false;
                    bs.uses_backup = true;
                    bs.backup_off  = bk_cur;
                    uint8_t* dst = backup_buf_[r].data() + bk_cur;
                    uint64_t h = 14695981039346656037ull;
                    size_t off = 0;
                    while (off < bs.byte_len) {
                        const size_t chunk = std::min(bs.byte_len - off, ops_.dma_pin_bytes[r]);
                        if (!ops_.d2h_to_pin(r, ops_.dma_pin[r][0], bs.vram_byte_off + off, chunk)) {
                            return false;
                        }
                        if (!ops_.sync_dma_stream(r)) return false;
                        std::memcpy(dst + off, ops_.dma_pin[r][0], chunk);
                        if (compute_fnv1a) h = fnv1a_64_update(h, ops_.dma_pin[r][0], chunk);
                        off += chunk;
                        ++stats_.pin_bounce_chunks;
                    }
                    if (compute_fnv1a) bs.fnv1a_before = h;
                    bk_cur += bs.byte_len;
                }
            }
        }

        active_ = true;
        ++stats_.borrows_started;
        return true;
    }

    // Stream active (ecnt[li] > 0) cold experts into the double-buffered borrowed GPU ring
    // strictly through existing R.dma_pin[r][0..1]. Tier-4 NVMe experts stay on NV-W4 MTYPE_UC
    // P2P and call notify_uc_staging_used(r) per GUARDRAILS §1.17 & §3.19.
    // Returns the borrowed-slot VRAM offset assigned to each streamed Tier-3 expert (or UINT64_MAX
    // if skipped because ecnt==0 or deferred to Tier-4 MTYPE_UC).
    bool stream_active_cold_layer(int rank,
                                  const std::vector<ActiveColdJob>& jobs,
                                  const uint32_t* ecnt_layer,
                                  int n_local_experts,
                                  std::vector<uint64_t>& out_vram_offs) {
        out_vram_offs.assign(jobs.size(), ~uint64_t(0));
        if (!active_ || rank < 0 || rank >= n_ranks_) return false;
        const LoanPlan& pl = plans_[rank];
        if (pl.borrowed_slots <= 0) return true;

        bool touched_uc = false;
        for (size_t ji = 0; ji < jobs.size(); ++ji) {
            const ActiveColdJob& job = jobs[ji];
            if (ecnt_layer != nullptr &&
                (job.local_exp < 0 || job.local_exp >= n_local_experts ||
                 ecnt_layer[job.local_exp] == 0u)) {
                ++stats_.t3_experts_skipped_idle;
                continue;
            }
            if (job.is_tier4) {
                // Tier-4 NVMe stays strictly on NV-W4 MTYPE_UC HipFile P2P (§1.17).
                if (!touched_uc) {
                    if (ops_.notify_uc_staging_used) ops_.notify_uc_staging_used(rank);
                    ++stats_.uc_invalidations;
                    touched_uc = true;
                }
                ++stats_.t4_experts_deferred_uc;
                continue;
            }
            if (!job.host_src || job.byte_len == 0u) return false;

            // Pick next slot in double-buffered borrowed ring.
            const size_t ring_idx = ring_cursor_[rank] % static_cast<size_t>(pl.borrowed_slots);
            ++ring_cursor_[rank];
            const BorrowedSlot& dst_slot = pl.slots[ring_idx];
            if (job.byte_len > dst_slot.byte_len) return false;

            // Tile through existing R.dma_pin[rank][0..1] (§2.6, 0 B permanent pinned RAM).
            size_t off = 0;
            int pslot = static_cast<int>(ring_idx & 1u);
            while (off < job.byte_len) {
                const size_t chunk = std::min(job.byte_len - off, ops_.dma_pin_bytes[rank]);
                if (!ops_.sync_dma_stream(rank)) return false;
                std::memcpy(ops_.dma_pin[rank][pslot], job.host_src + off, chunk);
                if (!ops_.h2d_from_pin(rank, dst_slot.vram_byte_off + off,
                                       ops_.dma_pin[rank][pslot], chunk, pslot)) {
                    return false;
                }
                ++stats_.pin_bounce_chunks;
                off += chunk;
                pslot ^= 1;
            }
            out_vram_offs[ji] = dst_slot.vram_byte_off;
            ++stats_.t3_experts_streamed;
        }
        return true;
    }

    // Restore every borrowed static decode expert slot asynchronously via SDMA BEFORE decode token 1.
    // When verify_fnv1a == true, reads back through R.dma_pin[r][0] (0 pageable D2H per §1.9) and
    // verifies exact byte-for-byte FNV-1a restoration.
    bool restore_before_decode(bool verify_fnv1a) {
        if (!active_) return true;
        bool all_ok = true;

        for (int r = 0; r < n_ranks_; ++r) {
            const LoanPlan& pl = plans_[r];
            int pslot = 0;
            for (const auto& bs : pl.slots) {
                const uint8_t* src = bs.uses_backup
                                         ? (backup_buf_[r].data() + bs.backup_off)
                                         : bs.mmap_src;
                if (!src) {
                    all_ok = false;
                    continue;
                }
                size_t off = 0;
                while (off < bs.byte_len) {
                    const size_t chunk = std::min(bs.byte_len - off, ops_.dma_pin_bytes[r]);
                    if (!ops_.sync_dma_stream(r)) { all_ok = false; break; }
                    std::memcpy(ops_.dma_pin[r][pslot], src + off, chunk);
                    if (!ops_.h2d_from_pin(r, bs.vram_byte_off + off,
                                           ops_.dma_pin[r][pslot], chunk, pslot)) {
                        all_ok = false;
                        break;
                    }
                    ++stats_.pin_bounce_chunks;
                    off += chunk;
                    pslot ^= 1;
                }
            }
            if (!ops_.sync_dma_stream(r)) all_ok = false;

            if (verify_fnv1a) {
                if (!ops_.d2h_to_pin) {
                    all_ok = false;
                } else {
                    for (const auto& bs : pl.slots) {
                        uint64_t h = 14695981039346656037ull;
                        size_t off = 0;
                        bool rd_ok = true;
                        while (off < bs.byte_len) {
                            const size_t chunk = std::min(bs.byte_len - off, ops_.dma_pin_bytes[r]);
                            if (!ops_.d2h_to_pin(r, ops_.dma_pin[r][0], bs.vram_byte_off + off, chunk) ||
                                !ops_.sync_dma_stream(r)) {
                                rd_ok = false;
                                break;
                            }
                            h = fnv1a_64_update(h, ops_.dma_pin[r][0], chunk);
                            off += chunk;
                        }
                        if (rd_ok && h == bs.fnv1a_before) {
                            ++stats_.fnv_verified_ok;
                        } else {
                            ++stats_.fnv_verified_bad;
                            all_ok = false;
                        }
                    }
                }
            }

            // Release temporary pageable host backup immediately -> 0 B retained host RAM.
            std::vector<uint8_t>().swap(backup_buf_[r]);
        }

        active_ = false;
        ++stats_.restores_completed;
        return all_ok;
    }

private:
    bool             active_ = false;
    int              n_ranks_ = 0;
    LoanPlan         plans_[kMaxRanks];
    LoanTransportOps ops_;
    std::vector<uint8_t> backup_buf_[kMaxRanks];
    size_t           ring_cursor_[kMaxRanks] = {0u, 0u};
    LoanStats        stats_;
};

// RAII guard guaranteeing borrowed static decode slots are always restored before decode token 1
// (including early error returns from prefill).
struct LoanRestoreGuard {
    PfLoanSession* sess = nullptr;
    bool verify_fnv1a = false;
    bool ok = true;

    LoanRestoreGuard(PfLoanSession* s, bool verify) noexcept : sess(s), verify_fnv1a(verify) {}
    ~LoanRestoreGuard() {
        if (sess && sess->active()) {
            ok = sess->restore_before_decode(verify_fnv1a);
        }
    }
    bool restore_now() {
        if (sess && sess->active()) {
            ok = sess->restore_before_decode(verify_fnv1a);
        }
        return ok;
    }
    LoanRestoreGuard(const LoanRestoreGuard&) = delete;
    LoanRestoreGuard& operator=(const LoanRestoreGuard&) = delete;
};

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
// Live-HIP transport adapter reusing existing R.dma_st[r] (0 new streams) and R.dma_pin[r][0..1]
// (0 B permanent pinned cold-expert RAM).
struct HipPoolLoanTarget {
    int         dev[kMaxRanks]      = {-1, -1};
    uint8_t*    vram_base[kMaxRanks]= {nullptr, nullptr};
    hipStream_t dma_st[kMaxRanks]   = {nullptr, nullptr};
    uint8_t*    dma_pin[kMaxRanks][2] = {{nullptr, nullptr}, {nullptr, nullptr}};
    size_t      dma_pin_bytes[kMaxRanks] = {0u, 0u};
    std::function<void(int)> notify_uc_cb;
};

inline LoanTransportOps make_hip_loan_ops(const HipPoolLoanTarget& tgt) {
    LoanTransportOps ops;
    for (int r = 0; r < kMaxRanks; ++r) {
        ops.dma_pin[r][0]    = tgt.dma_pin[r][0];
        ops.dma_pin[r][1]    = tgt.dma_pin[r][1];
        ops.dma_pin_bytes[r] = tgt.dma_pin_bytes[r];
    }
    ops.notify_uc_staging_used = tgt.notify_uc_cb;
    ops.d2h_to_pin = [tgt](int r, void* pin_dst, uint64_t vram_off, size_t nb) -> bool {
        if (r < 0 || r >= kMaxRanks || tgt.dev[r] < 0 || !tgt.vram_base[r] || !tgt.dma_st[r])
            return false;
        if (hipSetDevice(tgt.dev[r]) != hipSuccess) return false;
        return hipMemcpyAsync(pin_dst, tgt.vram_base[r] + vram_off, nb,
                              hipMemcpyDeviceToHost, tgt.dma_st[r]) == hipSuccess;
    };
    ops.h2d_from_pin = [tgt](int r, uint64_t vram_off, const void* pin_src, size_t nb, int) -> bool {
        if (r < 0 || r >= kMaxRanks || tgt.dev[r] < 0 || !tgt.vram_base[r] || !tgt.dma_st[r])
            return false;
        if (hipSetDevice(tgt.dev[r]) != hipSuccess) return false;
        return hipMemcpyAsync(tgt.vram_base[r] + vram_off, pin_src, nb,
                              hipMemcpyHostToDevice, tgt.dma_st[r]) == hipSuccess;
    };
    ops.sync_dma_stream = [tgt](int r) -> bool {
        if (r < 0 || r >= kMaxRanks || tgt.dev[r] < 0 || !tgt.dma_st[r]) return false;
        if (hipSetDevice(tgt.dev[r]) != hipSuccess) return false;
        return hipStreamSynchronize(tgt.dma_st[r]) == hipSuccess;
    };
    return ops;
}
#endif

}  // namespace loan
}  // namespace v055
}  // namespace gx
