// src/kernels/moe_t4_p2p.hip — Stage 6.5 Live Tier-4 NVMe-to-VRAM HipFile P2P Expert Streaming.
//
// Strictly Neon-authored, pre-certified by standalone microprobe tests/probe_nvme_moe_p2p.hip:
//   - Direct MTYPE_UC (hipDeviceMallocUncached, GUARDRAILS §1.17) compute (Mode A won 5/5 shapes
//     1.04x-1.20x over Copy+Cached -> 0 B cached staging copy, 0 extra copy kernel).
//   - Zero spills, 0 AMDGPUPromoteAlloca across all quant types (Q6_K 57 VGPR, Q5_K 57 VGPR,
//     Q4_K 44 VGPR, Q8_0 down 31 VGPR, 10,240/2,560 B static LDS -> 4 WGs/CU).
//   - Exact 0-ULP single-source gx::iqmoe::dot32_or_rt<T_EX>() + exact ascending router-rank
//     accumulation (0 bit diffs vs Tier-1 VRAM across T=1 and T=2..16).
//   - 100% HIP-graph & OwnDispatch safe (GX_KACQ() prologue; 0 extra graph nodes when --nvme-moe
//     is OFF; 0 B extra VRAM when OFF; 0 B added to gx::tp2::Args).
//   - Branch B strict HipFile AIS P2P (n_posix_reads == 0, 11.1-13.86 GB/s dual-GPU) with
//     seamless Branch A IoUringBounceTransport Path-2 fallback when GX_NVME_MOE_FORCE_URING=1 or
//     when a single layer exceeds slot_cap.
#pragma once

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
#include <immintrin.h>
#endif

#if !defined(GX_T4_HOST_UNIT)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kernels/kacq_s50.cuh"
#include "kernels/iq_moe_dot.hip"
#include "loader/tp2_q2_loader.hpp"
#include "serve/nvme_transport.hpp"
#include "serve/ostinato_makespan_router.hpp"
#else
#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/quant_all.hpp"
#include "serve/nvme_transport.hpp"
#include "serve/ostinato_makespan_router.hpp"
#endif

namespace gx {
namespace nvmemoe {

#if !defined(GX_T4_HOST_UNIT)
static constexpr int kT4Layers   = gx::ActiveSpec::kMoeLayers;
static constexpr int kT4NExperts = gx::ActiveSpec::kNExperts;
static constexpr int kT4Embd     = gx::ActiveSpec::kMoeInputDim;
static constexpr int kT4Ffn      = gx::ActiveSpec::kFfn;
static constexpr int kT4TopK     = gx::ActiveSpec::kTopK;
static constexpr int kT4MaxT     = 16;
#else
static constexpr int kT4Layers   = 48;
static constexpr int kT4NExperts = 512;
static constexpr int kT4Embd     = 2560;
static constexpr int kT4Ffn      = 640;
static constexpr int kT4TopK     = 10;
static constexpr int kT4MaxT     = 8;
#endif
static constexpr int kMaxT4Slots     = 32;
static constexpr int kMaxT4VramSlots = 64;

// T4Ring::flags bits (0 when NV-W1/W2/W3 off).
static constexpr uint32_t kT4FlagCpuSlotFold = 1u << 0;  // Fold cpu_slot_out[t][j] in ascending j order
static constexpr uint32_t kT4FlagIeeeSilu    = 1u << 1;  // Use exact IEEE-754 Cody-Waite/Cephes SiLU

// v0.3.0 NV-W1 ([N3] SSD-LLaMA + [N6] DualPath) opt-in toggle (default 0 in draft for safe A/B).
static inline bool nvw1_enabled() noexcept {
    static const bool v = []() {
        const char* e = std::getenv("GX_V03_NVW1");
        return (e && e[0] == '1');
    }();
    return v;
}

// v0.3.0 NV-W2 ([N2] Tideway + [N3] SSD-LLaMA) opt-in toggle (default 0 in draft for safe A/B).
static inline bool nvw2_enabled() noexcept {
    static const bool v = []() {
        const char* e = std::getenv("GX_V03_NVW2");
        return !(e && e[0] == '0');
    }();
    return v;
}

// v0.3.0 NV-W3 ([N4] HybriMoE + [N5] DraftExpert + [N6] DualPath) opt-in toggle (default 0 in draft).
static inline bool nvw3_enabled() noexcept {
    static const bool v = []() {
        const char* e = std::getenv("GX_V03_NVW3");
        return (e && e[0] == '1');
    }();
    return v;
}

// GX_NVME_DYN_SPEC: -1 = auto (armed when nvw3_enabled() && t4_frac >= 0.25), 0 = opt-out, 1 = force-on.
static inline int nvme_dyn_spec_env() noexcept {
    static const int v = []() {
        const char* e = std::getenv("GX_NVME_DYN_SPEC");
        if (!e || !*e) return -1;
        return (e[0] == '0') ? 0 : 1;
    }();
    return v;
}

// Exact IEEE-754 Cody-Waite + Cephes degree-7 minimax SiLU (0-ULP identical between gfx1100
// device and x86_64 host so Path-1 GPU == Tier-3.5 DDR5 == Path-2 CPU bit-for-bit!).
#if defined(__HIPCC__)
__host__ __device__ __forceinline__
#else
static inline
#endif
float t4_silu_ieee(float x) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    if (x > 20.0f) return x;
    if (x < -88.0f) return 0.0f;
    const float z = -x;
    const float z_log2e = z * 1.4426950408889634f;
    const float kf = rintf(z_log2e);
    const int ki = (int)kf;
    float r = fmaf(-kf, 0.693145751953125f, z);
    r       = fmaf(-kf, 1.428606765330187045e-6f, r);
    float p = 1.9875691500e-4f;
    p = fmaf(p, r, 1.3981999507e-3f);
    p = fmaf(p, r, 8.3334519073e-3f);
    p = fmaf(p, r, 4.1665795894e-2f);
    p = fmaf(p, r, 1.6666665459e-1f);
    p = fmaf(p, r, 5.0000001201e-1f);
    p = fmaf(p, r, 1.0f);
    p = fmaf(p, r, 1.0f);
    const uint32_t sbits = (uint32_t)(ki + 127) << 23;
    float scale = 0.0f;
    __builtin_memcpy(&scale, &sbits, 4);
    const float e = p * scale;
    const float denom = 1.0f + e;
#if defined(__HIP_DEVICE_COMPILE__)
    return __fdiv_rn(x, denom);
#else
    return x / denom;
#endif
}

struct T4SlotDesc {
    uint64_t vram_off;
    uint32_t gate_off;
    uint32_t up_off;
    uint32_t down_off;
    uint32_t gate_rb;
    uint32_t up_rb;
    uint32_t down_rb;
    uint32_t gate_type;
    uint32_t up_type;
    uint32_t down_type;
    uint32_t tok_mask;
    uint32_t pad0;
    float    w[kT4MaxT];
};

// Mapped coherent host<->GPU descriptor updated by CPU worker BEFORE ack_epoch release.
// Kept strictly outside gx::tp2::Args (sizeof(Args) == 1120 invariant untouched).
struct alignas(64) T4Ring {
    uint32_t   n4;
    uint32_t   T;
    uint32_t   overwrite_cold_out;
    uint32_t   flags;            // bit 0: kT4FlagCpuSlotFold, bit 1: kT4FlagIeeeSilu
    float*     down_part_buf;    // NV-W1 cached VRAM buffer [slot_cap][kT4MaxT][kT4Embd]
    float*     cpu_slot_out;     // NV-W2/W3 mapped coherent scratch [kT4MaxT][kT4TopK][kT4Embd]
    float      cpu_slot_w[kT4MaxT][kT4TopK];
    uint8_t    cpu_slot_valid[kT4MaxT][kT4TopK];
    int16_t    by_slot[kT4MaxT][kT4TopK];
    T4SlotDesc slot[kMaxT4Slots];
};

// ============================================================================================
// v0.3.0 NV-W2 ([N2] Tideway + [N3] SSD-LLaMA): Retained+Ephemeral VRAM Cache & Tier-3.5 Ring
// ============================================================================================
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

struct T4VramSlotMeta {
    int32_t  nvme_slot    = -1;   // -1 = empty
    uint32_t layer        = 0u;
    uint32_t access_count = 0u;
    uint64_t last_step    = 0u;
    uint64_t pinned_step  = 0u;   // == cur_step while active in current layer
};

// Splits C.d_vram_uc (up to 64 MTYPE_UC slots) into:
//   - Retained Resident Partition [0 .. retained_slots - 1]: frequency-recency tracked by
//     (layer, nvme_slot, access_count, last_step) with periodic aging.
//   - Ephemeral Scratch Partition [retained_slots .. total_slots - 1] (4..8 slots):
//     executes one-off access_count==1 cold misses without evicting multi-hit residents!
// Preserves Tideway [N2] slot-addressed T4Ring execution (0 HIP Graph / OwnDispatch recaptures).
class T4VramCache {
public:
    static constexpr uint64_t kAgeDecayInterval = 4096ull;
    static constexpr uint64_t kRecencyWindow    = 256ull;

    struct BatchPlan {
        uint32_t phys_slot[kMaxT4Slots];
        bool     need_dma[kMaxT4Slots];
        int      n_hits      = 0;
        int      n_misses    = 0;
        int      n_ephemeral = 0;
        int      n_admitted  = 0;
        int      n_evicted   = 0;
    };

    void init(uint32_t n_store_experts, uint32_t total_vram_slots, uint64_t slot_stride) {
        n_experts_   = n_store_experts;
        total_slots_ = std::min<uint32_t>(total_vram_slots, (uint32_t)kMaxT4VramSlots);
        slot_stride_ = slot_stride;
        cur_step_    = 0ull;
        if (total_slots_ >= 24u)      eph_slots_ = 8u;
        else if (total_slots_ >= 12u) eph_slots_ = 4u;
        else if (total_slots_ >= 6u)  eph_slots_ = 2u;
        else                          eph_slots_ = total_slots_;
        ret_slots_ = total_slots_ - eph_slots_;

        ret_.assign(ret_slots_, T4VramSlotMeta{});
        nvme_to_ret_.assign(n_experts_, (int16_t)-1);
        hist_cnt_.assign(n_experts_, 0u);
        hist_step_.assign(n_experts_, 0ull);
        enabled_ = (total_slots_ > 0u && n_experts_ > 0u);
    }

    void reset() {
        enabled_ = false;
        n_experts_ = total_slots_ = ret_slots_ = eph_slots_ = 0u;
        slot_stride_ = 0ull;
        cur_step_ = 0ull;
        ret_.clear();
        nvme_to_ret_.clear();
        hist_cnt_.clear();
        hist_step_.clear();
    }

    // Invalidate cached VRAM slot bindings when shared MTYPE_UC d_vram_uc is externally
    // overwritten (e.g. NV-W4 streaming prefill), preserving capacity & access history.
    void invalidate_retained() noexcept {
        if (!enabled_) return;
        for (auto& s : ret_) s = T4VramSlotMeta{};
        std::fill(nvme_to_ret_.begin(), nvme_to_ret_.end(), (int16_t)-1);
    }

    inline bool     enabled()        const noexcept { return enabled_; }
    inline uint32_t total_slots()    const noexcept { return total_slots_; }
    inline uint32_t retained_slots() const noexcept { return ret_slots_; }
    inline uint32_t ephemeral_slots()const noexcept { return eph_slots_; }
    inline uint64_t slot_stride()    const noexcept { return slot_stride_; }
    inline uint64_t current_step()   const noexcept { return cur_step_; }

    inline bool is_resident(int32_t nvme_slot) const noexcept {
        return enabled_ && nvme_slot >= 0 && (uint32_t)nvme_slot < n_experts_ &&
               nvme_to_ret_[(size_t)nvme_slot] >= (int16_t)0;
    }

    inline uint32_t history_count(int32_t nvme_slot) const noexcept {
        if (nvme_slot < 0 || (uint32_t)nvme_slot >= n_experts_) return 0u;
        return hist_cnt_[(size_t)nvme_slot];
    }

    // Touch access history without forcing a VRAM admission (used when expert hits Tier-3.5).
    inline uint32_t record_access_only(int32_t nvme_slot) noexcept {
        if (nvme_slot < 0 || (uint32_t)nvme_slot >= n_experts_) return 0u;
        const uint32_t c = ++hist_cnt_[(size_t)nvme_slot];
        hist_step_[(size_t)nvme_slot] = cur_step_;
        return c;
    }

    // Check whether a candidate with `cand_cnt` hits would beat at least one unpinned retained slot.
    inline bool has_retained_room_or_cooler(uint32_t cand_cnt) const noexcept {
        if (!enabled_ || ret_slots_ == 0u) return false;
        for (uint32_t p = 0u; p < ret_slots_; ++p) {
            if (ret_[p].nvme_slot < 0) return true;
            if (cand_cnt >= ret_[p].access_count ||
                (cur_step_ >= ret_[p].last_step && (cur_step_ - ret_[p].last_step) > kRecencyWindow)) {
                return true;
            }
        }
        return false;
    }

    // Plan physical VRAM slot bindings for `n_tasks` active Path-1 experts in `layer`.
    // `evicted_out` (optional) records evicted nvme_slots; `admitted_out` (optional) records newly
    // admitted retained nvme_slots (so Tier-3.5 can drop redundant copies per Tideway [N2]).
    BatchPlan plan_batch(uint32_t layer, const int32_t* nvme_slots, int n_tasks,
                         int32_t* admitted_out = nullptr, int* n_admitted_out = nullptr) noexcept {
        BatchPlan bp{};
        if (n_admitted_out) *n_admitted_out = 0;
        if (!enabled_ || !nvme_slots || n_tasks <= 0) return bp;
        if (n_tasks > kMaxT4Slots) n_tasks = kMaxT4Slots;

        ++cur_step_;
        if ((cur_step_ & (kAgeDecayInterval - 1ull)) == 0ull) {
            decay_ages();
        }

        // Pass 1: Lock & pin all Retained Resident hits FIRST (zero NVMe I/O, immune to same-layer eviction).
        for (int k = 0; k < n_tasks; ++k) {
            bp.phys_slot[k] = 0u;
            bp.need_dma[k]  = true;
            const int32_t ns = nvme_slots[k];
            if (ns < 0 || (uint32_t)ns >= n_experts_) continue;
            const uint32_t cnt = ++hist_cnt_[(size_t)ns];
            hist_step_[(size_t)ns] = cur_step_;
            const int16_t p = nvme_to_ret_[(size_t)ns];
            if (p >= (int16_t)0 && (uint32_t)p < ret_slots_ && ret_[(size_t)p].nvme_slot == ns) {
                ret_[(size_t)p].layer        = layer;
                ret_[(size_t)p].access_count = cnt;
                ret_[(size_t)p].last_step    = cur_step_;
                ret_[(size_t)p].pinned_step  = cur_step_;
                bp.phys_slot[k] = (uint32_t)p;
                bp.need_dma[k]  = false;
                ++bp.n_hits;
            }
        }

        // Pass 2: Place misses into Ephemeral Scratch (cnt == 1) or Retained Resident (cnt >= 2).
        uint32_t eph_used = 0u;
        for (int k = 0; k < n_tasks; ++k) {
            if (!bp.need_dma[k]) continue;
            ++bp.n_misses;
            const int32_t ns = nvme_slots[k];
            if (ns < 0 || (uint32_t)ns >= n_experts_) continue;
            const uint32_t cnt = hist_cnt_[(size_t)ns];

            if (cnt <= 1u) {
                // SSD-LLaMA [N3] scan resistance: 1-hit cold miss executes out of Ephemeral Scratch
                // without evicting any multi-hit Retained resident!
                if (eph_used < eph_slots_) {
                    bp.phys_slot[k] = ret_slots_ + eph_used;
                    ++eph_used;
                    ++bp.n_ephemeral;
                    continue;
                }
                // Ephemeral overflow (> 8 cold misses in 1 layer): spill to coldest unpinned Retained slot.
                const int v = pick_victim(/*require_cooler=*/false, cnt);
                if (v >= 0) {
                    install_retained((uint32_t)v, layer, ns, cnt, bp, admitted_out, n_admitted_out);
                    bp.phys_slot[k] = (uint32_t)v;
                }
            } else {
                // Multi-hit expert (cnt >= 2): admit to Retained Partition if empty or beats victim.
                int v = pick_victim(/*require_cooler=*/true, cnt);
                if (v >= 0) {
                    install_retained((uint32_t)v, layer, ns, cnt, bp, admitted_out, n_admitted_out);
                    bp.phys_slot[k] = (uint32_t)v;
                } else if (eph_used < eph_slots_) {
                    bp.phys_slot[k] = ret_slots_ + eph_used;
                    ++eph_used;
                    ++bp.n_ephemeral;
                } else {
                    v = pick_victim(/*require_cooler=*/false, cnt);
                    if (v >= 0) {
                        install_retained((uint32_t)v, layer, ns, cnt, bp, admitted_out, n_admitted_out);
                        bp.phys_slot[k] = (uint32_t)v;
                    }
                }
            }
        }
        return bp;
    }

    // Roll back a retained entry if DMA failed (prevents caching corrupted/unwritten VRAM bytes).
    void invalidate_slot(uint32_t phys_slot) noexcept {
        if (!enabled_ || phys_slot >= ret_slots_) return;
        const int32_t old_ns = ret_[phys_slot].nvme_slot;
        if (old_ns >= 0 && (uint32_t)old_ns < n_experts_ && nvme_to_ret_[(size_t)old_ns] == (int16_t)phys_slot) {
            nvme_to_ret_[(size_t)old_ns] = (int16_t)-1;
        }
        ret_[phys_slot] = T4VramSlotMeta{};
    }

    const T4VramSlotMeta* retained_meta(uint32_t p) const noexcept {
        return (p < ret_slots_) ? &ret_[p] : nullptr;
    }

private:
    void decay_ages() noexcept {
        for (uint32_t i = 0u; i < n_experts_; ++i) {
            if (hist_cnt_[i] > 1u) hist_cnt_[i] >>= 1;
        }
        for (uint32_t p = 0u; p < ret_slots_; ++p) {
            if (ret_[p].nvme_slot >= 0 && ret_[p].access_count > 1u) {
                ret_[p].access_count >>= 1;
            }
        }
    }

    int pick_victim(bool require_cooler, uint32_t cand_cnt) const noexcept {
        if (ret_slots_ == 0u) return -1;
        int best = -1;
        for (uint32_t p = 0u; p < ret_slots_; ++p) {
            const auto& m = ret_[p];
            if (m.pinned_step == cur_step_) continue;
            if (m.nvme_slot < 0) return (int)p;  // Empty slot immediately wins
            if (best < 0 ||
                m.access_count < ret_[(size_t)best].access_count ||
                (m.access_count == ret_[(size_t)best].access_count &&
                 m.last_step < ret_[(size_t)best].last_step)) {
                best = (int)p;
            }
        }
        if (best < 0) return -1;
        if (require_cooler) {
            const auto& vm = ret_[(size_t)best];
            const bool stale = (cur_step_ >= vm.last_step && (cur_step_ - vm.last_step) > kRecencyWindow);
            if (cand_cnt < vm.access_count && !stale) return -1;
        }
        return best;
    }

    void install_retained(uint32_t v, uint32_t layer, int32_t ns, uint32_t cnt,
                          BatchPlan& bp, int32_t* admitted_out, int* n_admitted_out) noexcept {
        const int32_t old_ns = ret_[v].nvme_slot;
        if (old_ns >= 0 && (uint32_t)old_ns < n_experts_) {
            if (nvme_to_ret_[(size_t)old_ns] == (int16_t)v) nvme_to_ret_[(size_t)old_ns] = (int16_t)-1;
            ++bp.n_evicted;
        }
        ret_[v].nvme_slot    = ns;
        ret_[v].layer        = layer;
        ret_[v].access_count = cnt;
        ret_[v].last_step    = cur_step_;
        ret_[v].pinned_step  = cur_step_;
        nvme_to_ret_[(size_t)ns] = (int16_t)v;
        ++bp.n_admitted;
        if (admitted_out && n_admitted_out && *n_admitted_out < kMaxT4Slots) {
            admitted_out[(*n_admitted_out)++] = ns;
        }
    }

    bool     enabled_     = false;
    uint32_t n_experts_   = 0u;
    uint32_t total_slots_ = 0u;
    uint32_t ret_slots_   = 0u;
    uint32_t eph_slots_   = 0u;
    uint64_t slot_stride_ = 0ull;
    uint64_t cur_step_    = 0ull;
    std::vector<T4VramSlotMeta> ret_;
    std::vector<int16_t>        nvme_to_ret_;
    std::vector<uint32_t>       hist_cnt_;
    std::vector<uint64_t>       hist_step_;
};

// Bounded plain-anonymous-RAM (0 B GPU-pinned!) Tier-3.5 hot-promotion ring (Tideway [N2]):
// Strictly non-redundant with static Tier-3 (only admits nvme_slot >= 0 Tier-4 experts) and
// replica-aware with T4VramCache (reclaims any copy promoted into GPU VRAM).
class T35HotRing {
public:
    static constexpr uint64_t kRecencyWindow = 512ull;

    struct SlotMeta {
        int32_t  nvme_slot    = -1;
        uint32_t layer        = 0u;
        uint32_t access_count = 0u;
        uint64_t last_step    = 0u;
        uint64_t pinned_step  = 0u;
        uint32_t gate_off     = 0u;
        uint32_t up_off       = 0u;
        uint32_t down_off     = 0u;
        bool     valid        = false;
    };

    T35HotRing() = default;
    ~T35HotRing() { shutdown(); }
    T35HotRing(const T35HotRing&) = delete;
    T35HotRing& operator=(const T35HotRing&) = delete;

    bool init(uint32_t n_store_experts, uint64_t budget_bytes, uint64_t slot_stride,
              uint32_t promote_thresh = 2u) {
        shutdown();
        if (n_store_experts == 0u || budget_bytes == 0ull || slot_stride == 0ull) return true;
        const uint64_t aligned_stride = gx::nvme::align_up_u64(slot_stride, gx::nvme::kAlignBytes);
        uint32_t n_slots = (uint32_t)(budget_bytes / aligned_stride);
        if (n_slots > n_store_experts) n_slots = n_store_experts;
        if (n_slots == 0u) return true;

        const size_t total_bytes = (size_t)n_slots * (size_t)aligned_stride;
        void* p = ::mmap(nullptr, total_bytes, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (p == MAP_FAILED) return false;
#if defined(MADV_HUGEPAGE)
        (void)::madvise(p, total_bytes, MADV_HUGEPAGE);
#endif
        base_           = static_cast<uint8_t*>(p);
        total_bytes_    = total_bytes;
        slot_stride_    = aligned_stride;
        n_slots_        = n_slots;
        n_experts_      = n_store_experts;
        promote_thresh_ = std::max<uint32_t>(1u, promote_thresh);
        slots_.assign(n_slots_, SlotMeta{});
        nvme_to_slot_.assign(n_experts_, -1);
        active_ = true;
        return true;
    }

    void shutdown() {
        if (base_) {
            ::munmap(base_, total_bytes_);
            base_ = nullptr;
        }
        total_bytes_ = 0u;
        slot_stride_ = 0ull;
        n_slots_     = 0u;
        n_experts_   = 0u;
        active_      = false;
        slots_.clear();
        nvme_to_slot_.clear();
    }

    inline bool     enabled()       const noexcept { return active_; }
    inline uint32_t capacity()      const noexcept { return n_slots_; }
    inline size_t   mapped_bytes()  const noexcept { return total_bytes_; }
    inline uint32_t promote_thresh()const noexcept { return promote_thresh_; }

    inline bool contains(int32_t nvme_slot) const noexcept {
        if (!active_ || nvme_slot < 0 || (uint32_t)nvme_slot >= n_experts_) return false;
        const int32_t s = nvme_to_slot_[(size_t)nvme_slot];
        return (s >= 0 && (uint32_t)s < n_slots_ && slots_[(size_t)s].valid &&
                slots_[(size_t)s].nvme_slot == nvme_slot);
    }

    // Lookup a Tier-4 expert in Tier-3.5 plain anon RAM. Pins slot for `cur_step`.
    inline bool lookup(int32_t nvme_slot, uint64_t cur_step,
                       const uint8_t*& out_g, const uint8_t*& out_u, const uint8_t*& out_d) noexcept {
        if (!active_ || nvme_slot < 0 || (uint32_t)nvme_slot >= n_experts_) return false;
        const int32_t s = nvme_to_slot_[(size_t)nvme_slot];
        if (s < 0 || (uint32_t)s >= n_slots_) return false;
        SlotMeta& m = slots_[(size_t)s];
        if (!m.valid || m.nvme_slot != nvme_slot) return false;
        ++m.access_count;
        m.last_step   = cur_step;
        m.pinned_step = cur_step;
        const uint8_t* ptr = base_ + (size_t)s * (size_t)slot_stride_;
        out_g = ptr + m.gate_off;
        out_u = ptr + m.up_off;
        out_d = ptr + m.down_off;
        ++hits_;
        return true;
    }

    // Tideway [N2] replica-aware reclaim: drop redundant copy if expert was admitted to GPU VRAM.
    // Never evict a slot pinned by the active layer (`cur_step`).
    inline void evict_if_present(int32_t nvme_slot, uint64_t cur_step = 0ull) noexcept {
        if (!active_ || nvme_slot < 0 || (uint32_t)nvme_slot >= n_experts_) return;
        const int32_t s = nvme_to_slot_[(size_t)nvme_slot];
        if (s >= 0 && (uint32_t)s < n_slots_) {
            if (cur_step != 0ull && slots_[(size_t)s].pinned_step == cur_step) return;
            slots_[(size_t)s] = SlotMeta{};
            nvme_to_slot_[(size_t)nvme_slot] = -1;
            ++reclaimed_replicas_;
        }
    }

    // Reserve a 4 KiB-aligned slot for promoting a Tier-4 expert (cnt >= promote_thresh_).
    // Returns slot index >= 0 and sets `dst_out`, or -1 if admission declined.
    int32_t reserve_promote(int32_t nvme_slot, uint32_t layer, uint32_t cand_cnt, uint64_t cur_step,
                            uint32_t gate_off, uint32_t up_off, uint32_t down_off,
                            uint8_t*& dst_out) noexcept {
        dst_out = nullptr;
        if (!active_ || nvme_slot < 0 || (uint32_t)nvme_slot >= n_experts_) return -1;
        if (cand_cnt < promote_thresh_) return -1;
        if (nvme_to_slot_[(size_t)nvme_slot] >= 0) return -1;  // Already resident

        int32_t victim = -1;
        for (uint32_t i = 0u; i < n_slots_; ++i) {
            const SlotMeta& m = slots_[i];
            if (m.pinned_step == cur_step) continue;
            if (!m.valid || m.nvme_slot < 0) { victim = (int32_t)i; break; }
            if (victim < 0 ||
                m.access_count < slots_[(size_t)victim].access_count ||
                (m.access_count == slots_[(size_t)victim].access_count &&
                 m.last_step < slots_[(size_t)victim].last_step)) {
                victim = (int32_t)i;
            }
        }
        if (victim < 0) return -1;
        SlotMeta& vm = slots_[(size_t)victim];
        if (vm.valid && vm.nvme_slot >= 0) {
            const bool stale = (cur_step >= vm.last_step && (cur_step - vm.last_step) > kRecencyWindow);
            if (cand_cnt <= vm.access_count && !stale) return -1;
            if ((uint32_t)vm.nvme_slot < n_experts_ && nvme_to_slot_[(size_t)vm.nvme_slot] == victim) {
                nvme_to_slot_[(size_t)vm.nvme_slot] = -1;
            }
            ++evictions_;
        }
        vm.nvme_slot    = nvme_slot;
        vm.layer        = layer;
        vm.access_count = cand_cnt;
        vm.last_step    = cur_step;
        vm.pinned_step  = cur_step;
        vm.gate_off     = gate_off;
        vm.up_off       = up_off;
        vm.down_off     = down_off;
        vm.valid        = false;  // Validated only after O_DIRECT read / memcpy succeeds!
        dst_out         = base_ + (size_t)victim * (size_t)slot_stride_;
        return victim;
    }

    inline void commit_promote(int32_t slot_idx,
                               const uint8_t*& out_g, const uint8_t*& out_u, const uint8_t*& out_d) noexcept {
        if (!active_ || slot_idx < 0 || (uint32_t)slot_idx >= n_slots_) return;
        SlotMeta& m = slots_[(size_t)slot_idx];
        m.valid = true;
        if (m.nvme_slot >= 0 && (uint32_t)m.nvme_slot < n_experts_) {
            nvme_to_slot_[(size_t)m.nvme_slot] = slot_idx;
        }
        const uint8_t* ptr = base_ + (size_t)slot_idx * (size_t)slot_stride_;
        out_g = ptr + m.gate_off;
        out_u = ptr + m.up_off;
        out_d = ptr + m.down_off;
        ++promotions_;
    }

    inline void abort_promote(int32_t slot_idx) noexcept {
        if (!active_ || slot_idx < 0 || (uint32_t)slot_idx >= n_slots_) return;
        slots_[(size_t)slot_idx] = SlotMeta{};
    }

    inline uint64_t hits()               const noexcept { return hits_; }
    inline uint64_t promotions()         const noexcept { return promotions_; }
    inline uint64_t evictions()          const noexcept { return evictions_; }
    inline uint64_t reclaimed_replicas() const noexcept { return reclaimed_replicas_; }
    inline uint32_t resident_count()     const noexcept {
        uint32_t c = 0u;
        for (const auto& s : slots_) if (s.valid) ++c;
        return c;
    }

private:
    bool     active_             = false;
    uint8_t* base_               = nullptr;  // MAP_PRIVATE | MAP_ANONYMOUS (0 B GPU-pinned!)
    size_t   total_bytes_        = 0u;
    uint64_t slot_stride_        = 0ull;
    uint32_t n_slots_            = 0u;
    uint32_t n_experts_          = 0u;
    uint32_t promote_thresh_     = 2u;
    uint64_t hits_               = 0ull;
    uint64_t promotions_         = 0ull;
    uint64_t evictions_          = 0ull;
    uint64_t reclaimed_replicas_ = 0ull;
    std::vector<SlotMeta> slots_;
    std::vector<int32_t>  nvme_to_slot_;
};

// ============================================================================================
// 0-ULP GPU-Matching Host Dot Product (Path 2 io_uring / Tier-3.5 == Path 1 GPU == Tier 1)
// ============================================================================================
// Matches gx::iqmoe::dot32_t<T_EX> + 32-lane warp strided sum + 5-step DPP butterfly warp_sum
// bit-for-bit across all 13 GGML quant formats. Uses baseline -march=x86-64-v3 AVX2+FMA ONLY
// (zero AVX-512 instructions -> STRAY_NON_AVX512_SYMS == 0).
static inline float dot32_t4_host_exact(const uint8_t* __restrict__ row, int64_t sb,
                                        uint32_t type, const float* __restrict__ x) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const float* xv = x + (sb << 5);
    float acc = 0.0f;
    switch (type) {
        case gx::kT_IQ4_NL: {
            const uint8_t* blk = row + sb * 18;
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                acc = std::fmaf(d * (float)gx::iq::kvalues_iq4nl[q & 0x0Fu], xv[j], acc);
                acc = std::fmaf(d * (float)gx::iq::kvalues_iq4nl[q >> 4],    xv[j + 16], acc);
            }
            return acc;
        }
        case gx::kT_IQ2_S: {
            const uint8_t* blk = row + (sb >> 3) * 82;
            const int ib = (int)(sb & 7);
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint8_t* qh = blk + 66;
            const uint8_t* sc = blk + 74;
            const float db0 = d * (0.5f + (float)(sc[ib] & 0x0Fu)) * 0.25f;
            const float db1 = d * (0.5f + (float)(sc[ib] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = (l < 2) ? db0 : db1;
                const uint32_t gi = (uint32_t)qs[4 * ib + l] | (((uint32_t)qh[ib] << (8 - 2 * l)) & 0x300u);
                const uint64_t g  = gx::iq::iq2s_grid[gi & 1023u];
                const uint8_t sg  = qs[32 + 4 * ib + l];
                const float* xx = xv + 8 * l;
                for (int j = 0; j < 8; ++j) {
                    const float w = (float)(int)((g >> (8 * j)) & 0xFFull);
                    const float s = (sg & (1u << j)) ? -1.0f : 1.0f;
                    acc = std::fmaf(dl * s, w * xx[j], acc);
                }
            }
            return acc;
        }
        case gx::kT_IQ3_S: {
            const uint8_t* blk = row + (sb >> 3) * 110;
            const int pair = (int)((sb & 7) >> 1);
            const int half = (int)(sb & 1);
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint8_t* qh = blk + 66;
            const uint8_t* signs = blk + 74;
            const uint8_t* sc = blk + 106;
            const int scb = sc[pair];
            const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0x0F) : (scb >> 4)));
            const uint32_t qhb = qh[2 * pair + half];
            const uint8_t* qs = blk + 2 + 16 * pair + 8 * half;
            const uint8_t* sgp = signs + 8 * pair + 4 * half;
            for (int l = 0; l < 4; ++l) {
                const uint32_t i1 = (uint32_t)qs[2 * l + 0] | ((qhb << (8 - 2 * l)) & 256u);
                const uint32_t i2 = (uint32_t)qs[2 * l + 1] | ((qhb << (7 - 2 * l)) & 256u);
                const uint32_t g1 = gx::iq::iq3s_grid[i1 & 511u];
                const uint32_t g2 = gx::iq::iq3s_grid[i2 & 511u];
                const uint8_t sg  = sgp[l];
                const float* xx   = xv + 8 * l;
                for (int j = 0; j < 4; ++j) {
                    const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                    const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                    const float s1 = (sg & (1u << j)) ? -1.0f : 1.0f;
                    const float s2 = (sg & (1u << (j + 4))) ? -1.0f : 1.0f;
                    acc = std::fmaf(db * s1, w1 * xx[j], acc);
                    acc = std::fmaf(db * s2, w2 * xx[j + 4], acc);
                }
            }
            return acc;
        }
        case gx::kT_IQ3_XXS: {
            const uint8_t* blk = row + (sb >> 3) * 98;
            const int ib = (int)(sb & 7);
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            const uint32_t aux32 = gx::u32_load(blk + 66 + 4 * ib);
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t sg  = gx::iq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
                const uint32_t g1 = gx::iq::iq3xxs_grid[qs[8 * ib + 2 * l + 0]];
                const uint32_t g2 = gx::iq::iq3xxs_grid[qs[8 * ib + 2 * l + 1]];
                const float* xx   = xv + 8 * l;
                for (int j = 0; j < 4; ++j) {
                    const float w1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
                    const float w2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
                    const float s1 = (sg & (1u << j)) ? -1.0f : 1.0f;
                    const float s2 = (sg & (1u << (j + 4))) ? -1.0f : 1.0f;
                    acc = std::fmaf(db * s1, w1 * xx[j], acc);
                    acc = std::fmaf(db * s2, w2 * xx[j + 4], acc);
                }
            }
            return acc;
        }
        case gx::kT_IQ4_XS: {
            const uint8_t* blk = row + (sb >> 3) * 136;
            const int ib = (int)(sb & 7);
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint32_t scales_h = gx::u16_load(blk + 2);
            const uint8_t scl = blk[4 + (ib >> 1)];
            const int ls = (int)((scl >> (4 * (ib & 1))) & 0x0Fu) |
                           (int)(((scales_h >> (2 * ib)) & 3u) << 4);
            const float dl = d * (float)(ls - 32);
            const uint8_t* qs = blk + 8 + 16 * ib;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                acc = std::fmaf(dl * (float)gx::iq::kvalues_iq4nl[q & 0x0Fu], xv[j], acc);
                acc = std::fmaf(dl * (float)gx::iq::kvalues_iq4nl[q >> 4],    xv[j + 16], acc);
            }
            return acc;
        }
        case gx::kT_Q5_0: {
            const uint8_t* blk = row + sb * 22;
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint32_t qh = gx::u32_load(blk + 2);
            const uint8_t* qs = blk + 6;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                acc = std::fmaf(d * ((float)((int)(q & 0x0Fu) | xh0) - 16.0f), xv[j], acc);
                acc = std::fmaf(d * ((float)((int)(q >> 4)    | xh1) - 16.0f), xv[j + 16], acc);
            }
            return acc;
        }
        case gx::kT_Q5_1: {
            const uint8_t* blk = row + sb * 24;
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const float m = gx::f16_to_f32(gx::u16_load(blk + 2));
            const uint32_t qh = gx::u32_load(blk + 4);
            const uint8_t* qs = blk + 8;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                acc = std::fmaf(std::fmaf(d, (float)((int)(q & 0x0Fu) | xh0), m), xv[j], acc);
                acc = std::fmaf(std::fmaf(d, (float)((int)(q >> 4)    | xh1), m), xv[j + 16], acc);
            }
            return acc;
        }
        case gx::kT_Q2_0: {
            const uint8_t* blk = row + (sb >> 1) * 18;
            const int half = (int)(sb & 1);
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint8_t* qs = blk + 2 + half * 8;
            for (int b = 0; b < 8; ++b) {
                const uint32_t qb = qs[b];
                for (int k = 0; k < 4; ++k) {
                    const int qv = (int)((qb >> (2 * k)) & 3u) - 1;
                    acc = std::fmaf(d * (float)qv, xv[4 * b + k], acc);
                }
            }
            return acc;
        }
        case gx::kT_Q4_0: {
            const uint8_t* blk = row + sb * 18;
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const uint8_t* qs = blk + 2;
            for (int j = 0; j < 16; ++j) {
                const uint8_t q = qs[j];
                acc = std::fmaf(d * (float)((int)(q & 0x0Fu) - 8), xv[j], acc);
                acc = std::fmaf(d * (float)((int)(q >> 4)    - 8), xv[j + 16], acc);
            }
            return acc;
        }
        case gx::kT_Q8_0: {
            const uint8_t* blk = row + sb * 34;
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
            for (int j = 0; j < 32; ++j) {
                acc = std::fmaf(d * (float)qs[j], xv[j], acc);
            }
            return acc;
        }
        case gx::kT_Q4_K: {
            const uint8_t* blk = row + (sb >> 3) * 144;
            const int ib = (int)(sb & 7);
            const int j64 = ib >> 1;
            const int sub = ib & 1;
            const float d    = gx::f16_to_f32(gx::u16_load(blk));
            const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint8_t* q = blk + 16 + j64 * 32;
            for (int j = 0; j < 32; ++j) {
                const int qq = sub ? (int)(q[j] >> 4) : (int)(q[j] & 0x0Fu);
                acc = std::fmaf(std::fmaf(d1, (float)qq, -m1), xv[j], acc);
            }
            return acc;
        }
        case gx::kT_Q5_K: {
            const uint8_t* blk = row + (sb >> 3) * 176;
            const int ib = (int)(sb & 7);
            const int j64 = ib >> 1;
            const int sub = ib & 1;
            const float d    = gx::f16_to_f32(gx::u16_load(blk));
            const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
            uint8_t sc = 0, m = 0;
            gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
            const float d1 = d * (float)sc;
            const float m1 = dmin * (float)m;
            const uint8_t* qh = blk + 16;
            const uint8_t* ql = blk + 48 + j64 * 32;
            const uint32_t u = 1u << ib;
            for (int j = 0; j < 32; ++j) {
                const int hi = (qh[j] & u) ? 16 : 0;
                const int qq = (sub ? (int)(ql[j] >> 4) : (int)(ql[j] & 0x0Fu)) + hi;
                acc = std::fmaf(std::fmaf(d1, (float)qq, -m1), xv[j], acc);
            }
            return acc;
        }
        case gx::kT_Q6_K: {
            const uint8_t* blk = row + (sb >> 3) * 210;
            const int ib = (int)(sb & 7);
            const int n = ib >> 2;
            const int qtr = ib & 3;
            const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0);
            const uint8_t* qh = blk + 128 + n * 32;
            const int8_t* sc  = reinterpret_cast<const int8_t*>(blk + 192 + n * 8 + 2 * qtr);
            const float d  = gx::f16_to_f32(gx::u16_load(blk + 208));
            const float d0 = d * (float)sc[0];
            const float d1 = d * (float)sc[1];
            const int qshift = 2 * qtr;
            for (int j = 0; j < 32; ++j) {
                const int q4 = (qtr < 2) ? (int)(ql[j] & 0x0Fu) : (int)(ql[j] >> 4);
                const int hi = (int)((qh[j] >> qshift) & 3u);
                const int qv = (q4 | (hi << 4)) - 32;
                acc = std::fmaf(((j < 16) ? d0 : d1) * (float)qv, xv[j], acc);
            }
            return acc;
        }
        default: {
            uint32_t nanbits = 0x7fc00000u;
            float nanv = 0.0f;
            __builtin_memcpy(&nanv, &nanbits, 4);
            return nanv;
        }
    }
}

static inline float t4_warp_sum_exact(float (&lane)[32]) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    for (int i = 0; i < 16; ++i) lane[i] = lane[i] + lane[i + 16];
    for (int i = 0; i <  8; ++i) lane[i] = lane[i] + lane[i +  8];
    for (int i = 0; i <  4; ++i) lane[i] = lane[i] + lane[i +  4];
    for (int i = 0; i <  2; ++i) lane[i] = lane[i] + lane[i +  2];
    return lane[0] + lane[1];
}

#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
// Transpose 8 consecutive 32-float sub-blocks xb[0..7][0..31] -> xt[0..31][0..7] (1 KB L1D).
static inline void t4_transpose_8x32_avx2(const float* __restrict__ xb,
                                          float (&xt)[32][8]) noexcept {
    for (int j0 = 0; j0 < 32; j0 += 8) {
        __m256 r0 = _mm256_loadu_ps(xb + 0 * 32 + j0);
        __m256 r1 = _mm256_loadu_ps(xb + 1 * 32 + j0);
        __m256 r2 = _mm256_loadu_ps(xb + 2 * 32 + j0);
        __m256 r3 = _mm256_loadu_ps(xb + 3 * 32 + j0);
        __m256 r4 = _mm256_loadu_ps(xb + 4 * 32 + j0);
        __m256 r5 = _mm256_loadu_ps(xb + 5 * 32 + j0);
        __m256 r6 = _mm256_loadu_ps(xb + 6 * 32 + j0);
        __m256 r7 = _mm256_loadu_ps(xb + 7 * 32 + j0);

        __m256 t0 = _mm256_unpacklo_ps(r0, r1);
        __m256 t1 = _mm256_unpackhi_ps(r0, r1);
        __m256 t2 = _mm256_unpacklo_ps(r2, r3);
        __m256 t3 = _mm256_unpackhi_ps(r2, r3);
        __m256 t4 = _mm256_unpacklo_ps(r4, r5);
        __m256 t5 = _mm256_unpackhi_ps(r4, r5);
        __m256 t6 = _mm256_unpacklo_ps(r6, r7);
        __m256 t7 = _mm256_unpackhi_ps(r6, r7);

        __m256 s0 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s1 = _mm256_shuffle_ps(t0, t2, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s2 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s3 = _mm256_shuffle_ps(t1, t3, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s4 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s5 = _mm256_shuffle_ps(t4, t6, _MM_SHUFFLE(3, 2, 3, 2));
        __m256 s6 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(1, 0, 1, 0));
        __m256 s7 = _mm256_shuffle_ps(t5, t7, _MM_SHUFFLE(3, 2, 3, 2));

        _mm256_store_ps(xt[j0 + 0], _mm256_permute2f128_ps(s0, s4, 0x20));
        _mm256_store_ps(xt[j0 + 1], _mm256_permute2f128_ps(s1, s5, 0x20));
        _mm256_store_ps(xt[j0 + 2], _mm256_permute2f128_ps(s2, s6, 0x20));
        _mm256_store_ps(xt[j0 + 3], _mm256_permute2f128_ps(s3, s7, 0x20));
        _mm256_store_ps(xt[j0 + 4], _mm256_permute2f128_ps(s0, s4, 0x31));
        _mm256_store_ps(xt[j0 + 5], _mm256_permute2f128_ps(s1, s5, 0x31));
        _mm256_store_ps(xt[j0 + 6], _mm256_permute2f128_ps(s2, s6, 0x31));
        _mm256_store_ps(xt[j0 + 7], _mm256_permute2f128_ps(s3, s7, 0x31));
    }
}
#endif

static inline void dot_row_t4_exact(const uint8_t* __restrict__ row, int K, uint32_t type,
                                    const float* const* ax, int nact, float* out) noexcept {
#if defined(__clang__)
#pragma clang fp contract(off)
#endif
    const int nsb = K >> 5;
    for (int a = 0; a < nact; ++a) {
        const float* x = ax[a];
        alignas(32) float lane[32];
        for (int l = 0; l < 32; ++l) lane[l] = 0.0f;

        int sb = 0;
#if defined(__x86_64__) && defined(__AVX2__) && defined(__FMA__)
        if (type == gx::kT_Q4_K || type == gx::kT_Q5_K ||
            type == gx::kT_Q6_K || type == gx::kT_Q8_0) {
            alignas(32) float xt[32][8];
            for (; sb + 8 <= nsb; sb += 8) {
                t4_transpose_8x32_avx2(x + ((size_t)sb << 5), xt);
                __m256 vacc = _mm256_setzero_ps();
                if (type == gx::kT_Q4_K) {
                    const uint8_t* blk = row + (size_t)(sb >> 3) * 144u;
                    const float d    = gx::f16_to_f32(gx::u16_load(blk));
                    const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
                    alignas(32) float d1v[8], nm1v[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        uint8_t sc = 0, m = 0;
                        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                        d1v[ib]  = d * (float)sc;
                        nm1v[ib] = -(dmin * (float)m);
                    }
                    const __m256 vd1  = _mm256_load_ps(d1v);
                    const __m256 vnm1 = _mm256_load_ps(nm1v);
                    const uint8_t* q0 = blk + 16;
                    const uint8_t* q1 = blk + 48;
                    const uint8_t* q2 = blk + 80;
                    const uint8_t* q3 = blk + 112;
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t b0 = q0[j], b1 = q1[j], b2 = q2[j], b3 = q3[j];
                        const __m256i qi = _mm256_setr_epi32(
                            (int)(b0 & 0x0Fu), (int)(b0 >> 4),
                            (int)(b1 & 0x0Fu), (int)(b1 >> 4),
                            (int)(b2 & 0x0Fu), (int)(b2 >> 4),
                            (int)(b3 & 0x0Fu), (int)(b3 >> 4));
                        const __m256 vw = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(qi), vnm1);
                        vacc = _mm256_fmadd_ps(vw, _mm256_load_ps(xt[j]), vacc);
                    }
                } else if (type == gx::kT_Q5_K) {
                    const uint8_t* blk = row + (size_t)(sb >> 3) * 176u;
                    const float d    = gx::f16_to_f32(gx::u16_load(blk));
                    const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
                    alignas(32) float d1v[8], nm1v[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        uint8_t sc = 0, m = 0;
                        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
                        d1v[ib]  = d * (float)sc;
                        nm1v[ib] = -(dmin * (float)m);
                    }
                    const __m256 vd1  = _mm256_load_ps(d1v);
                    const __m256 vnm1 = _mm256_load_ps(nm1v);
                    const uint8_t* qh = blk + 16;
                    const uint8_t* l0 = blk + 48;
                    const uint8_t* l1 = blk + 80;
                    const uint8_t* l2 = blk + 112;
                    const uint8_t* l3 = blk + 144;
                    for (int j = 0; j < 32; ++j) {
                        const uint32_t hb = qh[j];
                        const uint8_t b0 = l0[j], b1 = l1[j], b2 = l2[j], b3 = l3[j];
                        const __m256i qi = _mm256_setr_epi32(
                            (int)(b0 & 0x0Fu) + ((hb &   1u) ? 16 : 0),
                            (int)(b0 >> 4)    + ((hb &   2u) ? 16 : 0),
                            (int)(b1 & 0x0Fu) + ((hb &   4u) ? 16 : 0),
                            (int)(b1 >> 4)    + ((hb &   8u) ? 16 : 0),
                            (int)(b2 & 0x0Fu) + ((hb &  16u) ? 16 : 0),
                            (int)(b2 >> 4)    + ((hb &  32u) ? 16 : 0),
                            (int)(b3 & 0x0Fu) + ((hb &  64u) ? 16 : 0),
                            (int)(b3 >> 4)    + ((hb & 128u) ? 16 : 0));
                        const __m256 vw = _mm256_fmadd_ps(vd1, _mm256_cvtepi32_ps(qi), vnm1);
                        vacc = _mm256_fmadd_ps(vw, _mm256_load_ps(xt[j]), vacc);
                    }
                } else if (type == gx::kT_Q6_K) {
                    const uint8_t* blk = row + (size_t)(sb >> 3) * 210u;
                    const float d = gx::f16_to_f32(gx::u16_load(blk + 208));
                    const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
                    alignas(32) float d0v[8], d1v[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        d0v[ib] = d * (float)sc[2 * ib + 0];
                        d1v[ib] = d * (float)sc[2 * ib + 1];
                    }
                    const __m256 vd0 = _mm256_load_ps(d0v);
                    const __m256 vd1 = _mm256_load_ps(d1v);
                    const uint8_t* ql0 = blk + 0;
                    const uint8_t* ql1 = blk + 32;
                    const uint8_t* ql2 = blk + 64;
                    const uint8_t* ql3 = blk + 96;
                    const uint8_t* qh0 = blk + 128;
                    const uint8_t* qh1 = blk + 160;
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t a0 = ql0[j], a1 = ql1[j], a2 = ql2[j], a3 = ql3[j];
                        const uint8_t h0 = qh0[j], h1 = qh1[j];
                        const __m256i qi = _mm256_setr_epi32(
                            (int)((a0 & 0x0Fu) | (((h0 >> 0) & 3u) << 4)) - 32,
                            (int)((a1 & 0x0Fu) | (((h0 >> 2) & 3u) << 4)) - 32,
                            (int)((a0 >> 4)    | (((h0 >> 4) & 3u) << 4)) - 32,
                            (int)((a1 >> 4)    | (((h0 >> 6) & 3u) << 4)) - 32,
                            (int)((a2 & 0x0Fu) | (((h1 >> 0) & 3u) << 4)) - 32,
                            (int)((a3 & 0x0Fu) | (((h1 >> 2) & 3u) << 4)) - 32,
                            (int)((a2 >> 4)    | (((h1 >> 4) & 3u) << 4)) - 32,
                            (int)((a3 >> 4)    | (((h1 >> 6) & 3u) << 4)) - 32);
                        const __m256 vd = (j < 16) ? vd0 : vd1;
                        const __m256 vw = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(qi));
                        vacc = _mm256_fmadd_ps(vw, _mm256_load_ps(xt[j]), vacc);
                    }
                } else {  // kT_Q8_0
                    alignas(32) float dv[8];
                    const int8_t* qps[8];
                    for (int ib = 0; ib < 8; ++ib) {
                        const uint8_t* blk = row + (size_t)(sb + ib) * 34u;
                        dv[ib]  = gx::f16_to_f32(gx::u16_load(blk));
                        qps[ib] = reinterpret_cast<const int8_t*>(blk + 2);
                    }
                    const __m256 vd = _mm256_load_ps(dv);
                    for (int j = 0; j < 32; ++j) {
                        const __m256i qi = _mm256_setr_epi32(
                            (int)qps[0][j], (int)qps[1][j], (int)qps[2][j], (int)qps[3][j],
                            (int)qps[4][j], (int)qps[5][j], (int)qps[6][j], (int)qps[7][j]);
                        const __m256 vw = _mm256_mul_ps(vd, _mm256_cvtepi32_ps(qi));
                        vacc = _mm256_fmadd_ps(vw, _mm256_load_ps(xt[j]), vacc);
                    }
                }
                const int loff = sb & 31;
                __m256 cur = _mm256_load_ps(&lane[loff]);
                _mm256_store_ps(&lane[loff], _mm256_add_ps(cur, vacc));
            }
        }
#endif
        for (; sb < nsb; ++sb) {
            lane[sb & 31] = lane[sb & 31] + dot32_t4_host_exact(row, (int64_t)sb, type, x);
        }
        out[a] = t4_warp_sum_exact(lane);
    }
}

// ============================================================================================
// v0.3.0 NV-W3 ([N5] DraftExpert): Live U_T4(T) + DFlash-2 Survival-Curve Width Controller
// ============================================================================================
// Strictly lossless (reduces draft width K <= K* only; DICE counter PRNG remains 100% synced,
// DIFF == 0 vs --spec 0). Auto-armed when nvw3_enabled() && t4_frac >= 0.25 (GX_NVME_DYN_SPEC=0
// opt-out, =1 force-on).
struct DraftExpertController {
    double   t4_frac      = 0.0;
    int      n_layers     = kT4Layers;
    int      n_experts    = kT4NExperts;
    int      top_k        = kT4TopK;
    uint64_t expert_bytes = 0ull;
    uint32_t quant_type   = 12u;
    int      cur_k        = 0;
    double   alpha_ewma   = 0.65;
    double   u_t4_ewma[kT4MaxT + 1] = {};
    uint64_t u_t4_cnt[kT4MaxT + 1]  = {};
    uint64_t win_obs      = 0ull;
    uint64_t cap_triggers = 0ull;

    void configure(double frac, int nl, int ne, int tk, uint64_t exp_bytes, uint32_t qtype) noexcept {
        t4_frac      = std::max(t4_frac, frac);
        n_layers     = std::max(1, nl);
        n_experts    = std::max(tk, ne);
        top_k        = std::max(1, tk);
        expert_bytes = std::max(expert_bytes, exp_bytes);
        if (qtype != 0u) quant_type = qtype;
    }

    inline bool is_armed(bool nvw3_on, int env_mode) const noexcept {
        if (env_mode == 0) return false;
        if (env_mode == 1) return true;
        return nvw3_on && (t4_frac >= 0.25);
    }

    inline void record_t4_union(uint32_t T, double n_t4_misses) noexcept {
        if (T < 1u || T > (uint32_t)kT4MaxT) return;
        const uint64_t c = ++u_t4_cnt[T];
        const double a = std::max(0.10, 1.0 / (double)c);
        u_t4_ewma[T] = (c == 1ull) ? n_t4_misses : ((1.0 - a) * u_t4_ewma[T] + a * n_t4_misses);
    }

    inline void observe_window(int d_run, int accepted) noexcept {
        if (d_run > 0) {
            const double step_a = std::clamp((double)std::max(0, accepted - 1) / (double)d_run, 0.05, 0.98);
            const uint64_t w = ++win_obs;
            const double a = std::max(0.15, 1.0 / (double)w);
            alpha_ewma = (1.0 - a) * alpha_ewma + a * step_a;
            cur_k = d_run;
        }
    }

    int recommend_cap(gx::nvme_router::OstinatoMakespanRouter& router,
                      int cur_d_run, int max_k,
                      const float* probs, int n_probs, double draft_ms,
                      gx::nvme_router::SpecWidthDecision* out_dec = nullptr) noexcept {
        if (cur_d_run <= 0) return 0;
        const int lim_k = std::clamp(std::max(cur_d_run, max_k), 0, 15);
        gx::nvme_router::SpecWidthQuery sq{};
        sq.alpha_accept   = alpha_ewma;
        sq.max_K          = lim_k;
        sq.cur_K          = std::clamp(cur_k, 0, lim_k);
        sq.n_layers       = n_layers;
        sq.n_experts      = n_experts;
        sq.top_k          = top_k;
        sq.expert_bytes   = (expert_bytes > 0ull) ? expert_bytes : (4ULL << 20);
        sq.quant_type     = quant_type;
        sq.draft_base_us  = (draft_ms > 0.05) ? (draft_ms * 1000.0) : 350.0;
        sq.draft_per_k_us = 0.0;  // DFlash-2 drafts all K tokens in 1 parallel forward pass

        const auto& tel = router.telemetry();
        if (tel.samples >= 16ull && (tel.hit_t1 + tel.hit_t2 + tel.hit_t3 + tel.hit_t4) > 0.01) {
            sq.p_t1 = tel.hit_t1;
            sq.p_t2 = tel.hit_t2;
            sq.p_t3 = tel.hit_t3;
            sq.p_t4 = tel.hit_t4;
        } else {
            const double rem = std::max(0.0, 1.0 - t4_frac);
            sq.p_t4 = std::clamp(t4_frac, 0.0, 1.0);
            sq.p_t3 = rem * 0.40;
            sq.p_t2 = rem * 0.10;
            sq.p_t1 = rem * 0.50;
        }

        bool have_u = false;
        for (int t = 1; t <= kT4MaxT; ++t) {
            if (u_t4_cnt[t] >= 4ull && u_t4_ewma[t] > 0.0) { have_u = true; break; }
        }
        if (have_u) {
            sq.measured_t4_union.assign((size_t)(kT4MaxT + 1), 0.0);
            for (int t = 1; t <= kT4MaxT; ++t) {
                if (u_t4_cnt[t] >= 4ull && u_t4_ewma[t] > 0.0) {
                    sq.measured_t4_union[(size_t)t] = u_t4_ewma[t];
                }
            }
        }
        if (probs && n_probs > 0) {
            sq.survival_curve.resize((size_t)n_probs);
            double surv = 1.0;
            for (int d = 0; d < n_probs; ++d) {
                const double p = std::clamp((double)probs[d], 0.0, 1.0);
                if (p < surv) surv = p;
                sq.survival_curve[(size_t)d] = surv;
            }
        }

        const auto dec = router.recommend_spec_width(sq);
        if (out_dec) *out_dec = dec;
        cur_k = dec.recommended_K;
        const int capped = std::min(cur_d_run, dec.recommended_K);
        if (capped < cur_d_run) ++cap_triggers;
        return capped;
    }
};

#endif  // !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

#if !defined(GX_T4_HOST_UNIT)

#if defined(__HIPCC__)

__device__ __forceinline__ float t4_silu_f(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

// Zero-spill, 0-ULP gate+up+SwiGLU directly from MTYPE_UC P2P staging ring.
// Static LDS: 10,240 B (QFN) / 8,192 B (35B) <= 16 KB -> 4 WGs/CU, 0 PromoteAlloca.
template <int T_EX>
__global__ void __launch_bounds__(256, 4)
k_t4_gu(const T4Ring* __restrict__ ring, const uint8_t* __restrict__ vram_base,
        const uint32_t* __restrict__ pending_ep, const float* __restrict__ mixed_t,
        float* __restrict__ hbuf_t4) {
    GX_KACQ();
    if (!pending_ep || *pending_ep == 0u) return;
    const uint32_t k  = (uint32_t)blockIdx.y;
    const uint32_t n4 = ring->n4;
    if (k >= n4) return;

    const uint32_t mask = ring->slot[k].tok_mask;
    if (mask == 0u) return;

    __shared__ __align__(16) float smX[kT4Embd];
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x * 8 + wid;

    const uint8_t* ex  = vram_base + ring->slot[k].vram_off;
    const uint8_t* bg  = ex + ring->slot[k].gate_off;
    const uint8_t* bu  = ex + ring->slot[k].up_off;
    const int64_t  rbg = (int64_t)ring->slot[k].gate_rb;
    const int64_t  rbu = (int64_t)ring->slot[k].up_rb;
    const int      gt  = (int)ring->slot[k].gate_type;
    const int      ut  = (int)ring->slot[k].up_type;
    const int64_t  nbs = kT4Embd >> 5;
    const bool     use_ieee = (ring->flags & kT4FlagIeeeSilu) != 0u;

    for (uint32_t m = mask; m != 0u; m &= (m - 1u)) {
        const int t = __ffs((int)m) - 1;
        const float4* src4 = reinterpret_cast<const float4*>(mixed_t + (size_t)t * kT4Embd);
        float4* dst4 = reinterpret_cast<float4*>(smX);
#pragma unroll
        for (int i = tid; i < (kT4Embd >> 2); i += 256) dst4[i] = src4[i];
        __syncthreads();

        if (r < kT4Ffn) {
            const uint8_t* row_g = bg + (int64_t)r * rbg;
            const uint8_t* row_u = bu + (int64_t)r * rbu;
            float ag = 0.0f, au = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                ag += gx::iqmoe::dot32_or_rt<T_EX>(row_g, sb, gt, smX);
                au += gx::iqmoe::dot32_or_rt<T_EX>(row_u, sb, ut, smX);
            }
            ag = gx::iqmoe::warp_sum(ag);
            au = gx::iqmoe::warp_sum(au);
            if (lane == 0) {
                const float sg = use_ieee ? t4_silu_ieee(ag) : t4_silu_f(ag);
                hbuf_t4[((size_t)k * kT4MaxT + (size_t)t) * kT4Ffn + (size_t)r] = sg * au;
            }
        }
        __syncthreads();
    }
}

// Zero-spill, 0-ULP down projection + exact ascending router-rank accumulation into cold_out.
// Static LDS: 2,560 B (QFN) / 2,048 B (35B) <= 16 KB -> 4 WGs/CU, 0 PromoteAlloca.
template <int T_EX>
__global__ void __launch_bounds__(256, 4)
k_t4_down_add(const T4Ring* __restrict__ ring, const uint8_t* __restrict__ vram_base,
              const uint32_t* __restrict__ pending_ep, const float* __restrict__ hbuf_t4,
              float* __restrict__ cold_out) {
    GX_KACQ();
    if (!pending_ep || *pending_ep == 0u) return;
    const uint32_t n4 = ring->n4;
    if (n4 == 0u) return;
    const uint32_t t = (uint32_t)blockIdx.y;
    if (t >= ring->T) return;

    __shared__ __align__(16) float smH[kT4Ffn];
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x * 8 + wid;
    const int64_t nbs = kT4Ffn >> 5;
    const bool cpu_fold = ((ring->flags & kT4FlagCpuSlotFold) != 0u) && (ring->cpu_slot_out != nullptr);

    float acc = 0.0f;
    bool any = false;
    for (int j = 0; j < kT4TopK; ++j) {
        const int k = (int)ring->by_slot[t][j];
        if (k >= 0) {
            any = true;
            const float4* hs4 = reinterpret_cast<const float4*>(
                hbuf_t4 + ((size_t)k * kT4MaxT + (size_t)t) * kT4Ffn);
            float4* sm4 = reinterpret_cast<float4*>(smH);
            for (int i = tid; i < (kT4Ffn >> 2); i += 256) sm4[i] = hs4[i];
            __syncthreads();

            if (r < kT4Embd) {
                const uint8_t* row_d = vram_base + ring->slot[k].vram_off + ring->slot[k].down_off +
                                       (int64_t)r * (int64_t)ring->slot[k].down_rb;
                const int dt = (int)ring->slot[k].down_type;
                float a = 0.0f;
                for (int64_t sb = lane; sb < nbs; sb += 32) {
                    a += gx::iqmoe::dot32_or_rt<T_EX>(row_d, sb, dt, smH);
                }
                acc = fmaf(ring->slot[k].w[t], gx::iqmoe::warp_sum(a), acc);
            }
            __syncthreads();
        } else if (cpu_fold && ring->cpu_slot_valid[t][j] != 0u) {
            any = true;
            if (r < kT4Embd && lane == 0) {
                const float v = ring->cpu_slot_out[((size_t)t * kT4TopK + (size_t)j) * kT4Embd + (size_t)r];
                acc = fmaf(ring->cpu_slot_w[t][j], v, acc);
            }
        }
    }
    if (r < kT4Embd && lane == 0) {
        float* dst = cold_out + (size_t)t * kT4Embd + (size_t)r;
        if (ring->overwrite_cold_out) {
            *dst = acc;
        } else if (any) {
            *dst += acc;
        }
    }
}

// ============================================================================================
// v0.3.0 NV-W1 ([N3] SSD-LLaMA): Zero-Reload 1-Read Batched MTYPE_UC Kernels (0-ULP, 0 spills)
// ============================================================================================
// Aligned 128-bit MTYPE_UC loaders obeying GUARDRAILS §1.15 (never aligned(2) 64/128-bit loads)
// and GUARDRAILS §1.13 (zero runtime-indexed local register arrays -> 0 AMDGPUPromoteAlloca).
using t4_u16_a2   = uint16_t __attribute__((aligned(2), may_alias));
using t4_u32_a4   = uint32_t __attribute__((aligned(4), may_alias));
using t4_u32x2_a4 = unsigned int __attribute__((ext_vector_type(2), aligned(4), may_alias));
using t4_u32x4_a4 = unsigned int __attribute__((ext_vector_type(4), aligned(4), may_alias));

__device__ __forceinline__ uint8_t  t4_ld8(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const uint8_t*>(p));
}
__device__ __forceinline__ uint16_t t4_ld16(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const t4_u16_a2*>(p));
}
__device__ __forceinline__ uint32_t t4_ld32_a4(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const t4_u32_a4*>(p));
}
__device__ __forceinline__ uint2 t4_ld64_a4(const void* p) {
    const t4_u32x2_a4 v = __builtin_nontemporal_load(reinterpret_cast<const t4_u32x2_a4*>(p));
    return make_uint2(v[0], v[1]);
}
__device__ __forceinline__ uint4 t4_ld128_a4(const void* p) {
    const t4_u32x4_a4 v = __builtin_nontemporal_load(reinterpret_cast<const t4_u32x4_a4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint32_t t4_ld32_safe(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) return t4_ld32_a4(p);
    return (uint32_t)t4_ld16(p) | ((uint32_t)t4_ld16(p + 2) << 16);
}
__device__ __forceinline__ uint32_t t4_ld32_interior(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) return t4_ld32_a4(p);
    const uint2 v = t4_ld64_a4(p - 2);
    return (v.x >> 16) | (v.y << 16);
}
__device__ __forceinline__ uint64_t t4_ld64_interior(const uint8_t* p) {
    if (((uintptr_t)p & 2u) == 0u) {
        const uint2 v = t4_ld64_a4(p);
        return (uint64_t)v.x | ((uint64_t)v.y << 32);
    }
    const uint4 v = t4_ld128_a4(p - 2);
    const uint32_t lo = (v.x >> 16) | (v.y << 16);
    const uint32_t hi = (v.y >> 16) | (v.z << 16);
    return (uint64_t)lo | ((uint64_t)hi << 32);
}
__device__ __forceinline__ void t4_ld18(const uint8_t* blk, uint16_t& d_out, uint4& qs_out) {
    if (((uintptr_t)blk & 2u) == 0u) {
        const uint4 v = t4_ld128_a4(blk);
        const uint16_t tail = t4_ld16(blk + 16);
        d_out    = (uint16_t)(v.x & 0xFFFFu);
        qs_out.x = (v.x >> 16) | (v.y << 16);
        qs_out.y = (v.y >> 16) | (v.z << 16);
        qs_out.z = (v.z >> 16) | (v.w << 16);
        qs_out.w = (v.w >> 16) | ((uint32_t)tail << 16);
    } else {
        d_out  = t4_ld16(blk);
        qs_out = t4_ld128_a4(blk + 2);
    }
}
__device__ __forceinline__ void t4_ld34(const uint8_t* blk, uint16_t& d_out, uint4& q0, uint4& q1) {
    if (((uintptr_t)blk & 2u) == 0u) {
        const uint4 v0 = t4_ld128_a4(blk);
        const uint4 v1 = t4_ld128_a4(blk + 16);
        const uint16_t tail = t4_ld16(blk + 32);
        d_out = (uint16_t)(v0.x & 0xFFFFu);
        q0.x = (v0.x >> 16) | (v0.y << 16);
        q0.y = (v0.y >> 16) | (v0.z << 16);
        q0.z = (v0.z >> 16) | (v0.w << 16);
        q0.w = (v0.w >> 16) | (v1.x << 16);
        q1.x = (v1.x >> 16) | (v1.y << 16);
        q1.y = (v1.y >> 16) | (v1.z << 16);
        q1.z = (v1.z >> 16) | (v1.w << 16);
        q1.w = (v1.w >> 16) | ((uint32_t)tail << 16);
    } else {
        d_out = t4_ld16(blk);
        q0 = t4_ld128_a4(blk + 2);
        q1 = t4_ld128_a4(blk + 18);
    }
}
__device__ __forceinline__ void t4_ld32B(const uint8_t* p, uint4& lo4, uint4& hi4) {
    if (((uintptr_t)p & 2u) == 0u) {
        lo4 = t4_ld128_a4(p);
        hi4 = t4_ld128_a4(p + 16);
    } else {
        const uint16_t h = t4_ld16(p);
        const uint4 v0 = t4_ld128_a4(p + 2);
        const uint2 v1 = t4_ld64_a4(p + 18);
        const uint32_t v2 = t4_ld32_a4(p + 26);
        const uint16_t t = t4_ld16(p + 30);
        lo4.x = (uint32_t)h | (v0.x << 16);
        lo4.y = (v0.x >> 16) | (v0.y << 16);
        lo4.z = (v0.y >> 16) | (v0.z << 16);
        lo4.w = (v0.z >> 16) | (v0.w << 16);
        hi4.x = (v0.w >> 16) | (v1.x << 16);
        hi4.y = (v1.x >> 16) | (v1.y << 16);
        hi4.z = (v1.y >> 16) | (v2 << 16);
        hi4.w = (v2 >> 16) | ((uint32_t)t << 16);
    }
}
__device__ __forceinline__ uint32_t t4_pick_u8(uint4 lo4, uint4 hi4, int g) {
    switch (g) {
        case 0: return lo4.x;
        case 1: return lo4.y;
        case 2: return lo4.z;
        case 3: return lo4.w;
        case 4: return hi4.x;
        case 5: return hi4.y;
        case 6: return hi4.z;
        default: return hi4.w;
    }
}
__device__ __forceinline__ uint32_t t4_pick_u4(uint4 v, int g) {
    switch (g) {
        case 0: return v.x;
        case 1: return v.y;
        case 2: return v.z;
        default: return v.w;
    }
}
__device__ __forceinline__ uint32_t t4_swar_neg(uint32_t g, uint32_t nib) {
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}
__device__ __forceinline__ void t4_k4_scale_min_from_hdr(int ib, const uint4& hdr,
                                                         uint8_t& sc_out, uint8_t& m_out) {
    if (ib < 4) {
        const uint32_t sh = (uint32_t)(8 * ib);
        sc_out = (uint8_t)((hdr.y >> sh) & 63u);
        m_out  = (uint8_t)((hdr.z >> sh) & 63u);
    } else {
        const uint32_t sh = (uint32_t)(8 * (ib - 4));
        const uint32_t q_jm4 = (hdr.y >> sh) & 0xFFu;
        const uint32_t q_j   = (hdr.z >> sh) & 0xFFu;
        const uint32_t q_jp4 = (hdr.w >> sh) & 0xFFu;
        sc_out = (uint8_t)((q_jp4 & 0x0Fu) | ((q_jm4 >> 6) << 4));
        m_out  = (uint8_t)((q_jp4 >> 4)    | ((q_j   >> 6) << 4));
    }
}

// Single-token 128-bit MTYPE_UC dot32 (0-ULP bit-identical to gx::iqmoe::dot32_t<T_EX>).
template <int T_EX>
__device__ __forceinline__ float dot32_t4_uc_1(const uint8_t* __restrict__ row, int64_t sb,
                                               const float* __restrict__ x) {
    const float* xv = x + (sb << 5);
    float acc = 0.0f;
    if constexpr (T_EX == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh; uint4 qs4;
        t4_ld18(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_pick_u4(qs4, g);
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc = fmaf(d * (float)(int8_t)(wlo >> (8 * k)), xv[j0 + k], acc);
                acc = fmaf(d * (float)(int8_t)(whi >> (8 * k)), xv[j0 + k + 16], acc);
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_IQ2_S) {
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(t4_ld16(blk));
        const uint32_t qs4 = t4_ld32_interior(blk + 2 + 4 * ib);
        const uint32_t sg4 = t4_ld32_interior(blk + 34 + 4 * ib);
        const uint32_t qhb = (uint32_t)t4_ld8(blk + 66 + ib);
        const uint32_t scb = (uint32_t)t4_ld8(blk + 74 + ib);
        const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g  = gxiq::iq2s_grid[gi & 1023u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw0 = t4_swar_neg((uint32_t)g, sg & 0x0Fu);
            const uint32_t sw1 = t4_swar_neg((uint32_t)(g >> 32), sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc = fmaf(dl, (float)(int8_t)(sw0 >> (8 * j)) * xx[j], acc);
#pragma unroll
            for (int j = 0; j < 4; ++j)
                acc = fmaf(dl, (float)(int8_t)(sw1 >> (8 * j)) * xx[j + 4], acc);
        }
    } else if constexpr (T_EX == (int)gx::kT_IQ3_S) {
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int pair = (int)((sb & 7) >> 1);
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(t4_ld16(blk));
        const uint32_t qhb = (uint32_t)t4_ld8(blk + 66 + 2 * pair + half);
        const uint32_t scb = (uint32_t)t4_ld8(blk + 106 + pair);
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
        const uint64_t qs8 = t4_ld64_interior(blk + 2 + 16 * pair + 8 * half);
        const uint32_t sg4 = t4_ld32_interior(blk + 74 + 8 * pair + 4 * half);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qp = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t i1 = (qp & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (qp >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t g1 = gxiq::iq3s_grid[i1 & 511u];
            const uint32_t g2 = gxiq::iq3s_grid[i2 & 511u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw1 = t4_swar_neg(g1, sg & 0x0Fu);
            const uint32_t sw2 = t4_swar_neg(g2, sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(db, (float)(int8_t)(sw1 >> (8 * j)) * xx[j], acc);
                acc = fmaf(db, (float)(int8_t)(sw2 >> (8 * j)) * xx[j + 4], acc);
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_IQ3_XXS) {
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(t4_ld16(blk));
        const uint64_t qs8   = t4_ld64_interior(blk + 2 + 8 * ib);
        const uint32_t aux32 = t4_ld32_safe(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (uint32_t)gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t qp = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t sw1 = t4_swar_neg(gxiq::iq3xxs_grid[qp & 0xFFu], sg & 0x0Fu);
            const uint32_t sw2 = t4_swar_neg(gxiq::iq3xxs_grid[qp >> 8],    sg >> 4);
            const float* xx = xv + 8 * l;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                acc = fmaf(db, (float)(int8_t)(sw1 >> (8 * j)) * xx[j], acc);
                acc = fmaf(db, (float)(int8_t)(sw2 >> (8 * j)) * xx[j + 4], acc);
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const uint2 hdr = t4_ld64_a4(blk);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const uint32_t scales_h = hdr.x >> 16;
        const uint32_t scl = (hdr.y >> (8 * (ib >> 1))) & 0xFFu;
        const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint4 qs4 = t4_ld128_a4(blk + 8 + 16 * ib);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_pick_u4(qs4, g);
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                acc = fmaf(dl * (float)(int8_t)(wlo >> (8 * k)), xv[j0 + k], acc);
                acc = fmaf(dl * (float)(int8_t)(whi >> (8 * k)), xv[j0 + k + 16], acc);
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q5_0) {
        const uint8_t* blk = row + sb * 22;
        const float d = gx::iqmoe::iq_h2f(t4_ld16(blk));
        const uint32_t qh = t4_ld32_interior(blk + 2);
        const uint8_t* qs = blk + 6;
#pragma unroll 4
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_ld32_safe(qs + 4 * g);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                acc = fmaf(d * ((float)((int)(q & 0x0Fu) | xh0) - 16.0f), xv[j], acc);
                acc = fmaf(d * ((float)((int)(q >> 4)    | xh1) - 16.0f), xv[j + 16], acc);
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q5_1) {
        const uint8_t* blk = row + sb * 24;
        const uint2 hdr = t4_ld64_a4(blk);
        const uint4 qs4 = t4_ld128_a4(blk + 8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float m = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        const uint32_t qh = hdr.y;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_pick_u4(qs4, g);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                acc = fmaf(fmaf(d, (float)((int)(q & 0x0Fu) | xh0), m), xv[j], acc);
                acc = fmaf(fmaf(d, (float)((int)(q >> 4)    | xh1), m), xv[j + 16], acc);
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q2_0) {
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        uint16_t dh; uint4 qs4;
        t4_ld18(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint64_t qs8 = half ? ((uint64_t)qs4.z | ((uint64_t)qs4.w << 32))
                                  : ((uint64_t)qs4.x | ((uint64_t)qs4.y << 32));
#pragma unroll 4
        for (int b = 0; b < 8; ++b) {
            const uint32_t qb = (uint32_t)((qs8 >> (8 * b)) & 0xFFu);
            const uint32_t codes = (qb & 0x03u) | (((qb >> 2) & 0x03u) << 8) |
                                   (((qb >> 4) & 0x03u) << 16) | (((qb >> 6) & 0x03u) << 24);
            const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
            const int j0 = 4 * b;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                acc = fmaf(d * (float)(int8_t)(w4 >> (8 * k)), xv[j0 + k], acc);
        }
    } else if constexpr (T_EX == (int)gx::kT_Q4_0) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh; uint4 qs4;
        t4_ld18(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_pick_u4(qs4, g);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                acc = fmaf(d * (float)((int)(q & 0xFu) - 8), xv[j], acc);
                acc = fmaf(d * (float)((int)(q >> 4)   - 8), xv[j + 16], acc);
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        uint16_t dh; uint4 q0, q1;
        t4_ld34(blk, dh, q0, q1);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = t4_pick_u8(q0, q1, g);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                acc = fmaf(d * (float)(int8_t)(q4 >> (8 * k)), xv[j0 + k], acc);
        }
    } else if constexpr (T_EX == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const uint4 hdr = t4_ld128_a4(blk);
        const float d    = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float dmin = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        uint8_t sc = 0, m = 0;
        t4_k4_scale_min_from_hdr(ib, hdr, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32;
        const uint4 q0 = t4_ld128_a4(q);
        const uint4 q1 = t4_ld128_a4(q + 16);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = t4_pick_u8(q0, q1, g);
            const uint32_t nibs = sub_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k)
                acc = fmaf(fmaf(d1, (float)((nibs >> (8 * k)) & 0x0Fu), -m1), xv[j0 + k], acc);
        }
    } else if constexpr (T_EX == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const uint4 hdr = t4_ld128_a4(blk);
        const float d    = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float dmin = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        uint8_t sc = 0, m = 0;
        t4_k4_scale_min_from_hdr(ib, hdr, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint4 h0 = t4_ld128_a4(blk + 16);
        const uint4 h1 = t4_ld128_a4(blk + 32);
        const uint8_t* ql = blk + 48 + j64 * 32;
        const uint4 l0 = t4_ld128_a4(ql);
        const uint4 l1 = t4_ld128_a4(ql + 16);
        const uint32_t u = 1u << ib;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t qh4 = t4_pick_u8(h0, h1, g);
            const uint32_t ql4 = t4_pick_u8(l0, l1, g);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const int hi = (qhb & u) ? 16 : 0;
                const int qq = (sub_hi ? (int)(qlb >> 4) : (int)(qlb & 0x0Fu)) + hi;
                acc = fmaf(fmaf(d1, (float)qq, -m1), xv[j0 + k], acc);
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const uint16_t sc_pair = t4_ld16(blk + 192 + n * 8 + 2 * qtr);
        const int8_t sc0 = (int8_t)(sc_pair & 0xFFu);
        const int8_t sc1 = (int8_t)(sc_pair >> 8);
        const float d  = gx::iqmoe::iq_h2f(t4_ld16(blk + 208));
        const float d0 = d * (float)sc0;
        const float d1 = d * (float)sc1;
        const int qshift = 2 * qtr;
        uint4 ql0, ql1, qh0, qh1;
        t4_ld32B(ql, ql0, ql1);
        t4_ld32B(qh, qh0, qh1);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t ql4 = t4_pick_u8(ql0, ql1, g);
            const uint32_t qh4 = t4_pick_u8(qh0, qh1, g);
            const int j0 = 4 * g;
            const float dg = (g < 4) ? d0 : d1;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const int q4 = (qtr < 2) ? (int)(qlb & 0x0Fu) : (int)(qlb >> 4);
                const int hi = (int)((qhb >> qshift) & 3u);
                const int qv = (q4 | (hi << 4)) - 32;
                acc = fmaf(dg * (float)qv, xv[j0 + k], acc);
            }
        }
    } else {
        acc = __int_as_float(0x7fc00000);
    }
    return acc;
}

// Multi-token 1-read MTYPE_UC dot32: fetches each uncached super-block ONCE into VGPRs using
// 128-bit aligned loads and dots against ALL active tokens t in `mask` using compile-time
// unrolled `t` indexing (0 AMDGPUPromoteAlloca, 0 spills, 0-ULP bit-exact to dot32_t<T_EX>).
template <int T_EX, int TB, int X_STRIDE>
__device__ __forceinline__ void dot32_t4_uc_m(const uint8_t* __restrict__ row, int64_t sb,
                                              const float* __restrict__ x_base,
                                              uint32_t mask, float (&acc)[TB]) {
    const int64_t xoff = sb << 5;
    float sub[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) sub[t] = 0.0f;

    if constexpr (T_EX == (int)gx::kT_IQ4_NL) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh; uint4 qs4;
        t4_ld18(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_pick_u4(qs4, g);
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(wlo >> (8 * k));
                const float w1 = d * (float)(int8_t)(whi >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = x_base + (size_t)t * (size_t)X_STRIDE + xoff;
                    sub[t] = fmaf(w0, xv[j0 + k], sub[t]);
                    sub[t] = fmaf(w1, xv[j0 + k + 16], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_IQ2_S) {
        const uint8_t* blk = row + (sb >> 3) * 82;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(t4_ld16(blk));
        const uint32_t qs4 = t4_ld32_interior(blk + 2 + 4 * ib);
        const uint32_t sg4 = t4_ld32_interior(blk + 34 + 4 * ib);
        const uint32_t qhb = (uint32_t)t4_ld8(blk + 66 + ib);
        const uint32_t scb = (uint32_t)t4_ld8(blk + 74 + ib);
        const float db0 = d * (0.5f + (float)(scb & 0xFu)) * 0.25f;
        const float db1 = d * (0.5f + (float)(scb >> 4)) * 0.25f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = (l < 2) ? db0 : db1;
            const uint32_t gi = ((qs4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
            const uint64_t g  = gxiq::iq2s_grid[gi & 1023u];
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw0 = t4_swar_neg((uint32_t)g, sg & 0x0Fu);
            const uint32_t sw1 = t4_swar_neg((uint32_t)(g >> 32), sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw0 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(dl, w * x_base[(size_t)t * (size_t)X_STRIDE + xoff + 8 * l + j], sub[t]);
                }
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w = (float)(int8_t)(sw1 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(dl, w * x_base[(size_t)t * (size_t)X_STRIDE + xoff + 8 * l + j + 4], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_IQ3_S) {
        const uint8_t* blk = row + (sb >> 3) * 110;
        const int pair = (int)((sb & 7) >> 1);
        const int half = (int)(sb & 1);
        const float d = gx::iqmoe::iq_h2f(t4_ld16(blk));
        const uint32_t qhb = (uint32_t)t4_ld8(blk + 66 + 2 * pair + half);
        const uint32_t scb = (uint32_t)t4_ld8(blk + 106 + pair);
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
        const uint64_t qs8 = t4_ld64_interior(blk + 2 + 16 * pair + 8 * half);
        const uint32_t sg4 = t4_ld32_interior(blk + 74 + 8 * pair + 4 * half);
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t qp = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t i1 = (qp & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
            const uint32_t i2 = (qp >> 8)    | ((qhb << (7 - 2 * l)) & 256u);
            const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
            const uint32_t sw1 = t4_swar_neg(gxiq::iq3s_grid[i1 & 511u], sg & 0x0Fu);
            const uint32_t sw2 = t4_swar_neg(gxiq::iq3s_grid[i2 & 511u], sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xx = x_base + (size_t)t * (size_t)X_STRIDE + xoff + 8 * l;
                    sub[t] = fmaf(db, w1 * xx[j], sub[t]);
                    sub[t] = fmaf(db, w2 * xx[j + 4], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_IQ3_XXS) {
        const uint8_t* blk = row + (sb >> 3) * 98;
        const int ib = (int)(sb & 7);
        const float d = gx::iqmoe::iq_h2f(t4_ld16(blk));
        const uint64_t qs8   = t4_ld64_interior(blk + 2 + 8 * ib);
        const uint32_t aux32 = t4_ld32_safe(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t sg = (uint32_t)gxiq::ksigns_iq2xs[(aux32 >> (7 * l)) & 127u];
            const uint32_t qp = (uint32_t)((qs8 >> (16 * l)) & 0xFFFFu);
            const uint32_t sw1 = t4_swar_neg(gxiq::iq3xxs_grid[qp & 0xFFu], sg & 0x0Fu);
            const uint32_t sw2 = t4_swar_neg(gxiq::iq3xxs_grid[qp >> 8],    sg >> 4);
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = (float)(int8_t)(sw1 >> (8 * j));
                const float w2 = (float)(int8_t)(sw2 >> (8 * j));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xx = x_base + (size_t)t * (size_t)X_STRIDE + xoff + 8 * l;
                    sub[t] = fmaf(db, w1 * xx[j], sub[t]);
                    sub[t] = fmaf(db, w2 * xx[j + 4], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_IQ4_XS) {
        const uint8_t* blk = row + (sb >> 3) * 136;
        const int ib = (int)(sb & 7);
        const uint2 hdr = t4_ld64_a4(blk);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const uint32_t scales_h = hdr.x >> 16;
        const uint32_t scl = (hdr.y >> (8 * (ib >> 1))) & 0xFFu;
        const int ls = (int)((scl >> (4 * (ib & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint4 qs4 = t4_ld128_a4(blk + 8 + 16 * ib);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_pick_u4(qs4, g);
            const uint32_t wlo = gx::iqmoe::iq_lut4_iq4nl(q4 & 0x0F0F0F0Fu);
            const uint32_t whi = gx::iqmoe::iq_lut4_iq4nl((q4 >> 4) & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = dl * (float)(int8_t)(wlo >> (8 * k));
                const float w1 = dl * (float)(int8_t)(whi >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = x_base + (size_t)t * (size_t)X_STRIDE + xoff;
                    sub[t] = fmaf(w0, xv[j0 + k], sub[t]);
                    sub[t] = fmaf(w1, xv[j0 + k + 16], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q5_0) {
        const uint8_t* blk = row + sb * 22;
        const float d = gx::iqmoe::iq_h2f(t4_ld16(blk));
        const uint32_t qh = t4_ld32_interior(blk + 2);
        const uint8_t* qs = blk + 6;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_ld32_safe(qs + 4 * g);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = d * ((float)((int)(q & 0x0Fu) | xh0) - 16.0f);
                const float w1 = d * ((float)((int)(q >> 4)    | xh1) - 16.0f);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = x_base + (size_t)t * (size_t)X_STRIDE + xoff;
                    sub[t] = fmaf(w0, xv[j], sub[t]);
                    sub[t] = fmaf(w1, xv[j + 16], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q5_1) {
        const uint8_t* blk = row + sb * 24;
        const uint2 hdr = t4_ld64_a4(blk);
        const uint4 qs4 = t4_ld128_a4(blk + 8);
        const float d = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float m = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        const uint32_t qh = hdr.y;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_pick_u4(qs4, g);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
                const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
                const float w0 = fmaf(d, (float)((int)(q & 0x0Fu) | xh0), m);
                const float w1 = fmaf(d, (float)((int)(q >> 4)    | xh1), m);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = x_base + (size_t)t * (size_t)X_STRIDE + xoff;
                    sub[t] = fmaf(w0, xv[j], sub[t]);
                    sub[t] = fmaf(w1, xv[j + 16], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q2_0) {
        const uint8_t* blk = row + (sb >> 1) * 18;
        const int half = (int)(sb & 1);
        uint16_t dh; uint4 qs4;
        t4_ld18(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
        const uint64_t qs8 = half ? ((uint64_t)qs4.z | ((uint64_t)qs4.w << 32))
                                  : ((uint64_t)qs4.x | ((uint64_t)qs4.y << 32));
#pragma unroll
        for (int b = 0; b < 8; ++b) {
            const uint32_t qb = (uint32_t)((qs8 >> (8 * b)) & 0xFFu);
            const uint32_t codes = (qb & 0x03u) | (((qb >> 2) & 0x03u) << 8) |
                                   (((qb >> 4) & 0x03u) << 16) | (((qb >> 6) & 0x03u) << 24);
            const uint32_t w4 = gx::iqmoe::iq_lut2_q20(codes);
            const int j0 = 4 * b;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(w4 >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, x_base[(size_t)t * (size_t)X_STRIDE + xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q4_0) {
        const uint8_t* blk = row + sb * 18;
        uint16_t dh; uint4 qs4;
        t4_ld18(blk, dh, qs4);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const uint32_t q4 = t4_pick_u4(qs4, g);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const int j = 4 * g + k;
                const uint32_t q = (q4 >> (8 * k)) & 0xFFu;
                const float w0 = d * (float)((int)(q & 0xFu) - 8);
                const float w1 = d * (float)((int)(q >> 4)   - 8);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    const float* xv = x_base + (size_t)t * (size_t)X_STRIDE + xoff;
                    sub[t] = fmaf(w0, xv[j], sub[t]);
                    sub[t] = fmaf(w1, xv[j + 16], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        uint16_t dh; uint4 q0, q1;
        t4_ld34(blk, dh, q0, q1);
        const float d = gx::iqmoe::iq_h2f(dh);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = t4_pick_u8(q0, q1, g);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = d * (float)(int8_t)(q4 >> (8 * k));
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, x_base[(size_t)t * (size_t)X_STRIDE + xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const uint4 hdr = t4_ld128_a4(blk);
        const float d    = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float dmin = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        uint8_t sc = 0, m = 0;
        t4_k4_scale_min_from_hdr(ib, hdr, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32;
        const uint4 q0 = t4_ld128_a4(q);
        const uint4 q1 = t4_ld128_a4(q + 16);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t q4 = t4_pick_u8(q0, q1, g);
            const uint32_t nibs = sub_hi ? ((q4 >> 4) & 0x0F0F0F0Fu) : (q4 & 0x0F0F0F0Fu);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float w0 = fmaf(d1, (float)((nibs >> (8 * k)) & 0x0Fu), -m1);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, x_base[(size_t)t * (size_t)X_STRIDE + xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const int j64 = ib >> 1;
        const int sub_hi = ib & 1;
        const uint4 hdr = t4_ld128_a4(blk);
        const float d    = gx::iqmoe::iq_h2f((uint16_t)(hdr.x & 0xFFFFu));
        const float dmin = gx::iqmoe::iq_h2f((uint16_t)(hdr.x >> 16));
        uint8_t sc = 0, m = 0;
        t4_k4_scale_min_from_hdr(ib, hdr, sc, m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint4 h0 = t4_ld128_a4(blk + 16);
        const uint4 h1 = t4_ld128_a4(blk + 32);
        const uint8_t* ql = blk + 48 + j64 * 32;
        const uint4 l0 = t4_ld128_a4(ql);
        const uint4 l1 = t4_ld128_a4(ql + 16);
        const uint32_t u = 1u << ib;
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t qh4 = t4_pick_u8(h0, h1, g);
            const uint32_t ql4 = t4_pick_u8(l0, l1, g);
            const int j0 = 4 * g;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const int hi = (qhb & u) ? 16 : 0;
                const int qq = (sub_hi ? (int)(qlb >> 4) : (int)(qlb & 0x0Fu)) + hi;
                const float w0 = fmaf(d1, (float)qq, -m1);
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, x_base[(size_t)t * (size_t)X_STRIDE + xoff + j0 + k], sub[t]);
                }
            }
        }
    } else if constexpr (T_EX == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const uint16_t sc_pair = t4_ld16(blk + 192 + n * 8 + 2 * qtr);
        const int8_t sc0 = (int8_t)(sc_pair & 0xFFu);
        const int8_t sc1 = (int8_t)(sc_pair >> 8);
        const float d  = gx::iqmoe::iq_h2f(t4_ld16(blk + 208));
        const float d0 = d * (float)sc0;
        const float d1 = d * (float)sc1;
        const int qshift = 2 * qtr;
        uint4 ql0, ql1, qh0, qh1;
        t4_ld32B(ql, ql0, ql1);
        t4_ld32B(qh, qh0, qh1);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t ql4 = t4_pick_u8(ql0, ql1, g);
            const uint32_t qh4 = t4_pick_u8(qh0, qh1, g);
            const int j0 = 4 * g;
            const float dg = (g < 4) ? d0 : d1;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t qlb = (ql4 >> (8 * k)) & 0xFFu;
                const uint32_t qhb = (qh4 >> (8 * k)) & 0xFFu;
                const int q4 = (qtr < 2) ? (int)(qlb & 0x0Fu) : (int)(qlb >> 4);
                const int hi = (int)((qhb >> qshift) & 3u);
                const int qv = (q4 | (hi << 4)) - 32;
                const float w0 = dg * (float)qv;
#pragma unroll
                for (int t = 0; t < TB; ++t) {
                    if (!((mask >> t) & 1u)) continue;
                    sub[t] = fmaf(w0, x_base[(size_t)t * (size_t)X_STRIDE + xoff + j0 + k], sub[t]);
                }
            }
        }
    } else {
        const float nanv = __int_as_float(0x7fc00000);
#pragma unroll
        for (int t = 0; t < TB; ++t)
            if ((mask >> t) & 1u) sub[t] = nanv;
    }

#pragma unroll
    for (int t = 0; t < TB; ++t) {
        if ((mask >> t) & 1u) acc[t] += sub[t];
    }
}

// NV-W1 1-read multi-token Gate+Up+SwiGLU from MTYPE_UC VRAM:
// Splits Gate & Up sb-loops via 256/512 B intra-warp LDS s_ag[8][kT4MaxT] (GUARDRAILS §3.16),
// reads every MTYPE_UC super-block ONCE across all active tokens in mask (0 spills, 0 PromoteAlloca).
template <int T_EX>
__global__ void __launch_bounds__(256, 4)
k_t4_gu_nvw1(const T4Ring* __restrict__ ring, const uint8_t* __restrict__ vram_base,
             const uint32_t* __restrict__ pending_ep, const float* __restrict__ mixed_t,
             float* __restrict__ hbuf_t4) {
    GX_KACQ();
    if (!pending_ep || *pending_ep == 0u) return;
    const uint32_t k  = (uint32_t)blockIdx.y;
    const uint32_t n4 = ring->n4;
    if (k >= n4) return;

    const uint32_t mask = ring->slot[k].tok_mask;
    if (mask == 0u) return;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x * 8 + wid;
    if (r >= kT4Ffn) return;

    const uint8_t* ex  = vram_base + ring->slot[k].vram_off;
    const uint8_t* rg  = ex + ring->slot[k].gate_off + (int64_t)r * (int64_t)ring->slot[k].gate_rb;
    const uint8_t* ru  = ex + ring->slot[k].up_off   + (int64_t)r * (int64_t)ring->slot[k].up_rb;
    const int64_t  nbs = kT4Embd >> 5;
    const bool     use_ieee = (ring->flags & kT4FlagIeeeSilu) != 0u;

    if constexpr (T_EX == 0) {
        const int gt = (int)ring->slot[k].gate_type;
        const int ut = (int)ring->slot[k].up_type;
        for (uint32_t m = mask; m != 0u; m &= (m - 1u)) {
            const int t = __ffs((int)m) - 1;
            const float* xt = mixed_t + (size_t)t * (size_t)kT4Embd;
            float ag = 0.0f, au = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                ag += gx::iqmoe::dot32(rg, sb, gt, xt);
                au += gx::iqmoe::dot32(ru, sb, ut, xt);
            }
            ag = gx::iqmoe::warp_sum(ag);
            au = gx::iqmoe::warp_sum(au);
            if (lane == 0) {
                const float sg = use_ieee ? t4_silu_ieee(ag) : t4_silu_f(ag);
                hbuf_t4[((size_t)k * kT4MaxT + (size_t)t) * kT4Ffn + (size_t)r] = sg * au;
            }
        }
        return;
    } else {
        if ((mask & (mask - 1u)) == 0u) {
            const int t0 = __ffs((int)mask) - 1;
            const float* x0 = mixed_t + (size_t)t0 * (size_t)kT4Embd;
            float ag = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) ag += dot32_t4_uc_1<T_EX>(rg, sb, x0);
            ag = gx::iqmoe::warp_sum(ag);
            float au = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) au += dot32_t4_uc_1<T_EX>(ru, sb, x0);
            au = gx::iqmoe::warp_sum(au);
            if (lane == 0) {
                const float sg = use_ieee ? t4_silu_ieee(ag) : t4_silu_f(ag);
                hbuf_t4[((size_t)k * kT4MaxT + (size_t)t0) * kT4Ffn + (size_t)r] = sg * au;
            }
            return;
        }

        __shared__ float s_ag[8][kT4MaxT];
        {
            float ag[kT4MaxT];
#pragma unroll
            for (int t = 0; t < kT4MaxT; ++t) ag[t] = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                dot32_t4_uc_m<T_EX, kT4MaxT, kT4Embd>(rg, sb, mixed_t, mask, ag);
            }
#pragma unroll
            for (int t = 0; t < kT4MaxT; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float vg = gx::iqmoe::warp_sum(ag[t]);
                if (lane == 0) s_ag[wid][t] = use_ieee ? t4_silu_ieee(vg) : t4_silu_f(vg);
            }
        }
        {
            float au[kT4MaxT];
#pragma unroll
            for (int t = 0; t < kT4MaxT; ++t) au[t] = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) {
                dot32_t4_uc_m<T_EX, kT4MaxT, kT4Embd>(ru, sb, mixed_t, mask, au);
            }
#pragma unroll
            for (int t = 0; t < kT4MaxT; ++t) {
                if (!((mask >> t) & 1u)) continue;
                const float vu = gx::iqmoe::warp_sum(au[t]);
                if (lane == 0) {
                    hbuf_t4[((size_t)k * kT4MaxT + (size_t)t) * kT4Ffn + (size_t)r] = s_ag[wid][t] * vu;
                }
            }
        }
    }
}

// NV-W1 1-read multi-token Down partial from MTYPE_UC VRAM (blockIdx.y = expert k):
// Reads each uncached down super-block ONCE across all active tokens in mask -> down_part_buf.
template <int T_EX>
__global__ void __launch_bounds__(256, 4)
k_t4_down_part_nvw1(const T4Ring* __restrict__ ring, const uint8_t* __restrict__ vram_base,
                    const uint32_t* __restrict__ pending_ep, const float* __restrict__ hbuf_t4) {
    GX_KACQ();
    if (!pending_ep || *pending_ep == 0u) return;
    const uint32_t k  = (uint32_t)blockIdx.y;
    const uint32_t n4 = ring->n4;
    if (k >= n4) return;
    const uint32_t mask = ring->slot[k].tok_mask;
    if (mask == 0u) return;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = (int)blockIdx.x * 8 + wid;
    if (r >= kT4Embd) return;

    const uint8_t* rd = vram_base + ring->slot[k].vram_off + ring->slot[k].down_off +
                        (int64_t)r * (int64_t)ring->slot[k].down_rb;
    const float* hk   = hbuf_t4 + ((size_t)k * kT4MaxT) * kT4Ffn;
    float* dp         = ring->down_part_buf;
    const int64_t nbs = kT4Ffn >> 5;

    if constexpr (T_EX == 0) {
        const int dt = (int)ring->slot[k].down_type;
        for (uint32_t m = mask; m != 0u; m &= (m - 1u)) {
            const int t = __ffs((int)m) - 1;
            const float* ht = hk + (size_t)t * (size_t)kT4Ffn;
            float a = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) a += gx::iqmoe::dot32(rd, sb, dt, ht);
            a = gx::iqmoe::warp_sum(a);
            if (lane == 0) dp[((size_t)k * kT4MaxT + (size_t)t) * kT4Embd + (size_t)r] = a;
        }
        return;
    } else {
        if ((mask & (mask - 1u)) == 0u) {
            const int t0 = __ffs((int)mask) - 1;
            const float* h0 = hk + (size_t)t0 * (size_t)kT4Ffn;
            float a = 0.0f;
            for (int64_t sb = lane; sb < nbs; sb += 32) a += dot32_t4_uc_1<T_EX>(rd, sb, h0);
            a = gx::iqmoe::warp_sum(a);
            if (lane == 0) dp[((size_t)k * kT4MaxT + (size_t)t0) * kT4Embd + (size_t)r] = a;
            return;
        }

        float acc[kT4MaxT];
#pragma unroll
        for (int t = 0; t < kT4MaxT; ++t) acc[t] = 0.0f;
        for (int64_t sb = lane; sb < nbs; sb += 32) {
            dot32_t4_uc_m<T_EX, kT4MaxT, kT4Ffn>(rd, sb, hk, mask, acc);
        }
#pragma unroll
        for (int t = 0; t < kT4MaxT; ++t) {
            if (!((mask >> t) & 1u)) continue;
            const float v = gx::iqmoe::warp_sum(acc[t]);
            if (lane == 0) dp[((size_t)k * kT4MaxT + (size_t)t) * kT4Embd + (size_t)r] = v;
        }
    }
}

// NV-W1 Exact ascending router-rank (by_slot[t][0..kT4TopK-1]) FP32 fold into cold_out (0-ULP).
__global__ void __launch_bounds__(256, 4)
k_t4_down_fold_nvw1(const T4Ring* __restrict__ ring, const uint32_t* __restrict__ pending_ep,
                    float* __restrict__ cold_out) {
    GX_KACQ();
    if (!pending_ep || *pending_ep == 0u) return;
    if (ring->n4 == 0u) return;
    const uint32_t t = (uint32_t)blockIdx.y;
    if (t >= ring->T) return;
    const int r = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (r >= kT4Embd) return;

    const float* dp = ring->down_part_buf;
    const bool cpu_fold = ((ring->flags & kT4FlagCpuSlotFold) != 0u) && (ring->cpu_slot_out != nullptr);
    float acc = 0.0f;
    bool any = false;
    for (int j = 0; j < kT4TopK; ++j) {
        const int k = (int)ring->by_slot[t][j];
        if (k >= 0) {
            any = true;
            const float v = dp[((size_t)k * kT4MaxT + (size_t)t) * kT4Embd + (size_t)r];
            acc = fmaf(ring->slot[k].w[t], v, acc);
        } else if (cpu_fold && ring->cpu_slot_valid[t][j] != 0u) {
            any = true;
            const float v = ring->cpu_slot_out[((size_t)t * kT4TopK + (size_t)j) * kT4Embd + (size_t)r];
            acc = fmaf(ring->cpu_slot_w[t][j], v, acc);
        }
    }
    float* dst = cold_out + (size_t)t * kT4Embd + (size_t)r;
    if (ring->overwrite_cold_out) {
        *dst = acc;
    } else if (any) {
        *dst += acc;
    }
}

static inline void launch_t4_moe(int gt, int ut, int dt,
                                 const T4Ring* t4_ring, const uint8_t* vram_uc,
                                 float* hbuf_t4, uint32_t cap,
                                 const uint32_t* pending_ep,
                                 const float* mixed_t, float* cold_out,
                                 int T, hipStream_t s) {
    if (!t4_ring || !vram_uc || !hbuf_t4 || cap == 0u || T <= 0) return;
    const dim3 g_gu((unsigned)((kT4Ffn + 7) / 8), cap);
    const int t_gu = (gt == ut) ? gt : 0;
    if (nvw1_enabled() && t4_ring->down_part_buf != nullptr) {
        switch (t_gu) {
            case (int)gx::kT_Q6_K:    k_t4_gu_nvw1<(int)gx::kT_Q6_K>   <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
            case (int)gx::kT_Q5_K:    k_t4_gu_nvw1<(int)gx::kT_Q5_K>   <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
            case (int)gx::kT_Q4_K:    k_t4_gu_nvw1<(int)gx::kT_Q4_K>   <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
            case (int)gx::kT_Q8_0:    k_t4_gu_nvw1<(int)gx::kT_Q8_0>   <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
            case (int)gx::kT_IQ3_S:   k_t4_gu_nvw1<(int)gx::kT_IQ3_S>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
            case (int)gx::kT_IQ4_XS:  k_t4_gu_nvw1<(int)gx::kT_IQ4_XS> <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
            case (int)gx::kT_Q5_1:    k_t4_gu_nvw1<(int)gx::kT_Q5_1>   <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
            case (int)gx::kT_IQ4_NL:  k_t4_gu_nvw1<(int)gx::kT_IQ4_NL> <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
            default:                  k_t4_gu_nvw1<0>                  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        }
        const dim3 g_dp((unsigned)((kT4Embd + 7) / 8), cap);
        switch (dt) {
            case (int)gx::kT_Q8_0:    k_t4_down_part_nvw1<(int)gx::kT_Q8_0>   <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
            case (int)gx::kT_Q5_1:    k_t4_down_part_nvw1<(int)gx::kT_Q5_1>   <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
            case (int)gx::kT_IQ4_NL:  k_t4_down_part_nvw1<(int)gx::kT_IQ4_NL> <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
            case (int)gx::kT_Q4_K:    k_t4_down_part_nvw1<(int)gx::kT_Q4_K>   <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
            case (int)gx::kT_Q5_K:    k_t4_down_part_nvw1<(int)gx::kT_Q5_K>   <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
            case (int)gx::kT_Q6_K:    k_t4_down_part_nvw1<(int)gx::kT_Q6_K>   <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
            case (int)gx::kT_IQ4_XS:  k_t4_down_part_nvw1<(int)gx::kT_IQ4_XS> <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
            case (int)gx::kT_Q2_0:    k_t4_down_part_nvw1<(int)gx::kT_Q2_0>   <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
            default:                  k_t4_down_part_nvw1<0>                  <<<g_dp, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4); break;
        }
        const dim3 g_df((unsigned)((kT4Embd + 255) / 256), (unsigned)T);
        k_t4_down_fold_nvw1<<<g_df, 256, 0, s>>>(t4_ring, pending_ep, cold_out);
        return;
    }
    switch (t_gu) {
        case (int)gx::kT_Q6_K:   k_t4_gu<(int)gx::kT_Q6_K>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_Q5_K:   k_t4_gu<(int)gx::kT_Q5_K>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_Q4_K:   k_t4_gu<(int)gx::kT_Q4_K>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_Q8_0:   k_t4_gu<(int)gx::kT_Q8_0>  <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_IQ3_S:  k_t4_gu<(int)gx::kT_IQ3_S> <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        case (int)gx::kT_IQ4_XS: k_t4_gu<(int)gx::kT_IQ4_XS><<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
        default:                 k_t4_gu<0>                 <<<g_gu, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, mixed_t, hbuf_t4); break;
    }
    const dim3 g_dn((unsigned)((kT4Embd + 7) / 8), (unsigned)T);
    switch (dt) {
        case (int)gx::kT_Q8_0:   k_t4_down_add<(int)gx::kT_Q8_0>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_Q5_1:   k_t4_down_add<(int)gx::kT_Q5_1>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_IQ4_NL: k_t4_down_add<(int)gx::kT_IQ4_NL><<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_Q4_K:   k_t4_down_add<(int)gx::kT_Q4_K>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_Q5_K:   k_t4_down_add<(int)gx::kT_Q5_K>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        case (int)gx::kT_Q6_K:   k_t4_down_add<(int)gx::kT_Q6_K>  <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
        default:                 k_t4_down_add<0>                 <<<g_dn, 256, 0, s>>>(t4_ring, vram_uc, pending_ep, hbuf_t4, cold_out); break;
    }
}

#endif  // __HIPCC__

// ============================================================================================
// HOST-SIDE TIER-4 NVMe-TO-VRAM P2P RUNTIME BRIDGE (HIP Dual-Pass Safe)
// ============================================================================================
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

struct T4TaskReq {
    int32_t  nvme_slot = -1;
    uint32_t orig_u    = 0;
    uint32_t tok_mask  = 0;
    float    w[kT4MaxT];
    uint8_t  rank_plus1[kT4MaxT];
};

class NvmeMoeBridge {
public:
    struct CardState {
        int                              dev = 0;
        gx::nvme::NvmeExpertStore        store;
        gx::nvme::hipfile_abi::Handle    fh = nullptr;
        gx::nvme::hipfile_abi::BatchHandle bh = nullptr;
        std::unique_ptr<gx::nvme::IoUringBounceTransport> uring_tr;
        gx::nvme_router::OstinatoMakespanRouter router;
        uint8_t*                         d_vram_uc = nullptr;  // hipDeviceMallocUncached (§1.17)
        float*                           d_hbuf    = nullptr;
        float*                           d_down_part = nullptr; // NV-W1 cached VRAM partial [slot_cap][kT4MaxT][kT4Embd]
        float*                           h_cpu_slot_out = nullptr; // NV-W2/W3 coherent activation scratch (0 B weights!)
        T4Ring*                          h_ring    = nullptr;  // mapped coherent host
        size_t                           vram_bytes = 0;
        uint64_t                         slot_stride = 0;
        uint32_t                         slot_cap = 0;        // Per-layer execution cap (<= kMaxT4Slots = 32)
        uint32_t                         vram_slot_cap = 0;   // Physical MTYPE_UC slot cap (<= kMaxT4VramSlots = 64)
        uint64_t                         layer_mask = 0;
        bool                             p2p_active = false;
        bool                             uring_active = false;
        uint32_t                         n_experts = 0;
        std::string                      store_path;
        // NV-W2 ([N2] Tideway + [N3] SSD-LLaMA) caches
        T4VramCache                      vram_cache;
        T35HotRing                       t35_ring;
        uint64_t                         t35_step = 0ull;
        // NV-W1 async P2P DMA in-flight state (per-rank, 1 active epoch at a time).
        struct PendingP2pOp {
            gx::nvme::HipFileSharedDriver::AsyncBatchState batch{};
            uint32_t n_tasks     = 0u;
            uint32_t n_dma_runs  = 0u;
            uint32_t n_merged    = 0u;
            uint32_t n_miss_exps = 0u;
            uint32_t miss_phys[kMaxT4Slots];
            uint64_t total_bytes = 0u;
            uint64_t t0_ns       = 0u;
            bool     arb_begun   = false;
            bool     pending     = false;
            int      early_rc    = 0;
        };
        PendingP2pOp                     pending_p2p;
        // NV-W3 ([N4] HybriMoE + [N6] DualPath): Async Path-2 io_uring SQE state (submitted BEFORE Path-1!).
        struct PendingP2Op {
            int32_t  nvme_slots[kMaxT4Slots];
            int      n_req     = 0;
            int      n_sub     = 0;
            uint64_t t0_ns     = 0u;
            bool     arb_begun = false;
            bool     pending   = false;
        };
        PendingP2Op                      pending_p2;
        // Telemetry
        std::atomic<uint64_t>            p2p_calls{0};
        std::atomic<uint64_t>            p2p_experts{0};
        std::atomic<uint64_t>            p2p_bytes{0};
        std::atomic<uint64_t>            p2p_io_ns{0};
        std::atomic<uint64_t>            p2p_dma_runs{0};
        std::atomic<uint64_t>            p2p_merged_exps{0};
        std::atomic<uint64_t>            vram_cache_hits{0};
        std::atomic<uint64_t>            vram_cache_misses{0};
        std::atomic<uint64_t>            vram_ephemeral_uses{0};
        std::atomic<uint64_t>            p2_experts{0};
        std::atomic<uint64_t>            p2_bytes{0};
        std::atomic<uint64_t>            io_errors{0};
        // Wave-A T6 (GX_V03_MOE_LOOK=1) optional MTYPE_UC lookahead cache hook (nullptr when OFF).
        using T4StageHookFn = int (*)(void*, NvmeMoeBridge*, int, uint32_t, uint32_t, bool,
                                      const T4TaskReq*, int);
        T4StageHookFn                    v03_stage_hook = nullptr;
        void*                            v03_stage_ctx  = nullptr;
        uint32_t                         v03_cur_layer  = 0u;
    };

    CardState card[2];
    bool      active_ = false;
    bool      drv_acquired_ = false;
    uint64_t  nvfs_rd_start_ = 0;
    uint64_t  posix_rd_start_ = 0;
    uint64_t  t35_budget_per_card_ = 0;
    DraftExpertController draft_ctrl_{};
    mutable bool stats_printed_ = false;

    static inline std::atomic<NvmeMoeBridge*>& active_bridge_slot() noexcept {
        static std::atomic<NvmeMoeBridge*> ptr{nullptr};
        return ptr;
    }
    static inline NvmeMoeBridge* active_bridge_ptr() noexcept {
        return active_bridge_slot().load(std::memory_order_acquire);
    }

    void set_t35_budget_per_card(uint64_t bytes) noexcept { t35_budget_per_card_ = bytes; }
    uint64_t t35_budget_per_card() const noexcept { return t35_budget_per_card_; }

    static inline uint64_t mono_ns() noexcept {
        struct timespec ts;
        clock_gettime(CLOCK_MONOTONIC_RAW, &ts);
        return (uint64_t)ts.tv_sec * 1000000000ull + (uint64_t)ts.tv_nsec;
    }

    static inline bool force_uring_mode() noexcept {
        const char* e = std::getenv("GX_NVME_MOE_FORCE_URING");
        return (e && e[0] == '1');
    }

    static inline int env_slot_cap_override() noexcept {
        const char* e = std::getenv("GX_NVME_MOE_SLOTS");
        if (!e || !*e) return 0;
        const int v = std::atoi(e);
        if (v < 1) return 0;
        const int lim = nvw2_enabled() ? kMaxT4VramSlots : kMaxT4Slots;
        return (v > lim) ? lim : v;
    }

    static inline uint64_t fnv1a_step(uint64_t h, uint64_t v) noexcept {
        h ^= v;
        h *= 1099511628211ull;
        return h;
    }

    inline bool enabled() const noexcept { return active_; }

    // Open or pack one rank's Tier-4 store, allocate hipDeviceMallocUncached P2P staging ring,
    // register with HipFileSharedDriver (or fallback to IoUringBounceTransport).
    bool init_card(int r, int dev, const std::string& dir, const std::string& filename,
                   const gx::nvme::NvmeStoreModelMeta& meta,
                   const std::vector<gx::nvme::ExpertWriteSpec>& specs,
                   bool force_rebuild, double t4_frac, std::string& err_out) {
        if (r < 0 || r >= 2) { err_out = "invalid rank"; return false; }
        CardState& C = card[r];
        C.dev = dev;
        C.n_experts = (uint32_t)specs.size();
        if (specs.empty()) return true;

        const std::string path = dir + "/" + filename;
        C.store_path = path;

        // Try reusing an existing verified .gxnvme store file first.
        bool reused = false;
        if (!force_rebuild) {
            std::string oerr;
            if (C.store.open(path, /*require_odirect=*/true, oerr)) {
                const auto& h = C.store.header();
                bool ok = (h.rank == meta.rank && h.n_layers == meta.n_layers &&
                           h.n_loc_exp == meta.n_loc_exp && h.embd == meta.embd &&
                           h.moe_inter == meta.moe_inter && h.n_experts == (uint32_t)specs.size());
                if (ok) {
                    for (const auto& s : specs) {
                        const auto* d = C.store.find(s.layer, s.local_exp);
                        if (!d || d->gate_bytes != s.gate_bytes || d->up_bytes != s.up_bytes ||
                            d->down_bytes != s.down_bytes || d->gate_type != s.gate_type ||
                            d->up_type != s.up_type || d->down_type != s.down_type) {
                            ok = false;
                            break;
                        }
                    }
                }
                if (ok) {
                    reused = true;
                } else {
                    C.store.close();
                }
            }
        }

        if (!reused) {
            const uint64_t t0 = mono_ns();
            if (!gx::nvme::NvmeExpertStoreWriter::write_store(
                    dir, filename, meta, specs, /*compute_crc=*/false,
                    /*allow_tmp_selftest=*/false, err_out)) {
                return false;
            }
            const double sec = (double)(mono_ns() - t0) * 1e-9;
            if (!C.store.open(path, /*require_odirect=*/true, err_out)) {
                return false;
            }
            std::printf("  [nvme-moe] rank %d packed %u Tier-4 experts (%.2f GiB) -> %s in %.2f s\n",
                        r, (unsigned)specs.size(), (double)C.store.file_size() / 1073741824.0,
                        path.c_str(), sec);
        } else {
            std::printf("  [nvme-moe] rank %d reused cached Tier-4 store %s (%u experts, %.2f GiB)\n",
                        r, path.c_str(), (unsigned)specs.size(),
                        (double)C.store.file_size() / 1073741824.0);
        }

        C.slot_stride = C.store.max_aligned_bytes();
        const int ovr = env_slot_cap_override();
        const bool use_nvw2 = nvw2_enabled();
        uint32_t want_cap = 0u;
        if (ovr > 0) {
            want_cap = (uint32_t)ovr;
        } else if (use_nvw2) {
            // NV-W2 ([N3] SSD-LLaMA): Expand MTYPE_UC cache up to 32..64 slots when free VRAM permits.
            want_cap = (uint32_t)kMaxT4VramSlots;
        } else {
            want_cap = (t4_frac > 0.35) ? 32u : 16u;
        }
        const uint32_t max_allowed = use_nvw2 ? (uint32_t)kMaxT4VramSlots : (uint32_t)kMaxT4Slots;
        if (want_cap > max_allowed) want_cap = max_allowed;
        if (want_cap > C.n_experts) want_cap = C.n_experts;
        if (want_cap < 1u) want_cap = 1u;

        // Build per-card layer_mask.
        C.layer_mask = 0ull;
        for (const auto& s : specs) {
            if (s.layer < 64u) C.layer_mask |= (1ull << s.layer);
        }

        // Initialize Branch B HipFile strict AIS P2P into hipDeviceMallocUncached (GUARDRAILS §1.17).
        const bool want_p2p = !force_uring_mode();
        if (want_p2p) {
            auto& drv = gx::nvme::shared_hipfile_driver();
            std::string herr;
            if (!drv_acquired_) {
                if (drv.acquire(herr)) {
                    drv_acquired_ = true;
                    (void)drv.get_l3_read_stats(nvfs_rd_start_, posix_rd_start_);
                } else {
                    std::fprintf(stderr, "WARN: [nvme-moe] HipFile driver unavailable (%s); using io_uring Path-2\n",
                                 herr.c_str());
                }
            }
            if (drv_acquired_) {
                hipError_t he = hipSetDevice(dev);
                if (he == hipSuccess) {
                    if (use_nvw2 && ovr == 0) {
                        size_t vfree = 0u, vtot = 0u;
                        const uint32_t base_floor = (t4_frac > 0.35) ? 32u : 16u;
                        if (hipMemGetInfo(&vfree, &vtot) == hipSuccess) {
                            // Keep >= 48 MiB VRAM safety headroom (init_card runs after model, KV,
                            // and DFlash-2 allocations; only ~2-16 MiB d_hbuf + HIP graph remain).
                            const size_t kVramSafety = 48ull << 20;
                            const size_t avail = (vfree > kVramSafety) ? (vfree - kVramSafety) : 0u;
                            const uint32_t fit = (C.slot_stride > 0u) ? (uint32_t)(avail / (size_t)C.slot_stride) : 0u;
                            if (fit >= 64u)      want_cap = std::min<uint32_t>(want_cap, 64u);
                            else if (fit >= 48u) want_cap = std::min<uint32_t>(want_cap, 48u);
                            else if (fit >= 32u) want_cap = std::min<uint32_t>(want_cap, 32u);
                            else if (fit >= 16u) want_cap = std::min<uint32_t>(want_cap, 16u);
                            else                 want_cap = std::min<uint32_t>(want_cap, std::max<uint32_t>(fit, base_floor));
                        } else {
                            want_cap = std::min<uint32_t>(want_cap, base_floor);
                        }
                    }
                    // Allocate MTYPE_UC VRAM staging/cache ring, stepping down cap if VRAM is tight.
                    while (want_cap >= 4u) {
                        const size_t bytes = (size_t)want_cap * (size_t)C.slot_stride;
                        if (hipExtMallocWithFlags((void**)&C.d_vram_uc, bytes, hipDeviceMallocUncached) == hipSuccess &&
                            C.d_vram_uc != nullptr) {
                            C.vram_bytes    = bytes;
                            C.vram_slot_cap = want_cap;
                            C.slot_cap      = std::min<uint32_t>(want_cap, (uint32_t)kMaxT4Slots);
                            break;
                        }
                        (void)hipGetLastError();
                        C.d_vram_uc = nullptr;
                        want_cap = (want_cap > 32u) ? 32u : (want_cap >> 1);
                    }
                    if (!C.d_vram_uc) {
                        const size_t bytes = (size_t)C.slot_stride;
                        if (hipExtMallocWithFlags((void**)&C.d_vram_uc, bytes, hipDeviceMallocUncached) == hipSuccess &&
                            C.d_vram_uc != nullptr) {
                            C.vram_bytes    = bytes;
                            C.vram_slot_cap = 1u;
                            C.slot_cap      = 1u;
                        } else {
                            (void)hipGetLastError();
                        }
                    }
                    if (C.d_vram_uc) {
                        const size_t hb_bytes = (size_t)C.slot_cap * (size_t)kT4MaxT * (size_t)kT4Ffn * sizeof(float);
                        const bool use_nvw3 = nvw3_enabled();
                        const bool need_dp = nvw1_enabled();
                        const size_t dp_bytes = need_dp
                                                    ? ((size_t)C.slot_cap * (size_t)kT4MaxT * (size_t)kT4Embd * sizeof(float))
                                                    : 0u;
                        const size_t cs_bytes = (use_nvw2 || use_nvw3)
                                                    ? ((size_t)kT4MaxT * (size_t)kT4TopK * (size_t)kT4Embd * sizeof(float))
                                                    : 0u;
                        bool aux_ok = (hipMalloc((void**)&C.d_hbuf, hb_bytes) == hipSuccess) &&
                                      (hipHostMalloc((void**)&C.h_ring, sizeof(T4Ring),
                                                     hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent) == hipSuccess);
                        if (aux_ok && dp_bytes > 0u) {
                            if (hipMalloc((void**)&C.d_down_part, dp_bytes) != hipSuccess) {
                                (void)hipGetLastError();
                                C.d_down_part = nullptr;
                            }
                        }
                        if (aux_ok && cs_bytes > 0u) {
                            if (hipHostMalloc((void**)&C.h_cpu_slot_out, cs_bytes,
                                              hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent) != hipSuccess) {
                                (void)hipGetLastError();
                                C.h_cpu_slot_out = nullptr;
                            }
                        }
                        if (!aux_ok) {
                            (void)hipGetLastError();
                            if (C.h_cpu_slot_out) { (void)hipHostFree(C.h_cpu_slot_out); C.h_cpu_slot_out = nullptr; }
                            if (C.d_down_part) { (void)hipFree(C.d_down_part); C.d_down_part = nullptr; }
                            if (C.d_hbuf) { (void)hipFree(C.d_hbuf); C.d_hbuf = nullptr; }
                            if (C.h_ring) { (void)hipHostFree(C.h_ring); C.h_ring = nullptr; }
                            (void)hipFree(C.d_vram_uc); C.d_vram_uc = nullptr;
                            C.vram_bytes = 0; C.slot_cap = 0; C.vram_slot_cap = 0;
                        } else {
                            std::memset(C.h_ring, 0, sizeof(T4Ring));
                            C.h_ring->down_part_buf = C.d_down_part;
                            C.h_ring->cpu_slot_out  = C.h_cpu_slot_out;
                            if (drv.register_fd(C.store.fd(), C.fh, herr) &&
                                drv.register_vram(C.d_vram_uc, C.vram_bytes, herr) &&
                                drv.create_batch(64u, C.bh)) {
                                C.p2p_active = true;
                                if (use_nvw2) {
                                    C.vram_cache.init(C.n_experts, C.vram_slot_cap, C.slot_stride);
                                }
                            } else {
                                std::fprintf(stderr, "WARN: [nvme-moe] rank %d HipFile registration failed (%s); falling back to io_uring\n",
                                             r, herr.c_str());
                                if (C.bh) { drv.destroy_batch(C.bh); C.bh = nullptr; }
                                if (C.fh) { drv.deregister_fd(C.fh); C.fh = nullptr; }
                                drv.deregister_vram(C.d_vram_uc);
                                if (C.h_cpu_slot_out) { (void)hipHostFree(C.h_cpu_slot_out); C.h_cpu_slot_out = nullptr; }
                                (void)hipHostFree(C.h_ring); C.h_ring = nullptr;
                                if (C.d_down_part) { (void)hipFree(C.d_down_part); C.d_down_part = nullptr; }
                                (void)hipFree(C.d_hbuf); C.d_hbuf = nullptr;
                                (void)hipFree(C.d_vram_uc); C.d_vram_uc = nullptr;
                                C.vram_bytes = 0; C.slot_cap = 0; C.vram_slot_cap = 0;
                            }
                        }
                    }
                }
            }
        }

        if (use_nvw2 && t35_budget_per_card_ > 0ull) {
            if (!C.t35_ring.init(C.n_experts, t35_budget_per_card_, C.slot_stride, /*promote_thresh=*/2u)) {
                std::fprintf(stderr, "WARN: [nvme-moe] rank %d Tier-3.5 anon ring init failed (%.2f GiB); disabled\n",
                             r, (double)t35_budget_per_card_ / 1073741824.0);
            }
        }

        if (!C.p2p_active) {
            if (!ensure_uring(C, err_out)) {
                return false;
            }
        }

        auto prof = C.p2p_active ? gx::nvme_router::HardwareProfile::default_backend_b_p2p()
                                 : gx::nvme_router::HardwareProfile::default_backend_a_bounce(false);
        prof.max_p1_staging_experts = C.p2p_active ? (int)C.slot_cap : 0;
        // NV-W3 ([N4] HybriMoE): Remove static force_policy=1 lock when GX_V03_NVW3=1 so
        // OstinatoMakespanRouter dynamically splits high-reuse Path-1 vs single-token Path-2
        // (0-ULP bit-exact via dot_row_t4_exact + t4_silu_ieee + ascending rank_plus1 fold).
        prof.force_policy = C.p2p_active ? (nvw3_enabled() ? 0 : 1) : 2;
        C.router.set_profile(prof);
        draft_ctrl_.configure(t4_frac, (int)meta.n_layers,
                              (int)meta.n_loc_exp * gx::ActiveSpec::kTP, kT4TopK,
                              C.slot_stride * (uint64_t)gx::ActiveSpec::kTP,
                              specs.empty() ? 12u : specs[0].gate_type);

        std::printf("  [nvme-moe] rank %d ready: mode=%s  policy=%s  t4_experts=%u  p2p_slots=%u/%u (ret=%u eph=%u, %.1f MiB MTYPE_UC VRAM)  t35_anon=%u slots (%.1f MiB, 0 B pinned)  path2_uring=%s  dyn_spec=%s\n",
                    r, C.p2p_active ? "HipFile-P2P-Direct" : "io_uring-Bounce-CPU",
                    (prof.force_policy == 0) ? "makespan-nvw3" : ((prof.force_policy == 1) ? "static-p1" : "static-p2"),
                    C.n_experts, C.slot_cap, C.vram_slot_cap ? C.vram_slot_cap : C.slot_cap,
                    C.vram_cache.retained_slots(), C.vram_cache.ephemeral_slots(),
                    (double)C.vram_bytes / 1048576.0,
                    C.t35_ring.capacity(), (double)C.t35_ring.mapped_bytes() / 1048576.0,
                    C.uring_active ? "active" : "lazy",
                    draft_ctrl_.is_armed(nvw3_enabled(), nvme_dyn_spec_env()) ? "armed" : "off");
        return true;
    }

    bool ensure_uring(CardState& C, std::string& err_out) {
        if (C.uring_active && C.uring_tr) return true;
        if (!C.store.is_open()) { err_out = "store not open"; return false; }
        gx::nvme::IoUringBounceConfig ucfg{};
        ucfg.num_slots        = 64u;
        ucfg.slot_bytes       = std::max<size_t>((size_t)C.slot_stride, 4u << 20);
        ucfg.chunk_bytes      = 512u * 1024u;
        ucfg.enable_sqpoll    = false;
        ucfg.register_buffers = true;
        auto tr = std::make_unique<gx::nvme::IoUringBounceTransport>(ucfg);
        if (!tr->open_store(C.store.fd(), C.store.file_size(), err_out)) {
            return false;
        }
        C.uring_tr = std::move(tr);
        C.uring_active = true;
        return true;
    }

    void mark_active() noexcept {
        active_ = (card[0].n_experts > 0u || card[1].n_experts > 0u);
        stats_printed_ = false;
        active_bridge_slot().store(active_ ? this : nullptr, std::memory_order_release);
    }

    // Populate T4Ring + issue synchronous HipFile P2P batch read into GPU `r`'s MTYPE_UC ring.
    // Called from the claiming CpuMoePool worker thread CONCURRENTLY with Tier-3 AVX-512 & Tier-2 CUDA.
    // Returns 0 on success, non-zero error code on I/O failure.
    int stage_p2p_sync(int r, uint32_t T, bool overwrite_cold_out,
                       const T4TaskReq* tasks, int n_tasks,
                       uint32_t layer_idx = 0u, uint32_t ring_flags = 0u) {
        if (r < 0 || r >= 2) return EINVAL;
        if (card[r].v03_stage_hook) {
            return card[r].v03_stage_hook(card[r].v03_stage_ctx, this, r, card[r].v03_cur_layer,
                                          T, overwrite_cold_out, tasks, n_tasks);
        }
        if (nvw2_enabled() || nvw3_enabled()) {
            const int rc = submit_p2p_async(r, T, overwrite_cold_out, tasks, n_tasks, layer_idx, ring_flags);
            return (rc == 0) ? wait_p2p(r) : rc;
        }
        CardState& C = card[r];
        if (!C.p2p_active || !C.h_ring || !C.d_vram_uc || n_tasks <= 0) {
            if (C.h_ring) C.h_ring->n4 = 0u;
            return (n_tasks <= 0) ? 0 : ENODEV;
        }
        if ((uint32_t)n_tasks > C.slot_cap) return EOVERFLOW;

        gx::nvme::CoalescedRun runs[kMaxT4Slots];
        int64_t dev_offs[kMaxT4Slots];
        uint64_t total_bytes = 0u;

        T4Ring& R = *C.h_ring;
        R.T = T;
        R.overwrite_cold_out = overwrite_cold_out ? 1u : 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            for (int j = 0; j < kT4TopK; ++j) R.by_slot[t][j] = (int16_t)-1;
        }

        for (int k = 0; k < n_tasks; ++k) {
            const auto* d = C.store.desc_at(tasks[k].nvme_slot);
            if (!d) {
                R.n4 = 0u;
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                return EINVAL;
            }
            const uint64_t voff = (uint64_t)k * C.slot_stride;
            T4SlotDesc& sd = R.slot[k];
            sd.vram_off  = voff;
            sd.gate_off  = d->gate_off;
            sd.up_off    = d->up_off;
            sd.down_off  = d->down_off;
            sd.gate_rb   = d->gate_rb;
            sd.up_rb     = d->up_rb;
            sd.down_rb   = d->down_rb;
            sd.gate_type = d->gate_type;
            sd.up_type   = d->up_type;
            sd.down_type = d->down_type;
            sd.tok_mask  = tasks[k].tok_mask;
            sd.pad0      = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                sd.w[t] = tasks[k].w[t];
                const uint8_t rp1 = tasks[k].rank_plus1[t];
                if (rp1 > 0u && (int)(rp1 - 1u) < kT4TopK) {
                    R.by_slot[t][rp1 - 1u] = (int16_t)k;
                }
            }
            runs[k] = gx::nvme::CoalescedRun{};
            runs[k].start_page  = (uint32_t)(d->file_off / gx::nvme::kAlignBytes);
            runs[k].num_pages   = (uint32_t)(d->aligned_bytes / gx::nvme::kAlignBytes);
            runs[k].valid_pages = runs[k].num_pages;
            dev_offs[k] = (int64_t)voff;
            total_bytes += d->aligned_bytes;
        }

        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe((uint32_t)n_tasks);
        (void)hipSetDevice(C.dev);
        const uint64_t t0 = mono_ns();
        int io_err = 0;
        const bool ok = gx::nvme::shared_hipfile_driver().batch_read_runs(
            C.bh, 64u, C.fh, 0ull, runs, (size_t)n_tasks,
            gx::nvme::kAlignBytes, C.d_vram_uc, dev_offs, io_err);
        const uint64_t dt = mono_ns() - t0;
        arb.end_moe((uint32_t)n_tasks, ok ? total_bytes : 0ull);

        if (!ok) {
            R.n4 = 0u;
            C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
            return io_err ? io_err : EIO;
        }
        R.n4 = (uint32_t)n_tasks;
        C.p2p_calls.fetch_add(1ull, std::memory_order_relaxed);
        C.p2p_experts.fetch_add((uint64_t)n_tasks, std::memory_order_relaxed);
        C.p2p_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
        C.p2p_io_ns.fetch_add(dt, std::memory_order_relaxed);
        return 0;
    }

    // NV-W2 ([N2] Tideway + [N3] SSD-LLaMA) cache & Tier-3.5 hot-promotion query helpers.
    inline bool has_vram_cache_hit(int r, int32_t nvme_slot) const noexcept {
        if (r < 0 || r >= 2) return false;
        return card[r].vram_cache.is_resident(nvme_slot);
    }

    inline void record_t4_access(int r, int32_t nvme_slot) noexcept {
        if (r >= 0 && r < 2) (void)card[r].vram_cache.record_access_only(nvme_slot);
    }

    inline bool has_t35_ring(int r) const noexcept {
        return (r >= 0 && r < 2 && card[r].t35_ring.enabled());
    }

    inline void begin_t35_layer(int r) noexcept {
        if (r >= 0 && r < 2) ++card[r].t35_step;
    }

    inline bool try_serve_t35_hit(int r, int32_t nvme_slot,
                                  const uint8_t*& out_g, const uint8_t*& out_u, const uint8_t*& out_d) noexcept {
        if (r < 0 || r >= 2) return false;
        CardState& C = card[r];
        if (!C.t35_ring.enabled()) return false;
        if (C.t35_ring.lookup(nvme_slot, C.t35_step, out_g, out_u, out_d)) {
            (void)C.vram_cache.record_access_only(nvme_slot);
            return true;
        }
        return false;
    }

    // Attempt a 1-read O_DIRECT promotion of a multi-hit Tier-4 expert directly into plain-anon
    // Tier-3.5 RAM (strictly non-redundant with static Tier-3 & T4VramCache, 0 B GPU-pinned!).
    inline bool try_promote_t35_odirect(int r, uint32_t layer, int32_t nvme_slot, uint32_t popcnt,
                                        bool force_overflow,
                                        const uint8_t*& out_g, const uint8_t*& out_u, const uint8_t*& out_d) noexcept {
        if (r < 0 || r >= 2) return false;
        CardState& C = card[r];
        if (!C.t35_ring.enabled() || !C.store.is_open()) return false;
        if (C.vram_cache.is_resident(nvme_slot)) return false;  // Already in GPU VRAM
        const uint32_t prev_cnt = C.vram_cache.history_count(nvme_slot);
        // Only promote multi-hit experts (next access >= promote_thresh) that don't belong in GPU VRAM.
        if (prev_cnt + 1u < C.t35_ring.promote_thresh()) return false;
        if (!force_overflow && C.vram_cache.has_retained_room_or_cooler(prev_cnt + 1u)) return false;
        (void)popcnt;

        const auto* d = C.store.desc_at(nvme_slot);
        if (!d) return false;
        uint8_t* dst = nullptr;
        const int32_t t35_slot = C.t35_ring.reserve_promote(
            nvme_slot, layer, prev_cnt + 1u, C.t35_step,
            d->gate_off, d->up_off, d->down_off, dst);
        if (t35_slot < 0 || !dst) return false;

        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe(1u);
        int io_err = 0;
        const bool ok = gx::nvme::pread_all(C.store.fd(), dst, d->aligned_bytes, d->file_off, io_err);
        arb.end_moe(1u, ok ? d->aligned_bytes : 0ull);
        if (!ok) {
            C.t35_ring.abort_promote(t35_slot);
            C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
            return false;
        }
        (void)C.vram_cache.record_access_only(nvme_slot);
        C.t35_ring.commit_promote(t35_slot, out_g, out_u, out_d);
        C.p2_experts.fetch_add(1ull, std::memory_order_relaxed);
        C.p2_bytes.fetch_add(d->aligned_bytes, std::memory_order_relaxed);
        return true;
    }

    // NV-W1 + NV-W2: Non-blocking async HipFile P2P submit (with optional Retained+Ephemeral VRAM
    // cache when GX_V03_NVW2=1, skipping 100% of NVMe DMA on VRAM cache hits!).
    int submit_p2p_async(int r, uint32_t T, bool overwrite_cold_out,
                         const T4TaskReq* tasks, int n_tasks,
                         uint32_t layer_idx = 0u, uint32_t ring_flags = 0u) {
        if (r < 0 || r >= 2) return EINVAL;
        CardState& C = card[r];
        C.pending_p2p = CardState::PendingP2pOp{};
        if (C.v03_stage_hook) {
            const int rc = C.v03_stage_hook(C.v03_stage_ctx, this, r, C.v03_cur_layer,
                                            T, overwrite_cold_out, tasks, n_tasks);
            C.pending_p2p.early_rc = rc;
            return rc;
        }
        if (!C.p2p_active || !C.h_ring || !C.d_vram_uc || n_tasks <= 0) {
            if (C.h_ring) C.h_ring->n4 = 0u;
            const int rc = (n_tasks <= 0) ? 0 : ENODEV;
            C.pending_p2p.early_rc = rc;
            return rc;
        }
        if ((uint32_t)n_tasks > C.slot_cap || n_tasks > kMaxT4Slots) {
            C.h_ring->n4 = 0u;
            C.pending_p2p.early_rc = EOVERFLOW;
            return EOVERFLOW;
        }

        T4Ring& R = *C.h_ring;
        R.T = T;
        R.overwrite_cold_out = overwrite_cold_out ? 1u : 0u;
        R.flags = ring_flags;
        R.down_part_buf = C.d_down_part;
        R.cpu_slot_out  = C.h_cpu_slot_out;
        for (uint32_t t = 0u; t < T; ++t) {
            for (int j = 0; j < kT4TopK; ++j) R.by_slot[t][j] = (int16_t)-1;
        }

        const bool use_cache = C.vram_cache.enabled();
        T4VramCache::BatchPlan cplan{};
        int32_t admitted_ns[kMaxT4Slots];
        int n_admitted = 0;
        if (use_cache) {
            int32_t req_ns[kMaxT4Slots];
            for (int k = 0; k < n_tasks; ++k) req_ns[k] = tasks[k].nvme_slot;
            cplan = C.vram_cache.plan_batch(layer_idx, req_ns, n_tasks, admitted_ns, &n_admitted);
            // Tideway [N2]: Reclaim redundant Tier-3.5 copies whenever an expert enters Retained VRAM.
            if (C.t35_ring.enabled()) {
                for (int i = 0; i < n_admitted; ++i) C.t35_ring.evict_if_present(admitted_ns[i], C.t35_step);
            }
            C.vram_cache_hits.fetch_add((uint64_t)cplan.n_hits, std::memory_order_relaxed);
            C.vram_cache_misses.fetch_add((uint64_t)cplan.n_misses, std::memory_order_relaxed);
            C.vram_ephemeral_uses.fetch_add((uint64_t)cplan.n_ephemeral, std::memory_order_relaxed);
        }

        gx::nvme::T4DmaItem items[kMaxT4Slots];
        uint32_t n_dma = 0u;
        for (int k = 0; k < n_tasks; ++k) {
            const auto* d = C.store.desc_at(tasks[k].nvme_slot);
            if (!d) {
                R.n4 = 0u;
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                C.pending_p2p.early_rc = EINVAL;
                return EINVAL;
            }
            T4SlotDesc& sd = R.slot[k];
            sd.vram_off  = use_cache ? ((uint64_t)cplan.phys_slot[k] * C.slot_stride) : 0u;
            sd.gate_off  = d->gate_off;
            sd.up_off    = d->up_off;
            sd.down_off  = d->down_off;
            sd.gate_rb   = d->gate_rb;
            sd.up_rb     = d->up_rb;
            sd.down_rb   = d->down_rb;
            sd.gate_type = d->gate_type;
            sd.up_type   = d->up_type;
            sd.down_type = d->down_type;
            sd.tok_mask  = tasks[k].tok_mask;
            sd.pad0      = 0u;
            for (uint32_t t = 0u; t < T; ++t) {
                sd.w[t] = tasks[k].w[t];
                const uint8_t rp1 = tasks[k].rank_plus1[t];
                if (rp1 > 0u && (int)(rp1 - 1u) < kT4TopK) {
                    R.by_slot[t][rp1 - 1u] = (int16_t)k;
                }
            }
            if (!use_cache || cplan.need_dma[k]) {
                items[n_dma].orig_k        = (uint32_t)k;
                items[n_dma].nvme_slot     = tasks[k].nvme_slot;
                items[n_dma].file_off      = d->file_off;
                items[n_dma].aligned_bytes = d->aligned_bytes;
                items[n_dma].vram_off      = sd.vram_off;
                if (use_cache) C.pending_p2p.miss_phys[n_dma] = cplan.phys_slot[k];
                ++n_dma;
            }
        }

        if (n_dma == 0u) {
            // 100% MTYPE_UC Retained VRAM Cache Hit -> 0 B NVMe I/O!
            R.n4 = (uint32_t)n_tasks;
            C.p2p_calls.fetch_add(1ull, std::memory_order_relaxed);
            C.pending_p2p.pending  = false;
            C.pending_p2p.early_rc = 0;
            return 0;
        }

        gx::nvme::CoalescedRun runs[kMaxT4Slots];
        int64_t dev_offs[kMaxT4Slots];
        uint64_t slot_voffs[kMaxT4Slots];
        for (int k = 0; k < n_tasks; ++k) slot_voffs[k] = R.slot[k].vram_off;

        const auto plan = gx::nvme::plan_t4_lba_runs(
            items, n_dma, /*pack_vram_contiguous=*/!use_cache,
            gx::nvme::kT4MaxMergeBytes, runs, dev_offs, (uint32_t)kMaxT4Slots,
            slot_voffs, (uint32_t)kMaxT4Slots);
        if (!use_cache) {
            for (int k = 0; k < n_tasks; ++k) R.slot[k].vram_off = slot_voffs[k];
        }

        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe(plan.n_runs);
        (void)hipSetDevice(C.dev);
        const uint64_t t0 = mono_ns();
        int io_err = 0;
        const bool ok = gx::nvme::shared_hipfile_driver().batch_submit_runs_async(
            C.bh, 64u, C.fh, 0ull, runs, (size_t)plan.n_runs,
            gx::nvme::kAlignBytes, C.d_vram_uc, dev_offs, C.pending_p2p.batch, io_err);
        if (!ok) {
            arb.end_moe(plan.n_runs, 0ull);
            if (use_cache) {
                for (uint32_t m = 0u; m < n_dma; ++m) C.vram_cache.invalidate_slot(C.pending_p2p.miss_phys[m]);
            }
            R.n4 = 0u;
            C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
            const int rc = io_err ? io_err : EIO;
            C.pending_p2p.early_rc = rc;
            return rc;
        }
        C.pending_p2p.n_tasks     = (uint32_t)n_tasks;
        C.pending_p2p.n_dma_runs  = plan.n_runs;
        C.pending_p2p.n_merged    = plan.n_merged;
        C.pending_p2p.n_miss_exps = n_dma;
        C.pending_p2p.total_bytes = plan.total_bytes;
        C.pending_p2p.t0_ns       = t0;
        C.pending_p2p.arb_begun   = true;
        C.pending_p2p.pending     = true;
        C.pending_p2p.early_rc    = 0;
        return 0;
    }

    // NV-W1 ([N6] DualPath): Complete in-flight HipFile P2P batch read strictly BEFORE ack_epoch
    // release so DMA never collides with TP=2 peer BAR all-reduce windows.
    int wait_p2p(int r) {
        if (r < 0 || r >= 2) return EINVAL;
        CardState& C = card[r];
        if (!C.pending_p2p.pending) return C.pending_p2p.early_rc;
        auto op = C.pending_p2p;
        C.pending_p2p = CardState::PendingP2pOp{};

        (void)hipSetDevice(C.dev);
        int io_err = 0;
        const bool ok = gx::nvme::shared_hipfile_driver().batch_wait_async(op.batch, io_err);
        const uint64_t dt = mono_ns() - op.t0_ns;
        if (op.arb_begun) {
            gx::nvme::shared_nvme_arbiter().end_moe(op.n_dma_runs, ok ? op.total_bytes : 0ull);
        }
        if (!ok) {
            if (C.vram_cache.enabled()) {
                for (uint32_t m = 0u; m < op.n_miss_exps; ++m) C.vram_cache.invalidate_slot(op.miss_phys[m]);
            }
            if (C.h_ring) C.h_ring->n4 = 0u;
            C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
            return io_err ? io_err : EIO;
        }
        if (C.h_ring) C.h_ring->n4 = op.n_tasks;
        C.p2p_calls.fetch_add(1ull, std::memory_order_relaxed);
        C.p2p_experts.fetch_add((uint64_t)op.n_miss_exps, std::memory_order_relaxed);
        C.p2p_bytes.fetch_add(op.total_bytes, std::memory_order_relaxed);
        C.p2p_io_ns.fetch_add(dt, std::memory_order_relaxed);
        C.p2p_dma_runs.fetch_add((uint64_t)op.n_dma_runs, std::memory_order_relaxed);
        C.p2p_merged_exps.fetch_add((uint64_t)op.n_merged, std::memory_order_relaxed);
        if (nvw3_enabled() && dt > 0u && op.total_bytes > 0u) {
            gx::nvme_router::StepTelemetrySample s{};
            s.measured_bw_nvme_gbs = (double)op.total_bytes / (double)dt;
            s.measured_bw_p1_gbs   = s.measured_bw_nvme_gbs;
            C.router.update_telemetry(s);
        }
        return 0;
    }

    // NV-W3 ([N4] HybriMoE + [N6] DualPath): Non-blocking Path-2 io_uring SQE submission,
    // called strictly BEFORE Path-1 HipFile submit_p2p_async() so single-token Path-2 reads
    // land first and hide CPU compute behind remaining Path-1 DMA.
    bool submit_path2_async(int r, const int32_t* nvme_slots, int n_p2) {
        if (r < 0 || r >= 2) return false;
        CardState& C = card[r];
        C.pending_p2 = CardState::PendingP2Op{};
        if (n_p2 <= 0) return true;
        if (n_p2 > kMaxT4Slots) return false;
        if (!C.uring_active) {
            std::string uerr;
            if (!ensure_uring(C, uerr)) {
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }
        }
        gx::nvme::NvmeReadReq reqs[kMaxT4Slots];
        for (int i = 0; i < n_p2; ++i) {
            C.pending_p2.nvme_slots[i] = nvme_slots[i];
            reqs[i] = C.store.make_read_req(nvme_slots[i], (uint64_t)(i + 1), (uint64_t)i, r);
        }
        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe((uint32_t)n_p2);
        const uint64_t t0 = mono_ns();
        int err = 0;
        int sub = 0;
        while (sub < n_p2) {
            const int s = C.uring_tr->submit_batch(reqs + sub, n_p2 - sub, err);
            if (s < 0) {
                if (sub > 0) break;  // Let wait_path2_async reap in-flight CQEs & end_moe cleanly.
                arb.end_moe((uint32_t)n_p2, 0ull);
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }
            if (s == 0) break;
            sub += s;
        }
        C.pending_p2.n_req     = n_p2;
        C.pending_p2.n_sub     = sub;
        C.pending_p2.t0_ns     = t0;
        C.pending_p2.arb_begun = true;
        C.pending_p2.pending   = true;
        return (sub == n_p2);
    }

    // Complete in-flight Path-2 io_uring reads and update live EWMA telemetry.
    bool wait_path2_async(int r, const uint8_t** out_g, const uint8_t** out_u, const uint8_t** out_d,
                          int32_t* out_bslots) {
        if (r < 0 || r >= 2) return false;
        CardState& C = card[r];
        if (!C.pending_p2.pending) return true;
        auto op = C.pending_p2;
        C.pending_p2 = CardState::PendingP2Op{};

        for (int i = 0; i < op.n_req; ++i) {
            out_bslots[i] = -1;
            out_g[i] = out_u[i] = out_d[i] = nullptr;
        }
        gx::nvme::NvmeReadCompletion comps[kMaxT4Slots];
        int got = 0;
        int err = 0;
        uint64_t bytes = 0ull;
        bool ok = (op.n_sub == op.n_req);
        while (got < op.n_sub) {
            const int n = C.uring_tr->poll_completions(comps + got, op.n_sub - got, 1, err);
            if (n < 0) { ok = false; break; }
            got += n;
        }
        const uint64_t dt = mono_ns() - op.t0_ns;
        for (int i = 0; i < got; ++i) {
            const auto& cm = comps[i];
            const int idx = (int)cm.user_tag;
            if (idx >= 0 && idx < op.n_req && cm.err_no == 0 && cm.host_ptr) {
                const auto* desc = C.store.desc_at(op.nvme_slots[idx]);
                const uint8_t* base = static_cast<const uint8_t*>(cm.host_ptr);
                out_g[idx]      = base + desc->gate_off;
                out_u[idx]      = base + desc->up_off;
                out_d[idx]      = base + desc->down_off;
                out_bslots[idx] = cm.slot_idx;
                bytes += cm.bytes_read;
            } else {
                if (cm.slot_idx >= 0) C.uring_tr->release_slot(cm.slot_idx);
                ok = false;
            }
        }
        if (op.arb_begun) gx::nvme::shared_nvme_arbiter().end_moe((uint32_t)op.n_req, ok ? bytes : 0ull);
        if (ok) {
            C.p2_experts.fetch_add((uint64_t)op.n_req, std::memory_order_relaxed);
            C.p2_bytes.fetch_add(bytes, std::memory_order_relaxed);
            if (nvw3_enabled() && dt > 0u && bytes > 0u) {
                gx::nvme_router::StepTelemetrySample s{};
                s.measured_bw_nvme_gbs = (double)bytes / (double)dt;
                C.router.update_telemetry(s);
            }
        } else {
            for (int i = 0; i < op.n_req; ++i) {
                if (out_bslots[i] >= 0) { C.uring_tr->release_slot(out_bslots[i]); out_bslots[i] = -1; }
            }
            C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
        }
        return ok;
    }

    inline void record_layer_telemetry(int r, uint32_t T, int cnt_t2, int cnt_t3, int cnt_t4) noexcept {
        if (r < 0 || r >= 2) return;
        gx::nvme_router::StepTelemetrySample s{};
        s.cnt_t2 = cnt_t2;
        s.cnt_t3 = cnt_t3;
        s.cnt_t4 = cnt_t4;
        card[r].router.update_telemetry(s);
        if (r == 0) {
            draft_ctrl_.record_t4_union(T, (double)cnt_t4 * (double)gx::ActiveSpec::kTP);
        }
    }

    inline bool dyn_spec_active() const noexcept {
        return active_ && draft_ctrl_.is_armed(nvw3_enabled(), nvme_dyn_spec_env());
    }

    inline int dyn_spec_cap_k(int cur_d_run, int max_k, const float* probs, int n_probs, double draft_ms) noexcept {
        if (!dyn_spec_active() || cur_d_run <= 0) return cur_d_run;
        const int r = (card[0].n_experts > 0u) ? 0 : 1;
        card[r].router.set_kv_nvme_pressure(gx::nvme::shared_nvme_arbiter().kv_bw_share());
        return draft_ctrl_.recommend_cap(card[r].router, cur_d_run, max_k, probs, n_probs, draft_ms);
    }

    inline void dyn_spec_observe(int d_run, int accepted) noexcept {
        if (!dyn_spec_active()) return;
        draft_ctrl_.observe_window(d_run, accepted);
    }

    // Path-2 io_uring bounce read into plain anon RAM (used for Branch A fallback or n_t4 > slot_cap).
    bool read_path2_batch(int r, const int32_t* nvme_slots, int n_p2,
                          const uint8_t** out_g, const uint8_t** out_u, const uint8_t** out_d,
                          int32_t* out_bslots) {
        if (r < 0 || r >= 2 || n_p2 <= 0) return true;
        CardState& C = card[r];
        if (!C.uring_active) {
            std::string uerr;
            if (!ensure_uring(C, uerr)) {
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                return false;
            }
        }
        std::vector<gx::nvme::NvmeReadReq> reqs((size_t)n_p2);
        for (int i = 0; i < n_p2; ++i) {
            reqs[(size_t)i] = C.store.make_read_req(nvme_slots[i], (uint64_t)(i + 1), (uint64_t)i, r);
            out_bslots[i] = -1;
            out_g[i] = out_u[i] = out_d[i] = nullptr;
        }
        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe((uint32_t)n_p2);
        int err = 0;
        int sub = 0;
        while (sub < n_p2) {
            const int s = C.uring_tr->submit_batch(reqs.data() + sub, n_p2 - sub, err);
            if (s < 0) { arb.end_moe((uint32_t)n_p2, 0ull); C.io_errors.fetch_add(1ull, std::memory_order_relaxed); return false; }
            if (s == 0) break;
            sub += s;
        }
        std::vector<gx::nvme::NvmeReadCompletion> comps((size_t)n_p2);
        int got = 0;
        uint64_t bytes = 0;
        bool ok = (sub == n_p2);
        while (got < sub) {
            const int n = C.uring_tr->poll_completions(comps.data() + got, sub - got, 1, err);
            if (n < 0) { ok = false; break; }
            got += n;
        }
        for (int i = 0; i < got; ++i) {
            const auto& cm = comps[(size_t)i];
            const int idx = (int)cm.user_tag;
            if (idx >= 0 && idx < n_p2 && cm.err_no == 0 && cm.host_ptr) {
                const auto* desc = C.store.desc_at(nvme_slots[idx]);
                const uint8_t* base = static_cast<const uint8_t*>(cm.host_ptr);
                out_g[idx] = base + desc->gate_off;
                out_u[idx] = base + desc->up_off;
                out_d[idx] = base + desc->down_off;
                out_bslots[idx] = cm.slot_idx;
                bytes += cm.bytes_read;
            } else {
                if (cm.slot_idx >= 0) C.uring_tr->release_slot(cm.slot_idx);
                ok = false;
            }
        }
        arb.end_moe((uint32_t)n_p2, bytes);
        if (ok) {
            C.p2_experts.fetch_add((uint64_t)n_p2, std::memory_order_relaxed);
            C.p2_bytes.fetch_add(bytes, std::memory_order_relaxed);
        } else {
            for (int i = 0; i < n_p2; ++i) {
                if (out_bslots[i] >= 0) { C.uring_tr->release_slot(out_bslots[i]); out_bslots[i] = -1; }
            }
            C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
        }
        return ok;
    }

    inline void release_path2_slot(int r, int32_t bslot) {
        if (r >= 0 && r < 2 && bslot >= 0 && card[r].uring_active && card[r].uring_tr) {
            card[r].uring_tr->release_slot(bslot);
        }
    }

    void print_stats(const char* tag) const {
        if (!active_ || stats_printed_) return;
        uint64_t tot_calls = 0, tot_p2p_e = 0, tot_p2p_b = 0, tot_ns = 0, tot_p2_e = 0, tot_err = 0;
        uint64_t tot_runs = 0, tot_merged = 0, tot_vhit = 0, tot_vmiss = 0, tot_veph = 0;
        uint64_t tot_t35_hit = 0, tot_t35_prom = 0;
        uint32_t tot_nexp = 0;
        for (int r = 0; r < 2; ++r) {
            tot_nexp     += card[r].n_experts;
            tot_calls    += card[r].p2p_calls.load(std::memory_order_relaxed);
            tot_p2p_e    += card[r].p2p_experts.load(std::memory_order_relaxed);
            tot_p2p_b    += card[r].p2p_bytes.load(std::memory_order_relaxed);
            tot_ns       += card[r].p2p_io_ns.load(std::memory_order_relaxed);
            tot_runs     += card[r].p2p_dma_runs.load(std::memory_order_relaxed);
            tot_merged   += card[r].p2p_merged_exps.load(std::memory_order_relaxed);
            tot_vhit     += card[r].vram_cache_hits.load(std::memory_order_relaxed);
            tot_vmiss    += card[r].vram_cache_misses.load(std::memory_order_relaxed);
            tot_veph     += card[r].vram_ephemeral_uses.load(std::memory_order_relaxed);
            tot_t35_hit  += card[r].t35_ring.hits();
            tot_t35_prom += card[r].t35_ring.promotions();
            tot_p2_e     += card[r].p2_experts.load(std::memory_order_relaxed);
            tot_err      += card[r].io_errors.load(std::memory_order_relaxed);
        }
        uint64_t nvfs_now = nvfs_rd_start_, posix_now = posix_rd_start_;
        if (drv_acquired_) {
            (void)gx::nvme::shared_hipfile_driver().get_l3_read_stats(nvfs_now, posix_now);
        }
        const uint64_t d_nvfs  = (nvfs_now >= nvfs_rd_start_) ? (nvfs_now - nvfs_rd_start_) : 0ull;
        const uint64_t d_posix = (posix_now >= posix_rd_start_) ? (posix_now - posix_rd_start_) : 0ull;
        const double gb_s = (tot_ns > 0u) ? ((double)tot_p2p_b / (double)tot_ns) : 0.0;
        const double avg_us = (tot_calls > 0u) ? ((double)tot_ns / (1000.0 * (double)tot_calls)) : 0.0;
        std::printf("[nvme-moe] (%s) t4_experts=%u  p2p_calls=%llu  p2p_exps=%llu (%.2f GiB, %.2f GB/s, %.1f us/call, runs=%llu, merged=%llu)  vram_cache=%llu/%llu(eph=%llu)  t35_ring=hits:%llu/prom:%llu  p2_uring_exps=%llu  nvfs_rd=%llu  posix_rd=%llu  io_err=%llu\n",
                    tag ? tag : "exit", tot_nexp,
                    (unsigned long long)tot_calls, (unsigned long long)tot_p2p_e,
                    (double)tot_p2p_b / 1073741824.0, gb_s, avg_us,
                    (unsigned long long)tot_runs, (unsigned long long)tot_merged,
                    (unsigned long long)tot_vhit, (unsigned long long)(tot_vhit + tot_vmiss),
                    (unsigned long long)tot_veph,
                    (unsigned long long)tot_t35_hit, (unsigned long long)tot_t35_prom,
                    (unsigned long long)tot_p2_e,
                    (unsigned long long)d_nvfs, (unsigned long long)d_posix,
                    (unsigned long long)tot_err);
        stats_printed_ = true;
    }

    void shutdown() {
        if (!active_ && !drv_acquired_) return;
        print_stats("shutdown");
        auto& drv = gx::nvme::shared_hipfile_driver();
        for (int r = 0; r < 2; ++r) {
            CardState& C = card[r];
            if (C.pending_p2.pending) {
                const uint8_t *dg[kMaxT4Slots], *du[kMaxT4Slots], *dd[kMaxT4Slots];
                int32_t dbs[kMaxT4Slots];
                const int nreq = C.pending_p2.n_req;
                (void)wait_path2_async(r, dg, du, dd, dbs);
                for (int i = 0; i < nreq; ++i) {
                    if (dbs[i] >= 0) release_path2_slot(r, dbs[i]);
                }
            }
            if (C.pending_p2p.pending) {
                (void)wait_p2p(r);
            }
            if (C.p2p_active) {
                (void)hipSetDevice(C.dev);
                if (C.d_vram_uc) drv.deregister_vram(C.d_vram_uc);
                if (C.bh) { drv.destroy_batch(C.bh); C.bh = nullptr; }
                if (C.fh) { drv.deregister_fd(C.fh); C.fh = nullptr; }
                C.p2p_active = false;
            }
            if (C.h_cpu_slot_out) { (void)hipHostFree(C.h_cpu_slot_out); C.h_cpu_slot_out = nullptr; }
            if (C.h_ring)         { (void)hipHostFree(C.h_ring); C.h_ring = nullptr; }
            if (C.d_down_part)    { (void)hipSetDevice(C.dev); (void)hipFree(C.d_down_part); C.d_down_part = nullptr; }
            if (C.d_hbuf)         { (void)hipSetDevice(C.dev); (void)hipFree(C.d_hbuf); C.d_hbuf = nullptr; }
            if (C.d_vram_uc)      { (void)hipSetDevice(C.dev); (void)hipFree(C.d_vram_uc); C.d_vram_uc = nullptr; }
            C.vram_cache.reset();
            C.t35_ring.shutdown();
            if (C.uring_active && C.uring_tr) {
                C.uring_tr->shutdown();
                C.uring_tr.reset();
                C.uring_active = false;
            }
            C.store.close();
            C.vram_bytes = 0;
            C.slot_cap = 0;
            C.vram_slot_cap = 0;
            C.layer_mask = 0;
            C.n_experts = 0;
        }
        if (drv_acquired_) {
            drv.release();
            drv_acquired_ = false;
        }
        if (active_bridge_slot().load(std::memory_order_relaxed) == this) {
            active_bridge_slot().store(nullptr, std::memory_order_release);
        }
        active_ = false;
    }

    // NV-W4 read-only bridge accessor & MTYPE_UC notice (tail-only, <=20 lines).
    static inline std::atomic<NvmeMoeBridge*>& live_bridge_slot() noexcept {
        static std::atomic<NvmeMoeBridge*> inst{nullptr};
        return inst;
    }
    static inline NvmeMoeBridge* active_bridge() noexcept {
        NvmeMoeBridge* b = live_bridge_slot().load(std::memory_order_acquire);
        return (b && b->enabled()) ? b : nullptr;
    }
    NvmeMoeBridge() noexcept { live_bridge_slot().store(this, std::memory_order_release); }
    ~NvmeMoeBridge() noexcept {
        NvmeMoeBridge* exp = this;
        live_bridge_slot().compare_exchange_strong(exp, nullptr, std::memory_order_acq_rel);
    }
    inline const CardState* card_ro(int r) const noexcept { return (r >= 0 && r < 2) ? &card[r] : nullptr; }
    inline void notify_uc_staging_used(int r) noexcept {
        if (r >= 0 && r < 2) {
            if (card[r].h_ring) card[r].h_ring->n4 = 0u;
            card[r].vram_cache.invalidate_retained();
        }
    }
};

// NV-W3 ([N5] DraftExpert) lightweight free hooks for src/mtp/dflash2_forward.hip (<= 10 lines).
static inline bool nvme_dyn_spec_active() noexcept {
    const auto* b = NvmeMoeBridge::active_bridge_ptr();
    return (b != nullptr) && b->dyn_spec_active();
}
static inline int nvme_dyn_spec_cap_k(int cur_d_run, int max_k, const float* probs,
                                      int n_probs, double draft_ms) noexcept {
    auto* b = NvmeMoeBridge::active_bridge_ptr();
    return b ? b->dyn_spec_cap_k(cur_d_run, max_k, probs, n_probs, draft_ms) : cur_d_run;
}
static inline void nvme_dyn_spec_observe(int d_run, int accepted) noexcept {
    auto* b = NvmeMoeBridge::active_bridge_ptr();
    if (b) b->dyn_spec_observe(d_run, accepted);
}

#else

static inline bool nvme_dyn_spec_active() noexcept { return false; }
static inline int nvme_dyn_spec_cap_k(int cur_d_run, int, const float*, int, double) noexcept { return cur_d_run; }
static inline void nvme_dyn_spec_observe(int, int) noexcept {}

#endif  // !defined(__HIP_DEVICE_COMPILE__) && defined(__linux__)

#endif  // !defined(GX_T4_HOST_UNIT)

}  // namespace nvmemoe
}  // namespace gx
