// src/kernels/moe_v03_lookahead_ar.hip — Wave-A Slot A5 (T6):
//   1. L+2..L+3 Speculative Cold-MoE Router Lookahead (CCAMoE arXiv:2611.28550 / SP-MoE arXiv:2510.10302)
//      across all 3 cold tiers:
//        - Tier-2 generic static GPU sidecars (--cuda-moe & v0.2.1 --hip-moe via CuMoeBridge):
//          speculative lookahead hinting + decoupled sidecar submit/poll off the 8 AVX-512 workers.
//        - Tier-3 (--cpu-moe-mmap AVX-512 & AVX2): STRICTLY mmap_lock-free! Zero madvise() calls
//          from the 8 worker cores; batched page-aligned madvise(MADV_WILLNEED) on a single
//          dedicated low-priority readahead helper thread gated by a per-expert page-warm bitset
//          (0 syscalls for warm experts, bounded <=16 KB user-space software prefetch on warm pages,
//          0 B GPU-pinned cold-expert RAM, STRAY_NON_AVX512_SYMS == 0).
//        - Tier-4 (--nvme-moe T4Ring MTYPE_UC): speculative HipFile P2P prefetch into existing
//          hipDeviceMallocUncached (GUARDRAILS §1.17) d_vram_uc slots with active-layer pin lock
//          and stale-prediction invalidation.
//   2. Early FP32 P2P All-Reduce (arXiv:2612.28329):
//      Wrapped in `if constexpr (Spec::kTP > 1)`: immediately exchanges Tier-1 XTX VRAM MoE
//      partials over the existing coherent pinned-host ring (GUARDRAILS §1.4 & §1.6: relaxed spin
//      + s_sleep(1) + single post-wait acquire, zero peer-BAR reads / zero p2pUncached writes)
//      while Tier-2/3/4 cold experts execute, then folds cold partials in exact sh_ord
//      (rank_plus1) FP32 Stage-B order -> 0-ULP bitwise equality with synchronous baseline!
//
// Default-OFF behind GX_V03_MOE_LOOK=1 (0/unset = 100% untouched v0.2.1 path).
// Zero changes to sizeof(gx::tp2::Args), zero changes to ostinato_ep2.hpp, <= 4 Card-0 HW streams.

// ============================================================================================
// SECTION 1: CORE TYPES, ENV FLAGS, PURE-CPU REFERENCE MATH & HOST LOOKAHEAD RUNTIME
// ============================================================================================
#ifndef GX_V03_MOE_LOOKAHEAD_CORE_INCLUDED
#define GX_V03_MOE_LOOKAHEAD_CORE_INCLUDED

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if !defined(GX_V03_HOST_ONLY_TEST)
#include "common/model_spec.hpp"
#include "kernels/kacq_s50.cuh"
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
#include <immintrin.h>
#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <sys/resource.h>
#include <unistd.h>
#endif
#endif

namespace gx {
namespace v03_moe {

#if defined(GX_V03_HOST_ONLY_TEST)
static constexpr int      kV03Layers      = 48;
static constexpr int      kV03Embd        = 2560;
static constexpr int      kV03MoeIn       = kV03Embd;
static constexpr int      kV03Ffn         = 640;
static constexpr int      kV03TopK        = 10;
static constexpr int      kV03LocExp      = 256;
static constexpr int      kV03NExperts    = 512;
static constexpr int      kV03TP          = 2;
static constexpr int      kV03MaxT        = 8;
static constexpr int      kV03MaxCold     = kV03MaxT * kV03TopK;
static constexpr int      kV03MaxT4Slots  = 32;
#else
static constexpr int      kV03Layers      = gx::ActiveSpec::kMoeLayers;
static constexpr int      kV03Embd        = gx::ActiveSpec::kEmbd;
static constexpr int      kV03MoeIn       = (gx::ActiveSpec::kMoeInputDim > 0) ? gx::ActiveSpec::kMoeInputDim : gx::ActiveSpec::kEmbd;
static constexpr int      kV03Ffn         = gx::ActiveSpec::kFfn;
static constexpr int      kV03TopK        = gx::ActiveSpec::kTopK;
static constexpr int      kV03LocExp      = gx::ActiveSpec::kLocExp;
static constexpr int      kV03NExperts    = gx::ActiveSpec::kNExperts;
static constexpr int      kV03TP          = gx::ActiveSpec::kTP;
static constexpr int      kV03MaxT        = gx::ActiveSpec::kMaxVerifyT;
static constexpr int      kV03MaxCold     = kV03MaxT * kV03TopK;
static constexpr int      kV03MaxT4Slots  = 32;
#endif

static constexpr uint32_t kV03LookSlots   = 8u;    // power-of-2 isolated lookahead ring slots
static constexpr uint32_t kV03ArMetaSlots = 128u;  // covers kArSlotsB (16) and kArRing (97)

// Bitmask flags for GX_V03_MOE_LOOK:
//   bit0 (0x01): Early FP32 P2P Tier-1 All-Reduce (arXiv:2612.28329, TP>1 only; DEFAULT ON)
//   bit1 (0x02): Tier-2 decoupled async sidecar submit/wait + parallel chunk fold (--cuda-moe/--hip-moe)
//   bit2 (0x04): Tier-3 mmap_lock-free guarded cold-page readahead (mincore + worker-idle + budget cap)
//   bit3 (0x08): Tier-4 MTYPE_UC NVMe lookahead prefetch cache (--nvme-moe)
// Shorthands:
//   unset               -> 0x01 (Early FP32 P2P AR ONLY — proven +2.6%..+4.2% 0-ULP win, 0 aux threads)
//   GX_V03_MOE_LOOK=0   -> 0x00 (OFF — 100% untouched v0.2.1 clean opt-out)
//   GX_V03_MOE_LOOK=1   -> 0x0F (all 4 tiers enabled, incl. guarded T2/T3/T4 lookahead)
//   GX_V03_MOE_LOOK=16  -> 0x01 (Early FP32 P2P AR ONLY, same as unset)
//   GX_V03_MOE_LOOK=2..15 -> literal bitmask (e.g. 2=T2-only, 3=EarlyAR+T2, 4=T3-only, 8=T4-only, 9=EarlyAR+T4)
//   GX_V03_MOE_LOOK_MASK=<val> -> optional explicit bitmask override (1 = literal bit0).
static constexpr uint32_t kV03BitEarlyAR = 1u << 0;
static constexpr uint32_t kV03BitT2Async = 1u << 1;
static constexpr uint32_t kV03BitT3RA    = 1u << 2;
static constexpr uint32_t kV03BitT4Cache = 1u << 3;
static constexpr uint32_t kV03BitAllSafe = kV03BitEarlyAR | kV03BitT2Async | kV03BitT3RA | kV03BitT4Cache;

static inline uint32_t decode_moe_look_mask(const char* look_env, const char* mask_env,
                                            const char* early_ar_env) noexcept {
    uint32_t m = 0u;
    if (look_env && *look_env) {
        if (look_env[0] == '0' && look_env[1] == '\0') return 0u;
        if (mask_env && *mask_env) {
            m = (uint32_t)std::strtoul(mask_env, nullptr, 0) & kV03BitAllSafe;
        } else {
            const unsigned long v = std::strtoul(look_env, nullptr, 0);
            if (v == 0ul) return 0u;
            if (v == 1ul) m = kV03BitAllSafe;
            else if (v == 16ul) m = kV03BitEarlyAR;
            else m = (uint32_t)(v & (unsigned long)kV03BitAllSafe);
        }
    } else if (mask_env && *mask_env) {
        m = (uint32_t)std::strtoul(mask_env, nullptr, 0) & kV03BitAllSafe;
    } else {
        // Default shipping mode (v0.3.0): Early FP32 P2P All-Reduce ON (0 aux threads, 0 syscalls).
        m = kV03BitEarlyAR;
    }
    if (early_ar_env && early_ar_env[0] == '0') m &= ~kV03BitEarlyAR;
    return m;
}

static inline uint32_t moe_look_mask() noexcept {
    static const uint32_t m = []() {
        const char* ear = std::getenv("GX_V03_MOE_EARLY_AR");
        if (!ear || !*ear) ear = std::getenv("GX_V03_EARLY_AR");
        return decode_moe_look_mask(
            std::getenv("GX_V03_MOE_LOOK"),
            std::getenv("GX_V03_MOE_LOOK_MASK"),
            ear);
    }();
    return m;
}

static inline bool moe_look_enabled() noexcept          { return moe_look_mask() != 0u; }
static inline bool moe_look_early_ar_enabled() noexcept { return (moe_look_mask() & kV03BitEarlyAR) != 0u; }
static inline bool moe_look_t2_enabled() noexcept       { return (moe_look_mask() & kV03BitT2Async) != 0u; }
static inline bool moe_look_t3_enabled() noexcept       { return (moe_look_mask() & kV03BitT3RA)    != 0u; }
static inline bool moe_look_t4_enabled() noexcept       { return (moe_look_mask() & kV03BitT4Cache) != 0u; }

// v0.3.0-polish Item 1: GX_V03_EARLY_AR_T4 controls Early FP32 P2P All-Reduce on --nvme-moe runs.
//   "1" / "on"              -> kForceOn       (keep Early AR on Tier-4 layers; reproduces 39f57bd)
//   "layer"                 -> kBypassLayer   (bypass strictly on layers in cross-rank union any_t4_mask)
//   "0" / "off" / "session" -> kBypassSession (bypass on all layers whenever any_t4_mask != 0)
//   unset / "" / "auto"     -> kDefaultEarlyArT4Mode (A/B/C winner between session & layer)
enum class EarlyArT4Mode : uint8_t {
    kForceOn       = 0,
    kBypassLayer   = 1,
    kBypassSession = 2,
};

static constexpr EarlyArT4Mode kDefaultEarlyArT4Mode = EarlyArT4Mode::kBypassLayer;

static inline EarlyArT4Mode decode_early_ar_t4_mode(const char* env) noexcept {
    if (!env || !*env || std::strcmp(env, "auto") == 0) return kDefaultEarlyArT4Mode;
    if (std::strcmp(env, "1") == 0 || std::strcmp(env, "on") == 0) return EarlyArT4Mode::kForceOn;
    if (std::strcmp(env, "layer") == 0) return EarlyArT4Mode::kBypassLayer;
    if (std::strcmp(env, "0") == 0 || std::strcmp(env, "off") == 0 ||
        std::strcmp(env, "session") == 0) {
        return EarlyArT4Mode::kBypassSession;
    }
    return kDefaultEarlyArT4Mode;
}

static inline EarlyArT4Mode early_ar_t4_mode() noexcept {
    static const EarlyArT4Mode m = decode_early_ar_t4_mode(std::getenv("GX_V03_EARLY_AR_T4"));
    return m;
}

static inline const char* early_ar_t4_mode_name(EarlyArT4Mode m) noexcept {
    switch (m) {
        case EarlyArT4Mode::kForceOn:       return "on";
        case EarlyArT4Mode::kBypassLayer:   return "layer";
        case EarlyArT4Mode::kBypassSession: return "session";
    }
    return "session";
}

// Pure-CPU symmetric cross-rank Tier-4 Early-AR gate.
// Always uses the commutative cross-rank union (self_t4_mask | peer_t4_mask) so Rank 0 and Rank 1
// make 100% identical Early-AR routing decisions on every layer L (zero P2P AR mismatch/deadlock).
// When both masks are 0 (all non-NVMe workloads), always returns true (0% behavioral change).
static inline bool early_ar_allowed_for_t4(uint64_t self_t4_mask, uint64_t peer_t4_mask,
                                           int L_idx, EarlyArT4Mode mode) noexcept {
    const uint64_t any_t4_mask = self_t4_mask | peer_t4_mask;
    if (any_t4_mask == 0ull) return true;
    if (mode == EarlyArT4Mode::kForceOn) return true;
    if (mode == EarlyArT4Mode::kBypassSession) return false;
    if (L_idx >= 0 && L_idx < 64 && (((any_t4_mask >> L_idx) & 1ull) != 0ull)) return false;
    return true;
}

// Force Tier-3 lookahead router even before major page faults are observed (testing/128K opt-in).
static inline bool moe_look_force_t3_router() noexcept {
    static const bool on = []() {
        const char* f = std::getenv("GX_V03_MOE_LOOK_FORCE_T3");
        if (f && f[0] == '1') return true;
        // Explicit T3-only isolation mode (GX_V03_MOE_LOOK=4) arms lookahead router for testing.
        return moe_look_mask() == kV03BitT3RA;
    }();
    return on;
}

// Strict per-window cold-expert readahead budget cap (default 4 experts/window -> <= ~12 MiB/win).
static inline uint32_t moe_look_t3_budget() noexcept {
    static const uint32_t b = []() -> uint32_t {
        const char* e = std::getenv("GX_V03_T3_RA_BUDGET");
        if (!e || !*e) return 4u;
        const int v = std::atoi(e);
        return (v <= 0) ? 0u : (uint32_t)v;
    }();
    return b;
}

// Lookahead horizon: 2 = L+2 only, 3 = L+2 and L+3 (default 3).
static inline int moe_look_horizon() noexcept {
    static const int h = []() {
        const char* e = std::getenv("GX_V03_MOE_LOOK_HORIZON");
        if (!e || !*e) return 3;
        int v = std::atoi(e);
        if (v < 2) v = 2;
        if (v > 3) v = 3;
        return v;
    }();
    return h;
}

// Isolated lookahead ring entry written by GPU k_v03_moe_lookahead_router into CpuMoeRing tail.
// Never aliases or overwrites active layer L's cold_host_slot[] / cold_mask[] / cold_out[].
struct alignas(64) V03LookEntry {
    uint32_t epoch;
    uint32_t src_layer;
    uint32_t dst_layer;
    uint32_t T;
    uint32_t ncold;
    uint32_t pad0;
    int32_t  cold_hs[kV03MaxCold];
    uint16_t cold_li[kV03MaxCold];
    uint32_t cold_mask[kV03MaxCold];
};

// Isolated tail member appended at the end of gx::cpumoe::CpuMoeRing.
// Keeps all v0.2.1 fields at identical byte offsets and leaves sizeof(gx::tp2::Args) unchanged.
struct alignas(64) V03LookTail {
    alignas(64) uint32_t look_pub_epoch;         // GPU atomic release -> Host atomic acquire
    alignas(64) uint32_t t4_done_ep;             // GPU atomic release after T4 compute -> Peer acquire
    alignas(64) uint32_t look_gpu_seq;           // GPU monotonic ring-slot sequence
    uint32_t             cur_my_ep;              // Active layer local pending_ep (0 if no local cold)
    uint32_t             cur_my_t4;              // 1 if active layer runs local Tier-4 GPU compute
    uint32_t             cur_peer_ep;            // Active layer peer pending_ep (received via Early AR)
    uint32_t             cur_peer_t4;            // 1 if active layer runs peer Tier-4 GPU compute
    uint32_t             look_router_active;     // 1 iff a cold tier actively consumes GPU lookahead hints
    uint64_t             look_layer_mask;        // Bitmask of future layers L_fut eligible for lookahead
    void*                peer_ring;              // Peer card's coherent CpuMoeRing* (nullptr on TP=1)
    alignas(64) uint64_t ar_meta[kV03ArMetaSlots];  // Packed ((uint64_t)has_t4 << 32) | ep per AR slot
    V03LookEntry         ring[kV03LookSlots];
};

// ============================================================================================
// HOST-ONLY RUNTIME & PURE-CPU REFERENCE MATH (GUARDRAILS §3.9: x86_64 host only)
// ============================================================================================
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)

// Exact 0-ULP FP32 Stage-B sh_ord (rank_plus1) cold-partial reduction for one token.
// Accumulates weighted expert down projections in strictly ascending router slot order
// (rank_plus1 in 1..top_k), identical to Tier-2 sh_ord, Tier-3 cold_by_slot, and Tier-4 by_slot.
static inline void v03_fold_sh_ord_stage_b(const float* const* expert_down_by_u,
                                           const float* weight_by_u,
                                           const uint8_t* rank_plus1_by_u,
                                           int n_u, int embd, int top_k,
                                           float* __restrict__ out_t,
                                           bool use_fma = true) noexcept {
    int16_t by_rank[32];
    const int tk = (top_k < 32) ? top_k : 32;
    for (int rk = 0; rk < tk; ++rk) by_rank[rk] = (int16_t)-1;
    for (int u = 0; u < n_u; ++u) {
        const int rp1 = (int)rank_plus1_by_u[u];
        if (rp1 >= 1 && rp1 <= tk && by_rank[rp1 - 1] < 0) {
            by_rank[rp1 - 1] = (int16_t)u;
        }
    }
    for (int i = 0; i < embd; ++i) out_t[i] = 0.0f;
    for (int rk = 0; rk < tk; ++rk) {
        const int u = (int)by_rank[rk];
        if (u < 0 || !expert_down_by_u[u]) continue;
        const float w = weight_by_u[u];
        const float* src = expert_down_by_u[u];
        if (use_fma) {
            for (int i = 0; i < embd; ++i) out_t[i] = std::fmaf(w, src[i], out_t[i]);
        } else {
            for (int i = 0; i < embd; ++i) out_t[i] += w * src[i];
        }
    }
}

// Exact 0-ULP FP32 Early-AR final combine for one channel:
//   TP=2: fl(fl(t1_self + cold_self) + fl(t1_peer + cold_peer))
//   TP=1: fl(t1_self + cold_self)
// Bit-identical to synchronous baseline on both Rank 0 and Rank 1 by IEEE-754 commutativity!
static inline float v03_early_ar_combine_channel(float t1_self, bool has_cold_self, float cold_self,
                                                 float t1_peer, bool has_cold_peer, float cold_peer,
                                                 bool is_tp2) noexcept {
    const float r_self = has_cold_self ? (t1_self + cold_self) : t1_self;
    if (!is_tp2) return r_self;
    const float r_peer = has_cold_peer ? (t1_peer + cold_peer) : t1_peer;
    return r_self + r_peer;
}

// --------------------------------------------------------------------------------------------
// Tier-3 mmap_lock-Free Single-Thread Readahead Helper + Per-Expert Page-Warm Bitset
// --------------------------------------------------------------------------------------------
// MANDATORY RULE: Worker threads NEVER invoke madvise(). They only query/set the atomic
// per-expert page-warm bitset, optionally issue tiny bounded user-space __builtin_prefetch()
// on already-warm resident pages (<= 16 KB cap), and enqueue cold experts into a bounded queue
// drained exclusively by ONE dedicated low-priority helper thread.
class MmapReadaheadHelper {
public:
    static constexpr int      kMaxWarmLayers = 64;
    static constexpr int      kMaxWarmExp    = 512;
    static constexpr int      kWarmWords     = kMaxWarmExp / 64;  // 8 uint64s / layer
    static constexpr uint32_t kQueueCap      = 512u;              // power-of-2 ring

    using AdviseFn    = void (*)(const void* addr, size_t len, void* user_ctx);
    using ResidencyFn = bool (*)(const void* addr, void* user_ctx);
    using BusyCheckFn = bool (*)(void* user_ctx);

    struct Item {
        uint8_t        rank = 0;
        uint8_t        layer = 0;
        uint16_t       hs = 0;
        const uint8_t* ptr_g = nullptr;
        int64_t        bytes_g = 0;
        const uint8_t* ptr_u = nullptr;
        int64_t        bytes_u = 0;
        const uint8_t* ptr_d = nullptr;
        int64_t        bytes_d = 0;
    };

    MmapReadaheadHelper() { reset_warm_bitset(); }
    ~MmapReadaheadHelper() { shutdown(); }

    MmapReadaheadHelper(const MmapReadaheadHelper&) = delete;
    MmapReadaheadHelper& operator=(const MmapReadaheadHelper&) = delete;

    static void default_madvise_cb(const void* addr, size_t len, void* /*ctx*/) {
#if defined(__linux__)
        if (addr && len > 0u) {
            (void)::madvise(const_cast<void*>(addr), len, MADV_WILLNEED);
        }
#else
        (void)addr; (void)len;
#endif
    }

    // Runs ONLY on the single dedicated helper thread (NEVER on AVX-512 worker threads!).
    // Samples 1 representative 4 KiB page via mincore(): returns true if already RAM-resident.
    static bool default_residency_cb(const void* addr, void* /*ctx*/) {
#if defined(__linux__)
        if (!addr) return true;
        const uintptr_t pg = reinterpret_cast<uintptr_t>(addr) & ~static_cast<uintptr_t>(4095u);
        unsigned char vec = 0u;
        if (::mincore(reinterpret_cast<void*>(pg), 4096u, &vec) == 0) {
            return (vec & 1u) != 0u;
        }
#else
        (void)addr;
#endif
        return false;
    }

    void set_advise_callback(AdviseFn fn, void* ctx) noexcept {
        advise_fn_  = fn ? fn : &default_madvise_cb;
        advise_ctx_ = fn ? ctx : nullptr;
    }

    void set_residency_callback(ResidencyFn fn, void* ctx) noexcept {
        residency_fn_  = fn ? fn : &default_residency_cb;
        residency_ctx_ = fn ? ctx : nullptr;
    }

    void set_busy_check_callback(BusyCheckFn fn, void* ctx) noexcept {
        busy_fn_  = fn;
        busy_ctx_ = ctx;
    }

    // Set strict per-window cold-expert budget (0 = unlimited, default 4 in production).
    void set_window_budget(uint32_t max_exps) noexcept {
        window_budget_.store(max_exps, std::memory_order_release);
    }

    void reset_window_budget() noexcept {
        window_used_.store(0u, std::memory_order_release);
    }

    void set_poll_active(bool on) noexcept {
        poll_active_.store(on, std::memory_order_release);
        if (on) wake();
    }

    void reset_warm_bitset() noexcept {
        for (int r = 0; r < 2; ++r) {
            for (int L = 0; L < kMaxWarmLayers; ++L) {
                for (int w = 0; w < kWarmWords; ++w) {
                    warm_bits_[r][L][w].store(0ull, std::memory_order_relaxed);
                    queued_bits_[r][L][w].store(0ull, std::memory_order_relaxed);
                }
            }
        }
    }

    inline bool is_warm(int r, int L, int hs) const noexcept {
        if (r < 0 || r >= 2 || L < 0 || L >= kMaxWarmLayers || hs < 0 || hs >= kMaxWarmExp) return true;
        const uint64_t bit = 1ull << (hs & 63);
        return (warm_bits_[r][L][hs >> 6].load(std::memory_order_relaxed) & bit) != 0ull;
    }

    // Called from worker threads after faulting/computing an expert so future hints skip syscalls.
    inline void mark_warm(int r, int L, int hs) noexcept {
        if (r < 0 || r >= 2 || L < 0 || L >= kMaxWarmLayers || hs < 0 || hs >= kMaxWarmExp) return;
        const uint64_t bit = 1ull << (hs & 63);
        auto& word = warm_bits_[r][L][hs >> 6];
        if ((word.load(std::memory_order_relaxed) & bit) == 0ull) {
            word.fetch_or(bit, std::memory_order_relaxed);
        }
    }

    // Bounded user-space software prefetch for already-warm resident pages (<= 4 KB total per hint,
    // strictly <= 16 KB GUARDRAILS §1.5 cap; ZERO syscalls, ZERO page faults on cold pages!).
    static inline void sw_prefetch_warm_expert(const uint8_t* g, int64_t gb,
                                               const uint8_t* u, int64_t ub,
                                               const uint8_t* d, int64_t db) noexcept {
        constexpr int64_t kMaxTouchPerMat = 1024;  // 16 cache lines (1 KB) x 3 mats = 3 KB <= 16 KB
        auto touch = [](const uint8_t* p, int64_t nb) noexcept {
            if (!p || nb <= 0) return;
            const int64_t lim = (nb < kMaxTouchPerMat) ? nb : kMaxTouchPerMat;
            for (int64_t off = 0; off < lim; off += 64) {
                __builtin_prefetch(p + off, 0, 1);
            }
        };
        touch(g, gb);
        touch(u, ub);
        touch(d, db);
    }

    // Non-blocking hint enqueue (NEVER calls madvise!). Returns true iff newly queued.
    bool enqueue_hint(int r, int L, int hs,
                      const uint8_t* g, int64_t gb,
                      const uint8_t* u, int64_t ub,
                      const uint8_t* d, int64_t db,
                      bool sw_prefetch_if_warm = true) noexcept {
        if (r < 0 || r >= 2 || L < 0 || L >= kMaxWarmLayers || hs < 0 || hs >= kMaxWarmExp) return false;
        const uint64_t bit = 1ull << (hs & 63);
        const int w = hs >> 6;
        if ((warm_bits_[r][L][w].load(std::memory_order_relaxed) & bit) != 0ull) {
            dedup_warm_skips_.fetch_add(1ull, std::memory_order_relaxed);
            if (sw_prefetch_if_warm) sw_prefetch_warm_expert(g, gb, u, ub, d, db);
            return false;
        }
        const uint64_t prev_q = queued_bits_[r][L][w].fetch_or(bit, std::memory_order_acq_rel);
        if ((prev_q & bit) != 0ull) {
            dedup_queued_skips_.fetch_add(1ull, std::memory_order_relaxed);
            return false;
        }
        Item it{};
        it.rank    = (uint8_t)r;
        it.layer   = (uint8_t)L;
        it.hs      = (uint16_t)hs;
        it.ptr_g   = g; it.bytes_g = gb;
        it.ptr_u   = u; it.bytes_u = ub;
        it.ptr_d   = d; it.bytes_d = db;

        bool pushed = false;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            if (q_count_ < kQueueCap) {
                q_buf_[q_tail_ & (kQueueCap - 1u)] = it;
                ++q_tail_;
                ++q_count_;
                pushed = true;
            }
        }
        if (!pushed) {
            queued_bits_[r][L][w].fetch_and(~bit, std::memory_order_relaxed);
            dropped_full_.fetch_add(1ull, std::memory_order_relaxed);
            return false;
        }
        enqueued_total_.fetch_add(1ull, std::memory_order_relaxed);
        if (sleeping_.load(std::memory_order_acquire)) {
            q_cv_.notify_one();
        }
        return true;
    }

    // Optional external poll hook called by the single helper thread on each iteration
    // (lets LookaheadRuntime share this single thread without spawning extra threads!).
    using PollHookFn = bool (*)(void* ctx);
    void set_poll_hook(PollHookFn fn, void* ctx) noexcept {
        poll_fn_  = fn;
        poll_ctx_ = ctx;
    }

    void wake() noexcept {
        if (sleeping_.load(std::memory_order_acquire)) {
            q_cv_.notify_one();
        }
    }

    void start(int pin_cpu = -1) {
        if (running_.exchange(true, std::memory_order_acq_rel)) return;
        stop_.store(false, std::memory_order_release);
        pin_cpu_ = pin_cpu;
        helper_thread_ = std::thread([this]() { helper_loop(); });
    }

    void shutdown() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        {
            std::lock_guard<std::mutex> lk(q_mu_);
            stop_.store(true, std::memory_order_release);
        }
        q_cv_.notify_all();
        if (helper_thread_.joinable()) helper_thread_.join();
        std::lock_guard<std::mutex> lk(q_mu_);
        q_head_ = q_tail_ = q_count_ = 0u;
    }

    // Wait until all currently enqueued items have been processed (for deterministic unit tests).
    void drain_wait(uint32_t timeout_ms = 2000u) {
        const auto t0 = std::chrono::steady_clock::now();
        while (running_.load(std::memory_order_acquire)) {
            bool empty = false;
            {
                std::lock_guard<std::mutex> lk(q_mu_);
                empty = (q_count_ == 0u) && !busy_.load(std::memory_order_acquire);
            }
            if (empty) break;
            if (std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::steady_clock::now() - t0).count() > (long long)timeout_ms) {
                break;
            }
            std::this_thread::sleep_for(std::chrono::microseconds(50));
        }
    }

    bool is_running() const noexcept { return running_.load(std::memory_order_acquire); }
    uint64_t enqueued_total()         const noexcept { return enqueued_total_.load(std::memory_order_relaxed); }
    uint64_t experts_advised()        const noexcept { return experts_advised_.load(std::memory_order_relaxed); }
    uint64_t syscalls_issued()        const noexcept { return syscalls_issued_.load(std::memory_order_relaxed); }
    uint64_t bytes_advised()          const noexcept { return bytes_advised_.load(std::memory_order_relaxed); }
    uint64_t dedup_warm_skips()       const noexcept { return dedup_warm_skips_.load(std::memory_order_relaxed); }
    uint64_t dedup_queued_skips()     const noexcept { return dedup_queued_skips_.load(std::memory_order_relaxed); }
    uint64_t mincore_resident_skips() const noexcept { return mincore_resident_skips_.load(std::memory_order_relaxed); }
    uint64_t budget_skips()           const noexcept { return budget_skips_.load(std::memory_order_relaxed); }

private:
    struct Span {
        uintptr_t lo;
        uintptr_t hi;
    };

    void process_item(const Item& it) noexcept {
        const uint64_t bit = 1ull << (it.hs & 63);
        const int w = it.hs >> 6;
        if ((warm_bits_[it.rank][it.layer][w].load(std::memory_order_acquire) & bit) != 0ull) {
            dedup_warm_skips_.fetch_add(1ull, std::memory_order_relaxed);
            return;
        }
        // Check page residency via mincore() on helper thread BEFORE madvise():
        // If G/U/D representative pages are already in Linux page cache, mark warm and issue 0 syscalls!
        ResidencyFn rfn = residency_fn_;
        void* rctx = residency_ctx_;
        if (rfn) {
            const bool g_res = (!it.ptr_g || it.bytes_g <= 0) || rfn(it.ptr_g, rctx);
            const bool u_res = (!it.ptr_u || it.bytes_u <= 0) || rfn(it.ptr_u, rctx);
            const bool d_res = (!it.ptr_d || it.bytes_d <= 0) || rfn(it.ptr_d, rctx);
            if (g_res && u_res && d_res) {
                warm_bits_[it.rank][it.layer][w].fetch_or(bit, std::memory_order_acq_rel);
                mincore_resident_skips_.fetch_add(1ull, std::memory_order_relaxed);
                return;
            }
        }
        // Enforce strict per-window cold-expert readahead budget so mispredictions cannot thrash NVMe.
        const uint32_t bud = window_budget_.load(std::memory_order_acquire);
        if (bud > 0u) {
            uint32_t used = window_used_.load(std::memory_order_relaxed);
            while (true) {
                if (used >= bud) {
                    queued_bits_[it.rank][it.layer][w].fetch_and(~bit, std::memory_order_acq_rel);
                    budget_skips_.fetch_add(1ull, std::memory_order_relaxed);
                    return;
                }
                if (window_used_.compare_exchange_weak(used, used + 1u, std::memory_order_acq_rel)) break;
            }
        }
        const uint64_t prev = warm_bits_[it.rank][it.layer][w].fetch_or(bit, std::memory_order_acq_rel);
        if ((prev & bit) != 0ull) {
            dedup_warm_skips_.fetch_add(1ull, std::memory_order_relaxed);
            return;
        }
        Span spans[3];
        int nsp = 0;
        auto add_span = [&](const uint8_t* p, int64_t nb) {
            if (!p || nb <= 0) return;
            const uintptr_t a = reinterpret_cast<uintptr_t>(p);
            const uintptr_t lo = a & ~static_cast<uintptr_t>(4095u);
            const uintptr_t hi = (a + static_cast<uintptr_t>(nb) + 4095u) & ~static_cast<uintptr_t>(4095u);
            if (hi > lo) spans[nsp++] = Span{lo, hi};
        };
        add_span(it.ptr_g, it.bytes_g);
        add_span(it.ptr_u, it.bytes_u);
        add_span(it.ptr_d, it.bytes_d);
        if (nsp == 0) return;

        // Sort and coalesce adjacent/overlapping 4 KiB page spans -> minimizes madvise syscalls.
        for (int i = 1; i < nsp; ++i) {
            Span key = spans[i];
            int j = i - 1;
            while (j >= 0 && spans[j].lo > key.lo) { spans[j + 1] = spans[j]; --j; }
            spans[j + 1] = key;
        }
        Span merged[3];
        int nm = 0;
        merged[nm++] = spans[0];
        for (int i = 1; i < nsp; ++i) {
            if (spans[i].lo <= merged[nm - 1].hi) {
                if (spans[i].hi > merged[nm - 1].hi) merged[nm - 1].hi = spans[i].hi;
            } else {
                merged[nm++] = spans[i];
            }
        }

        AdviseFn fn = advise_fn_;
        void* ctx = advise_ctx_;
        uint64_t tot_b = 0;
        for (int i = 0; i < nm; ++i) {
            const size_t len = static_cast<size_t>(merged[i].hi - merged[i].lo);
            fn(reinterpret_cast<const void*>(merged[i].lo), len, ctx);
            tot_b += (uint64_t)len;
        }
        experts_advised_.fetch_add(1ull, std::memory_order_relaxed);
        syscalls_issued_.fetch_add((uint64_t)nm, std::memory_order_relaxed);
        bytes_advised_.fetch_add(tot_b, std::memory_order_relaxed);
    }

    void helper_loop() {
#if defined(__linux__)
#if !defined(GX_V03_HOST_ONLY_TEST)
        const int target_cpu = (pin_cpu_ >= 0) ? pin_cpu_ : gx::host_aux_service_cpu();
        gx::pin_thread_to_cpu(target_cpu);
#else
        if (pin_cpu_ >= 0 && pin_cpu_ < CPU_SETSIZE) {
            cpu_set_t cs;
            CPU_ZERO(&cs);
            CPU_SET(pin_cpu_, &cs);
            (void)pthread_setaffinity_np(pthread_self(), sizeof(cs), &cs);
        }
#endif
#endif
        Item batch[32];
        int idle = 0;
        while (!stop_.load(std::memory_order_acquire)) {
            bool did = false;
            const bool active_poll = poll_active_.load(std::memory_order_acquire);
            if (poll_fn_ && active_poll) {
                if (poll_fn_(poll_ctx_)) did = true;
            }
            // NEVER preempt pinned AVX-512 workers while a cold-MoE layer is actively computing!
            const bool workers_busy = (busy_fn_ != nullptr) && busy_fn_(busy_ctx_);
            int got = 0;
            if (!workers_busy) {
                std::lock_guard<std::mutex> lk(q_mu_);
                while (q_count_ > 0u && got < 32) {
                    batch[got++] = q_buf_[q_head_ & (kQueueCap - 1u)];
                    ++q_head_;
                    --q_count_;
                }
                if (got > 0) busy_.store(true, std::memory_order_release);
            }
            if (got > 0) {
                for (int i = 0; i < got; ++i) {
                    if (busy_fn_ && busy_fn_(busy_ctx_)) {
                        // Re-enqueue remaining items cleanly and yield to active AVX-512 workers.
                        std::lock_guard<std::mutex> lk(q_mu_);
                        for (int k = got - 1; k >= i; --k) {
                            if (q_count_ < kQueueCap) {
                                --q_head_;
                                q_buf_[q_head_ & (kQueueCap - 1u)] = batch[k];
                                ++q_count_;
                            }
                        }
                        break;
                    }
                    process_item(batch[i]);
                }
                busy_.store(false, std::memory_order_release);
                did = true;
            }
            if (did) {
                idle = 0;
            } else if (workers_busy) {
                std::this_thread::sleep_for(std::chrono::microseconds(50));
                idle = 0;
            } else if (!active_poll) {
                // Zero-cost deep sleep when no GPU lookahead router is active (warm DDR5 Pure XTX / Sidecar).
                std::unique_lock<std::mutex> lk(q_mu_);
                if (q_count_ == 0u && !stop_.load(std::memory_order_acquire) &&
                    !poll_active_.load(std::memory_order_acquire)) {
                    sleeping_.store(true, std::memory_order_release);
                    q_cv_.wait_for(lk, std::chrono::milliseconds(5), [&]() {
                        return q_count_ > 0u || stop_.load(std::memory_order_acquire) ||
                               poll_active_.load(std::memory_order_acquire);
                    });
                    sleeping_.store(false, std::memory_order_release);
                }
                idle = 0;
            } else {
                ++idle;
                if (idle < 500) {
                    _mm_pause();
                } else {
                    std::unique_lock<std::mutex> lk(q_mu_);
                    if (q_count_ == 0u && !stop_.load(std::memory_order_acquire)) {
                        sleeping_.store(true, std::memory_order_release);
                        q_cv_.wait_for(lk, std::chrono::microseconds(200), [&]() {
                            return q_count_ > 0u || stop_.load(std::memory_order_acquire);
                        });
                        sleeping_.store(false, std::memory_order_release);
                    }
                    idle = 0;
                }
            }
        }
    }

    alignas(64) std::atomic<uint64_t> warm_bits_[2][kMaxWarmLayers][kWarmWords];
    alignas(64) std::atomic<uint64_t> queued_bits_[2][kMaxWarmLayers][kWarmWords];

    std::mutex              q_mu_;
    std::condition_variable q_cv_;
    Item                    q_buf_[kQueueCap];
    uint32_t                q_head_ = 0u;
    uint32_t                q_tail_ = 0u;
    uint32_t                q_count_ = 0u;

    std::atomic<bool>       running_{false};
    std::atomic<bool>       stop_{false};
    std::atomic<bool>       sleeping_{false};
    std::atomic<bool>       busy_{false};
    std::atomic<bool>       poll_active_{false};
    std::atomic<uint32_t>   window_budget_{0u};
    std::atomic<uint32_t>   window_used_{0u};
    int                     pin_cpu_ = -1;
    std::thread             helper_thread_;

    AdviseFn                advise_fn_     = &default_madvise_cb;
    void*                   advise_ctx_    = nullptr;
    ResidencyFn             residency_fn_  = &default_residency_cb;
    void*                   residency_ctx_ = nullptr;
    BusyCheckFn             busy_fn_       = nullptr;
    void*                   busy_ctx_      = nullptr;
    PollHookFn              poll_fn_       = nullptr;
    void*                   poll_ctx_      = nullptr;

    std::atomic<uint64_t>   enqueued_total_{0};
    std::atomic<uint64_t>   experts_advised_{0};
    std::atomic<uint64_t>   syscalls_issued_{0};
    std::atomic<uint64_t>   bytes_advised_{0};
    std::atomic<uint64_t>   dedup_warm_skips_{0};
    std::atomic<uint64_t>   dedup_queued_skips_{0};
    std::atomic<uint64_t>   mincore_resident_skips_{0};
    std::atomic<uint64_t>   budget_skips_{0};
    std::atomic<uint64_t>   dropped_full_{0};
};

// --------------------------------------------------------------------------------------------
// Tier-4 MTYPE_UC P2P Staging Slot Cache (Lookahead Prefetch + Active Pinning + Stale Eviction)
// --------------------------------------------------------------------------------------------
// Manages slots [0 .. slot_cap-1] inside the EXISTING hipDeviceMallocUncached (MTYPE_UC) buffer.
// Never changes MTYPE_UC allocation, never overwrites active layer L GPU slots!
class T4LookaheadCache {
public:
    static constexpr uint8_t kEmpty  = 0u;
    static constexpr uint8_t kReady  = 1u;
    static constexpr uint8_t kPinned = 2u;

    struct SlotMeta {
        int32_t  nvme_slot    = -1;
        uint32_t target_layer = 0xFFFFFFFFu;
        uint64_t last_seq     = 0ull;
        uint8_t  state        = kEmpty;
        uint8_t  stale        = 0u;
    };

    struct CardCache {
        std::mutex mu;
        uint32_t   slot_cap = 0u;
        uint32_t   last_pinned_layer = 0xFFFFFFFFu;
        uint64_t   seq_ctr = 0ull;
        SlotMeta   slots[kV03MaxT4Slots];
        std::atomic<uint64_t> look_prefetches{0};
        std::atomic<uint64_t> look_dedup{0};
        std::atomic<uint64_t> active_hits{0};
        std::atomic<uint64_t> active_misses{0};
        std::atomic<uint64_t> stale_invalidated{0};
    };

    CardCache card[2];

    void init(int r, uint32_t slot_cap) {
        if (r < 0 || r >= 2) return;
        CardCache& C = card[r];
        std::lock_guard<std::mutex> lk(C.mu);
        C.slot_cap = (slot_cap > (uint32_t)kV03MaxT4Slots) ? (uint32_t)kV03MaxT4Slots : slot_cap;
        C.last_pinned_layer = 0xFFFFFFFFu;
        C.seq_ctr = 0ull;
        for (int i = 0; i < kV03MaxT4Slots; ++i) C.slots[i] = SlotMeta{};
    }

    // Called when GPU advances to `cur_layer` (unpins previous layer's GPU slots and marks
    // missed predictions from layers < cur_layer as stale for immediate eviction).
    void on_layer_advance(int r, uint32_t cur_layer) {
        if (r < 0 || r >= 2) return;
        CardCache& C = card[r];
        std::unique_lock<std::mutex> lk(C.mu, std::try_to_lock);
        if (!lk.owns_lock()) return;
        unpin_and_mark_stale_locked(C, cur_layer);
    }

    // Serialized non-blocking lookahead prefetch for `dst_layer` (`L+2..L+3`):
    // Acquires `card[r].mu` via `std::try_to_lock` and holds it across plan + DMA + commit,
    // so lookahead immediately yields whenever active Layer L holds `C.mu` while guaranteeing
    // strict single-owner serialization of `HipFile` `C.bh` and `MTYPE_UC` `d_vram_uc` slots.
    template <typename DmaFn>
    int prefetch_lookahead_with_dma(int r, uint32_t cur_layer, uint32_t dst_layer,
                                    const int32_t* req_nvme_slots, int n_req,
                                    int max_batch, DmaFn&& dma_fn) {
        if (r < 0 || r >= 2 || n_req <= 0 || max_batch <= 0) return 0;
        CardCache& C = card[r];
        if (C.slot_cap == 0u) return 0;
        std::unique_lock<std::mutex> lk(C.mu, std::try_to_lock);
        if (!lk.owns_lock()) return 0;

        unpin_and_mark_stale_locked(C, cur_layer);

        int32_t  pf_nvme[kV03MaxT4Slots];
        uint32_t pf_vram[kV03MaxT4Slots];
        const int lim = (max_batch < kV03MaxT4Slots) ? max_batch : kV03MaxT4Slots;
        int n_out = 0;
        bool chosen_mask[kV03MaxT4Slots] = {};
        for (int i = 0; i < n_req && n_out < lim; ++i) {
            const int32_t ns = req_nvme_slots[i];
            if (ns < 0) continue;
            // Deduplicate against already-resident slots and earlier items in this batch.
            bool exists = false;
            for (uint32_t s = 0u; s < C.slot_cap; ++s) {
                if (C.slots[s].state != kEmpty && C.slots[s].nvme_slot == ns) {
                    C.slots[s].target_layer = dst_layer;
                    C.slots[s].stale = 0u;
                    C.slots[s].last_seq = ++C.seq_ctr;
                    exists = true;
                    break;
                }
            }
            if (exists) {
                C.look_dedup.fetch_add(1ull, std::memory_order_relaxed);
                continue;
            }
            const int vic = pick_victim_locked(C, cur_layer, dst_layer, chosen_mask, /*for_lookahead=*/true);
            if (vic < 0) break;  // All remaining slots are pinned active or freshly prefetched
            chosen_mask[vic] = true;
            pf_nvme[n_out] = ns;
            pf_vram[n_out] = (uint32_t)vic;
            ++n_out;
        }
        if (n_out == 0) return 0;

        const int rc = dma_fn(pf_nvme, pf_vram, n_out);
        for (int i = 0; i < n_out; ++i) {
            const uint32_t s = pf_vram[i];
            if (s >= C.slot_cap || C.slots[s].state == kPinned) continue;
            if (rc == 0) {
                C.slots[s].nvme_slot    = pf_nvme[i];
                C.slots[s].target_layer = dst_layer;
                C.slots[s].last_seq     = ++C.seq_ctr;
                C.slots[s].state        = kReady;
                C.slots[s].stale        = 0u;
            } else {
                C.slots[s] = SlotMeta{};
            }
        }
        if (rc == 0) {
            C.look_prefetches.fetch_add((uint64_t)n_out, std::memory_order_relaxed);
            return n_out;
        }
        return 0;
    }

    // Plan active Layer `cur_layer` staging:
    //   - Unpins prior layer's slots and marks stale predictions (`target_layer < cur_layer`).
    //   - Matches lookahead hits (pinned in place -> 0 DMA!).
    //   - Assigns unpinned victim slots for misses ONLY (`out_miss_*`).
    // Caller holds `card[r].mu` via `stage_active_with_dma` so `HipFile` BatchHandle stays race-free.
    template <typename DmaFn>
    int stage_active_with_dma(int r, uint32_t cur_layer,
                              const int32_t* req_nvme_slots, int n_tasks,
                              uint32_t* out_vram_slot_for_task,
                              int& out_n_hits, int& out_n_misses,
                              DmaFn&& dma_fn) {
        out_n_hits = 0;
        out_n_misses = 0;
        if (r < 0 || r >= 2 || n_tasks <= 0) return 0;
        CardCache& C = card[r];
        std::lock_guard<std::mutex> lk(C.mu);
        if ((uint32_t)n_tasks > C.slot_cap) return EOVERFLOW;

        // Release any pins from earlier layers (GPU stream is in-order -> prior layer finished).
        unpin_and_mark_stale_locked(C, cur_layer);
        // Also clear any same-layer leftover pins (defensive).
        for (uint32_t s = 0u; s < C.slot_cap; ++s) {
            if (C.slots[s].state == kPinned) C.slots[s].state = kReady;
        }

        bool used[kV03MaxT4Slots] = {};
        int  miss_task_idx[kV03MaxT4Slots];
        int32_t  miss_nvme[kV03MaxT4Slots];
        uint32_t miss_vram[kV03MaxT4Slots];
        int n_miss = 0;

        // Pass 1: Match resident lookahead hits and pin them immediately.
        for (int k = 0; k < n_tasks; ++k) {
            out_vram_slot_for_task[k] = 0xFFFFFFFFu;
            const int32_t ns = req_nvme_slots[k];
            for (uint32_t s = 0u; s < C.slot_cap; ++s) {
                if (!used[s] && C.slots[s].state == kReady && C.slots[s].nvme_slot == ns) {
                    used[s] = true;
                    C.slots[s].state        = kPinned;
                    C.slots[s].target_layer = cur_layer;
                    C.slots[s].stale        = 0u;
                    C.slots[s].last_seq     = ++C.seq_ctr;
                    out_vram_slot_for_task[k] = s;
                    ++out_n_hits;
                    break;
                }
            }
            if (out_vram_slot_for_task[k] == 0xFFFFFFFFu) {
                miss_task_idx[n_miss++] = k;
            }
        }

        // Pass 2: Allocate unpinned victim slots for misses only.
        for (int m = 0; m < n_miss; ++m) {
            const int k = miss_task_idx[m];
            const int vic = pick_victim_locked(C, cur_layer, cur_layer, used, /*for_lookahead=*/false);
            if (vic < 0) return EOVERFLOW;
            used[vic] = true;
            miss_nvme[m] = req_nvme_slots[k];
            miss_vram[m] = (uint32_t)vic;
            out_vram_slot_for_task[k] = (uint32_t)vic;
        }
        out_n_misses = n_miss;

        int rc = 0;
        if (n_miss > 0) {
            rc = dma_fn(miss_nvme, miss_vram, n_miss);
        }
        if (rc == 0) {
            for (int m = 0; m < n_miss; ++m) {
                const uint32_t s = miss_vram[m];
                C.slots[s].nvme_slot    = miss_nvme[m];
                C.slots[s].target_layer = cur_layer;
                C.slots[s].last_seq     = ++C.seq_ctr;
                C.slots[s].state        = kPinned;
                C.slots[s].stale        = 0u;
            }
            C.last_pinned_layer = cur_layer;
            C.active_hits.fetch_add((uint64_t)out_n_hits, std::memory_order_relaxed);
            C.active_misses.fetch_add((uint64_t)out_n_misses, std::memory_order_relaxed);
        } else {
            for (int m = 0; m < n_miss; ++m) {
                C.slots[miss_vram[m]] = SlotMeta{};
            }
        }
        return rc;
    }

private:
    static void unpin_and_mark_stale_locked(CardCache& C, uint32_t cur_layer) noexcept {
        if (C.last_pinned_layer != cur_layer) {
            for (uint32_t s = 0u; s < C.slot_cap; ++s) {
                if (C.slots[s].state == kPinned) C.slots[s].state = kReady;
            }
        }
        for (uint32_t s = 0u; s < C.slot_cap; ++s) {
            if (C.slots[s].state == kReady && C.slots[s].target_layer != 0xFFFFFFFFu &&
                C.slots[s].target_layer < cur_layer && !C.slots[s].stale) {
                C.slots[s].stale = 1u;
                C.stale_invalidated.fetch_add(1ull, std::memory_order_relaxed);
            }
        }
    }

    static int pick_victim_locked(const CardCache& C, uint32_t cur_layer, uint32_t dst_layer,
                                  const bool* used, bool for_lookahead) noexcept {
        // Priority: 0 = EMPTY, 1 = STALE (target_layer < cur_layer), 2 = oldest non-pinned READY.
        int best = -1;
        int best_prio = 99;
        uint64_t best_seq = ~0ull;
        for (uint32_t s = 0u; s < C.slot_cap; ++s) {
            if (used[s] || C.slots[s].state == kPinned) continue;
            if (C.slots[s].state == kEmpty) return (int)s;
            // Never evict a fresh prediction for the same or upcoming layer during lookahead.
            if (for_lookahead && !C.slots[s].stale &&
                C.slots[s].target_layer >= cur_layer && C.slots[s].target_layer <= dst_layer) {
                continue;
            }
            const int prio = (C.slots[s].stale || C.slots[s].target_layer < cur_layer) ? 1 : 2;
            if (prio < best_prio || (prio == best_prio && C.slots[s].last_seq < best_seq)) {
                best = (int)s;
                best_prio = prio;
                best_seq = C.slots[s].last_seq;
            }
        }
        return best;
    }
};

// Race-free per-epoch accept/reject gate for Tier-2 decoupled sidecar submission.
// Encodes `(ep << 1) | accepted_bit` so workers arriving before Worker 0 reaches
// `submit_async_decoupled()` never race or spin infinitely on fallback epochs.
struct Tier2EpochGate {
    alignas(64) std::atomic<uint64_t> decide_ep{0ull};
    alignas(64) std::atomic<uint32_t> submit_ep{0u};
    alignas(64) std::atomic<uint32_t> done_ep{0u};

    inline void publish_accepted(uint32_t ep) noexcept {
        submit_ep.store(ep, std::memory_order_release);
        decide_ep.store(((uint64_t)ep << 1) | 1ull, std::memory_order_release);
    }

    inline void publish_rejected(uint32_t ep) noexcept {
        decide_ep.store(((uint64_t)ep << 1) | 0ull, std::memory_order_release);
    }

    // Waits until Worker 0 publishes accept/reject for `ep`.
    // Returns false immediately on rejected fallback (caller runs direct `cu_bridge->wait()`).
    // Returns true once the decoupled runner completes `ep` (`done_ep >= ep`).
    inline bool wait_decision_and_done(uint32_t ep) noexcept {
        uint64_t dec = decide_ep.load(std::memory_order_acquire);
        while ((dec >> 1) < (uint64_t)ep) {
            _mm_pause();
            dec = decide_ep.load(std::memory_order_acquire);
        }
        if ((dec & 1ull) == 0ull) return false;
        while (done_ep.load(std::memory_order_acquire) < ep) _mm_pause();
        return true;
    }
};

#if !defined(GX_V03_HOST_ONLY_TEST)

// --------------------------------------------------------------------------------------------
// Tier-2 Generic Static Sidecar Decoupled Runner + Lookahead Hint Table (--cuda-moe & --hip-moe)
// --------------------------------------------------------------------------------------------
class Tier2SidecarAsync {
public:
    static constexpr int kDnChunksMax = 128;

    struct LookHint {
        uint32_t dst_layer = 0xFFFFFFFFu;
        uint32_t epoch = 0u;
        int      n_slots = 0;
        int32_t  cu_slots[kV03MaxCold];
    };

    struct CardSlot {
        Tier2EpochGate                    gate;
        alignas(64) std::atomic<uint64_t> folded_mask[2];
        alignas(64) float                 y_buf[kV03MaxT][kV03MoeIn];  // plain host RAM (0 B pinned!)
        GxCuTask                          tasks[kV03MaxCold];
        int                               job_L = 0;
        int                               job_T = 0;
        int                               job_n = 0;
        const float*                      job_x = nullptr;
        int                               job_rc = 0;
        std::mutex                        hint_mu;
        LookHint                          hints[4];  // indexed by dst_layer & 3
        std::atomic<uint64_t>             look_hits{0};
        std::atomic<uint64_t>             look_misses{0};
        std::atomic<uint64_t>             parallel_folds{0};
        std::atomic<uint64_t>             decoupled_waits{0};
        CardSlot() {
            folded_mask[0].store(0ull, std::memory_order_relaxed);
            folded_mask[1].store(0ull, std::memory_order_relaxed);
        }
    };

    CardSlot card[2];

    Tier2SidecarAsync() = default;
    ~Tier2SidecarAsync() { shutdown(); }

    void start(gx::cumoe::CuMoeBridge* bridge) {
        if (!bridge || !bridge->enabled()) return;
        if (running_.exchange(true, std::memory_order_acq_rel)) return;
        bridge_ = bridge;
        stop_.store(false, std::memory_order_release);
        thread_ = std::thread([this]() { runner_loop(); });
    }

    void shutdown() {
        if (!running_.exchange(false, std::memory_order_acq_rel)) return;
        stop_.store(true, std::memory_order_release);
        if (thread_.joinable()) thread_.join();
        bridge_ = nullptr;
    }

    inline bool active() const noexcept {
        return running_.load(std::memory_order_acquire) && bridge_ && bridge_->enabled();
    }

    // Must be called BEFORE C.state publishes phase 1 so folded_mask is pristine for epoch `ep`.
    inline void reset_fold_mask(int r) noexcept {
        if (r < 0 || r >= 2) return;
        card[r].folded_mask[0].store(0ull, std::memory_order_relaxed);
        card[r].folded_mask[1].store(0ull, std::memory_order_relaxed);
    }

    void record_lookahead_hint(int r, uint32_t dst_layer, uint32_t epoch,
                               const int32_t* cu_slots, int n_slots) {
        if (r < 0 || r >= 2 || n_slots <= 0) return;
        CardSlot& S = card[r];
        std::lock_guard<std::mutex> lk(S.hint_mu);
        LookHint& H = S.hints[dst_layer & 3u];
        H.dst_layer = dst_layer;
        H.epoch     = epoch;
        const int cap = (n_slots < kV03MaxCold) ? n_slots : kV03MaxCold;
        H.n_slots   = cap;
        for (int i = 0; i < cap; ++i) H.cu_slots[i] = cu_slots[i];
    }

    void score_hits(int r, uint32_t cur_layer, const GxCuTask* tasks, int n_tasks) {
        if (r < 0 || r >= 2 || n_tasks <= 0) return;
        CardSlot& S = card[r];
        std::lock_guard<std::mutex> lk(S.hint_mu);
        const LookHint& H = S.hints[cur_layer & 3u];
        if (H.dst_layer != cur_layer || H.n_slots <= 0) {
            S.look_misses.fetch_add((uint64_t)n_tasks, std::memory_order_relaxed);
            return;
        }
        uint64_t hits = 0, misses = 0;
        for (int i = 0; i < n_tasks; ++i) {
            bool found = false;
            for (int j = 0; j < H.n_slots; ++j) {
                if (H.cu_slots[j] == tasks[i].cu_slot) { found = true; break; }
            }
            if (found) ++hits;
            else ++misses;
        }
        if (hits)   S.look_hits.fetch_add(hits, std::memory_order_relaxed);
        if (misses) S.look_misses.fetch_add(misses, std::memory_order_relaxed);
    }

    // Hand off Tier-2 submit+wait to the dedicated sidecar runner (~50 ns on AVX-512 worker).
    // Always publishes an accept/reject epoch decision so fallback epochs never deadlock workers.
    bool submit_async_decoupled(int r, uint32_t ep, int L, int T, const float* x_in,
                                const GxCuTask* tasks, int n_tasks) {
        if (r < 0 || r >= 2) return false;
        CardSlot& S = card[r];
        if (!active() || n_tasks <= 0 || n_tasks > kV03MaxCold) {
            S.gate.publish_rejected(ep);
            return false;
        }
        score_hits(r, (uint32_t)L, tasks, n_tasks);
        S.job_L = L;
        S.job_T = T;
        S.job_n = n_tasks;
        S.job_x = x_in;
        std::memcpy(S.tasks, tasks, (size_t)n_tasks * sizeof(GxCuTask));
        S.gate.publish_accepted(ep);
        return true;
    }

    // Called by each AVX-512 worker right after writing chunk `chunk` of Tier-3 cold_out.
    // If sidecar already finished epoch `ep`, folds y_buf in parallel (0-ULP exact fl(y_t3 + y_t2)).
    inline void try_fold_chunk(int r, uint32_t ep, uint32_t chunk, int r0, int rows,
                               uint32_t T, float* cold_out_base) noexcept {
        if (r < 0 || r >= 2 || chunk >= (uint32_t)kDnChunksMax) return;
        CardSlot& S = card[r];
        if (S.gate.done_ep.load(std::memory_order_acquire) != ep) return;
        if (S.job_rc != 0) return;
        const int w = (int)(chunk >> 6);
        const uint64_t bit = 1ull << (chunk & 63u);
        if ((S.folded_mask[w].fetch_or(bit, std::memory_order_acq_rel) & bit) != 0ull) return;
        for (uint32_t t = 0u; t < T; ++t) {
            float* dst = cold_out_base + (size_t)t * (size_t)kV03MoeIn + r0;
            const float* src = S.y_buf[t] + r0;
            for (int i = 0; i < rows; ++i) dst[i] += src[i];
        }
        S.parallel_folds.fetch_add(1ull, std::memory_order_relaxed);
    }

    // Called ONLY by the final worker (`dn_done + 1 == dn_end`) after all Tier-3 chunks complete.
    // Returns false on fallback epochs so caller executes direct `cu_bridge->wait()`.
    bool finish_and_fold_remaining(int r, uint32_t ep, uint32_t T, int dn_chunks, int row_chunk,
                                   float* cold_out_base, std::atomic<bool>& err_logged) noexcept {
        if (r < 0 || r >= 2) return false;
        CardSlot& S = card[r];
        if (!S.gate.wait_decision_and_done(ep)) return false;
        S.decoupled_waits.fetch_add(1ull, std::memory_order_relaxed);
        if (S.job_rc != 0) {
            if (!err_logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "!! [v03-t2] decoupled sidecar failed (rc=%d, card=%d, L=%d, T=%d)\n",
                             S.job_rc, r, S.job_L, S.job_T);
            }
            return true;
        }
        const uint64_t m0 = S.folded_mask[0].load(std::memory_order_acquire);
        const uint64_t m1 = S.folded_mask[1].load(std::memory_order_acquire);
        for (int c = 0; c < dn_chunks && c < kDnChunksMax; ++c) {
            const uint64_t m = (c < 64) ? m0 : m1;
            if ((m & (1ull << (c & 63))) != 0ull) continue;
            const int r0 = c * row_chunk;
            for (uint32_t t = 0u; t < T; ++t) {
                float* dst = cold_out_base + (size_t)t * (size_t)kV03MoeIn + r0;
                const float* src = S.y_buf[t] + r0;
                for (int i = 0; i < row_chunk; ++i) dst[i] += src[i];
            }
        }
        return true;
    }

private:
    void runner_loop() {
#if defined(__linux__)
        gx::pin_thread_to_cpu(gx::host_aux_service_cpu());
#endif
        uint32_t seen[2] = {0u, 0u};
        int idle = 0;
        while (!stop_.load(std::memory_order_acquire)) {
            bool did = false;
            for (int r = 0; r < 2; ++r) {
                CardSlot& S = card[r];
                const uint32_t sub = S.gate.submit_ep.load(std::memory_order_acquire);
                if (sub > seen[r]) {
                    seen[r] = sub;
                    int rc = bridge_->submit_async(r, S.job_L, S.job_T, S.job_x, kV03MoeIn, S.tasks, S.job_n);
                    if (rc == 0) {
                        rc = bridge_->wait(r, S.job_T, S.y_buf[0], kV03MoeIn, /*accumulate=*/0);
                    }
                    S.job_rc = rc;
                    S.gate.done_ep.store(sub, std::memory_order_release);
                    did = true;
                }
            }
            if (did) {
                idle = 0;
            } else {
                ++idle;
                if (idle < 40000) _mm_pause();
                else std::this_thread::sleep_for(std::chrono::microseconds(50));
            }
        }
    }

    gx::cumoe::CuMoeBridge* bridge_ = nullptr;
    std::atomic<bool>       running_{false};
    std::atomic<bool>       stop_{false};
    std::thread             thread_;
};

// --------------------------------------------------------------------------------------------
// Unified LookaheadRuntime Attached to CpuMoePool (Zero overhead when GX_V03_MOE_LOOK=0)
// --------------------------------------------------------------------------------------------
template <typename PoolT>
class LookaheadRuntime {
public:
    MmapReadaheadHelper ra;
    T4LookaheadCache    t4;
    Tier2SidecarAsync   t2;

    explicit LookaheadRuntime(PoolT* pool) : pool_(pool) {}
    ~LookaheadRuntime() { shutdown(); }

    void start() {
        if (!pool_) return;
        t4_enabled_ = false;
        has_mmap_   = false;
        uint64_t t4_mask[2] = {0ull, 0ull};
        for (int r = 0; r < kV03TP; ++r) {
            if (pool_->card[r].nlayers > 0 && pool_->card[r].lay[0].mmap_mode) has_mmap_ = true;
        }
        if (moe_look_t4_enabled() && pool_->nvme_bridge && pool_->nvme_bridge->enabled()) {
            for (int r = 0; r < kV03TP; ++r) {
                auto& nc = pool_->nvme_bridge->card[r];
                if (nc.p2p_active && nc.slot_cap > 0u) {
                    t4.init(r, nc.slot_cap);
                    nc.v03_stage_ctx  = this;
                    nc.v03_stage_hook = &t4_stage_trampoline;
                    t4_enabled_ = true;
                    t4_mask[r] = nc.layer_mask;
                }
            }
        }
        if (moe_look_t2_enabled() && pool_->cu_bridge && pool_->cu_bridge->enabled()) {
            t2.start(pool_->cu_bridge);
        }
        t3_force_ = moe_look_t3_enabled() && has_mmap_ && moe_look_force_t3_router();
        t3_faulting_.store(t3_force_, std::memory_order_relaxed);
        last_majflt_ = read_proc_majflt();
        const bool router_on = t4_enabled_ || t3_force_;
        for (int r = 0; r < kV03TP; ++r) {
            auto* ring = pool_->card[r].ring;
            if (!ring) continue;
            ring->v03_look.look_router_active = router_on ? 1u : 0u;
            ring->v03_look.look_layer_mask    = t3_force_ ? ~0ull : t4_mask[r];
        }
        // Only spawn readahead/lookahead helper thread when T4 NVMe or T3 mmap readahead is enabled.
        if (t4_enabled_ || (moe_look_t3_enabled() && has_mmap_)) {
            ra.set_window_budget(moe_look_t3_budget());
            ra.set_busy_check_callback(&workers_busy_trampoline, this);
            ra.set_poll_hook(&poll_gpu_lookahead_trampoline, this);
            ra.set_poll_active(router_on);
            ra.start();
        }
        std::printf("  [v03-moe-look] active: mask=0x%02x horizon=L+2..L+%d early_ar=%d t2_decoupled=%d "
                    "t3_ra=%d(budget=%u) t4_cache=%d look_router=%d\n",
                    moe_look_mask(),
                    moe_look_horizon(),
                    moe_look_early_ar_enabled() ? 1 : 0,
                    t2.active() ? 1 : 0,
                    (moe_look_t3_enabled() && has_mmap_) ? 1 : 0,
                    moe_look_t3_budget(),
                    t4_enabled_ ? 1 : 0,
                    router_on ? 1 : 0);
    }

    void shutdown() {
        if (pool_ && pool_->nvme_bridge) {
            for (int r = 0; r < 2; ++r) {
                pool_->nvme_bridge->card[r].v03_stage_hook = nullptr;
                pool_->nvme_bridge->card[r].v03_stage_ctx  = nullptr;
            }
        }
        ra.set_poll_active(false);
        ra.set_poll_hook(nullptr, nullptr);
        ra.set_busy_check_callback(nullptr, nullptr);
        ra.shutdown();
        t2.shutdown();
    }

    inline void mark_warm(int r, int L, int hs) noexcept {
        if (moe_look_t3_enabled()) ra.mark_warm(r, L, hs);
    }

    inline void on_layer_active(int r, uint32_t cur_L, gx::nvmemoe::NvmeMoeBridge* nb) noexcept {
        if (r < 0 || r >= 2) return;
        const uint32_t prev_L = cur_layer_[r].exchange(cur_L, std::memory_order_relaxed);
        if (cur_L <= prev_L && r == 0) ra.reset_window_budget();
        t2.reset_fold_mask(r);
        if (t4_enabled_ && nb && nb->enabled()) {
            nb->card[r].v03_cur_layer = cur_L;
            t4.on_layer_advance(r, cur_L);
        }
        // Lightweight dynamic major-fault check (1x per 64 layer calls, 0 locks on worker hot path):
        // Automatically arms/disarms T3 lookahead router ONLY when mmap actually experiences major faults!
        if (moe_look_t3_enabled() && has_mmap_ && !t3_force_ && r == 0) {
            const uint32_t n = majflt_tick_.fetch_add(1u, std::memory_order_relaxed) + 1u;
            if ((n & 63u) == 0u) maybe_update_t3_fault_arm();
        }
        auto* ring = pool_->card[r].ring;
        if (ring && __atomic_load_n(&ring->v03_look.look_router_active, __ATOMIC_RELAXED) != 0u) {
            const uint32_t pub = __atomic_load_n(&ring->v03_look.look_pub_epoch, __ATOMIC_RELAXED);
            if (pub > seen_look_ep_[r]) ra.wake();
        }
    }

    inline void score_t2_hits(int r, uint32_t cur_L, const GxCuTask* tasks, int n_tasks) {
        if (t2.active()) t2.score_hits(r, cur_L, tasks, n_tasks);
    }

    inline bool submit_tier2_async(int r, uint32_t ep, int L, int T, const float* x_in,
                                   const GxCuTask* tasks, int n_tasks) {
        return t2.submit_async_decoupled(r, ep, L, T, x_in, tasks, n_tasks);
    }

    inline void on_dn_chunk_done(int r, uint32_t ep, uint32_t chunk, int r0, int rows,
                                 uint32_t T, float* cold_out_base) noexcept {
        if (t2.active()) t2.try_fold_chunk(r, ep, chunk, r0, rows, T, cold_out_base);
    }

    inline bool finish_tier2_fold(int r, uint32_t ep, uint32_t T,
                                  float* cold_out_base, std::atomic<bool>& err_logged) noexcept {
        return t2.finish_and_fold_remaining(r, ep, T, PoolT::kDnChunks, PoolT::kRowChunk, cold_out_base, err_logged);
    }

    void print_stats(const char* tag) const {
        const uint64_t le = look_events_.load(std::memory_order_relaxed);
        std::printf("  [v03-moe-look] %-10s hints=%llu  t3_ra(exp=%llu sys=%llu warm_skip=%llu res_skip=%llu bud_skip=%llu %.1f MiB)  "
                    "t2(hit=%llu miss=%llu par_fold=%llu)  t4(pf=%llu hit=%llu miss=%llu stale=%llu)\n",
                    tag ? tag : "exit",
                    (unsigned long long)le,
                    (unsigned long long)ra.experts_advised(),
                    (unsigned long long)ra.syscalls_issued(),
                    (unsigned long long)ra.dedup_warm_skips(),
                    (unsigned long long)ra.mincore_resident_skips(),
                    (unsigned long long)ra.budget_skips(),
                    (double)ra.bytes_advised() / 1048576.0,
                    (unsigned long long)(t2.card[0].look_hits.load() + t2.card[1].look_hits.load()),
                    (unsigned long long)(t2.card[0].look_misses.load() + t2.card[1].look_misses.load()),
                    (unsigned long long)(t2.card[0].parallel_folds.load() + t2.card[1].parallel_folds.load()),
                    (unsigned long long)(t4.card[0].look_prefetches.load() + t4.card[1].look_prefetches.load()),
                    (unsigned long long)(t4.card[0].active_hits.load() + t4.card[1].active_hits.load()),
                    (unsigned long long)(t4.card[0].active_misses.load() + t4.card[1].active_misses.load()),
                    (unsigned long long)(t4.card[0].stale_invalidated.load() + t4.card[1].stale_invalidated.load()));
    }

private:
    static long read_proc_majflt() noexcept {
#if defined(__linux__)
        struct rusage ru{};
        if (::getrusage(RUSAGE_SELF, &ru) == 0) return ru.ru_majflt;
#endif
        return 0l;
    }

    void maybe_update_t3_fault_arm() noexcept {
        const long cur = read_proc_majflt();
        const long prev = last_majflt_.exchange(cur, std::memory_order_relaxed);
        const long delta = cur - prev;
        if (delta >= 16l) {
            calm_ticks_.store(0u, std::memory_order_relaxed);
            if (!t3_faulting_.exchange(true, std::memory_order_acq_rel)) {
                for (int r = 0; r < kV03TP; ++r) {
                    if (auto* ring = pool_->card[r].ring) {
                        __atomic_store_n(&ring->v03_look.look_layer_mask, ~0ull, __ATOMIC_RELAXED);
                        __atomic_store_n(&ring->v03_look.look_router_active, 1u, __ATOMIC_RELEASE);
                    }
                }
                ra.set_poll_active(true);
            }
        } else if (t3_faulting_.load(std::memory_order_relaxed)) {
            if (calm_ticks_.fetch_add(1u, std::memory_order_relaxed) + 1u >= 4u) {
                t3_faulting_.store(false, std::memory_order_release);
                if (!t4_enabled_) {
                    for (int r = 0; r < kV03TP; ++r) {
                        if (auto* ring = pool_->card[r].ring) {
                            __atomic_store_n(&ring->v03_look.look_router_active, 0u, __ATOMIC_RELEASE);
                        }
                    }
                    ra.set_poll_active(false);
                }
            }
        }
    }

    static bool workers_busy_trampoline(void* ctx) noexcept {
        auto* self = static_cast<LookaheadRuntime*>(ctx);
        if (!self || !self->pool_) return false;
        for (int r = 0; r < kV03TP; ++r) {
            if ((self->pool_->card[r].state.load(std::memory_order_relaxed) & 3ull) != 0ull) return true;
        }
        return false;
    }

    static bool poll_gpu_lookahead_trampoline(void* ctx) {
        return static_cast<LookaheadRuntime*>(ctx)->poll_gpu_lookahead_once();
    }

    // Runs exclusively on the single dedicated helper thread (ZERO calls from 8 AVX-512 workers!).
    bool poll_gpu_lookahead_once() {
        bool did = false;
        const bool have_cu = (pool_->cu_bridge && pool_->cu_bridge->enabled());
        const bool have_t4 = (pool_->nvme_bridge && pool_->nvme_bridge->enabled());
        for (int r = 0; r < kV03TP; ++r) {
            auto& C = pool_->card[r];
            auto* R = C.ring;
            if (!R) continue;
            const uint32_t pub = __atomic_load_n(&R->v03_look.look_pub_epoch, __ATOMIC_ACQUIRE);
            if (pub <= seen_look_ep_[r]) continue;
            // Drain at most the latest kV03LookSlots entries if host fell behind.
            uint32_t start = seen_look_ep_[r] + 1u;
            if (pub - start >= kV03LookSlots) start = pub - kV03LookSlots + 1u;
            for (uint32_t ep = start; ep <= pub; ++ep) {
                const V03LookEntry& src = R->v03_look.ring[ep & (kV03LookSlots - 1u)];
                V03LookEntry snap;
                std::memcpy(&snap, &src, sizeof(V03LookEntry));
                std::atomic_thread_fence(std::memory_order_acquire);
                // Re-verify epoch inside slot matches `ep` (tear-free / no overwrite race).
                if (snap.epoch != ep || snap.ncold == 0u ||
                    snap.dst_layer >= (uint32_t)C.nlayers) {
                    continue;
                }
                dispatch_lookahead_entry(r, snap, have_cu, have_t4);
                look_events_.fetch_add(1ull, std::memory_order_relaxed);
                did = true;
            }
            seen_look_ep_[r] = pub;
        }
        return did;
    }

    void dispatch_lookahead_entry(int r, const V03LookEntry& E, bool have_cu, bool have_t4) {
        const auto& M = pool_->card[r].lay[E.dst_layer];
        const uint32_t nc = (E.ncold <= (uint32_t)kV03MaxCold) ? E.ncold : (uint32_t)kV03MaxCold;
        int32_t cu_slots[kV03MaxCold];
        int32_t t4_slots[kV03MaxCold];
        int n_cu = 0, n_t4 = 0;

        for (uint32_t i = 0u; i < nc; ++i) {
            const int32_t hs = E.cold_hs[i];
            if (hs < 0 || hs >= kV03LocExp) continue;
            const int32_t cs = (have_cu && (size_t)hs < M.cu_slot.size()) ? M.cu_slot[(size_t)hs] : -1;
            if (cs >= 0) {
                cu_slots[n_cu++] = cs;
                continue;
            }
            const int32_t ns = (have_t4 && (size_t)hs < M.nvme_slot.size()) ? M.nvme_slot[(size_t)hs] : -1;
            if (ns >= 0) {
                t4_slots[n_t4++] = ns;
                continue;
            }
            // Tier-3 (--cpu-moe-mmap): enqueue to single dedicated readahead helper ONLY when T3 RA
            // is enabled AND major page faults / force flag armed it (0 overhead on warm DDR5!).
            if (M.mmap_mode && moe_look_t3_enabled() && t3_faulting_.load(std::memory_order_relaxed)) {
                ra.enqueue_hint(r, (int)E.dst_layer, (int)hs,
                                M.gate_ptr(hs), M.ex_gb,
                                M.up_ptr(hs),   M.ex_ub,
                                M.down_ptr(hs), M.ex_db,
                                /*sw_prefetch_if_warm=*/false);
            }
        }
        if (n_cu > 0 && t2.active()) {
            t2.record_lookahead_hint(r, E.dst_layer, E.epoch, cu_slots, n_cu);
        }
        if (n_t4 > 0 && t4_enabled_ && pool_->nvme_bridge && pool_->nvme_bridge->card[r].p2p_active) {
            const uint32_t cur_L = cur_layer_[r].load(std::memory_order_relaxed);
            const int cap = (int)pool_->nvme_bridge->card[r].slot_cap;
            int max_pf = (cap > 4) ? (cap / 2) : cap;
            if (max_pf > 4) max_pf = 4;  // keep try_lock hold brief so active Layer L never stalls
            (void)t4.prefetch_lookahead_with_dma(
                r, cur_L, E.dst_layer, t4_slots, n_t4, max_pf,
                [&](const int32_t* pf_ns, const uint32_t* pf_vs, int n_pf) -> int {
                    return t4_p2p_read_slots(pool_->nvme_bridge, r, pf_ns, pf_vs, n_pf);
                });
        }
    }

    static int t4_p2p_read_slots(gx::nvmemoe::NvmeMoeBridge* bridge, int r,
                                 const int32_t* nvme_slots, const uint32_t* vram_slots, int n) {
        if (!bridge || r < 0 || r >= 2 || n <= 0) return 0;
        auto& C = bridge->card[r];
        if (!C.p2p_active || !C.d_vram_uc || n > gx::nvmemoe::kMaxT4Slots) return ENODEV;
        gx::nvme::CoalescedRun runs[gx::nvmemoe::kMaxT4Slots];
        int64_t dev_offs[gx::nvmemoe::kMaxT4Slots];
        uint64_t total_bytes = 0u;
        for (int i = 0; i < n; ++i) {
            const auto* d = C.store.desc_at(nvme_slots[i]);
            if (!d || vram_slots[i] >= C.slot_cap) {
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                return EINVAL;
            }
            runs[i] = gx::nvme::CoalescedRun{};
            runs[i].start_page  = (uint32_t)(d->file_off / gx::nvme::kAlignBytes);
            runs[i].num_pages   = (uint32_t)(d->aligned_bytes / gx::nvme::kAlignBytes);
            runs[i].valid_pages = runs[i].num_pages;
            dev_offs[i] = (int64_t)((uint64_t)vram_slots[i] * C.slot_stride);
            total_bytes += d->aligned_bytes;
        }
        auto& arb = gx::nvme::shared_nvme_arbiter();
        arb.begin_moe((uint32_t)n);
        (void)hipSetDevice(C.dev);
        const uint64_t t0 = gx::nvmemoe::NvmeMoeBridge::mono_ns();
        int io_err = 0;
        const bool ok = gx::nvme::shared_hipfile_driver().batch_read_runs(
            C.bh, 64u, C.fh, 0ull, runs, (size_t)n, gx::nvme::kAlignBytes, C.d_vram_uc, dev_offs, io_err);
        const uint64_t dt = gx::nvmemoe::NvmeMoeBridge::mono_ns() - t0;
        arb.end_moe((uint32_t)n, ok ? total_bytes : 0ull);
        if (!ok) { C.io_errors.fetch_add(1ull, std::memory_order_relaxed); return io_err ? io_err : EIO; }
        C.p2p_experts.fetch_add((uint64_t)n, std::memory_order_relaxed);
        C.p2p_bytes.fetch_add(total_bytes, std::memory_order_relaxed);
        C.p2p_io_ns.fetch_add(dt, std::memory_order_relaxed);
        return 0;
    }

    static int t4_stage_trampoline(void* ctx, gx::nvmemoe::NvmeMoeBridge* bridge, int r,
                                   uint32_t cur_layer, uint32_t T, bool overwrite_cold_out,
                                   const gx::nvmemoe::T4TaskReq* tasks, int n_tasks) {
        auto* self = static_cast<LookaheadRuntime*>(ctx);
        auto& C = bridge->card[r];
        if (!C.p2p_active || !C.h_ring || !C.d_vram_uc || n_tasks <= 0) {
            if (C.h_ring) C.h_ring->n4 = 0u;
            return (n_tasks <= 0) ? 0 : ENODEV;
        }
        if ((uint32_t)n_tasks > C.slot_cap) return EOVERFLOW;

        int32_t  req_ns[kV03MaxT4Slots];
        uint32_t chosen_vram[kV03MaxT4Slots];
        for (int k = 0; k < n_tasks; ++k) req_ns[k] = tasks[k].nvme_slot;

        int n_hits = 0, n_misses = 0;
        const int rc = self->t4.stage_active_with_dma(
            r, cur_layer, req_ns, n_tasks, chosen_vram, n_hits, n_misses,
            [&](const int32_t* miss_ns, const uint32_t* miss_vs, int nm) -> int {
                return t4_p2p_read_slots(bridge, r, miss_ns, miss_vs, nm);
            });
        if (rc != 0) {
            C.h_ring->n4 = 0u;
            return rc;
        }

        auto& R = *C.h_ring;
        R.T = T;
        R.overwrite_cold_out = overwrite_cold_out ? 1u : 0u;
        for (uint32_t t = 0u; t < T; ++t) {
            for (int j = 0; j < gx::nvmemoe::kT4TopK; ++j) R.by_slot[t][j] = (int16_t)-1;
        }
        for (int k = 0; k < n_tasks; ++k) {
            const auto* d = C.store.desc_at(tasks[k].nvme_slot);
            if (!d) {
                R.n4 = 0u;
                C.io_errors.fetch_add(1ull, std::memory_order_relaxed);
                return EINVAL;
            }
            auto& sd = R.slot[k];
            sd.vram_off  = (uint64_t)chosen_vram[k] * C.slot_stride;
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
                if (rp1 > 0u && (int)(rp1 - 1u) < gx::nvmemoe::kT4TopK) {
                    R.by_slot[t][rp1 - 1u] = (int16_t)k;
                }
            }
        }
        R.n4 = (uint32_t)n_tasks;
        C.p2p_calls.fetch_add(1ull, std::memory_order_relaxed);
        return 0;
    }

    PoolT*                pool_ = nullptr;
    uint32_t              seen_look_ep_[2] = {0u, 0u};
    bool                  t4_enabled_ = false;
    bool                  has_mmap_ = false;
    bool                  t3_force_ = false;
    std::atomic<bool>     t3_faulting_{false};
    std::atomic<long>     last_majflt_{0l};
    std::atomic<uint32_t> majflt_tick_{0u};
    std::atomic<uint32_t> calm_ticks_{0u};
    std::atomic<uint32_t> cur_layer_[2]{{0u}, {0u}};
    std::atomic<uint64_t> look_events_{0};
};

template <typename PoolT>
static inline void pool_on_start(PoolT& pool) {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) {
        if (pool.card[r].ring) {
            pool.card[r].ring->v03_look.look_router_active = 0u;
            pool.card[r].ring->v03_look.look_layer_mask    = 0ull;
        }
    }
    if constexpr (gx::ActiveSpec::kTP > 1) {
        if (pool.card[0].ring && pool.card[1].ring) {
            pool.card[0].ring->v03_look.peer_ring = static_cast<void*>(pool.card[1].ring);
            pool.card[1].ring->v03_look.peer_ring = static_cast<void*>(pool.card[0].ring);
        }
    } else {
        if (pool.card[0].ring) pool.card[0].ring->v03_look.peer_ring = nullptr;
    }
    const uint32_t m = moe_look_mask();
    if (m == 0u) return;
    // Early-AR-only shipping default (0x01): zero background threads, zero syscalls, zero runtime alloc!
    if ((m & ~kV03BitEarlyAR) == 0u) {
        if constexpr (gx::ActiveSpec::kTP > 1) {
            if (pool.card[0].ring && pool.card[1].ring) {
                const uint64_t any_t4 =
                    pool.card[0].ring->t4_layer_mask | pool.card[1].ring->t4_layer_mask;
                if (any_t4 != 0ull) {
                    const EarlyArT4Mode t4m = early_ar_t4_mode();
                    std::printf("  [v03-moe-look] active: mask=0x%02x early_ar=1 t4_mode=%s "
                                "(union_t4_layers=%d/%d, aux threads=0)\n",
                                m, early_ar_t4_mode_name(t4m),
                                __builtin_popcountll(any_t4), gx::ActiveSpec::kLayers);
                } else {
                    std::printf("  [v03-moe-look] active: mask=0x%02x early_ar=1 (default; t2/t3/t4 aux threads=0)\n", m);
                }
            }
        }
        return;
    }
    if (!pool.v03_rt) {
        pool.v03_rt = new LookaheadRuntime<PoolT>(&pool);
        pool.v03_rt->start();
    }
}

template <typename PoolT>
static inline void pool_on_shutdown(PoolT& pool) {
    if (pool.v03_rt) {
        pool.v03_rt->shutdown();
        delete pool.v03_rt;
        pool.v03_rt = nullptr;
    }
}

template <typename PoolT>
static inline void pool_on_print_stats(const PoolT& pool, const char* tag) {
    if (pool.v03_rt) pool.v03_rt->print_stats(tag);
}

#endif  // !defined(GX_V03_HOST_ONLY_TEST)

#else  // Non-x86_64 host or device compilation pass

#if !defined(__HIP_DEVICE_COMPILE__) && !defined(GX_V03_HOST_ONLY_TEST)
template <typename PoolT>
class LookaheadRuntime {
public:
    explicit LookaheadRuntime(PoolT*) {}
    void start() {}
    void shutdown() {}
    void mark_warm(int, int, int) noexcept {}
    void on_layer_active(int, uint32_t, gx::nvmemoe::NvmeMoeBridge*) noexcept {}
    void score_t2_hits(int, uint32_t, const GxCuTask*, int) {}
    bool submit_tier2_async(int, uint32_t, int, int, const float*, const GxCuTask*, int) { return false; }
    void on_dn_chunk_done(int, uint32_t, uint32_t, int, int, uint32_t, float*) noexcept {}
    bool finish_tier2_fold(int, uint32_t, uint32_t, float*, std::atomic<bool>&) noexcept { return false; }
    void print_stats(const char*) const {}
};
template <typename PoolT> static inline void pool_on_start(PoolT&) {}
template <typename PoolT> static inline void pool_on_shutdown(PoolT&) {}
template <typename PoolT> static inline void pool_on_print_stats(const PoolT&, const char*) {}
#endif

#endif  // !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)

}  // namespace v03_moe
}  // namespace gx

#endif  // GX_V03_MOE_LOOKAHEAD_CORE_INCLUDED

// ============================================================================================
// SECTION 2: GPU DEVICE KERNELS — SHARED + T=1 (Included from src/kernels/tp2_forward.hip)
// ============================================================================================
#if defined(GX_V03_MOE_LOOKAHEAD_GPU_T1) && !defined(GX_V03_MOE_LOOKAHEAD_GPU_T1_INCLUDED)
#define GX_V03_MOE_LOOKAHEAD_GPU_T1_INCLUDED

#if defined(__HIPCC__)

namespace gx {
namespace v03_moe {

// Freeze sizeof(Args) across all 3 ModelSpecs (v0.2.1 b902f8e baseline == 1120 B, CpuMoeDev == 32 B).
static_assert(sizeof(gx::tp2::Args) == 1120, "Wave-A T6 MUST preserve sizeof(gx::tp2::Args) == 1120");
static_assert(sizeof(gx::cpumoe::CpuMoeDev) == 32, "Wave-A T6 MUST preserve sizeof(CpuMoeDev) == 32");

// Wavefront system-scope release/acquire fences matching src/serve/kv_tier3_pager.hpp (GUARDRAILS).
__device__ __forceinline__ void v03_sys_rel_fence() {
    __threadfence_system();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
#endif
}

__device__ __forceinline__ void v03_sys_acq_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\tbuffer_gl1_inv\n\tbuffer_gl0_inv\n\ts_gl1_inv\n\ts_dcache_inv" ::: "memory");
#else
    __threadfence_system();
#endif
}

__device__ __forceinline__ float v03_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off);
    return v;
}

// --------------------------------------------------------------------------------------------
// L+2..L+3 Speculative Router Lookahead Kernel (1 CTA x 256 threads = 8 warps, 0 grid barriers)
// --------------------------------------------------------------------------------------------
// Reads VRAM-resident target router `lay_fut->router8` (dm16 == 0, 1, 10) or BF16 `lay_fut->router`
// on current layer's hidden state `mixed_q8` / `mixed`, picks top-k local cold experts (`ex_loc < 0`),
// and publishes deduplicated `(cold_hs, cold_li, tok_mask)` into isolated `ring->v03_look.ring[]`
// WITHOUT overwriting any active Layer L graph slots!
// Static LDS: ~8.2 KB (QFN) / ~6.8 KB (35B) << 64 KB; 0 spills; 0 AMDGPUPromoteAlloca.
template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_v03_moe_lookahead_router(gx::cpumoe::CpuMoeRing* __restrict__ ring,
                           const gx::tp2::LayerAddr* __restrict__ lay_fut,
                           const float* __restrict__ mixed,
                           const gxi::BlockQ8_1* __restrict__ mixed_q8,
                           int T, int rank, int src_L, int dst_L) {
    GX_KACQ();
    if (!ring || !lay_fut || T <= 0) return;
    const int* ex_loc = lay_fut->ex_loc;
    if (!ex_loc) return;

    static constexpr int kNE   = Spec::kNExperts;
    static constexpr int kLE   = Spec::kLocExp;
    static constexpr int kTK   = Spec::kTopK;
    static constexpr int kEmb  = Spec::kEmbd;
    static constexpr int kNsb  = kEmb >> 5;
    static constexpr int kMaxC = gx::cpumoe::kMaxCold;
    static constexpr int kPerThr = (kNE + 255) / 256;
    static_assert(kPerThr >= 1 && kPerThr <= 4 && (8 * kTK) <= 128, "lookahead router geometry");

    __shared__ __align__(16) gxi::BlockQ8_1 sh_bq[kNsb];
    __shared__ float    sh_lg[kNE];
    __shared__ float    sh_topv[8 * kTK];
    __shared__ int      sh_topi[8 * kTK];
    __shared__ uint32_t sh_cold_mask[kLE];
    __shared__ int32_t  sh_hs_out[kMaxC];
    __shared__ uint16_t sh_li_out[kMaxC];
    __shared__ uint32_t sh_msk_out[kMaxC];
    __shared__ int      sh_ncold;
    __shared__ uint32_t sh_slot;
    __shared__ uint32_t sh_ep;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < kLE; i += 256) sh_cold_mask[i] = 0u;
    __syncthreads();

    const int dm16 = lay_fut->router8.dm16;
    const bool use_i8 = (lay_fut->router8.q != nullptr && lay_fut->router8.dm != nullptr &&
                         (dm16 == 0 || dm16 == 1 || dm16 == 10));
    const uint16_t* ex_map = lay_fut->ex_map;
    const int T_clamped = (T > gx::cpumoe::kMaxT) ? gx::cpumoe::kMaxT : T;

    for (int t = 0; t < T_clamped; ++t) {
        if (use_i8) {
            if (mixed_q8 != nullptr) {
                const uint4* s4 = reinterpret_cast<const uint4*>(mixed_q8 + (size_t)t * kNsb);
                uint4* d4 = reinterpret_cast<uint4*>(sh_bq);
                constexpr int kBqU4 = (int)((sizeof(gxi::BlockQ8_1) * kNsb) >> 4);
                for (int i = tid; i < kBqU4; i += 256) d4[i] = s4[i];
            } else {
                const float* xt = mixed + (size_t)t * kEmb;
                for (int sb = wid; sb < kNsb; sb += 8) {
                    gxi::ibq_make_warp(xt + (sb << 5), sh_bq + sb, lane);
                }
            }
            __syncthreads();
        }

        for (int row = wid; row < kNE; row += 8) {
            float acc = 0.0f;
            if (use_i8) {
                const int8_t* wrow = lay_fut->router8.q + (int64_t)row * kEmb;
                if (dm16 == 10) {
                    const uint16_t* drow = reinterpret_cast<const uint16_t*>(lay_fut->router8.dm) + (int64_t)row * kNsb;
                    for (int sb = lane; sb < kNsb; sb += 32) {
                        const gxi::BlockQ8_1& bk = sh_bq[sb];
                        const uint4 w0 = *reinterpret_cast<const uint4*>(wrow + (sb << 5));
                        const uint4 w1 = *reinterpret_cast<const uint4*>(wrow + (sb << 5) + 16);
                        const uint4 q0 = *reinterpret_cast<const uint4*>(bk.qs);
                        const uint4 q1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
                        int s0 = gxi::sdot4((int)w0.x, (int)q0.x, 0);
                        s0 = gxi::sdot4((int)w0.y, (int)q0.y, s0);
                        s0 = gxi::sdot4((int)w0.z, (int)q0.z, s0);
                        s0 = gxi::sdot4((int)w0.w, (int)q0.w, s0);
                        s0 = gxi::sdot4((int)w1.x, (int)q1.x, s0);
                        s0 = gxi::sdot4((int)w1.y, (int)q1.y, s0);
                        s0 = gxi::sdot4((int)w1.z, (int)q1.z, s0);
                        s0 = gxi::sdot4((int)w1.w, (int)q1.w, s0);
                        acc = fmaf(gx::tp2::h2f(drow[sb]) * bk.d, (float)s0, acc);
                    }
                } else if (dm16 == 0) {
                    const float2* drow = lay_fut->router8.dm + (int64_t)row * kNsb;
                    for (int sb = lane; sb < kNsb; sb += 32) {
                        const gxi::BlockQ8_1& bk = sh_bq[sb];
                        const uint4 w0 = *reinterpret_cast<const uint4*>(wrow + (sb << 5));
                        const uint4 w1 = *reinterpret_cast<const uint4*>(wrow + (sb << 5) + 16);
                        const uint4 q0 = *reinterpret_cast<const uint4*>(bk.qs);
                        const uint4 q1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
                        int s0 = gxi::sdot4((int)w0.x, (int)q0.x, 0);
                        s0 = gxi::sdot4((int)w0.y, (int)q0.y, s0);
                        s0 = gxi::sdot4((int)w0.z, (int)q0.z, s0);
                        s0 = gxi::sdot4((int)w0.w, (int)q0.w, s0);
                        s0 = gxi::sdot4((int)w1.x, (int)q1.x, s0);
                        s0 = gxi::sdot4((int)w1.y, (int)q1.y, s0);
                        s0 = gxi::sdot4((int)w1.z, (int)q1.z, s0);
                        s0 = gxi::sdot4((int)w1.w, (int)q1.w, s0);
                        const float2 dm = drow[sb];
                        acc = fmaf(dm.x, bk.d * (float)s0, acc);
                        acc = fmaf(-dm.y, bk.d * (bk.sy0 + bk.sy1), acc);
                    }
                } else {
                    const float2* drow = lay_fut->router8.dm + (int64_t)row * (kNsb << 1);
                    for (int sb = lane; sb < kNsb; sb += 32) {
                        const gxi::BlockQ8_1& bk = sh_bq[sb];
                        const uint4 w0 = *reinterpret_cast<const uint4*>(wrow + (sb << 5));
                        const uint4 w1 = *reinterpret_cast<const uint4*>(wrow + (sb << 5) + 16);
                        const uint4 q0 = *reinterpret_cast<const uint4*>(bk.qs);
                        const uint4 q1 = *reinterpret_cast<const uint4*>(bk.qs + 16);
                        int s0 = gxi::sdot4((int)w0.x, (int)q0.x, 0);
                        s0 = gxi::sdot4((int)w0.y, (int)q0.y, s0);
                        s0 = gxi::sdot4((int)w0.z, (int)q0.z, s0);
                        s0 = gxi::sdot4((int)w0.w, (int)q0.w, s0);
                        int s1 = gxi::sdot4((int)w1.x, (int)q1.x, 0);
                        s1 = gxi::sdot4((int)w1.y, (int)q1.y, s1);
                        s1 = gxi::sdot4((int)w1.z, (int)q1.z, s1);
                        s1 = gxi::sdot4((int)w1.w, (int)q1.w, s1);
                        const float2 dm0 = drow[sb * 2 + 0];
                        const float2 dm1 = drow[sb * 2 + 1];
                        acc = fmaf(dm0.x, bk.d * (float)s0, acc);
                        acc = fmaf(-dm0.y, bk.d * bk.sy0, acc);
                        acc = fmaf(dm1.x, bk.d * (float)s1, acc);
                        acc = fmaf(-dm1.y, bk.d * bk.sy1, acc);
                    }
                }
            } else if (lay_fut->router != nullptr && mixed != nullptr) {
                const uint16_t* wrow = static_cast<const uint16_t*>(lay_fut->router) + (int64_t)row * kEmb;
                const float* xt = mixed + (size_t)t * kEmb;
                for (int i = lane; i < kEmb; i += 32) {
                    acc = fmaf(gx::tp2::bf2f(wrow[i]), xt[i], acc);
                }
            }
            acc = v03_warp_sum(acc);
            if (lane == 0) sh_lg[row] = acc;
        }
        __syncthreads();

        // Register-only 8-warp Top-K (compile-time unrolled kPerThr -> 0 AMDGPUPromoteAlloca!).
        const float kNegInf = -3.402823466e+38f;
        float v[kPerThr];
        int   idx[kPerThr];
#pragma unroll
        for (int p = 0; p < kPerThr; ++p) {
            const int ii = wid * (32 * kPerThr) + p * 32 + lane;
            idx[p] = ii;
            v[p] = (ii < kNE) ? sh_lg[ii] : kNegInf;
        }
        for (int k = 0; k < kTK; ++k) {
            float bv = v[0];
            int   bi = idx[0];
#pragma unroll
            for (int p = 1; p < kPerThr; ++p) {
                if (v[p] > bv || (v[p] == bv && idx[p] < bi)) { bv = v[p]; bi = idx[p]; }
            }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor(bv, s);
                const int   oi = __shfl_xor(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (lane == 0) {
                sh_topv[wid * kTK + k] = bv;
                sh_topi[wid * kTK + k] = bi;
            }
#pragma unroll
            for (int p = 0; p < kPerThr; ++p) {
                if (idx[p] == bi) v[p] = kNegInf;
            }
        }
        __syncthreads();

        if (tid == 0) {
            const int ncand = 8 * kTK;
            for (int k = 0; k < kTK; ++k) {
                float bv = kNegInf;
                int   bi = -1;
                int   bp = -1;
                for (int c = 0; c < ncand; ++c) {
                    const float cv = sh_topv[c];
                    const int   ci = sh_topi[c];
                    if (cv > bv || (cv == bv && ci < bi)) { bv = cv; bi = ci; bp = c; }
                }
                if (bp >= 0 && bi >= 0 && bi < kNE) {
                    sh_topv[bp] = kNegInf;
                    int er = 0, li = bi;
                    if constexpr (Spec::kTP > 1) {
                        if (ex_map != nullptr) {
                            const uint16_t mp = ex_map[bi];
                            er = (int)(mp & 1u);
                            li = (int)(mp >> 1);
                        } else {
                            er = bi & 1;
                            li = bi >> 1;
                        }
                    }
                    if (er == rank && li >= 0 && li < kLE && ex_loc[li] < 0) {
                        sh_cold_mask[li] |= (1u << t);
                    }
                }
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        int nc = 0;
        for (int li = 0; li < kLE && nc < kMaxC; ++li) {
            const uint32_t m = sh_cold_mask[li];
            if (m != 0u) {
                const int s = ex_loc[li];
                if (s < 0) {
                    sh_hs_out[nc]  = ~s;
                    sh_li_out[nc]  = (uint16_t)li;
                    sh_msk_out[nc] = m;
                    ++nc;
                }
            }
        }
        sh_ncold = nc;
        if (nc > 0) {
            const uint32_t next_ep = ring->v03_look.look_gpu_seq + 1u;
            ring->v03_look.look_gpu_seq = next_ep;
            sh_ep   = next_ep;
            sh_slot = next_ep & (kV03LookSlots - 1u);
        }
    }
    __syncthreads();
    const int nc = sh_ncold;
    if (nc <= 0) return;

    V03LookEntry& dst = ring->v03_look.ring[sh_slot];
    if (tid < nc) {
        dst.cold_hs[tid]   = sh_hs_out[tid];
        dst.cold_li[tid]   = sh_li_out[tid];
        dst.cold_mask[tid] = sh_msk_out[tid];
    }
    if (tid == 0) {
        dst.src_layer = (uint32_t)src_L;
        dst.dst_layer = (uint32_t)dst_L;
        dst.T         = (uint32_t)T_clamped;
        dst.ncold     = (uint32_t)nc;
        dst.epoch     = sh_ep;
    }
    // MANDATORY wavefront system-scope release fence BEFORE __syncthreads() + doorbell publish!
    v03_sys_rel_fence();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&ring->v03_look.look_pub_epoch, sh_ep,
                           __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// --------------------------------------------------------------------------------------------
// Tier-4 GPU Completion Signal (1 warp, called after launch_t4_moe updates ring->cold_out)
// --------------------------------------------------------------------------------------------
__global__ void __launch_bounds__(32, 1)
k_v03_t4_signal_done(gx::cpumoe::CpuMoeDev D) {
    GX_KACQ();
    if (threadIdx.x != 0 || !D.ring || !D.pending_ep) return;
    const uint32_t ep = *D.pending_ep;
    if (ep == 0u) return;
    v03_sys_rel_fence();
    __hip_atomic_store(&D.ring->v03_look.t4_done_ep, ep,
                       __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// --------------------------------------------------------------------------------------------
// T=1 Early FP32 P2P Tier-1 Exchange & Fused Wait + 0-ULP Cold Fold + HC Write-Back (1 launch!)
// --------------------------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_v03_early_ar_t1_s(gx::tp2::Args P, const float* __restrict__ mine, float* __restrict__ peer_dst,
                    int local_cpu_on, int local_has_t4) {
    GX_KACQ();
    if constexpr (Spec::kTP <= 1) {
        (void)P; (void)mine; (void)peer_dst; (void)local_cpu_on; (void)local_has_t4;
        return;
    } else {
        const int bid = (int)blockIdx.x;
        const int nb  = (int)gridDim.x;
        if (bid >= gx::tp2::kArMaxBlocks) return;
        gx::cpumoe::CpuMoeRing* R = P.cpu_moe.ring;
        auto* Rp = R ? static_cast<gx::cpumoe::CpuMoeRing*>(R->v03_look.peer_ring) : nullptr;
        if (!R || !Rp) return;

        const int round = P.ar_round[bid];
        const int slot  = round % gx::tp2::kArRing;
        const int want  = round + 1;
        const int fidx  = slot * gx::tp2::kArFlagPerSlot + bid * gx::tp2::kArFlagLine;
        const int nq    = Spec::kEmbd >> 2;
        const int chunk = (nq + nb - 1) / nb;
        const int u0    = bid * chunk;
        const int u1    = (u0 + chunk < nq) ? (u0 + chunk) : nq;

        float4* mb4 = reinterpret_cast<float4*>(P.inbox_self + (size_t)slot * Spec::kEmbd);
        for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x) {
            mb4[u] = reinterpret_cast<const float4*>(mine)[u];
        }
        if (bid == 0 && threadIdx.x == 0) {
            const uint32_t my_ep = (local_cpu_on && P.cpu_moe.pending_ep) ? *P.cpu_moe.pending_ep : 0u;
            const uint32_t my_t4 = (my_ep != 0u && local_has_t4) ? 1u : 0u;
            R->v03_look.ar_meta[slot] = ((uint64_t)my_t4 << 32) | (uint64_t)my_ep;
            R->v03_look.cur_my_ep     = my_ep;
            R->v03_look.cur_my_t4     = my_t4;
        }
        v03_sys_rel_fence();
        __syncthreads();

        if (threadIdx.x == 0) {
            __hip_atomic_store((int*)&P.flag_self[fidx], want, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            const long long t0 = wall_clock64();
            int timed_out = 0;
            // GUARDRAILS §1.4 & §1.6: relaxed spin + s_sleep(1) + single post-wait acquire.
            while (__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < want) {
                __builtin_amdgcn_s_sleep(1);
                if (gx::tp2::spin_expired(t0, gx::tp2::kSpinLimit)) {
                    *P.errflag = 1;
                    timed_out = 1;
                    break;
                }
            }
            if (!timed_out) {
                (void)__hip_atomic_load((int*)&P.flag_peer[fidx], __ATOMIC_ACQUIRE,
                                        __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        __syncthreads();
        if (*P.errflag) return;
        v03_sys_acq_fence();

        const float4* pb4 = reinterpret_cast<const float4*>(P.inbox_peer + (size_t)slot * Spec::kEmbd);
        for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x) {
            reinterpret_cast<float4*>(peer_dst)[u] = pb4[u];
        }
        if (bid == 0 && threadIdx.x == 0) {
            const uint64_t pmeta = Rp->v03_look.ar_meta[slot];
            R->v03_look.cur_peer_ep = (uint32_t)(pmeta & 0xFFFFFFFFull);
            R->v03_look.cur_peer_t4 = (uint32_t)(pmeta >> 32);
            v03_sys_rel_fence();
        }
        __syncthreads();
        if (threadIdx.x == 0) P.ar_round[bid] = want;
    }
}

// Fused 1-block Wait + 0-ULP FP32 Cold Fold + HC Write-Back for T=1 (replaces 2 launches with 1!).
template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_v03_early_ar_wait_fold_hcw_s(gx::tp2::Args P, const float* __restrict__ peer_t1,
                               int local_t4_already_done, int do_hcw) {
    GX_KACQ();
    if constexpr (Spec::kTP <= 1) {
        (void)P; (void)peer_t1; (void)local_t4_already_done; (void)do_hcw;
        return;
    } else {
        if (*P.errflag) return;
        gx::cpumoe::CpuMoeRing* R = P.cpu_moe.ring;
        if (!R) return;
        auto* Rp = static_cast<gx::cpumoe::CpuMoeRing*>(R->v03_look.peer_ring);

        __shared__ uint32_t sh_my_ep;
        __shared__ uint32_t sh_peer_ep;
        __shared__ int      sh_abort;
        __shared__ float    sh_sc[Spec::kHc];

        const int tid = (int)threadIdx.x;
        if (tid == 0) {
            const uint32_t my_ep   = R->v03_look.cur_my_ep;
            const uint32_t peer_ep = R->v03_look.cur_peer_ep;
            const uint32_t peer_t4 = R->v03_look.cur_peer_t4;
            sh_my_ep   = my_ep;
            sh_peer_ep = peer_ep;
            sh_abort   = 0;
            const long long lim = (long long)(P.cpu_moe.timeout_us > 0 ? P.cpu_moe.timeout_us : 500000) * 100ll;
            if (my_ep != 0u && !local_t4_already_done) {
                const long long t0 = wall_clock64();
                while (__hip_atomic_load(&R->ack_epoch, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_SYSTEM) < my_ep) {
                    __builtin_amdgcn_s_sleep(1);
                    if ((long long)(wall_clock64() - t0) > lim) {
                        *P.errflag = 1;
                        if (P.cpu_moe.pending_ep) *P.cpu_moe.pending_ep = 0u;
                        sh_abort = 1;
                        break;
                    }
                }
                if (!sh_abort) {
                    (void)__hip_atomic_load(&R->ack_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            if (!sh_abort && peer_ep != 0u && Rp != nullptr) {
                uint32_t* target = peer_t4 ? &Rp->v03_look.t4_done_ep : &Rp->ack_epoch;
                const long long t0 = wall_clock64();
                while (__hip_atomic_load(target, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_SYSTEM) < peer_ep) {
                    __builtin_amdgcn_s_sleep(1);
                    if ((long long)(wall_clock64() - t0) > lim) {
                        *P.errflag = 1;
                        sh_abort = 1;
                        break;
                    }
                }
                if (!sh_abort) {
                    (void)__hip_atomic_load(target, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
        if (do_hcw && tid < Spec::kHc) {
            sh_sc[tid] = gx::tp2::sigm_f(P.inject[tid] * (1.0f / (float)Spec::kHc));
        }
        __syncthreads();
        if (sh_abort) return;
        v03_sys_acq_fence();

        const uint32_t my_ep   = sh_my_ep;
        const uint32_t peer_ep = sh_peer_ep;
        constexpr int kQpt = Spec::kEmbd >> 2;
        for (int u = tid; u < kQpt; u += 256) {
            float4 r_self = reinterpret_cast<const float4*>(P.block_out)[u];
            if (my_ep != 0u) {
                const uint4 c0 = gx::gx_ld_nt_u4<true>(R->cold_out[0] + (u << 2));
                r_self.x += __uint_as_float(c0.x);
                r_self.y += __uint_as_float(c0.y);
                r_self.z += __uint_as_float(c0.z);
                r_self.w += __uint_as_float(c0.w);
            }
            float4 r_peer = reinterpret_cast<const float4*>(peer_t1)[u];
            if (peer_ep != 0u && Rp != nullptr) {
                const uint4 c1 = gx::gx_ld_nt_u4<true>(Rp->cold_out[0] + (u << 2));
                r_peer.x += __uint_as_float(c1.x);
                r_peer.y += __uint_as_float(c1.y);
                r_peer.z += __uint_as_float(c1.z);
                r_peer.w += __uint_as_float(c1.w);
            }
            float4 fv;
            fv.x = r_self.x + r_peer.x;
            fv.y = r_self.y + r_peer.y;
            fv.z = r_self.z + r_peer.z;
            fv.w = r_self.w + r_peer.w;
            reinterpret_cast<float4*>(P.block_out)[u] = fv;
            if (do_hcw) {
                const int d = u << 2;
                const float r2x = fv.x * 2.0f, r2y = fv.y * 2.0f, r2z = fv.z * 2.0f, r2w = fv.w * 2.0f;
#pragma unroll
                for (int c = 0; c < Spec::kHc; ++c) {
                    const float sc = sh_sc[c];
                    float4* rp = reinterpret_cast<float4*>(P.R + (size_t)c * Spec::kEmbd + d);
                    float4 hv = *rp;
                    hv.x += r2x * sc; hv.y += r2y * sc; hv.z += r2z * sc; hv.w += r2w * sc;
                    *rp = hv;
                }
            }
        }
    }
}

template <typename Spec>
static inline bool early_ar_eligible_t1(const gx::tp2::Args& P, const gx::tp2::LayerAddr& A,
                                        bool fuse_ar, int L_idx) noexcept {
    if constexpr (Spec::kTP <= 1) {
        (void)P; (void)A; (void)fuse_ar; (void)L_idx;
        return false;
    } else {
        if (!moe_look_enabled() || !moe_look_early_ar_enabled()) return false;
        if (!fuse_ar || !P.cpu_moe.ring || L_idx < 0 || L_idx >= Spec::kLayers) return false;
        if (((gx::tp2::t2_mask() & 17) != 17) || !A.shg8.q || !A.shu8.q || !A.shd8.q ||
            A.shg8.dm16 == 12 || A.shu8.dm16 == 12 || A.shd8.dm16 == 12 || std::getenv("GX_NOFUSESHEXP")) {
            return false;
        }
        if (P.ar_bf16 || P.ar_prof || P.cpu_moe.ring->v03_look.peer_ring == nullptr) return false;
        const auto* R  = P.cpu_moe.ring;
        const auto* Rp = static_cast<const gx::cpumoe::CpuMoeRing*>(R->v03_look.peer_ring);
        if (!early_ar_allowed_for_t4(R->t4_layer_mask, Rp ? Rp->t4_layer_mask : 0ull,
                                     L_idx, early_ar_t4_mode())) {
            return false;
        }
        return true;
    }
}

template <typename Spec>
static inline void launch_lookahead_horizon(const gx::tp2::Args& P, const float* mixed,
                                            const gxi::BlockQ8_1* mixed_q8, int T, int L_idx,
                                            hipStream_t s) {
    if (!P.cpu_moe.ring || !P.lay || L_idx < 0) return;
    // Zero GPU lookahead router overhead when no cold tier actively consumes lookahead hints!
    if (__atomic_load_n(&P.cpu_moe.ring->v03_look.look_router_active, __ATOMIC_RELAXED) == 0u) return;
    const uint64_t lmask = P.cpu_moe.ring->v03_look.look_layer_mask & P.cpu_moe_layer_mask;
    if (lmask == 0ull) return;
    const int max_d = moe_look_horizon();
    for (int d = 2; d <= max_d; ++d) {
        const int L_fut = L_idx + d;
        if (L_fut >= Spec::kLayers) break;
        if (((lmask >> L_fut) & 1ull) == 0ull) continue;
        k_v03_moe_lookahead_router<Spec><<<1, 256, 0, s>>>(
            P.cpu_moe.ring, P.lay + d, mixed, mixed_q8, T, P.rank, L_idx, L_fut);
    }
}

template <typename Spec>
static inline bool run_early_ar_and_lookahead_t1(const gx::tp2::Args& P, const gx::tp2::LayerAddr& A,
                                                 int L_idx, bool cpu_moe_on, bool use_xq8,
                                                 hipStream_t s) {
    if constexpr (Spec::kTP <= 1) {
        (void)P; (void)A; (void)L_idx; (void)cpu_moe_on; (void)use_xq8; (void)s;
        return false;
    } else {
        const bool has_t4 = cpu_moe_on && gx::tp2::nvme_moe_layer_on(P, L_idx);
        const int nb   = gx::tp2::ar_launch_blk(false);
        const int raw_thr = gx::tp2::ar_launch_thr(false);
        const int nthr = (raw_thr > 256) ? 256 : raw_thr;
        k_v03_early_ar_t1_s<Spec><<<nb, nthr, 0, s>>>(
            P, P.block_out, P.sh_out, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0);
        launch_lookahead_horizon<Spec>(
            P, P.mixed, use_xq8 ? static_cast<const gxi::BlockQ8_1*>(P.x_q8) : nullptr, 1, L_idx, s);

        if (has_t4) {
            gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(P.cpu_moe, P.errflag);
            auto* cr = P.cpu_moe.ring;
            gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                       cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                       P.cpu_moe.pending_ep, P.mixed, cr->cold_out[0], 1, s);
            k_v03_t4_signal_done<<<1, 32, 0, s>>>(P.cpu_moe);
        }

        const int do_hcw = (gx::tp2::t2_mask() & 1) ? 1 : 0;
        k_v03_early_ar_wait_fold_hcw_s<Spec><<<1, 256, 0, s>>>(
            P, P.sh_out, has_t4 ? 1 : 0, do_hcw);
        return true;
    }
}

}  // namespace v03_moe
}  // namespace gx

#endif  // __HIPCC__
#endif  // GX_V03_MOE_LOOKAHEAD_GPU_T1

// ============================================================================================
// SECTION 3: GPU DEVICE KERNELS — BATCHED T=2..16 (Included from src/kernels/tp2_batch.hip)
// ============================================================================================
#if defined(GX_V03_MOE_LOOKAHEAD_GPU_BATCH) && !defined(GX_V03_MOE_LOOKAHEAD_GPU_BATCH_INCLUDED)
#define GX_V03_MOE_LOOKAHEAD_GPU_BATCH_INCLUDED

#if defined(__HIPCC__)

namespace gx {
namespace v03_moe {

static __device__ __forceinline__ float v03_warp_sum16(float v) {
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 1, 32);
    return v;
}

// Fused 0-ULP Bit-Exact `sh_down + down_part fold + Early FP32 P2P Tier-1 Exchange`
// Mirrors `s50_fast::k_gemv_comb_ar_2d_s50<Spec, TB, false, false, SH_DM>` (SH_DM=8 IQ4_NL / 10 Q8_0)
// instruction-for-instruction so Tier-1 partial `t1_self` is 0-ULP BIT-EXACT to v0.2.1 baseline,
// while running COMPLETELY OVERLAPPED behind CPU/Tier-2/Tier-4 cold-MoE execution!
// Writes `t1_self` to `block_out_t` and exchanges `t1_peer` into dead `peer_dst_t` (`S.routed`, 0 B extra VRAM).
template <typename Spec, int TB, int SH_DM>
__global__ void __launch_bounds__(128, 6)
k_v03_comb_early_ar_2d(gx::tp2::Args P, const void* __restrict__ Wq, const void* __restrict__ Wdm,
                       const float* __restrict__ x_fp32,
                       const float* __restrict__ down_part,
                       const float* __restrict__ lw, const int* __restrict__ nl,
                       const float* __restrict__ shg,
                       float* __restrict__ block_out_t,
                       float* __restrict__ peer_dst_t,
                       int64_t xstride, int ng, int64_t ar_batch_stride, int ar_slots_b,
                       int local_cpu_on, int local_has_t4) {
    GX_KACQ();
    if constexpr (Spec::kTP <= 1) {
        (void)P; (void)Wq; (void)Wdm; (void)x_fp32; (void)down_part; (void)lw; (void)nl;
        (void)shg; (void)block_out_t; (void)peer_dst_t; (void)xstride; (void)ng;
        (void)ar_batch_stride; (void)ar_slots_b; (void)local_cpu_on; (void)local_has_t4;
        return;
    } else {
        static constexpr int kEmbd     = Spec::kEmbd;
        static constexpr int kTopK     = Spec::kTopK;
        static constexpr int kShLoc    = Spec::kFfn;
        static constexpr int kShBlocks = kShLoc >> 5;
        static constexpr float kShScale = 0.5f;
        static constexpr int kRowF4    = kEmbd >> 2;
        static_assert(Spec::kTP > 1 && (Spec::kFfn % 32) == 0 && Spec::kFfn <= 640 &&
                      Spec::kArBlocks * 8 == kEmbd && kTopK <= 16 && TB <= 16 &&
                      (SH_DM == 8 || SH_DM == 10),
                      "k_v03_comb_early_ar_2d geometry");

        __shared__ __align__(16) gxi::BlockQ8_1 bq_lds[TB * kShBlocks];
        __shared__ float    sh_w[TB][8];
        __shared__ unsigned sh_cur;
        __shared__ int      sh_last;
        __shared__ int      sh_abort;

        const int tid  = (int)threadIdx.x;
        const int wid  = tid >> 5;
        const int lane = tid & 31;
        const int bid  = (int)blockIdx.x;

        for (int idx = wid; idx < TB * kShBlocks; idx += 4) {
            const int t = idx / kShBlocks;
            const int b = idx - t * kShBlocks;
            gxi::ibq_make_warp(x_fp32 + (size_t)t * (size_t)xstride + (b << 5), bq_lds + idx, lane);
        }
        __syncthreads();

        const int hw      = lane >> 4;
        const int hl      = lane & 15;
        const int hw_base = hw << 4;
        const int r_loc   = wid * 2 + hw;
        const int row     = bid * 8 + r_loc;

        if constexpr (SH_DM == 10) {
            static constexpr int kQ8Groups = kShBlocks << 1;
            static constexpr int kTailG    = (kQ8Groups > 32) ? (kQ8Groups - 32) : 0;
            const int8_t*   wrow = (const int8_t*)Wq + (int64_t)row * Spec::kFfn;
            const uint16_t* drow = (const uint16_t*)Wdm + (int64_t)row * (Spec::kFfn >> 5);
            const int b0  = hl >> 1;
            const int off = (hl & 1) << 4;
            const uint4    w0  = gx::gx_ld_nt_u4<true>(wrow + (hl << 4));
            const uint16_t dh0 = drow[b0];
            const uint4    w1  = gx::gx_ld_nt_u4<true>(wrow + ((hl + 16) << 4));
            const uint16_t dh1 = drow[(hl + 16) >> 1];
            uint4    w2{};
            uint16_t dh2 = 0;
            if constexpr (kTailG > 0) {
                if (hl < kTailG) {
                    w2  = gx::gx_ld_nt_u4<true>(wrow + ((hl + 32) << 4));
                    dh2 = drow[(hl + 32) >> 1];
                }
            }
            const float d0 = gx::tp2::h2f(dh0);
            const float d1 = gx::tp2::h2f(dh1);
            const float d2 = (kTailG > 0 && hl < kTailG) ? gx::tp2::h2f(dh2) : 0.0f;

#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk0 = bq_lds[t * kShBlocks + b0];
                const uint4 qx0 = *(const uint4*)(bk0.qs + off);
                int i0 = gxi::sdot4((int)w0.x, (int)qx0.x, 0);
                i0 = gxi::sdot4((int)w0.y, (int)qx0.y, i0);
                i0 = gxi::sdot4((int)w0.z, (int)qx0.z, i0);
                i0 = gxi::sdot4((int)w0.w, (int)qx0.w, i0);
                float p0 = fmaf(d0 * bk0.d, (float)i0, 0.0f);
                if constexpr (kTailG > 0) {
                    if (hl < kTailG) {
                        const gxi::BlockQ8_1& bk2 = bq_lds[t * kShBlocks + ((hl + 32) >> 1)];
                        const uint4 qx2 = *(const uint4*)(bk2.qs + off);
                        int i2 = gxi::sdot4((int)w2.x, (int)qx2.x, 0);
                        i2 = gxi::sdot4((int)w2.y, (int)qx2.y, i2);
                        i2 = gxi::sdot4((int)w2.z, (int)qx2.z, i2);
                        i2 = gxi::sdot4((int)w2.w, (int)qx2.w, i2);
                        p0 = fmaf(d2 * bk2.d, (float)i2, p0);
                    }
                }
                const gxi::BlockQ8_1& bk1 = bq_lds[t * kShBlocks + ((hl + 16) >> 1)];
                const uint4 qx1 = *(const uint4*)(bk1.qs + off);
                int i1 = gxi::sdot4((int)w1.x, (int)qx1.x, 0);
                i1 = gxi::sdot4((int)w1.y, (int)qx1.y, i1);
                i1 = gxi::sdot4((int)w1.z, (int)qx1.z, i1);
                i1 = gxi::sdot4((int)w1.w, (int)qx1.w, i1);
                float sh_part;
                if constexpr (kTailG > 0) {
                    float p1 = fmaf(d1 * bk1.d, (float)i1, 0.0f);
                    asm volatile("" : "+v"(p1));
                    sh_part = p0 + p1;
                } else {
                    sh_part = p0 + fmaf(d1 * bk1.d, (float)i1, 0.0f);
                }
                const float sh_acc = v03_warp_sum16(sh_part);

                const int n = nl[t];
                float w_hl = 0.0f, dp_hl = 0.0f;
                if (hl < n) {
                    w_hl = lw[t * kTopK + hl];
                    if (w_hl != 0.0f) dp_hl = down_part[((size_t)t * kTopK + hl) * kEmbd + row];
                }
                float racc = 0.0f;
                for (int j = 0; j < n; ++j) {
                    const float wj  = __shfl(w_hl,  hw_base + j, 32);
                    const float dpj = __shfl(dp_hl, hw_base + j, 32);
                    if (hl == 0 && wj != 0.0f) racc = fmaf(wj, dpj, racc);
                }
                if (hl == 0) {
                    sh_w[t][r_loc] = racc + (kShScale * shg[t]) * sh_acc;
                }
            }
        } else {
            // SH_DM == 8 (Compact IQ4_NL SoA: 16 B/blk + f16 d, 0-ULP bit-identical to k_gemv_comb_ar_2d_s50)
            const uint8_t*  wrow = (const uint8_t*)Wq + (int64_t)row * (kShLoc >> 1);
            const uint16_t* drow = (const uint16_t*)Wdm + (int64_t)row * kShBlocks;
            const uint4 v0 = gx::gx_ld_nt_u4<true>(wrow + (hl << 4));
            const float d0 = gx::tp2::h2f(gx::gx_ld_nt_u16<true>(drow + hl));
            int w0[8];
            gxi::decode_iq4_32(v0, w0);
            float d1 = 0.0f;
            int w1[8] = {0, 0, 0, 0, 0, 0, 0, 0};
            const bool has_hi = (kShBlocks > 16) && (hl + 16 < kShBlocks);
            if constexpr (kShBlocks > 16) {
                if (has_hi) {
                    const uint4 v1 = gx::gx_ld_nt_u4<true>(wrow + ((hl + 16) << 4));
                    d1 = gx::tp2::h2f(gx::gx_ld_nt_u16<true>(drow + hl + 16));
                    gxi::decode_iq4_32(v1, w1);
                }
            }

#pragma unroll
            for (int t = 0; t < TB; ++t) {
                const gxi::BlockQ8_1& bk0 = bq_lds[t * kShBlocks + hl];
                const uint4 qx0 = *(const uint4*)(bk0.qs + 0);
                const uint4 qx1 = *(const uint4*)(bk0.qs + 16);
                int i0 = gxi::sdot4(w0[0], (int)qx0.x, 0);
                i0 = gxi::sdot4(w0[1], (int)qx0.y, i0);
                i0 = gxi::sdot4(w0[2], (int)qx0.z, i0);
                i0 = gxi::sdot4(w0[3], (int)qx0.w, i0);
                i0 = gxi::sdot4(w0[4], (int)qx1.x, i0);
                i0 = gxi::sdot4(w0[5], (int)qx1.y, i0);
                i0 = gxi::sdot4(w0[6], (int)qx1.z, i0);
                i0 = gxi::sdot4(w0[7], (int)qx1.w, i0);
                float sh_part = fmaf(d0 * bk0.d, (float)i0, 0.0f);
                if constexpr (kShBlocks > 16) {
                    if (has_hi) {
                        const gxi::BlockQ8_1& bk1 = bq_lds[t * kShBlocks + (hl + 16)];
                        const uint4 qy0 = *(const uint4*)(bk1.qs + 0);
                        const uint4 qy1 = *(const uint4*)(bk1.qs + 16);
                        int i1 = gxi::sdot4(w1[0], (int)qy0.x, 0);
                        i1 = gxi::sdot4(w1[1], (int)qy0.y, i1);
                        i1 = gxi::sdot4(w1[2], (int)qy0.z, i1);
                        i1 = gxi::sdot4(w1[3], (int)qy0.w, i1);
                        i1 = gxi::sdot4(w1[4], (int)qy1.x, i1);
                        i1 = gxi::sdot4(w1[5], (int)qy1.y, i1);
                        i1 = gxi::sdot4(w1[6], (int)qy1.z, i1);
                        i1 = gxi::sdot4(w1[7], (int)qy1.w, i1);
                        float p1 = fmaf(d1 * bk1.d, (float)i1, 0.0f);
                        asm volatile("" : "+v"(p1));
                        sh_part = sh_part + p1;
                    }
                }
                const float sh_acc = v03_warp_sum16(sh_part);

                const int n = nl[t];
                float w_hl = 0.0f, dp_hl = 0.0f;
                if (hl < n) {
                    w_hl = lw[t * kTopK + hl];
                    if (w_hl != 0.0f) dp_hl = down_part[((size_t)t * kTopK + hl) * kEmbd + row];
                }
                float racc = 0.0f;
                for (int j = 0; j < n; ++j) {
                    const float wj  = __shfl(w_hl,  hw_base + j, 32);
                    const float dpj = __shfl(dp_hl, hw_base + j, 32);
                    if (hl == 0 && wj != 0.0f) racc = fmaf(wj, dpj, racc);
                }
                if (hl == 0) {
                    sh_w[t][r_loc] = racc + (kShScale * shg[t]) * sh_acc;
                }
            }
        }

        // Write Tier-1 local partial `t1_self` into block_out_t (exact float4 layout).
        __syncthreads();
        if (tid < 2 * TB) {
            const int t    = tid >> 1;
            const int half = tid & 1;
            const int u    = bid * 2 + half;
            float4 fv;
            fv.x = sh_w[t][half * 4 + 0];
            fv.y = sh_w[t][half * 4 + 1];
            fv.z = sh_w[t][half * 4 + 2];
            fv.w = sh_w[t][half * 4 + 3];
            ((float4*)(block_out_t + (size_t)t * kEmbd))[u] = fv;
        }
        if (wid == 0) __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        __syncthreads();

        // Winning-Block-Only Early FP32 P2P Tier-1 Exchange over coherent pinned-host ring!
        const int kGrpBlks = (ng == 16) ? (Spec::kArBlocks >> 4) : (Spec::kArBlocks >> 2);
        const int kGrpF4   = (ng == 16) ? (kRowF4 >> 4)          : (kRowF4 >> 2);
        const int grp      = bid / kGrpBlks;
        if (tid == 0) {
            const unsigned prev = __hip_atomic_fetch_add(
                &P.ar_grp_done[grp], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT);
            if (prev == (unsigned)(kGrpBlks - 1)) {
                __hip_atomic_store(&P.ar_grp_done[grp], 0u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                sh_last  = 1;
                sh_cur   = P.bar_seq[grp];
                sh_abort = 0;
            } else {
                sh_last = 0;
            }
        }
        __syncthreads();
        if (!sh_last) return;
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");

        gx::cpumoe::CpuMoeRing* R = P.cpu_moe.ring;
        auto* Rp = R ? static_cast<gx::cpumoe::CpuMoeRing*>(R->v03_look.peer_ring) : nullptr;
        if (!R || !Rp) return;

        const unsigned cur      = sh_cur;
        const int      slot     = (int)(cur & (unsigned)(ar_slots_b - 1));
        const unsigned seq      = cur + 1u;
        const int      fidx     = slot * gx::tp2::kArFlagPerSlot + grp * gx::tp2::kArFlagLine;
        const int      grp_u0   = grp * kGrpF4;
        const int      total_f4 = TB * kGrpF4;

        float4* sb4 = (float4*)(P.binbox_self + (size_t)slot * (size_t)ar_batch_stride);
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int t = idx / kGrpF4;
            const int j = idx - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            sb4[u] = ((const float4*)block_out_t)[u];
        }
        if (grp == 0 && tid == 0) {
            const uint32_t my_ep = (local_cpu_on && P.cpu_moe.pending_ep) ? *P.cpu_moe.pending_ep : 0u;
            const uint32_t my_t4 = (my_ep != 0u && local_has_t4) ? 1u : 0u;
            R->v03_look.ar_meta[slot] = ((uint64_t)my_t4 << 32) | (uint64_t)my_ep;
            R->v03_look.cur_my_ep     = my_ep;
            R->v03_look.cur_my_t4     = my_t4;
        }
        if ((wid << 5) < total_f4 || (grp == 0 && wid == 0)) v03_sys_rel_fence();
        __syncthreads();

        if (tid == 0) {
            __hip_atomic_store((unsigned*)&P.bflag_self[fidx], seq, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            const long long t0 = wall_clock64();
            while (__hip_atomic_load((unsigned*)&P.bflag_peer[fidx], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
                __builtin_amdgcn_s_sleep(1);
                if (gx::tp2::spin_expired(t0, gx::tp2::kSpinLimit)) {
                    *P.errflag = 1;
                    sh_abort = 1;
                    break;
                }
            }
            if (!sh_abort) {
                (void)__hip_atomic_load((unsigned*)&P.bflag_peer[fidx], __ATOMIC_ACQUIRE,
                                        __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        __syncthreads();
        if (sh_abort) return;
        v03_sys_acq_fence();

        const float4* pb4 = (const float4*)(P.binbox_peer + (size_t)slot * (size_t)ar_batch_stride);
        for (int idx = tid; idx < total_f4; idx += 128) {
            const int t = idx / kGrpF4;
            const int j = idx - t * kGrpF4;
            const int u = t * kRowF4 + grp_u0 + j;
            ((float4*)peer_dst_t)[u] = pb4[u];
        }
        if (grp == 0 && tid == 0) {
            const uint64_t pmeta = Rp->v03_look.ar_meta[slot];
            R->v03_look.cur_peer_ep = (uint32_t)(pmeta & 0xFFFFFFFFull);
            R->v03_look.cur_peer_t4 = (uint32_t)(pmeta >> 32);
            v03_sys_rel_fence();
        }
        __syncthreads();
        if (tid == 0) P.bar_seq[grp] = seq;
    }
}

// Batched Early FP32 P2P Tier-1 Exchange (non-deferred routed_in_dp==false path: QFN Q2_0 & 35B TP=2)
template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_v03_early_ar_t1_b(gx::tp2::Args P, const float* __restrict__ mine, float* __restrict__ peer_dst,
                    int T, int local_cpu_on, int local_has_t4) {
    GX_KACQ();
    if constexpr (Spec::kTP <= 1) {
        (void)P; (void)mine; (void)peer_dst; (void)T; (void)local_cpu_on; (void)local_has_t4;
        return;
    } else {
        const int bid = (int)blockIdx.x;
        const int nb  = (int)gridDim.x;
        if (bid >= gx::tp2::kArMaxBlocks) return;
        gx::cpumoe::CpuMoeRing* R = P.cpu_moe.ring;
        auto* Rp = R ? static_cast<gx::cpumoe::CpuMoeRing*>(R->v03_look.peer_ring) : nullptr;
        if (!R || !Rp) return;

        const unsigned cur  = P.bar_seq[bid];
        const int      slot = (int)(cur & (unsigned)(gx::tp2::kArSlotsB - 1));
        const unsigned seq  = cur + 1u;
        const int      fidx = slot * gx::tp2::kArFlagPerSlot + bid * gx::tp2::kArFlagLine;
        const int      nq   = (T * Spec::kEmbd) >> 2;
        const int      chunk = (nq + nb - 1) / nb;
        const int      u0   = bid * chunk;
        const int      u1   = (u0 + chunk < nq) ? (u0 + chunk) : nq;

        float4* sb4 = reinterpret_cast<float4*>(P.binbox_self + (size_t)slot * gx::tp2::kArBatchStride);
        for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x) {
            sb4[u] = reinterpret_cast<const float4*>(mine)[u];
        }
        if (bid == 0 && threadIdx.x == 0) {
            const uint32_t my_ep = (local_cpu_on && P.cpu_moe.pending_ep) ? *P.cpu_moe.pending_ep : 0u;
            const uint32_t my_t4 = (my_ep != 0u && local_has_t4) ? 1u : 0u;
            R->v03_look.ar_meta[slot] = ((uint64_t)my_t4 << 32) | (uint64_t)my_ep;
            R->v03_look.cur_my_ep     = my_ep;
            R->v03_look.cur_my_t4     = my_t4;
        }
        // MANDATORY wavefront system-scope release fence BEFORE __syncthreads() + flag release!
        v03_sys_rel_fence();
        __syncthreads();

        if (threadIdx.x == 0) {
            __hip_atomic_store((unsigned*)&P.bflag_self[fidx], seq, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            const long long t0 = wall_clock64();
            int timed_out = 0;
            while (__hip_atomic_load((unsigned*)&P.bflag_peer[fidx], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
                __builtin_amdgcn_s_sleep(1);
                if (gx::tp2::spin_expired(t0, gx::tp2::kSpinLimit)) {
                    *P.errflag = 1;
                    timed_out = 1;
                    break;
                }
            }
            if (!timed_out) {
                (void)__hip_atomic_load((unsigned*)&P.bflag_peer[fidx], __ATOMIC_ACQUIRE,
                                        __HIP_MEMORY_SCOPE_SYSTEM);
            }
        }
        __syncthreads();
        if (*P.errflag) return;
        v03_sys_acq_fence();

        const float4* pb4 = reinterpret_cast<const float4*>(P.binbox_peer + (size_t)slot * gx::tp2::kArBatchStride);
        for (int u = u0 + (int)threadIdx.x; u < u1; u += (int)blockDim.x) {
            reinterpret_cast<float4*>(peer_dst)[u] = pb4[u];
        }
        if (bid == 0 && threadIdx.x == 0) {
            const uint64_t pmeta = Rp->v03_look.ar_meta[slot];
            R->v03_look.cur_peer_ep = (uint32_t)(pmeta & 0xFFFFFFFFull);
            R->v03_look.cur_peer_t4 = (uint32_t)(pmeta >> 32);
            v03_sys_rel_fence();
        }
        __syncthreads();
        if (threadIdx.x == 0) P.bar_seq[bid] = seq;
    }
}

// Fused Batched Wait + 0-ULP FP32 Cold Fold + HC Write-Back (1 launch, <<<T, 256>>>, 0 grid barriers!):
// Computes fl(fl(t1_self + cold_self) + fl(t1_peer + cold_peer)) -> exact 0-ULP vs k_gemv_comb_ar_2d_s50 & k_ar_b!
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v03_early_ar_wait_fold_hcw_b(gx::tp2::Args P,
                               float* __restrict__ block_out_t,
                               const float* __restrict__ peer_t1_t,
                               float* __restrict__ R_t,
                               const float* __restrict__ inj_t,
                               int local_t4_already_done, int do_hcw) {
    GX_KACQ();
    if constexpr (Spec::kTP <= 1) {
        (void)P; (void)block_out_t; (void)peer_t1_t; (void)R_t; (void)inj_t;
        (void)local_t4_already_done; (void)do_hcw;
        return;
    } else {
        if (*P.errflag) return;
        gx::cpumoe::CpuMoeRing* R = P.cpu_moe.ring;
        if (!R) return;
        auto* Rp = static_cast<gx::cpumoe::CpuMoeRing*>(R->v03_look.peer_ring);

        static constexpr int kHc  = Spec::kHc;
        static constexpr int kEmb = Spec::kEmbd;
        static constexpr int kD   = Spec::kD;
        static constexpr int kQpt = kEmb >> 2;

        __shared__ uint32_t sh_my_ep;
        __shared__ uint32_t sh_peer_ep;
        __shared__ int      sh_abort;
        __shared__ float    sh_sc[kHc];

        const int t   = (int)blockIdx.x;
        const int tid = (int)threadIdx.x;
        if (tid == 0) {
            const uint32_t my_ep   = R->v03_look.cur_my_ep;
            const uint32_t peer_ep = R->v03_look.cur_peer_ep;
            const uint32_t peer_t4 = R->v03_look.cur_peer_t4;
            sh_my_ep   = my_ep;
            sh_peer_ep = peer_ep;
            sh_abort   = 0;
            const long long lim = (long long)(P.cpu_moe.timeout_us > 0 ? P.cpu_moe.timeout_us : 500000) * 100ll;
            if (my_ep != 0u && !local_t4_already_done) {
                const long long t0 = wall_clock64();
                while (__hip_atomic_load(&R->ack_epoch, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_SYSTEM) < my_ep) {
                    __builtin_amdgcn_s_sleep(1);
                    if ((long long)(wall_clock64() - t0) > lim) {
                        *P.errflag = 1;
                        if (t == 0 && P.cpu_moe.pending_ep) *P.cpu_moe.pending_ep = 0u;
                        sh_abort = 1;
                        break;
                    }
                }
                if (!sh_abort) {
                    (void)__hip_atomic_load(&R->ack_epoch, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
            if (!sh_abort && peer_ep != 0u && Rp != nullptr) {
                uint32_t* target = peer_t4 ? &Rp->v03_look.t4_done_ep : &Rp->ack_epoch;
                const long long t0 = wall_clock64();
                while (__hip_atomic_load(target, __ATOMIC_RELAXED,
                                         __HIP_MEMORY_SCOPE_SYSTEM) < peer_ep) {
                    __builtin_amdgcn_s_sleep(1);
                    if ((long long)(wall_clock64() - t0) > lim) {
                        *P.errflag = 1;
                        sh_abort = 1;
                        break;
                    }
                }
                if (!sh_abort) {
                    (void)__hip_atomic_load(target, __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
                }
            }
        }
        if (do_hcw && tid < kHc) {
            sh_sc[tid] = gx::tp2::sigm_f(inj_t[(size_t)t * kHc + tid] * (1.0f / (float)kHc));
        }
        __syncthreads();
        if (sh_abort) return;
        v03_sys_acq_fence();

        const uint32_t my_ep   = sh_my_ep;
        const uint32_t peer_ep = sh_peer_ep;
        const int base_u = t * kQpt;
        for (int q = tid; q < kQpt; q += 256) {
            const int u = base_u + q;
            float4 r_self = reinterpret_cast<const float4*>(block_out_t)[u];
            if (my_ep != 0u) {
                const uint4 c0 = gx::gx_ld_nt_u4<true>(R->cold_out[0] + (u << 2));
                r_self.x += __uint_as_float(c0.x);
                r_self.y += __uint_as_float(c0.y);
                r_self.z += __uint_as_float(c0.z);
                r_self.w += __uint_as_float(c0.w);
            }
            float4 r_peer = reinterpret_cast<const float4*>(peer_t1_t)[u];
            if (peer_ep != 0u && Rp != nullptr) {
                const uint4 c1 = gx::gx_ld_nt_u4<true>(Rp->cold_out[0] + (u << 2));
                r_peer.x += __uint_as_float(c1.x);
                r_peer.y += __uint_as_float(c1.y);
                r_peer.z += __uint_as_float(c1.z);
                r_peer.w += __uint_as_float(c1.w);
            }
            float4 fv;
            fv.x = r_self.x + r_peer.x;
            fv.y = r_self.y + r_peer.y;
            fv.z = r_self.z + r_peer.z;
            fv.w = r_self.w + r_peer.w;
            reinterpret_cast<float4*>(block_out_t)[u] = fv;
            if (do_hcw) {
                const int d = q << 2;
                const float r2x = fv.x * 2.0f, r2y = fv.y * 2.0f, r2z = fv.z * 2.0f, r2w = fv.w * 2.0f;
#pragma unroll
                for (int c = 0; c < kHc; ++c) {
                    const float sc = sh_sc[c];
                    float4* rp = reinterpret_cast<float4*>(R_t + (size_t)t * kD + (size_t)c * kEmb + d);
                    float4 hv = *rp;
                    hv.x += r2x * sc; hv.y += r2y * sc; hv.z += r2z * sc; hv.w += r2w * sc;
                    *rp = hv;
                }
            }
        }
    }
}

template <typename Spec, int TB>
static inline bool launch_comb_early_ar_2d_tb(const gx::tp2::Args& P0, const gx::tp2::I8Mat& m,
                                              const float* x, const gx::tp2::BatchSpace& S,
                                              int64_t K, int64_t xstride,
                                              int local_cpu_on, int local_has_t4,
                                              hipStream_t s) {
    if constexpr (Spec::kTP > 1 && Spec::kFfn == 640 && Spec::kArBlocks * 8 == Spec::kEmbd && TB <= 16) {
        if (!m.q || !m.dm || !S.down_part || K != 640) return false;
        const int ng = gx::tp2::ar_launch_blk(true);
        if (ng != 4 && ng != 16) return false;
        if (m.dm16 == 8) {
            k_v03_comb_early_ar_2d<Spec, TB, 8><<<Spec::kArBlocks, 128, 0, s>>>(
                P0, m.q, m.dm, x, S.down_part, S.lw, S.nl, S.shg,
                S.block_out, S.routed, xstride, ng, gx::tp2::kArBatchStride, gx::tp2::kArSlotsB,
                local_cpu_on, local_has_t4);
            return true;
        }
        if (m.dm16 == 10) {
            k_v03_comb_early_ar_2d<Spec, TB, 10><<<Spec::kArBlocks, 128, 0, s>>>(
                P0, m.q, m.dm, x, S.down_part, S.lw, S.nl, S.shg,
                S.block_out, S.routed, xstride, ng, gx::tp2::kArBatchStride, gx::tp2::kArSlotsB,
                local_cpu_on, local_has_t4);
            return true;
        }
    }
    (void)P0; (void)m; (void)x; (void)S; (void)K; (void)xstride;
    (void)local_cpu_on; (void)local_has_t4; (void)s;
    return false;
}

template <typename Spec>
static inline bool run_comb_early_ar_2d_b(const gx::tp2::Args& P0, const gx::tp2::LayerAddr& A,
                                          const gx::tp2::BatchSpace& S,
                                          const gxi::BlockQ8_1* mq8,
                                          int64_t K, int T, int L_idx, bool cpu_moe_on,
                                          bool do_hcw, hipStream_t s) {
    if constexpr (Spec::kTP > 1 && Spec::kFfn == 640 && Spec::kArBlocks * 8 == Spec::kEmbd) {
        const bool has_t4 = cpu_moe_on && gx::tp2::nvme_moe_layer_on(P0, L_idx);
        bool launched = false;
        switch (T) {
            case 2: launched = launch_comb_early_ar_2d_tb<Spec, 2>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); break;
            case 3: launched = launch_comb_early_ar_2d_tb<Spec, 3>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); break;
            case 4: launched = launch_comb_early_ar_2d_tb<Spec, 4>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); break;
            case 5: launched = launch_comb_early_ar_2d_tb<Spec, 5>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); break;
            case 6: launched = launch_comb_early_ar_2d_tb<Spec, 6>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); break;
            case 7: launched = launch_comb_early_ar_2d_tb<Spec, 7>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); break;
            case 8: launched = launch_comb_early_ar_2d_tb<Spec, 8>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); break;
            case 9: if constexpr (gx::tp2::kMaxT >= 9) { launched = launch_comb_early_ar_2d_tb<Spec, 9>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); } break;
            case 10: if constexpr (gx::tp2::kMaxT >= 10) { launched = launch_comb_early_ar_2d_tb<Spec, 10>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); } break;
            case 11: if constexpr (gx::tp2::kMaxT >= 11) { launched = launch_comb_early_ar_2d_tb<Spec, 11>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); } break;
            case 12: if constexpr (gx::tp2::kMaxT >= 12) { launched = launch_comb_early_ar_2d_tb<Spec, 12>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); } break;
            case 13: if constexpr (gx::tp2::kMaxT >= 13) { launched = launch_comb_early_ar_2d_tb<Spec, 13>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); } break;
            case 14: if constexpr (gx::tp2::kMaxT >= 14) { launched = launch_comb_early_ar_2d_tb<Spec, 14>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); } break;
            case 15: if constexpr (gx::tp2::kMaxT >= 15) { launched = launch_comb_early_ar_2d_tb<Spec, 15>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); } break;
            case 16: if constexpr (gx::tp2::kMaxT >= 16) { launched = launch_comb_early_ar_2d_tb<Spec, 16>(P0, A.shd8, S.sh_h, S, K, K, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0, s); } break;
            default: launched = false; break;
        }
        if (!launched) return false;
        launch_lookahead_horizon<Spec>(P0, S.mixed, mq8, T, L_idx, s);

        if (has_t4) {
            gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(P0.cpu_moe, P0.errflag);
            auto* cr = P0.cpu_moe.ring;
            gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                       cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                       P0.cpu_moe.pending_ep, S.mixed, cr->cold_out[0], T, s);
            k_v03_t4_signal_done<<<1, 32, 0, s>>>(P0.cpu_moe);
        }

        k_v03_early_ar_wait_fold_hcw_b<Spec><<<T, 256, 0, s>>>(
            P0, S.block_out, S.routed, S.R, S.inject,
            has_t4 ? 1 : 0, do_hcw ? 1 : 0);
        return true;
    }
    (void)P0; (void)A; (void)S; (void)mq8; (void)K; (void)T;
    (void)L_idx; (void)cpu_moe_on; (void)do_hcw; (void)s;
    return false;
}

template <typename Spec>
static inline bool early_ar_eligible_b(const gx::tp2::Args& P, const gx::tp2::LayerAddr& A,
                                       int T, bool fuse_ar, bool has_hook, int bskip,
                                       int L_idx = -1) noexcept {
    if constexpr (Spec::kTP <= 1) {
        (void)P; (void)A; (void)T; (void)fuse_ar; (void)has_hook; (void)bskip; (void)L_idx;
        return false;
    } else {
        (void)A;
        if (!moe_look_enabled() || !moe_look_early_ar_enabled()) return false;
        if (!fuse_ar || has_hook || (bskip & 2) || (bskip & 4) || (bskip & 16)) return false;
        if (T < 2 || T > gx::cpumoe::kMaxT) return false;
        if (!P.cpu_moe.ring || P.ar_bf16 || P.ar_prof) return false;
        if (P.cpu_moe.ring->v03_look.peer_ring == nullptr) return false;
        const auto* R  = P.cpu_moe.ring;
        const auto* Rp = static_cast<const gx::cpumoe::CpuMoeRing*>(R->v03_look.peer_ring);
        if (!early_ar_allowed_for_t4(R->t4_layer_mask, Rp ? Rp->t4_layer_mask : 0ull,
                                     L_idx, early_ar_t4_mode())) {
            return false;
        }
        return true;
    }
}

template <typename Spec>
static inline bool run_early_ar_and_lookahead_b(const gx::tp2::Args& P0, const gx::tp2::LayerAddr& A,
                                                const gx::tp2::BatchSpace& S,
                                                const gxi::BlockQ8_1* mq8,
                                                int T, int L_idx, bool cpu_moe_on,
                                                bool do_hcw, hipStream_t s) {
    if constexpr (Spec::kTP <= 1) {
        (void)P0; (void)A; (void)S; (void)mq8; (void)T; (void)L_idx; (void)cpu_moe_on; (void)do_hcw; (void)s;
        return false;
    } else {
        const bool has_t4 = cpu_moe_on && gx::tp2::nvme_moe_layer_on(P0, L_idx);
        const int nb   = gx::tp2::ar_launch_blk(true);
        const int raw_thr = gx::tp2::ar_launch_thr(true);
        const int nthr = (raw_thr > 256) ? 256 : raw_thr;
        k_v03_early_ar_t1_b<Spec><<<nb, nthr, 0, s>>>(
            P0, S.block_out, S.sh_out, T, cpu_moe_on ? 1 : 0, has_t4 ? 1 : 0);
        launch_lookahead_horizon<Spec>(P0, S.mixed, mq8, T, L_idx, s);

        if (has_t4) {
            gx::cpumoe::k_cpu_moe_wait_only<<<1, 32, 0, s>>>(P0.cpu_moe, P0.errflag);
            auto* cr = P0.cpu_moe.ring;
            gx::nvmemoe::launch_t4_moe((int)A.ex_gt, (int)A.ex_ut, (int)A.ex_dt,
                                       cr->t4_ring, cr->t4_vram_uc, cr->t4_hbuf, cr->t4_cap,
                                       P0.cpu_moe.pending_ep, S.mixed, cr->cold_out[0], T, s);
            k_v03_t4_signal_done<<<1, 32, 0, s>>>(P0.cpu_moe);
        }

        k_v03_early_ar_wait_fold_hcw_b<Spec><<<T, 256, 0, s>>>(
            P0, S.block_out, S.sh_out, S.R, S.inject,
            has_t4 ? 1 : 0, do_hcw ? 1 : 0);
        return true;
    }
}

}  // namespace v03_moe
}  // namespace gx

#endif  // __HIPCC__
#endif  // GX_V03_MOE_LOOKAHEAD_GPU_BATCH
