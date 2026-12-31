// src/serve/paged_slot_pool_v05.hpp — Track S1 (v0.5.0): CoW 64-Token Paged KV Slot Pool (B=1..64)
//
// Clean-room implementation for gfx11-engine v0.5.0:
//   - Unified pre-allocated physical 64-token macro-page pool + O(1) indexed free-list
//     (zero hipMemUnmap / hipMemMap churn).
//   - Exact alignment with QSAIndexer (16 x 4-token blocks per page) and gxt3 (8 x 8-token pages).
//   - Zero-overhead B == 1 contiguous identity mode (page_tab[0][p] == p when max_batch == 1).
//   - Copy-on-Write (CoW) prefix fork (0 B KV copy) + partial-tail CoW copy descriptor
//     (allocates 1 fresh page ONLY when refcount[phys] > 1 on a partial tail pos % 64 != 0).
//   - Pin/unpin reference tracking for HybridRadixCache-owned physical pages.
//   - POD device views (`PagedSlotView`, `PagedKvPoolPtrs`) strictly outside `gx::tp2::Args`
//     (0 B added to `Args`) + `k_v05_cow_page_copy<Spec>` (`GX_KACQ()`, 0 spills, 0 priv, 0 LDS).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <type_traits>
#include <vector>

#include "common/model_spec.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "kernels/kacq_s50.cuh"
#endif

#ifndef GX_V05_HD
#  if defined(__HIPCC__) || defined(__CUDACC__)
#    define GX_V05_HD __host__ __device__ __forceinline__
#  else
#    define GX_V05_HD inline
#  endif
#endif

namespace gx {
namespace v05 {

// ---------------------------------------------------------------------------
// Core S1 Paged KV Constants
// ---------------------------------------------------------------------------
static constexpr uint32_t kPageTokens           = 64u;   // 16 x 4-tok QSAIndexer blocks, 8 x 8-tok gxt3 pages
static constexpr uint32_t kPageShift            = 6u;
static constexpr uint32_t kPageMask             = kPageTokens - 1u;
static constexpr uint32_t kIdxBlockTokens       = 4u;
static constexpr uint32_t kIdxBlocksPerPage     = kPageTokens / kIdxBlockTokens;  // 16
static constexpr uint32_t kGxt3PageTokens       = 8u;
static constexpr uint32_t kGxt3PagesPerPage     = kPageTokens / kGxt3PageTokens;  // 8
static constexpr int      kMaxLogicalSlots      = 64;
static constexpr int      kMaxActiveDecodeBatch = 32;
static constexpr uint32_t kInvalidPhysPage      = UINT32_MAX;

static_assert((1u << kPageShift) == kPageTokens, "kPageTokens must be 2^kPageShift");
static_assert((kPageTokens % kIdxBlockTokens) == 0u, "kPageTokens must be multiple of QSAIndexer 4-tok block");
static_assert((kPageTokens % kGxt3PageTokens) == 0u, "kPageTokens must be multiple of gxt3 8-tok page");

// KV quantization format codes matching gx::tp2::Args::kv_i8
enum class KvFormat : int32_t {
    kFp16  = 0,
    kInt8  = 1,
    kNvfp4 = 2,
};

// ---------------------------------------------------------------------------
// Spec-Parameterized KV Page Geometry Helpers (Host + Device)
// ---------------------------------------------------------------------------
template <typename Spec>
GX_V05_HD constexpr bool spec_allow_nvfp4_kv() noexcept {
    return Spec::kAllowNvfp4Kv;
}

template <typename Spec>
GX_V05_HD constexpr int32_t normalize_kv_mode(int32_t kv_mode) noexcept {
    if (kv_mode <= 0) return 0;
    if (kv_mode == 2 && spec_allow_nvfp4_kv<Spec>()) return 2;
    return 1;
}

// Bytes of K (or V) payload per (token, local_kv_head).
template <typename Spec>
GX_V05_HD constexpr size_t kv_code_stride(int32_t kv_mode) noexcept {
    const int32_t m = normalize_kv_mode<Spec>(kv_mode);
    if (m == 0) return (size_t)Spec::kQsaHeadDim * sizeof(uint16_t);
    if (m == 2) return (size_t)(Spec::kQsaHeadDim >> 1);
    return (size_t)Spec::kQsaHeadDim;
}

// Number of 16-bit scale halves per (token, local_kv_head):
//   FP16:  0
//   INT8:  4 halves (8 B: 4 x FP16 scales per 256-dim head)
//   NVFP4: 10 halves (20 B: 16 x UE4M3 block scales + 4-byte aligned FP32 cell_sc)
template <typename Spec>
GX_V05_HD constexpr size_t kv_scale_halves(int32_t kv_mode) noexcept {
    const int32_t m = normalize_kv_mode<Spec>(kv_mode);
    if (m == 0) return 0u;
    if (m == 2) return 10u;
    return 4u;
}

// Bytes of 1 physical 64-token page on 1 rank for 1 QSA layer (K+V [+scales] [+optional idx_pool]).
template <typename Spec>
GX_V05_HD constexpr size_t kv_page_bytes_per_layer(int32_t kv_mode, bool with_idx_pool) noexcept {
    const int32_t m = normalize_kv_mode<Spec>(kv_mode);
    const size_t code_b = 2u * (size_t)kPageTokens * (size_t)Spec::kLocKvHeads * kv_code_stride<Spec>(m);
    const size_t sc_b   = 2u * (size_t)kPageTokens * (size_t)Spec::kLocKvHeads *
                          kv_scale_halves<Spec>(m) * sizeof(uint16_t);
    const size_t idx_b  = with_idx_pool
                              ? ((size_t)kIdxBlocksPerPage * (size_t)Spec::kIdxDim * sizeof(uint16_t))
                              : 0u;
    return code_b + sc_b + idx_b;
}

// Bytes of 1 physical 64-token page across all Spec::kQsaLayers on 1 rank.
template <typename Spec>
GX_V05_HD constexpr size_t kv_page_bytes_per_rank(int32_t kv_mode, bool with_idx_pool) noexcept {
    return (size_t)Spec::kQsaLayers * kv_page_bytes_per_layer<Spec>(kv_mode, with_idx_pool);
}

// Total bytes of 1 logical 64-token page across all Spec::kTP ranks.
template <typename Spec>
GX_V05_HD constexpr size_t kv_page_bytes_all_ranks(int32_t kv_mode, bool with_idx_pool) noexcept {
    return (size_t)Spec::kTP * kv_page_bytes_per_rank<Spec>(kv_mode, with_idx_pool);
}

// ---------------------------------------------------------------------------
// POD Device Descriptors (strictly outside gx::tp2::Args -> 0 B added to Args)
// ---------------------------------------------------------------------------
struct PagedSlotView {
    const uint32_t* page_tab;           // [max_slots * max_pages_per_slot] device table
    uint32_t        max_pages_per_slot; // stride between slot page tables
    uint32_t        total_phys_pages;   // unified physical page pool capacity
    int32_t         max_slots;          // active logical slot capacity (1..kMaxLogicalSlots)
    int32_t         identity_mode;      // 1 => B==1 contiguous identity (phys == logical, 0% overhead)
    int32_t         kv_mode;            // 0=FP16, 1=INT8, 2=NVFP4
    int32_t         has_idx_pool;       // 1 => 16 x kIdxDim __half QSAIndexer blocks per page

    GX_V05_HD uint32_t map_page(int32_t slot, uint32_t logical_page) const noexcept {
        if (identity_mode != 0) {
            return (logical_page < total_phys_pages) ? logical_page : kInvalidPhysPage;
        }
        if (slot < 0 || slot >= max_slots || logical_page >= max_pages_per_slot || page_tab == nullptr) {
            return kInvalidPhysPage;
        }
        return page_tab[(size_t)slot * (size_t)max_pages_per_slot + (size_t)logical_page];
    }

    GX_V05_HD uint32_t map_token_cell(int32_t slot, uint32_t logical_pos) const noexcept {
        const uint32_t lp = logical_pos >> kPageShift;
        const uint32_t pp = map_page(slot, lp);
        if (pp == kInvalidPhysPage) return kInvalidPhysPage;
        return (pp << kPageShift) | (logical_pos & kPageMask);
    }

    GX_V05_HD uint32_t map_idx_block(int32_t slot, uint32_t logical_idx_blk) const noexcept {
        const uint32_t lp  = logical_idx_blk >> 4u;  // / 16
        const uint32_t sub = logical_idx_blk & 15u;  // % 16
        const uint32_t pp  = map_page(slot, lp);
        if (pp == kInvalidPhysPage) return kInvalidPhysPage;
        return (pp << 4u) | sub;
    }
};
static_assert(std::is_trivially_copyable_v<PagedSlotView>, "PagedSlotView must remain POD");
static_assert(std::is_standard_layout_v<PagedSlotView>, "PagedSlotView must remain standard-layout");

// Unified physical pool pointers for 1 rank (passed directly to k_v05_cow_page_copy<Spec>).
struct PagedKvPoolPtrs {
    // FP16 mode (kv_mode == 0):
    //   [kQsaLayers][total_phys_pages][kPageTokens][kLocKvHeads][kQsaHeadDim] (__half)
    void*    kc;
    void*    vc;
    // Quantized mode (kv_mode == 1 INT8 or 2 NVFP4):
    //   k8/v8: [kQsaLayers][total_phys_pages][kPageTokens][kLocKvHeads][code_stride] (int8_t)
    //   ks/vs: [kQsaLayers][total_phys_pages][kPageTokens][kLocKvHeads][sc_halves]   (__half)
    int8_t*  k8;
    int8_t*  v8;
    void*    ks;
    void*    vs;
    // Optional QSAIndexer pool (has_idx_pool != 0):
    //   [kQsaLayers][total_phys_pages][kIdxBlocksPerPage][kIdxDim] (__half)
    void*    idx_pool;
    uint32_t total_phys_pages;
    int32_t  kv_mode;
    int32_t  has_idx_pool;
    int32_t  pad_;
};
static_assert(std::is_trivially_copyable_v<PagedKvPoolPtrs>, "PagedKvPoolPtrs must remain POD");
static_assert(std::is_standard_layout_v<PagedKvPoolPtrs>, "PagedKvPoolPtrs must remain standard-layout");

// Descriptor returned by PagedSlotPool::ensure_writable_tail() when a partial tail CoW copy is required.
struct CowCopyOp {
    uint32_t src_phys     = kInvalidPhysPage;
    uint32_t dst_phys     = kInvalidPhysPage;
    uint32_t valid_tokens = 0u;   // exact prefix tokens to copy in [1 .. kPageTokens - 1]
    int32_t  slot         = -1;
    uint32_t logical_page = 0u;
    bool     needed       = false;
};

// ---------------------------------------------------------------------------
// HIP Device Kernel: Single-Page CoW Copy (`k_v05_cow_page_copy<Spec>`)
//   - Grid:  dim3(Spec::kQsaLayers)   (1 block per QSA layer)
//   - Block: 256 threads
//   - Invariants: GX_KACQ(), 0 VGPR spills, 0 private scratch, 0 LDS, 0 grid barriers
// ---------------------------------------------------------------------------
#if defined(__HIPCC__)
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v05_cow_page_copy(PagedKvPoolPtrs ptrs,
                    uint32_t        src_phys,
                    uint32_t        dst_phys,
                    uint32_t        valid_tokens) {
    GX_KACQ();

    static_assert(Spec::kQsaLayers > 0, "Spec::kQsaLayers must be positive");
    static_assert(Spec::kLocKvHeads > 0, "Spec::kLocKvHeads must be positive");
    static_assert((Spec::kQsaHeadDim % 8) == 0, "Spec::kQsaHeadDim must be multiple of 8");
    static_assert((Spec::kIdxDim % 8) == 0, "Spec::kIdxDim must be multiple of 8");

    const uint32_t lay = (uint32_t)blockIdx.x;
    if (lay >= (uint32_t)Spec::kQsaLayers) return;
    if (src_phys >= ptrs.total_phys_pages || dst_phys >= ptrs.total_phys_pages) return;
    if (src_phys == dst_phys || valid_tokens == 0u) return;

    const uint32_t ntok = (valid_tokens > kPageTokens) ? kPageTokens : valid_tokens;
    const uint32_t tid  = (uint32_t)threadIdx.x;
    const uint32_t nthr = (uint32_t)blockDim.x;
    const size_t   tpg  = (size_t)ptrs.total_phys_pages;
    const int32_t  mode = normalize_kv_mode<Spec>(ptrs.kv_mode);

    if (mode == 0) {
        // FP16 kc / vc: each (tok, kvh) is kQsaHeadDim * 2 B = (kQsaHeadDim / 8) x uint4 (16-byte aligned).
        constexpr size_t kTokU4  = (size_t)Spec::kLocKvHeads * (size_t)(Spec::kQsaHeadDim / 8);
        constexpr size_t kPageU4 = (size_t)kPageTokens * kTokU4;
        const size_t lay_off     = (size_t)lay * tpg * kPageU4;
        const size_t src_off     = lay_off + (size_t)src_phys * kPageU4;
        const size_t dst_off     = lay_off + (size_t)dst_phys * kPageU4;
        const size_t copy_u4     = (size_t)ntok * kTokU4;

        if (ptrs.kc != nullptr) {
            uint4* __restrict__       kd = reinterpret_cast<uint4*>(ptrs.kc) + dst_off;
            const uint4* __restrict__ ks = reinterpret_cast<const uint4*>(ptrs.kc) + src_off;
            for (size_t i = tid; i < copy_u4; i += nthr) {
                kd[i] = ks[i];
            }
        }
        if (ptrs.vc != nullptr) {
            uint4* __restrict__       vd = reinterpret_cast<uint4*>(ptrs.vc) + dst_off;
            const uint4* __restrict__ vs = reinterpret_cast<const uint4*>(ptrs.vc) + src_off;
            for (size_t i = tid; i < copy_u4; i += nthr) {
                vd[i] = vs[i];
            }
        }
    } else {
        // Quantized INT8 (code_stride=256 B, sc=8 B) or NVFP4 (code_stride=128 B, sc=20 B).
        // Codes are always 16-byte aligned (uint4); scales are always 4-byte aligned (uint32_t).
        const size_t cs_u4     = kv_code_stride<Spec>(mode) >> 4u;
        const size_t tok_c_u4  = (size_t)Spec::kLocKvHeads * cs_u4;
        const size_t pg_c_u4   = (size_t)kPageTokens * tok_c_u4;
        const size_t lay_c_off = (size_t)lay * tpg * pg_c_u4;
        const size_t src_c_off = lay_c_off + (size_t)src_phys * pg_c_u4;
        const size_t dst_c_off = lay_c_off + (size_t)dst_phys * pg_c_u4;
        const size_t copy_c_u4 = (size_t)ntok * tok_c_u4;

        if (ptrs.k8 != nullptr) {
            uint4* __restrict__       kd = reinterpret_cast<uint4*>(ptrs.k8) + dst_c_off;
            const uint4* __restrict__ ks = reinterpret_cast<const uint4*>(ptrs.k8) + src_c_off;
            for (size_t i = tid; i < copy_c_u4; i += nthr) {
                kd[i] = ks[i];
            }
        }
        if (ptrs.v8 != nullptr) {
            uint4* __restrict__       vd = reinterpret_cast<uint4*>(ptrs.v8) + dst_c_off;
            const uint4* __restrict__ vs = reinterpret_cast<const uint4*>(ptrs.v8) + src_c_off;
            for (size_t i = tid; i < copy_c_u4; i += nthr) {
                vd[i] = vs[i];
            }
        }

        const size_t sh_u32     = (kv_scale_halves<Spec>(mode) * sizeof(uint16_t)) >> 2u;
        const size_t tok_s_u32  = (size_t)Spec::kLocKvHeads * sh_u32;
        const size_t pg_s_u32   = (size_t)kPageTokens * tok_s_u32;
        const size_t lay_s_off  = (size_t)lay * tpg * pg_s_u32;
        const size_t src_s_off  = lay_s_off + (size_t)src_phys * pg_s_u32;
        const size_t dst_s_off  = lay_s_off + (size_t)dst_phys * pg_s_u32;
        const size_t copy_s_u32 = (size_t)ntok * tok_s_u32;

        if (ptrs.ks != nullptr) {
            uint32_t* __restrict__       ksd = reinterpret_cast<uint32_t*>(ptrs.ks) + dst_s_off;
            const uint32_t* __restrict__ kss = reinterpret_cast<const uint32_t*>(ptrs.ks) + src_s_off;
            for (size_t i = tid; i < copy_s_u32; i += nthr) {
                ksd[i] = kss[i];
            }
        }
        if (ptrs.vs != nullptr) {
            uint32_t* __restrict__       vsd = reinterpret_cast<uint32_t*>(ptrs.vs) + dst_s_off;
            const uint32_t* __restrict__ vss = reinterpret_cast<const uint32_t*>(ptrs.vs) + src_s_off;
            for (size_t i = tid; i < copy_s_u32; i += nthr) {
                vsd[i] = vss[i];
            }
        }
    }

    // Optional QSAIndexer pool: 16 blocks x kIdxDim __half per 64-token page (16-byte aligned uint4).
    if (ptrs.has_idx_pool != 0 && ptrs.idx_pool != nullptr) {
        constexpr size_t kBlkU4  = (size_t)(Spec::kIdxDim / 8);
        constexpr size_t kPageU4 = (size_t)kIdxBlocksPerPage * kBlkU4;
        const size_t lay_i_off   = (size_t)lay * tpg * kPageU4;
        const size_t src_i_off   = lay_i_off + (size_t)src_phys * kPageU4;
        const size_t dst_i_off   = lay_i_off + (size_t)dst_phys * kPageU4;
        const uint32_t n_blks    = (ntok + (kIdxBlockTokens - 1u)) >> 2u;
        const size_t copy_i_u4   = (size_t)n_blks * kBlkU4;

        uint4* __restrict__       id = reinterpret_cast<uint4*>(ptrs.idx_pool) + dst_i_off;
        const uint4* __restrict__ is = reinterpret_cast<const uint4*>(ptrs.idx_pool) + src_i_off;
        for (size_t i = tid; i < copy_i_u4; i += nthr) {
            id[i] = is[i];
        }
    }
}

template <typename Spec>
inline hipError_t launch_v05_cow_page_copy(const PagedKvPoolPtrs& ptrs,
                                           const CowCopyOp&       op,
                                           hipStream_t            stream) {
    if (!op.needed || op.valid_tokens == 0u || op.src_phys == op.dst_phys) return hipSuccess;
    if (op.src_phys >= ptrs.total_phys_pages || op.dst_phys >= ptrs.total_phys_pages) {
        return hipErrorInvalidValue;
    }
    hipLaunchKernelGGL((k_v05_cow_page_copy<Spec>),
                       dim3((unsigned)Spec::kQsaLayers, 1u, 1u),
                       dim3(256u, 1u, 1u),
                       0u, stream,
                       ptrs, op.src_phys, op.dst_phys, op.valid_tokens);
    return hipGetLastError();
}
#endif  // defined(__HIPCC__)

// ---------------------------------------------------------------------------
// Host Page Pool Manager (`gx::v05::PagedSlotPool`)
//   - Unified physical 64-token page pool + O(1) indexed free-list (0 hipMemUnmap).
//   - Reference counting (`refcount[phys]`) + radix pin counting (`pin_count[phys]`).
//   - Per-slot page table `page_tab[slot][logical_page]` + flat mirror for H2D upload.
//   - Contiguous B == 1 identity mode when `max_slots == 1`.
// ---------------------------------------------------------------------------
class PagedSlotPool {
public:
    PagedSlotPool() = default;

    bool init(uint32_t total_pages,
              int      max_slots,
              uint32_t max_pages_per_slot,
              int32_t  kv_mode      = 1,
              bool     has_idx_pool = false) {
        reset();
        if (total_pages == 0u || max_slots < 1 || max_slots > kMaxLogicalSlots ||
            max_pages_per_slot == 0u) {
            return false;
        }
        total_pages_        = total_pages;
        max_slots_          = max_slots;
        max_pages_per_slot_ = max_pages_per_slot;
        kv_mode_            = kv_mode;
        has_idx_pool_       = has_idx_pool;
        identity_eligible_  = (max_slots == 1);

        refcount_.assign(total_pages_, 0u);
        pin_count_.assign(total_pages_, 0u);
        free_pos_.assign(total_pages_, kInvalidPhysPage);
        free_list_.reserve(total_pages_);
        // Push in reverse so O(1) back-pop yields 0, 1, 2, ... sequentially.
        for (uint32_t i = 0u; i < total_pages_; ++i) {
            const uint32_t pid = total_pages_ - 1u - i;
            free_pos_[pid] = i;
            free_list_.push_back(pid);
        }

        page_tab_.assign((size_t)max_slots_, {});
        flat_page_tab_.assign((size_t)max_slots_ * (size_t)max_pages_per_slot_, kInvalidPhysPage);
        slot_tokens_.assign((size_t)max_slots_, 0u);
        slot_active_.assign((size_t)max_slots_, false);
        slot_identity_ok_.assign((size_t)max_slots_, true);

        shared_pages_     = 0u;
        cow_copies_total_ = 0u;
        cow_forks_total_  = 0u;
        initialized_      = true;
        return true;
    }

    void reset() {
        initialized_        = false;
        identity_eligible_  = false;
        total_pages_        = 0u;
        max_slots_          = 0;
        max_pages_per_slot_ = 0u;
        kv_mode_            = 1;
        has_idx_pool_       = false;
        shared_pages_       = 0u;
        cow_copies_total_   = 0u;
        cow_forks_total_    = 0u;
        refcount_.clear();
        pin_count_.clear();
        free_list_.clear();
        free_pos_.clear();
        page_tab_.clear();
        flat_page_tab_.clear();
        slot_tokens_.clear();
        slot_active_.clear();
        slot_identity_ok_.clear();
    }

    bool     initialized() const noexcept        { return initialized_; }
    uint32_t total_pages() const noexcept        { return total_pages_; }
    uint32_t free_pages() const noexcept         { return (uint32_t)free_list_.size(); }
    uint32_t used_pages() const noexcept         { return total_pages_ - free_pages(); }
    int      max_slots() const noexcept          { return max_slots_; }
    uint32_t max_pages_per_slot() const noexcept { return max_pages_per_slot_; }
    int32_t  kv_mode() const noexcept            { return kv_mode_; }
    bool     has_idx_pool() const noexcept       { return has_idx_pool_; }
    uint64_t shared_pages() const noexcept       { return shared_pages_; }
    uint64_t cow_copies_total() const noexcept   { return cow_copies_total_; }
    uint64_t cow_forks_total() const noexcept    { return cow_forks_total_; }

    // True iff B==1 contiguous identity mapping is active and unbroken on slot 0.
    bool is_identity_mode() const noexcept {
        return initialized_ && identity_eligible_ && !slot_identity_ok_.empty() && slot_identity_ok_[0];
    }

    uint32_t refcount(uint32_t phys) const noexcept {
        return (phys < total_pages_) ? refcount_[phys] : 0u;
    }

    uint32_t pin_count(uint32_t phys) const noexcept {
        return (phys < total_pages_) ? pin_count_[phys] : 0u;
    }

    bool slot_active(int slot) const noexcept {
        return valid_slot(slot) && slot_active_[(size_t)slot];
    }

    uint32_t slot_num_pages(int slot) const noexcept {
        return valid_slot(slot) ? (uint32_t)page_tab_[(size_t)slot].size() : 0u;
    }

    uint32_t slot_num_tokens(int slot) const noexcept {
        return valid_slot(slot) ? slot_tokens_[(size_t)slot] : 0u;
    }

    uint32_t page_at(int slot, uint32_t logical_page) const noexcept {
        if (!valid_slot(slot)) return kInvalidPhysPage;
        const auto& pt = page_tab_[(size_t)slot];
        return (logical_page < pt.size()) ? pt[logical_page] : kInvalidPhysPage;
    }

    const std::vector<uint32_t>& slot_pages(int slot) const {
        static const std::vector<uint32_t> kEmpty;
        return valid_slot(slot) ? page_tab_[(size_t)slot] : kEmpty;
    }

    const uint32_t* flat_page_table_host() const noexcept {
        return flat_page_tab_.empty() ? nullptr : flat_page_tab_.data();
    }

    const uint32_t* flat_slot_page_table_host(int slot) const noexcept {
        if (!valid_slot(slot) || flat_page_tab_.empty()) return nullptr;
        return flat_page_tab_.data() + (size_t)slot * (size_t)max_pages_per_slot_;
    }

    // Build POD device descriptor (caller supplies device pointer where flat_page_tab_ was uploaded,
    // or nullptr when identity_mode == 1 / host-only oracle testing).
    PagedSlotView make_view(const uint32_t* dev_page_tab) const noexcept {
        PagedSlotView v{};
        v.page_tab           = dev_page_tab;
        v.max_pages_per_slot = max_pages_per_slot_;
        v.total_phys_pages   = total_pages_;
        v.max_slots          = (int32_t)max_slots_;
        v.identity_mode      = is_identity_mode() ? 1 : 0;
        v.kv_mode            = kv_mode_;
        v.has_idx_pool       = has_idx_pool_ ? 1 : 0;
        return v;
    }

    // O(1) pin of an already-allocated physical page for radix cache ownership.
    // Acquires 1 reference in refcount_[phys] and increments pin_count_[phys].
    bool pin_page(uint32_t phys) noexcept {
        if (!initialized_ || phys >= total_pages_ || refcount_[phys] == 0u) return false;
        inc_ref(phys);
        ++pin_count_[phys];
        return true;
    }

    // O(1) unpin of a radix-cached physical page. Returns to free-list if refcount hits 0.
    bool unpin_page(uint32_t phys) noexcept {
        if (!initialized_ || phys >= total_pages_ || pin_count_[phys] == 0u || refcount_[phys] == 0u) {
            return false;
        }
        --pin_count_[phys];
        dec_ref_maybe_free(phys);
        return true;
    }

    // Demand-paged allocation for slot [0 .. n_tokens).
    // Atomic on failure (never leaks partially allocated pages).
    bool ensure_tokens(int slot, uint32_t n_tokens) {
        if (!initialized_ || !valid_slot(slot)) return false;
        const uint32_t need_pages = (n_tokens + kPageMask) >> kPageShift;
        if (need_pages > max_pages_per_slot_) return false;

        auto& pt = page_tab_[(size_t)slot];
        const uint32_t old_pages = (uint32_t)pt.size();
        if (need_pages <= old_pages) {
            if (n_tokens > slot_tokens_[(size_t)slot]) slot_tokens_[(size_t)slot] = n_tokens;
            slot_active_[(size_t)slot] = true;
            return true;
        }

        const uint32_t delta = need_pages - old_pages;
        if (delta > free_list_.size()) return false;

        uint32_t* flat = flat_page_tab_.data() + (size_t)slot * (size_t)max_pages_per_slot_;
        pt.reserve(need_pages);
        for (uint32_t lp = old_pages; lp < need_pages; ++lp) {
            uint32_t phys = kInvalidPhysPage;
            if (identity_eligible_ && slot == 0 && slot_identity_ok_[0] &&
                lp < total_pages_ && free_pos_[lp] != kInvalidPhysPage) {
                phys = free_take_specific(lp);
            } else {
                phys = free_pop();
            }
            refcount_[phys] = 1u;
            pt.push_back(phys);
            flat[lp] = phys;
            if (phys != lp) slot_identity_ok_[(size_t)slot] = false;
        }
        if (n_tokens > slot_tokens_[(size_t)slot]) slot_tokens_[(size_t)slot] = n_tokens;
        slot_active_[(size_t)slot] = true;
        return true;
    }

    // Copy-on-Write prefix fork: binds `dst_slot` to `src_pages[0 .. n_full_pages)` by
    // incrementing refcount (0 B KV copy!). Releases any prior mapping on `dst_slot` first.
    bool fork_prefix(int dst_slot, const uint32_t* src_pages, uint32_t n_full_pages) {
        return fork_prefix_tokens(dst_slot, src_pages, n_full_pages, n_full_pages * kPageTokens);
    }

    bool fork_prefix(int dst_slot, const std::vector<uint32_t>& src_pages) {
        return fork_prefix(dst_slot, src_pages.data(), (uint32_t)src_pages.size());
    }

    // Extended CoW fork supporting a shared partial tail page (n_tokens <= n_pages * kPageTokens).
    // When n_tokens % kPageTokens != 0, subsequent mutation on `dst_slot` at `pos = n_tokens`
    // MUST call `ensure_writable_tail(dst_slot, n_tokens, op)` to trigger 1-page tail CoW.
    bool fork_prefix_tokens(int             dst_slot,
                            const uint32_t* src_pages,
                            uint32_t        n_pages,
                            uint32_t        n_tokens) {
        if (!initialized_ || !valid_slot(dst_slot)) return false;
        if (n_pages > max_pages_per_slot_) return false;
        if (n_pages == 0u && n_tokens > 0u) return false;
        if (n_tokens > n_pages * kPageTokens) return false;
        if (n_pages > 0u && src_pages == nullptr) return false;

        // Validate all source pages BEFORE modifying state (atomic all-or-nothing).
        for (uint32_t i = 0u; i < n_pages; ++i) {
            const uint32_t p = src_pages[i];
            if (p >= total_pages_ || refcount_[p] == 0u) return false;
        }

        // Preserve refcounts if dst_slot overlaps src_pages by incrementing src first, then releasing old.
        for (uint32_t i = 0u; i < n_pages; ++i) {
            inc_ref(src_pages[i]);
        }

        // Release old mapping of dst_slot (safe even if dst_slot previously referenced src_pages).
        auto& old_pt = page_tab_[(size_t)dst_slot];
        uint32_t* flat = flat_page_tab_.data() + (size_t)dst_slot * (size_t)max_pages_per_slot_;
        for (size_t i = 0u; i < old_pt.size(); ++i) {
            dec_ref_maybe_free(old_pt[i]);
            flat[i] = kInvalidPhysPage;
        }
        old_pt.clear();

        old_pt.reserve(n_pages);
        bool id_ok = true;
        for (uint32_t i = 0u; i < n_pages; ++i) {
            const uint32_t p = src_pages[i];
            old_pt.push_back(p);
            flat[i] = p;
            if (p != i) id_ok = false;
        }
        slot_tokens_[(size_t)dst_slot]      = n_tokens;
        slot_active_[(size_t)dst_slot]      = true;
        slot_identity_ok_[(size_t)dst_slot] = id_ok;
        if (n_pages > 0u) ++cow_forks_total_;
        return true;
    }

    // Copy-on-Write tail guard: allocates 1 fresh physical page ONLY when `refcount[phys] > 1`
    // on a partial tail page (`pos % kPageTokens != 0`), returning `{src_phys, dst_phys, valid_tokens}`.
    // When `pos % kPageTokens == 0` OR `refcount[phys] == 1`, allocates 0 pages (`out_op.needed = false`).
    bool ensure_writable_tail(int slot, uint32_t pos, CowCopyOp& out_op) {
        out_op              = CowCopyOp{};
        out_op.slot         = (int32_t)slot;
        out_op.logical_page = pos >> kPageShift;
        if (!initialized_ || !valid_slot(slot)) return false;

        const uint32_t rem = pos & kPageMask;
        if (rem == 0u) {
            // Exact 64-token page boundary: no partial tail page to copy.
            return true;
        }

        const uint32_t lp = pos >> kPageShift;
        auto& pt = page_tab_[(size_t)slot];
        if (lp >= pt.size()) return false;

        const uint32_t old_phys = pt[lp];
        if (old_phys >= total_pages_ || refcount_[old_phys] == 0u) return false;

        if (refcount_[old_phys] <= 1u) {
            // Exclusive owner: write directly in-place with zero copy.
            return true;
        }

        // Shared partial tail page: allocate 1 fresh page for CoW detach.
        if (free_list_.empty()) return false;
        const uint32_t new_phys = free_pop();
        refcount_[new_phys] = 1u;
        dec_ref_maybe_free(old_phys);  // old_phys still has refcount >= 1

        pt[lp] = new_phys;
        flat_page_tab_[(size_t)slot * (size_t)max_pages_per_slot_ + lp] = new_phys;
        if (new_phys != lp) slot_identity_ok_[(size_t)slot] = false;
        ++cow_copies_total_;

        out_op.src_phys     = old_phys;
        out_op.dst_phys     = new_phys;
        out_op.valid_tokens = rem;
        out_op.slot         = (int32_t)slot;
        out_op.logical_page = lp;
        out_op.needed       = true;
        return true;
    }

    // Truncate slot back to `new_tokens` (e.g., speculative rollback or prompt rewind),
    // releasing any trailing full pages past ceil(new_tokens / 64).
    bool truncate_slot(int slot, uint32_t new_tokens) {
        if (!initialized_ || !valid_slot(slot)) return false;
        const uint32_t keep_pages = (new_tokens + kPageMask) >> kPageShift;
        auto& pt = page_tab_[(size_t)slot];
        if (keep_pages > pt.size()) return false;
        uint32_t* flat = flat_page_tab_.data() + (size_t)slot * (size_t)max_pages_per_slot_;
        while (pt.size() > keep_pages) {
            const uint32_t lp   = (uint32_t)pt.size() - 1u;
            const uint32_t phys = pt.back();
            pt.pop_back();
            flat[lp] = kInvalidPhysPage;
            dec_ref_maybe_free(phys);
        }
        slot_tokens_[(size_t)slot] = new_tokens;
        if (pt.empty()) slot_identity_ok_[(size_t)slot] = true;
        return true;
    }

    // Cleanly release all pages held by `slot`, returning refcount==0 pages to O(1) free-list.
    void release_slot(int slot) {
        if (!initialized_ || !valid_slot(slot)) return;
        auto& pt = page_tab_[(size_t)slot];
        uint32_t* flat = flat_page_tab_.data() + (size_t)slot * (size_t)max_pages_per_slot_;
        for (size_t i = 0u; i < pt.size(); ++i) {
            dec_ref_maybe_free(pt[i]);
            flat[i] = kInvalidPhysPage;
        }
        pt.clear();
        slot_tokens_[(size_t)slot]      = 0u;
        slot_active_[(size_t)slot]      = false;
        slot_identity_ok_[(size_t)slot] = true;
    }

    // Strict structural self-audit verifying zero leaks, exact refcounts, free-list integrity,
    // shared-page accounting, and B==1 identity mode invariants.
    bool verify_invariants() const {
        if (!initialized_) return true;
        std::vector<uint32_t> expected_ref(total_pages_, 0u);
        for (int s = 0; s < max_slots_; ++s) {
            const auto& pt = page_tab_[(size_t)s];
            const uint32_t* flat = flat_page_tab_.data() + (size_t)s * (size_t)max_pages_per_slot_;
            if (pt.size() > max_pages_per_slot_) return false;
            bool id_ok = true;
            for (size_t lp = 0u; lp < pt.size(); ++lp) {
                const uint32_t p = pt[lp];
                if (p >= total_pages_) return false;
                if (flat[lp] != p) return false;
                if (p != (uint32_t)lp) id_ok = false;
                ++expected_ref[p];
            }
            for (size_t lp = pt.size(); lp < max_pages_per_slot_; ++lp) {
                if (flat[lp] != kInvalidPhysPage) return false;
            }
            if (slot_identity_ok_[(size_t)s] && !id_ok) return false;
        }

        uint32_t n_free_check = 0u;
        uint64_t n_shared     = 0u;
        for (uint32_t p = 0u; p < total_pages_; ++p) {
            expected_ref[p] += pin_count_[p];
            if (refcount_[p] != expected_ref[p]) return false;
            if (pin_count_[p] > refcount_[p]) return false;
            if (refcount_[p] == 0u) {
                if (free_pos_[p] == kInvalidPhysPage) return false;
                if (free_pos_[p] >= free_list_.size() || free_list_[free_pos_[p]] != p) return false;
                ++n_free_check;
            } else {
                if (free_pos_[p] != kInvalidPhysPage) return false;
                if (refcount_[p] > 1u) ++n_shared;
            }
        }
        if (n_free_check != (uint32_t)free_list_.size()) return false;
        if (n_shared != shared_pages_) return false;
        return true;
    }

private:
    bool valid_slot(int slot) const noexcept {
        return slot >= 0 && slot < max_slots_;
    }

    void inc_ref(uint32_t phys) noexcept {
        const uint32_t prev = refcount_[phys];
        refcount_[phys] = prev + 1u;
        if (prev == 1u) ++shared_pages_;
    }

    void dec_ref_maybe_free(uint32_t phys) noexcept {
        if (phys >= total_pages_ || refcount_[phys] == 0u) return;
        const uint32_t prev = refcount_[phys];
        refcount_[phys] = prev - 1u;
        if (prev == 2u && shared_pages_ > 0u) --shared_pages_;
        if (prev == 1u) {
            free_push(phys);
        }
    }

    void free_push(uint32_t phys) noexcept {
        free_pos_[phys] = (uint32_t)free_list_.size();
        free_list_.push_back(phys);
    }

    uint32_t free_pop() noexcept {
        const uint32_t phys = free_list_.back();
        free_list_.pop_back();
        free_pos_[phys] = kInvalidPhysPage;
        return phys;
    }

    uint32_t free_take_specific(uint32_t phys) noexcept {
        const uint32_t pos = free_pos_[phys];
        const uint32_t last = free_list_.back();
        free_list_[pos] = last;
        free_pos_[last] = pos;
        free_list_.pop_back();
        free_pos_[phys] = kInvalidPhysPage;
        return phys;
    }

    bool                  initialized_        = false;
    bool                  identity_eligible_  = false;
    uint32_t              total_pages_        = 0u;
    int                   max_slots_          = 0;
    uint32_t              max_pages_per_slot_ = 0u;
    int32_t               kv_mode_            = 1;
    bool                  has_idx_pool_       = false;
    uint64_t              shared_pages_       = 0u;
    uint64_t              cow_copies_total_   = 0u;
    uint64_t              cow_forks_total_    = 0u;

    std::vector<uint32_t>              refcount_;
    std::vector<uint32_t>              pin_count_;
    std::vector<uint32_t>              free_list_;
    std::vector<uint32_t>              free_pos_;
    std::vector<std::vector<uint32_t>> page_tab_;
    std::vector<uint32_t>              flat_page_tab_;
    std::vector<uint32_t>              slot_tokens_;
    std::vector<bool>                  slot_active_;
    std::vector<bool>                  slot_identity_ok_;
};

}  // namespace v05
}  // namespace gx
