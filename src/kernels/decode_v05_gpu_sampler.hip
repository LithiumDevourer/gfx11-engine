// src/kernels/decode_v05_gpu_sampler.hip — gfx11-engine v0.5.0 Track S2:
// Zero-D2H GPU Sparse-Penalty + Vocab Bitmask + Distributed TP=1/2 Batched DICE Sampler.
//
// Design invariants (GUARDRAILS.md + Roadmap §1.1 / §4.2):
//   - 100% parameterized on `Spec::*` (`Spec::kVocab`, `Spec::kHeadRowsLoc`, `Spec::kTP`),
//     zero hardcoded `248320` / `124160`, zero bytes added to `gx::tp2::Args`.
//   - Runtime kill-switch: `GX_V05_GPU_SAMPLER` (default `1`, `0` = legacy fallback).
//   - All readback structs are `alignas(16)`, trivially copyable, pinned-host safe (0 pageable D2H).
//   - Every `__global__` kernel begins with `GX_KACQ()`, uses 0 VGPR spills, 0 private scratch,
//     0 `AMDGPUPromoteAlloca`, and 0 grid barriers.
//   - Exact OpenAI/Qwen penalty semantics matching `src/serve/sampler.hpp:118-132`:
//       if (rep != 1.0f) v = (v > 0.0f) ? (v / rep) : (v * rep);
//       if (pres != 0.0f || freq != 0.0f) v -= pres + freq * (float)count;
//   - Exact 0-ULP unpenalized/unmasked parity with `gx_dice::dice_select_topk` and
//     `gx_dice::k_row_gumbel_argmax_ms`, plus exact 2-pass radix-threshold fallback
//     `k_head_radix_tail_ms_v05` when `top_p`/`top_k` extends past the top-256/512 candidates
//     (zero 993 KiB full-logit D2H).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

#include "../common/model_spec.hpp"
#include "../serve/sampler.hpp"

#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#include <hip/hip_runtime.h>
#include "kacq_s50.cuh"
#include "../mtp/dice_prng.hpp"
#endif

namespace gx::v05 {

// ---------------------------------------------------------------------------
// Constants & runtime toggle
// ---------------------------------------------------------------------------
static constexpr int kMaxPenaltyNnz = 16384;
static constexpr int kV05TopkOut    = 256;    // candidates kept per card (512 merged on TP=2)
static constexpr int kV05TopkHist   = 512;    // 1/32 log-unit resolution over [0, 16)
static constexpr int kV05BlockThr   = 256;

// Fixed-point scale for deterministic order-independent GPU bucket mass accumulation (2^44).
// Every term expf((v - mx) * inv_t) is in [0, 1]; sum over <= 2^19 vocab terms fits < 2^63.
static constexpr double kV05MassScale    = 17592186044416.0;
static constexpr double kV05MassInvScale = 1.0 / 17592186044416.0;

inline bool parse_v05_env_default_on(const char* env_val) {
    if (!env_val || !*env_val) return true;
    return !(env_val[0] == '0' && env_val[1] == '\0');
}

// Runtime toggle: GX_V05_GPU_SAMPLER (default 1; 0 = legacy fallback).
inline bool v05_gpu_sampler_enabled() {
    static const bool on = parse_v05_env_default_on(std::getenv("GX_V05_GPU_SAMPLER"));
    return on;
}

template <typename Spec>
constexpr int v05_mask_words() {
    return (Spec::kVocab + 31) / 32;
}

inline int v05_mask_words_runtime(int vocab) {
    return (vocab + 31) / 32;
}

// ---------------------------------------------------------------------------
// Bit-identical DICE PRNG helpers (shared between pure-CPU host and HIP device)
// ---------------------------------------------------------------------------
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
#define GX_V05_HD __host__ __device__ __forceinline__
#else
#define GX_V05_HD inline
#endif

GX_V05_HD uint64_t v05_sm64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

GX_V05_HD float v05_dice_gumbel(uint64_t seed, int abs_pos, int32_t vocab_id) {
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
    return gx_dice::dice_gumbel(seed, abs_pos, vocab_id);
#else
    uint64_t h = v05_sm64(seed ^ 0x517cc1b727220a95ull);
    h = v05_sm64(h ^ ((uint64_t)(uint32_t)abs_pos * 0x9e3779b97f4a7c15ull));
    h = v05_sm64(h ^ ((uint64_t)(uint32_t)vocab_id * 0xbf58476d1ce4e5b9ull));
    const uint32_t x23 = (uint32_t)(h >> 41);
    const float u = ((float)x23 + 0.5f) * (1.0f / 8388608.0f);
    return -std::log(-std::log(u));
#endif
}

// Strictly order-preserving IEEE-754 float32 <-> uint32_t bijection (for finite floats & +-INF).
GX_V05_HD uint32_t f32_to_ord(float x) {
    uint32_t u = 0;
#if defined(__HIP_DEVICE_COMPILE__)
    u = __float_as_uint(x);
#else
    std::memcpy(&u, &x, sizeof(u));
#endif
    const uint32_t mask = (uint32_t)(-(int32_t)(u >> 31)) | 0x80000000u;
    return u ^ mask;
}

GX_V05_HD float ord_to_f32(uint32_t ord) {
    const uint32_t mask = ((ord >> 31) - 1u) | 0x80000000u;
    const uint32_t u = ord ^ mask;
    float x = 0.0f;
#if defined(__HIP_DEVICE_COMPILE__)
    x = __uint_as_float(u);
#else
    std::memcpy(&x, &u, sizeof(x));
#endif
    return x;
}

// ---------------------------------------------------------------------------
// Pinned-host / device POD descriptors (all alignas(16), 0 bytes in gx::tp2::Args)
// ---------------------------------------------------------------------------
struct alignas(8) GpuPenaltyEntry {
    int32_t local_row;
    int32_t count;
};
static_assert(sizeof(GpuPenaltyEntry) == 8, "GpuPenaltyEntry must be 8 B");
static_assert(std::is_trivially_copyable_v<GpuPenaltyEntry>);

struct alignas(16) GpuPenaltyRowDesc {
    const GpuPenaltyEntry* entries = nullptr;  // device pointer to rank-sharded unique entries
    int32_t nnz = 0;                           // <= kMaxPenaltyNnz (0 => skip row)
    float   repetition_penalty = 1.0f;         // 1.0f => inactive
    float   presence_penalty   = 0.0f;         // 0.0f => inactive
    float   frequency_penalty  = 0.0f;         // 0.0f => inactive
    int32_t pad0 = 0;
    int32_t pad1 = 0;
};
static_assert(alignof(GpuPenaltyRowDesc) == 16);
static_assert(std::is_trivially_copyable_v<GpuPenaltyRowDesc>);

struct alignas(16) ArgmaxPinV05 {
    float   val       = -INFINITY;  // best logit or DICE score (-INFINITY if shard all masked)
    int32_t local_idx = -1;         // local row index [0 .. kHeadRowsLoc-1], -1 if none valid
    int32_t pad0      = 0;
    int32_t pad1      = 0;
};
static_assert(sizeof(ArgmaxPinV05) == 16 && alignof(ArgmaxPinV05) == 16);
static_assert(std::is_trivially_copyable_v<ArgmaxPinV05>);

struct alignas(16) TkPinV05 {
    double  mx_scaled         = -INFINITY;  // (double)mx_raw * (double)inv_t
    double  sum_exp           = 0.0;        // exact double sum of expf((v - mx_raw) * inv_t)
    float   mx_raw            = -INFINITY;  // card max finite logit
    float   min_raw           = INFINITY;   // card min finite logit
    float   max_omitted_logit = -INFINITY;  // exact max logit among omitted finite tokens
    int32_t n                 = 0;          // exact count of emitted candidates [0 .. kV05TopkOut]
    int32_t n_finite          = 0;          // count of finite (unmasked) tokens on this card
    int32_t overflow          = 0;          // 1 if any finite token was omitted
    int32_t pad0              = 0;
    int32_t pad1              = 0;
    float   val[kV05TopkOut];               // raw logits of emitted candidates
    int32_t idx[kV05TopkOut];               // local row index [0 .. kHeadRowsLoc-1]
};
static_assert(alignof(TkPinV05) == 16 && (sizeof(TkPinV05) % 16) == 0);
static_assert(std::is_trivially_copyable_v<TkPinV05>);

struct alignas(16) RadixTailRowDesc {
    uint64_t seed        = 42ull;
    int32_t  abs_pos     = 0;
    int32_t  mode        = -1;         // -1 = skip, 0 = radix hist pass, 1 = DICE-in-nucleus argmax
    float    inv_t       = 1.0f;
    float    mx_raw      = -INFINITY;  // global raw max logit
    uint32_t min_p_ord   = 0u;         // exact 0-ULP min_p floor in ordered-u32 (0 = inactive)
    uint32_t prefix_mask = 0u;         // Mode 0: bitmask of already-resolved high bits
    uint32_t prefix_val  = 0u;         // Mode 0: already-resolved high bits
    uint32_t shift       = 24u;        // Mode 0: 24, 16, 8, or 0
    uint32_t tau_ord     = 0u;         // Mode 1: exact boundary logit in ordered-u32
    int32_t  tie_keep    = -1;         // Mode 1: -1 = keep all ties, 0 = none, >0 = first tie_keep
    int32_t  pad0        = 0;
    int32_t  pad1        = 0;
};
static_assert(alignof(RadixTailRowDesc) == 16 && (sizeof(RadixTailRowDesc) % 16) == 0);
static_assert(std::is_trivially_copyable_v<RadixTailRowDesc>);

struct alignas(16) RadixTailPinV05 {
    uint32_t cnt[256];            // Mode 0: exact per-bucket finite token counts
    double   mass[256];           // Mode 0: exact per-bucket unnormalized exp sums
    float    best_sc = -INFINITY; // Mode 1: best DICE score on this card
    int32_t  best_local_idx = -1; // Mode 1: best local row index (-1 if none)
    int32_t  pad0 = 0;
    int32_t  pad1 = 0;
};
static_assert(alignof(RadixTailPinV05) == 16 && (sizeof(RadixTailPinV05) % 16) == 0);
static_assert(std::is_trivially_copyable_v<RadixTailPinV05>);

// ---------------------------------------------------------------------------
// Sampling configuration (pure C++ mirror of gx_dice::DiceSampleCfg + penalties)
// ---------------------------------------------------------------------------
struct V05DiceCfg {
    float    temp  = 0.0f;
    float    top_p = 1.0f;
    float    min_p = 0.0f;
    int      top_k = 0;
    uint64_t seed  = 42ull;

    inline bool is_stochastic() const { return temp > 1e-5f; }
    inline bool is_filtered() const {
        return is_stochastic() && (top_k > 0 || top_p < 1.0f || min_p > 0.0f);
    }

    static inline V05DiceCfg from_sample_params(const gxsrv::SampleParams& sp,
                                                uint64_t default_seed = 42ull) {
        V05DiceCfg c;
        c.temp  = sp.temperature;
        c.top_p = sp.top_p;
        c.min_p = sp.min_p;
        c.top_k = sp.top_k;
        c.seed  = (sp.seed >= 0) ? (uint64_t)sp.seed : default_seed;
        return c;
    }
};

// ---------------------------------------------------------------------------
// Host-side per-slot rank-sharded sparse penalty ring (O(1) incremental append & O(1) reset)
// ---------------------------------------------------------------------------
class SlotPenaltyRingHost {
  public:
    static constexpr int kMaxTP = 2;

    SlotPenaltyRingHost() = default;

    void configure(int vocab, int tp) {
        vocab_ = (vocab > 0) ? vocab : 0;
        tp_ = (tp == 2) ? 2 : 1;
        head_rows_loc_ = (tp_ > 0) ? (vocab_ / tp_) : 0;
        reset();
    }

    template <typename Spec>
    void configure_spec() {
        configure(Spec::kVocab, Spec::kTP);
    }

    // O(1) reset via generation counter (no memset unless gen wraps around 2^32).
    void reset() {
        for (int r = 0; r < kMaxTP; ++r) {
            entries_[r].clear();
            dirty_[r] = false;
        }
        total_tokens_ = 0;
        ++cur_gen_;
        if (cur_gen_ == 0u) {
            std::fill(ht_gen_.begin(), ht_gen_.end(), 0u);
            cur_gen_ = 1u;
        }
    }

    // O(1) amortized incremental append for one global token ID.
    // Filters token into rank r in [0, tp_) where gid in [r * kHeadRowsLoc, (r + 1) * kHeadRowsLoc).
    bool add_token(int32_t gid) {
        if (gid < 0 || gid >= vocab_ || head_rows_loc_ <= 0) return false;
        const int r = (tp_ > 1) ? (gid / head_rows_loc_) : 0;
        if (r < 0 || r >= tp_) return false;
        const int32_t local_row = gid - r * head_rows_loc_;

        ensure_table();
        const size_t mask = ht_gen_.size() - 1u;
        size_t pos = hash_gid(gid) & mask;
        for (;;) {
            if (ht_gen_[pos] != cur_gen_) {
                if ((int)entries_[r].size() >= kMaxPenaltyNnz) {
                    return false;  // ring cap reached cleanly without corruption
                }
                const int32_t idx = (int32_t)entries_[r].size();
                entries_[r].push_back(GpuPenaltyEntry{local_row, 1});
                ht_gen_[pos] = cur_gen_;
                ht_key_[pos] = gid;
                ht_idx_[pos] = idx;
                dirty_[r] = true;
                ++total_tokens_;
                return true;
            }
            if (ht_key_[pos] == gid) {
                entries_[r][(size_t)ht_idx_[pos]].count += 1;
                dirty_[r] = true;
                ++total_tokens_;
                return true;
            }
            pos = (pos + 1u) & mask;
        }
    }

    // O(1) decrement for speculative rollback (keeps slot compact; count == 0 is skipped by GPU).
    bool dec_token(int32_t gid) {
        if (gid < 0 || gid >= vocab_ || head_rows_loc_ <= 0 || ht_gen_.empty()) return false;
        const int r = (tp_ > 1) ? (gid / head_rows_loc_) : 0;
        if (r < 0 || r >= tp_) return false;
        const size_t mask = ht_gen_.size() - 1u;
        size_t pos = hash_gid(gid) & mask;
        for (;;) {
            if (ht_gen_[pos] != cur_gen_) return false;
            if (ht_key_[pos] == gid) {
                int32_t& c = entries_[r][(size_t)ht_idx_[pos]].count;
                if (c > 0) {
                    --c;
                    dirty_[r] = true;
                    if (total_tokens_ > 0) --total_tokens_;
                    return true;
                }
                return false;
            }
            pos = (pos + 1u) & mask;
        }
    }

    void add_all(const std::vector<int64_t>& ids) {
        for (int64_t id : ids) {
            if (id >= 0 && id < (int64_t)vocab_) add_token((int32_t)id);
        }
    }

    void add_all_i32(const int32_t* ids, size_t n) {
        for (size_t i = 0; i < n; ++i) add_token(ids[i]);
    }

    int32_t count_of(int32_t gid) const {
        if (gid < 0 || gid >= vocab_ || head_rows_loc_ <= 0 || ht_gen_.empty()) return 0;
        const int r = (tp_ > 1) ? (gid / head_rows_loc_) : 0;
        if (r < 0 || r >= tp_) return 0;
        const size_t mask = ht_gen_.size() - 1u;
        size_t pos = hash_gid(gid) & mask;
        for (;;) {
            if (ht_gen_[pos] != cur_gen_) return 0;
            if (ht_key_[pos] == gid) return entries_[r][(size_t)ht_idx_[pos]].count;
            pos = (pos + 1u) & mask;
        }
    }

    const GpuPenaltyEntry* rank_data(int rank) const {
        return (rank >= 0 && rank < tp_ && !entries_[rank].empty()) ? entries_[rank].data() : nullptr;
    }
    int32_t rank_nnz(int rank) const {
        return (rank >= 0 && rank < tp_) ? (int32_t)entries_[rank].size() : 0;
    }
    bool rank_dirty(int rank) const { return (rank >= 0 && rank < tp_) ? dirty_[rank] : false; }
    void clear_dirty(int rank) {
        if (rank >= 0 && rank < tp_) dirty_[rank] = false;
    }
    int vocab() const { return vocab_; }
    int tp() const { return tp_; }
    int head_rows_loc() const { return head_rows_loc_; }
    int64_t total_tokens() const { return total_tokens_; }

    GpuPenaltyRowDesc make_host_row_desc(int rank, const gxsrv::SampleParams& sp) const {
        GpuPenaltyRowDesc d;
        d.entries            = rank_data(rank);
        d.nnz                = rank_nnz(rank);
        d.repetition_penalty = sp.repetition_penalty;
        d.presence_penalty   = sp.presence_penalty;
        d.frequency_penalty  = sp.frequency_penalty;
        return d;
    }

  private:
    static inline size_t hash_gid(int32_t gid) {
        uint32_t x = (uint32_t)gid;
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        x *= 0x846ca68bu;
        x ^= x >> 16;
        return (size_t)x;
    }

    void ensure_table() {
        const size_t used = entries_[0].size() + entries_[1].size();
        if (ht_gen_.empty()) {
            alloc_table(1024u);
            return;
        }
        if ((used + 1u) * 2u >= ht_gen_.size() && ht_gen_.size() < 65536u) {
            rehash(ht_gen_.size() * 2u);
        }
    }

    void alloc_table(size_t sz) {
        ht_gen_.assign(sz, 0u);
        ht_key_.assign(sz, 0);
        ht_idx_.assign(sz, 0);
        cur_gen_ = 1u;
    }

    void rehash(size_t new_sz) {
        std::vector<uint32_t> ng(new_sz, 0u);
        std::vector<int32_t>  nk(new_sz, 0);
        std::vector<int32_t>  ni(new_sz, 0);
        const size_t mask = new_sz - 1u;
        for (size_t i = 0; i < ht_gen_.size(); ++i) {
            if (ht_gen_[i] != cur_gen_) continue;
            size_t pos = hash_gid(ht_key_[i]) & mask;
            while (ng[pos] != 0u) pos = (pos + 1u) & mask;
            ng[pos] = 1u;
            nk[pos] = ht_key_[i];
            ni[pos] = ht_idx_[i];
        }
        ht_gen_.swap(ng);
        ht_key_.swap(nk);
        ht_idx_.swap(ni);
        cur_gen_ = 1u;
    }

    int vocab_ = 0;
    int tp_ = 1;
    int head_rows_loc_ = 0;
    int64_t total_tokens_ = 0;
    uint32_t cur_gen_ = 1u;
    std::vector<uint32_t> ht_gen_;
    std::vector<int32_t>  ht_key_;
    std::vector<int32_t>  ht_idx_;
    std::vector<GpuPenaltyEntry> entries_[kMaxTP];
    bool dirty_[kMaxTP] = {false, false};
};

// ===========================================================================
// GPU KERNELS (gfx1100 RDNA3 — GX_KACQ(), 0 spills, 0 priv, 0 PromoteAlloca)
// ===========================================================================
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

// 1) Sparse per-slot OpenAI/Qwen penalty kernel (exact sampler.hpp:118-132 math).
// Launch: dim3(grid_x, T), 256 threads, 0 dynamic LDS.
// Skips inactive rows in O(1); 0 spills, 0 priv, 0 LDS.
template <typename Spec>
__global__ void __launch_bounds__(256)
k_apply_penalties_ms_v05(float* __restrict__ logits_loc,
                         const GpuPenaltyRowDesc* __restrict__ rows_desc) {
    GX_KACQ();
    const int row = (int)blockIdx.y;
    const GpuPenaltyRowDesc d = rows_desc[row];
    const bool do_rep = (d.repetition_penalty != 1.0f);
    const bool do_pf  = (d.presence_penalty != 0.0f || d.frequency_penalty != 0.0f);
    if (d.nnz <= 0 || d.entries == nullptr || (!do_rep && !do_pf)) return;

    float* lg = logits_loc + (size_t)row * (size_t)Spec::kHeadRowsLoc;
    const int stride = (int)(gridDim.x * blockDim.x);
    for (int e_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x); e_idx < d.nnz; e_idx += stride) {
        const GpuPenaltyEntry e = d.entries[e_idx];
        if (e.count <= 0) continue;
        const uint32_t lr = (uint32_t)e.local_row;
        if (lr >= (uint32_t)Spec::kHeadRowsLoc) continue;
        float v = lg[lr];
        if (!(v > -INFINITY)) continue;
        if (do_rep) {
            v = (v > 0.0f) ? (v / d.repetition_penalty) : (v * d.repetition_penalty);
        }
        if (do_pf) {
            v -= d.presence_penalty + d.frequency_penalty * (float)e.count;
        }
        lg[lr] = v;
    }
}

// 2) Vocab bitmask kernel (31.04 kB full-vocab mask per constrained row; nullptr skips row in O(1)).
// Launch: dim3(grid_x, T), 256 threads, 0 dynamic LDS.
// Sets disallowed logits to -INFINITY; 0 spills, 0 priv, 0 LDS.
template <typename Spec>
__global__ void __launch_bounds__(256)
k_apply_vocab_bitmask_ms_v05(float* __restrict__ logits_loc,
                             const uint32_t* const* __restrict__ mask_row_ptrs,
                             int rank) {
    GX_KACQ();
    if (mask_row_ptrs == nullptr) return;
    const int row = (int)blockIdx.y;
    const uint32_t* mask_row = mask_row_ptrs[row];
    if (mask_row == nullptr) return;

    float* lg = logits_loc + (size_t)row * (size_t)Spec::kHeadRowsLoc;
    const int rowbase = rank * Spec::kHeadRowsLoc;
    const int stride  = (int)(gridDim.x * blockDim.x);
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < Spec::kHeadRowsLoc; i += stride) {
        const uint32_t gid = (uint32_t)(rowbase + i);
        const uint32_t w   = mask_row[gid >> 5];
        if (((w >> (gid & 31u)) & 1u) == 0u) {
            lg[i] = -INFINITY;
        }
    }
}

// 3) -INFINITY-safe batched greedy & pure-temp DICE argmax (0-ULP identical to
//    k_row_gumbel_argmax_ms when unmasked/unpenalized).
// Launch: dim3(T), 256 threads, 0 dynamic LDS (static LDS = 2,048 B <= 4 KiB).
template <typename Spec>
__global__ void __launch_bounds__(256)
k_row_gumbel_argmax_ms_v05(const float* __restrict__ logits_loc,
                           int rank,
                           const uint64_t* __restrict__ seeds,
                           const int32_t* __restrict__ abs_pos_arr,
                           const float* __restrict__ inv_t_arr,
                           const uint8_t* __restrict__ active_arr,
                           ArgmaxPinV05* __restrict__ out) {
    GX_KACQ();
    const int row = (int)blockIdx.x;
    if (active_arr != nullptr && active_arr[row] == 0u) return;

    const int tid = (int)threadIdx.x;
    const int rowbase = rank * Spec::kHeadRowsLoc;
    const uint64_t seed = seeds[row];
    const int abs_pos = abs_pos_arr[row];
    const float inv_t = inv_t_arr[row];
    const bool stoch = (inv_t > 0.0f);
    const float* lg = logits_loc + (size_t)row * (size_t)Spec::kHeadRowsLoc;

    float bv = -INFINITY;
    int32_t bi = -1;
    for (int i = tid; i < Spec::kHeadRowsLoc; i += 256) {
        const float raw = lg[i];
        if (raw > -INFINITY) {
            const float v = stoch ? (raw * inv_t + gx_dice::dice_gumbel(seed, abs_pos, rowbase + i)) : raw;
            if (v > bv || (v == bv && (bi < 0 || i < bi))) {
                bv = v;
                bi = i;
            }
        }
    }

    __shared__ float   sv[256];
    __shared__ int32_t si[256];
    sv[tid] = bv;
    si[tid] = bi;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const int o = tid + s;
            const float vo = sv[o];
            const int32_t io = si[o];
            if (vo > sv[tid] || (vo == sv[tid] && vo > -INFINITY && (si[tid] < 0 || io < si[tid]))) {
                sv[tid] = vo;
                si[tid] = io;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out[row].val       = sv[0];
        out[row].local_idx = si[0];
        out[row].pad0      = 0;
        out[row].pad1      = 0;
    }
}

// 4) Distributed TP=1/2 -INFINITY-safe Top-K + exact double LSE + exact overflow tracker.
// Launch: dim3(T), 256 threads, 0 dynamic LDS (static LDS ~ 6,208 B <= 16 KiB).
// Guarantees ZERO top candidates are silently dropped: every emitted candidate is strictly
// above `out->max_omitted_logit` (or `max_omitted_logit == -INFINITY` if all finite fit).
template <typename Spec>
__global__ void __launch_bounds__(256)
k_head_topk_lse_ms_v05(const float* __restrict__ logits_loc,
                       const float* __restrict__ inv_t_arr,
                       TkPinV05* __restrict__ out_arr) {
    GX_KACQ();
    const int row = (int)blockIdx.x;
    const float inv_t = inv_t_arr[row];
    if (!(inv_t > 0.0f)) return;

    const int tid = (int)threadIdx.x;
    const float* lg = logits_loc + (size_t)row * (size_t)Spec::kHeadRowsLoc;
    TkPinV05* out = out_arr + row;

    __shared__ uint32_t s_hist[kV05TopkHist];  // 2,048 B
    __shared__ float    s_cval[kV05TopkOut];   // 1,024 B
    __shared__ int32_t  s_cand[kV05TopkOut];   // 1,024 B
    __shared__ double   s_red[256];            // 2,048 B (reused for float/double/int reductions)
    __shared__ uint32_t s_sn;
    __shared__ int32_t  s_sb;
    __shared__ float    s_mx;
    __shared__ float    s_mn;
    __shared__ int32_t  s_nfin;

    for (int b = tid; b < kV05TopkHist; b += 256) s_hist[b] = 0u;
    if (tid == 0) {
        s_sn = 0u;
        s_sb = 0;
    }

    // Pass A: exact card max, min finite logit, and finite count.
    float lmax = -INFINITY;
    float lmin = INFINITY;
    int32_t lfin = 0;
    for (int i = tid; i < Spec::kHeadRowsLoc; i += 256) {
        const float v = lg[i];
        if (v > -INFINITY) {
            if (v > lmax) lmax = v;
            if (v < lmin) lmin = v;
            ++lfin;
        }
    }

    // Reduce lmax via s_red (cast as float[256]).
    float* red_f = reinterpret_cast<float*>(s_red);
    int32_t* red_i = reinterpret_cast<int32_t*>(s_red);

    red_f[tid] = lmax;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float o = red_f[tid + off];
            if (o > red_f[tid]) red_f[tid] = o;
        }
        __syncthreads();
    }
    if (tid == 0) s_mx = red_f[0];
    __syncthreads();
    const float mx = s_mx;

    // Fast exit if entire shard is masked (-INFINITY).
    if (!(mx > -INFINITY)) {
        for (int k = tid; k < kV05TopkOut; k += 256) {
            out->val[k] = -INFINITY;
            out->idx[k] = -1;
        }
        if (tid == 0) {
            out->mx_scaled         = -INFINITY;
            out->sum_exp           = 0.0;
            out->mx_raw            = -INFINITY;
            out->min_raw           = INFINITY;
            out->max_omitted_logit = -INFINITY;
            out->n                 = 0;
            out->n_finite          = 0;
            out->overflow          = 0;
            out->pad0              = 0;
            out->pad1              = 0;
        }
        return;
    }

    // Reduce lmin.
    red_f[tid] = lmin;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float o = red_f[tid + off];
            if (o < red_f[tid]) red_f[tid] = o;
        }
        __syncthreads();
    }
    if (tid == 0) s_mn = red_f[0];
    __syncthreads();

    // Reduce lfin.
    red_i[tid] = lfin;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) red_i[tid] += red_i[tid + off];
        __syncthreads();
    }
    if (tid == 0) s_nfin = red_i[0];
    __syncthreads();

    // Pass B: 512-bucket histogram (1/32 log-unit bins over [0, 16)) + exact double sum_exp.
    double t_sum = 0.0;
    for (int i = tid; i < Spec::kHeadRowsLoc; i += 256) {
        const float v = lg[i];
        if (v > -INFINITY) {
            const float df = (v - mx) * inv_t;
            t_sum += (double)expf(df);
            const float neg_df32 = -df * 32.0f;
            if (neg_df32 < (float)kV05TopkHist) {
                const int b = (neg_df32 > 0.0f) ? (int)neg_df32 : 0;
                atomicAdd(&s_hist[b], 1u);
            }
        }
    }

    // Deterministic binary-tree double sum reduction (0 FP64 LDS atomics).
    s_red[tid] = t_sum;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) s_red[tid] += s_red[tid + off];
        __syncthreads();
    }
    const double card_sum = s_red[0];

    // Pass C: find first bucket `sb` whose inclusion would exceed `kV05TopkOut`.
    // Every element in buckets [0 .. sb - 1] is strictly guaranteed to fit with 0 drops.
    if (tid == 0) {
        uint32_t cum = 0u;
        int32_t b = 0;
        for (; b < kV05TopkHist; ++b) {
            const uint32_t c = s_hist[b];
            if (cum + c > (uint32_t)kV05TopkOut) break;
            cum += c;
        }
        s_sb = b;
    }
    __syncthreads();
    const int32_t sb = s_sb;

    // Pass D: collect all strictly-above candidates (b < sb) and track exact max_omitted_logit.
    float t_max_omit = -INFINITY;
    for (int i = tid; i < Spec::kHeadRowsLoc; i += 256) {
        const float v = lg[i];
        if (v > -INFINITY) {
            const float df = (v - mx) * inv_t;
            const float neg_df32 = -df * 32.0f;
            const int b = (neg_df32 < (float)kV05TopkHist)
                              ? ((neg_df32 > 0.0f) ? (int)neg_df32 : 0)
                              : kV05TopkHist;
            if (b < sb) {
                const uint32_t k = atomicAdd(&s_sn, 1u);
                if (k < (uint32_t)kV05TopkOut) {
                    s_cval[k] = v;
                    s_cand[k] = i;
                }
            } else {
                if (v > t_max_omit) t_max_omit = v;
            }
        }
    }
    __syncthreads();

    // Reduce exact max_omitted_logit across block.
    red_f[tid] = t_max_omit;
    __syncthreads();
    for (int off = 128; off > 0; off >>= 1) {
        if (tid < off) {
            const float o = red_f[tid + off];
            if (o > red_f[tid]) red_f[tid] = o;
        }
        __syncthreads();
    }
    const float max_omit = red_f[0];
    const int32_t n_emit = (s_sn > (uint32_t)kV05TopkOut) ? kV05TopkOut : (int32_t)s_sn;

    // Flush directly into pinned host TkPinV05 record.
    for (int k = tid; k < kV05TopkOut; k += 256) {
        if (k < n_emit) {
            out->val[k] = s_cval[k];
            out->idx[k] = s_cand[k];
        } else {
            out->val[k] = -INFINITY;
            out->idx[k] = -1;
        }
    }
    if (tid == 0) {
        out->mx_scaled         = (double)mx * (double)inv_t;
        out->sum_exp           = card_sum;
        out->mx_raw            = mx;
        out->min_raw           = s_mn;
        out->max_omitted_logit = max_omit;
        out->n                 = n_emit;
        out->n_finite          = s_nfin;
        out->overflow          = (max_omit > -INFINITY) ? 1 : 0;
        out->pad0              = 0;
        out->pad1              = 0;
    }
}

// 5) Rare-tail (< 0.01%) exact 2-mode radix-threshold / DICE-in-nucleus GPU kernel.
//    Mode 0: 256-bucket byte-radix histogram of (count, fixed-point exp mass) for exact global
//            threshold discovery across TP=1/2 with 3 KiB pinned readback (0 full-logit D2H).
//    Mode 1: Exact thresholded GPU DICE argmax over V_keep = {ord > tau_ord} U first `tie_keep`
//            entries with {ord == tau_ord} in ascending local index order.
// Launch: dim3(T), 256 threads, 0 dynamic LDS (static LDS ~ 5,184 B <= 16 KiB).
template <typename Spec>
__global__ void __launch_bounds__(256)
k_head_radix_tail_ms_v05(const float* __restrict__ logits_loc,
                         int rank,
                         const RadixTailRowDesc* __restrict__ desc_arr,
                         RadixTailPinV05* __restrict__ out_arr) {
    GX_KACQ();
    const int row = (int)blockIdx.x;
    const RadixTailRowDesc d = desc_arr[row];
    if (d.mode < 0) return;

    const int tid = (int)threadIdx.x;
    const float* lg = logits_loc + (size_t)row * (size_t)Spec::kHeadRowsLoc;
    RadixTailPinV05* out = out_arr + row;

    __shared__ uint32_t           s_cnt[256];      // 1,024 B
    __shared__ unsigned long long s_mass_fp[256];  // 2,048 B
    __shared__ float              s_bv[256];       // 1,024 B
    __shared__ int32_t            s_bi[256];       // 1,024 B
    __shared__ int32_t            s_win_chunk;
    __shared__ int32_t            s_rem_in_chunk;
    __shared__ int32_t            s_max_tie_i;

    if (d.mode == 0) {
        s_cnt[tid]     = 0u;
        s_mass_fp[tid] = 0ull;
        __syncthreads();

        const float inv_t = d.inv_t;
        const float mx_raw = d.mx_raw;
        const uint32_t min_p_ord = d.min_p_ord;
        const uint32_t pmask = d.prefix_mask;
        const uint32_t pval  = d.prefix_val;
        const uint32_t shift = d.shift;

        for (int i = tid; i < Spec::kHeadRowsLoc; i += 256) {
            const float v = lg[i];
            if (!(v > -INFINITY)) continue;
            const uint32_t ord = f32_to_ord(v);
            if (ord < min_p_ord) continue;
            if ((ord & pmask) != pval) continue;
            const uint32_t b = (ord >> shift) & 255u;
            const double e = (double)expf((v - mx_raw) * inv_t);
            const unsigned long long fp = (unsigned long long)(e * kV05MassScale + 0.5);
            atomicAdd(&s_cnt[b], 1u);
            atomicAdd(&s_mass_fp[b], fp);
        }
        __syncthreads();

        out->cnt[tid]  = s_cnt[tid];
        out->mass[tid] = (double)s_mass_fp[tid] * kV05MassInvScale;
        return;
    }

    // Mode 1: exact thresholded DICE argmax inside V_keep.
    const uint32_t tau_ord = d.tau_ord;
    const int32_t  tie_keep = d.tie_keep;
    const int      rowbase = rank * Spec::kHeadRowsLoc;
    const int32_t  chunk_lo = (int32_t)(((int64_t)tid * (int64_t)Spec::kHeadRowsLoc) / 256);
    const int32_t  chunk_hi = (int32_t)(((int64_t)(tid + 1) * (int64_t)Spec::kHeadRowsLoc) / 256);

    int32_t max_tie_i = -1;
    if (tie_keep < 0) {
        max_tie_i = Spec::kHeadRowsLoc;  // keep ALL ties on this card
    } else if (tie_keep > 0) {
        // Exact contiguous chunk scan to find the `tie_keep`-th index with ord == tau_ord.
        uint32_t c_chunk = 0u;
        for (int32_t i = chunk_lo; i < chunk_hi; ++i) {
            const float v = lg[i];
            if (v > -INFINITY && f32_to_ord(v) == tau_ord) ++c_chunk;
        }
        s_cnt[tid] = c_chunk;
        __syncthreads();

        if (tid == 0) {
            int32_t acc = 0;
            int32_t wc = -1;
            int32_t rem = 0;
            for (int c = 0; c < 256; ++c) {
                const int32_t cc = (int32_t)s_cnt[c];
                if (acc + cc >= tie_keep) {
                    wc = c;
                    rem = tie_keep - acc;
                    break;
                }
                acc += cc;
            }
            s_win_chunk    = wc;
            s_rem_in_chunk = rem;
            s_max_tie_i    = (wc < 0) ? Spec::kHeadRowsLoc : -1;
        }
        __syncthreads();

        if (s_win_chunk >= 0 && tid == s_win_chunk) {
            int32_t seen = 0;
            int32_t found = -1;
            for (int32_t i = chunk_lo; i < chunk_hi; ++i) {
                const float v = lg[i];
                if (v > -INFINITY && f32_to_ord(v) == tau_ord) {
                    ++seen;
                    if (seen == s_rem_in_chunk) {
                        found = i;
                        break;
                    }
                }
            }
            s_max_tie_i = found;
        }
        __syncthreads();
        max_tie_i = s_max_tie_i;
    }

    const float inv_t = d.inv_t;
    const uint64_t seed = d.seed;
    const int abs_pos = d.abs_pos;
    float bv = -INFINITY;
    int32_t bi = -1;
    for (int i = tid; i < Spec::kHeadRowsLoc; i += 256) {
        const float v = lg[i];
        if (!(v > -INFINITY)) continue;
        const uint32_t ord = f32_to_ord(v);
        if (ord > tau_ord || (ord == tau_ord && i <= max_tie_i)) {
            const float sc = v * inv_t + gx_dice::dice_gumbel(seed, abs_pos, rowbase + i);
            if (sc > bv || (sc == bv && (bi < 0 || i < bi))) {
                bv = sc;
                bi = i;
            }
        }
    }

    s_bv[tid] = bv;
    s_bi[tid] = bi;
    __syncthreads();

    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) {
            const int o = tid + s;
            const float vo = s_bv[o];
            const int32_t io = s_bi[o];
            if (vo > s_bv[tid] || (vo == s_bv[tid] && vo > -INFINITY && (s_bi[tid] < 0 || io < s_bi[tid]))) {
                s_bv[tid] = vo;
                s_bi[tid] = io;
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        out->best_sc        = s_bv[0];
        out->best_local_idx = s_bi[0];
        out->pad0           = 0;
        out->pad1           = 0;
    }
}

#endif  // defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)

// ===========================================================================
// HOST PURE-C++ REFERENCE, PRODUCTION MERGE & RADIX-TAIL CONTROLLER
// (Runnable on CPU without a GPU; used both in production serving & host oracles)
// ===========================================================================

// Exact OpenAI/Qwen sparse penalty host mirror matching k_apply_penalties_ms_v05 & sampler.hpp:118-132.
inline void v05_apply_penalties_host(float* logits_loc, int head_rows_loc,
                                     const GpuPenaltyEntry* entries, int32_t nnz,
                                     float repetition_penalty, float presence_penalty,
                                     float frequency_penalty) {
    const bool do_rep = (repetition_penalty != 1.0f);
    const bool do_pf  = (presence_penalty != 0.0f || frequency_penalty != 0.0f);
    if (!logits_loc || !entries || nnz <= 0 || (!do_rep && !do_pf)) return;
    for (int32_t k = 0; k < nnz; ++k) {
        const GpuPenaltyEntry e = entries[k];
        if (e.count <= 0) continue;
        if (e.local_row < 0 || e.local_row >= head_rows_loc) continue;
        float v = logits_loc[e.local_row];
        if (!(v > -INFINITY)) continue;
        if (do_rep) {
            v = (v > 0.0f) ? (v / repetition_penalty) : (v * repetition_penalty);
        }
        if (do_pf) {
            v -= presence_penalty + frequency_penalty * (float)e.count;
        }
        logits_loc[e.local_row] = v;
    }
}

// Exact bitmask host mirror matching k_apply_vocab_bitmask_ms_v05.
inline void v05_apply_bitmask_host(float* logits_loc, int head_rows_loc,
                                   const uint32_t* mask_row, int rank) {
    if (!logits_loc || !mask_row) return;
    const int rowbase = rank * head_rows_loc;
    for (int i = 0; i < head_rows_loc; ++i) {
        const uint32_t gid = (uint32_t)(rowbase + i);
        const uint32_t w   = mask_row[gid >> 5];
        if (((w >> (gid & 31u)) & 1u) == 0u) {
            logits_loc[i] = -INFINITY;
        }
    }
}

// Exact 0-ULP IEEE-754 float32 threshold for min_p in ordered-u32 space:
// smallest ord <= f32_to_ord(mx_raw) such that exp((ord_to_f32(ord) - mx_raw) * inv_t) >= min_p.
inline uint32_t v05_compute_min_p_ord(float mx_raw, float inv_t, float min_p) {
    if (!(min_p > 0.0f) || !(mx_raw > -INFINITY) || !(inv_t > 0.0f)) return 0u;
    const uint32_t hi_init = f32_to_ord(mx_raw);
    if (min_p >= 1.0f) return hi_init;
    const double mx_scaled = (double)mx_raw * (double)inv_t;
    const double min_p_d   = (double)min_p;
    uint32_t lo = 1u;  // strictly above -INFINITY (0x007FFFFFu is -FLT_MAX; 0x00800000u is -INFINITY)
    // Ordered u32 for finite floats: -FLT_MAX = 0x00800000u, +FLT_MAX = 0xFF7FFFFFu, -INF = 0x007FFFFFu
    lo = f32_to_ord(-std::numeric_limits<float>::max());
    uint32_t hi = hi_init;
    while (lo < hi) {
        const uint32_t mid = lo + ((hi - lo) >> 1);
        const float v = ord_to_f32(mid);
        const double ratio = std::exp((double)v * (double)inv_t - mx_scaled);
        if (ratio < min_p_d) {
            lo = mid + 1u;
        } else {
            hi = mid;
        }
    }
    return lo;
}

// Exact host mirror of gx_dice::dice_select_topk (0-ULP identical arithmetic!).
inline int32_t v05_dice_select_candidates(const float* val, const int32_t* idx, int nc,
                                          double mx_scaled, double sum_exp,
                                          const V05DiceCfg& cfg, int abs_pos) {
    if (nc <= 0 || !(sum_exp > 0.0)) return 0;
    const float inv_t = 1.0f / cfg.temp;
    std::vector<int> ord((size_t)nc);
    for (int i = 0; i < nc; ++i) ord[(size_t)i] = i;
    std::sort(ord.begin(), ord.end(), [&](int a, int b) {
        if (val[a] != val[b]) return val[a] > val[b];
        return idx[a] < idx[b];
    });
    const size_t want = (cfg.top_k > 0 && cfg.top_k < nc) ? (size_t)cfg.top_k : (size_t)nc;
    ord.resize(want);

    std::vector<double> pv(ord.size());
    for (size_t k = 0; k < ord.size(); ++k) {
        pv[k] = std::exp((double)val[(size_t)ord[k]] * (double)inv_t - mx_scaled) / sum_exp;
    }

    const double pmax = pv[0];
    double acc = 0.0;
    int32_t best_id = idx[(size_t)ord[0]];
    float best_sc = -INFINITY;
    for (size_t k = 0; k < ord.size(); ++k) {
        if (k > 0 && cfg.min_p > 0.0f && pv[k] < (double)cfg.min_p * pmax) break;
        const int32_t gid = idx[(size_t)ord[k]];
        const float sc = val[(size_t)ord[k]] * inv_t + v05_dice_gumbel(cfg.seed, abs_pos, gid);
        if (sc > best_sc || (sc == best_sc && gid < best_id)) {
            best_sc = sc;
            best_id = gid;
        }
        acc += pv[k];
        if (cfg.top_p < 1.0f && acc >= (double)cfg.top_p) break;
    }
    return best_id;
}

// Host merge of ArgmaxPinV05 across TP=1/2 cards (greedy or pure-temp DICE).
inline int32_t v05_merge_argmax_pins(const ArgmaxPinV05* pins, int tp, int head_rows_loc) {
    float best_v = -INFINITY;
    int32_t best_gid = -1;
    for (int r = 0; r < tp; ++r) {
        if (pins[r].local_idx < 0 || !(pins[r].val > -INFINITY)) continue;
        const int32_t gid = r * head_rows_loc + pins[r].local_idx;
        if (pins[r].val > best_v || (pins[r].val == best_v && (best_gid < 0 || gid < best_gid))) {
            best_v   = pins[r].val;
            best_gid = gid;
        }
    }
    return (best_gid >= 0) ? best_gid : 0;
}

struct V05MergeResult {
    int32_t tok             = 0;
    bool    tail_mass_ok    = true;       // false => invoke k_head_radix_tail_ms_v05 fallback
    float   global_mx_raw   = -INFINITY;
    float   global_min_raw  = INFINITY;
    double  global_mx_scaled = -INFINITY;
    double  global_sum_exp  = 0.0;
    int32_t total_finite    = 0;
};

// Production distributed TP=1/2 merge + certified sufficiency check + DICE draw.
// When `tail_mass_ok == true`, `tok` is 100% mathematically proven identical to full-vocab DICE.
// When `tail_mass_ok == false`, caller runs the 2-mode radix-tail fallback (zero full-logit D2H).
inline V05MergeResult v05_merge_and_sample_dice(const TkPinV05* card_pins, int tp,
                                                int head_rows_loc,
                                                const V05DiceCfg& cfg, int abs_pos) {
    V05MergeResult res;
    if (!card_pins || tp <= 0) return res;

    // 1. Combine exact global max, min, finite count, and exact double sum_exp.
    float mx_raw = -INFINITY;
    float mn_raw = INFINITY;
    float omit_max = -INFINITY;
    int32_t tot_fin = 0;
    for (int r = 0; r < tp; ++r) {
        if (card_pins[r].mx_raw > mx_raw) mx_raw = card_pins[r].mx_raw;
        if (card_pins[r].min_raw < mn_raw) mn_raw = card_pins[r].min_raw;
        if (card_pins[r].max_omitted_logit > omit_max) omit_max = card_pins[r].max_omitted_logit;
        tot_fin += card_pins[r].n_finite;
    }
    res.global_mx_raw  = mx_raw;
    res.global_min_raw = mn_raw;
    res.total_finite   = tot_fin;

    if (!(mx_raw > -INFINITY) || tot_fin <= 0) {
        res.tok = 0;
        res.tail_mass_ok = true;
        return res;
    }

    const float inv_t = 1.0f / cfg.temp;
    const double mx_scaled = (double)mx_raw * (double)inv_t;
    double sum_exp = 0.0;
    for (int r = 0; r < tp; ++r) {
        if (card_pins[r].sum_exp > 0.0 && card_pins[r].mx_raw > -INFINITY) {
            sum_exp += card_pins[r].sum_exp *
                       std::exp((double)card_pins[r].mx_raw * (double)inv_t - mx_scaled);
        }
    }
    res.global_mx_scaled = mx_scaled;
    res.global_sum_exp   = sum_exp;
    if (!(sum_exp > 0.0)) {
        res.tok = 0;
        res.tail_mass_ok = true;
        return res;
    }

    // 2. Gather all emitted candidates across ranks and sort descending by (val, -gid).
    float   vbuf[2 * kV05TopkOut];
    int32_t ibuf[2 * kV05TopkOut];
    int nc = 0;
    for (int r = 0; r < tp; ++r) {
        const int lim = std::max(0, std::min(card_pins[r].n, kV05TopkOut));
        for (int i = 0; i < lim; ++i) {
            if (card_pins[r].idx[i] < 0) continue;
            if (!(card_pins[r].val[i] > -INFINITY)) continue;
            vbuf[nc] = card_pins[r].val[i];
            ibuf[nc] = r * head_rows_loc + card_pins[r].idx[i];
            ++nc;
        }
    }

    if (nc <= 0) {
        res.tail_mass_ok = false;
        return res;
    }

    int ord[2 * kV05TopkOut];
    for (int i = 0; i < nc; ++i) ord[i] = i;
    std::sort(ord, ord + nc, [&](int a, int b) {
        if (vbuf[a] != vbuf[b]) return vbuf[a] > vbuf[b];
        return ibuf[a] < ibuf[b];
    });

    // 3. Certified prefix: every candidate strictly greater than `omit_max` (or all if omit_max == -INF).
    int n_cert = 0;
    if (!(omit_max > -INFINITY)) {
        n_cert = nc;
    } else {
        while (n_cert < nc && vbuf[ord[n_cert]] > omit_max) ++n_cert;
    }
    if (n_cert <= 0) {
        res.tail_mass_ok = false;
        return res;
    }

    // 4. Walk certified prefix with exact top_k -> min_p -> top_p + DICE argmax.
    const double pmax = std::exp((double)vbuf[ord[0]] * (double)inv_t - mx_scaled) / sum_exp;
    double acc = 0.0;
    int32_t best_id = ibuf[ord[0]];
    float   best_sc = -INFINITY;
    bool    saturated = false;
    const int k_cap = (cfg.top_k > 0) ? cfg.top_k : tot_fin;

    for (int k = 0; k < n_cert; ++k) {
        const float  vk  = vbuf[ord[k]];
        const double pvk = std::exp((double)vk * (double)inv_t - mx_scaled) / sum_exp;
        if (k > 0 && cfg.min_p > 0.0f && pvk < (double)cfg.min_p * pmax) {
            saturated = true;
            break;
        }
        const int32_t gid = ibuf[ord[k]];
        const float sc = vk * inv_t + v05_dice_gumbel(cfg.seed, abs_pos, gid);
        if (sc > best_sc || (sc == best_sc && gid < best_id)) {
            best_sc = sc;
            best_id = gid;
        }
        acc += pvk;
        if (cfg.top_p < 1.0f && acc >= (double)cfg.top_p) {
            saturated = true;
            break;
        }
        if (k + 1 >= k_cap) {
            saturated = true;
            break;
        }
    }

    if (!saturated) {
        if (!(omit_max > -INFINITY)) {
            // Every finite token in the entire vocabulary was emitted into vbuf.
            saturated = true;
        } else if (cfg.min_p > 0.0f) {
            // If even the highest omitted token fails min_p, no omitted token can enter V_keep.
            const double p_omit = std::exp((double)omit_max * (double)inv_t - mx_scaled) / sum_exp;
            if (p_omit < (double)cfg.min_p * pmax) {
                saturated = true;
            }
        }
    }

    res.tok          = best_id;
    res.tail_mass_ok = saturated;
    return res;
}

// ---------------------------------------------------------------------------
// Host controller for the rare-tail exact radix-threshold + DICE-in-nucleus path
// ---------------------------------------------------------------------------
struct V05RadixTailState {
    uint64_t seed         = 42ull;
    int32_t  abs_pos      = 0;
    float    inv_t        = 1.0f;
    float    mx_raw       = -INFINITY;
    double   sum_exp      = 0.0;
    float    top_p        = 1.0f;
    int32_t  top_k        = 0;
    uint32_t min_p_ord    = 0u;
    uint32_t prefix_mask  = 0u;
    uint32_t prefix_val   = 0u;
    uint32_t shift        = 24u;
    int64_t  acc_cnt      = 0;
    double   acc_mass     = 0.0;
    bool     ready_mode1  = false;
    uint32_t tau_ord      = 0u;
    int32_t  tie_keep[2]  = {-1, -1};

    void init(const V05MergeResult& mr, const V05DiceCfg& cfg, int abs_pos_in) {
        seed     = cfg.seed;
        abs_pos  = abs_pos_in;
        inv_t    = 1.0f / cfg.temp;
        mx_raw   = mr.global_mx_raw;
        sum_exp  = mr.global_sum_exp;
        top_p    = cfg.top_p;
        top_k    = (cfg.top_p <= 0.0f) ? 1 : cfg.top_k;
        min_p_ord = v05_compute_min_p_ord(mx_raw, inv_t, cfg.min_p);
        acc_cnt  = 0;
        acc_mass = 0.0;
        ready_mode1 = false;
        tau_ord  = min_p_ord;
        tie_keep[0] = -1;
        tie_keep[1] = -1;

        // Shortcut when all finite logits are identical (0 histogram passes needed if top_k/top_p
        // uses total_finite, or start directly at the highest differing byte between min and max).
        const uint32_t hi_ord = f32_to_ord(mr.global_mx_raw);
        const uint32_t lo_ord = (mr.global_min_raw < INFINITY)
                                    ? std::max(min_p_ord, f32_to_ord(mr.global_min_raw))
                                    : min_p_ord;
        const uint32_t diff = hi_ord ^ lo_ord;
        if ((diff & 0xFF000000u) != 0u) {
            prefix_mask = 0x00000000u;
            prefix_val  = 0x00000000u;
            shift       = 24u;
        } else if ((diff & 0x00FF0000u) != 0u) {
            prefix_mask = 0xFF000000u;
            prefix_val  = hi_ord & 0xFF000000u;
            shift       = 16u;
        } else if ((diff & 0x0000FF00u) != 0u) {
            prefix_mask = 0xFFFF0000u;
            prefix_val  = hi_ord & 0xFFFF0000u;
            shift       = 8u;
        } else {
            prefix_mask = 0xFFFFFF00u;
            prefix_val  = hi_ord & 0xFFFFFF00u;
            shift       = 0u;
        }

        // Unfiltered tail (top_k == 0 && top_p >= 1.0f): keep everything >= min_p_ord directly!
        if (top_k <= 0 && top_p >= 1.0f) {
            ready_mode1 = true;
            tau_ord = min_p_ord;
            tie_keep[0] = -1;
            tie_keep[1] = -1;
        }
    }

    RadixTailRowDesc make_desc(int rank) const {
        RadixTailRowDesc d;
        d.seed        = seed;
        d.abs_pos     = abs_pos;
        d.mode        = ready_mode1 ? 1 : 0;
        d.inv_t       = inv_t;
        d.mx_raw      = mx_raw;
        d.min_p_ord   = min_p_ord;
        d.prefix_mask = prefix_mask;
        d.prefix_val  = prefix_val;
        d.shift       = shift;
        d.tau_ord     = tau_ord;
        d.tie_keep    = (rank >= 0 && rank < 2) ? tie_keep[rank] : -1;
        return d;
    }

    // Consume Mode 0 histogram pins from ranks 0..tp-1 and advance toward Mode 1.
    void step_hist(const RadixTailPinV05* pins, int tp) {
        if (ready_mode1) return;
        int hit_b = -1;
        for (int b = 255; b >= 0; --b) {
            const uint64_t bc = (uint64_t)pins[0].cnt[b] + ((tp > 1) ? (uint64_t)pins[1].cnt[b] : 0ull);
            if (bc == 0ull) continue;
            const double bm = pins[0].mass[b] + ((tp > 1) ? pins[1].mass[b] : 0.0);
            const bool hit_k = (top_k > 0) && (acc_cnt + (int64_t)bc >= (int64_t)top_k);
            const bool hit_p = (top_p < 1.0f) && ((acc_mass + bm) / sum_exp >= (double)top_p);
            if (hit_k || hit_p) {
                hit_b = b;
                break;
            }
            acc_cnt  += (int64_t)bc;
            acc_mass += bm;
        }

        if (hit_b < 0) {
            // All min_p-eligible tokens combined fall below top_p / top_k => keep all >= min_p_ord.
            ready_mode1 = true;
            tau_ord     = min_p_ord;
            tie_keep[0] = -1;
            tie_keep[1] = -1;
            return;
        }

        prefix_val  |= ((uint32_t)hit_b << shift);
        prefix_mask |= (0xFFu << shift);

        if (shift > 0u) {
            shift -= 8u;
            return;
        }

        // Exact 32-bit float boundary resolved! Compute exact tie count to keep per rank.
        tau_ord = prefix_val;
        const int64_t c0 = (int64_t)pins[0].cnt[hit_b];
        const int64_t c1 = (tp > 1) ? (int64_t)pins[1].cnt[hit_b] : 0;
        const int64_t bc = c0 + c1;

        int64_t need = bc;
        if (top_k > 0) {
            const int64_t need_k = std::max<int64_t>(1, (int64_t)top_k - acc_cnt);
            if (need_k < need) need = need_k;
        }
        if (top_p < 1.0f) {
            const float tau_v = ord_to_f32(tau_ord);
            const double p_tie = std::exp((double)tau_v * (double)inv_t -
                                          (double)mx_raw * (double)inv_t) /
                                 sum_exp;
            const double base_p = acc_mass / sum_exp;
            int64_t need_p = bc;
            if (p_tie > 0.0) {
                if (base_p >= (double)top_p) {
                    need_p = (acc_cnt == 0) ? 1 : 0;
                } else {
                    const double est = std::ceil(((double)top_p - base_p) / p_tie);
                    int64_t n0 = (est > (double)bc) ? bc : std::max<int64_t>(1, (int64_t)est);
                    while (n0 > 1 && base_p + (double)(n0 - 1) * p_tie >= (double)top_p) --n0;
                    while (n0 < bc && base_p + (double)n0 * p_tie < (double)top_p) ++n0;
                    need_p = n0;
                }
            }
            if (need_p < need) need = need_p;
        }
        if (acc_cnt == 0 && need < 1) need = 1;
        if (need < 0) need = 0;

        tie_keep[0] = (int32_t)std::min<int64_t>(need, c0);
        tie_keep[1] = (int32_t)std::max<int64_t>(0, need - c0);
        ready_mode1 = true;
    }

    static inline int32_t finish_mode1(const RadixTailPinV05* pins, int tp, int head_rows_loc) {
        float best_sc = -INFINITY;
        int32_t best_gid = -1;
        for (int r = 0; r < tp; ++r) {
            if (pins[r].best_local_idx < 0 || !(pins[r].best_sc > -INFINITY)) continue;
            const int32_t gid = r * head_rows_loc + pins[r].best_local_idx;
            if (pins[r].best_sc > best_sc ||
                (pins[r].best_sc == best_sc && (best_gid < 0 || gid < best_gid))) {
                best_sc  = pins[r].best_sc;
                best_gid = gid;
            }
        }
        return (best_gid >= 0) ? best_gid : 0;
    }
};

// ---------------------------------------------------------------------------
// Pure-CPU exact mirrors of GPU shard kernels (for host oracle testing without a GPU)
// ---------------------------------------------------------------------------
inline ArgmaxPinV05 v05_row_gumbel_argmax_shard_host(const float* lg, int head_rows_loc, int rank,
                                                     uint64_t seed, int abs_pos, float inv_t) {
    const int rowbase = rank * head_rows_loc;
    const bool stoch = (inv_t > 0.0f);
    float bv = -INFINITY;
    int32_t bi = -1;
    for (int i = 0; i < head_rows_loc; ++i) {
        const float raw = lg[i];
        if (raw > -INFINITY) {
            const float v = stoch ? (raw * inv_t + v05_dice_gumbel(seed, abs_pos, rowbase + i)) : raw;
            if (v > bv || (v == bv && (bi < 0 || i < bi))) {
                bv = v;
                bi = i;
            }
        }
    }
    ArgmaxPinV05 out;
    out.val = bv;
    out.local_idx = bi;
    return out;
}

inline TkPinV05 v05_head_topk_lse_shard_host(const float* lg, int head_rows_loc, float inv_t) {
    TkPinV05 out{};
    for (int k = 0; k < kV05TopkOut; ++k) {
        out.val[k] = -INFINITY;
        out.idx[k] = -1;
    }
    float mx = -INFINITY;
    float mn = INFINITY;
    int32_t nfin = 0;
    for (int i = 0; i < head_rows_loc; ++i) {
        const float v = lg[i];
        if (v > -INFINITY) {
            if (v > mx) mx = v;
            if (v < mn) mn = v;
            ++nfin;
        }
    }
    if (!(mx > -INFINITY)) {
        out.mx_scaled = -INFINITY;
        out.sum_exp = 0.0;
        out.mx_raw = -INFINITY;
        out.min_raw = INFINITY;
        out.max_omitted_logit = -INFINITY;
        out.n = 0;
        out.n_finite = 0;
        out.overflow = 0;
        return out;
    }

    uint32_t hist[kV05TopkHist] = {0};
    double sum = 0.0;
    for (int i = 0; i < head_rows_loc; ++i) {
        const float v = lg[i];
        if (v > -INFINITY) {
            const float df = (v - mx) * inv_t;
            sum += (double)std::exp(df);
            const float neg_df32 = -df * 32.0f;
            if (neg_df32 < (float)kV05TopkHist) {
                const int b = (neg_df32 > 0.0f) ? (int)neg_df32 : 0;
                ++hist[b];
            }
        }
    }

    uint32_t cum = 0u;
    int32_t sb = 0;
    for (; sb < kV05TopkHist; ++sb) {
        if (cum + hist[sb] > (uint32_t)kV05TopkOut) break;
        cum += hist[sb];
    }

    int32_t sn = 0;
    float max_omit = -INFINITY;
    for (int i = 0; i < head_rows_loc; ++i) {
        const float v = lg[i];
        if (v > -INFINITY) {
            const float df = (v - mx) * inv_t;
            const float neg_df32 = -df * 32.0f;
            const int b = (neg_df32 < (float)kV05TopkHist)
                              ? ((neg_df32 > 0.0f) ? (int)neg_df32 : 0)
                              : kV05TopkHist;
            if (b < sb) {
                if (sn < kV05TopkOut) {
                    out.val[sn] = v;
                    out.idx[sn] = i;
                    ++sn;
                }
            } else {
                if (v > max_omit) max_omit = v;
            }
        }
    }

    out.mx_scaled         = (double)mx * (double)inv_t;
    out.sum_exp           = sum;
    out.mx_raw            = mx;
    out.min_raw           = mn;
    out.max_omitted_logit = max_omit;
    out.n                 = sn;
    out.n_finite          = nfin;
    out.overflow          = (max_omit > -INFINITY) ? 1 : 0;
    return out;
}

inline RadixTailPinV05 v05_head_radix_tail_shard_host(const float* lg, int head_rows_loc,
                                                      int rank, const RadixTailRowDesc& d) {
    RadixTailPinV05 out{};
    std::memset(out.cnt, 0, sizeof(out.cnt));
    for (int b = 0; b < 256; ++b) out.mass[b] = 0.0;
    out.best_sc = -INFINITY;
    out.best_local_idx = -1;
    if (d.mode < 0) return out;

    if (d.mode == 0) {
        uint64_t mass_fp[256] = {0};
        for (int i = 0; i < head_rows_loc; ++i) {
            const float v = lg[i];
            if (!(v > -INFINITY)) continue;
            const uint32_t ord = f32_to_ord(v);
            if (ord < d.min_p_ord) continue;
            if ((ord & d.prefix_mask) != d.prefix_val) continue;
            const uint32_t b = (ord >> d.shift) & 255u;
            const double e = (double)std::exp((v - d.mx_raw) * d.inv_t);
            const uint64_t fp = (uint64_t)(e * kV05MassScale + 0.5);
            out.cnt[b] += 1u;
            mass_fp[b] += fp;
        }
        for (int b = 0; b < 256; ++b) {
            out.mass[b] = (double)mass_fp[b] * kV05MassInvScale;
        }
        return out;
    }

    // Mode 1: exact thresholded DICE argmax matching k_head_radix_tail_ms_v05.
    int32_t max_tie_i = -1;
    if (d.tie_keep < 0) {
        max_tie_i = head_rows_loc;
    } else if (d.tie_keep > 0) {
        int32_t seen = 0;
        for (int i = 0; i < head_rows_loc; ++i) {
            const float v = lg[i];
            if (v > -INFINITY && f32_to_ord(v) == d.tau_ord) {
                ++seen;
                if (seen == d.tie_keep) {
                    max_tie_i = i;
                    break;
                }
            }
        }
        if (seen < d.tie_keep) max_tie_i = head_rows_loc;
    }

    const int rowbase = rank * head_rows_loc;
    float bv = -INFINITY;
    int32_t bi = -1;
    for (int i = 0; i < head_rows_loc; ++i) {
        const float v = lg[i];
        if (!(v > -INFINITY)) continue;
        const uint32_t ord = f32_to_ord(v);
        if (ord > d.tau_ord || (ord == d.tau_ord && i <= max_tie_i)) {
            const float sc = v * d.inv_t + v05_dice_gumbel(d.seed, d.abs_pos, rowbase + i);
            if (sc > bv || (sc == bv && (bi < 0 || i < bi))) {
                bv = sc;
                bi = i;
            }
        }
    }
    out.best_sc        = bv;
    out.best_local_idx = bi;
    return out;
}

// End-to-end distributed TP=1/2 CPU simulation of the full v0.5.0 GPU sampler pipeline
// (penalties -> bitmask -> argmax OR topk_lse [+ rare radix_tail fallback]).
// Returns chosen token ID and sets `*used_radix_tail` if the 2-mode radix-tail path ran.
inline int32_t v05_distributed_sample_host_sim(const float* full_logits, int vocab, int tp,
                                               const gxsrv::SampleParams& sp,
                                               const SlotPenaltyRingHost* pen_ring,
                                               const uint32_t* vocab_mask,
                                               int abs_pos, uint64_t default_seed = 42ull,
                                               bool* used_radix_tail = nullptr) {
    if (used_radix_tail) *used_radix_tail = false;
    const int head_rows_loc = vocab / tp;
    std::vector<float> shards[2];
    for (int r = 0; r < tp; ++r) {
        shards[r].assign(full_logits + (size_t)r * (size_t)head_rows_loc,
                         full_logits + (size_t)(r + 1) * (size_t)head_rows_loc);
        if (pen_ring) {
            v05_apply_penalties_host(shards[r].data(), head_rows_loc,
                                     pen_ring->rank_data(r), pen_ring->rank_nnz(r),
                                     sp.repetition_penalty, sp.presence_penalty,
                                     sp.frequency_penalty);
        }
        if (vocab_mask) {
            v05_apply_bitmask_host(shards[r].data(), head_rows_loc, vocab_mask, r);
        }
    }

    const V05DiceCfg cfg = V05DiceCfg::from_sample_params(sp, default_seed);
    if (!cfg.is_stochastic() || !cfg.is_filtered()) {
        const float inv_t = cfg.is_stochastic() ? (1.0f / cfg.temp) : 0.0f;
        ArgmaxPinV05 ap[2];
        for (int r = 0; r < tp; ++r) {
            ap[r] = v05_row_gumbel_argmax_shard_host(shards[r].data(), head_rows_loc, r,
                                                     cfg.seed, abs_pos, inv_t);
        }
        return v05_merge_argmax_pins(ap, tp, head_rows_loc);
    }

    const float inv_t = 1.0f / cfg.temp;
    TkPinV05 tpins[2];
    for (int r = 0; r < tp; ++r) {
        tpins[r] = v05_head_topk_lse_shard_host(shards[r].data(), head_rows_loc, inv_t);
    }
    const V05MergeResult mr = v05_merge_and_sample_dice(tpins, tp, head_rows_loc, cfg, abs_pos);
    if (mr.tail_mass_ok) return mr.tok;

    if (used_radix_tail) *used_radix_tail = true;
    V05RadixTailState rts;
    rts.init(mr, cfg, abs_pos);
    RadixTailPinV05 rpins[2];
    for (int iter = 0; iter < 4 && !rts.ready_mode1; ++iter) {
        for (int r = 0; r < tp; ++r) {
            const RadixTailRowDesc d = rts.make_desc(r);
            rpins[r] = v05_head_radix_tail_shard_host(shards[r].data(), head_rows_loc, r, d);
        }
        rts.step_hist(rpins, tp);
    }
    for (int r = 0; r < tp; ++r) {
        const RadixTailRowDesc d = rts.make_desc(r);
        rpins[r] = v05_head_radix_tail_shard_host(shards[r].data(), head_rows_loc, r, d);
    }
    return V05RadixTailState::finish_mode1(rpins, tp, head_rows_loc);
}

// Full-vocab FP32 reference DICE oracle (exact penalties -> bitmask -> full-V sort ->
// top_k -> min_p -> top_p -> Gumbel-Max). Used to prove DIFF == 0 on 500/500 cases.
inline int32_t v05_full_vocab_dice_ref(const float* logits_in, int vocab,
                                       const gxsrv::SampleParams& sp,
                                       const gxsrv::TokenCounts* counts,
                                       const uint32_t* vocab_mask,
                                       int abs_pos, uint64_t default_seed = 42ull) {
    std::vector<float> lg(logits_in, logits_in + vocab);

    // 1) Exact sampler.hpp:118-132 penalties.
    if (counts) {
        const int lim = std::min(vocab, (int)counts->n.size());
        if (sp.repetition_penalty != 1.0f) {
            for (int i = 0; i < lim; ++i) {
                const int32_t c = counts->n[(size_t)i];
                if (c <= 0) continue;
                if (lg[(size_t)i] > 0.0f) lg[(size_t)i] /= sp.repetition_penalty;
                else lg[(size_t)i] *= sp.repetition_penalty;
            }
        }
        if (sp.presence_penalty != 0.0f || sp.frequency_penalty != 0.0f) {
            for (int i = 0; i < lim; ++i) {
                const int32_t c = counts->n[(size_t)i];
                if (c <= 0) continue;
                lg[(size_t)i] -= sp.presence_penalty + sp.frequency_penalty * (float)c;
            }
        }
    }

    // 2) Vocab bitmask.
    if (vocab_mask) {
        for (int i = 0; i < vocab; ++i) {
            const uint32_t w = vocab_mask[(uint32_t)i >> 5];
            if (((w >> ((uint32_t)i & 31u)) & 1u) == 0u) {
                lg[(size_t)i] = -INFINITY;
            }
        }
    }

    const V05DiceCfg cfg = V05DiceCfg::from_sample_params(sp, default_seed);

    // 3) Greedy path.
    if (!cfg.is_stochastic()) {
        float bv = -INFINITY;
        int32_t bi = -1;
        for (int i = 0; i < vocab; ++i) {
            const float v = lg[(size_t)i];
            if (v > -INFINITY && (v > bv || (v == bv && (bi < 0 || i < bi)))) {
                bv = v;
                bi = i;
            }
        }
        return (bi >= 0) ? bi : 0;
    }

    const float inv_t = 1.0f / cfg.temp;

    // 4) Unfiltered pure-temp DICE path.
    if (!cfg.is_filtered()) {
        float bv = -INFINITY;
        int32_t bi = -1;
        for (int i = 0; i < vocab; ++i) {
            const float raw = lg[(size_t)i];
            if (raw > -INFINITY) {
                const float sc = raw * inv_t + v05_dice_gumbel(cfg.seed, abs_pos, i);
                if (sc > bv || (sc == bv && (bi < 0 || i < bi))) {
                    bv = sc;
                    bi = i;
                }
            }
        }
        return (bi >= 0) ? bi : 0;
    }

    // 5) Filtered DICE path: full-vocab softmax + sort + top_k -> min_p -> top_p -> Gumbel-Max.
    float mx_raw = -INFINITY;
    std::vector<int32_t> ord;
    ord.reserve((size_t)vocab);
    for (int i = 0; i < vocab; ++i) {
        const float v = lg[(size_t)i];
        if (v > -INFINITY) {
            if (v > mx_raw) mx_raw = v;
            ord.push_back(i);
        }
    }
    if (ord.empty() || !(mx_raw > -INFINITY)) return 0;

    const double mx_scaled = (double)mx_raw * (double)inv_t;
    double sum = 0.0;
    for (int32_t gid : ord) {
        sum += std::exp((double)lg[(size_t)gid] * (double)inv_t - mx_scaled);
    }
    if (!(sum > 0.0)) return ord[0];

    std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
        if (lg[(size_t)a] != lg[(size_t)b]) return lg[(size_t)a] > lg[(size_t)b];
        return a < b;
    });
    const size_t want = (cfg.top_k > 0 && (size_t)cfg.top_k < ord.size())
                            ? (size_t)cfg.top_k
                            : ord.size();
    ord.resize(want);

    const double pmax = std::exp((double)lg[(size_t)ord[0]] * (double)inv_t - mx_scaled) / sum;
    double acc = 0.0;
    int32_t best_id = ord[0];
    float best_sc = -INFINITY;
    for (size_t k = 0; k < ord.size(); ++k) {
        const int32_t gid = ord[k];
        const float v = lg[(size_t)gid];
        const double pv = std::exp((double)v * (double)inv_t - mx_scaled) / sum;
        if (k > 0 && cfg.min_p > 0.0f && pv < (double)cfg.min_p * pmax) break;
        const float sc = v * inv_t + v05_dice_gumbel(cfg.seed, abs_pos, gid);
        if (sc > best_sc || (sc == best_sc && gid < best_id)) {
            best_sc = sc;
            best_id = gid;
        }
        acc += pv;
        if (cfg.top_p < 1.0f && acc >= (double)cfg.top_p) break;
    }
    return best_id;
}

#undef GX_V05_HD

}  // namespace gx::v05
