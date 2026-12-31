// src/kernels/burst_v04_wmma.hip — Stage W4 (`v0.4.0`): Unified Single-Pass `WMMA PfBurst`
// (`T = 17..128` on `35B`, `17..64` on `QFN`)
//
// Zero `make_burst_slices()` loops: every layer executes ONE single-pass walk across ALL
// `T in [17..kBurstMaxT]` tokens, with:
//   * Lazy Zero-Idle-VRAM `V04BurstArena<Spec>` (`0 B` VRAM / `0 B` pinned host RAM on normal
//     `T <= 16` chats; allocates on first SAM burst trigger and releases cleanly via `free_arena()`).
//   * Dedicated pinned host P2P AR bounce ring (`[2][kV04ArSlots][maxt * kEmbd]` floats +
//     cache-line-padded atomic sequence flags) — never overflows `BatchSpace::kArBatchStride`!
//   * Single-pass TP=2 P2P All-Reduce (`k_v04_burst_ar_sum_hcw<Spec>`) using multi-CU stripe
//     packing + relaxed spin + `s_sleep(1)` + single post-wait acquire (`GUARDRAILS §1.4`),
//     fused with `HC write` (`R += block_out * 2.0f * sigm(inject * 0.25f)`); TP=1 skips AR
//     cleanly (`if constexpr (Spec::kTP == 1)`) via direct `k_v04_burst_hc_write<Spec>`.
//   * Single-pass `T = 17..128` burst prep & utility kernels (100% `Spec::*` parameterized,
//     `GX_KACQ()` on EVERY `__global__` kernel, `0` spills, `0` priv, `lds <= 32,768 B`,
//     `0` grid barriers, `0 AMDGPUPromoteAlloca`, `sizeof(Args) == 1120` untouched):
//       1. `k_v04_burst_quant_q8_1`           (8 warps/block exact `BlockQ8_1` quant)
//       2. `k_v04_burst_gdn_conv_ab<Spec>`    (4-tap `v04_conv4_dot_exact` GUARDRAILS §3.10 + a/b)
//       3. `k_v04_burst_qsa_prep_mrope<Spec>` (Q/K RMSNorm + v0.3.5 3D M-RoPE + fp16/int8/nvfp4 KV)
//       4. `k_v04_burst_router_tail<Spec>`    (8-warp Top-K + local filter + `shg`)
//       5. `k_v04_burst_down_fold_combine<Spec>` (0-ULP deterministic slot-order fold + `sh_out`)
//       6. `k_v04_burst_csr_plan<Spec>`       (hot-first descending-count CSR plan for W3 MoE)
//   * Pure C++20 orchestration helpers (`V04BurstPlan`, `v04_burst_pick_tile_bn`,
//     `v04_burst_early_exit_chunks`, partial-accept rollback count computation) usable on BOTH
//     host unit oracles (`g++`) and HIP builds (`clang++`).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "common/model_spec.hpp"
#include "vision/vis_types.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "kernels/kacq_s50.cuh"
#include "kernels/gemv_i8soa_sdot4.hip"
#include "kernels/kv_nvfp4.hip"
#endif

namespace gx {
namespace v04 {
namespace w4 {

// ============================================================================
// Compile-Time Burst Constants & Pure C++ Orchestration Helpers (Host + HIP)
// ============================================================================

template <typename Spec>
static constexpr int kV04BurstMaxT = Spec::kBurstMaxT;

template <typename Spec>
static constexpr int kV04StdMaxT = Spec::kMaxVerifyT;

static constexpr int kV04ArMaxBlocks    = 16;
static constexpr int kV04ArFlagLine     = 16;   // 64 B per block flag (zero false sharing)
static constexpr int kV04ArFlagPerSlot  = kV04ArMaxBlocks * kV04ArFlagLine;  // 256 u32 / slot
static constexpr int kV04ArSlots        = 4;    // 4-slot race-free ring (power of 2)
static constexpr long long kV04SpinLim  = 300000000ll;  // 3 s at 100 MHz
static constexpr float kV04RmsEps       = 1e-6f;
static constexpr int   kV04Nrot         = 64;
static constexpr float kV04RopeBase     = 1e7f;

// Select WMMA N-tile width BN for burst token count T:
//   * T in [1..16]  -> 16 (standard speculative verify)
//   * T in [17..32] -> 32 (medium PfBurst)
//   * T in [33..128]-> 64 (full PfBurst)
inline constexpr int v04_burst_pick_tile_bn(int T) {
    if (T <= 16) return 16;
    if (T <= 32) return 32;
    return 64;
}

struct V04HeadChunk {
    int off     = 0;
    int len     = 0;
    int tile_bn = 16;
};

// Partition T burst tokens into early-exit lm_head slices of at most `chunk_sz` tokens
// (default matching `bs.logits_loc` capacity so 0 B extra logit VRAM is required).
inline int v04_burst_early_exit_chunks(int T, int chunk_sz,
                                       V04HeadChunk* out, int max_chunks) {
    if (T <= 0 || !out || max_chunks <= 0) return 0;
    const int cs = (chunk_sz > 0) ? chunk_sz : 16;
    int n = 0;
    for (int off = 0; off < T && n < max_chunks; off += cs) {
        const int len = (T - off < cs) ? (T - off) : cs;
        out[n].off     = off;
        out[n].len     = len;
        out[n].tile_bn = v04_burst_pick_tile_bn(len);
        ++n;
    }
    return n;
}

inline std::vector<V04HeadChunk> v04_burst_early_exit_chunks(int T, int chunk_sz) {
    std::vector<V04HeadChunk> res;
    if (T <= 0) return res;
    const int cs = (chunk_sz > 0) ? chunk_sz : 16;
    res.reserve((size_t)((T + cs - 1) / cs));
    for (int off = 0; off < T; off += cs) {
        const int len = (T - off < cs) ? (T - off) : cs;
        res.push_back(V04HeadChunk{off, len, v04_burst_pick_tile_bn(len)});
    }
    return res;
}

struct V04BurstVerifyOutcome {
    int     first_mismatch = 0;     // in [0..draft_len] (draft_len => all drafts accepted)
    int     accepted       = 1;     // a = first_mismatch + 1, strictly in [1..T]
    int     chunks_run     = 0;
    int     chunks_total   = 0;
    int32_t bonus_tok      = 0;     // verified token vg[first_mismatch]
    bool    all_accepted   = false;
    bool    partial_reject = false; // true iff accepted < T
};

// Inspect one verified early-exit lm_head chunk `[chunk_off .. chunk_off + chunk_len)`.
// Returns true and sets `out_mismatch_idx = gt` as soon as the first draft mismatch is found.
inline bool v04_burst_eval_chunk(int chunk_off, int chunk_len, int draft_len,
                                 const int32_t* drafts, const int32_t* verified_chunk,
                                 int& out_mismatch_idx) {
    if (!drafts || !verified_chunk || chunk_len <= 0) return false;
    for (int lt = 0; lt < chunk_len; ++lt) {
        const int gt = chunk_off + lt;
        if (gt < draft_len && verified_chunk[lt] != drafts[gt]) {
            out_mismatch_idx = gt;
            return true;
        }
    }
    return false;
}

// Compute exact accepted token count `a = first_mismatch + 1` (1 <= a <= T) and rollback metadata.
inline V04BurstVerifyOutcome v04_burst_finalize_outcome(
        int T, int draft_len, int first_mismatch,
        int chunks_run, int chunks_total, int32_t bonus_tok) {
    V04BurstVerifyOutcome o{};
    const int eff_d = std::max(0, std::min(draft_len, std::max(0, T - 1)));
    const int j = (first_mismatch >= 0 && first_mismatch < eff_d) ? first_mismatch : eff_d;
    o.first_mismatch = j;
    o.accepted       = std::clamp(j + 1, 1, std::max(1, T));
    o.chunks_run     = chunks_run;
    o.chunks_total   = chunks_total;
    o.bonus_tok      = bonus_tok;
    o.all_accepted   = (j == eff_d);
    o.partial_reject = (o.accepted < T);
    return o;
}

struct V04BurstPlan {
    int  T               = 0;
    int  draft_len       = 0;
    int  k_max_t_std     = 16;
    int  k_burst_max_t   = 128;
    int  tile_bn         = 32;
    int  head_chunk_sz   = 16;
    int  head_num_chunks = 0;
    int  ar_blocks       = 0;
    bool is_tp2          = false;
    bool lazy_gdn_snap   = true;
    bool single_pass     = true;   // 0 make_burst_slices() loops
    V04HeadChunk head_chunks[16] = {};
};

template <typename Spec>
inline V04BurstPlan make_v04_burst_plan(int T, int head_chunk_sz = 0) {
    V04BurstPlan p{};
    p.k_max_t_std   = kV04StdMaxT<Spec>;
    p.k_burst_max_t = kV04BurstMaxT<Spec>;
    p.T             = std::clamp(T, 1, p.k_burst_max_t);
    p.draft_len     = p.T - 1;
    p.tile_bn       = v04_burst_pick_tile_bn(p.T);
    p.head_chunk_sz = (head_chunk_sz > 0) ? head_chunk_sz : p.k_max_t_std;
    p.head_num_chunks = v04_burst_early_exit_chunks(p.T, p.head_chunk_sz, p.head_chunks, 16);
    p.is_tp2        = (Spec::kTP > 1);
    p.ar_blocks     = p.is_tp2 ? kV04ArMaxBlocks : 0;
    p.lazy_gdn_snap = true;
    p.single_pass   = true;
    return p;
}

// ============================================================================
// Lazy Zero-Idle-VRAM Single-Pass Burst Arena (`V04BurstArena<Spec>`)
// ============================================================================

struct V04ArenaFootprint {
    size_t vram_active_bytes = 0;
    size_t rb_vram_bytes     = 0;
    size_t rb_host_bytes     = 0;
    size_t ar_host_bytes     = 0;
    size_t ar_vram_bytes     = 0;

    size_t total_vram_bytes() const { return vram_active_bytes + rb_vram_bytes + ar_vram_bytes; }
    size_t total_host_bytes() const { return rb_host_bytes + ar_host_bytes; }
};

template <typename Spec>
inline V04ArenaFootprint v04_compute_arena_footprint(int maxt, bool has_tp2,
                                                     int df2_n_taps = 0,
                                                     bool rb_in_vram = false) {
    V04ArenaFootprint fp{};
    if (maxt <= 0) return fp;
    const size_t T = (size_t)maxt;
    const size_t kQ8Sz = 48u;  // sizeof(gxi::BlockQ8_1) == 48 B

    size_t va = 0;
    auto add_f = [&](size_t n) { va += n * sizeof(float); };
    auto add_i = [&](size_t n) { va += n * sizeof(int); };

    add_f(T * (size_t)Spec::kD);                                  // R
    add_f(T * (size_t)Spec::kEmbd);                               // mixed
    add_f(T * (size_t)Spec::kEmbd);                               // block_out
    add_f(T * (size_t)Spec::kGdnQkvLoc);                          // qkv
    add_f(T * (size_t)Spec::kGdnGateLoc);                         // z
    add_f(T * (size_t)Spec::kGdnQkvLoc);                          // y
    add_f(T * (size_t)Spec::kGdnGateLoc);                         // ssmo
    add_f(T * (size_t)Spec::kEmbd);                               // sh_out
    add_f(T * (size_t)Spec::kEmbd);                               // routed
    add_f(T * (size_t)Spec::kTopK * (size_t)Spec::kFfn);          // hbuf
    add_f(T * (size_t)Spec::kFfn);                                // sh_h
    add_f(T * (size_t)Spec::kQsaQLoc);                            // qg
    add_f(T * (size_t)(2 * Spec::kLocKvHeads * Spec::kQsaHeadDim)); // kv
    add_f(T * (size_t)Spec::kQsaOutKLoc);                         // attn_o
    add_f(T * (size_t)Spec::kEmbd);                               // ple_emb
    add_f(T * (size_t)Spec::kNExperts);                           // rlogits
    add_f(T * (size_t)Spec::kHc);                                 // inject
    add_i(T);                                                     // pos
    add_i(T * (size_t)Spec::kTopK);                               // ids
    add_i(T * (size_t)Spec::kTopK);                               // local_e
    add_i(T);                                                     // nl
    add_f(T * (size_t)Spec::kTopK);                               // rw
    add_f(T * (size_t)Spec::kTopK);                               // lw
    add_f(T);                                                     // shg
    add_f(T * (size_t)Spec::kD);                                  // xn_t
    add_f(T * (size_t)(Spec::kIdxHeads * Spec::kIdxDim));         // idx_q_t
    add_i(T * 2056u);                                             // idx_sel_t
    add_i(T);                                                     // idx_nsel_t
    add_f(T * (size_t)Spec::kIdxDim);                             // idx_ktmp_cur
    va += T * (size_t)(Spec::kEmbd >> 5) * kQ8Sz;                 // mixed_q8
    va += T * (size_t)(Spec::kGdnGateLoc >> 5) * kQ8Sz;           // ssmo_q8
    va += T * (size_t)(Spec::kQsaOutKLoc >> 5) * kQ8Sz;           // attn_o_q8
    va += T * (size_t)(Spec::kFfn >> 5) * kQ8Sz;                  // sh_q8
    add_f(T * (size_t)Spec::kD);                                  // hc_xn
    add_f(T * (size_t)Spec::kLR);                                 // lo_t
    add_f(T * (size_t)Spec::kHc);                                 // rs_t
    add_f(T * (size_t)Spec::kTopK * (size_t)Spec::kEmbd);         // down_part
    if (df2_n_taps > 0) add_f(T * (size_t)df2_n_taps * (size_t)Spec::kEmbd);
    // CSR routed-MoE plan buffers
    add_i(1u);                                                    // csr_nhot
    add_i((size_t)Spec::kLocExp);                                 // csr_li
    add_i((size_t)Spec::kLocExp);                                 // csr_off
    add_i((size_t)Spec::kLocExp);                                 // csr_cnt
    add_i(T * (size_t)Spec::kTopK);                               // csr_tok
    add_i(T * (size_t)Spec::kTopK);                               // csr_slot
    // Tiny VRAM ab_t (< 1 MiB)
    add_f((size_t)Spec::kGdnLayers * T * (size_t)(2 * Spec::kLocVHeads));

    fp.vram_active_bytes = va;

    const size_t qkv_el = (size_t)Spec::kGdnLayers * T * (size_t)Spec::kGdnQkvLoc;
    const size_t idx_el = (size_t)Spec::kQsaLayers * T * (size_t)Spec::kIdxDim;
    const size_t rb_b   = (qkv_el + idx_el) * sizeof(float);
    if (rb_in_vram) fp.rb_vram_bytes = rb_b;
    else            fp.rb_host_bytes = rb_b;

    if (has_tp2 && Spec::kTP > 1) {
        // Dedicated pinned host P2P AR bounce ring: [2][kV04ArSlots][maxt * kEmbd] floats
        // + [2][kV04ArSlots * kV04ArFlagPerSlot] atomic u32 flags.
        const size_t ar_buf_b  = 2u * (size_t)kV04ArSlots * T * (size_t)Spec::kEmbd * sizeof(float);
        const size_t ar_flag_b = 2u * (size_t)kV04ArSlots * (size_t)kV04ArFlagPerSlot * sizeof(unsigned);
        fp.ar_host_bytes = ar_buf_b + ar_flag_b;
        fp.ar_vram_bytes = (size_t)kV04ArMaxBlocks * sizeof(unsigned);
    }
    return fp;
}

template <typename Spec>
struct V04BurstArena {
    bool   ready          = false;
    bool   ar_ready       = false;
    bool   ar_owns_host   = false;
    bool   rb_in_vram     = false;
    int    dev            = 0;
    int    maxt           = 0;
    int    df2_n_taps     = 0;
    size_t vram_bytes_    = 0;
    size_t host_bytes_    = 0;

    // Single-pass active layer buffers [maxt][...]
    float* R              = nullptr;
    float* mixed          = nullptr;
    float* block_out      = nullptr;
    float* qkv            = nullptr;
    float* z              = nullptr;
    float* y              = nullptr;
    float* ssmo           = nullptr;
    float* sh_out         = nullptr;
    float* routed         = nullptr;
    float* hbuf           = nullptr;
    float* sh_h           = nullptr;
    float* qg             = nullptr;
    float* kv             = nullptr;
    float* attn_o         = nullptr;
    float* ple_emb        = nullptr;
    float* rlogits        = nullptr;
    float* inject         = nullptr;
    int*   pos            = nullptr;
    int*   ids            = nullptr;
    int*   local_e        = nullptr;
    int*   nl             = nullptr;
    float* rw             = nullptr;
    float* lw             = nullptr;
    float* shg            = nullptr;
    float* xn_t           = nullptr;
    float* idx_q_t        = nullptr;
    int*   idx_sel_t      = nullptr;
    int*   idx_nsel_t     = nullptr;
    float* idx_ktmp_cur   = nullptr;
    void*  mixed_q8       = nullptr;   // gxi::BlockQ8_1* [maxt][kEmbd>>5]
    void*  ssmo_q8        = nullptr;   // gxi::BlockQ8_1* [maxt][kGdnGateLoc>>5]
    void*  attn_o_q8      = nullptr;   // gxi::BlockQ8_1* [maxt][kQsaOutKLoc>>5]
    void*  sh_q8          = nullptr;   // gxi::BlockQ8_1* [maxt][kFfn>>5]
    float* hc_xn          = nullptr;
    float* lo_t           = nullptr;
    float* rs_t           = nullptr;
    float* down_part      = nullptr;
    float* df2_tap        = nullptr;

    // Single-pass CSR routed-MoE plan buffers
    int*   csr_nhot       = nullptr;
    int*   csr_li         = nullptr;
    int*   csr_off        = nullptr;
    int*   csr_cnt        = nullptr;
    int*   csr_tok        = nullptr;
    int*   csr_slot       = nullptr;

    // Rollback history buffers (ab_t always in VRAM; qkv_t/idx_ktmp_t VRAM or mapped host RAM)
    float* qkv_t          = nullptr;
    float* ab_t           = nullptr;
    float* idx_ktmp_t     = nullptr;
    float* h_qkv_t        = nullptr;
    float* h_idx_ktmp_t   = nullptr;

    // Dedicated TP=2 single-pass P2P AR bounce ring (never touches BatchSpace::binbox!)
    float*    h_ar_buf[2]    = {nullptr, nullptr};   // host pinned [2][kV04ArSlots * maxt * kEmbd]
    unsigned* h_ar_flag[2]   = {nullptr, nullptr};   // host pinned [2][kV04ArSlots * kV04ArFlagPerSlot]
    float*    ar_binbox_self = nullptr;              // mapped device ptr for this rank
    float*    ar_binbox_peer = nullptr;              // mapped device ptr for peer rank
    unsigned* ar_bflag_self  = nullptr;
    unsigned* ar_bflag_peer  = nullptr;
    unsigned* ar_bar_seq     = nullptr;              // device [kV04ArMaxBlocks]
    size_t    ar_stride_f    = 0;                    // maxt * Spec::kEmbd floats per ring slot

    V04BurstArena() = default;
    V04BurstArena(const V04BurstArena&) = delete;
    V04BurstArena& operator=(const V04BurstArena&) = delete;
    ~V04BurstArena() { free_arena(); }

    size_t vram_bytes() const { return vram_bytes_; }
    size_t host_bytes() const { return host_bytes_; }
    bool   is_idle() const { return !ready && vram_bytes_ == 0u && host_bytes_ == 0u; }

    // Lazy allocator: allocates 0 B until first SAM burst trigger calls ensure_ready().
    bool ensure_ready(int target_dev, int target_maxt, bool has_tp2,
                      int n_df2_taps = 0, bool allow_rb_vram = false) {
        const int req_t = std::clamp(target_maxt, kV04StdMaxT<Spec> + 1, kV04BurstMaxT<Spec>);
        if (ready && dev == target_dev && maxt >= req_t && df2_n_taps >= n_df2_taps &&
            (!has_tp2 || Spec::kTP == 1 || ar_ready)) {
            return true;
        }
        free_arena();
        dev        = target_dev;
        maxt       = req_t;
        df2_n_taps = n_df2_taps;
        ar_stride_f = (size_t)req_t * (size_t)Spec::kEmbd;

#if defined(__HIPCC__)
        if (hipSetDevice(dev) != hipSuccess) return false;
        const size_t T = (size_t)req_t;
        size_t vb = 0u;
        auto ad = [&](auto*& p, size_t n_elems) -> bool {
            const size_t nb = (n_elems ? n_elems : 1u) * sizeof(*p);
            if (hipMalloc((void**)&p, nb) != hipSuccess) return false;
            (void)hipMemset(p, 0, nb);
            vb += nb;
            return true;
        };
        auto aq8 = [&](void*& p, size_t n_blks) -> bool {
            const size_t nb = (n_blks ? n_blks : 1u) * sizeof(gxi::BlockQ8_1);
            if (hipMalloc(&p, nb) != hipSuccess) return false;
            (void)hipMemset(p, 0, nb);
            vb += nb;
            return true;
        };

        const bool ok =
            ad(R, T * (size_t)Spec::kD) &&
            ad(mixed, T * (size_t)Spec::kEmbd) &&
            ad(block_out, T * (size_t)Spec::kEmbd) &&
            ad(qkv, T * (size_t)Spec::kGdnQkvLoc) &&
            ad(z, T * (size_t)Spec::kGdnGateLoc) &&
            ad(y, T * (size_t)Spec::kGdnQkvLoc) &&
            ad(ssmo, T * (size_t)Spec::kGdnGateLoc) &&
            ad(sh_out, T * (size_t)Spec::kEmbd) &&
            ad(routed, T * (size_t)Spec::kEmbd) &&
            ad(hbuf, T * (size_t)Spec::kTopK * (size_t)Spec::kFfn) &&
            ad(sh_h, T * (size_t)Spec::kFfn) &&
            ad(qg, T * (size_t)Spec::kQsaQLoc) &&
            ad(kv, T * (size_t)(2 * Spec::kLocKvHeads * Spec::kQsaHeadDim)) &&
            ad(attn_o, T * (size_t)Spec::kQsaOutKLoc) &&
            ad(ple_emb, T * (size_t)Spec::kEmbd) &&
            ad(rlogits, T * (size_t)Spec::kNExperts) &&
            ad(inject, T * (size_t)Spec::kHc) &&
            ad(pos, T) &&
            ad(ids, T * (size_t)Spec::kTopK) &&
            ad(local_e, T * (size_t)Spec::kTopK) &&
            ad(nl, T) &&
            ad(rw, T * (size_t)Spec::kTopK) &&
            ad(lw, T * (size_t)Spec::kTopK) &&
            ad(shg, T) &&
            ad(xn_t, T * (size_t)Spec::kD) &&
            ad(idx_q_t, T * (size_t)(Spec::kIdxHeads * Spec::kIdxDim)) &&
            ad(idx_sel_t, T * 2056u) &&
            ad(idx_nsel_t, T) &&
            ad(idx_ktmp_cur, T * (size_t)Spec::kIdxDim) &&
            aq8(mixed_q8, T * (size_t)(Spec::kEmbd >> 5)) &&
            aq8(ssmo_q8, T * (size_t)(Spec::kGdnGateLoc >> 5)) &&
            aq8(attn_o_q8, T * (size_t)(Spec::kQsaOutKLoc >> 5)) &&
            aq8(sh_q8, T * (size_t)(Spec::kFfn >> 5)) &&
            ad(hc_xn, T * (size_t)Spec::kD) &&
            ad(lo_t, T * (size_t)Spec::kLR) &&
            ad(rs_t, T * (size_t)Spec::kHc) &&
            ad(down_part, T * (size_t)Spec::kTopK * (size_t)Spec::kEmbd) &&
            (df2_n_taps <= 0 || ad(df2_tap, T * (size_t)df2_n_taps * (size_t)Spec::kEmbd)) &&
            ad(csr_nhot, 1u) &&
            ad(csr_li, (size_t)Spec::kLocExp) &&
            ad(csr_off, (size_t)Spec::kLocExp) &&
            ad(csr_cnt, (size_t)Spec::kLocExp) &&
            ad(csr_tok, T * (size_t)Spec::kTopK) &&
            ad(csr_slot, T * (size_t)Spec::kTopK) &&
            ad(ab_t, (size_t)Spec::kGdnLayers * T * (size_t)(2 * Spec::kLocVHeads));
        if (!ok) {
            free_arena();
            return false;
        }

        const size_t qkv_el = (size_t)Spec::kGdnLayers * T * (size_t)Spec::kGdnQkvLoc;
        const size_t idx_el = (size_t)Spec::kQsaLayers * T * (size_t)Spec::kIdxDim;
        const size_t rb_b   = (qkv_el + idx_el) * sizeof(float);
        size_t fr = 0, tot = 0;
        (void)hipMemGetInfo(&fr, &tot);
        const bool use_vram_rb = allow_rb_vram && (fr >= rb_b + (size_t)1024u * 1024u * 1024u);
        size_t hb = 0u;
        if (use_vram_rb) {
            rb_in_vram = true;
            if (!ad(qkv_t, qkv_el) || !ad(idx_ktmp_t, idx_el)) {
                free_arena();
                return false;
            }
        } else {
            rb_in_vram = false;
            const unsigned flg = hipHostMallocPortable | hipHostMallocMapped;
            auto ah = [&](float*& hp, float*& dp, size_t nel) -> bool {
                const size_t nb = nel * sizeof(float);
                if (hipHostMalloc((void**)&hp, nb, flg) != hipSuccess) return false;
                std::memset(hp, 0, nb);
                if (hipHostGetDevicePointer((void**)&dp, hp, 0) != hipSuccess) return false;
                hb += nb;
                return true;
            };
            if (!ah(h_qkv_t, qkv_t, qkv_el) || !ah(h_idx_ktmp_t, idx_ktmp_t, idx_el)) {
                free_arena();
                return false;
            }
        }

        if constexpr (Spec::kTP > 1) {
            if (has_tp2) {
                if (!ad(ar_bar_seq, (size_t)kV04ArMaxBlocks)) {
                    free_arena();
                    return false;
                }
                const unsigned flg = hipHostMallocPortable | hipHostMallocMapped;
                const size_t buf_b  = (size_t)kV04ArSlots * ar_stride_f * sizeof(float);
                const size_t flag_b = (size_t)kV04ArSlots * (size_t)kV04ArFlagPerSlot * sizeof(unsigned);
                for (int r = 0; r < 2; ++r) {
                    if (hipHostMalloc((void**)&h_ar_buf[r], buf_b, flg) != hipSuccess ||
                        hipHostMalloc((void**)&h_ar_flag[r], flag_b, flg) != hipSuccess) {
                        free_arena();
                        return false;
                    }
                    std::memset(h_ar_buf[r], 0, buf_b);
                    std::memset(h_ar_flag[r], 0, flag_b);
                    hb += buf_b + flag_b;
                }
                if (hipHostGetDevicePointer((void**)&ar_binbox_self, h_ar_buf[0], 0) != hipSuccess ||
                    hipHostGetDevicePointer((void**)&ar_binbox_peer, h_ar_buf[1], 0) != hipSuccess ||
                    hipHostGetDevicePointer((void**)&ar_bflag_self, h_ar_flag[0], 0) != hipSuccess ||
                    hipHostGetDevicePointer((void**)&ar_bflag_peer, h_ar_flag[1], 0) != hipSuccess) {
                    free_arena();
                    return false;
                }
                ar_owns_host = true;
                ar_ready     = true;
            }
        }
        vram_bytes_ = vb;
        host_bytes_ = hb;
        ready       = true;
        return true;
#else
        // Pure host dry-run mode (for unit testing lazy 0-B idle invariant & exact byte budgets).
        const V04ArenaFootprint fp = v04_compute_arena_footprint<Spec>(
            req_t, has_tp2, n_df2_taps, allow_rb_vram);
        rb_in_vram  = allow_rb_vram;
        ar_ready    = (has_tp2 && Spec::kTP > 1);
        vram_bytes_ = fp.total_vram_bytes();
        host_bytes_ = fp.total_host_bytes();
        ready       = true;
        return true;
#endif
    }

#if defined(__HIPCC__)
    // Bind Card 1's AR bounce pointers to Card 0's shared pinned host AR ring (zero duplicate RAM).
    bool bind_peer_ar(V04BurstArena<Spec>& card1) {
        if constexpr (Spec::kTP <= 1) {
            (void)card1;
            return true;
        } else {
            if (!ready || !ar_ready || !ar_owns_host || !card1.ready) return false;
            if (hipSetDevice(card1.dev) != hipSuccess) return false;
            if (!card1.ar_bar_seq) {
                const size_t nb = (size_t)kV04ArMaxBlocks * sizeof(unsigned);
                if (hipMalloc((void**)&card1.ar_bar_seq, nb) != hipSuccess) return false;
                (void)hipMemset(card1.ar_bar_seq, 0, nb);
                card1.vram_bytes_ += nb;
            }
            if (hipHostGetDevicePointer((void**)&card1.ar_binbox_self, h_ar_buf[1], 0) != hipSuccess ||
                hipHostGetDevicePointer((void**)&card1.ar_binbox_peer, h_ar_buf[0], 0) != hipSuccess ||
                hipHostGetDevicePointer((void**)&card1.ar_bflag_self, h_ar_flag[1], 0) != hipSuccess ||
                hipHostGetDevicePointer((void**)&card1.ar_bflag_peer, h_ar_flag[0], 0) != hipSuccess) {
                return false;
            }
            card1.ar_stride_f  = ar_stride_f;
            card1.ar_owns_host = false;
            card1.ar_ready     = true;
            return true;
        }
    }

    void reset_ar_state(hipStream_t st) {
        if (!ar_ready) return;
        (void)hipSetDevice(dev);
        if (ar_bar_seq) {
            (void)hipMemsetAsync(ar_bar_seq, 0, (size_t)kV04ArMaxBlocks * sizeof(unsigned), st);
        }
        if (ar_owns_host) {
            const size_t flag_b = (size_t)kV04ArSlots * (size_t)kV04ArFlagPerSlot * sizeof(unsigned);
            for (int r = 0; r < 2; ++r) {
                if (h_ar_flag[r]) std::memset(h_ar_flag[r], 0, flag_b);
            }
        }
    }
#endif

    void free_arena() {
#if defined(__HIPCC__)
        if (ready || R || h_qkv_t || qkv_t || ar_bar_seq || h_ar_buf[0]) {
            (void)hipSetDevice(dev);
            auto fd = [](auto*& p) {
                if (p) { (void)hipFree((void*)p); p = nullptr; }
            };
            auto fh = [](auto*& p) {
                if (p) { (void)hipHostFree((void*)p); p = nullptr; }
            };
            fd(R); fd(mixed); fd(block_out); fd(qkv); fd(z); fd(y); fd(ssmo);
            fd(sh_out); fd(routed); fd(hbuf); fd(sh_h); fd(qg); fd(kv); fd(attn_o);
            fd(ple_emb); fd(rlogits); fd(inject); fd(pos); fd(ids); fd(local_e);
            fd(nl); fd(rw); fd(lw); fd(shg); fd(xn_t); fd(idx_q_t); fd(idx_sel_t);
            fd(idx_nsel_t); fd(idx_ktmp_cur); fd(mixed_q8); fd(ssmo_q8); fd(attn_o_q8);
            fd(sh_q8); fd(hc_xn); fd(lo_t); fd(rs_t); fd(down_part); fd(df2_tap);
            fd(csr_nhot); fd(csr_li); fd(csr_off); fd(csr_cnt); fd(csr_tok); fd(csr_slot);
            fd(ab_t); fd(ar_bar_seq);
            if (rb_in_vram) {
                fd(qkv_t); fd(idx_ktmp_t);
            } else {
                fh(h_qkv_t); fh(h_idx_ktmp_t);
                qkv_t = nullptr; idx_ktmp_t = nullptr;
            }
            if (ar_owns_host) {
                for (int r = 0; r < 2; ++r) {
                    fh(h_ar_buf[r]);
                    fh(h_ar_flag[r]);
                }
            } else {
                h_ar_buf[0] = h_ar_buf[1] = nullptr;
                h_ar_flag[0] = h_ar_flag[1] = nullptr;
            }
            ar_binbox_self = ar_binbox_peer = nullptr;
            ar_bflag_self = ar_bflag_peer = nullptr;
        }
#endif
        ready        = false;
        ar_ready     = false;
        ar_owns_host = false;
        rb_in_vram   = false;
        maxt         = 0;
        df2_n_taps   = 0;
        vram_bytes_  = 0u;
        host_bytes_  = 0u;
        ar_stride_f  = 0u;
    }
};

// ============================================================================
// Device Kernels (`__HIPCC__` only — GX_KACQ(), 0 spills, 0 grid barriers)
// ============================================================================
#if defined(__HIPCC__)

__device__ __forceinline__ float v04_bf2f(uint16_t b) {
    return __uint_as_float((uint32_t)b << 16);
}
__device__ __forceinline__ float v04_sigm_f(float x) {
    return 1.0f / (1.0f + __expf(-x));
}
__device__ __forceinline__ float v04_silu_f(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

// Exact 0-ULP 4-tap GDN conv dot locked to k_gdn_qkvz_conv / k_gdn_conv_b (GUARDRAILS §3.10).
__device__ __forceinline__ float v04_conv4_dot_exact(float w0, float h0, float w1, float h1,
                                                     float w2, float h2, float w3, float x) {
    float s = w1 * h1;
    s = fmaf(w0, h0, s);
    s = fmaf(w2, h2, s);
    s = fmaf(w3, x, s);
    return s;
}

// Exact 0-ULP butterfly warp sum matching tp2::gx_wsum_dpp (xor 16, 8, 4, 2, 1).
__device__ __forceinline__ float v04_warp_red(float x) {
    const unsigned u = __float_as_uint(x);
    x = x + __uint_as_float(__builtin_amdgcn_permlanex16(u, u, 0x76543210u, 0xfedcba98u, false, false));
    x = x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x168, 0xf, 0xf, true));
    x = x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x164, 0xf, 0xf, true));
    x = x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x162, 0xf, 0xf, true));
    x = x + __int_as_float(__builtin_amdgcn_mov_dpp(__float_as_int(x), 0x161, 0xf, 0xf, true));
    return x;
}

// Exact 0-ULP 256-thread block sum matching tp2::block_red (1 KiB LDS).
__device__ __forceinline__ float v04_block_red_256(float v, float sm[256]) {
    const unsigned tid = threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    if (tid < 32u) {
        float x = ((sm[tid] + sm[tid + 128u]) + (sm[tid + 64u] + sm[tid + 192u])) +
                  ((sm[tid + 32u] + sm[tid + 160u]) + (sm[tid + 96u] + sm[tid + 224u]));
        x += __shfl_down(x, 16, 32);
        x += __shfl_down(x,  8, 32);
        x += __shfl_down(x,  4, 32);
        x += __shfl_down(x,  2, 32);
        x += __shfl_down(x,  1, 32);
        if (tid == 0u) sm[0] = x;
    }
    __syncthreads();
    return sm[0];
}

// ----------------------------------------------------------------------------
// Kernel 1: Direct TP=1 Single-Pass HC Write (`R += block_out * 2 * sigm(inj * 0.25)`)
// Grid: dim3((Spec::kD + 255) / 256, T), Block: 256
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_burst_hc_write(float* __restrict__ R_t,
                     const float* __restrict__ bo_t,
                     const float* __restrict__ inj_t,
                     int T) {
    GX_KACQ();
    static constexpr int kEmbd = Spec::kEmbd;
    static constexpr int kHc   = Spec::kHc;
    static constexpr int kD    = Spec::kD;
    const int i = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    const int t = (int)blockIdx.y;
    if (i >= kD || t >= T) return;
    const int c = i / kEmbd;
    const int d = i - c * kEmbd;
    R_t[(size_t)t * (size_t)kD + (size_t)i] +=
        bo_t[(size_t)t * (size_t)kEmbd + (size_t)d] * 2.0f *
        v04_sigm_f(inj_t[(size_t)t * (size_t)kHc + (size_t)c] * 0.25f);
}

// ----------------------------------------------------------------------------
// Kernel 2: Single-Pass Batched TP=2 P2P All-Reduce + Fused HC Write across ALL T <= 128
// Multi-CU stripe packing + relaxed spin + s_sleep(1) + post-wait acquire (GUARDRAILS §1.4).
// Grid: nb <= 16 blocks, Block: 256
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_burst_ar_sum_hcw(const float* __restrict__ mine,
                       float* __restrict__ out,
                       float* __restrict__ R_t,
                       const float* __restrict__ inj_t,
                       float* __restrict__ binbox_self,
                       const float* __restrict__ binbox_peer,
                       unsigned* __restrict__ bflag_self,
                       unsigned* __restrict__ bflag_peer,
                       unsigned* __restrict__ bar_seq,
                       int* __restrict__ errflag,
                       size_t ar_stride_f,
                       int T,
                       int hcw) {
    GX_KACQ();
    static constexpr int kEmbd      = Spec::kEmbd;
    static constexpr int kHc        = Spec::kHc;
    static constexpr int kD         = Spec::kD;
    static constexpr int kBurstMax  = kV04BurstMaxT<Spec>;
    static constexpr int kQPerTok   = kEmbd >> 2;
    static_assert((kEmbd & 3) == 0, "k_v04_burst_ar_sum_hcw requires kEmbd % 4 == 0");

    const int bid = (int)blockIdx.x;
    const int nb  = (int)gridDim.x;
    const int tid = (int)threadIdx.x;
    const int nq  = (T * kEmbd) >> 2;
    const int chunk = (nq + nb - 1) / nb;
    const int u0  = bid * chunk;
    const int u1  = (u0 + chunk < nq) ? (u0 + chunk) : nq;

    __shared__ float sh_sc[kBurstMax * kHc];
    if (hcw) {
        const int n_inj = T * kHc;
        for (int ti = tid; ti < n_inj; ti += (int)blockDim.x) {
            sh_sc[ti] = v04_sigm_f(inj_t[ti] * 0.25f);
        }
    }

    if constexpr (Spec::kTP == 1) {
        if (hcw) __syncthreads();
        for (int u = u0 + tid; u < u1; u += (int)blockDim.x) {
            const float4 r = reinterpret_cast<const float4*>(mine)[u];
            if (out != mine) reinterpret_cast<float4*>(out)[u] = r;
            if (hcw) {
                const int t = u / kQPerTok;
                const int d = (u - t * kQPerTok) << 2;
                const float r2x = r.x * 2.0f, r2y = r.y * 2.0f;
                const float r2z = r.z * 2.0f, r2w = r.w * 2.0f;
#pragma unroll
                for (int c = 0; c < kHc; ++c) {
                    const float sc = sh_sc[t * kHc + c];
                    float4* rp = reinterpret_cast<float4*>(
                        R_t + (size_t)t * (size_t)kD + (size_t)c * (size_t)kEmbd + (size_t)d);
                    float4 rv = *rp;
                    rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
                    *rp = rv;
                }
            }
        }
        return;
    } else {
        if (bid >= kV04ArMaxBlocks) return;
        const unsigned cur = bar_seq[bid];
        const int slot     = (int)(cur & (unsigned)(kV04ArSlots - 1));
        const unsigned seq = cur + 1u;
        const int fidx     = slot * kV04ArFlagPerSlot + bid * kV04ArFlagLine;
        const size_t soff  = (size_t)slot * ar_stride_f;

        float4* sb4 = reinterpret_cast<float4*>(binbox_self + soff);
        for (int u = u0 + tid; u < u1; u += (int)blockDim.x) {
            sb4[u] = reinterpret_cast<const float4*>(mine)[u];
        }
        __syncthreads();

        if (tid == 0) {
            __threadfence_system();
            __hip_atomic_store(&bflag_self[fidx], seq, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
            __threadfence_system();
            const long long t0 = wall_clock64();
            int timed_out = 0;
            // GUARDRAILS §1.4: relaxed spin + s_sleep(1) + single post-wait acquire
            while (__hip_atomic_load(&bflag_peer[fidx], __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
                __builtin_amdgcn_s_sleep(1);
                if ((long long)(wall_clock64() - t0) > kV04SpinLim) {
                    if (errflag) *errflag = 1;
                    timed_out = 1;
                    break;
                }
            }
            if (!timed_out) {
                (void)__hip_atomic_load(&bflag_peer[fidx], __ATOMIC_ACQUIRE,
                                        __HIP_MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
            }
        }
        __syncthreads();
        if (errflag && *errflag) return;

        const float4* pb4 = reinterpret_cast<const float4*>(binbox_peer + soff);
        for (int u = u0 + tid; u < u1; u += (int)blockDim.x) {
            const float4 v = pb4[u];
            const float4 m = reinterpret_cast<const float4*>(mine)[u];
            float4 r;
            r.x = m.x + v.x;
            r.y = m.y + v.y;
            r.z = m.z + v.z;
            r.w = m.w + v.w;
            reinterpret_cast<float4*>(out)[u] = r;
            if (hcw) {
                const int t = u / kQPerTok;
                const int d = (u - t * kQPerTok) << 2;
                const float r2x = r.x * 2.0f, r2y = r.y * 2.0f;
                const float r2z = r.z * 2.0f, r2w = r.w * 2.0f;
#pragma unroll
                for (int c = 0; c < kHc; ++c) {
                    const float sc = sh_sc[t * kHc + c];
                    float4* rp = reinterpret_cast<float4*>(
                        R_t + (size_t)t * (size_t)kD + (size_t)c * (size_t)kEmbd + (size_t)d);
                    float4 rv = *rp;
                    rv.x += r2x * sc; rv.y += r2y * sc; rv.z += r2z * sc; rv.w += r2w * sc;
                    *rp = rv;
                }
            }
        }
        __syncthreads();
        if (tid == 0) bar_seq[bid] = seq;
    }
}

// ----------------------------------------------------------------------------
// Kernel 3: Single-Launch BlockQ8_1 Quantization (`float[T][K] -> BlockQ8_1[T][K/32]`)
// 8 warps (256 threads) per block, 0 LDS, 0 spills, 0-ULP identical to gxi::ibq_make_warp.
// Grid: dim3(((K >> 5) + 7) / 8, T), Block: 256
// ----------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 4)
k_v04_burst_quant_q8_1(const float* __restrict__ x,
                       gxi::BlockQ8_1* __restrict__ bq,
                       int64_t K,
                       int64_t xstride,
                       int T) {
    GX_KACQ();
    const int t = (int)blockIdx.y;
    if (t >= T) return;
    const int wid  = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t nb = K >> 5;
    const int64_t b  = (int64_t)blockIdx.x * 8 + wid;
    if (b >= nb) return;
    gxi::ibq_make_warp(x + (int64_t)t * xstride + (b << 5),
                       bq + (int64_t)t * nb + b,
                       lane);
}

// ----------------------------------------------------------------------------
// Kernel 4: Single-Launch GDN 4-Tap Conv (`conv4_dot_exact` GUARDRAILS §3.10) + Alpha/Beta
// Feeds existing single-launch `k_gdn_ssm_split8_s50` (via `bo_t`) AND saves `qkv_t`/`ab_t`
// for `burst_rollback_card` in one launch across all T <= kBurstMaxT tokens!
// Grid: ((Spec::kGdnQkvLoc + 255) / 256) + Spec::kLocVHeads, Block: 256
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_burst_gdn_conv_ab(const float* __restrict__ conv_w,
                        float* __restrict__ conv_st,
                        const uint16_t* __restrict__ alpha_w,
                        const uint16_t* __restrict__ beta_w,
                        const float* __restrict__ ssm_a,
                        const float* __restrict__ dt_bias,
                        const float* __restrict__ mixed_t,
                        const float* __restrict__ qkv_in,
                        float* __restrict__ qkv_save,
                        float* __restrict__ y_out,
                        float* __restrict__ bo_t,
                        float* __restrict__ ab_L,
                        int T) {
    GX_KACQ();
    static constexpr int kQkvLoc   = Spec::kGdnQkvLoc;
    static constexpr int kConvBlks = (kQkvLoc + 255) / 256;
    static constexpr int kVH       = Spec::kLocVHeads;
    static constexpr int HD        = Spec::kGdnHeadDim;

    const int bx  = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;

    if (bx >= kConvBlks) {
        const int lv = bx - kConvBlks;
        if (lv >= kVH) return;
        const int is_b = tid >> 7;   // 0 = alpha, 1 = beta
        const int lt   = tid & 127;  // 0..127
        const uint16_t* wrow = (is_b ? beta_w : alpha_w) + (size_t)lv * (size_t)Spec::kEmbd;
        __shared__ float sm[2][128];
        __shared__ float res[2];
#pragma unroll 1
        for (int t = 0; t < T; ++t) {
            const float* mixt = mixed_t + (size_t)t * (size_t)Spec::kEmbd;
            float s = 0.0f;
            for (int it = 0; it < Spec::kGdnAbIters4; ++it) {
                const int i = it * (4 * HD) + lt;
                s = fmaf(v04_bf2f(wrow[i + 0 * HD]), mixt[i + 0 * HD], s);
                s = fmaf(v04_bf2f(wrow[i + 1 * HD]), mixt[i + 1 * HD], s);
                s = fmaf(v04_bf2f(wrow[i + 2 * HD]), mixt[i + 2 * HD], s);
                s = fmaf(v04_bf2f(wrow[i + 3 * HD]), mixt[i + 3 * HD], s);
            }
            sm[is_b][lt] = s;
            __syncthreads();
            if (lt < 32) {
                float x = (sm[is_b][lt] + sm[is_b][lt + 64]) +
                          (sm[is_b][lt + 32] + sm[is_b][lt + 96]);
                x += __shfl_down(x, 16, 32);
                x += __shfl_down(x,  8, 32);
                x += __shfl_down(x,  4, 32);
                x += __shfl_down(x,  2, 32);
                x += __shfl_down(x,  1, 32);
                if (lt == 0) res[is_b] = x;
            }
            __syncthreads();
            if (tid == 0) {
                const float v  = res[0] + dt_bias[lv];
                const float sp = (v > 20.0f) ? v : __logf(1.0f + __expf(v));
                const float bv = v04_sigm_f(res[1]);
                const float lg = sp * ssm_a[lv];
                if (bo_t) {
                    bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)lv] = bv;
                    bo_t[(size_t)t * (size_t)Spec::kEmbd + (size_t)kVH + (size_t)lv] = lg;
                }
                if (ab_L) {
                    ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)lv] = bv;
                    ab_L[(size_t)t * (size_t)(2 * kVH) + (size_t)kVH + (size_t)lv] = lg;
                }
            }
            if (t + 1 < T) __syncthreads();
        }
        return;
    }

    const int c = bx * 256 + tid;
    if (c >= kQkvLoc) return;
    const float* w = conv_w + (size_t)c * 4u;
    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
    float* h = conv_st + (size_t)c * 4u;
    float h0 = h[0], h1 = h[1], h2 = h[2];
    const bool do_save = (qkv_save != nullptr && qkv_save != qkv_in);
#pragma unroll 1
    for (int t = 0; t < T; ++t) {
        const size_t idx = (size_t)t * (size_t)kQkvLoc + (size_t)c;
        const float x = qkv_in[idx];
        if (do_save) qkv_save[idx] = x;
        const float s = v04_conv4_dot_exact(w0, h0, w1, h1, w2, h2, w3, x);
        h0 = h1; h1 = h2; h2 = x;
        y_out[idx] = v04_silu_f(s);
    }
    h[0] = h0; h[1] = h1; h[2] = h2;
}

// ----------------------------------------------------------------------------
// Kernel 5: Single-Launch QSA Prep + v0.3.5 3D M-RoPE (`pos + mrope_delta`)
// + `fp16` / `int8` / `nvfp4` KV Append across ALL T <= kBurstMaxT tokens!
// Grid: dim3(Spec::kLocQHeads + Spec::kLocKvHeads, T), Block: 256
// ----------------------------------------------------------------------------
struct V04KvWriteDesc {
    const float*   q_norm          = nullptr;
    const float*   k_norm          = nullptr;
    __half*        kc              = nullptr;
    __half*        vc              = nullptr;
    int8_t*        k8              = nullptr;
    int8_t*        v8              = nullptr;
    __half*        ks              = nullptr;
    __half*        vs              = nullptr;
    int8_t*        k8h             = nullptr;
    int8_t*        v8h             = nullptr;
    __half*        ksh             = nullptr;
    __half*        vsh             = nullptr;
    const int32_t* kv_page_slot    = nullptr;
    int            kv_i8           = 0;      // 0 = fp16, 1 = int8, 2 = nvfp4 (35B only)
    int            kv_res          = 0;
    int            max_pos_fp16    = 16896;
    int            rank            = 0;
    int32_t        mrope_delta     = 0;
    const int32_t* mrope_delta_dev = nullptr; // optional device ptr (&gx::tp2::g_mrope_dev.delta)
};

template <typename Spec>
__device__ __forceinline__ int8_t* v04_kv_code_wptr(const V04KvWriteDesc& kv, bool is_v,
                                                    int pos, int kvh) {
    static constexpr int  kLocKv      = Spec::kLocKvHeads;
    static constexpr int  kHD         = Spec::kQsaHeadDim;
    static constexpr bool kAllowNvfp4 = Spec::kAllowNvfp4Kv;
    const int kh = (kLocKv == 1) ? 0 : kvh;
    const size_t cs = (kAllowNvfp4 && kv.kv_i8 == 2) ? (size_t)(kHD >> 1) : (size_t)kHD;
    int8_t* base_res  = is_v ? kv.v8  : kv.k8;
    int8_t* base_host = is_v ? kv.v8h : kv.k8h;
    if (kv.kv_page_slot != nullptr) {
        const int s_   = kv.kv_page_slot[pos >> 3];
        const int slot = (s_ >= 0) ? s_ : 0;
        return base_res + (((size_t)slot * 8u + (size_t)(pos & 7)) * (size_t)kLocKv + (size_t)kh) * cs;
    }
    return (pos < kv.kv_res)
               ? (base_res  + ((size_t)pos * (size_t)kLocKv + (size_t)kh) * cs)
               : (base_host + ((size_t)(pos - kv.kv_res) * (size_t)kLocKv + (size_t)kh) * cs);
}

template <typename Spec>
__device__ __forceinline__ __half* v04_kv_sc_wptr(const V04KvWriteDesc& kv, bool is_v,
                                                  int pos, int kvh) {
    static constexpr int  kLocKv      = Spec::kLocKvHeads;
    static constexpr bool kAllowNvfp4 = Spec::kAllowNvfp4Kv;
    const int kh = (kLocKv == 1) ? 0 : kvh;
    const size_t sh = (kAllowNvfp4 && kv.kv_i8 == 2) ? (size_t)10 : (size_t)4;
    __half* base_res  = is_v ? kv.vs  : kv.ks;
    __half* base_host = is_v ? kv.vsh : kv.ksh;
    if (kv.kv_page_slot != nullptr) {
        return base_res + ((size_t)pos * (size_t)kLocKv + (size_t)kh) * sh;
    }
    return (pos < kv.kv_res)
               ? (base_res  + ((size_t)pos * (size_t)kLocKv + (size_t)kh) * sh)
               : (base_host + ((size_t)(pos - kv.kv_res) * (size_t)kLocKv + (size_t)kh) * sh);
}

__device__ __forceinline__ void v04_kv8_store_256(const float* x, int8_t* dst, __half* sc,
                                                  float wmax[8], __half sbuf[4]) {
    const int tid = (int)threadIdx.x;
    const int g = tid >> 6;
    const int e = tid & 63;
    const float v = x[(g << 6) + e];
    float a = fabsf(v);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) a = fmaxf(a, __shfl_xor(a, o));
    if ((tid & 31) == 0) wmax[tid >> 5] = a;
    __syncthreads();
    if (tid < 4) {
        const float am = fmaxf(wmax[2 * tid], wmax[2 * tid + 1]);
        const __half s16 = __float2half(am * (1.0f / 127.0f));
        sbuf[tid] = s16;
        sc[tid]   = s16;
    }
    __syncthreads();
    const float sf = __half2float(sbuf[g]);
    int q = 0;
    if (sf > 0.0f) {
        q = (int)__float2int_rn(v / sf);
        q = q < -127 ? -127 : (q > 127 ? 127 : q);
    }
    dst[(g << 6) + e] = (int8_t)q;
}

template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_burst_qsa_prep_mrope(V04KvWriteDesc kv,
                           float* __restrict__ qg_t,
                           float* __restrict__ kv_t,
                           const int* __restrict__ pos_t,
                           int T) {
    GX_KACQ();
    static constexpr int  kLocQ       = Spec::kLocQHeads;
    static constexpr int  kLocKv      = Spec::kLocKvHeads;
    static constexpr int  kHD         = Spec::kQsaHeadDim;
    static constexpr int  kQsaQLoc    = Spec::kQsaQLoc;
    static constexpr bool kAllowNvfp4 = Spec::kAllowNvfp4Kv;
    static_assert(kHD == 256, "k_v04_burst_qsa_prep_mrope expects kQsaHeadDim == 256");

    const int b   = (int)blockIdx.x;
    const int t   = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    if (t >= T || b >= kLocQ + kLocKv) return;

    __shared__ float  sm[256];
    __shared__ float  r_inv;
    __shared__ float  wmax[8];
    __shared__ __half sbuf[4];

    const int pos = pos_t[t];
    const int32_t mdelta = (kv.mrope_delta_dev != nullptr) ? *kv.mrope_delta_dev : kv.mrope_delta;
    const int rpos = pos + mdelta;

    if (b >= kLocQ) {
        const int kvh = b - kLocQ;
        float* x  = kv_t + (size_t)t * (size_t)(2 * kLocKv * kHD) + (size_t)kvh * (size_t)kHD;
        float* xv = kv_t + (size_t)t * (size_t)(2 * kLocKv * kHD) + (size_t)(kLocKv + kvh) * (size_t)kHD;

        const float ss = v04_block_red_256(fmaf(x[tid], x[tid], 0.0f), sm);
        if (tid == 0) r_inv = rsqrtf(ss / (float)kHD + kV04RmsEps);
        __syncthreads();
        x[tid] = x[tid] * r_inv * kv.k_norm[tid];
        __syncthreads();

        if (tid < (kV04Nrot >> 1)) {
            const int i = tid;
            const float th = (float)rpos * __powf(kV04RopeBase, -2.0f * (float)i / (float)kV04Nrot);
            const float cs = __cosf(th);
            const float sn = __sinf(th);
            const float a  = x[i];
            const float bb = x[i + (kV04Nrot >> 1)];
            x[i]                  = a * cs - bb * sn;
            x[i + (kV04Nrot >> 1)] = a * sn + bb * cs;
        }
        __syncthreads();

        if (kv.kv_i8) {
            if constexpr (kAllowNvfp4) {
                if (kv.kv_i8 == 2) {
                    if (tid < 32) {
                        uint8_t* kc = reinterpret_cast<uint8_t*>(v04_kv_code_wptr<Spec>(kv, false, pos, kvh));
                        uint8_t* vc = reinterpret_cast<uint8_t*>(v04_kv_code_wptr<Spec>(kv, true,  pos, kvh));
                        uint8_t* ks = reinterpret_cast<uint8_t*>(v04_kv_sc_wptr<Spec>(kv, false, pos, kvh));
                        uint8_t* vs = reinterpret_cast<uint8_t*>(v04_kv_sc_wptr<Spec>(kv, true,  pos, kvh));
                        gx::nvfp4::pack_kv256_warp(x, xv,
                                                   kc, ks, reinterpret_cast<float*>(ks + 16),
                                                   vc, vs, reinterpret_cast<float*>(vs + 16), tid);
                    }
                    return;
                }
            }
            v04_kv8_store_256(x,  v04_kv_code_wptr<Spec>(kv, false, pos, kvh),
                              v04_kv_sc_wptr<Spec>(kv, false, pos, kvh), wmax, sbuf);
            v04_kv8_store_256(xv, v04_kv_code_wptr<Spec>(kv, true,  pos, kvh),
                              v04_kv_sc_wptr<Spec>(kv, true,  pos, kvh), wmax, sbuf);
            return;
        }
        const int fh = (kLocKv == 1) ? kv.rank : kvh;
        const size_t cell_off = ((size_t)fh * (size_t)kv.max_pos_fp16 + (size_t)pos) * (size_t)kHD;
        kv.kc[cell_off + (size_t)tid] = __float2half(x[tid]);
        kv.vc[cell_off + (size_t)tid] = __float2half(xv[tid]);
        return;
    }

    float* qv = qg_t + (size_t)t * (size_t)kQsaQLoc + (size_t)b * (size_t)(2 * kHD);
    const float ss = v04_block_red_256(fmaf(qv[tid], qv[tid], 0.0f), sm);
    if (tid == 0) r_inv = rsqrtf(ss / (float)kHD + kV04RmsEps);
    __syncthreads();
    qv[tid] = qv[tid] * r_inv * kv.q_norm[tid];
    __syncthreads();
    if (tid < (kV04Nrot >> 1)) {
        const int i = tid;
        const float th = (float)rpos * __powf(kV04RopeBase, -2.0f * (float)i / (float)kV04Nrot);
        const float cs = __cosf(th);
        const float sn = __sinf(th);
        const float a  = qv[i];
        const float bb = qv[i + (kV04Nrot >> 1)];
        qv[i]                  = a * cs - bb * sn;
        qv[i + (kV04Nrot >> 1)] = a * sn + bb * cs;
    }
}

// ----------------------------------------------------------------------------
// Kernel 6: Single-Launch Top-K Router Tail + Local Expert Filter + `shg` across ALL T <= 128
// 100% Spec::*-parameterized (`kNExperts` 256/512, `kTopK` 8/10, `kTP` 1/2), 0-ULP exact to
// `k_router_tail_b` + `router_top10_8warp`, zero runtime-indexed register arrays!
// Grid: T blocks, Block: 256
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_burst_router_tail(int T,
                        const float* __restrict__ mixed_t,
                        const float* __restrict__ rlogits_t,
                        float* __restrict__ shg_t,
                        int* __restrict__ ids_t,
                        float* __restrict__ rw_t,
                        int* __restrict__ local_e_t,
                        float* __restrict__ lw_t,
                        int* __restrict__ nl_t,
                        const uint16_t* __restrict__ sh_inp,
                        int rank,
                        const uint16_t* __restrict__ ex_map) {
    GX_KACQ();
    static constexpr int kEmbd    = Spec::kEmbd;
    static constexpr int kExperts = Spec::kNExperts;
    static constexpr int kTopK    = Spec::kTopK;
    static_assert(kExperts <= 512 && kTopK <= 12, "k_v04_burst_router_tail geometry");

    const int t = (int)blockIdx.x;
    if (t >= T) return;

    const int tid  = (int)threadIdx.x;
    const int wp   = tid >> 5;
    const int lane = tid & 31;

    const float* mixed = mixed_t + (size_t)t * (size_t)kEmbd;
    const float* rl    = rlogits_t + (size_t)t * (size_t)kExperts;

    __shared__ float red[8];
    __shared__ float sh_topv[8 * kTopK];
    __shared__ int   sh_topi[8 * kTopK];
    __shared__ int   sh_ids[kTopK];
    __shared__ float sh_pw[kTopK];

    // 1. Shared-expert gate sigmoid(sh_inp . mixed) — exact 8-warp ascending sum
    float acc = 0.0f;
    for (int i = tid; i < kEmbd; i += 256) acc = fmaf(v04_bf2f(sh_inp[i]), mixed[i], acc);
    acc = v04_warp_red(acc);
    if (lane == 0) red[wp] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) s += red[w];
        shg_t[t] = v04_sigm_f(s);
    }

    // 2. 8-warp exact Top-K over kExperts (256 or 512) with ascending-index tie-breaking
    const float kNegInf = -3.402823466e+38f;
    const int i0 = wp * 64 + lane;
    const int i1 = wp * 64 + 32 + lane;
    float v0 = (i0 < kExperts) ? rl[i0] : kNegInf;
    float v1 = (i1 < kExperts) ? rl[i1] : kNegInf;

#pragma unroll
    for (int k = 0; k < kTopK; ++k) {
        float bv = v0;
        int   bi = i0;
        if (v1 > bv || (v1 == bv && i1 < bi)) { bv = v1; bi = i1; }
#pragma unroll
        for (int s = 16; s > 0; s >>= 1) {
            const float ov = __shfl_xor(bv, s);
            const int   oi = __shfl_xor(bi, s);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) {
            sh_topv[wp * kTopK + k] = bv;
            sh_topi[wp * kTopK + k] = bi;
        }
        if (i0 == bi) v0 = kNegInf;
        if (i1 == bi) v1 = kNegInf;
    }
    __syncthreads();

    if (tid < 32) {
        float m0 = sh_topv[tid];
        int   j0 = sh_topi[tid];
        float m1 = sh_topv[tid + 32];
        int   j1 = sh_topi[tid + 32];
        float m2 = (tid + 64 < 8 * kTopK) ? sh_topv[tid + 64] : kNegInf;
        int   j2 = (tid + 64 < 8 * kTopK) ? sh_topi[tid + 64] : kExperts;

#pragma unroll
        for (int k = 0; k < kTopK; ++k) {
            float bv = m0;
            int   bi = j0;
            if (m1 > bv || (m1 == bv && j1 < bi)) { bv = m1; bi = j1; }
            if (m2 > bv || (m2 == bv && j2 < bi)) { bv = m2; bi = j2; }
#pragma unroll
            for (int s = 16; s > 0; s >>= 1) {
                const float ov = __shfl_xor(bv, s);
                const int   oi = __shfl_xor(bi, s);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            if (tid == 0) {
                sh_ids[k] = bi;
                sh_pw[k]  = bv;
            }
            if (j0 == bi) m0 = kNegInf;
            if (j1 == bi) m1 = kNegInf;
            if (j2 == bi) m2 = kNegInf;
        }
        if (tid == 0) {
            int*   ids     = ids_t + (size_t)t * (size_t)kTopK;
            float* rw      = rw_t + (size_t)t * (size_t)kTopK;
            int*   local_e = local_e_t + (size_t)t * (size_t)kTopK;
            float* lw      = lw_t + (size_t)t * (size_t)kTopK;
            const float mx = sh_pw[0];
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const float ek = expf(sh_pw[k] - mx);
                sh_pw[k] = ek;
                s += ek;
            }
            const float den = (s > (1.0f / 16384.0f)) ? s : (1.0f / 16384.0f);
            int nl = 0;
#pragma unroll
            for (int k = 0; k < kTopK; ++k) {
                const int id_k = sh_ids[k];
                const float ww = sh_pw[k] / den;
                ids[k] = id_k;
                rw[k]  = ww;
                const int m = ex_map ? (int)ex_map[id_k] : id_k;
                bool owned = true;
                if constexpr (Spec::kTP > 1) owned = ((m & 1) == rank);
                if (owned) {
                    local_e[nl] = m;
                    lw[nl]      = ww;
                    ++nl;
                }
            }
            nl_t[t] = nl;
        }
    }
}

// ----------------------------------------------------------------------------
// Kernel 7: Single-Launch Deterministic Slot-Order Down Fold + Shared Combine
// `down_part[t][0..nl-1]` FP32 ascending-slot fold + `(kShScale * shg[t]) * sh_out` -> `block_out`.
// 0 atomic float races, 0-ULP identical to T=1 and T=2..16!
// Grid: dim3((Spec::kEmbd + 255) / 256, T), Block: 256
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_burst_down_fold_combine(const float* __restrict__ down_part,
                              const float* __restrict__ lw,
                              const int* __restrict__ nl,
                              const float* __restrict__ sh_out,
                              const float* __restrict__ shg,
                              float* __restrict__ block_out,
                              float* __restrict__ routed_out,
                              int T,
                              int sharded_sh = 0) {
    GX_KACQ();
    static constexpr int   kEmbd     = Spec::kEmbd;
    static constexpr int   kTopK     = Spec::kTopK;
    static constexpr float kShBase   = (Spec::kTP > 1) ? 0.5f : 1.0f;

    const int t = (int)blockIdx.y;
    const int r = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (t >= T) return;

    __shared__ int   sh_n;
    __shared__ float sh_sc;
    __shared__ float sh_lw[kTopK];

    const int tid = (int)threadIdx.x;
    if (tid == 0) {
        sh_n  = nl[t];
        const float sh_mul = sharded_sh ? 1.0f : kShBase;
        sh_sc = sh_mul * shg[t];
    }
    if (tid < kTopK) {
        sh_lw[tid] = lw[(size_t)t * (size_t)kTopK + (size_t)tid];
    }
    __syncthreads();

    if (r >= kEmbd) return;
    const int n = sh_n;
    float acc = 0.0f;
    for (int j = 0; j < n; ++j) {
        const float w = sh_lw[j];
        if (w != 0.0f) {
            acc = fmaf(w, down_part[((size_t)t * (size_t)kTopK + (size_t)j) * (size_t)kEmbd + (size_t)r], acc);
        }
    }
    const size_t out_idx = (size_t)t * (size_t)kEmbd + (size_t)r;
    if (routed_out != nullptr) routed_out[out_idx] = acc;
    block_out[out_idx] = acc + sh_sc * sh_out[out_idx];
}

// ----------------------------------------------------------------------------
// Kernel 8: Single-Launch Hot-First Descending-Count CSR Plan Builder (`T <= kBurstMaxT`)
// 100% Spec::*-parameterized, deterministic tie-break by ascending `li`, <= 6 KiB LDS.
// Feeds W3's `k_v04_burst_moe_{gu,down}_wmma` with hottest experts issued first!
// Grid: 1, Block: 256
// ----------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_v04_burst_csr_plan(int T,
                     const int* __restrict__ local_e,
                     const int* __restrict__ nl,
                     const int* __restrict__ ex_loc,
                     unsigned int* __restrict__ ex_hits,
                     int* __restrict__ ex_miss,
                     int offload_cold,
                     int* __restrict__ csr_nhot,
                     int* __restrict__ csr_li,
                     int* __restrict__ csr_off,
                     int* __restrict__ csr_cnt,
                     int* __restrict__ csr_tok,
                     int* __restrict__ csr_slot) {
    GX_KACQ();
    static constexpr int kLE       = Spec::kLocExp;
    static constexpr int kTK       = Spec::kTopK;
    static constexpr int kBurstMax = kV04BurstMaxT<Spec>;
    static_assert(kLE <= 512, "k_v04_burst_csr_plan expects kLocExp <= 512");

    __shared__ int     sh_cnt[kLE];
    __shared__ int     sh_off[kLE];
    __shared__ uint8_t sh_nl[kBurstMax];
    __shared__ int16_t sh_le[kBurstMax * kTK];
    __shared__ int     sh_bkt[kBurstMax + 2];

    const int tid = (int)threadIdx.x;
    for (int li = tid; li < kLE; li += 256) sh_cnt[li] = 0;
    if (tid < T) sh_nl[tid] = (uint8_t)nl[tid];
    if (tid <= kBurstMax + 1) sh_bkt[tid] = 0;

    const int tot_slots = T * kTK;
    for (int idx = tid; idx < tot_slots; idx += 256) {
        const int t = idx / kTK;
        const int j = idx - t * kTK;
        int li = -1;
        if (j < nl[t]) {
            const int m = local_e[idx];
            li = (Spec::kTP > 1) ? (m >> 1) : m;
        }
        sh_le[idx] = (int16_t)li;
    }
    __syncthreads();

    for (int idx = tid; idx < tot_slots; idx += 256) {
        const int li = (int)sh_le[idx];
        if (li >= 0) {
            if (!(offload_cold && ex_loc && ex_loc[li] < 0)) {
                atomicAdd(&sh_cnt[li], 1);
            }
        }
    }
    __syncthreads();

    // Descending-count counting sort over cnt in [1..T] (deterministic ascending `li` tie-break)
    if (tid == 0) {
        int nhot = 0;
        for (int li = 0; li < kLE; ++li) {
            const int c = sh_cnt[li];
            if (c > 0) {
                ++sh_bkt[c];
                ++nhot;
                if (ex_hits) atomicAdd(&ex_hits[li], (unsigned)c);
                if (!offload_cold && ex_miss && ex_loc && ex_loc[li] < 0) atomicAdd(ex_miss, c);
            }
        }
        int ord = 0;
        for (int c = T; c >= 1; --c) {
            const int k = sh_bkt[c];
            sh_bkt[c] = ord;
            ord += k;
        }
        for (int li = 0; li < kLE; ++li) {
            const int c = sh_cnt[li];
            if (c > 0) {
                const int u = sh_bkt[c]++;
                csr_li[u]  = li;
                csr_cnt[u] = c;
            }
        }
        int run = 0;
        for (int u = 0; u < nhot; ++u) {
            const int li = csr_li[u];
            csr_off[u] = run;
            sh_off[li] = run;
            run += csr_cnt[u];
        }
        *csr_nhot = nhot;
    }
    __syncthreads();

    for (int li = tid; li < kLE; li += 256) {
        if (sh_cnt[li] > 0) {
            int pos = sh_off[li];
            for (int t = 0; t < T; ++t) {
                const int n    = (int)sh_nl[t];
                const int base = t * kTK;
                for (int j = 0; j < n; ++j) {
                    if ((int)sh_le[base + j] == li) {
                        csr_tok[pos]  = t;
                        csr_slot[pos] = j;
                        ++pos;
                    }
                }
            }
        }
    }
}

// ============================================================================
// Clean Typed Host Launch Wrappers (Single-Pass, Zero `make_burst_slices()`)
// ============================================================================

template <typename Spec>
static inline void launch_v04_burst_ar_hcw(const V04BurstArena<Spec>& A,
                                           const float* mine, float* out,
                                           float* R_t, const float* inj_t,
                                           int* errflag, int T, bool hcw,
                                           hipStream_t st, int nb = kV04ArMaxBlocks) {
    if constexpr (Spec::kTP == 1) {
        (void)A; (void)errflag; (void)nb;
        if (out != mine) {
            (void)hipMemcpyAsync(out, mine, (size_t)T * (size_t)Spec::kEmbd * sizeof(float),
                                 hipMemcpyDeviceToDevice, st);
        }
        if (hcw) {
            const int gx_d = (Spec::kD + 255) / 256;
            k_v04_burst_hc_write<Spec><<<dim3(gx_d, T), 256, 0, st>>>(R_t, out, inj_t, T);
        }
    } else {
        const int nblk = (nb < 1) ? 1 : ((nb > kV04ArMaxBlocks) ? kV04ArMaxBlocks : nb);
        k_v04_burst_ar_sum_hcw<Spec><<<nblk, 256, 0, st>>>(
            mine, out, R_t, inj_t,
            A.ar_binbox_self, A.ar_binbox_peer,
            A.ar_bflag_self, A.ar_bflag_peer,
            A.ar_bar_seq, errflag, A.ar_stride_f, T, hcw ? 1 : 0);
    }
}

static inline void launch_v04_burst_quant_q8_1(const float* x, gxi::BlockQ8_1* bq,
                                               int64_t K, int64_t xstride, int T,
                                               hipStream_t st) {
    const int gx_b = (int)(((K >> 5) + 7) / 8);
    k_v04_burst_quant_q8_1<<<dim3(gx_b, T), 256, 0, st>>>(x, bq, K, xstride, T);
}

template <typename Spec>
static inline void launch_v04_burst_gdn_conv_ab(const float* conv_w, float* conv_st,
                                                const uint16_t* alpha_w, const uint16_t* beta_w,
                                                const float* ssm_a, const float* dt_bias,
                                                const float* mixed_t, const float* qkv_in,
                                                float* qkv_save, float* y_out,
                                                float* bo_t, float* ab_L,
                                                int T, hipStream_t st) {
    static constexpr int kGrid = ((Spec::kGdnQkvLoc + 255) / 256) + Spec::kLocVHeads;
    k_v04_burst_gdn_conv_ab<Spec><<<kGrid, 256, 0, st>>>(
        conv_w, conv_st, alpha_w, beta_w, ssm_a, dt_bias,
        mixed_t, qkv_in, qkv_save, y_out, bo_t, ab_L, T);
}

template <typename Spec>
static inline void launch_v04_burst_qsa_prep_mrope(const V04KvWriteDesc& kv,
                                                   float* qg_t, float* kv_t,
                                                   const int* pos_t, int T,
                                                   hipStream_t st) {
    const dim3 gr(Spec::kLocQHeads + Spec::kLocKvHeads, T);
    k_v04_burst_qsa_prep_mrope<Spec><<<gr, 256, 0, st>>>(kv, qg_t, kv_t, pos_t, T);
}

template <typename Spec>
static inline void launch_v04_burst_router_tail(int T, const float* mixed_t,
                                                const float* rlogits_t, float* shg_t,
                                                int* ids_t, float* rw_t,
                                                int* local_e_t, float* lw_t, int* nl_t,
                                                const uint16_t* sh_inp, int rank,
                                                const uint16_t* ex_map, hipStream_t st) {
    k_v04_burst_router_tail<Spec><<<T, 256, 0, st>>>(
        T, mixed_t, rlogits_t, shg_t, ids_t, rw_t, local_e_t, lw_t, nl_t, sh_inp, rank, ex_map);
}

template <typename Spec>
static inline void launch_v04_burst_down_fold_combine(const float* down_part,
                                                      const float* lw, const int* nl,
                                                      const float* sh_out, const float* shg,
                                                      float* block_out, float* routed_out,
                                                      int T, hipStream_t st,
                                                      int sharded_sh = 0) {
    const int gx_e = (Spec::kEmbd + 255) / 256;
    k_v04_burst_down_fold_combine<Spec><<<dim3(gx_e, T), 256, 0, st>>>(
        down_part, lw, nl, sh_out, shg, block_out, routed_out, T, sharded_sh);
}

template <typename Spec>
static inline void launch_v04_burst_csr_plan(int T, const int* local_e, const int* nl,
                                             const int* ex_loc, unsigned int* ex_hits,
                                             int* ex_miss, int offload_cold,
                                             int* csr_nhot, int* csr_li, int* csr_off,
                                             int* csr_cnt, int* csr_tok, int* csr_slot,
                                             hipStream_t st) {
    k_v04_burst_csr_plan<Spec><<<1, 256, 0, st>>>(
        T, local_e, nl, ex_loc, ex_hits, ex_miss, offload_cold,
        csr_nhot, csr_li, csr_off, csr_cnt, csr_tok, csr_slot);
}

#endif  // defined(__HIPCC__)

}  // namespace w4
}  // namespace v04
}  // namespace gx
