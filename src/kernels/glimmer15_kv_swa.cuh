// glimmer15_kv_swa.cuh — Ring-Buffered SWA-2048 (39L) + Full-History Global NoPE KV (13L)
// Layout, SWA Bounded Replay Descriptor, v0.3.0 P3 DC-Box Hook, & Attention Kernels
// for Meta Muse-Glimmer-1.5-30B (1 KV Head/Card on TP=2, 1M Ctx, gfx11-engine v0.3.5 / c95661b).
//
// Features:
//   - 39 SWA-2048 layers permanently pinned in fixed-VRAM ring buffers (NEVER touch CardPager!):
//       * Mode A (Pow2Mask4096): ring_cap = 4096, 1-cycle `& 4095` wrap (78.0 MiB/card FP16 on TP=2)
//       * Mode B (Tight2112)   : ring_cap = 2112 (2048 + 64 rollback slack, 40.22 MiB/card FP16) for B=4/8 slots
//       * SWA Bounded Replay (`Glimmer15SwaReplayDesc`): `0 B` SWA persisted to SSD in GXKV0004!
//   - 13 Global NoPE layers (L % 4 == 3: 3,7,11,...,51):
//       * Zero RoPE (`has_rope == false`), `kUsesMrope == false`, 1 KV head/card on TP=2 (`head_dim = 128`)
//       * Supports FP16 (512 B/tok), INT8 group-32 (272 B/tok), Q4_1 group-32 (160 B/tok), NVFP4 group-16 (144 B/tok)
//       * Paged block-table descriptor (`kPageToks = 8`) directly compatible with MFlashKV / Stage-6 CardPager
//       * Opt-in v0.3.0 P3 `DC-Box` hook (`Glimmer15DcBoxPage` 272 B/page, `Glimmer15DcBoxHookDesc`,
//         0.000000% upper-bound violation theorem, 55.25 MiB/card @ 128K / 442.0 MiB/card @ 1M, 0 B on SWA!)
//   - Continuous Batching Multi-Slot Table (`B <= 16` concurrent slots) with zero cross-slot bleed
//   - Parameterless QK-Norm (`RMSNorm(Q, 1e-5) * 3.87`, `RMSNorm(K, 1e-5) * 1.0`) + dual-mode RoPE:
//       * Target SWA layers (`IS_NEOX=false`): NORM consecutive-pair RoPE (`theta = 500,000`, `n_rot = 128`)
//       * Target Global layers (`USE_ROPE=false`): NoPE (`L % 4 == 3`)
//       * DFlash-2 drafter (`IS_NEOX=true`): NEOX split-half `rotate_half` RoPE (`theta = 500,000`, all 5L!)
//
// Strict gfx1100 GUARDRAILS.md & v0.3.5 compliance:
//   - §1.3  : ZERO grid arrival barriers.
//   - §1.13 : ZERO runtime-indexed local register arrays (0 AMDGPUPromoteAlloca, 0 spills, 0 priv;
//             1-cycle `v_perm_b32` FP4 E2M1 unpack on gfx1100!).
//   - §3.17 : Separate `__shared__ float sm_max[]` & `sm_sum[]` + seeded `tmax = sm_max[0]` (zero WAR race).
//   - §3.19 / C13 : Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` on EVERY graphed decode kernel.
//   - C14   : All descriptors live strictly outside `gx::tp2::Args` (`sizeof(Args) == 1120` preserved).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "kernels/dense_tp2_swiglu.cuh"
#include "kernels/glimmer15_spec.hpp"

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#endif

#if defined(__has_include)
#  if __has_include("kernels/kacq_s50.cuh")
#    include "kernels/kacq_s50.cuh"
#  endif
#endif

#ifndef GX_KACQ
#  define GX_KACQ() do {} while (0)
#endif

namespace gx {
namespace glimmer15 {

static constexpr int kMaxBatchSlots   = 16;    // Continuous batching concurrent slot ceiling (B=4/8/16)
static constexpr int kMaxSpecVerifyT  = 16;    // Matches DFlash-2 block_size = 16
static constexpr int kKvPageToks      = 8;     // Matches MFlashKV / CardPager / DC-Box 8-token page granularity
static constexpr int kSwaRingPow2Cap  = 4096;  // 1-cycle `& 4095` wrap
static constexpr int kSwaRingTightCap = 2112;  // 2048 + 64 rollback slack for tight B=4/8 packing

// ============================================================================
// 1. SWA Ring Addressing, Speculative Rollback & SWA Bounded Replay Descriptor
// ============================================================================
GX_GL15_HD int swa_ring_index(int abs_pos, int ring_cap, bool is_pow2) {
    if (is_pow2) return abs_pos & (ring_cap - 1);
    const int r = abs_pos % ring_cap;
    return (r < 0) ? (r + ring_cap) : r;
}

GX_GL15_HD void swa_causal_bounds(int q_pos, int window, int& lo, int& hi) {
    hi = q_pos;
    lo = q_pos - window + 1;
    if (lo < 0) lo = 0;
}

// Split-KV SWA Wave32 split count: 32 splits on both TP=1 and TP=2 (matching Spec::kAttnSplits = 32,
// 0 B extra part_o/m/l VRAM!). With GQA-16 cooperative KV-sharing CTAs (grid = (32, loc_kv_heads, T),
// block = 256 = 8 Wave32 warps x 2 Q-heads/warp), TP=1 launches 64 WGs (512 waves across 48 WGPs / 96 CUs,
// 64 tokens/WG = 8 TILE_P=8 steps) and TP=2 launches 32 WGs (256 waves, 64 tokens/WG), identically across
// T=1, T>=2, prefill, and DynTree -> 100% 0-ULP T=1 == T>=2 == DynTree parity!
GX_GL15_HD constexpr int glimmer15_swa_splits(int tp) {
    (void)tp;
    return 32;
}

// Exact split partition of [lo, hi] for query position `qp` (independent of T or q_base_pos!).
GX_GL15_HD void glimmer15_swa_split_range(int qp, int swa_window, int n_splits, int sp,
                                          int& p_beg, int& p_end) {
    int lo = 0, hi = 0;
    swa_causal_bounds(qp, swa_window, lo, hi);
    const int span  = hi - lo + 1;
    const int chunk = (span + n_splits - 1) / n_splits;
    p_beg = lo + sp * chunk;
    p_end = (p_beg + chunk < hi + 1) ? (p_beg + chunk) : (hi + 1);
}

// Non-clobbering prefill tile cap for an SWA ring buffer: writing T tokens at base_pos..base_pos+T-1
// before reading [base_pos - swa_window + 1, base_pos] requires (T - 1) + (swa_window - 1) < ring_cap.
GX_GL15_HD int glimmer15_swa_max_safe_tile(int swa_ring_cap, int swa_window, int want_tile = 128) {
    if (want_tile < 1) return 1;
    if (swa_ring_cap <= swa_window) return 1;
    const int safe = swa_ring_cap - swa_window + 1;
    return (want_tile < safe) ? want_tile : safe;
}

// Canonical 64 B cache-line-spaced TP=2 AR flag index (matches decode_v04_p2_foldins.hip:568 & k_ar_b).
GX_GL15_HD int glimmer15_ar_flag_index(int slot, int g,
                                       int flag_per_slot = 256, int flag_line = 16) {
    return slot * flag_per_slot + g * flag_line;
}

// Safe AR slice width so chunked T=128 prefill AR NEVER overruns P.binbox_self/peer (`ar_batch_stride`).
GX_GL15_HD int glimmer15_ar_chunk_t(int ar_batch_stride, int embd, int max_chunk = 16) {
    if (embd <= 0 || ar_batch_stride < embd) return 1;
    const int cap = ar_batch_stride / embd;
    const int lim = (max_chunk > 0) ? max_chunk : cap;
    return (cap < lim) ? cap : lim;
}

// Shared DC-Box page rebuild range [pg_lo, pg_hi] covering [max(0, base_pos - lookback_toks), base_pos + n_toks).
GX_GL15_HD void glimmer15_dcbox_page_range(int base_pos, int n_toks, int lookback_toks,
                                           int max_pages, int& pg_lo, int& pg_hi) {
    if (n_toks <= 0 || max_pages <= 0) {
        pg_lo = 0;
        pg_hi = -1;
        return;
    }
    const int end_pos = base_pos + n_toks;
    int lo_pos = base_pos - lookback_toks;
    if (lo_pos < 0) lo_pos = 0;
    pg_lo = lo_pos / kKvPageToks;
    pg_hi = (end_pos - 1) / kKvPageToks;
    if (pg_hi >= max_pages) pg_hi = max_pages - 1;
}

// Legacy compact replay plan (preserved for source compatibility)
struct SwaBoundedReplayPlan {
    int replay_start_pos = 0;
    int replay_len       = 0;
};

constexpr SwaBoundedReplayPlan plan_glimmer15_swa_replay(int committed_len, int window = 2048) {
    if (committed_len <= 0) return {0, 0};
    const int len = (committed_len < window) ? committed_len : window;
    return {committed_len - len, len};
}

// Full SWA Bounded Replay Descriptor for SessionStore GXKV0004 (strictly outside gx::tp2::Args, C14!).
// Guarantees ZERO bytes of SWA KV persisted to SSD: restoring a 1M-token session loads ONLY
// the 13 Global NoPE KV layers from NVMe/SSD and replays the trailing `min(committed_len, 2048)`
// tokens to reconstruct all 39 SWA-2048 rings bit-exact in < 0.45 s!
struct Glimmer15SwaReplayDesc {
    static constexpr int      kSwaLayers           = MuseGlimmer15_TP2_Spec::kSwaLayers;   // 39
    static constexpr int      kSwaWindow           = MuseGlimmer15_TP2_Spec::kSwaWindow;   // 2048
    static constexpr uint64_t kSwaPersistedSsdBytes = 0ULL;                                // 0 B SWA on SSD!
    static constexpr bool     kSkipCardPagerForSwa = true;

    int  committed_len    = 0;
    int  replay_start_pos = 0;
    int  replay_len       = 0;
    int  swa_window       = kSwaWindow;
    int  swa_ring_cap     = kSwaRingPow2Cap;
    bool swa_ring_is_pow2 = true;

    constexpr bool covers_committed_window() const {
        if (committed_len <= 0) return replay_len == 0;
        const int last_pos = committed_len - 1;
        const int want_lo  = (last_pos - swa_window + 1 > 0) ? (last_pos - swa_window + 1) : 0;
        return (replay_start_pos <= want_lo) && ((replay_start_pos + replay_len) == committed_len);
    }
};

constexpr Glimmer15SwaReplayDesc make_glimmer15_swa_replay_desc(
    int committed_len, int swa_window = 2048, int swa_ring_cap = kSwaRingPow2Cap)
{
    Glimmer15SwaReplayDesc d{};
    d.committed_len    = (committed_len > 0) ? committed_len : 0;
    d.swa_window       = swa_window;
    d.swa_ring_cap     = swa_ring_cap;
    d.swa_ring_is_pow2 = (swa_ring_cap > 0) && ((swa_ring_cap & (swa_ring_cap - 1)) == 0);
    const auto p       = plan_glimmer15_swa_replay(d.committed_len, swa_window);
    d.replay_start_pos = p.replay_start_pos;
    d.replay_len       = p.replay_len;
    return d;
}

// ============================================================================
// 2. v0.3.0 P3 `DC-Box` Bounding-Box Hook Descriptor for 13 Global NoPE Layers
//    Matches `src/kernels/kv_v03_dc_box.hip` `DcBoxPageD<128>` verbatim (`C16`).
//    - Applies ONLY to the 13 Global NoPE layers (`L % 4 == 3`, `kKvLayoutKind == kSplitGqa`,
//      `HD = 128`, `1` KV head/card on TP=2, `kUsesMrope = false` -> skips `g_mrope_dev`!).
//    - Strictly outside `gx::tp2::Args` (`C14`: `sizeof(Args) == 1120` preserved).
// ============================================================================
struct alignas(16) Glimmer15DcBoxPage {
    static constexpr int kHeadDim  = MuseGlimmer15_TP2_Spec::kQsaHeadDim;  // 128
    static constexpr int kGrpSize  = 64;                                   // Matches kv_v03_dc_box.hip:70
    static constexpr int kNumGrps  = kHeadDim / kGrpSize;                  // 2
    static constexpr int kScSlots  = (kNumGrps + 7) & ~7;                  // 8 (16-byte aligned)

    int8_t   qmin[kHeadDim];
    int8_t   qmax[kHeadDim];
    uint16_t sc[kScSlots];
};
static_assert(sizeof(Glimmer15DcBoxPage) == 272 && alignof(Glimmer15DcBoxPage) == 16,
              "Glimmer15DcBoxPage must match gx::tp2::dc_box::DcBoxPageD<128> (272 B)");

struct Glimmer15DcBoxHookDesc {
    static constexpr int          kGlobalLayers = MuseGlimmer15_TP2_Spec::kGlobalKvLayers; // 13
    static constexpr int          kHeadDim      = Glimmer15DcBoxPage::kHeadDim;            // 128
    static constexpr int          kGrpSize      = Glimmer15DcBoxPage::kGrpSize;            // 64
    static constexpr int          kNumGrps      = Glimmer15DcBoxPage::kNumGrps;            // 2
    static constexpr int          kPageToks     = kKvPageToks;                             // 8
    static constexpr bool         kUsesMrope    = MuseGlimmer15_TP2_Spec::kUsesMrope;      // false (skip g_mrope_dev!)
    static constexpr bool         kHasRope      = false;                                   // Global layers are NoPE!
    static constexpr KvLayoutKind kKvLayout     = MuseGlimmer15_TP2_Spec::kKvLayoutKind;   // kSplitGqa
    static constexpr float        kUbEpsGuard   = 1.0f / 8192.0f;                          // Matches kv_v03_dc_box.hip:77
    static constexpr float        kUbSubFloor   = 1.0e-35f;                                // Matches kv_v03_dc_box.hip:78

    bool                enabled      = false;
    int                 loc_kv_heads = 1;       // 1 on TP=2, 2 on TP=1
    int                 max_pages    = 0;       // Max physical Global KV pages in CardPager pool
    int                 eff_width    = 2048;    // Active sparse token budget when DC-Box pruning engages
    int                 sink_pages   = 4;       // Pinned attention sink pages (0..3 -> 32 tokens)
    int                 local_pages  = 64;      // Pinned local sliding tail pages (512 tokens)
    float               tau_override = 0.0f;    // Optional >0 pruning margin override (0 => auto log(n_kv/eff_width)+6)
    Glimmer15DcBoxPage* boxes        = nullptr; // [kGlobalLayers][max_pages][loc_kv_heads]

    static constexpr bool is_applicable_layer(int L) {
        return (L >= 0 && L < MuseGlimmer15_TP2_Spec::kLayers) &&
               (MuseGlimmer15_TP2_Spec::global_kv_slot(L) >= 0);
    }

    constexpr uint64_t vram_bytes() const {
        return static_cast<uint64_t>(kGlobalLayers) *
               static_cast<uint64_t>(max_pages > 0 ? max_pages : 0) *
               static_cast<uint64_t>(loc_kv_heads > 0 ? loc_kv_heads : 0) *
               sizeof(Glimmer15DcBoxPage);
    }

    GX_GL15_METHOD Glimmer15DcBoxPage* box_ptr(int glob_layer, int phys_page, int kvh) const {
        const size_t idx = (static_cast<size_t>(glob_layer) * static_cast<size_t>(max_pages) +
                            static_cast<size_t>(phys_page)) * static_cast<size_t>(loc_kv_heads) +
                           static_cast<size_t>(kvh);
        return boxes + idx;
    }
};

// Exact outward-rounded FP16 ceiling + int8 [qmin, qmax] box quantization (mirrors kv_v03_dc_box.hip:169-239)
GX_GL15_HD uint16_t dcbox_f32_to_fp16_ceil_pos(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 65504.0f) return 0x7BFFu;
    uint16_t h = f32_to_fp16_bits(x);
    if (h >= 0x7BFFu) return 0x7BFFu;
    if (h == 0u || fp16_bits_to_f32(h) < x) ++h;
    return h;
}

GX_GL15_HD uint16_t dcbox_group_scale_ceil(float ag, float& out_s_f) {
    if (!(ag > 0.0f)) {
        out_s_f = 0.0f;
        return 0u;
    }
    uint16_t s_bits = dcbox_f32_to_fp16_ceil_pos(ag * (1.0f / 127.0f));
    float s_f = fp16_bits_to_f32(s_bits);
    if (127.0f * s_f < ag && s_bits < 0x7BFFu) {
        ++s_bits;
        s_f = fp16_bits_to_f32(s_bits);
    }
    out_s_f = s_f;
    return s_bits;
}

GX_GL15_HD void dcbox_quant_minmax_elem(float kmin, float kmax, float s_f,
                                        int8_t& out_qmin, int8_t& out_qmax) {
    if (!(s_f > 0.0f)) {
        out_qmin = 0;
        out_qmax = 0;
        return;
    }
#if defined(__HIP_DEVICE_COMPILE__)
    int qlo = static_cast<int>(floorf(kmin / s_f));
    int qhi = static_cast<int>(ceilf(kmax / s_f));
#else
    int qlo = static_cast<int>(std::floor(kmin / s_f));
    int qhi = static_cast<int>(std::ceil(kmax / s_f));
#endif
    if (qlo < -127) qlo = -127;
    if (qlo >  127) qlo =  127;
    while (static_cast<float>(qlo) * s_f > kmin && qlo > -127) --qlo;

    if (qhi < -127) qhi = -127;
    if (qhi >  127) qhi =  127;
    while (static_cast<float>(qhi) * s_f < kmax && qhi < 127) ++qhi;

    if (qlo > qhi) qlo = qhi;
    out_qmin = static_cast<int8_t>(qlo);
    out_qmax = static_cast<int8_t>(qhi);
}

inline void glimmer15_dcbox_quantize_page_host(const float* k_rows, int n_toks,
                                               Glimmer15DcBoxPage& out_box) {
    for (int g = 0; g < Glimmer15DcBoxPage::kScSlots; ++g) out_box.sc[g] = 0u;
    if (n_toks <= 0) {
        std::memset(out_box.qmin, 0, sizeof(out_box.qmin));
        std::memset(out_box.qmax, 0, sizeof(out_box.qmax));
        return;
    }
    float kmin[128], kmax[128];
    for (int d = 0; d < 128; ++d) {
        float mn = k_rows[d], mx = mn;
        for (int t = 1; t < n_toks; ++t) {
            const float v = k_rows[static_cast<size_t>(t) * 128 + d];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        kmin[d] = mn;
        kmax[d] = mx;
    }
    for (int g = 0; g < Glimmer15DcBoxPage::kNumGrps; ++g) {
        const int d0 = g * Glimmer15DcBoxPage::kGrpSize;
        float ag = 0.0f;
        for (int i = 0; i < Glimmer15DcBoxPage::kGrpSize; ++i) {
            const float a = std::max(std::fabs(kmin[d0 + i]), std::fabs(kmax[d0 + i]));
            if (a > ag) ag = a;
        }
        float s_f = 0.0f;
        out_box.sc[g] = dcbox_group_scale_ceil(ag, s_f);
        for (int i = 0; i < Glimmer15DcBoxPage::kGrpSize; ++i) {
            dcbox_quant_minmax_elem(kmin[d0 + i], kmax[d0 + i], s_f,
                                    out_box.qmin[d0 + i], out_box.qmax[d0 + i]);
        }
    }
}

// Soundness upper-bound & midpoint dot-product evaluator on HD=128 Global NoPE page box.
inline void glimmer15_dcbox_score_upper_host(const float q[128], const Glimmer15DcBoxPage& box,
                                             float& out_upper, float& out_mid) {
    float m_acc = 0.0f, h_acc = 0.0f, ab_acc = 0.0f;
    for (int g = 0; g < Glimmer15DcBoxPage::kNumGrps; ++g) {
        const float half_s = 0.5f * fp16_bits_to_f32(box.sc[g]);
        const int d0 = g * Glimmer15DcBoxPage::kGrpSize;
        for (int i = 0; i < Glimmer15DcBoxPage::kGrpSize; ++i) {
            const int qlo = static_cast<int>(box.qmin[d0 + i]);
            const int qhi = static_cast<int>(box.qmax[d0 + i]);
            const float mid_d  = half_s * static_cast<float>(qhi + qlo);
            const float half_d = half_s * static_cast<float>(qhi - qlo);
            const float qv     = q[d0 + i];
            const float aq     = std::fabs(qv);
            m_acc  = std::fma(qv, mid_d, m_acc);
            h_acc  = std::fma(aq, half_d, h_acc);
            ab_acc = std::fma(aq, std::fabs(mid_d) + half_d, ab_acc);
        }
    }
    const float guard = (ab_acc > 0.0f)
        ? std::max(Glimmer15DcBoxHookDesc::kUbEpsGuard * ab_acc, Glimmer15DcBoxHookDesc::kUbSubFloor)
        : 0.0f;
    out_mid   = m_acc;
    out_upper = (m_acc + h_acc) + guard;
}

// Sound DC-Box pruning helpers (shared verbatim by host unit tests & gfx1100 split-KV kernels).
GX_GL15_HD int glimmer15_dcbox_tail_start(int cur_pg, int sink_pages, int local_pages) {
    int ts = cur_pg + 1 - local_pages;
    if (ts < sink_pages) ts = sink_pages;
    return ts;
}

GX_GL15_HD bool glimmer15_dcbox_is_pinned_page(int lp, int cur_pg, int sink_pages, int local_pages) {
    if (lp < sink_pages) return true;
    const int ts = glimmer15_dcbox_tail_start(cur_pg, sink_pages, local_pages);
    return lp >= ts;
}

GX_GL15_HD float glimmer15_dcbox_default_tau(int n_kv, int eff_width, float tau_override = 0.0f) {
    if (eff_width <= 0 || n_kv <= eff_width) return 1.0e30f;
    if (tau_override > 0.0f) return tau_override;
    const float ratio = static_cast<float>(n_kv) / static_cast<float>(eff_width);
#if defined(__HIP_DEVICE_COMPILE__)
    return __logf(ratio) + 6.0f;
#else
    return std::log(ratio) + 6.0f;
#endif
}

// Pure host decision predicate: returns `true` iff cold page `lp` is provably prunable
// (`!pinned && ub_score < ref_max - tau`). Sink/local halo pages ALWAYS return `false`.
inline bool glimmer15_dcbox_should_prune_page_host(
    const float q[128],
    const Glimmer15DcBoxPage& box,
    int lp,
    int cur_pg,
    int n_kv,
    const Glimmer15DcBoxHookDesc& dc,
    float ref_max_scaled)
{
    if (!dc.enabled || n_kv <= dc.eff_width || dc.eff_width <= 0) return false;
    if (glimmer15_dcbox_is_pinned_page(lp, cur_pg, dc.sink_pages, dc.local_pages)) return false;
    constexpr float kKqScale = 0.08838834764831844f;
    float ub = 0.0f, mid = 0.0f;
    glimmer15_dcbox_score_upper_host(q, box, ub, mid);
    const float tau = glimmer15_dcbox_default_tau(n_kv, dc.eff_width, dc.tau_override);
    return (ub * kKqScale) < (ref_max_scaled - tau);
}

// ============================================================================
// 3. KV Quantization Pack / Unpack Helpers (FP16, INT8 g32, Q4_1 g32, NVFP4 g16)
// ============================================================================
// Pack/unpack ONE KV vector of length D=128 in the selected KvQuantFormat.
// Byte sizes (single K or V vector of 128 elems):
//   FP16: 256 B | INT8_G32: 136 B | Q4_1_G32: 80 B | NVFP4_G16: 72 B
inline void kv_pack_vec128(const float src[128], uint8_t* dst, KvQuantFormat fmt) {
    if (fmt == KvQuantFormat::kFP16) {
        for (int i = 0; i < 128; ++i) {
            const uint16_t h = f32_to_fp16_bits(src[i]);
            std::memcpy(dst + i * 2, &h, 2);
        }
    } else if (fmt == KvQuantFormat::kINT8_G32) {
        for (int g = 0; g < 4; ++g) {
            encode_block_q8_0(src + g * 32, dst + g * 34);
        }
    } else if (fmt == KvQuantFormat::kQ4_1_G32) {
        // GGML Q4_1: 20 B per 32 elems = [fp16 d, fp16 m, uint8 qs[16]]
        for (int g = 0; g < 4; ++g) {
            const float* xg = src + g * 32;
            uint8_t* dg = dst + g * 20;
            float lo = xg[0], hi = xg[0];
            for (int i = 1; i < 32; ++i) { lo = std::min(lo, xg[i]); hi = std::max(hi, xg[i]); }
            const float d_val = (hi > lo) ? ((hi - lo) / 15.0f) : 0.0f;
            const uint16_t dh = f32_to_fp16_bits(d_val);
            const uint16_t mh = f32_to_fp16_bits(lo);
            const float df = fp16_bits_to_f32(dh);
            const float mf = fp16_bits_to_f32(mh);
            std::memcpy(dg + 0, &dh, 2);
            std::memcpy(dg + 2, &mh, 2);
            const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
            for (int j = 0; j < 16; ++j) {
                int q0 = std::max(0, std::min(15, static_cast<int>(std::lrintf((xg[j]      - mf) * inv))));
                int q1 = std::max(0, std::min(15, static_cast<int>(std::lrintf((xg[j + 16] - mf) * inv))));
                dg[4 + j] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
            }
        }
    } else {
        // NVFP4_G16: 8 groups of 16 elems -> 9 B/group = [uint8 fp8_scale, uint8 qs[8]] = 72 B total
        for (int g = 0; g < 8; ++g) {
            const float* xg = src + g * 16;
            uint8_t* dg = dst + g * 9;
            float amax = 0.0f;
            for (int i = 0; i < 16; ++i) amax = std::max(amax, std::fabs(xg[i]));
            const uint8_t sc8 = f32_to_fp8_e4m3_pos(amax / 6.0f);
            const float   sc  = fp8_e4m3_pos_to_f32(sc8);
            dg[0] = sc8;
            auto q_fp4 = [&](float v) -> uint8_t {
                const uint8_t sign = (v < 0.0f) ? 8u : 0u;
                const float av = (sc > 0.0f) ? (std::fabs(v) / sc) : 0.0f;
                uint8_t best = 0;
                float best_err = 1e30f;
                for (uint8_t k = 0; k < 8u; ++k) {
                    const float err = std::fabs(av - kFp4E2M1Lut[k]);
                    if (err < best_err) { best_err = err; best = k; }
                }
                return static_cast<uint8_t>(sign | best);
            };
            for (int j = 0; j < 8; ++j) {
                dg[1 + j] = static_cast<uint8_t>(q_fp4(xg[2 * j]) | (q_fp4(xg[2 * j + 1]) << 4));
            }
        }
    }
}

GX_GL15_HD void kv_unpack_vec128(const uint8_t* src, float dst[128], KvQuantFormat fmt) {
    if (fmt == KvQuantFormat::kFP16) {
        for (int i = 0; i < 128; ++i) {
            dst[i] = fp16_bits_to_f32(ld_u16_unaligned(src + i * 2));
        }
    } else if (fmt == KvQuantFormat::kINT8_G32) {
        for (int g = 0; g < 4; ++g) {
            decode_block_q8_0(src + g * 34, dst + g * 32);
        }
    } else if (fmt == KvQuantFormat::kQ4_1_G32) {
        for (int g = 0; g < 4; ++g) {
            const uint8_t* sg = src + g * 20;
            const float d = fp16_bits_to_f32(ld_u16_unaligned(sg + 0));
            const float m = fp16_bits_to_f32(ld_u16_unaligned(sg + 2));
            float* y = dst + g * 32;
            for (int j = 0; j < 16; ++j) {
                const uint8_t b = sg[4 + j];
                y[j]      = d * static_cast<float>(b & 0x0Fu) + m;
                y[j + 16] = d * static_cast<float>(b >> 4)    + m;
            }
        }
    } else {
        for (int g = 0; g < 8; ++g) {
            const uint8_t* sg = src + g * 9;
            const float sc = fp8_e4m3_pos_to_f32(sg[0]);
            float* y = dst + g * 16;
            for (int j = 0; j < 8; ++j) {
                const uint8_t b = sg[1 + j];
                y[2 * j + 0] = sc * gl15_fp4_e2m1_to_f32(b & 0x0Fu);
                y[2 * j + 1] = sc * gl15_fp4_e2m1_to_f32(b >> 4);
            }
        }
    }
}

// ============================================================================
// 4. Continuous-Batching Multi-Slot SWA + Paged Global KV Descriptors
//    Strictly outside `gx::tp2::Args` (C14).
// ============================================================================
struct SlotKvDesc {
    int            slot_id       = 0;       // Continuous-batching slot index [0..B-1]
    int            committed_pos = 0;       // Number of committed tokens in this slot
    int            max_pages     = 0;       // Capacity of global page_table
    const int32_t* page_table    = nullptr; // Logical page -> physical CardPager page ID (Global layers ONLY)
};

struct Glimmer15KvArenaDesc {
    int           n_swa_layers     = 39;
    int           n_global_layers  = 13;
    int           swa_window       = 2048;
    int           swa_ring_cap     = kSwaRingPow2Cap; // 4096 (pow2) or 2112 (tight)
    bool          swa_ring_is_pow2 = true;
    int           loc_kv_heads     = 1;     // 1 on TP=2, 2 on TP=1
    int           head_dim         = 128;
    int           max_slots        = 1;
    KvQuantFormat swa_fmt          = KvQuantFormat::kFP16;
    KvQuantFormat global_fmt       = KvQuantFormat::kINT8_G32;

    // Backing buffers:
    //   swa_k / swa_v: [max_slots][n_swa_layers][loc_kv_heads][swa_ring_cap][vec_bytes(swa_fmt)]
    //   global_k / global_v: [n_phys_pages][n_global_layers][loc_kv_heads][kKvPageToks][vec_bytes(global_fmt)]
    uint8_t* swa_k    = nullptr;
    uint8_t* swa_v    = nullptr;
    uint8_t* global_k = nullptr;
    uint8_t* global_v = nullptr;

    constexpr size_t swa_vec_bytes() const { return static_cast<size_t>(kv_bytes_per_tok_head(swa_fmt, head_dim) / 2ULL); }
    constexpr size_t glob_vec_bytes() const { return static_cast<size_t>(kv_bytes_per_tok_head(global_fmt, head_dim) / 2ULL); }

    GX_GL15_METHOD uint8_t* swa_ptr(uint8_t* base, int slot_id, int swa_layer, int kvh, int ring_idx) const {
        const size_t vb = swa_vec_bytes();
        const size_t idx = (((static_cast<size_t>(slot_id) * static_cast<size_t>(n_swa_layers) + static_cast<size_t>(swa_layer))
                            * static_cast<size_t>(loc_kv_heads) + static_cast<size_t>(kvh))
                            * static_cast<size_t>(swa_ring_cap) + static_cast<size_t>(ring_idx));
        return base + idx * vb;
    }

    GX_GL15_METHOD uint8_t* global_ptr(uint8_t* base, int phys_page, int glob_layer, int kvh, int tok_in_page) const {
        const size_t vb = glob_vec_bytes();
        const size_t idx = (((static_cast<size_t>(phys_page) * static_cast<size_t>(n_global_layers) + static_cast<size_t>(glob_layer))
                            * static_cast<size_t>(loc_kv_heads) + static_cast<size_t>(kvh))
                            * static_cast<size_t>(kKvPageToks) + static_cast<size_t>(tok_in_page));
        return base + idx * vb;
    }
};

// ============================================================================
// 5. Muse-Glimmer-1.5 QK-Norm (3.87 / 1.0) & Dual-Mode RoPE
//    - Target SWA layers (L%4 != 3): NORM consecutive-pair RoPE (2i, 2i+1), theta=500,000
//    - Target Global layers (L%4 == 3): NoPE (zero RoPE!)
//    - DFlash-2 Drafter (all 5L): NEOX split-half rotate_half RoPE (i, i+64), theta=500,000!
// ============================================================================
GX_GL15_HD void qk_rmsnorm_head128(float v[128], float scale, float eps = 1e-5f) {
    float ss = 0.0f;
    GX_GL15_UNROLL
    for (int i = 0; i < 128; ++i) ss = gl15_fmaf(v[i], v[i], ss);
    const float inv = scale * gl15_rsqrtf(ss * (1.0f / 128.0f) + eps);
    GX_GL15_UNROLL
    for (int i = 0; i < 128; ++i) v[i] *= inv;
}

// Target Muse-Glimmer-1.5 SWA layers: LLAMA_ROPE_TYPE_NORM rotates consecutive pairs (2i, 2i+1).
inline void apply_norm_rope128_ref(float v[128], int abs_pos, float rope_theta = 500000.0f) {
    const double p = static_cast<double>(abs_pos);
    for (int i = 0; i < 64; ++i) {
        const double inv_freq = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 128.0);
        const double ang = p * inv_freq;
        const float c = static_cast<float>(std::cos(ang));
        const float s = static_cast<float>(std::sin(ang));
        const float x0 = v[2 * i + 0];
        const float x1 = v[2 * i + 1];
        v[2 * i + 0] = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

// DFlash-2 Drafter (`MuseGlimmerAssistantModel`): LLAMA_ROPE_TYPE_NEOX rotates split halves (i, i+64).
// Required because `convert_hf_to_gguf` does NOT unpermute Q/K on DFlash-2!
inline void apply_neox_rope128_ref(float v[128], int abs_pos, float rope_theta = 500000.0f) {
    const double p = static_cast<double>(abs_pos);
    for (int i = 0; i < 64; ++i) {
        const double inv_freq = std::pow(static_cast<double>(rope_theta), -static_cast<double>(2 * i) / 128.0);
        const double ang = p * inv_freq;
        const float c = static_cast<float>(std::cos(ang));
        const float s = static_cast<float>(std::sin(ang));
        const float x0 = v[i];
        const float x1 = v[i + 64];
        v[i]      = x0 * c - x1 * s;
        v[i + 64] = x0 * s + x1 * c;
    }
}

// ============================================================================
// 6. Exact Host FP32 Reference Functions (Append, SWA Ring Attn, Global NoPE Attn)
// ============================================================================
inline void glimmer15_kv_append_swa_ref(
    const Glimmer15KvArenaDesc& A,
    int slot_id, int swa_layer, int start_pos, int T,
    const float* k_in,   // [T][loc_kv_heads][128] (already QK-normed + NORM RoPE'd)
    const float* v_in)   // [T][loc_kv_heads][128]
{
    for (int t = 0; t < T; ++t) {
        const int ridx = swa_ring_index(start_pos + t, A.swa_ring_cap, A.swa_ring_is_pow2);
        for (int h = 0; h < A.loc_kv_heads; ++h) {
            const float* ks = k_in + (static_cast<size_t>(t) * A.loc_kv_heads + h) * 128;
            const float* vs = v_in + (static_cast<size_t>(t) * A.loc_kv_heads + h) * 128;
            kv_pack_vec128(ks, A.swa_ptr(A.swa_k, slot_id, swa_layer, h, ridx), A.swa_fmt);
            kv_pack_vec128(vs, A.swa_ptr(A.swa_v, slot_id, swa_layer, h, ridx), A.swa_fmt);
        }
    }
}

inline void glimmer15_kv_append_global_ref(
    const Glimmer15KvArenaDesc& A,
    const SlotKvDesc& slot, int glob_layer, int start_pos, int T,
    const float* k_in,   // [T][loc_kv_heads][128] (QK-normed, NO RoPE!)
    const float* v_in)   // [T][loc_kv_heads][128]
{
    for (int t = 0; t < T; ++t) {
        const int pos = start_pos + t;
        const int lpage = pos / kKvPageToks;
        const int toff  = pos % kKvPageToks;
        const int ppage = slot.page_table[lpage];
        for (int h = 0; h < A.loc_kv_heads; ++h) {
            const float* ks = k_in + (static_cast<size_t>(t) * A.loc_kv_heads + h) * 128;
            const float* vs = v_in + (static_cast<size_t>(t) * A.loc_kv_heads + h) * 128;
            kv_pack_vec128(ks, A.global_ptr(A.global_k, ppage, glob_layer, h, toff), A.global_fmt);
            kv_pack_vec128(vs, A.global_ptr(A.global_v, ppage, glob_layer, h, toff), A.global_fmt);
        }
    }
}

inline void glimmer15_swa_attn_ref(
    const Glimmer15KvArenaDesc& A,
    int slot_id, int swa_layer, int loc_q_heads,
    int q_base_pos, int T,
    const float* q_in,   // [T][loc_q_heads][128] (post QK-norm * 3.87 + NORM RoPE)
    float*       out)    // [T][loc_q_heads][128]
{
    const float kq_scale = 1.0f / std::sqrt(128.0f);
    const int gqa = loc_q_heads / A.loc_kv_heads;
    float kbuf[128], vbuf[128];

    for (int t = 0; t < T; ++t) {
        const int qp = q_base_pos + t;
        int lo = 0, hi = 0;
        swa_causal_bounds(qp, A.swa_window, lo, hi);
        const int span = hi - lo + 1;

        for (int qh = 0; qh < loc_q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* q = q_in + (static_cast<size_t>(t) * loc_q_heads + qh) * 128;
            float* o = out + (static_cast<size_t>(t) * loc_q_heads + qh) * 128;
            std::vector<float> scores(static_cast<size_t>(span));
            float mx = -1e30f;
            for (int p = lo; p <= hi; ++p) {
                const int ridx = swa_ring_index(p, A.swa_ring_cap, A.swa_ring_is_pow2);
                kv_unpack_vec128(A.swa_ptr(A.swa_k, slot_id, swa_layer, kvh, ridx), kbuf, A.swa_fmt);
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d) dot = std::fma(q[d], kbuf[d], dot);
                const float sc = dot * kq_scale;
                scores[static_cast<size_t>(p - lo)] = sc;
                if (sc > mx) mx = sc;
            }
            float denom = 0.0f;
            for (int i = 0; i < span; ++i) {
                scores[static_cast<size_t>(i)] = std::exp(scores[static_cast<size_t>(i)] - mx);
                denom += scores[static_cast<size_t>(i)];
            }
            const float inv_d = 1.0f / denom;
            std::memset(o, 0, 128 * sizeof(float));
            for (int p = lo; p <= hi; ++p) {
                const int ridx = swa_ring_index(p, A.swa_ring_cap, A.swa_ring_is_pow2);
                kv_unpack_vec128(A.swa_ptr(A.swa_v, slot_id, swa_layer, kvh, ridx), vbuf, A.swa_fmt);
                const float w = scores[static_cast<size_t>(p - lo)] * inv_d;
                for (int d = 0; d < 128; ++d) o[d] = std::fma(w, vbuf[d], o[d]);
            }
        }
    }
}

inline void glimmer15_global_nope_attn_ref(
    const Glimmer15KvArenaDesc& A,
    const SlotKvDesc& slot, int glob_layer, int loc_q_heads,
    int q_base_pos, int T,
    const float* q_in,   // [T][loc_q_heads][128] (post QK-norm * 3.87, NO RoPE!)
    float*       out)    // [T][loc_q_heads][128]
{
    const float kq_scale = 1.0f / std::sqrt(128.0f);
    const int gqa = loc_q_heads / A.loc_kv_heads;
    float kbuf[128], vbuf[128];

    for (int t = 0; t < T; ++t) {
        const int qp = q_base_pos + t;
        const int span = qp + 1;
        for (int qh = 0; qh < loc_q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* q = q_in + (static_cast<size_t>(t) * loc_q_heads + qh) * 128;
            float* o = out + (static_cast<size_t>(t) * loc_q_heads + qh) * 128;
            std::vector<float> scores(static_cast<size_t>(span));
            float mx = -1e30f;
            for (int p = 0; p <= qp; ++p) {
                const int ppage = slot.page_table[p / kKvPageToks];
                kv_unpack_vec128(A.global_ptr(A.global_k, ppage, glob_layer, kvh, p % kKvPageToks), kbuf, A.global_fmt);
                float dot = 0.0f;
                for (int d = 0; d < 128; ++d) dot = std::fma(q[d], kbuf[d], dot);
                const float sc = dot * kq_scale;
                scores[static_cast<size_t>(p)] = sc;
                if (sc > mx) mx = sc;
            }
            float denom = 0.0f;
            for (int i = 0; i < span; ++i) {
                scores[static_cast<size_t>(i)] = std::exp(scores[static_cast<size_t>(i)] - mx);
                denom += scores[static_cast<size_t>(i)];
            }
            const float inv_d = 1.0f / denom;
            std::memset(o, 0, 128 * sizeof(float));
            for (int p = 0; p <= qp; ++p) {
                const int ppage = slot.page_table[p / kKvPageToks];
                kv_unpack_vec128(A.global_ptr(A.global_v, ppage, glob_layer, kvh, p % kKvPageToks), vbuf, A.global_fmt);
                const float w = scores[static_cast<size_t>(p)] * inv_d;
                for (int d = 0; d < 128; ++d) o[d] = std::fma(w, vbuf[d], o[d]);
            }
        }
    }
}

// Exact host C++20 mirror of Wave32 Split-KV SWA (`k_glimmer15_swa_split_attn_w32` +
// `k_glimmer15_swa_split_dyntree_w32` + `k_glimmer15_global_split_reduce`).
// Models exact 4-dims/lane (`lane + {0, 32, 64, 96}`), Wave32 xor(16,8,4,2,1) dot reduction,
// per-split online softmax, and separate sm_max/sm_sum split reduction.
// When `tree_depth != nullptr && tree_anc_slot != nullptr` (DynTree mode), maps logical
// positions `p >= q_base_pos` to `q_base_pos + tree_anc_slot[u * 16 + (p - q_base_pos)]`.
inline void glimmer15_swa_split_attn_w32_host(
    const Glimmer15KvArenaDesc& A,
    int slot_id, int swa_layer, int loc_q_heads,
    int q_base_pos, int T, int n_splits,
    const float* q_in,       // [T][loc_q_heads][128]
    float*       out,        // [T][loc_q_heads][128]
    const int16_t* tree_depth = nullptr,     // [T] or nullptr for linear
    const int8_t*  tree_anc_slot = nullptr,  // [T][16] or nullptr for linear
    int            tree_B = 0)
{
    constexpr float kKqScale = 0.08838834764831844f;
    const int gqa = loc_q_heads / A.loc_kv_heads;
    const bool is_tree = (tree_depth != nullptr && tree_anc_slot != nullptr);
    float kbuf[128], vbuf[128];

    auto warp_red32_host = [](const float lane_v[32]) -> float {
        float v[32];
        for (int l = 0; l < 32; ++l) v[l] = lane_v[l];
        for (int off = 16; off >= 1; off >>= 1) {
            float nxt[32];
            for (int l = 0; l < 32; ++l) nxt[l] = v[l] + v[l ^ off];
            for (int l = 0; l < 32; ++l) v[l] = nxt[l];
        }
        return v[0];
    };

    std::vector<float> part_o(static_cast<size_t>(n_splits) * 128u);
    std::vector<float> part_m(static_cast<size_t>(n_splits));
    std::vector<float> part_l(static_cast<size_t>(n_splits));

    for (int t = 0; t < T; ++t) {
        if (is_tree && tree_B > 0 && t >= tree_B) {
            std::memset(out + static_cast<size_t>(t) * loc_q_heads * 128u, 0,
                        static_cast<size_t>(loc_q_heads) * 128u * sizeof(float));
            continue;
        }
        const int qp = is_tree ? (q_base_pos + static_cast<int>(tree_depth[t])) : (q_base_pos + t);
        for (int qh = 0; qh < loc_q_heads; ++qh) {
            const int kvh = qh / gqa;
            const float* q = q_in + (static_cast<size_t>(t) * loc_q_heads + qh) * 128u;

            for (int sp = 0; sp < n_splits; ++sp) {
                int p_beg = 0, p_end = 0;
                glimmer15_swa_split_range(qp, A.swa_window, n_splits, sp, p_beg, p_end);
                float* po = part_o.data() + static_cast<size_t>(sp) * 128u;
                if (p_beg >= p_end) {
                    std::memset(po, 0, 128u * sizeof(float));
                    part_m[static_cast<size_t>(sp)] = -1e30f;
                    part_l[static_cast<size_t>(sp)] = 0.0f;
                    continue;
                }
                float m_run = -1e30f;
                float l_run = 0.0f;
                float o_acc[128]{};
                for (int p = p_beg; p < p_end; ++p) {
                    int phys_p = p;
                    if (is_tree && p >= q_base_pos) {
                        const int d_off = p - q_base_pos;
                        const int anc_u = (d_off >= 0 && d_off < 16)
                            ? static_cast<int>(tree_anc_slot[t * 16 + d_off]) : -1;
                        if (anc_u < 0) continue;
                        phys_p = q_base_pos + anc_u;
                    }
                    const int ridx = swa_ring_index(phys_p, A.swa_ring_cap, A.swa_ring_is_pow2);
                    kv_unpack_vec128(A.swa_ptr(A.swa_k, slot_id, swa_layer, kvh, ridx), kbuf, A.swa_fmt);
                    kv_unpack_vec128(A.swa_ptr(A.swa_v, slot_id, swa_layer, kvh, ridx), vbuf, A.swa_fmt);

                    float lane_dot[32];
                    for (int lane = 0; lane < 32; ++lane) {
                        float d = q[lane +  0] * kbuf[lane +  0];
                        d = std::fma(q[lane + 32], kbuf[lane + 32], d);
                        d = std::fma(q[lane + 64], kbuf[lane + 64], d);
                        d = std::fma(q[lane + 96], kbuf[lane + 96], d);
                        lane_dot[lane] = d;
                    }
                    const float score = warp_red32_host(lane_dot) * kKqScale;
                    const float m_new = (score > m_run) ? score : m_run;
                    const float alpha = (m_run > -1e29f) ? std::exp(m_run - m_new) : 0.0f;
                    const float beta  = std::exp(score - m_new);
                    for (int d = 0; d < 128; ++d) {
                        o_acc[d] = std::fma(beta, vbuf[d], o_acc[d] * alpha);
                    }
                    l_run = std::fma(l_run, alpha, beta);
                    m_run = m_new;
                }
                std::memcpy(po, o_acc, 128u * sizeof(float));
                part_m[static_cast<size_t>(sp)] = m_run;
                part_l[static_cast<size_t>(sp)] = l_run;
            }

            // Exact mirror of k_glimmer15_global_split_reduce (seeded tmax = part_m[0])
            float tmax = part_m[0];
            for (int sp = 1; sp < n_splits; ++sp) {
                if (part_m[static_cast<size_t>(sp)] > tmax) tmax = part_m[static_cast<size_t>(sp)];
            }
            float* o_dst = out + (static_cast<size_t>(t) * loc_q_heads + qh) * 128u;
            for (int d = 0; d < 128; ++d) {
                float l_tot = 0.0f;
                float o_tot = 0.0f;
                for (int sp = 0; sp < n_splits; ++sp) {
                    const float l_s = part_l[static_cast<size_t>(sp)];
                    if (l_s > 0.0f) {
                        const float w = std::exp(part_m[static_cast<size_t>(sp)] - tmax);
                        l_tot = std::fma(l_s, w, l_tot);
                        o_tot = std::fma(part_o[static_cast<size_t>(sp) * 128u + static_cast<size_t>(d)], w, o_tot);
                    }
                }
                o_dst[d] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
            }
        }
    }
}

// Host mirror of DC-Box page rebuild from packed Global NoPE KV (for linear, rollback, rewind, & DynTree commit).
inline void glimmer15_dcbox_rebuild_from_kv_host(
    const Glimmer15KvArenaDesc& A,
    const SlotKvDesc& slot,
    const Glimmer15DcBoxHookDesc& dc,
    int glob_layer, int base_pos, int n_toks, int lookback_toks = 0)
{
    if (!dc.enabled || !dc.boxes || n_toks <= 0) return;
    int pg_lo = 0, pg_hi = -1;
    glimmer15_dcbox_page_range(base_pos, n_toks, lookback_toks, dc.max_pages, pg_lo, pg_hi);
    const int end_pos = base_pos + n_toks;
    float k_rows[kKvPageToks * 128];
    for (int lp = pg_lo; lp <= pg_hi; ++lp) {
        const int ppage  = slot.page_table[lp];
        const int pg_end = (lp + 1) * kKvPageToks;
        const int nt     = (end_pos < pg_end) ? (end_pos - lp * kKvPageToks) : kKvPageToks;
        for (int kvh = 0; kvh < dc.loc_kv_heads; ++kvh) {
            for (int i = 0; i < nt && i < kKvPageToks; ++i) {
                kv_unpack_vec128(A.global_ptr(A.global_k, ppage, glob_layer, kvh, i),
                                 k_rows + static_cast<size_t>(i) * 128u, A.global_fmt);
            }
            glimmer15_dcbox_quantize_page_host(k_rows, nt, *dc.box_ptr(glob_layer, ppage, kvh));
        }
    }
}

// ============================================================================
// 7. gfx1100 Wave32 HIP Kernels
//    0 Spills, 0 Priv, 0 Grid Barriers, Separate sm_max/sm_sum (§3.17), Real GX_KACQ()
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

// Single-lane (tid in 0..127) Global NoPE KV unpacker shared by split-KV, DynTree, & DC-Box kernels.
// Zero runtime-indexed local register arrays (GUARDRAILS §1.13 -> 0 spills, 0 priv!).
template <KvQuantFormat GLOB_FMT>
__device__ __forceinline__ float gl15_kv_unpack_lane128(const uint8_t* p, int tid) {
    if constexpr (GLOB_FMT == KvQuantFormat::kFP16) {
        return fp16_bits_to_f32(ld_u16_unaligned(p + tid * 2));
    } else if constexpr (GLOB_FMT == KvQuantFormat::kINT8_G32) {
        const int g = tid >> 5;
        const int l = tid & 31;
        return fp16_bits_to_f32(ld_u16_unaligned(p + g * 34)) *
               static_cast<float>(static_cast<int8_t>(p[g * 34 + 2 + l]));
    } else if constexpr (GLOB_FMT == KvQuantFormat::kQ4_1_G32) {
        const int g = tid >> 5;
        const int l = tid & 31;
        const uint8_t b = p[g * 20 + 4 + (l & 15)];
        return gl15_fmaf(fp16_bits_to_f32(ld_u16_unaligned(p + g * 20)),
                         static_cast<float>((l >= 16) ? (b >> 4) : (b & 0x0Fu)),
                         fp16_bits_to_f32(ld_u16_unaligned(p + g * 20 + 2)));
    } else {
        const int g = tid >> 4;
        const int l = tid & 15;
        const uint8_t b = p[g * 9 + 1 + (l >> 1)];
        return fp8_e4m3_pos_to_f32(p[g * 9]) *
               gl15_fp4_e2m1_to_f32((l & 1) ? (b >> 4) : (b & 0x0Fu));
    }
}

__device__ __forceinline__ int gl15_syncthreads_or(int pred) {
#if defined(__HIPCC__)
    return __syncthreads_or(pred);
#else
    __syncthreads();
    return pred;
#endif
}

// Wave32 cooperative KV vector unpacker into 128-float LDS row `dst128[0..127]`:
//   - kFP16     : 2x 128B-coalesced aligned 32-bit global loads per Wave32 -> 256 B/tok (0 unaligned UB)
//   - kINT8_G32 : 4 uniform SGPR FP16 scales + 4x 32B-coalesced int8 loads -> 136 B/tok
//   - kQ4_1_G32 : 4 uniform (d, m) + 4x 16B-coalesced nibble loads -> 80 B/tok
//   - kNVFP4_G16: 8 FP8 UE4M3 scales + 4-slice E2M1 unpack (0 arrays, 0 spills!) -> 72 B/tok
// Exact bit-identical output to `gl15_kv_unpack_lane128<FMT>` and host `kv_unpack_vec128`.
template <KvQuantFormat FMT>
__device__ __forceinline__ void gl15_kv_unpack_to_lds128(
    const uint8_t* __restrict__ p, int lane, float* __restrict__ dst128)
{
    if constexpr (FMT == KvQuantFormat::kFP16) {
        const uint32_t* p4 = reinterpret_cast<const uint32_t*>(p);
        const uint32_t u0 = p4[lane];
        const uint32_t u1 = p4[lane + 32];
        dst128[2 * lane +  0] = fp16_bits_to_f32(static_cast<uint16_t>(u0 & 0xFFFFu));
        dst128[2 * lane +  1] = fp16_bits_to_f32(static_cast<uint16_t>(u0 >> 16));
        dst128[2 * lane + 64] = fp16_bits_to_f32(static_cast<uint16_t>(u1 & 0xFFFFu));
        dst128[2 * lane + 65] = fp16_bits_to_f32(static_cast<uint16_t>(u1 >> 16));
    } else if constexpr (FMT == KvQuantFormat::kINT8_G32) {
        const float d0 = fp16_bits_to_f32(ld_u16_unaligned(p +   0));
        const float d1 = fp16_bits_to_f32(ld_u16_unaligned(p +  34));
        const float d2 = fp16_bits_to_f32(ld_u16_unaligned(p +  68));
        const float d3 = fp16_bits_to_f32(ld_u16_unaligned(p + 102));
        dst128[lane +  0] = d0 * static_cast<float>(static_cast<int8_t>(p[  2 + lane]));
        dst128[lane + 32] = d1 * static_cast<float>(static_cast<int8_t>(p[ 36 + lane]));
        dst128[lane + 64] = d2 * static_cast<float>(static_cast<int8_t>(p[ 70 + lane]));
        dst128[lane + 96] = d3 * static_cast<float>(static_cast<int8_t>(p[104 + lane]));
    } else if constexpr (FMT == KvQuantFormat::kQ4_1_G32) {
        const int l16 = lane & 15;
        const bool hi = (lane >= 16);
        GX_GL15_UNROLL
        for (int g = 0; g < 4; ++g) {
            const float d = fp16_bits_to_f32(ld_u16_unaligned(p + g * 20));
            const float m = fp16_bits_to_f32(ld_u16_unaligned(p + g * 20 + 2));
            const uint8_t b = p[g * 20 + 4 + l16];
            dst128[g * 32 + lane] = gl15_fmaf(d, static_cast<float>(hi ? (b >> 4) : (b & 0x0Fu)), m);
        }
    } else {
        const int sub = lane >> 4;
        const int l16 = lane & 15;
        GX_GL15_UNROLL
        for (int s = 0; s < 4; ++s) {
            const int g = s * 2 + sub;
            const uint8_t b = p[g * 9 + 1 + (l16 >> 1)];
            dst128[s * 32 + lane] = fp8_e4m3_pos_to_f32(p[g * 9]) *
                                    gl15_fp4_e2m1_to_f32((l16 & 1) ? (b >> 4) : (b & 0x0Fu));
        }
    }
}

// Wave32 dual-Q-head exact DC-Box upper-bound dot product `U(q0, box)` and `U(q1, box)`.
// Zero __syncthreads(), zero LDS, reads 272 B `Glimmer15DcBoxPage` once for both Q-heads owned by the wave!
__device__ __forceinline__ void gl15_dev_dcbox_score_upper_w32_pair(
    bool has_q0, float q0_0, float q0_1, float q0_2, float q0_3,
    bool has_q1, float q1_0, float q1_1, float q1_2, float q1_3,
    const Glimmer15DcBoxPage* __restrict__ box, int lane,
    float& out_ub0, float& out_ub1)
{
    const float half_s0 = 0.5f * fp16_bits_to_f32(box->sc[0]);
    const float half_s1 = 0.5f * fp16_bits_to_f32(box->sc[1]);

    float ml0 = 0.0f, hl0 = 0.0f, abl0 = 0.0f;
    float ml1 = 0.0f, hl1 = 0.0f, abl1 = 0.0f;
    auto step_d = [&](int d, float half_s, float q0, float q1) {
        const int qlo   = static_cast<int>(box->qmin[d]);
        const int qhi   = static_cast<int>(box->qmax[d]);
        const float mid = half_s * static_cast<float>(qhi + qlo);
        const float hlf = half_s * static_cast<float>(qhi - qlo);
        const float abm = fabsf(mid) + hlf;
        if (has_q0) {
            const float aq0 = fabsf(q0);
            ml0  = gl15_fmaf(q0,  mid, ml0);
            hl0  = gl15_fmaf(aq0, hlf, hl0);
            abl0 = gl15_fmaf(aq0, abm, abl0);
        }
        if (has_q1) {
            const float aq1 = fabsf(q1);
            ml1  = gl15_fmaf(q1,  mid, ml1);
            hl1  = gl15_fmaf(aq1, hlf, hl1);
            abl1 = gl15_fmaf(aq1, abm, abl1);
        }
    };
    step_d(lane +  0, half_s0, q0_0, q1_0);
    step_d(lane + 32, half_s0, q0_1, q1_1);
    step_d(lane + 64, half_s1, q0_2, q1_2);
    step_d(lane + 96, half_s1, q0_3, q1_3);

    if (has_q0) {
        const float m_tot  = gl15_warp_red32(ml0);
        const float h_tot  = gl15_warp_red32(hl0);
        const float ab_tot = gl15_warp_red32(abl0);
        const float guard  = (ab_tot > 0.0f)
            ? fmaxf(Glimmer15DcBoxHookDesc::kUbEpsGuard * ab_tot, Glimmer15DcBoxHookDesc::kUbSubFloor)
            : 0.0f;
        out_ub0 = (m_tot + h_tot) + guard;
    } else {
        out_ub0 = -1e30f;
    }
    if (has_q1) {
        const float m_tot  = gl15_warp_red32(ml1);
        const float h_tot  = gl15_warp_red32(hl1);
        const float ab_tot = gl15_warp_red32(abl1);
        const float guard  = (ab_tot > 0.0f)
            ? fmaxf(Glimmer15DcBoxHookDesc::kUbEpsGuard * ab_tot, Glimmer15DcBoxHookDesc::kUbSubFloor)
            : 0.0f;
        out_ub1 = (m_tot + h_tot) + guard;
    } else {
        out_ub1 = -1e30f;
    }
}

// 128-thread exact DC-Box upper-bound dot product `U(q, box)` (0 spills, 48 B LDS).
// Returns identical scalar value across all 128 threads in the workgroup.
__device__ __forceinline__ float gl15_dev_dcbox_score_upper(
    float qv, const Glimmer15DcBoxPage* box, int tid, int wid, int lane, float sm_dc[12])
{
    const int grp = tid >> 6;  // 0 or 1 (64-dim scale group)
    const float half_s = 0.5f * fp16_bits_to_f32(box->sc[grp]);
    const int qlo = static_cast<int>(box->qmin[tid]);
    const int qhi = static_cast<int>(box->qmax[tid]);
    const float mid_d  = half_s * static_cast<float>(qhi + qlo);
    const float half_d = half_s * static_cast<float>(qhi - qlo);
    const float aq = fabsf(qv);

    const float wm  = gl15_warp_red32(qv * mid_d);
    const float wh  = gl15_warp_red32(aq * half_d);
    const float wab = gl15_warp_red32(aq * (fabsf(mid_d) + half_d));
    if (lane == 0) {
        sm_dc[wid + 0] = wm;
        sm_dc[wid + 4] = wh;
        sm_dc[wid + 8] = wab;
    }
    __syncthreads();
    const float m_tot  = (sm_dc[0] + sm_dc[1]) + (sm_dc[2] + sm_dc[3]);
    const float h_tot  = (sm_dc[4] + sm_dc[5]) + (sm_dc[6] + sm_dc[7]);
    const float ab_tot = (sm_dc[8] + sm_dc[9]) + (sm_dc[10] + sm_dc[11]);
    __syncthreads();
    const float guard = (ab_tot > 0.0f)
        ? fmaxf(Glimmer15DcBoxHookDesc::kUbEpsGuard * ab_tot, Glimmer15DcBoxHookDesc::kUbSubFloor)
        : 0.0f;
    return (m_tot + h_tot) + guard;
}

// Fused Parameterless QK-Norm (3.87 / 1.0, eps=1e-5) + Conditional RoPE:
//   - `<true,  false>`: Target SWA layers (NORM consecutive pairs (2*tid, 2*tid+1), theta=500,000)
//   - `<false, false>`: Target Global layers (L%4 == 3, NoPE!)
//   - `<true,  true>` : DFlash-2 Drafter (NEOX split halves (tid, tid+64), theta=500,000)
// Grid: dim3(loc_q_heads + loc_kv_heads, T), Block: 64 threads (2 Wave32 waves, 8 B LDS, 0 spills!).
template <bool USE_ROPE, bool IS_NEOX = false>
__global__ void __launch_bounds__(64, 8)
k_glimmer15_qknorm_rope(
    float* __restrict__ q_buf,       // [T][loc_q_heads][128]
    float* __restrict__ k_buf,       // [T][loc_kv_heads][128]
    int loc_q_heads,
    int loc_kv_heads,
    int base_pos,
    int T,
    float qk_scale_factor,
    float rms_eps,
    float rope_theta,
    const int* __restrict__ d_pos = nullptr)
{
    GX_KACQ();
    const int h_idx = static_cast<int>(blockIdx.x);
    const int t     = static_cast<int>(blockIdx.y);
    const int tid   = static_cast<int>(threadIdx.x); // 0..63
    if (t >= T || h_idx >= (loc_q_heads + loc_kv_heads)) return;
    if (d_pos) base_pos = d_pos[0];

    const bool is_q = (h_idx < loc_q_heads);
    float* vec = is_q
        ? (q_buf + (static_cast<size_t>(t) * loc_q_heads + h_idx) * 128)
        : (k_buf + (static_cast<size_t>(t) * loc_kv_heads + (h_idx - loc_q_heads)) * 128);

    const int i0 = IS_NEOX ? tid        : (2 * tid + 0);
    const int i1 = IS_NEOX ? (tid + 64) : (2 * tid + 1);

    float x0 = vec[i0];
    float x1 = vec[i1];
    float ss = gl15_fmaf(x0, x0, x1 * x1);
    // 64-thread reduction via 2 waves + 2-float shared scratch (0 WAR race)
    __shared__ float sm_w[2];
    ss = gl15_warp_red32(ss);
    if ((tid & 31) == 0) sm_w[tid >> 5] = ss;
    __syncthreads();
    const float tot = sm_w[0] + sm_w[1];
    const float sc  = is_q ? qk_scale_factor : 1.0f;
    const float inv = sc * gl15_rsqrtf(tot * (1.0f / 128.0f) + rms_eps);
    x0 *= inv;
    x1 *= inv;

    if constexpr (USE_ROPE) {
        const float p = static_cast<float>(base_pos + t);
#if defined(__HIP_DEVICE_COMPILE__)
        const float inv_freq = exp2f((-static_cast<float>(2 * tid) * (1.0f / 128.0f)) * log2f(rope_theta));
        const float ang = p * inv_freq;
        float s, c;
        sincosf(ang, &s, &c);
#else
        const float inv_freq = std::pow(rope_theta, -static_cast<float>(2 * tid) / 128.0f);
        const float ang = p * inv_freq;
        const float c = std::cos(ang);
        const float s = std::sin(ang);
#endif
        const float r0 = gl15_fmaf(x0, c, -x1 * s);
        const float r1 = gl15_fmaf(x0, s,  x1 * c);
        x0 = r0; x1 = r1;
    }
    vec[i0] = x0;
    vec[i1] = x1;
}

// Single-Pass Ring-Buffered SWA-2048 Decode Attention (legacy reference kept for parity/A-B).
// Production SWA runs Wave32 Split-KV `k_glimmer15_swa_split_attn_w32` (0 inner barriers, 0 LDS!).
template <KvQuantFormat SWA_FMT = KvQuantFormat::kFP16>
__device__ __forceinline__ void gl15_swa_unpack_4x32(
    const uint8_t* __restrict__ p, int lane,
    float& x0, float& x1, float& x2, float& x3)
{
    if constexpr (SWA_FMT == KvQuantFormat::kFP16) {
        const uint16_t* h = reinterpret_cast<const uint16_t*>(p);
        x0 = fp16_bits_to_f32(h[lane +  0]);
        x1 = fp16_bits_to_f32(h[lane + 32]);
        x2 = fp16_bits_to_f32(h[lane + 64]);
        x3 = fp16_bits_to_f32(h[lane + 96]);
    } else {
        // Group-32 INT8: 4 groups x 34 B -> 1 SGPR scale load + 1 coalesced 32-B int8 load per group!
        const float d0 = fp16_bits_to_f32(ld_u16_unaligned(p +   0));
        const float d1 = fp16_bits_to_f32(ld_u16_unaligned(p +  34));
        const float d2 = fp16_bits_to_f32(ld_u16_unaligned(p +  68));
        const float d3 = fp16_bits_to_f32(ld_u16_unaligned(p + 102));
        x0 = d0 * static_cast<float>(static_cast<int8_t>(p[  2 + lane]));
        x1 = d1 * static_cast<float>(static_cast<int8_t>(p[ 36 + lane]));
        x2 = d2 * static_cast<float>(static_cast<int8_t>(p[ 70 + lane]));
        x3 = d3 * static_cast<float>(static_cast<int8_t>(p[104 + lane]));
    }
}

// Single-token Wave32 online-softmax update from register-loaded K/V (4 dims/lane: lane + {0,32,64,96}).
// Single-source FMA + gl15_warp_red32 tree shared by ALL FOUR attention kernels (SWA linear, SWA DynTree,
// Global NoPE linear, Global NoPE DynTree) -> 100% 0-ULP bit-exact T=1 == T>=2 == DynTree!
__device__ __forceinline__ void gl15_w32_step_kv(
    float k0, float k1, float k2, float k3,
    float v0, float v1, float v2, float v3,
    float q0, float q1, float q2, float q3,
    float& m_run, float& l_run,
    float& o0, float& o1, float& o2, float& o3)
{
    constexpr float kKqScale = 0.08838834764831844f; // 1 / sqrt(128)
    float dot = q0 * k0;
    dot = gl15_fmaf(q1, k1, dot);
    dot = gl15_fmaf(q2, k2, dot);
    dot = gl15_fmaf(q3, k3, dot);
    const float score = gl15_warp_red32(dot) * kKqScale;

    const float m_new = (score > m_run) ? score : m_run;
    const float alpha = (m_run > -1e29f) ? gl15_expf(m_run - m_new) : 0.0f;
    const float beta  = gl15_expf(score - m_new);

    o0 = gl15_fmaf(beta, v0, o0 * alpha);
    o1 = gl15_fmaf(beta, v1, o1 * alpha);
    o2 = gl15_fmaf(beta, v2, o2 * alpha);
    o3 = gl15_fmaf(beta, v3, o3 * alpha);
    l_run = gl15_fmaf(l_run, alpha, beta);
    m_run = m_new;
}

// Single-token Wave32 SWA online-softmax update (source-compatible wrapper around gl15_w32_step_kv).
template <KvQuantFormat SWA_FMT>
__device__ __forceinline__ void gl15_swa_w32_step(
    const uint8_t* __restrict__ kp,
    const uint8_t* __restrict__ vp,
    int lane,
    float q0, float q1, float q2, float q3,
    float& m_run, float& l_run,
    float& o0, float& o1, float& o2, float& o3)
{
    float k0, k1, k2, k3, v0, v1, v2, v3;
    gl15_swa_unpack_4x32<SWA_FMT>(kp, lane, k0, k1, k2, k3);
    gl15_swa_unpack_4x32<SWA_FMT>(vp, lane, v0, v1, v2, v3);
    gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3, q0, q1, q2, q3, m_run, l_run, o0, o1, o2, o3);
}

// GQA-16 Cooperative KV-Sharing Wave32 Split-KV SWA-2048 Attention (39L, T=1..128):
//   - Grid: dim3(n_splits, A.loc_kv_heads, T) -> S=32: 64 WGs (512 waves) on TP=1, 32 WGs (256 waves) on TP=2!
//   - Block: 256 threads (8 Wave32 warps x 2 Q-heads/warp = all 16 Q-heads of 1 KV head per CTA!)
//   - Stages TILE_P = 8 KV tokens into 8,192 B bank-conflict-free LDS (`sh_kv[2][8][128]`):
//       * 16x fewer global KV reads (1 unpack per token shared across all 16 Q-heads!)
//       * 1 __syncthreads() per 8 tokens, 0 spills, GX_KACQ(), 4 WGs/WGP occupancy!
//   - Exact `glimmer15_swa_split_range` + `gl15_w32_step_kv` + `k_glimmer15_global_split_reduce`
//     -> 100% 0-ULP bit-identical across T=1 == T>=2 == DynTree == glimmer15_swa_split_attn_w32_host!
template <KvQuantFormat SWA_FMT = KvQuantFormat::kFP16>
__global__ void __launch_bounds__(256, 4)
k_glimmer15_swa_split_attn_w32(
    Glimmer15KvArenaDesc A,
    int slot_id,
    int swa_layer,
    int loc_q_heads,
    int q_base_pos,
    int T,
    int n_splits,
    const float* __restrict__ q_in,      // [T][loc_q_heads][128]
    float*       __restrict__ part_o,    // [T][loc_q_heads][n_splits][128]
    float*       __restrict__ part_m,    // [T][loc_q_heads][n_splits]
    float*       __restrict__ part_l,    // [T][loc_q_heads][n_splits]
    const int*   __restrict__ d_pos = nullptr)
{
    GX_KACQ();
    const int sp   = static_cast<int>(blockIdx.x);
    const int kvh  = static_cast<int>(blockIdx.y);
    const int t    = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    if (sp >= n_splits || kvh >= A.loc_kv_heads || t >= T) return;
    if (d_pos) q_base_pos = d_pos[0];

    const int gqa     = loc_q_heads / A.loc_kv_heads;
    const int qh_base = kvh * gqa;
    const int qh_end  = qh_base + gqa;
    const int qh0     = qh_base + wid * 2;
    const int qh1     = qh0 + 1;
    const bool has_q0 = (qh0 < qh_end);
    const bool has_q1 = (qh1 < qh_end);

    const int qp = q_base_pos + t;
    int p_beg = 0, p_end = 0;
    glimmer15_swa_split_range(qp, A.swa_window, n_splits, sp, p_beg, p_end);

    const size_t pm0 = has_q0 ? ((static_cast<size_t>(t) * loc_q_heads + qh0) * n_splits + sp) : 0u;
    const size_t pm1 = has_q1 ? ((static_cast<size_t>(t) * loc_q_heads + qh1) * n_splits + sp) : 0u;
    if (p_beg >= p_end) {
        if (has_q0) {
            float* po0 = part_o + pm0 * 128u;
            po0[lane +  0] = 0.0f; po0[lane + 32] = 0.0f; po0[lane + 64] = 0.0f; po0[lane + 96] = 0.0f;
            if (lane == 0) { part_m[pm0] = -1e30f; part_l[pm0] = 0.0f; }
        }
        if (has_q1) {
            float* po1 = part_o + pm1 * 128u;
            po1[lane +  0] = 0.0f; po1[lane + 32] = 0.0f; po1[lane + 64] = 0.0f; po1[lane + 96] = 0.0f;
            if (lane == 0) { part_m[pm1] = -1e30f; part_l[pm1] = 0.0f; }
        }
        return;
    }

    float q0_0 = 0.0f, q0_1 = 0.0f, q0_2 = 0.0f, q0_3 = 0.0f;
    float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f, q1_3 = 0.0f;
    if (has_q0) {
        const float* qr = q_in + (static_cast<size_t>(t) * loc_q_heads + qh0) * 128u;
        q0_0 = qr[lane +  0]; q0_1 = qr[lane + 32]; q0_2 = qr[lane + 64]; q0_3 = qr[lane + 96];
    }
    if (has_q1) {
        const float* qr = q_in + (static_cast<size_t>(t) * loc_q_heads + qh1) * 128u;
        q1_0 = qr[lane +  0]; q1_1 = qr[lane + 32]; q1_2 = qr[lane + 64]; q1_3 = qr[lane + 96];
    }

    __shared__ float sh_kv[2][8][128];  // 8,192 B (0 bank conflicts on lane + {0,32,64,96}!)

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;

    for (int p0 = p_beg; p0 < p_end; p0 += 8) {
        const int nt = (p_end - p0 < 8) ? (p_end - p0) : 8;
        if (wid < nt) {
            const int ridx = swa_ring_index(p0 + wid, A.swa_ring_cap, A.swa_ring_is_pow2);
            gl15_kv_unpack_to_lds128<SWA_FMT>(
                A.swa_ptr(A.swa_k, slot_id, swa_layer, kvh, ridx), lane, &sh_kv[0][wid][0]);
            gl15_kv_unpack_to_lds128<SWA_FMT>(
                A.swa_ptr(A.swa_v, slot_id, swa_layer, kvh, ridx), lane, &sh_kv[1][wid][0]);
        }
        __syncthreads();

        if (has_q0 || has_q1) {
            for (int j = 0; j < nt; ++j) {
                const float k0 = sh_kv[0][j][lane +  0];
                const float k1 = sh_kv[0][j][lane + 32];
                const float k2 = sh_kv[0][j][lane + 64];
                const float k3 = sh_kv[0][j][lane + 96];
                const float v0 = sh_kv[1][j][lane +  0];
                const float v1 = sh_kv[1][j][lane + 32];
                const float v2 = sh_kv[1][j][lane + 64];
                const float v3 = sh_kv[1][j][lane + 96];
                if (has_q0) {
                    gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                     q0_0, q0_1, q0_2, q0_3, m0, l0, o0_0, o0_1, o0_2, o0_3);
                }
                if (has_q1) {
                    gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                     q1_0, q1_1, q1_2, q1_3, m1, l1, o1_0, o1_1, o1_2, o1_3);
                }
            }
        }
        if (p0 + 8 < p_end) __syncthreads();
    }

    if (has_q0) {
        float* po0 = part_o + pm0 * 128u;
        po0[lane +  0] = o0_0; po0[lane + 32] = o0_1; po0[lane + 64] = o0_2; po0[lane + 96] = o0_3;
        if (lane == 0) { part_m[pm0] = m0; part_l[pm0] = l0; }
    }
    if (has_q1) {
        float* po1 = part_o + pm1 * 128u;
        po1[lane +  0] = o1_0; po1[lane + 32] = o1_1; po1[lane + 64] = o1_2; po1[lane + 96] = o1_3;
        if (lane == 0) { part_m[pm1] = m1; part_l[pm1] = l1; }
    }
}

template <KvQuantFormat SWA_FMT = KvQuantFormat::kFP16>
__global__ void __launch_bounds__(128, 4)
k_glimmer15_swa_decode_attn(
    Glimmer15KvArenaDesc A,
    int slot_id,
    int swa_layer,
    int loc_q_heads,
    int q_base_pos,
    int T,
    const float* __restrict__ q_in,  // [T][loc_q_heads][128]
    float*       __restrict__ out,   // [T][loc_q_heads][128]
    const int*   __restrict__ d_pos = nullptr)
{
    GX_KACQ();
    const int qh  = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..127 -> head dim d
    if (qh >= loc_q_heads || t >= T) return;
    if (d_pos) q_base_pos = d_pos[0];

    const int gqa = loc_q_heads / A.loc_kv_heads;
    const int kvh = qh / gqa;
    const int qp  = q_base_pos + t;
    int lo = 0, hi = 0;
    swa_causal_bounds(qp, A.swa_window, lo, hi);

    constexpr float kKqScale = 0.08838834764831844f; // 1 / sqrt(128)
    const float qv = q_in[(static_cast<size_t>(t) * loc_q_heads + qh) * 128 + tid];

    __shared__ float sm_dot[4];
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    float m_run = -1e30f;
    float l_run = 0.0f;
    float o_acc = 0.0f;

    for (int p = lo; p <= hi; ++p) {
        const int ridx = swa_ring_index(p, A.swa_ring_cap, A.swa_ring_is_pow2);
        const uint8_t* kp = A.swa_ptr(A.swa_k, slot_id, swa_layer, kvh, ridx);
        const uint8_t* vp = A.swa_ptr(A.swa_v, slot_id, swa_layer, kvh, ridx);

        float kv = 0.0f, vv = 0.0f;
        if constexpr (SWA_FMT == KvQuantFormat::kFP16) {
            kv = fp16_bits_to_f32(ld_u16_unaligned(kp + tid * 2));
            vv = fp16_bits_to_f32(ld_u16_unaligned(vp + tid * 2));
        } else {
            // Group-32 INT8 fast lane decode (zero array indexing!)
            const int g = tid >> 5;
            const int l = tid & 31;
            kv = fp16_bits_to_f32(ld_u16_unaligned(kp + g * 34)) * static_cast<float>(static_cast<int8_t>(kp[g * 34 + 2 + l]));
            vv = fp16_bits_to_f32(ld_u16_unaligned(vp + g * 34)) * static_cast<float>(static_cast<int8_t>(vp[g * 34 + 2 + l]));
        }

        const float wdot = gl15_warp_red32(qv * kv);
        if (lane == 0) sm_dot[wid] = wdot;
        __syncthreads();
        const float score = ((sm_dot[0] + sm_dot[1]) + (sm_dot[2] + sm_dot[3])) * kKqScale;
        __syncthreads();

        const float m_new = (score > m_run) ? score : m_run;
        const float alpha = (m_run > -1e29f) ? gl15_expf(m_run - m_new) : 0.0f;
        const float beta  = gl15_expf(score - m_new);
        o_acc = gl15_fmaf(beta, vv, o_acc * alpha);
        l_run = gl15_fmaf(l_run, alpha, beta);
        m_run = m_new;
    }

    out[(static_cast<size_t>(t) * loc_q_heads + qh) * 128 + tid] = (l_run > 0.0f) ? (o_acc / l_run) : 0.0f;
}

// GQA-16 Cooperative KV-Sharing Wave32 Split-KV Global NoPE Attention (13L, T=1..128):
//   - Grid: dim3(n_splits, A.loc_kv_heads, T) -> S=32: 64 WGs (512 waves) on TP=1, 32 WGs (256 waves) on TP=2!
//   - Block: 256 threads (8 Wave32 warps x 2 Q-heads/warp = all 16 Q-heads of 1 KV head per CTA!)
//   - Stages 1 full kKvPageToks=8 page per outer iteration into 8,192 B bank-conflict-free LDS (`sh_kv[2][8][128]`):
//       * 16x fewer global KV reads + 8x fewer barriers (2 per 8-token page vs 2 per token!)
//       * Exact `gl15_w32_step_kv` shared with DynTree -> 100% 0-ULP T=1 == T>=2 == DynTree!
//   - Trap 6B DC-Box 0-ULP Per-Head Masking: evaluates `keep_qh = (ub_score_qh >= thresh_qh)` per Q-head,
//     skips loading the page ONLY if `gl15_syncthreads_or(keep0 || keep1) == 0`, and guards each Q-head's
//     online-softmax update on `if (keep_qh)` so per-head DC-Box outputs remain 0-ULP exact!
template <KvQuantFormat GLOB_FMT = KvQuantFormat::kINT8_G32>
__global__ void __launch_bounds__(256, 4)
k_glimmer15_global_nope_split_attn(
    Glimmer15KvArenaDesc A,
    SlotKvDesc slot,
    int glob_layer,
    int loc_q_heads,
    int q_base_pos,
    int T,
    int n_splits,
    const float* __restrict__ q_in,      // [T][loc_q_heads][128]
    float*       __restrict__ part_o,    // [T][loc_q_heads][n_splits][128]
    float*       __restrict__ part_m,    // [T][loc_q_heads][n_splits]
    float*       __restrict__ part_l,    // [T][loc_q_heads][n_splits]
    const int*   __restrict__ d_pos = nullptr,
    Glimmer15DcBoxHookDesc    dc = {},
    const float* __restrict__ d_ref_max = nullptr)
{
    GX_KACQ();
    const int sp   = static_cast<int>(blockIdx.x);
    const int kvh  = static_cast<int>(blockIdx.y);
    const int t    = static_cast<int>(blockIdx.z);
    const int tid  = static_cast<int>(threadIdx.x); // 0..255
    const int wid  = tid >> 5;                      // 0..7
    const int lane = tid & 31;                      // 0..31
    if (sp >= n_splits || kvh >= A.loc_kv_heads || t >= T) return;
    if (d_pos) q_base_pos = d_pos[0];

    const int gqa     = loc_q_heads / A.loc_kv_heads;
    const int qh_base = kvh * gqa;
    const int qh_end  = qh_base + gqa;
    const int qh0     = qh_base + wid * 2;
    const int qh1     = qh0 + 1;
    const bool has_q0 = (qh0 < qh_end);
    const bool has_q1 = (qh1 < qh_end);

    const int qp    = q_base_pos + t;
    const int n_kv  = qp + 1;
    const int chunk = (n_kv + n_splits - 1) / n_splits;
    const int p_beg = sp * chunk;
    const int p_end = (p_beg + chunk < n_kv) ? (p_beg + chunk) : n_kv;

    const size_t pm0 = has_q0 ? ((static_cast<size_t>(t) * loc_q_heads + qh0) * n_splits + sp) : 0u;
    const size_t pm1 = has_q1 ? ((static_cast<size_t>(t) * loc_q_heads + qh1) * n_splits + sp) : 0u;
    if (p_beg >= p_end) {
        if (has_q0) {
            float* po0 = part_o + pm0 * 128u;
            po0[lane +  0] = 0.0f; po0[lane + 32] = 0.0f; po0[lane + 64] = 0.0f; po0[lane + 96] = 0.0f;
            if (lane == 0) { part_m[pm0] = -1e30f; part_l[pm0] = 0.0f; }
        }
        if (has_q1) {
            float* po1 = part_o + pm1 * 128u;
            po1[lane +  0] = 0.0f; po1[lane + 32] = 0.0f; po1[lane + 64] = 0.0f; po1[lane + 96] = 0.0f;
            if (lane == 0) { part_m[pm1] = -1e30f; part_l[pm1] = 0.0f; }
        }
        return;
    }

    constexpr float kKqScale = 0.08838834764831844f; // 1 / sqrt(128)
    float q0_0 = 0.0f, q0_1 = 0.0f, q0_2 = 0.0f, q0_3 = 0.0f;
    float q1_0 = 0.0f, q1_1 = 0.0f, q1_2 = 0.0f, q1_3 = 0.0f;
    if (has_q0) {
        const float* qr = q_in + (static_cast<size_t>(t) * loc_q_heads + qh0) * 128u;
        q0_0 = qr[lane +  0]; q0_1 = qr[lane + 32]; q0_2 = qr[lane + 64]; q0_3 = qr[lane + 96];
    }
    if (has_q1) {
        const float* qr = q_in + (static_cast<size_t>(t) * loc_q_heads + qh1) * 128u;
        q1_0 = qr[lane +  0]; q1_1 = qr[lane + 32]; q1_2 = qr[lane + 64]; q1_3 = qr[lane + 96];
    }

    __shared__ float sh_kv[2][8][128];  // 8,192 B (1 full 8-token Global NoPE page, 0 bank conflicts!)

    const bool dc_active = dc.enabled && (dc.boxes != nullptr) && (d_ref_max != nullptr) &&
                           (dc.eff_width > 0) && (n_kv > dc.eff_width);
    const int cur_pg     = qp / kKvPageToks;
    const int tail_start = glimmer15_dcbox_tail_start(cur_pg, dc.sink_pages, dc.local_pages);
    const float ref_max0 = (dc_active && has_q0) ? d_ref_max[static_cast<size_t>(t) * loc_q_heads + qh0] : -1e30f;
    const float ref_max1 = (dc_active && has_q1) ? d_ref_max[static_cast<size_t>(t) * loc_q_heads + qh1] : -1e30f;
    const float dc_tau   = dc_active ? glimmer15_dcbox_default_tau(n_kv, dc.eff_width, dc.tau_override) : 1e30f;

    float m0 = -1e30f, l0 = 0.0f, o0_0 = 0.0f, o0_1 = 0.0f, o0_2 = 0.0f, o0_3 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f, o1_0 = 0.0f, o1_1 = 0.0f, o1_2 = 0.0f, o1_3 = 0.0f;

    const int lp_beg = p_beg / kKvPageToks;
    const int lp_end = (p_end + kKvPageToks - 1) / kKvPageToks;
    for (int lp = lp_beg; lp < lp_end; ++lp) {
        const int tok_lo = (lp * kKvPageToks > p_beg) ? (lp * kKvPageToks) : p_beg;
        const int tok_hi = ((lp + 1) * kKvPageToks < p_end) ? ((lp + 1) * kKvPageToks) : p_end;
        const int nt     = tok_hi - tok_lo;
        if (nt <= 0) continue;

        const int ppage = slot.page_table[lp];
        bool keep0 = has_q0;
        bool keep1 = has_q1;
        if (dc_active && lp >= dc.sink_pages && lp < tail_start) {
            const Glimmer15DcBoxPage* box = dc.box_ptr(glob_layer, ppage, kvh);
            float ub0 = -1e30f, ub1 = -1e30f;
            gl15_dev_dcbox_score_upper_w32_pair(
                has_q0, q0_0, q0_1, q0_2, q0_3,
                has_q1, q1_0, q1_1, q1_2, q1_3,
                box, lane, ub0, ub1);
            if (has_q0) {
                const float thresh0 = ((m0 > ref_max0) ? m0 : ref_max0) - dc_tau;
                if ((ub0 * kKqScale) < thresh0) keep0 = false;
            }
            if (has_q1) {
                const float thresh1 = ((m1 > ref_max1) ? m1 : ref_max1) - dc_tau;
                if ((ub1 * kKqScale) < thresh1) keep1 = false;
            }
            if (gl15_syncthreads_or(static_cast<int>(keep0 || keep1)) == 0) continue;
        }

        if (wid < nt) {
            const int toff = (tok_lo + wid) - lp * kKvPageToks;
            gl15_kv_unpack_to_lds128<GLOB_FMT>(
                A.global_ptr(A.global_k, ppage, glob_layer, kvh, toff), lane, &sh_kv[0][wid][0]);
            gl15_kv_unpack_to_lds128<GLOB_FMT>(
                A.global_ptr(A.global_v, ppage, glob_layer, kvh, toff), lane, &sh_kv[1][wid][0]);
        }
        __syncthreads();

        if (keep0 || keep1) {
            for (int j = 0; j < nt; ++j) {
                const float k0 = sh_kv[0][j][lane +  0];
                const float k1 = sh_kv[0][j][lane + 32];
                const float k2 = sh_kv[0][j][lane + 64];
                const float k3 = sh_kv[0][j][lane + 96];
                const float v0 = sh_kv[1][j][lane +  0];
                const float v1 = sh_kv[1][j][lane + 32];
                const float v2 = sh_kv[1][j][lane + 64];
                const float v3 = sh_kv[1][j][lane + 96];
                if (keep0) {
                    gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                     q0_0, q0_1, q0_2, q0_3, m0, l0, o0_0, o0_1, o0_2, o0_3);
                }
                if (keep1) {
                    gl15_w32_step_kv(k0, k1, k2, k3, v0, v1, v2, v3,
                                     q1_0, q1_1, q1_2, q1_3, m1, l1, o1_0, o1_1, o1_2, o1_3);
                }
            }
        }
        if (lp + 1 < lp_end) __syncthreads();
    }

    if (has_q0) {
        float* po0 = part_o + pm0 * 128u;
        po0[lane +  0] = o0_0; po0[lane + 32] = o0_1; po0[lane + 64] = o0_2; po0[lane + 96] = o0_3;
        if (lane == 0) { part_m[pm0] = m0; part_l[pm0] = l0; }
    }
    if (has_q1) {
        float* po1 = part_o + pm1 * 128u;
        po1[lane +  0] = o1_0; po1[lane + 32] = o1_1; po1[lane + 64] = o1_2; po1[lane + 96] = o1_3;
        if (lane == 0) { part_m[pm1] = m1; part_l[pm1] = l1; }
    }
}

// Split-KV Final Reduction (GUARDRAILS §3.17: separate sm_max & sm_sum, seeded tmax = sm_max[0]).
// Grid: dim3(loc_q_heads, T), Block: 128 threads (512 B LDS, 0 spills, 0 priv!).
__global__ void __launch_bounds__(128, 4)
k_glimmer15_global_split_reduce(
    const float* __restrict__ part_o, // [T][loc_q_heads][n_splits][128]
    const float* __restrict__ part_m, // [T][loc_q_heads][n_splits]
    const float* __restrict__ part_l, // [T][loc_q_heads][n_splits]
    float*       __restrict__ out,    // [T][loc_q_heads][128]
    int loc_q_heads,
    int n_splits,
    int T)
{
    GX_KACQ();
    const int qh  = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (qh >= loc_q_heads || t >= T) return;

    __shared__ float sm_max[64];
    __shared__ float sm_sum[64];

    const size_t base = (static_cast<size_t>(t) * loc_q_heads + qh) * n_splits;
    if (tid < n_splits) {
        sm_max[tid] = part_m[base + tid];
        sm_sum[tid] = part_l[base + tid];
    }
    __syncthreads();

    float tmax = sm_max[0]; // Seeded from slot 0 (GUARDRAILS §3.17!)
    for (int s = 1; s < n_splits; ++s) {
        if (sm_max[s] > tmax) tmax = sm_max[s];
    }

    float l_tot = 0.0f;
    float o_tot = 0.0f;
    for (int s = 0; s < n_splits; ++s) {
        const float l_s = sm_sum[s];
        if (l_s > 0.0f) {
            const float w = gl15_expf(sm_max[s] - tmax);
            l_tot = gl15_fmaf(l_s, w, l_tot);
            o_tot = gl15_fmaf(part_o[(base + s) * 128 + tid], w, o_tot);
        }
    }
    out[(static_cast<size_t>(t) * loc_q_heads + qh) * 128 + tid] = (l_tot > 0.0f) ? (o_tot / l_tot) : 0.0f;
}

// v0.3.0 P3 `DC-Box` Page Bounding-Box Update Kernel for 13 Global NoPE Layers (HD = 128, 2 groups of 64).
// Grid: dim3(n_pages_to_update, loc_kv_heads), Block: 128 threads (1 dim/thread, 16 B LDS, 0 spills, GX_KACQ()!).
__global__ void __launch_bounds__(128, 4)
k_glimmer15_dcbox_update_page(
    Glimmer15DcBoxHookDesc      dc,
    int                         glob_layer,
    const int32_t* __restrict__ phys_pages, // [n_pages]
    const int32_t* __restrict__ page_ntoks, // [n_pages] valid tokens in [1..8]
    const float*   __restrict__ k_pages,    // [n_pages][loc_kv_heads][8][128] FP32 NoPE keys
    int                         n_pages)
{
    GX_KACQ();
    const int pi  = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x); // 0..127 -> dim d
    if (!dc.enabled || pi >= n_pages || kvh >= dc.loc_kv_heads) return;

    const int n_toks = page_ntoks[pi];
    Glimmer15DcBoxPage* dst = dc.box_ptr(glob_layer, phys_pages[pi], kvh);
    if (n_toks <= 0) {
        dst->qmin[tid] = 0;
        dst->qmax[tid] = 0;
        if (tid < Glimmer15DcBoxPage::kScSlots) dst->sc[tid] = 0u;
        return;
    }

    const float* kp = k_pages + ((static_cast<size_t>(pi) * dc.loc_kv_heads + kvh) * kKvPageToks) * 128;
    float mn = kp[tid];
    float mx = mn;
    for (int t = 1; t < n_toks && t < kKvPageToks; ++t) {
        const float v = kp[static_cast<size_t>(t) * 128 + tid];
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }

    const float amax_d = (fabsf(mn) > fabsf(mx)) ? fabsf(mn) : fabsf(mx);
    // 64-dim group max via 2 Wave32 waves per group (waves 0+1 -> grp 0; waves 2+3 -> grp 1)
    float wmax = amax_d;
    GX_GL15_UNROLL
    for (int off = 16; off >= 1; off >>= 1) {
        const float other = __shfl_xor(wmax, off, 32);
        if (other > wmax) wmax = other;
    }
    __shared__ float sm_gmax[4];
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm_gmax[wid] = wmax;
    __syncthreads();

    const int grp = tid >> 6; // 0 or 1
    const float g0 = sm_gmax[grp * 2 + 0];
    const float g1 = sm_gmax[grp * 2 + 1];
    const float ag = (g0 > g1) ? g0 : g1;

    float s_f = 0.0f;
    const uint16_t s_bits = dcbox_group_scale_ceil(ag, s_f);
    int8_t qlo = 0, qhi = 0;
    dcbox_quant_minmax_elem(mn, mx, s_f, qlo, qhi);
    dst->qmin[tid] = qlo;
    dst->qmax[tid] = qhi;
    if ((tid & 63) == 0) dst->sc[grp] = s_bits;
    if (tid >= Glimmer15DcBoxPage::kNumGrps && tid < Glimmer15DcBoxPage::kScSlots) {
        dst->sc[tid] = 0u;
    }
}

// Single-source 128-thread Global NoPE DC-Box page builder from packed KV (16 B LDS, 0 spills).
template <KvQuantFormat GLOB_FMT>
__device__ __forceinline__ void gl15_dcbox_build_one_page(
    const Glimmer15KvArenaDesc& A,
    const SlotKvDesc& slot,
    const Glimmer15DcBoxHookDesc& dc,
    int glob_layer, int kvh, int lp, int end_pos, int tid)
{
    const int ppage  = slot.page_table[lp];
    const int pg_end = (lp + 1) * kKvPageToks;
    const int n_toks = (end_pos < pg_end) ? (end_pos - lp * kKvPageToks) : kKvPageToks;
    Glimmer15DcBoxPage* dst = dc.box_ptr(glob_layer, ppage, kvh);
    if (n_toks <= 0) {
        dst->qmin[tid] = 0;
        dst->qmax[tid] = 0;
        if (tid < Glimmer15DcBoxPage::kScSlots) dst->sc[tid] = 0u;
        return;
    }

    float mn = gl15_kv_unpack_lane128<GLOB_FMT>(A.global_ptr(A.global_k, ppage, glob_layer, kvh, 0), tid);
    float mx = mn;
    for (int t = 1; t < n_toks && t < kKvPageToks; ++t) {
        const float v = gl15_kv_unpack_lane128<GLOB_FMT>(A.global_ptr(A.global_k, ppage, glob_layer, kvh, t), tid);
        if (v < mn) mn = v;
        if (v > mx) mx = v;
    }

    const float amax_d = (fabsf(mn) > fabsf(mx)) ? fabsf(mn) : fabsf(mx);
    float wmax = amax_d;
    GX_GL15_UNROLL
    for (int off = 16; off >= 1; off >>= 1) {
        const float other = __shfl_xor(wmax, off, 32);
        if (other > wmax) wmax = other;
    }
    __shared__ float sm_gmax[4];
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    if (lane == 0) sm_gmax[wid] = wmax;
    __syncthreads();

    const int grp = tid >> 6;
    const float g0 = sm_gmax[grp * 2 + 0];
    const float g1 = sm_gmax[grp * 2 + 1];
    const float ag = (g0 > g1) ? g0 : g1;

    float s_f = 0.0f;
    const uint16_t s_bits = dcbox_group_scale_ceil(ag, s_f);
    int8_t qlo = 0, qhi = 0;
    dcbox_quant_minmax_elem(mn, mx, s_f, qlo, qhi);
    dst->qmin[tid] = qlo;
    dst->qmax[tid] = qhi;
    if ((tid & 63) == 0) dst->sc[grp] = s_bits;
    if (tid >= Glimmer15DcBoxPage::kNumGrps && tid < Glimmer15DcBoxPage::kScSlots) {
        dst->sc[tid] = 0u;
    }
}

// Rebuild DC-Box bounding boxes directly from packed Global NoPE KV pages covering
// `[max(0, (pos0 - lookback_toks) / 8) .. (pos0 + T - 1) / 8]`. Graph-safe with `d_pos`, 0 spills, GX_KACQ().
template <KvQuantFormat GLOB_FMT>
__global__ void __launch_bounds__(128, 4)
k_glimmer15_dcbox_rebuild_from_kv(
    Glimmer15KvArenaDesc      A,
    SlotKvDesc                slot,
    Glimmer15DcBoxHookDesc    dc,
    int                       glob_layer,
    int                       base_pos,
    int                       T,
    int                       lookback_toks,
    const int* __restrict__   d_pos = nullptr)
{
    GX_KACQ();
    const int pi  = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (!dc.enabled || !dc.boxes || kvh >= dc.loc_kv_heads || T <= 0) return;
    if (d_pos) base_pos = d_pos[0];

    int pg_lo = 0, pg_hi = -1;
    glimmer15_dcbox_page_range(base_pos, T, lookback_toks, dc.max_pages, pg_lo, pg_hi);
    const int lp = pg_lo + pi;
    if (lp > pg_hi) return;
    gl15_dcbox_build_one_page<GLOB_FMT>(A, slot, dc, glob_layer, kvh, lp, base_pos + T, tid);
}

// 1-launch all-13-Global-layers DC-Box rebuild for rewind / speculative rollback (graph-safe, GX_KACQ()).
template <KvQuantFormat GLOB_FMT>
__global__ void __launch_bounds__(128, 4)
k_glimmer15_dcbox_rebuild_all(
    Glimmer15KvArenaDesc      A,
    SlotKvDesc                slot,
    Glimmer15DcBoxHookDesc    dc,
    int                       base_pos,
    int                       T,
    int                       lookback_toks,
    const int* __restrict__   d_pos = nullptr)
{
    GX_KACQ();
    const int pi         = static_cast<int>(blockIdx.x);
    const int kvh        = static_cast<int>(blockIdx.y);
    const int glob_layer = static_cast<int>(blockIdx.z);
    const int tid        = static_cast<int>(threadIdx.x);
    if (!dc.enabled || !dc.boxes || kvh >= dc.loc_kv_heads || glob_layer >= A.n_global_layers || T <= 0) return;
    if (d_pos) base_pos = d_pos[0];

    int pg_lo = 0, pg_hi = -1;
    glimmer15_dcbox_page_range(base_pos, T, lookback_toks, dc.max_pages, pg_lo, pg_hi);
    const int lp = pg_lo + pi;
    if (lp > pg_hi) return;
    gl15_dcbox_build_one_page<GLOB_FMT>(A, slot, dc, glob_layer, kvh, lp, base_pos + T, tid);
}

// Compute per-(t, qh) pinned-page reference maximum score over sink [0..sink_pages) U local [tail_start..cur_pg].
// Grid: dim3(loc_q_heads, T), Block: 128 threads (16 B LDS, 0 spills, GX_KACQ()).
template <KvQuantFormat GLOB_FMT>
__global__ void __launch_bounds__(128, 4)
k_glimmer15_dcbox_pinned_refmax(
    Glimmer15KvArenaDesc      A,
    SlotKvDesc                slot,
    Glimmer15DcBoxHookDesc    dc,
    int                       glob_layer,
    int                       loc_q_heads,
    int                       q_base_pos,
    int                       T,
    const float* __restrict__ q_in,
    float*       __restrict__ ref_max_out,
    const int*   __restrict__ d_pos = nullptr,
    int                       dyntree_prefix_only = 0)
{
    GX_KACQ();
    const int qh  = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (qh >= loc_q_heads || t >= T) return;
    if (d_pos) q_base_pos = d_pos[0];

    const int n_kv = dyntree_prefix_only ? q_base_pos : (q_base_pos + t + 1);
    const size_t out_idx = static_cast<size_t>(t) * loc_q_heads + qh;
    if (!dc.enabled || dc.eff_width <= 0 || n_kv <= dc.eff_width) {
        if (tid == 0) ref_max_out[out_idx] = -1e30f;
        return;
    }

    const int gqa = loc_q_heads / A.loc_kv_heads;
    const int kvh = qh / gqa;
    constexpr float kKqScale = 0.08838834764831844f;
    const float qv = q_in[out_idx * 128 + tid];

    __shared__ float sm_dot[4];
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    const int cur_pg     = (n_kv - 1) / kKvPageToks;
    const int tail_start = glimmer15_dcbox_tail_start(cur_pg, dc.sink_pages, dc.local_pages);
    float rmax = -1e30f;

    auto scan_range = [&](int p0, int p1) {
        for (int p = p0; p < p1; ++p) {
            const int ppage = slot.page_table[p / kKvPageToks];
            const int toff  = p % kKvPageToks;
            const float kv  = gl15_kv_unpack_lane128<GLOB_FMT>(
                A.global_ptr(A.global_k, ppage, glob_layer, kvh, toff), tid);
            const float wdot = gl15_warp_red32(qv * kv);
            if (lane == 0) sm_dot[wid] = wdot;
            __syncthreads();
            const float score = ((sm_dot[0] + sm_dot[1]) + (sm_dot[2] + sm_dot[3])) * kKqScale;
            __syncthreads();
            if (score > rmax) rmax = score;
        }
    };

    const int sink_end = (dc.sink_pages * kKvPageToks < n_kv) ? (dc.sink_pages * kKvPageToks) : n_kv;
    scan_range(0, sink_end);
    int loc_beg = tail_start * kKvPageToks;
    if (loc_beg < sink_end) loc_beg = sink_end;
    if (loc_beg < n_kv) scan_range(loc_beg, n_kv);

    if (tid == 0) ref_max_out[out_idx] = rmax;
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace glimmer15
}  // namespace gx
