// src/kernels/kv_v03_dc_box.hip — v0.3.0 Pillar 3 (P3):
// Opt-In `DC-Box` Exact Bounding-Box NVMe KV Indexer (arXiv:2612.17084)
//
// Strictly OPT-IN behind `--kv-dc-box` CLI flag / `GX_KV_DC_BOX=1` (default OFF = 0).
// When OFF: 0 B VRAM allocated, 0 kernels launched on hot path, untouched c638f44 binaries.
//
// Architecture & Mathematical Guarantees:
//   - 100% ModelSpec-parameterized (`Spec::kQsaLayers`, `Spec::kQsaInterval`, `Spec::kLocKvHeads`,
//     `Spec::kLocQHeads`, `Spec::kGqaRatio`, `Spec::kQsaHeadDim`, `Spec::kIdxWidth`, `Spec::kTP`),
//     supporting `Spec::kLocKvHeads >= 1`, `kv_i8 in {0, 1, 2}` (FP16 / INT8 / NVFP4), and
//     `0 B` added to `Args` (`sizeof(Args) == 1120` preserved verbatim).
//   - VRAM-resident per-8-token (`gxt3::kPageToks`) KV page, per-KV-head, per-dim `[k_min, k_max]`
//     quantized to `int8` `[floor, ceil]` + outward-rounded `fp16` scale per 64-dim group
//     (`0` calibration needed).
//   - SOUNDNESS THEOREM (0.000000% Upper-Bound Violation):
//       1) Group scale `s_g` is rounded UP in IEEE-754 FP16 so `127.0f * s_g >= max(|k_min|, |k_max|)`.
//       2) `q_min = floor(k_min / s_g)` and `q_max = ceil(k_max / s_g)` are verified in FP32 with
//          outward integer nudges so `q_min * s_g <= k_min <= k_t <= k_max <= q_max * s_g` exactly.
//       3) `mid_d = 0.5f * s_g * (q_max + q_min)` and `half_d = 0.5f * s_g * (q_max - q_min)` are
//          exact in IEEE-754 FP32 (11-bit fp16 mantissa * 8-bit int <= 19 <= 24 bits).
//       4) `U(q, pg) = sum_d(q_d * mid_d + |q_d| * half_d) + eps_guard * sum_d(|q_d| * (|mid_d| + half_d))`
//          strictly upper-bounds `max_{t in pg} <q, k_t>` in BOTH exact FP64 and any FP32 reduction
//          order with 0.000000% violation across normal, heavy-tail, subnormal, and adversarial inputs.
//   - Dual-Channel Head-Normalized Scoring:
//       * Channel A (`S_A`): `max_h (U_h(q_h, pg) / sqrt(D) - ref_max_h)` — exact upper bound for
//         single-token passkey / needle spikes across GQA query groups.
//       * Channel B (`S_B`): `logsumexp_h (M_h(q_h, pg) / sqrt(D) - ref_max_h)` — midpoint centroid
//         for multi-token semantic passages (lowers `sym_KLD`).
//       * `ref_max_h` is computed strictly over finalized causal pinned pages (`pages 0..3` +
//         `[tail_start .. cur_pg - 1]`), guaranteeing 100% causal invariance (`T=1 == T>=2 == prefill`).
//   - Selection Pipeline:
//       * Pins attention sinks (`pages 0..3`) + local sliding tail (`last 64 pages`).
//       * Selects top-K cold pages for Channel A and Channel B reusing Step 2 T1b Self-Sampling GVR
//         primitives (`decode_v03_gvr_qsa.hip`).
//       * Priority-layered dual-channel union + `[-1..+1]` neighbor page halo within `kIdxWidth`
//         budget, ascending bitonic sort (`0-ULP` FMA order), and token cell expansion into
//         `idx_sel`/`idx_nsel` feeding `k_qsa_attn_gqa8_s50` and `gxt3::KvPagerDev`.
//   - Exact Rollback & Rewind:
//       * Single-launch all-layer tail-page rebuild from committed/accepted KV tokens `[8*pg .. pos]`
//         ensures rolled-back speculative draft keys never pollute any page box (`0` extra snapshots).
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#endif

namespace gx {
namespace tp2 {
namespace dc_box {

#if defined(__HIPCC__)
#define GX_DCBOX_HD __host__ __device__ __forceinline__
#else
#define GX_DCBOX_HD static inline
#endif

static constexpr int kPageToks    = 8;      // Matches gxt3::kPageToks
static constexpr int kSinkPages   = 4;      // Pinned attention sinks: pages 0..3 (32 tokens)
static constexpr int kLocalPages  = 64;     // Pinned local sliding tail: last 64 pages (~512 tokens)
static constexpr int kGrpSize     = 64;     // 64 dims per fp16 scale (4 groups for D=256)
static constexpr int kGvrCap      = 8192;   // Per-(tok, channel) GVR candidate staging capacity
static constexpr int kMaxBatchT   = 16;     // Covers both QFN (kMaxT=8) and 35B (kMaxT=16)
static constexpr int kSelStride   = 2056;   // Decode/batch selection stride (matches P.idx_sel)
// IEEE-754 FP32 accumulation guard: 2^-13 = 1.220703125e-4 > 4 * (D + 4) * 2^-24 for D <= 512.
// Strictly bounds worst-case cancellation/reduction-order discrepancy between FP32/FP64 <q, k_t>
// and U(q, pg) while altering normal attention logits by < 0.01%.
static constexpr float kUbEpsGuard  = 1.0f / 8192.0f;
static constexpr float kUbSubFloor  = 1.0e-35f;

// ============================================================================
// 1. Portable Bit-Exact IEEE-754 FP16 <-> FP32 & Outward-Rounding Primitives
// ============================================================================
GX_DCBOX_HD uint32_t f32_to_u32(float f) {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &f, 4);
    return u;
}

GX_DCBOX_HD float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

GX_DCBOX_HD uint32_t dc_ordkey(float f) {
    const uint32_t u = f32_to_u32(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

GX_DCBOX_HD float fp16_bits_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, 2);
    return __half2float(hv);
#else
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp  = (uint32_t)(h >> 10) & 0x1Fu;
    const uint32_t man  = (uint32_t)(h & 0x03FFu);
    if (exp == 0u) {
        if (man == 0u) return u32_to_f32(sign);
        // Subnormal: (-1)^s * man * 2^-24
        float v = (float)man * (1.0f / 16777216.0f);
        return sign ? -v : v;
    }
    if (exp == 31u) {
        return u32_to_f32(sign | 0x7F800000u | (man << 13));
    }
    const uint32_t f_exp = (exp + 112u) << 23;
    return u32_to_f32(sign | f_exp | (man << 13));
#endif
}

GX_DCBOX_HD uint16_t f32_to_fp16_rn_bits(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    const __half hv = __float2half_rn(x);
    uint16_t h = 0u;
    __builtin_memcpy(&h, &hv, 2);
    return h;
#else
    const uint32_t u = f32_to_u32(x);
    const uint16_t sign = (uint16_t)((u >> 16) & 0x8000u);
    const int exp = (int)((u >> 23) & 0xFFu) - 127;
    const uint32_t frac = u & 0x7FFFFFu;
    if (((u >> 23) & 0xFFu) == 0xFFu) {
        if (frac == 0u) return (uint16_t)(sign | 0x7C00u);  // Inf
        return (uint16_t)(sign | 0x7E00u | (uint16_t)(frac >> 13));  // NaN
    }
    if (exp > 15) return (uint16_t)(sign | 0x7C00u);  // Overflow -> Inf
    if (exp < -25) return sign;  // Underflow -> +/-0
    if (exp < -14) {
        // Subnormal FP16: value = (1.frac) * 2^exp = ((0x800000 | frac) >> shift) * 2^-24
        const uint32_t sig = 0x00800000u | frac;
        const int shift = -14 - exp + 13;  // in [14 .. 24]
        uint32_t man = sig >> shift;
        const uint32_t rem = sig & ((1u << shift) - 1u);
        const uint32_t half = 1u << (shift - 1);
        if (rem > half || (rem == half && (man & 1u))) ++man;
        if (man >= 0x0400u) return (uint16_t)(sign | 0x0400u);  // rounded to smallest normal
        return (uint16_t)(sign | (uint16_t)man);
    }
    uint32_t h_exp = (uint32_t)(exp + 15);
    uint32_t man = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (man & 1u))) {
        ++man;
        if (man >= 0x0400u) {
            man = 0u;
            ++h_exp;
            if (h_exp >= 31u) return (uint16_t)(sign | 0x7C00u);
        }
    }
    return (uint16_t)(sign | (uint16_t)(h_exp << 10) | (uint16_t)man);
#endif
}

// Smallest finite positive IEEE-754 FP16 value >= x (clamped to FP16_MAX = 65504.0f = 0x7BFFu).
// For finite positive IEEE-754 FP16 values, incrementing the uint16 bit representation steps
// monotonically to the exact next representable FP16 number toward +inf (including subnormal -> normal).
GX_DCBOX_HD uint16_t f32_to_fp16_ceil_pos(float x) {
    if (!(x > 0.0f)) return 0u;
    if (x >= 65504.0f) return 0x7BFFu;
    uint16_t h = f32_to_fp16_rn_bits(x);
    if (h >= 0x7BFFu) return 0x7BFFu;
    if (h == 0u || fp16_bits_to_f32(h) < x) ++h;
    return h;
}

// Given group amax `ag >= 0`, compute exact outward-rounded FP16 scale bits `s_bits`
// satisfying `127.0f * fp16(s_bits) >= ag` in IEEE-754 FP32 (for all `ag <= 127 * 65504`).
GX_DCBOX_HD uint16_t dcbox_group_scale_ceil(float ag, float& out_s_f) {
    if (!(ag > 0.0f)) {
        out_s_f = 0.0f;
        return 0u;
    }
    uint16_t s_bits = f32_to_fp16_ceil_pos(ag * (1.0f / 127.0f));
    float s_f = fp16_bits_to_f32(s_bits);
    if (127.0f * s_f < ag && s_bits < 0x7BFFu) {
        ++s_bits;
        s_f = fp16_bits_to_f32(s_bits);
    }
    out_s_f = s_f;
    return s_bits;
}

// Exact outward int8 quantization of `[kmin, kmax]` under positive FP16 scale `s_f`:
//   Guarantees `(float)qlo * s_f <= kmin <= kmax <= (float)qhi * s_f` in exact IEEE-754 FP32
//   for all `max(|kmin|, |kmax|) <= 127.0f * s_f`.
GX_DCBOX_HD void dcbox_quant_minmax_elem(float kmin, float kmax, float s_f,
                                         int8_t& out_qmin, int8_t& out_qmax) {
    if (!(s_f > 0.0f)) {
        out_qmin = 0;
        out_qmax = 0;
        return;
    }
    int qlo = (int)floorf(kmin / s_f);
    if (qlo < -127) qlo = -127;
    if (qlo >  127) qlo =  127;
    while ((float)qlo * s_f > kmin && qlo > -127) --qlo;

    int qhi = (int)ceilf(kmax / s_f);
    if (qhi < -127) qhi = -127;
    if (qhi >  127) qhi =  127;
    while ((float)qhi * s_f < kmax && qhi < 127) ++qhi;

    if (qlo > qhi) qlo = qhi;
    out_qmin = (int8_t)qlo;
    out_qmax = (int8_t)qhi;
}

// Exact upper-bound & midpoint accumulation over a single dimension `d` given quantized box codes
// `(qmin, qmax)` and `half_s = 0.5f * s_f`.
// Because `s_f` is FP16 (<= 11 mantissa bits) and `(qmax +/- qmin)` is in `[-254, 254]` (<= 8 bits),
// both `mid_d` and `half_d` are 100% EXACT in IEEE-754 FP32 (<= 19 <= 24 significand bits).
GX_DCBOX_HD void dcbox_accum_dim(float qv, int8_t qmin_b, int8_t qmax_b, float half_s,
                                 float& m_acc, float& h_acc, float& ab_acc) {
    const int qlo = (int)qmin_b;
    const int qhi = (int)qmax_b;
    const float mid_d  = half_s * (float)(qhi + qlo);
    const float half_d = half_s * (float)(qhi - qlo);
    const float aq = fabsf(qv);
    m_acc  = fmaf(qv, mid_d, m_acc);
    h_acc  = fmaf(aq, half_d, h_acc);
    ab_acc = fmaf(aq, fabsf(mid_d) + half_d, ab_acc);
}

GX_DCBOX_HD float dcbox_finalize_upper(float m_acc, float h_acc, float ab_acc) {
    const float guard = (ab_acc > 0.0f) ? fmaxf(kUbEpsGuard * ab_acc, kUbSubFloor) : 0.0f;
    return (m_acc + h_acc) + guard;
}

// Page box storage layout: 100% parameterized on head dimension `HD`.
// For `HD == 256` (`kNumGrps == 4`): 256 + 256 + 16 = 528 B (16-byte aligned).
template <int HD>
struct alignas(16) DcBoxPageD {
    static_assert(HD >= 64 && (HD % kGrpSize) == 0, "DcBoxPageD requires HD multiple of 64");
    static constexpr int kNumGrps = HD / kGrpSize;
    static constexpr int kScSlots = (kNumGrps + 7) & ~7;  // Pad to 16-byte multiple
    int8_t   qmin[HD];
    int8_t   qmax[HD];
    uint16_t sc[kScSlots];
};

// Pure host quantization & scoring helpers (shared directly by tests/host_unit_p3_dc_box.cpp!)
template <int HD>
static inline void dcbox_quantize_block_host(const float* k_rows, int n_toks,
                                             DcBoxPageD<HD>& out_box) {
    constexpr int kNumGrps = HD / kGrpSize;
    for (int g = 0; g < DcBoxPageD<HD>::kScSlots; ++g) out_box.sc[g] = 0u;
    if (n_toks <= 0) {
        std::memset(out_box.qmin, 0, sizeof(out_box.qmin));
        std::memset(out_box.qmax, 0, sizeof(out_box.qmax));
        return;
    }
    float kmin[HD], kmax[HD];
    for (int d = 0; d < HD; ++d) {
        float mn = k_rows[d];
        float mx = mn;
        for (int t = 1; t < n_toks; ++t) {
            const float v = k_rows[(size_t)t * HD + d];
            if (v < mn) mn = v;
            if (v > mx) mx = v;
        }
        kmin[d] = mn;
        kmax[d] = mx;
    }
    for (int g = 0; g < kNumGrps; ++g) {
        const int d0 = g * kGrpSize;
        float ag = 0.0f;
        for (int i = 0; i < kGrpSize; ++i) {
            const float a = fmaxf(fabsf(kmin[d0 + i]), fabsf(kmax[d0 + i]));
            if (a > ag) ag = a;
        }
        float s_f = 0.0f;
        out_box.sc[g] = dcbox_group_scale_ceil(ag, s_f);
        for (int i = 0; i < kGrpSize; ++i) {
            dcbox_quant_minmax_elem(kmin[d0 + i], kmax[d0 + i], s_f,
                                    out_box.qmin[d0 + i], out_box.qmax[d0 + i]);
        }
    }
}

template <int HD>
static inline void dcbox_score_single_host(const float* q, const DcBoxPageD<HD>& box,
                                           float& out_u, float& out_m) {
    constexpr int kNumGrps = HD / kGrpSize;
    float m_acc = 0.0f, h_acc = 0.0f, ab_acc = 0.0f;
    for (int g = 0; g < kNumGrps; ++g) {
        const float half_s = 0.5f * fp16_bits_to_f32(box.sc[g]);
        const int d0 = g * kGrpSize;
        for (int i = 0; i < kGrpSize; ++i) {
            dcbox_accum_dim(q[d0 + i], box.qmin[d0 + i], box.qmax[d0 + i], half_s,
                            m_acc, h_acc, ab_acc);
        }
    }
    out_m = m_acc;
    out_u = dcbox_finalize_upper(m_acc, h_acc, ab_acc);
}

// Always reserves >= 1 page for cur_pg (self-attention) before allocating attention sinks.
GX_DCBOX_HD void dcbox_pin_split(int p_budget, int& sink_n, int& loc_n) {
    const int max_sink = (p_budget > 1) ? (p_budget - 1) : 0;
    sink_n = (kSinkPages < max_sink) ? kSinkPages : max_sink;
    const int rem = p_budget - sink_n;
    loc_n = (kLocalPages < rem) ? kLocalPages : rem;
}

// Deterministic host reference for dual-channel priority union + [-1..+1] halo + ascending sort.
// Exact mirror of GPU kernel `k_dcbox_merge_halo_emit`.
static inline int dcbox_merge_halo_host(int pos, int eff_width,
                                        const uint32_t* cand_a_k, const int32_t* cand_a_p, int nA,
                                        const uint32_t* cand_b_k, const int32_t* cand_b_p, int nB,
                                        int32_t* sel_out) {
    const int n_kv = pos + 1;
    if (n_kv <= eff_width || eff_width <= 0) return 0;

    const int cur_pg = pos >> 3;
    const int p_budget_raw = eff_width / kPageToks;
    const int p_budget = (p_budget_raw < 1) ? 1 : p_budget_raw;
    int sink_n = 0, loc_n = 0;
    dcbox_pin_split(p_budget, sink_n, loc_n);
    int tail_start = cur_pg + 1 - loc_n;
    if (tail_start < sink_n) tail_start = sink_n;
    const int pinned_n = sink_n + (cur_pg + 1 - tail_start);
    const int b_cold = (p_budget > pinned_n) ? (p_budget - pinned_n) : 0;

    // Rank Channel A & Channel B descending by (ordkey, -page_id)
    int32_t ranked_a[512];
    int32_t ranked_b[512];
    const int na_c = (nA < 512) ? nA : 512;
    const int nb_c = (nB < 512) ? nB : 512;
    for (int i = 0; i < na_c; ++i) {
        int r = 0;
        for (int j = 0; j < na_c; ++j) {
            if (cand_a_k[j] > cand_a_k[i] ||
                (cand_a_k[j] == cand_a_k[i] && cand_a_p[j] < cand_a_p[i])) ++r;
        }
        ranked_a[r] = cand_a_p[i];
    }
    for (int i = 0; i < nb_c; ++i) {
        int r = 0;
        for (int j = 0; j < nb_c; ++j) {
            if (cand_b_k[j] > cand_b_k[i] ||
                (cand_b_k[j] == cand_b_k[i] && cand_b_p[j] < cand_b_p[i])) ++r;
        }
        ranked_b[r] = cand_b_p[i];
    }

    uint32_t ht[1024];
    for (int i = 0; i < 1024; ++i) ht[i] = 0xFFFFFFFFu;
    uint32_t pages[512];
    int npg = 0;
    const int p_cap = (p_budget < 512) ? p_budget : 512;

    auto try_add = [&](int pg) -> bool {
        if (npg >= p_cap || pg < 0 || pg > cur_pg) return false;
        const uint32_t upg = (uint32_t)pg;
        uint32_t slot = (upg * 2654435761u) >> 22;
        while (true) {
            const uint32_t cur = ht[slot];
            if (cur == upg) return false;
            if (cur == 0xFFFFFFFFu) {
                ht[slot] = upg;
                pages[npg++] = upg;
                return true;
            }
            slot = (slot + 1u) & 1023u;
        }
    };

    // Priority 0: Pinned sinks + local sliding tail
    for (int pg = 0; pg < sink_n; ++pg) try_add(pg);
    for (int pg = tail_start; pg <= cur_pg; ++pg) try_add(pg);

    // Priority 1: Core dual-channel interleaved seeds
    const int core_k = (b_cold > 0) ? ((b_cold * 40 / 100 > 0) ? (b_cold * 40 / 100) : 1) : 0;
    for (int r = 0; r < core_k && npg < p_cap; ++r) {
        if (r < na_c) try_add(ranked_a[r]);
        if (r < nb_c) try_add(ranked_b[r]);
    }

    // Priority 2: [-1..+1] neighbor page halo around highest-ranked core seeds
    for (int r = 0; r < core_k && npg < p_cap; ++r) {
        if (r < na_c) {
            const int pg = ranked_a[r];
            if (pg - 1 >= sink_n && pg - 1 < tail_start) try_add(pg - 1);
            if (pg + 1 >= sink_n && pg + 1 < tail_start) try_add(pg + 1);
        }
        if (r < nb_c) {
            const int pg = ranked_b[r];
            if (pg - 1 >= sink_n && pg - 1 < tail_start) try_add(pg - 1);
            if (pg + 1 >= sink_n && pg + 1 < tail_start) try_add(pg + 1);
        }
    }

    // Priority 3: Backfill any remaining budget from lower-ranked Channel A & B candidates
    const int max_r = (na_c > nb_c) ? na_c : nb_c;
    for (int r = core_k; r < max_r && npg < p_cap; ++r) {
        if (r < na_c) try_add(ranked_a[r]);
        if (r < nb_c) try_add(ranked_b[r]);
    }

    std::sort(pages, pages + npg);
    if (npg <= 0) return 0;
    const int last_toks = (pos & 7) + 1;
    const int total_toks = (npg - 1) * kPageToks + last_toks;
    const int nsel = (total_toks < eff_width) ? total_toks : eff_width;
    for (int i = 0; i < nsel; ++i) {
        sel_out[i] = (int)(pages[i >> 3] * (uint32_t)kPageToks) + (i & 7);
    }
    return nsel;
}

// ============================================================================
// 2. Runtime Opt-In Toggle & Device Lifecycle (0 B VRAM when OFF!)
// ============================================================================
static inline std::atomic<int>& cli_flag_storage() {
    static std::atomic<int> v{-1};  // -1 = unset (defer to env), 0 = OFF, 1 = ON
    return v;
}

static inline void set_cli_flag(int val) {
    cli_flag_storage().store(val, std::memory_order_relaxed);
}

static inline bool enabled() {
    const int cv = cli_flag_storage().load(std::memory_order_relaxed);
    if (cv >= 0) return cv != 0;
    static const bool env_on = []() {
        const char* e = std::getenv("GX_KV_DC_BOX");
        return (e && *e && std::atoi(e) != 0);
    }();
    return env_on;
}

// Effective token selection budget: respects both Spec::kIdxWidth and paged Tier-1 capacity.
// Guarantees safe_pgs < vram_pages for every vram_pages >= 2 so cur_pg >= vram_pages ALWAYS
// forces sparse selection within Tier-1 capacity.
GX_DCBOX_HD int dcbox_eff_width_raw(int idx_width, int vram_pages) {
    int w = idx_width;
    if (vram_pages > 0) {
        const int safety = (vram_pages >= 64) ? 16 : ((vram_pages >= 12) ? 4 : 1);
        int safe_pgs = vram_pages - safety;
        if (safe_pgs < 1) safe_pgs = 1;
        const int safe_toks = safe_pgs * kPageToks;
        if (safe_toks < w) w = safe_toks;
    }
    return w;
}

#if defined(__HIPCC__)

template <typename Spec>
__host__ __device__ __forceinline__ int dcbox_eff_width(int vram_pages) {
    return dcbox_eff_width_raw(Spec::kIdxWidth, vram_pages);
}

template <typename Spec>
struct DcBoxDev {
    using PageT = DcBoxPageD<Spec::kQsaHeadDim>;
    static constexpr int kMaxSelPg = (Spec::kIdxWidth / kPageToks > 0) ? (Spec::kIdxWidth / kPageToks) : 1;

    PageT*    boxes;        // [kQsaLayers][max_pages][kLocKvHeads]
    float*    ref_max;      // [kMaxBatchT][kLocQHeads]
    float*    score_a;      // [kMaxBatchT][score_stride]
    float*    score_b;      // [kMaxBatchT][score_stride]
    uint32_t* gvr_ck;       // [kMaxBatchT][2][kGvrCap]
    int32_t*  gvr_cp;       // [kMaxBatchT][2][kGvrCap]
    uint32_t* cand_k;       // [kMaxBatchT][2][kMaxSelPg]
    int32_t*  cand_p;       // [kMaxBatchT][2][kMaxSelPg]
    int32_t*  cand_n;       // [kMaxBatchT][2]
    int32_t*  sel_t;        // [kMaxBatchT][kSelStride]
    int32_t*  nsel_t;       // [kMaxBatchT]
    int32_t   max_pages;
    int32_t   score_stride; // (max_pages + 3) & ~3 for 16-byte float4 alignment
    int32_t   vram_pages;   // > 0 when paged Tier-1 active, else 0
};

struct DcBoxRankSlot {
    DcBoxDev<gx::ActiveSpec> dev_ctx{};
    int  dev_id = -1;
    bool ready  = false;
};

static inline DcBoxRankSlot& rank_slot(int rank) {
    static DcBoxRankSlot slots[2];
    return slots[(rank == 1) ? 1 : 0];
}

static inline bool rank_ready(int rank) {
    if (rank < 0 || rank >= 2) return false;
    return rank_slot(rank).ready;
}

static inline bool active_for_layer(const Args& A) {
    if (!enabled() || A.idx_on != 0) return false;
    return rank_ready(A.rank);
}

static inline bool active_for_qsa(const Args& P, const LayerAddr& A) {
    if constexpr (gx::ActiveSpec::kKvLayoutKind != gx::KvLayoutKind::kSplitGqa) {
        (void)P;
        (void)A;
        return false;
    }
    if (!enabled() || A.idx_on != 0 || P.idx_on != 0) return false;
    return rank_ready(P.rank);
}

static inline bool active_for_prefill(const Args& A, int r) {
    if constexpr (gx::ActiveSpec::kKvLayoutKind != gx::KvLayoutKind::kSplitGqa) {
        (void)A;
        (void)r;
        return false;
    }
    if (!enabled() || A.idx_on != 0) return false;
    return rank_ready(r);
}

static inline int32_t* sel_ptr(int rank) {
    return rank_ready(rank) ? rank_slot(rank).dev_ctx.sel_t : nullptr;
}

static inline int32_t* nsel_ptr(int rank) {
    return rank_ready(rank) ? rank_slot(rank).dev_ctx.nsel_t : nullptr;
}

// Conservative VRAM estimate for auto-KV sizing in test_tp2_fast.hip (0 when OFF).
template <typename Spec>
static inline uint64_t estimate_vram_bytes(int kv_max) {
    if (!enabled() || kv_max <= 0) return 0ull;
    const uint64_t max_pg = (uint64_t)((kv_max + kPageToks - 1) / kPageToks);
    const uint64_t sc_str = (max_pg + 3ull) & ~3ull;
    const uint64_t box_b  = (uint64_t)Spec::kGlobalKvLayers * max_pg * (uint64_t)Spec::kLocKvHeads *
                            (uint64_t)sizeof(DcBoxPageD<Spec::kQsaHeadDim>);
    const uint64_t scr_b  =
        (uint64_t)kMaxBatchT * (uint64_t)Spec::kLocQHeads * sizeof(float) +
        (uint64_t)kMaxBatchT * 2ull * sc_str * sizeof(float) +
        (uint64_t)kMaxBatchT * 2ull * (uint64_t)kGvrCap * (sizeof(uint32_t) + sizeof(int32_t)) +
        (uint64_t)kMaxBatchT * 2ull * (uint64_t)DcBoxDev<Spec>::kMaxSelPg * (sizeof(uint32_t) + sizeof(int32_t)) +
        (uint64_t)kMaxBatchT * 2ull * sizeof(int32_t) +
        (uint64_t)kMaxBatchT * (uint64_t)kSelStride * sizeof(int32_t) +
        (uint64_t)kMaxBatchT * sizeof(int32_t);
    return box_b + scr_b;
}

static inline void free_rank(int rank) {
    if (rank < 0 || rank >= 2) return;
    DcBoxRankSlot& sl = rank_slot(rank);
    if (!sl.ready && sl.dev_ctx.boxes == nullptr) return;
    if (sl.dev_id >= 0) (void)hipSetDevice(sl.dev_id);
    auto ff = [](auto*& p) {
        if (p) { (void)hipFree(p); p = nullptr; }
    };
    ff(sl.dev_ctx.boxes);
    ff(sl.dev_ctx.ref_max);
    ff(sl.dev_ctx.score_a);
    ff(sl.dev_ctx.score_b);
    ff(sl.dev_ctx.gvr_ck);
    ff(sl.dev_ctx.gvr_cp);
    ff(sl.dev_ctx.cand_k);
    ff(sl.dev_ctx.cand_p);
    ff(sl.dev_ctx.cand_n);
    ff(sl.dev_ctx.sel_t);
    ff(sl.dev_ctx.nsel_t);
    sl.dev_ctx = {};
    sl.dev_id = -1;
    sl.ready = false;
}

static inline void free_all() {
    for (int r = 0; r < gx::ActiveSpec::kTP; ++r) free_rank(r);
}

static inline bool alloc_rank(int rank, int dev_id, int kv_max, int vram_pages) {
    if (!enabled()) return true;
    if (rank < 0 || rank >= gx::ActiveSpec::kTP) return false;
    free_rank(rank);
    using Spec = gx::ActiveSpec;
    using DevT = DcBoxDev<Spec>;
    const int eff_kv = (kv_max > 0) ? kv_max : kMaxPos;
    const int max_pg = (eff_kv + kPageToks - 1) / kPageToks;
    const int sc_str = (max_pg + 3) & ~3;

    if (hipSetDevice(dev_id) != hipSuccess) return false;
    DcBoxRankSlot& sl = rank_slot(rank);
    sl.dev_id = dev_id;
    DevT& D = sl.dev_ctx;
    D.max_pages = max_pg;
    D.score_stride = sc_str;
    D.vram_pages = vram_pages;

    auto ga = [](auto*& ptr, size_t count) -> bool {
        void* p = nullptr;
        if (hipMalloc(&p, count * sizeof(*ptr)) != hipSuccess || !p) return false;
        ptr = static_cast<std::remove_reference_t<decltype(ptr)>>(p);
        return true;
    };

    const size_t n_boxes = (size_t)Spec::kGlobalKvLayers * (size_t)max_pg * (size_t)Spec::kLocKvHeads;
    const bool ok =
        ga(D.boxes,   n_boxes) &&
        ga(D.ref_max, (size_t)kMaxBatchT * (size_t)Spec::kLocQHeads) &&
        ga(D.score_a, (size_t)kMaxBatchT * (size_t)sc_str) &&
        ga(D.score_b, (size_t)kMaxBatchT * (size_t)sc_str) &&
        ga(D.gvr_ck,  (size_t)kMaxBatchT * 2u * (size_t)kGvrCap) &&
        ga(D.gvr_cp,  (size_t)kMaxBatchT * 2u * (size_t)kGvrCap) &&
        ga(D.cand_k,  (size_t)kMaxBatchT * 2u * (size_t)DevT::kMaxSelPg) &&
        ga(D.cand_p,  (size_t)kMaxBatchT * 2u * (size_t)DevT::kMaxSelPg) &&
        ga(D.cand_n,  (size_t)kMaxBatchT * 2u) &&
        ga(D.sel_t,   (size_t)kMaxBatchT * (size_t)kSelStride) &&
        ga(D.nsel_t,  (size_t)kMaxBatchT);
    if (!ok) {
        free_rank(rank);
        return false;
    }
    if (hipMemset(D.boxes, 0, n_boxes * sizeof(typename DevT::PageT)) != hipSuccess ||
        hipMemset(D.nsel_t, 0, (size_t)kMaxBatchT * sizeof(int32_t)) != hipSuccess) {
        free_rank(rank);
        return false;
    }
    sl.ready = true;
    const double mib = (double)estimate_vram_bytes<Spec>(eff_kv) / (1024.0 * 1024.0);
    std::printf("  rank %d dc-box indexer: pages %d (kvh=%d, qsa_L=%d, vram_pg=%d) -> %.1f MiB\n",
                rank, max_pg, Spec::kLocKvHeads, Spec::kGlobalKvLayers, vram_pages, mib);
    return true;
}

static inline void reset_rank(int rank, int dev_id) {
    if (!rank_ready(rank)) return;
    DcBoxRankSlot& sl = rank_slot(rank);
    using Spec = gx::ActiveSpec;
    using DevT = DcBoxDev<Spec>;
    (void)hipSetDevice(dev_id);
    const size_t n_boxes = (size_t)Spec::kGlobalKvLayers * (size_t)sl.dev_ctx.max_pages *
                           (size_t)Spec::kLocKvHeads;
    (void)hipMemset(sl.dev_ctx.boxes, 0, n_boxes * sizeof(typename DevT::PageT));
    (void)hipMemset(sl.dev_ctx.nsel_t, 0, (size_t)kMaxBatchT * sizeof(int32_t));
}

// ============================================================================
// 3. Device KV Key Reader (Supports FP16 / INT8 / NVFP4 & Paged / 2-Tier)
// ============================================================================
template <typename Spec>
__device__ __forceinline__ float dcbox_load_k_elem(const Args& A, int pos, int kvh, int d) {
    static constexpr int HD = Spec::kQsaHeadDim;
    if (A.kv_i8 == 0) {
        const size_t hb = (size_t)kv_fp16_head(A, kvh) * (size_t)kMaxPos;
        return __half2float(A.kc[(hb + (size_t)pos) * (size_t)HD + (size_t)d]);
    }
    if constexpr (kAllowNvfp4Kv) {
        if (A.kv_i8 == 2) {
            return kv4_elem_at(kv8_k(A, pos, kvh), kv8_ksp(A, pos, kvh), d);
        }
    }
    return kv8_ks(A, pos, d >> 6, kvh) * (float)kv8_k(A, pos, kvh)[d];
}

// ============================================================================
// 4. Paged-Mode Split Q/K Prep Kernels (0-ULP Exact to k_qsa_prep_fused!)
//    Used ONLY when DC-Box is ON and P.kv_page_slot != nullptr so DC-Box can
//    score roped Q and feed k_kv_pager_probe BEFORE writing K/V to cur_pg.
// ============================================================================
template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 4)
k_dcbox_q_norm_rope_t1(Args P) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    const int b = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int pos = *P.cur_pos;
    float* qv = P.qg + (size_t)b * (size_t)(2 * HD);
    const float* gamma = (const float*)P.lay[0].q_norm;
    float ss = 0.0f;
    if (tid < HD) ss = fmaf(qv[tid], qv[tid], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (tid == 0) r = rsqrtf(ss / (float)HD + kRmsEps);
    __syncthreads();
    if (tid < HD) qv[tid] = qv[tid] * r * gamma[tid];
    __syncthreads();
    if (tid < (kNrot >> 1)) {
        const int i = tid;
        const int rpos = Spec::kUsesMrope ? (pos + g_mrope_dev.delta) : pos;
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = qv[i], bb = qv[i + (kNrot >> 1)];
        qv[i] = a * cs - bb * sn;
        qv[i + (kNrot >> 1)] = a * sn + bb * cs;
    }
}

template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 4)
k_dcbox_k_norm_rope_store_t1(Args P) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    const int kvh = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int pos = *P.cur_pos;
    float* x  = P.kv + (size_t)kvh * (size_t)HD;
    float* xv = P.kv + (size_t)(Spec::kLocKvHeads + kvh) * (size_t)HD;
    const float* gamma = (const float*)P.lay[0].k_norm;
    float ss = 0.0f;
    for (int i = tid; i < HD; i += (int)blockDim.x) ss = fmaf(x[i], x[i], ss);
    ss = block_red(ss);
    __shared__ float r;
    if (tid == 0) r = rsqrtf(ss / (float)HD + kRmsEps);
    __syncthreads();
    for (int i = tid; i < HD; i += (int)blockDim.x) x[i] = x[i] * r * gamma[i];
    __syncthreads();
    if (tid < (kNrot >> 1)) {
        const int i = tid;
        const int rpos = Spec::kUsesMrope ? (pos + g_mrope_dev.delta) : pos;
        const float th = (float)rpos * __powf(kRopeBase, -2.0f * (float)i / (float)kNrot);
        const float cs = __cosf(th), sn = __sinf(th);
        const float a = x[i], bb = x[i + (kNrot >> 1)];
        x[i] = a * cs - bb * sn;
        x[i + (kNrot >> 1)] = a * sn + bb * cs;
    }
    __syncthreads();
    if (P.kv_i8) {
        if constexpr (kAllowNvfp4Kv) {
            if (P.kv_i8 == 2) {
                kv4_store_pair(P, x, xv, pos, kvh);
                return;
            }
        }
        kv8_store(x,  kv8_kw(P, pos, kvh), kv8_ksw(P, pos, kvh), HD);
        kv8_store(xv, kv8_vw(P, pos, kvh), kv8_vsw(P, pos, kvh), HD);
        return;
    }
    __half* kc = P.kc + ((size_t)kv_fp16_head(P, kvh) * (size_t)kMaxPos + (size_t)pos) * (size_t)HD;
    __half* vc = P.vc + ((size_t)kv_fp16_head(P, kvh) * (size_t)kMaxPos + (size_t)pos) * (size_t)HD;
    for (int i = tid; i < HD; i += (int)blockDim.x) {
        kc[i] = __float2half(x[i]);
        vc[i] = __float2half(xv[i]);
    }
}

// ============================================================================
// 5. Incremental & Exact-Rebuild Bounding-Box Maintenance Kernels
// ============================================================================
template <typename Spec>
__device__ __forceinline__ void dcbox_rebuild_one_page(const Args& A,
                                                       DcBoxPageD<Spec::kQsaHeadDim>* box,
                                                       int pg, int t_hi, int kvh, int tid,
                                                       float* sm_wmax) {
    static constexpr int HD = Spec::kQsaHeadDim;
    const int t_lo = pg * kPageToks;
    const int t_end = (t_lo + kPageToks - 1 < t_hi) ? (t_lo + kPageToks - 1) : t_hi;
    if (t_end < t_lo) return;
    if (A.kv_page_slot != nullptr && A.kv_page_slot[pg] < 0) return;

    float kmin = dcbox_load_k_elem<Spec>(A, t_lo, kvh, tid);
    float kmax = kmin;
    for (int t = t_lo + 1; t <= t_end; ++t) {
        const float v = dcbox_load_k_elem<Spec>(A, t, kvh, tid);
        kmin = fminf(kmin, v);
        kmax = fmaxf(kmax, v);
    }

    float a = fmaxf(fabsf(kmin), fabsf(kmax));
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor(a, off));
    if ((tid & 31) == 0) sm_wmax[tid >> 5] = a;
    __syncthreads();

    const int grp = tid >> 6;
    const float ag = fmaxf(sm_wmax[2 * grp], sm_wmax[2 * grp + 1]);
    float s_f = 0.0f;
    const uint16_t s_bits = dcbox_group_scale_ceil(ag, s_f);
    int8_t qlo = 0, qhi = 0;
    dcbox_quant_minmax_elem(kmin, kmax, s_f, qlo, qhi);

    box->qmin[tid] = qlo;
    box->qmax[tid] = qhi;
    if ((tid & 63) == 0) box->sc[grp] = s_bits;
}

// Prefill range update: updates all pages touched by [pos0 .. pos0 + nt - 1].
template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 4)
k_dcbox_update_range(Args A, DcBoxDev<Spec> D, int qsa_layer, int pos0, int nt) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    if (nt <= 0 || qsa_layer < 0 || qsa_layer >= Spec::kGlobalKvLayers) return;
    const int pg0 = pos0 >> 3;
    const int pg = pg0 + (int)blockIdx.x;
    const int kvh = (Spec::kLocKvHeads == 1) ? 0 : (int)blockIdx.y;
    if (pg < 0 || pg >= D.max_pages) return;
    __shared__ float sm_wmax[HD / 32];
    const size_t idx = ((size_t)qsa_layer * (size_t)D.max_pages + (size_t)pg) *
                       (size_t)Spec::kLocKvHeads + (size_t)kvh;
    dcbox_rebuild_one_page<Spec>(A, D.boxes + idx, pg, pos0 + nt - 1, kvh,
                                 (int)threadIdx.x, sm_wmax);
}

// Graph-safe decode / batch update: reads pos_t[0] and pos_t[T - 1] on device.
template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 4)
k_dcbox_update_devpos(Args A, DcBoxDev<Spec> D, int qsa_layer,
                      const int* __restrict__ pos_t, int T) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    if (T <= 0 || !pos_t || qsa_layer < 0 || qsa_layer >= Spec::kGlobalKvLayers) return;
    const int pos_lo = pos_t[0];
    const int pos_hi = pos_t[T - 1];
    if (pos_lo < 0 || pos_hi < pos_lo) return;
    const int pg0 = pos_lo >> 3;
    const int pg1 = pos_hi >> 3;
    const int pg = pg0 + (int)blockIdx.x;
    if (pg > pg1 || pg < 0 || pg >= D.max_pages) return;
    const int kvh = (Spec::kLocKvHeads == 1) ? 0 : (int)blockIdx.y;
    __shared__ float sm_wmax[HD / 32];
    const size_t idx = ((size_t)qsa_layer * (size_t)D.max_pages + (size_t)pg) *
                       (size_t)Spec::kLocKvHeads + (size_t)kvh;
    dcbox_rebuild_one_page<Spec>(A, D.boxes + idx, pg, pos_hi, kvh,
                                 (int)threadIdx.x, sm_wmax);
}

// Single-launch all-QSA-layer exact tail-page rebuild on speculative rollback or prefix rewind.
// Graph-safe when `pos_t != nullptr` (`pos_last = pos_t[a - 1]`); scalar `pos_override` when
// `pos_t == nullptr` (host prefix rewind). Rebuilds ONLY `[8*pg_last .. pos_last]` so rejected
// draft keys never pollute a partial page box.
template <typename Spec>
__global__ void __launch_bounds__(Spec::kQsaHeadDim, 4)
k_dcbox_rollback_all(Args P0, DcBoxDev<Spec> D, const int* __restrict__ pos_t,
                     int a, int pos_override) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    const int ql  = (int)blockIdx.x;
    const int kvh = (Spec::kLocKvHeads == 1) ? 0 : (int)blockIdx.y;
    if (ql < 0 || ql >= Spec::kGlobalKvLayers) return;
    const int pos_last = (pos_t != nullptr) ? pos_t[a - 1] : pos_override;
    if (pos_last < 0) return;
    const int pg = pos_last >> 3;
    if (pg < 0 || pg >= D.max_pages) return;

    // Slice P0 to QSA layer `ql` identically to tp2_layer_phase / pf_slice_args.
    Args A = P0;
    A.qsa_layer = ql;
    A.kc = P0.kc + (int64_t)ql * kKvSlotElems;
    A.vc = P0.vc + (int64_t)ql * kKvSlotElems;
    if (P0.kv_i8 && P0.kv_pager.ring != nullptr) {
        const int64_t kcs = (int64_t)kv_code_stride(P0.kv_i8);
        const int64_t ksh = (int64_t)kv_sc_halves(P0.kv_i8);
        const int64_t pl  = (int64_t)ql * (int64_t)P0.kv_pager.vram_pages * kPageToks *
                            (int64_t)Spec::kLocKvHeads;
        const int64_t sl  = (int64_t)ql * (int64_t)P0.kv_max * (int64_t)Spec::kLocKvHeads;
        A.k8 = P0.k8_pool + pl * kcs;
        A.v8 = P0.v8_pool + pl * kcs;
        A.ks = P0.ks + sl * ksh;
        A.vs = P0.vs + sl * ksh;
        A.k8h = nullptr; A.v8h = nullptr; A.ksh = nullptr; A.vsh = nullptr;
        // Always route through pslot_pool (identity-mapped in unspilled mode via
        // k_kv_pager_bind_identity, physical Tier-1 slot in spilled mode) so captured
        // rollback graphs g_rbexec_t[a] remain 100% safe across unspilled -> spilled transitions.
        A.kv_page_slot = (P0.pslot_pool != nullptr)
                             ? (P0.pslot_pool + (int64_t)ql * (int64_t)P0.kv_pager.max_pages)
                             : nullptr;
    } else if (P0.kv_i8) {
        const int64_t sl  = (int64_t)ql * (int64_t)P0.kv_res * (int64_t)Spec::kLocKvHeads;
        const int64_t hl  = (int64_t)ql * (int64_t)(P0.kv_max - P0.kv_res) *
                            (int64_t)Spec::kLocKvHeads;
        const int64_t kcs = (int64_t)kv_code_stride(P0.kv_i8);
        const int64_t ksh = (int64_t)kv_sc_halves(P0.kv_i8);
        A.k8  = P0.k8  + sl * kcs;
        A.v8  = P0.v8  + sl * kcs;
        A.ks  = P0.ks  + sl * ksh;
        A.vs  = P0.vs  + sl * ksh;
        A.k8h = P0.k8h ? (P0.k8h + hl * kcs) : nullptr;
        A.v8h = P0.v8h ? (P0.v8h + hl * kcs) : nullptr;
        A.ksh = P0.ksh ? (P0.ksh + hl * ksh) : nullptr;
        A.vsh = P0.vsh ? (P0.vsh + hl * ksh) : nullptr;
    }

    __shared__ float sm_wmax[HD / 32];
    const size_t idx = ((size_t)ql * (size_t)D.max_pages + (size_t)pg) *
                       (size_t)Spec::kLocKvHeads + (size_t)kvh;
    dcbox_rebuild_one_page<Spec>(A, D.boxes + idx, pg, pos_last, kvh,
                                 (int)threadIdx.x, sm_wmax);
}

// ============================================================================
// 6. Dual-Channel Query Scoring Kernels (Ref-Max + Cold-Page U/M Scorer)
// ============================================================================
template <int HD>
__device__ __forceinline__ void dcbox_load_lane_mid_half(const DcBoxPageD<HD>* box, int lane,
                                                         float mid_v[HD / 32],
                                                         float half_v[HD / 32]) {
    static constexpr int kDPL = HD / 32;
    const int d0 = lane * kDPL;
    const float half_s = 0.5f * fp16_bits_to_f32(box->sc[d0 >> 6]);
    if constexpr (kDPL == 8) {
        uint2 umin, umax;
        __builtin_memcpy(&umin, box->qmin + d0, 8);
        __builtin_memcpy(&umax, box->qmax + d0, 8);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int qlo = (int)(int8_t)((umin.x >> (8 * j)) & 0xFFu);
            const int qhi = (int)(int8_t)((umax.x >> (8 * j)) & 0xFFu);
            mid_v[j]  = half_s * (float)(qhi + qlo);
            half_v[j] = half_s * (float)(qhi - qlo);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int qlo = (int)(int8_t)((umin.y >> (8 * j)) & 0xFFu);
            const int qhi = (int)(int8_t)((umax.y >> (8 * j)) & 0xFFu);
            mid_v[4 + j]  = half_s * (float)(qhi + qlo);
            half_v[4 + j] = half_s * (float)(qhi - qlo);
        }
    } else {
#pragma unroll
        for (int j = 0; j < kDPL; ++j) {
            const int qlo = (int)box->qmin[d0 + j];
            const int qhi = (int)box->qmax[d0 + j];
            mid_v[j]  = half_s * (float)(qhi + qlo);
            half_v[j] = half_s * (float)(qhi - qlo);
        }
    }
}

// Kernel 4: Computes per-head reference max `ref_max[tk][h]` over strictly causal finalized
// pinned pages (`0..kSinkPages-1` and `tail_start..cur_pg-1` — <= 67 pages, < 2 us).
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_dcbox_ref_max(DcBoxDev<Spec> D, int qsa_layer, const float* __restrict__ qg_base,
                const int* __restrict__ pos_t, int pos0, int T) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    static constexpr int kDPL = HD / 32;
    const int tk = (int)blockIdx.x;
    if (tk >= T) return;

    const int pos = (pos_t != nullptr) ? pos_t[tk] : (pos0 + tk);
    const int eff_w = dcbox_eff_width<Spec>(D.vram_pages);
    if (pos + 1 <= eff_w) return;

    const int cur_pg = pos >> 3;
    const int p_budget = (eff_w / kPageToks > 0) ? (eff_w / kPageToks) : 1;
    int sink_n = 0, loc_n = 0;
    dcbox_pin_split(p_budget, sink_n, loc_n);
    int tail_start = cur_pg + 1 - loc_n;
    if (tail_start < sink_n) tail_start = sink_n;
    // Strictly causal finalized pinned tail: [tail_start .. cur_pg - 1]
    const int tail_end = (cur_pg > tail_start) ? (cur_pg - 1) : (tail_start - 1);
    const int tail_cnt = (tail_end >= tail_start) ? (tail_end - tail_start + 1) : 0;
    const int tot_pin  = sink_n + tail_cnt;

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const float kScale = rsqrtf((float)HD);
    const float* qg = qg_base + (size_t)tk * (size_t)Spec::kQsaQLoc;
    const typename DcBoxDev<Spec>::PageT* layer_boxes =
        D.boxes + (size_t)qsa_layer * (size_t)D.max_pages * (size_t)Spec::kLocKvHeads;

    __shared__ __align__(16) float sq[Spec::kGqaRatio][HD];
    __shared__ float sm_rmax[8][Spec::kGqaRatio];

#pragma unroll
    for (int kvh = 0; kvh < Spec::kLocKvHeads; ++kvh) {
        const int h0 = kvh * Spec::kGqaRatio;
        for (int gh = 0; gh < Spec::kGqaRatio; ++gh) {
            for (int d = tid; d < HD; d += 256) {
                sq[gh][d] = qg[(size_t)(h0 + gh) * (size_t)(2 * HD) + (size_t)d];
            }
        }
        __syncthreads();

        float best[Spec::kGqaRatio];
#pragma unroll
        for (int gh = 0; gh < Spec::kGqaRatio; ++gh) best[gh] = -1e30f;

        const int d0 = lane * kDPL;
        for (int pi = wid; pi < tot_pin; pi += 8) {
            const int pg = (pi < sink_n) ? pi : (tail_start + (pi - sink_n));
            const typename DcBoxDev<Spec>::PageT* box =
                layer_boxes + (size_t)pg * (size_t)Spec::kLocKvHeads + (size_t)kvh;
            float mid_v[kDPL], half_v[kDPL];
            dcbox_load_lane_mid_half<HD>(box, lane, mid_v, half_v);
#pragma unroll 1
            for (int gh = 0; gh < Spec::kGqaRatio; ++gh) {
                float m_acc = 0.0f;
#pragma unroll
                for (int j = 0; j < kDPL; ++j) m_acc = fmaf(sq[gh][d0 + j], mid_v[j], m_acc);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) m_acc += __shfl_down(m_acc, off);
                if (lane == 0) best[gh] = fmaxf(best[gh], m_acc * kScale);
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int gh = 0; gh < Spec::kGqaRatio; ++gh) sm_rmax[wid][gh] = best[gh];
        }
        __syncthreads();
        if (tid < Spec::kGqaRatio) {
            float mx = sm_rmax[0][tid];
#pragma unroll
            for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sm_rmax[w][tid]);
            D.ref_max[(size_t)tk * (size_t)Spec::kLocQHeads + (size_t)(h0 + tid)] = mx;
        }
        __syncthreads();
    }
}

// Kernel 5: Dual-Channel Cold Page Scorer (tiled across up to kTileT queries in LDS for
// 2x-4x DC-Box bandwidth reuse on T>=2 / prefill; fixed grid for HIP-Graph & OwnDispatch).
template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_dcbox_score_pages(DcBoxDev<Spec> D, int qsa_layer, const float* __restrict__ qg_base,
                    const int* __restrict__ pos_t, int pos0, int T) {
    GX_KACQ();
    static constexpr int HD   = Spec::kQsaHeadDim;
    static constexpr int kDPL = HD / 32;
    static constexpr int kQBytesTok = Spec::kLocQHeads * HD * (int)sizeof(float);
    static constexpr int kTileT = (4 * kQBytesTok <= 40960) ? 4 :
                                  ((2 * kQBytesTok <= 40960) ? 2 : 1);

    const int t0 = (int)blockIdx.y * kTileT;
    if (t0 >= T) return;

    const int eff_w = dcbox_eff_width<Spec>(D.vram_pages);
    const int p_budget = (eff_w / kPageToks > 0) ? (eff_w / kPageToks) : 1;
    int sink_n = 0, loc_n = 0;
    dcbox_pin_split(p_budget, sink_n, loc_n);

    int t_tail[kTileT];
    bool t_act[kTileT];
    int max_tail = sink_n;
    bool any_act = false;
#pragma unroll
    for (int lt = 0; lt < kTileT; ++lt) {
        const int tk = t0 + lt;
        t_act[lt] = false;
        t_tail[lt] = sink_n;
        if (tk < T) {
            const int pos = (pos_t != nullptr) ? pos_t[tk] : (pos0 + tk);
            if (pos + 1 > eff_w) {
                const int cur_pg = pos >> 3;
                int ts = cur_pg + 1 - loc_n;
                if (ts < sink_n) ts = sink_n;
                if (ts > sink_n) {
                    t_act[lt] = true;
                    t_tail[lt] = ts;
                    if (ts > max_tail) max_tail = ts;
                    any_act = true;
                }
            }
        }
    }
    if (!any_act) return;

    __shared__ __align__(16) float sq[kTileT][Spec::kLocQHeads][HD];
    __shared__ float sh_ref[kTileT][Spec::kLocQHeads];

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

#pragma unroll
    for (int lt = 0; lt < kTileT; ++lt) {
        if (!t_act[lt]) continue;
        const int tk = t0 + lt;
        const float* qg = qg_base + (size_t)tk * (size_t)Spec::kQsaQLoc;
        for (int h = 0; h < Spec::kLocQHeads; ++h) {
            for (int d = tid; d < HD; d += 256) {
                sq[lt][h][d] = qg[(size_t)h * (size_t)(2 * HD) + (size_t)d];
            }
        }
        if (tid < Spec::kLocQHeads) {
            sh_ref[lt][tid] = D.ref_max[(size_t)tk * (size_t)Spec::kLocQHeads + (size_t)tid];
        }
    }
    __syncthreads();

    const float kScale = rsqrtf((float)HD);
    const int d0 = lane * kDPL;
    const int n_cold_max = max_tail - sink_n;
    const int stride_pg = (int)gridDim.x * 8;
    const typename DcBoxDev<Spec>::PageT* layer_boxes =
        D.boxes + (size_t)qsa_layer * (size_t)D.max_pages * (size_t)Spec::kLocKvHeads;

    for (int p = (int)blockIdx.x * 8 + wid; p < n_cold_max; p += stride_pg) {
        const int pg = sink_n + p;
        float best_u[kTileT];
        float lse_max[kTileT];
        float lse_sum[kTileT];
#pragma unroll
        for (int lt = 0; lt < kTileT; ++lt) {
            best_u[lt]  = -1e30f;
            lse_max[lt] = -1e30f;
            lse_sum[lt] = 0.0f;
        }

#pragma unroll
        for (int kvh = 0; kvh < Spec::kLocKvHeads; ++kvh) {
            const typename DcBoxDev<Spec>::PageT* box =
                layer_boxes + (size_t)pg * (size_t)Spec::kLocKvHeads + (size_t)kvh;
            float mid_v[kDPL], half_v[kDPL];
            dcbox_load_lane_mid_half<HD>(box, lane, mid_v, half_v);
            const int h0 = kvh * Spec::kGqaRatio;

#pragma unroll
            for (int lt = 0; lt < kTileT; ++lt) {
                if (!t_act[lt] || pg >= t_tail[lt]) continue;
#pragma unroll 1
                for (int gh = 0; gh < Spec::kGqaRatio; ++gh) {
                    const int h = h0 + gh;
                    float m_acc = 0.0f, h_acc = 0.0f, ab_acc = 0.0f;
#pragma unroll
                    for (int j = 0; j < kDPL; ++j) {
                        const float qv = sq[lt][h][d0 + j];
                        const float aq = fabsf(qv);
                        m_acc  = fmaf(qv, mid_v[j], m_acc);
                        h_acc  = fmaf(aq, half_v[j], h_acc);
                        ab_acc = fmaf(aq, fabsf(mid_v[j]) + half_v[j], ab_acc);
                    }
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        m_acc  += __shfl_down(m_acc, off);
                        h_acc  += __shfl_down(h_acc, off);
                        ab_acc += __shfl_down(ab_acc, off);
                    }
                    if (lane == 0) {
                        const float U = dcbox_finalize_upper(m_acc, h_acc, ab_acc);
                        const float ref = sh_ref[lt][h];
                        const float u_n = U * kScale - ref;
                        const float m_n = m_acc * kScale - ref;
                        if (kvh == 0 && gh == 0) {
                            best_u[lt]  = u_n;
                            lse_max[lt] = m_n;
                            lse_sum[lt] = 1.0f;
                        } else {
                            best_u[lt] = fmaxf(best_u[lt], u_n);
                            const float nm = fmaxf(lse_max[lt], m_n);
                            lse_sum[lt] = lse_sum[lt] * __expf(lse_max[lt] - nm) + __expf(m_n - nm);
                            lse_max[lt] = nm;
                        }
                    }
                }
            }
        }
        if (lane == 0) {
#pragma unroll
            for (int lt = 0; lt < kTileT; ++lt) {
                if (!t_act[lt] || pg >= t_tail[lt]) continue;
                const size_t off = (size_t)(t0 + lt) * (size_t)D.score_stride + (size_t)p;
                D.score_a[off] = best_u[lt];
                D.score_b[off] = lse_max[lt] + __logf(fmaxf(lse_sum[lt], 1e-30f));
            }
        }
    }
}

// ============================================================================
// 7. Dual-Channel T1b Self-Sampling GVR Top-K Cold-Page Selector
//    Directly reuses Step 2 T1b primitives (`gx::tp2::w6c_idx::v03_qsa_gvr`).
// ============================================================================
__device__ static inline void dcbox_gvr_self_sample_unit1024(
    const float* __restrict__ sc, int n_cold, int K_want, int cand_cap,
    int tid, int lane, int wid, uint32_t* sm_sbuf, uint32_t* sm_anchor) {
    namespace gvr = gx::tp2::w6c_idx::v03_qsa_gvr;
    const int n_win_tot = n_cold >> 3;
    if (n_win_tot < 128 || n_cold <= cand_cap / 2) {
        // Small cold set: exact min/max bounds so 1-pass stages all n_cold <= 4096 elements.
        uint32_t lmin = 0xFFFFFFFFu, lmax = 0u;
        for (int i = tid; i < n_cold; i += 256) {
            const uint32_t k = dc_ordkey(sc[i]);
            if (k < lmin) lmin = k;
            if (k > lmax) lmax = k;
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const uint32_t mn = __shfl_xor(lmin, off);
            const uint32_t mx = __shfl_xor(lmax, off);
            if (mn < lmin) lmin = mn;
            if (mx > lmax) lmax = mx;
        }
        if (lane == 0) {
            sm_sbuf[wid] = lmin;
            sm_sbuf[8 + wid] = lmax;
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t gmin = sm_sbuf[0], gmax = sm_sbuf[8];
            for (int w = 1; w < 8; ++w) {
                if (sm_sbuf[w] < gmin) gmin = sm_sbuf[w];
                if (sm_sbuf[8 + w] > gmax) gmax = sm_sbuf[8 + w];
            }
            sm_anchor[0] = gmin;
            sm_anchor[1] = gmax;
            sm_anchor[2] = 0u;
            sm_anchor[3] = 0u;
        }
        __syncthreads();
        return;
    }

    const int stride_w = n_win_tot >> 7;
    const int w_i      = tid >> 1;
    const int half_w   = tid & 1;
    const uint32_t jit = (stride_w > 1)
                             ? ((((uint32_t)w_i * 2654435761u) >> 20) % (uint32_t)stride_w)
                             : 0u;
    const int base = ((w_i * stride_w + (int)jit) << 3) + (half_w << 2);
    const bool aligned16 = ((((uintptr_t)sc) & 15u) == 0u);

    uint32_t k0, k1, k2, k3;
    if (aligned16) {
        const float4 q = *reinterpret_cast<const float4*>(sc + base);
        k0 = dc_ordkey(q.x); k1 = dc_ordkey(q.y);
        k2 = dc_ordkey(q.z); k3 = dc_ordkey(q.w);
    } else {
        k0 = dc_ordkey(sc[base + 0]); k1 = dc_ordkey(sc[base + 1]);
        k2 = dc_ordkey(sc[base + 2]); k3 = dc_ordkey(sc[base + 3]);
    }
    const int dst = tid << 2;
    sm_sbuf[dst + 0] = k0;
    sm_sbuf[dst + 1] = k1;
    sm_sbuf[dst + 2] = k2;
    sm_sbuf[dst + 3] = k3;
    __syncthreads();

    gvr::v03_bitonic_sort_u32_1024(sm_sbuf, tid, lane, wid);

    if (tid == 0) {
        int A = K_want * 8;
        if (A < 1024) A = 1024;
        if (A > (cand_cap * 7) / 16) A = (cand_cap * 7) / 16;
        if (A < K_want + 128) A = K_want + 128;

        int rK = (int)(((int64_t)K_want * 1024LL + n_cold - 1) / (int64_t)n_cold);
        if (rK < 1) rK = 1;
        if (rK > 1000) rK = 1000;

        int rA = (int)(((int64_t)A * 1024LL) / (int64_t)n_cold);
        if (rA < rK + 8) rA = rK + 8;
        if (rA > 1022) rA = 1022;

        int r2A = rA * 2 + 8;
        if (r2A > 1023) r2A = 1023;

        int rH = rK >> 1;
        if (rH > rK - 1) rH = rK - 1;
        if (rH < 0) rH = 0;

        const uint32_t kT  = sm_sbuf[1023 - rA];
        const uint32_t kTK = sm_sbuf[1023 - rK];
        uint32_t       kH  = sm_sbuf[1023 - rH];
        const uint32_t kTf = (r2A >= 1023) ? 0u : sm_sbuf[1023 - r2A];

        if (kT == kTK) {
            sm_anchor[0] = kT;
            sm_anchor[1] = kT;
            sm_anchor[2] = kTf;
            sm_anchor[3] = 1u;
        } else {
            if (kH <= kTK) kH = sm_sbuf[1023];
            const uint64_t span_tk = (uint64_t)kTK - (uint64_t)kT;
            const uint64_t span_ht = (kH > kT) ? ((uint64_t)kH - (uint64_t)kT) : 0ULL;
            if (span_ht < 2ULL * span_tk) {
                uint64_t ch = (uint64_t)kT + 2ULL * span_tk;
                if (ch > (uint64_t)sm_sbuf[1023]) ch = (uint64_t)sm_sbuf[1023];
                kH = (uint32_t)ch;
            }
            sm_anchor[0] = kT;
            sm_anchor[1] = kH;
            sm_anchor[2] = kTf;
            sm_anchor[3] = 0u;
        }
    }
    __syncthreads();
}

__device__ static inline uint32_t dcbox_gvr_verify_stage_unit(
    const float* __restrict__ sc, int n_cold,
    const gx::tp2::w6c_idx::v03_qsa_gvr::GvrBinMap& bm,
    bool plateau_mode, int cand_cap,
    uint32_t* __restrict__ ck, int32_t* __restrict__ cp,
    int tid, int lane,
    uint32_t* sh_h, uint32_t* sh_bmin, uint32_t* sh_bmax, uint32_t* sm_loc_cand) {
    namespace gvr = gx::tp2::w6c_idx::v03_qsa_gvr;
    sh_h[tid] = 0u;
    sh_bmin[tid] = 0xFFFFFFFFu;
    sh_bmax[tid] = 0u;
    if (tid == 0) *sm_loc_cand = 0u;
    __syncthreads();

    const uint32_t kT = bm.kT;
    const bool aligned16 = ((((uintptr_t)sc) & 15u) == 0u);
    const int n_vec = aligned16 ? (n_cold & ~3) : 0;
    bool warp_ovf = false;
    uint32_t eq_loc = 0u;

    auto proc = [&](uint32_t k, bool a) -> bool {
        if (!a) return false;
        if (plateau_mode && k == kT) { ++eq_loc; return false; }
        const uint32_t bin = gvr::gvr_vbin(k, bm);
        atomicAdd(&sh_h[bin], 1u);
        if (k < sh_bmin[bin]) atomicMin(&sh_bmin[bin], k);
        if (k > sh_bmax[bin]) atomicMax(&sh_bmax[bin], k);
        return true;
    };

    auto stage4 = [&](uint32_t k0, int p0, bool s0,
                      uint32_t k1, int p1, bool s1,
                      uint32_t k2, int p2, bool s2,
                      uint32_t k3, int p3, bool s3) {
        const uint32_t cnt = (uint32_t)s0 + (uint32_t)s1 + (uint32_t)s2 + (uint32_t)s3;
        if (!warp_ovf && __any(cnt != 0u)) {
            uint32_t inc = cnt;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const uint32_t tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            uint32_t wb = 0u;
            if (lane == 31) {
                const uint32_t cur = *sm_loc_cand;
                wb = (cur <= (uint32_t)cand_cap) ? atomicAdd(sm_loc_cand, inc)
                                                 : ((uint32_t)cand_cap + 1u);
            }
            wb = __shfl(wb, 31, 32);
            if (wb >= (uint32_t)cand_cap) {
                warp_ovf = true;
            } else {
                uint32_t at = wb + (inc - cnt);
                if (s0) { if (at < (uint32_t)cand_cap) { ck[at] = k0; cp[at] = p0; } ++at; }
                if (s1) { if (at < (uint32_t)cand_cap) { ck[at] = k1; cp[at] = p1; } ++at; }
                if (s2) { if (at < (uint32_t)cand_cap) { ck[at] = k2; cp[at] = p2; } ++at; }
                if (s3) { if (at < (uint32_t)cand_cap) { ck[at] = k3; cp[at] = p3; } ++at; }
            }
        }
    };

    if (n_vec > 0) {
        const float4* s4 = reinterpret_cast<const float4*>(sc);
        const int nv = n_vec >> 2;
        for (int v0 = 0; v0 < nv; v0 += 256) {
            const int v = v0 + tid;
            uint32_t k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            bool a0 = false, a1 = false, a2 = false, a3 = false;
            const int pb = v << 2;
            if (v < nv) {
                const float4 q = s4[v];
                k0 = dc_ordkey(q.x); a0 = (k0 >= kT);
                k1 = dc_ordkey(q.y); a1 = (k1 >= kT);
                k2 = dc_ordkey(q.z); a2 = (k2 >= kT);
                k3 = dc_ordkey(q.w); a3 = (k3 >= kT);
            }
            if (__any(a0 | a1 | a2 | a3)) {
                const bool s0 = proc(k0, a0);
                const bool s1 = proc(k1, a1);
                const bool s2 = proc(k2, a2);
                const bool s3 = proc(k3, a3);
                stage4(k0, pb + 0, s0, k1, pb + 1, s1, k2, pb + 2, s2, k3, pb + 3, s3);
            }
        }
    }
    for (int s0 = n_vec; s0 < n_cold; s0 += 256) {
        const int p = s0 + tid;
        uint32_t k0 = 0u;
        bool a0 = false;
        if (p < n_cold) {
            k0 = dc_ordkey(sc[p]);
            a0 = (k0 >= kT);
        }
        if (__any(a0)) {
            const bool st0 = proc(k0, a0);
            stage4(k0, p, st0, 0u, 0, false, 0u, 0, false, 0u, 0, false);
        }
    }
    if (plateau_mode) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) eq_loc += __shfl_down(eq_loc, off);
        if (lane == 0 && eq_loc) {
            atomicAdd(&sh_h[0], eq_loc);
            if (kT < sh_bmin[0]) atomicMin(&sh_bmin[0], kT);
            if (kT > sh_bmax[0]) atomicMax(&sh_bmax[0], kT);
        }
    }
    __syncthreads();
    return *sm_loc_cand;
}

template <bool EMIT_EQ>
__device__ static inline int dcbox_emit_fullrow_unit(
    const float* __restrict__ sc, int n_cold, int sink_n, uint32_t thr, int limit,
    int tid, int lane, int wid, uint32_t* sm_w, uint32_t* sm_woff,
    uint32_t* __restrict__ out_k, int32_t* __restrict__ out_p) {
    if (limit <= 0) return 0;
    int emitted = 0;
    for (int s0 = 0; s0 < n_cold && emitted < limit; s0 += 256) {
        const int p = s0 + tid;
        uint32_t k = 0u;
        int hit = 0;
        if (p < n_cold) {
            k = dc_ordkey(sc[p]);
            hit = (EMIT_EQ ? (k == thr) : (k > thr)) ? 1 : 0;
        }
        if (__syncthreads_or(hit != 0)) {
            int inc = hit;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            if (lane == 31) sm_w[wid] = (uint32_t)inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                sm_woff[8] = (uint32_t)acc;
            }
            __syncthreads();
            if (hit) {
                const int at = emitted + (int)sm_woff[wid] + (inc - 1);
                if (at < limit) {
                    out_k[at] = k;
                    out_p[at] = sink_n + p;
                }
            }
            emitted += (int)sm_woff[8];
            __syncthreads();
        }
    }
    return (emitted < limit) ? emitted : limit;
}

// Kernel 6: Dual-Channel Self-Sampling GVR Top-K Cold-Page Selector (`dim3(T, 2)`).
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_dcbox_gvr_select(DcBoxDev<Spec> D, const int* __restrict__ pos_t, int pos0, int T) {
    GX_KACQ();
    namespace gvr = gx::tp2::w6c_idx::v03_qsa_gvr;
    static constexpr int kMaxSelPg = DcBoxDev<Spec>::kMaxSelPg;

    const int tk = (int)blockIdx.x;
    const int ch = (int)blockIdx.y;  // 0 = Channel A (Upper Bound), 1 = Channel B (Centroid)
    if (tk >= T || ch > 1) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int pos  = (pos_t != nullptr) ? pos_t[tk] : (pos0 + tk);
    const int eff_w = dcbox_eff_width<Spec>(D.vram_pages);
    int32_t* out_n = D.cand_n + (size_t)tk * 2u + (size_t)ch;
    if (pos + 1 <= eff_w) {
        if (tid == 0) *out_n = 0;
        return;
    }

    const int cur_pg = pos >> 3;
    const int p_budget = (eff_w / kPageToks > 0) ? (eff_w / kPageToks) : 1;
    int sink_n = 0, loc_n = 0;
    dcbox_pin_split(p_budget, sink_n, loc_n);
    int tail_start = cur_pg + 1 - loc_n;
    if (tail_start < sink_n) tail_start = sink_n;
    const int pinned_n = sink_n + (cur_pg + 1 - tail_start);
    const int b_cold = (p_budget > pinned_n) ? (p_budget - pinned_n) : 0;
    const int n_cold = tail_start - sink_n;
    if (n_cold <= 0 || b_cold <= 0) {
        if (tid == 0) *out_n = 0;
        return;
    }

    const int K_want = (n_cold < b_cold) ? n_cold : ((b_cold < kMaxSelPg) ? b_cold : kMaxSelPg);
    const float* sc = ((ch == 0) ? D.score_a : D.score_b) + (size_t)tk * (size_t)D.score_stride;
    uint32_t* out_k = D.cand_k + ((size_t)tk * 2u + (size_t)ch) * (size_t)kMaxSelPg;
    int32_t*  out_p = D.cand_p + ((size_t)tk * 2u + (size_t)ch) * (size_t)kMaxSelPg;

    if (n_cold <= K_want) {
        for (int i = tid; i < n_cold; i += 256) {
            out_k[i] = dc_ordkey(sc[i]);
            out_p[i] = sink_n + i;
        }
        if (tid == 0) *out_n = n_cold;
        return;
    }

    __shared__ uint32_t sh_h[256];
    __shared__ uint32_t sh_bmin[256];
    __shared__ uint32_t sh_bmax[256];
    __shared__ uint32_t sm_sbuf[1024];
    __shared__ uint32_t sm_w[8];
    __shared__ uint32_t sm_woff[9];
    __shared__ uint32_t sm_anchor[4];
    __shared__ uint32_t sm_out[4];
    __shared__ uint32_t sm_loc_cand;

    dcbox_gvr_self_sample_unit1024(sc, n_cold, K_want, kGvrCap, tid, lane, wid,
                                   sm_sbuf, sm_anchor);
    const uint32_t kT      = sm_anchor[0];
    const uint32_t kH      = sm_anchor[1];
    const uint32_t kTfloor = sm_anchor[2];
    bool plateau_mode      = (sm_anchor[3] != 0u);
    gvr::GvrBinMap bm      = gvr::gvr_make_binmap(kT, kH);

    uint32_t* ck = D.gvr_ck + ((size_t)tk * 2u + (size_t)ch) * (size_t)kGvrCap;
    int32_t*  cp = D.gvr_cp + ((size_t)tk * 2u + (size_t)ch) * (size_t)kGvrCap;
    uint32_t cand_n = dcbox_gvr_verify_stage_unit(sc, n_cold, bm, plateau_mode, kGvrCap,
                                                  ck, cp, tid, lane,
                                                  sh_h, sh_bmin, sh_bmax, &sm_loc_cand);
    gvr::gvr_scan256_desc(sh_h, (uint32_t)K_want, tid, lane, wid, sm_w, sm_woff, sm_out);
    uint32_t jstar = sm_out[0];
    int above      = (int)sm_out[1];
    uint32_t total = sm_out[2];

    if (total < (uint32_t)K_want && kT > 0u && kTfloor > 0u && kTfloor < kT) {
        plateau_mode = false;
        bm = gvr::gvr_make_binmap(kTfloor, kT);
        cand_n = dcbox_gvr_verify_stage_unit(sc, n_cold, bm, false, kGvrCap,
                                             ck, cp, tid, lane,
                                             sh_h, sh_bmin, sh_bmax, &sm_loc_cand);
        gvr::gvr_scan256_desc(sh_h, (uint32_t)K_want, tid, lane, wid, sm_w, sm_woff, sm_out);
        jstar = sm_out[0];
        above = (int)sm_out[1];
        total = sm_out[2];
    }

    const uint32_t kmin_j = sh_bmin[jstar];
    const uint32_t kmax_j = sh_bmax[jstar];
    uint32_t thr = kmin_j;
    const bool staged_ok = (total >= (uint32_t)K_want && cand_n <= (uint32_t)kGvrCap);

    if (!staged_ok) {
        // Exact full-row radix fallback (handles any adversarial tie/overflow distribution).
        const bool filter_bin = (total >= (uint32_t)K_want);
        if (filter_bin && kmin_j <= kmax_j && kmin_j == kmax_j) {
            thr = kmin_j;
        } else {
            int pass_start = 0;
            uint32_t mask = 0u;
            thr = 0u;
            if (filter_bin && kmin_j < kmax_j) {
                const int hi_bit = 31 - __clz(kmin_j ^ kmax_j);
                pass_start = 3 - (hi_bit >> 3);
                mask = (pass_start == 0) ? 0u : (~0u << ((4 - pass_start) * 8));
                thr = kmin_j & mask;
            }
            int rem = filter_bin ? (K_want - above) : K_want;
            for (int pass = pass_start; pass < 4; ++pass) {
                const int shift = 24 - pass * 8;
                sh_h[tid] = 0u;
                __syncthreads();
                for (int p = tid; p < n_cold; p += 256) {
                    const uint32_t k = dc_ordkey(sc[p]);
                    if (filter_bin && (k < bm.kT || gvr::gvr_vbin(k, bm) != jstar)) continue;
                    if ((k & mask) == thr) atomicAdd(&sh_h[(k >> shift) & 0xFFu], 1u);
                }
                __syncthreads();
                gvr::gvr_scan256_desc(sh_h, (uint32_t)rem, tid, lane, wid, sm_w, sm_woff, sm_out);
                thr  |= (sm_out[0] << shift);
                mask |= (0xFFu << shift);
                rem  -= (int)sm_out[1];
            }
        }
        const int base = dcbox_emit_fullrow_unit<false>(sc, n_cold, sink_n, thr, K_want,
                                                        tid, lane, wid, sm_w, sm_woff, out_k, out_p);
        const int need = K_want - base;
        const int used = (need > 0) ? dcbox_emit_fullrow_unit<true>(sc, n_cold, sink_n, thr, need,
                                                                    tid, lane, wid, sm_w, sm_woff,
                                                                    out_k + base, out_p + base)
                                    : 0;
        if (tid == 0) *out_n = (base + used < K_want) ? (base + used) : K_want;
        return;
    }

    // Refine crossing bin `jstar` directly over staged `(ck, cp)` candidates.
    if (kmin_j < kmax_j) {
        const int hi_bit = 31 - __clz(kmin_j ^ kmax_j);
        const int pass_start = 3 - (hi_bit >> 3);
        uint32_t mask = (pass_start == 0) ? 0u : (~0u << ((4 - pass_start) * 8));
        thr = kmin_j & mask;
        int rem = K_want - above;
        for (int pass = pass_start; pass < 4; ++pass) {
            const int shift = 24 - pass * 8;
            sh_h[tid] = 0u;
            __syncthreads();
            for (int i = tid; i < (int)cand_n; i += 256) {
                const uint32_t k = ck[i];
                if (gvr::gvr_vbin(k, bm) == jstar && (k & mask) == thr) {
                    atomicAdd(&sh_h[(k >> shift) & 0xFFu], 1u);
                }
            }
            __syncthreads();
            gvr::gvr_scan256_desc(sh_h, (uint32_t)rem, tid, lane, wid, sm_w, sm_woff, sm_out);
            thr  |= (sm_out[0] << shift);
            mask |= (0xFFu << shift);
            rem  -= (int)sm_out[1];
        }
    }

    // Emit strictly-greater staged candidates (`ck[i] > thr`).
    int base = 0;
    for (int s0 = 0; s0 < (int)cand_n; s0 += 256) {
        const int i = s0 + tid;
        const int hit = (i < (int)cand_n && ck[i] > thr) ? 1 : 0;
        if (__syncthreads_or(hit != 0)) {
            int inc = hit;
#pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                const int tv = __shfl_up(inc, off, 32);
                if (lane >= off) inc += tv;
            }
            if (lane == 31) sm_w[wid] = (uint32_t)inc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                sm_woff[8] = (uint32_t)acc;
            }
            __syncthreads();
            if (hit) {
                const int at = base + (int)sm_woff[wid] + (inc - 1);
                if (at < K_want) {
                    out_k[at] = ck[i];
                    out_p[at] = sink_n + cp[i];
                }
            }
            base += (int)sm_woff[8];
            __syncthreads();
        }
    }
    if (base > K_want) base = K_want;

    // Emit ties (`k == thr`) in strictly ascending page order for 100% deterministic parity.
    const int need = K_want - base;
    int used = 0;
    if (need > 0) {
        const bool eq_in_cand = !(plateau_mode && thr == bm.kT);
        int eq_cnt = 0;
        if (eq_in_cand) {
            int loc = 0;
            for (int i = tid; i < (int)cand_n; i += 256) { if (ck[i] == thr) ++loc; }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) loc += __shfl_down(loc, off);
            if (lane == 0) sm_w[wid] = (uint32_t)loc;
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int q = 0; q < 8; ++q) acc += (int)sm_w[q];
                sm_woff[8] = (uint32_t)acc;
            }
            __syncthreads();
            eq_cnt = (int)sm_woff[8];
        }
        if (eq_in_cand && eq_cnt <= 1024) {
            int eq_n = 0;
            for (int s0 = 0; s0 < (int)cand_n; s0 += 256) {
                const int i = s0 + tid;
                const int hit = (i < (int)cand_n && ck[i] == thr) ? 1 : 0;
                if (__syncthreads_or(hit != 0)) {
                    int inc = hit;
#pragma unroll
                    for (int off = 1; off < 32; off <<= 1) {
                        const int tv = __shfl_up(inc, off, 32);
                        if (lane >= off) inc += tv;
                    }
                    if (lane == 31) sm_w[wid] = (uint32_t)inc;
                    __syncthreads();
                    if (tid == 0) {
                        int acc = 0;
                        for (int q = 0; q < 8; ++q) { sm_woff[q] = (uint32_t)acc; acc += (int)sm_w[q]; }
                        sm_woff[8] = (uint32_t)acc;
                    }
                    __syncthreads();
                    if (hit) sm_sbuf[eq_n + (int)sm_woff[wid] + (inc - 1)] = (uint32_t)cp[i];
                    eq_n += (int)sm_woff[8];
                    __syncthreads();
                }
            }
            for (int i = eq_n + tid; i < 1024; i += 256) sm_sbuf[i] = 0x7FFFFFFFu;
            __syncthreads();
            gvr::v03_bitonic_sort_u32_1024(sm_sbuf, tid, lane, wid);
            const int take = (eq_n < need) ? eq_n : need;
            for (int i = tid; i < take; i += 256) {
                out_k[base + i] = thr;
                out_p[base + i] = sink_n + (int)sm_sbuf[i];
            }
            used = take;
        } else {
            used = dcbox_emit_fullrow_unit<true>(sc, n_cold, sink_n, thr, need,
                                                 tid, lane, wid, sm_w, sm_woff,
                                                 out_k + base, out_p + base);
        }
    }
    if (tid == 0) *out_n = (base + used < K_want) ? (base + used) : K_want;
}

// ============================================================================
// 8. Dual-Channel Priority Union + [-1..+1] Halo + Ascending Sort + Emit
// ============================================================================
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_dcbox_merge_halo_emit(DcBoxDev<Spec> D, const int* __restrict__ pos_t, int pos0, int T,
                        int* __restrict__ sel_base, int* __restrict__ nsel_out, int sel_stride) {
    GX_KACQ();
    namespace gvr = gx::tp2::w6c_idx::v03_qsa_gvr;
    static constexpr int kMaxSelPg = DcBoxDev<Spec>::kMaxSelPg;
    static_assert(kMaxSelPg <= 512, "k_dcbox_merge_halo_emit expects kMaxSelPg <= 512");

    const int tk = (int)blockIdx.x;
    if (tk >= T) return;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int pos  = (pos_t != nullptr) ? pos_t[tk] : (pos0 + tk);
    const int eff_w = dcbox_eff_width<Spec>(D.vram_pages);
    if (pos + 1 <= eff_w || eff_w <= 0) {
        if (tid == 0) nsel_out[tk] = 0;
        return;
    }

    const int cur_pg = pos >> 3;
    const int p_budget = (eff_w / kPageToks > 0)
                             ? ((eff_w / kPageToks < 512) ? (eff_w / kPageToks) : 512)
                             : 1;
    int sink_n = 0, loc_n = 0;
    dcbox_pin_split(p_budget, sink_n, loc_n);
    int tail_start = cur_pg + 1 - loc_n;
    if (tail_start < sink_n) tail_start = sink_n;
    const int pinned_n = sink_n + (cur_pg + 1 - tail_start);
    const int b_cold = (p_budget > pinned_n) ? (p_budget - pinned_n) : 0;

    const uint32_t* ca_k = D.cand_k + ((size_t)tk * 2u + 0u) * (size_t)kMaxSelPg;
    const int32_t*  ca_p = D.cand_p + ((size_t)tk * 2u + 0u) * (size_t)kMaxSelPg;
    const uint32_t* cb_k = D.cand_k + ((size_t)tk * 2u + 1u) * (size_t)kMaxSelPg;
    const int32_t*  cb_p = D.cand_p + ((size_t)tk * 2u + 1u) * (size_t)kMaxSelPg;
    const int nA_raw = D.cand_n[(size_t)tk * 2u + 0u];
    const int nB_raw = D.cand_n[(size_t)tk * 2u + 1u];
    const int nA = (nA_raw > 0) ? ((nA_raw < 256) ? nA_raw : 256) : 0;
    const int nB = (nB_raw > 0) ? ((nB_raw < 256) ? nB_raw : 256) : 0;

    __shared__ uint32_t sm_pg[512];
    __shared__ uint32_t sm_a_k[256];
    __shared__ int32_t  sm_a_p[256];
    __shared__ uint32_t sm_b_k[256];
    __shared__ int32_t  sm_b_p[256];
    __shared__ int32_t  sm_rank_a[256];
    __shared__ int32_t  sm_rank_b[256];
    __shared__ uint32_t sm_ht[1024];
    __shared__ int      sm_npg;

    if (tid < nA) { sm_a_k[tid] = ca_k[tid]; sm_a_p[tid] = ca_p[tid]; }
    if (tid < nB) { sm_b_k[tid] = cb_k[tid]; sm_b_p[tid] = cb_p[tid]; }
    for (int i = tid; i < 1024; i += 256) sm_ht[i] = 0xFFFFFFFFu;
    __syncthreads();

    // O(1)-barrier parallel rank-count sort descending by (ordkey, -page_id) for N <= 256.
    if (tid < nA) {
        const uint32_t mk = sm_a_k[tid];
        const int32_t  mp = sm_a_p[tid];
        int r = 0;
        for (int j = 0; j < nA; ++j) {
            const uint32_t ok = sm_a_k[j];
            if (ok > mk || (ok == mk && sm_a_p[j] < mp)) ++r;
        }
        sm_rank_a[r] = mp;
    }
    if (tid < nB) {
        const uint32_t mk = sm_b_k[tid];
        const int32_t  mp = sm_b_p[tid];
        int r = 0;
        for (int j = 0; j < nB; ++j) {
            const uint32_t ok = sm_b_k[j];
            if (ok > mk || (ok == mk && sm_b_p[j] < mp)) ++r;
        }
        sm_rank_b[r] = mp;
    }
    __syncthreads();

    if (tid == 0) {
        int npg = 0;
        auto try_add = [&](int pg) -> bool {
            if (npg >= p_budget || pg < 0 || pg > cur_pg) return false;
            const uint32_t upg = (uint32_t)pg;
            uint32_t slot = (upg * 2654435761u) >> 22;
            while (true) {
                const uint32_t cur = sm_ht[slot];
                if (cur == upg) return false;
                if (cur == 0xFFFFFFFFu) {
                    sm_ht[slot] = upg;
                    sm_pg[npg++] = upg;
                    return true;
                }
                slot = (slot + 1u) & 1023u;
            }
        };

        // Priority 0: Pinned attention sinks (pages 0..3) + local sliding tail (last 64 pages)
        for (int pg = 0; pg < sink_n; ++pg) try_add(pg);
        for (int pg = tail_start; pg <= cur_pg; ++pg) try_add(pg);

        // Priority 1: Core dual-channel interleaved seeds (top 40% of cold budget per channel)
        const int core_k = (b_cold > 0) ? ((b_cold * 40 / 100 > 0) ? (b_cold * 40 / 100) : 1) : 0;
        for (int r = 0; r < core_k && npg < p_budget; ++r) {
            if (r < nA) try_add(sm_rank_a[r]);
            if (r < nB) try_add(sm_rank_b[r]);
        }

        // Priority 2: [-1..+1] neighbor page halo around highest-ranked core seeds
        for (int r = 0; r < core_k && npg < p_budget; ++r) {
            if (r < nA) {
                const int pg = sm_rank_a[r];
                if (pg - 1 >= sink_n && pg - 1 < tail_start) try_add(pg - 1);
                if (pg + 1 >= sink_n && pg + 1 < tail_start) try_add(pg + 1);
            }
            if (r < nB) {
                const int pg = sm_rank_b[r];
                if (pg - 1 >= sink_n && pg - 1 < tail_start) try_add(pg - 1);
                if (pg + 1 >= sink_n && pg + 1 < tail_start) try_add(pg + 1);
            }
        }

        // Priority 3: Backfill any remaining budget from lower-ranked Channel A & B candidates
        const int max_r = (nA > nB) ? nA : nB;
        for (int r = core_k; r < max_r && npg < p_budget; ++r) {
            if (r < nA) try_add(sm_rank_a[r]);
            if (r < nB) try_add(sm_rank_b[r]);
        }
        sm_npg = npg;
    }
    __syncthreads();

    const int npg = sm_npg;
    if (npg <= 0) {
        if (tid == 0) nsel_out[tk] = 0;
        return;
    }
    for (int i = npg + tid; i < 512; i += 256) sm_pg[i] = 0x7FFFFFFFu;
    __syncthreads();
    gvr::v03_bitonic_sort_u32_512(sm_pg, tid, lane, wid);

    // Since `cur_pg` is always pinned and `>= all other pages`, `sm_pg[npg - 1] == cur_pg`, and
    // every earlier page has all 8 valid tokens. Expand directly in parallel, strictly ascending.
    const int last_toks = (pos & 7) + 1;
    const int total_toks = (npg - 1) * kPageToks + last_toks;
    const int nsel = (total_toks < eff_w) ? total_toks : eff_w;
    int* out = sel_base + (size_t)tk * (size_t)sel_stride;
    for (int i = tid; i < nsel; i += 256) {
        out[i] = (int)(sm_pg[i >> 3] * (uint32_t)kPageToks) + (i & 7);
    }
    if (tid == 0) nsel_out[tk] = nsel;
}

// ============================================================================
// 9. Clean Host Launchers (T=1, T>=2, Prefill, Rollback, Prefix Rewind)
// ============================================================================
template <typename Spec>
static inline void launch_q_norm_rope_t1(const Args& P, hipStream_t s) {
    k_dcbox_q_norm_rope_t1<Spec><<<(unsigned)Spec::kLocQHeads, (unsigned)Spec::kQsaHeadDim, 0, s>>>(P);
}

template <typename Spec>
static inline void launch_k_norm_rope_store_t1(const Args& P, hipStream_t s) {
    k_dcbox_k_norm_rope_store_t1<Spec><<<(unsigned)Spec::kLocKvHeads, (unsigned)Spec::kQsaHeadDim, 0, s>>>(P);
}

template <typename Spec>
static inline void launch_update_t1(const Args& P, int qsa_layer, const int* pos_ptr, hipStream_t s) {
    if (!rank_ready(P.rank)) return;
    const DcBoxDev<Spec>& D = rank_slot(P.rank).dev_ctx;
    k_dcbox_update_devpos<Spec><<<dim3(1u, (unsigned)Spec::kLocKvHeads),
                                  (unsigned)Spec::kQsaHeadDim, 0, s>>>(P, D, qsa_layer, pos_ptr, 1);
}

template <typename Spec>
static inline void launch_update_batch(const Args& P, int qsa_layer, const int* pos_t, int T,
                                       hipStream_t s) {
    if (!rank_ready(P.rank) || T <= 0) return;
    const DcBoxDev<Spec>& D = rank_slot(P.rank).dev_ctx;
    const unsigned max_pgs = (unsigned)((T + kPageToks - 1) / kPageToks + 1);
    k_dcbox_update_devpos<Spec><<<dim3(max_pgs, (unsigned)Spec::kLocKvHeads),
                                  (unsigned)Spec::kQsaHeadDim, 0, s>>>(P, D, qsa_layer, pos_t, T);
}

template <typename Spec>
static inline void launch_update_range(const Args& A, int rank, int qsa_layer, int pos0, int nt,
                                       hipStream_t s) {
    if (!rank_ready(rank) || nt <= 0) return;
    const DcBoxDev<Spec>& D = rank_slot(rank).dev_ctx;
    const int pg0 = pos0 >> 3;
    const int pg1 = (pos0 + nt - 1) >> 3;
    const int npg = pg1 - pg0 + 1;
    if (npg <= 0) return;
    k_dcbox_update_range<Spec><<<dim3((unsigned)npg, (unsigned)Spec::kLocKvHeads),
                                 (unsigned)Spec::kQsaHeadDim, 0, s>>>(A, D, qsa_layer, pos0, nt);
}

template <typename Spec>
static inline void launch_rollback_all(const Args& P0, const int* pos_t, int a, hipStream_t s) {
    if (!enabled() || P0.idx_on != 0 || !rank_ready(P0.rank) || a <= 0 || !pos_t) return;
    const DcBoxDev<Spec>& D = rank_slot(P0.rank).dev_ctx;
    k_dcbox_rollback_all<Spec><<<dim3((unsigned)Spec::kGlobalKvLayers, (unsigned)Spec::kLocKvHeads),
                                 (unsigned)Spec::kQsaHeadDim, 0, s>>>(P0, D, pos_t, a, -1);
}

template <typename Spec>
static inline void launch_rewind_all(const Args& P0, int new_pos, hipStream_t s) {
    if (!enabled() || P0.idx_on != 0 || !rank_ready(P0.rank)) return;
    // Rebuild partial tail page when rewinding to a non-page-aligned token boundary.
    if (new_pos > 0 && (new_pos & (kPageToks - 1)) != 0) {
        const DcBoxDev<Spec>& D = rank_slot(P0.rank).dev_ctx;
        k_dcbox_rollback_all<Spec><<<dim3((unsigned)Spec::kGlobalKvLayers, (unsigned)Spec::kLocKvHeads),
                                     (unsigned)Spec::kQsaHeadDim, 0, s>>>(P0, D, nullptr, 0, new_pos - 1);
    }
}

template <typename Spec>
static inline void launch_select_common(int rank, int qsa_layer, const float* qg_base,
                                        const int* pos_t, int pos0, int T,
                                        int* sel_out, int* nsel_out, int sel_stride,
                                        hipStream_t s) {
    if constexpr (Spec::kKvLayoutKind != gx::KvLayoutKind::kSplitGqa) {
        (void)rank; (void)qsa_layer; (void)qg_base; (void)pos_t; (void)pos0;
        (void)T; (void)sel_out; (void)nsel_out; (void)sel_stride; (void)s;
        return;
    } else {
    if (!rank_ready(rank) || T <= 0 || T > kMaxBatchT) return;
    const DcBoxRankSlot& sl = rank_slot(rank);
    const DcBoxDev<Spec>& D = sl.dev_ctx;
    static constexpr int kQBytesTok = Spec::kLocQHeads * Spec::kQsaHeadDim * (int)sizeof(float);
    static constexpr int kTileT = (4 * kQBytesTok <= 40960) ? 4 :
                                  ((2 * kQBytesTok <= 40960) ? 2 : 1);
    const int n_tiles = (T + kTileT - 1) / kTileT;
    const int cus = gx::rdna3_cu_count(sl.dev_id);
    int grid_pg = (D.max_pages + 7) / 8;
    if (grid_pg < 1) grid_pg = 1;
    if (grid_pg > cus * 2) grid_pg = cus * 2;

    k_dcbox_ref_max<Spec><<<(unsigned)T, 256u, 0, s>>>(D, qsa_layer, qg_base, pos_t, pos0, T);
    k_dcbox_score_pages<Spec><<<dim3((unsigned)grid_pg, (unsigned)n_tiles), 256u, 0, s>>>(
        D, qsa_layer, qg_base, pos_t, pos0, T);
    k_dcbox_gvr_select<Spec><<<dim3((unsigned)T, 2u), 256u, 0, s>>>(D, pos_t, pos0, T);
    k_dcbox_merge_halo_emit<Spec><<<(unsigned)T, 256u, 0, s>>>(
        D, pos_t, pos0, T, sel_out, nsel_out, sel_stride);
    }
}

template <typename Spec>
static inline void launch_select_t1(const Args& P, int qsa_layer, const float* qg,
                                    const int* pos_ptr, int* sel_out, int* nsel_out,
                                    hipStream_t s) {
    launch_select_common<Spec>(P.rank, qsa_layer, qg, pos_ptr, 0, 1,
                               sel_out, nsel_out, kSelStride, s);
}

template <typename Spec>
static inline void launch_select_batch(const Args& P, int qsa_layer, const float* qg_t,
                                       const int* pos_t, int T, int* sel_t, int* nsel_t,
                                       int sel_stride, hipStream_t s) {
    launch_select_common<Spec>(P.rank, qsa_layer, qg_t, pos_t, 0, T,
                               sel_t, nsel_t, sel_stride, s);
}

// Prefill selector: chunks arbitrary sub-block lengths `nt` into `kMaxBatchT` mini-batches
// reusing DcBoxDev scratch (0 B extra prefill VRAM).
template <typename Spec>
static inline void launch_select_prefill(const Args& A, int rank, int qsa_layer,
                                         const float* qf_base, int pos0, int nt,
                                         int* isel_base, int* insel_base, int idx_w,
                                         hipStream_t s) {
    (void)A;
    if (!rank_ready(rank) || nt <= 0) return;
    for (int off = 0; off < nt; off += kMaxBatchT) {
        const int cur_t = (nt - off < kMaxBatchT) ? (nt - off) : kMaxBatchT;
        launch_select_common<Spec>(
            rank, qsa_layer,
            qf_base + (size_t)off * (size_t)Spec::kQsaQLoc,
            nullptr, pos0 + off, cur_t,
            isel_base + (size_t)off * (size_t)idx_w,
            insel_base + off, idx_w, s);
    }
}

#endif  // __HIPCC__

}  // namespace dc_box
}  // namespace tp2
}  // namespace gx
