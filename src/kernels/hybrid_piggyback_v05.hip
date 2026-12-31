// src/kernels/hybrid_piggyback_v05.hip — gfx11-engine v0.5.0 Track S4:
//   Sarathi-Serve Fixed-tau Piggybacked Prefill+Decode, POD-Attention Split-CTA QSA,
//   Float4 lm_head Row Compaction, and Arbitrary-Width (T_hyb <= 512) TP-Safe HeteroMoE Dedup.
//
// Clean-room implementation distilled strictly from permissive public papers & MIT/Apache-2.0 seeds:
//   - Sarathi-Serve (arXiv:2403.02310v3): fixed token budget `tau`, stall-free piggybacked batches
//   - POD-Attention (arXiv:2410.18038v2): single-launch CTA-parallel decode+prefill QSA co-scheduling
//   - HeteroMoE (arXiv:2611.40668v1): activation-count-aware cold-expert GPU vs sidecar classification
//   - Strata `docs/BATCHING.md` (MIT) & vLLM `scheduler.py` (Apache-2.0): ITL target yield clamping
//
// Hard invariants (GUARDRAILS.md + v0.5.0 Roadmap §1.1, §1.2, §4.4):
//   - 0 bytes added to gx::tp2::Args (sizeof(Args) == 1120 locked)
//   - 100% Spec::* parameterized (QfnSpec, Qfn_TP1_Spec, Qwen4_35B_TP2_Spec, Qwen4_35B_TP1_Spec)
//   - TP=1/TP=2 safe expert mapping: `Spec::kTP > 1 ? (ge >> 1) : ge` (zero hardcoded `>> 1`)
//   - Every __global__ kernel starts with GX_KACQ(), has 0 VGPR spills, 0 private scratch bytes,
//     0 grid barriers, 0 AMDGPUPromoteAlloca, and LDS <= 32768 B
//   - Preserves v0.3.5 3D Interleaved M-RoPE (`g_mrope_dev.slot_delta[sid]` for decode rows;
//     `ContBatchVisPrefillPlan` `base_al = pf_done & ~3` + `pf_pos3d` slice for prefill rows)
//   - Dual-mode header: pure C++20 host planner & CPU reference compile cleanly under g++ without HIP
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/model_spec.hpp"
#include "kernels/kacq_s50.cuh"
#include "vision/vis_types.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#define GX_V05_HD __host__ __device__ __forceinline__
#else
#define GX_V05_HD inline
#endif

namespace gx {
namespace v05 {

static constexpr int kMaxHybridTokens     = 512;
static constexpr int kMaxHybridSlots      = 64;
static constexpr int kPodKvTile           = 64;
static constexpr int kPodDefaultDecSplits = 8;
static constexpr int kPodDefaultPfBlkRows = 16;
static constexpr int kHybridMaskWords     = (kMaxHybridTokens + 63) / 64;  // 8 x uint64_t = 512 bits

#ifndef GX_V05_MOE_ROUTE_CLASS_DEFINED
#define GX_V05_MOE_ROUTE_CLASS_DEFINED 1
enum MoERouteClass : uint8_t {
    kRouteGpuResident  = 0u,
    kRouteGpuPromote   = 1u,
    kRouteAsyncSidecar = 2u,
};
#endif

#if defined(__HIPCC__)
using PodHalf = __half;
#else
using PodHalf = uint16_t;
#endif

// ---------------------------------------------------------------------------
// TP=1 / TP=2 Safe Local-Expert Mapping (zero hardcoded `>> 1`)
// ---------------------------------------------------------------------------
template <typename Spec>
GX_V05_HD int tp_local_expert_v05(int ge) noexcept {
    if constexpr (Spec::kTP > 1) return ge >> 1;
    return ge;
}

template <typename Spec>
GX_V05_HD bool tp_owns_expert_v05(int ge, int rank) noexcept {
    if constexpr (Spec::kTP > 1) return (ge & 1) == rank;
    (void)ge;
    (void)rank;
    return true;
}

// ---------------------------------------------------------------------------
// Runtime Toggle: `v05_sarathi_tau<Spec>()` (`GX_V05_SARATHI_TAU`)
//   - Default 256 when Spec::kEmbd <= 2048 (Qwen4-35B-A3B)
//   - Default 128 when Spec::kEmbd >  2048 (Qwen3.8-Flash-Next 125B)
//   - 0 = disabled (legacy separate Step 3 prefill + Step 4 decode)
// ---------------------------------------------------------------------------
template <typename Spec>
static inline constexpr int v05_sarathi_default_tau() noexcept {
    return Spec::kSarathiDefaultTau;
}

template <typename Spec>
static inline int v05_sarathi_tau_from_str(const char* env_val) noexcept {
    if (!env_val || !*env_val) return v05_sarathi_default_tau<Spec>();
    char* end = nullptr;
    const long v = std::strtol(env_val, &end, 10);
    if (end == env_val || v <= 0) return 0;
    return static_cast<int>(std::min<long>(v, static_cast<long>(kMaxHybridTokens)));
}

template <typename Spec>
static inline int v05_sarathi_tau() noexcept {
    return v05_sarathi_tau_from_str<Spec>(std::getenv("GX_V05_SARATHI_TAU"));
}

// ---------------------------------------------------------------------------
// Pure-C++ Sarathi-Serve Fixed-tau Tick Planner (`SarathiTickPlanner`)
// ---------------------------------------------------------------------------
struct DecodeSlotInput {
    int32_t               slot_id     = 0;
    int32_t               pos0        = 0;  // First logical KV position of this slot's verify span
    int32_t               span_len    = 1;  // Ragged spec span width (1 = AR, 1+K_s = spec verify)
    int32_t               mrope_delta = 0;  // Matches g_mrope_dev.slot_delta[slot_id]
    gx::vis::MropeOpenGrp mrope_open  = gx::vis::kInactiveOpenGrp;
};

struct SarathiTickInput {
    const DecodeSlotInput*    dec_slots        = nullptr;
    int32_t                   n_dec            = 0;

    // Optional prefill slot (pf_slot < 0 or pf_done >= pf_body => decode-only tick)
    int32_t                   pf_slot          = -1;
    int32_t                   pf_done          = 0;
    int32_t                   pf_body          = 0;

    // Fixed token budget tau (0 => legacy separate Step 3 + Step 4)
    int32_t                   tau              = 256;

    // Optional ITL target yield bound (inspired by Strata BATCHING.md + Sarathi-Serve)
    float                     itl_target_ms    = 0.0f;  // <= 0 disables ITL clamp
    float                     ema_ms_per_tok   = 0.0f;  // <= 0 disables ITL clamp
    float                     base_decode_ms   = 0.0f;  // Fixed per-tick non-token overhead
    int32_t                   min_pf_chunk     = 1;     // Forward-progress floor when pf_rem > 0

    // Optional v0.3.5 ContBatchVisPrefillPlan 3D M-RoPE table covering [0 .. pf_body)
    const gx::vis::MropePos3D* pf_pos3d_body   = nullptr;
    int32_t                   pf_pos3d_body_len = 0;
    int32_t                   pf_mrope_delta   = 0;
    gx::vis::MropeOpenGrp     pf_mrope_open    = gx::vis::kInactiveOpenGrp;
};

struct HybridTickPlan {
    bool    use_hybrid         = false;
    bool    legacy_fallback    = false;
    bool    pf_is_final        = false;
    bool    itl_clamped        = false;
    bool    pf_has_mrope_pos3d = false;

    int32_t tau                = 0;
    int32_t n_dec_slots        = 0;
    int32_t T_dec              = 0;
    int32_t T_pf               = 0;
    int32_t T_hyb              = 0;

    int32_t pf_slot            = -1;
    int32_t pf_pos0            = 0;
    int32_t pf_next_done       = 0;
    int32_t pf_body            = 0;
    int32_t pf_mrope_delta     = 0;
    gx::vis::MropeOpenGrp pf_mrope_open = gx::vis::kInactiveOpenGrp;

    // ContBatchVisPrefillPlan-aligned 3D M-RoPE prefill slice (`pf_pos3d_base = pf_done & ~3`)
    const gx::vis::MropePos3D* pf_pos3d      = nullptr;
    int32_t                    pf_pos3d_base = 0;
    int32_t                    pf_n_pos3d    = 0;

    // Per-decode-slot ragged span map
    int32_t               dec_slot_ids[kMaxHybridSlots]   = {};
    int32_t               dec_span_off[kMaxHybridSlots]   = {};
    int32_t               dec_span_len[kMaxHybridSlots]   = {};
    int32_t               dec_slot_delta[kMaxHybridSlots] = {};
    gx::vis::MropeOpenGrp dec_slot_open[kMaxHybridSlots]  = {};
    int32_t               slot_delta_by_id[kMaxHybridSlots] = {};

    // Per-token hybrid batch layout: [0 .. T_dec-1] decode, [T_dec .. T_hyb-1] prefill
    int32_t tok_slot[kMaxHybridTokens]          = {};
    int32_t tok_pos[kMaxHybridTokens]           = {};
    uint8_t tok_is_pf[kMaxHybridTokens]         = {};
    int32_t tok_dec_span_idx[kMaxHybridTokens]  = {};
    int32_t tok_dec_local_off[kMaxHybridTokens] = {};

    // lm_head compaction list: all T_dec rows + final prefill row (T_hyb - 1) iff pf_is_final
    int32_t n_lm               = 0;
    int32_t dead_pf_lm_skipped = 0;
    int32_t lm_rows[kMaxHybridTokens] = {};

    // Resolve exact 3D M-RoPE position for token `t` in [0 .. T_hyb - 1].
    // Decode rows resolve via slot_delta (matching g_mrope_dev.slot_delta[sid]);
    // Prefill rows resolve via ContBatchVisPrefillPlan `pf_pos3d[pos - pf_pos3d_base]`.
    inline gx::vis::MropePos3D resolve_mrope_pos(
        int32_t t, const gx::vis::MropeDevState* mrope_dev = nullptr) const noexcept {
        if (t < 0 || t >= T_hyb) return gx::vis::MropePos3D{0, 0, 0};
        const int32_t pos = tok_pos[t];
        if (tok_is_pf[t] == 0u) {
            const int32_t sid = tok_slot[t];
            int32_t delta = 0;
            if (mrope_dev != nullptr && sid >= 0 && sid < gx::vis::kMaxMropeSlots) {
                delta = mrope_dev->slot_delta[sid];
            } else if (sid >= 0 && sid < kMaxHybridSlots) {
                delta = slot_delta_by_id[sid];
            }
            const int32_t rpos = pos + delta;
            return gx::vis::MropePos3D{rpos, rpos, rpos};
        }
        if (pf_has_mrope_pos3d && pf_pos3d != nullptr) {
            const int32_t idx = pos - pf_pos3d_base;
            if (idx >= 0 && idx < pf_n_pos3d) {
                return pf_pos3d[idx];
            }
        }
        const int32_t rpos = pos + pf_mrope_delta;
        return gx::vis::MropePos3D{rpos, rpos, rpos};
    }

    inline int32_t resolve_mrope_coord(
        int32_t t, int i_pair, const gx::vis::MropeDevState* mrope_dev = nullptr) const noexcept {
        return gx::vis::mrope_coord(resolve_mrope_pos(t, mrope_dev), i_pair);
    }

    // Build a VisPrefillView matching ContBatchVisPrefillPlan::make_chunk_view for the prefill slice.
    inline gx::vis::VisPrefillView make_pf_vis_view(const float* vis_emb, int32_t total_llm,
                                                    int32_t emb_dim,
                                                    const gx::vis::VisSpanKey* spans,
                                                    int32_t n_spans) const noexcept {
        gx::vis::VisPrefillView view{};
        view.emb_f32    = vis_emb;
        view.total_llm  = total_llm;
        view.emb_dim    = emb_dim;
        view.spans      = spans;
        view.n_spans    = n_spans;
        view.pos3d      = pf_has_mrope_pos3d ? pf_pos3d : nullptr;
        view.pos3d_base = pf_has_mrope_pos3d ? pf_pos3d_base : 0;
        view.n_pos3d    = pf_has_mrope_pos3d ? pf_n_pos3d : 0;
        view.prev_delta = pf_has_mrope_pos3d ? 0 : pf_mrope_delta;
        view.prev_open  = pf_has_mrope_pos3d ? gx::vis::kInactiveOpenGrp : pf_mrope_open;
        return view;
    }
};

class SarathiTickPlanner {
public:
    static inline HybridTickPlan plan(const SarathiTickInput& in) noexcept {
        HybridTickPlan out{};
        out.pf_slot        = in.pf_slot;
        out.pf_pos0        = in.pf_done;
        out.pf_next_done   = in.pf_done;
        out.pf_body        = in.pf_body;
        out.pf_mrope_delta = in.pf_mrope_delta;
        out.pf_mrope_open  = in.pf_mrope_open;

        // Legacy separate Step 3 + Step 4 fallback when tau <= 0.
        if (in.tau <= 0) {
            out.use_hybrid      = false;
            out.legacy_fallback = true;
            out.tau             = 0;
            int32_t dec_sum = 0;
            const int32_t nd = std::clamp<int32_t>(in.n_dec, 0, kMaxHybridSlots);
            for (int32_t i = 0; i < nd && in.dec_slots != nullptr; ++i) {
                dec_sum += std::max<int32_t>(1, in.dec_slots[i].span_len);
            }
            out.n_dec_slots = (in.dec_slots != nullptr) ? nd : 0;
            out.T_dec       = dec_sum;
            return out;
        }

        const int32_t tau_eff = std::min<int32_t>(in.tau, kMaxHybridTokens);
        out.tau = tau_eff;

        // 1. Place all active decode/verify tokens (ragged spec spans) at [0 .. T_dec - 1].
        int32_t T_dec = 0;
        int32_t n_dec_used = 0;
        if (in.dec_slots != nullptr && in.n_dec > 0) {
            const int32_t nd = std::min<int32_t>(in.n_dec, kMaxHybridSlots);
            for (int32_t i = 0; i < nd; ++i) {
                const DecodeSlotInput& ds = in.dec_slots[i];
                const int32_t span = std::max<int32_t>(1, ds.span_len);
                if (T_dec + span > kMaxHybridTokens) break;
                out.dec_slot_ids[n_dec_used]   = ds.slot_id;
                out.dec_span_off[n_dec_used]   = T_dec;
                out.dec_span_len[n_dec_used]   = span;
                out.dec_slot_delta[n_dec_used] = ds.mrope_delta;
                out.dec_slot_open[n_dec_used]  = ds.mrope_open;
                if (ds.slot_id >= 0 && ds.slot_id < kMaxHybridSlots) {
                    out.slot_delta_by_id[ds.slot_id] = ds.mrope_delta;
                }
                for (int32_t k = 0; k < span; ++k) {
                    const int32_t t = T_dec + k;
                    out.tok_slot[t]          = ds.slot_id;
                    out.tok_pos[t]           = ds.pos0 + k;
                    out.tok_is_pf[t]         = 0u;
                    out.tok_dec_span_idx[t]  = n_dec_used;
                    out.tok_dec_local_off[t] = k;
                }
                T_dec += span;
                ++n_dec_used;
            }
        }
        out.n_dec_slots = n_dec_used;
        out.T_dec       = T_dec;

        // 2. Compute piggybacked prefill chunk width T_pf <= max(0, tau - T_dec).
        const int32_t pf_rem =
            (in.pf_slot >= 0 && in.pf_done >= 0 && in.pf_body > in.pf_done)
                ? (in.pf_body - in.pf_done)
                : 0;
        const int32_t tau_headroom = std::max<int32_t>(0, tau_eff - T_dec);
        const int32_t T_pf_raw     = std::min<int32_t>(pf_rem, tau_headroom);
        int32_t       T_pf         = T_pf_raw;

        // Optional ITL target yield bound: clamps prefill chunk when ongoing decodes need ITL
        // protection while strictly guaranteeing forward progress >= min(T_pf_raw, min_pf_chunk).
        if (T_pf_raw > 0 && in.itl_target_ms > 0.0f && in.ema_ms_per_tok > 0.0f) {
            const float avail_ms = std::max(0.0f, in.itl_target_ms - std::max(0.0f, in.base_decode_ms));
            const int32_t budget_tot = static_cast<int32_t>(std::floor(avail_ms / in.ema_ms_per_tok));
            const int32_t itl_pf_cap = std::max<int32_t>(0, budget_tot - T_dec);
            const int32_t min_prog   = std::min<int32_t>(T_pf_raw, std::max<int32_t>(1, in.min_pf_chunk));
            if (itl_pf_cap < T_pf_raw) {
                T_pf            = std::max<int32_t>(min_prog, itl_pf_cap);
                out.itl_clamped = (T_pf < T_pf_raw);
            }
        }

        // 3. Place prefill tokens at [T_dec .. T_hyb - 1].
        const int32_t T_hyb = T_dec + T_pf;
        for (int32_t k = 0; k < T_pf; ++k) {
            const int32_t t = T_dec + k;
            out.tok_slot[t]          = in.pf_slot;
            out.tok_pos[t]           = in.pf_done + k;
            out.tok_is_pf[t]         = 1u;
            out.tok_dec_span_idx[t]  = -1;
            out.tok_dec_local_off[t] = k;
        }
        out.T_pf         = T_pf;
        out.T_hyb        = T_hyb;
        out.pf_next_done = in.pf_done + T_pf;
        out.pf_is_final  = (T_pf > 0 && (in.pf_done + T_pf == in.pf_body));
        out.use_hybrid   = (T_hyb > 0);

        // 4. Build lm_head compaction list: ALL T_dec rows + final prefill row iff pf_is_final.
        int32_t n_lm = 0;
        for (int32_t t = 0; t < T_dec; ++t) {
            out.lm_rows[n_lm++] = t;
        }
        if (out.pf_is_final) {
            out.lm_rows[n_lm++] = T_hyb - 1;
        }
        out.n_lm               = n_lm;
        out.dead_pf_lm_skipped = (T_pf > 0) ? (T_pf - (out.pf_is_final ? 1 : 0)) : 0;

        // 5. Slice 3D M-RoPE prefill coordinates matching ContBatchVisPrefillPlan (`base_al = pf_done & ~3`).
        if (T_pf > 0 && in.pf_pos3d_body != nullptr && in.pf_pos3d_body_len > 0 && in.pf_done >= 0) {
            const int32_t base_al = in.pf_done & ~3;
            const int32_t end_pos = std::min<int32_t>(in.pf_done + T_pf, in.pf_pos3d_body_len);
            if (end_pos > base_al) {
                out.pf_pos3d           = in.pf_pos3d_body + base_al;
                out.pf_pos3d_base      = base_al;
                out.pf_n_pos3d         = end_pos - base_al;
                out.pf_has_mrope_pos3d = true;
            }
        }
        return out;
    }
};

// ---------------------------------------------------------------------------
// POD-Attention Split-CTA QSA Descriptors & Deterministic Bijective CTA Mapper
// (0 bytes added to gx::tp2::Args)
// ---------------------------------------------------------------------------
struct PodSlotKv {
    const PodHalf* kc     = nullptr;  // [kLocKvHeads, kv_cap, HD] when kv_mode == 0 (FP16)
    const PodHalf* vc     = nullptr;
    const int8_t*  k8     = nullptr;  // [kv_cap, kLocKvHeads, HD] when kv_mode == 1 (INT8)
    const int8_t*  v8     = nullptr;
    const PodHalf* ks     = nullptr;  // [kv_cap, kLocKvHeads, 4]  (4 f16 scales per 256-dim)
    const PodHalf* vs     = nullptr;
    int32_t        kv_cap = 0;
    int32_t        pad_   = 0;
};

struct PodQsaDesc {
    const float*     qg_t           = nullptr;  // [T_hyb, Spec::kQsaQLoc] (2*HD per qh: Q then gate)
    const PodSlotKv* slot_kv        = nullptr;  // [max_slots] per-slot KV base pointers for layer ql
    const int32_t*   tok_slot       = nullptr;  // [T_hyb]
    const int32_t*   tok_pos        = nullptr;  // [T_hyb]
    const int32_t*   sel_base       = nullptr;  // Optional sparse [T_hyb, sel_stride]
    const int32_t*   nsel_t         = nullptr;  // Optional sparse [T_hyb] (>0 => sparse)
    float*           dec_part       = nullptr;  // [T_dec, kLocQHeads, dec_splits, 2 + HD]
    float*           attn_o         = nullptr;  // [T_hyb, kLocQHeads, HD]
    int32_t          T_dec          = 0;
    int32_t          T_pf           = 0;
    int32_t          dec_splits     = kPodDefaultDecSplits;
    int32_t          n_dec_blks     = 0;        // T_dec * dec_splits
    int32_t          pf_blk_rows    = kPodDefaultPfBlkRows;
    int32_t          n_pf_blks      = 0;        // ceil(T_pf / pf_blk_rows)
    int32_t          kv_mode        = 0;        // 0 = FP16, 1 = INT8
    int32_t          sel_stride     = 0;
    int32_t          apply_gate     = 1;        // 1 = multiply by sigm(gate), 0 = raw attention
    int32_t          interleave_cta = 1;        // 1 = 1:1 POD decode/prefill CTA interleaving
};

// Bijective POD-Attention CTA scheduler mapping blockIdx.x in [0 .. n_dec_blks + n_pf_blks)
// to either a decode split-KV block (`is_pf == false`, `sub_blk in [0 .. n_dec_blks)`) or a
// causal prefill block (`is_pf == true`, `sub_blk in [0 .. n_pf_blks)`).
// Interleaves decode and prefill CTAs 1:1 across WGPs so memory-bound decode CTAs overlap with
// compute-bound prefill CTAs with zero atomics and zero grid barriers.
GX_V05_HD void pod_map_cta_v05(int bx, int n_dec_blks, int n_pf_blks, int interleave,
                               bool& is_pf, int& sub_blk) noexcept {
    if (!interleave || n_dec_blks <= 0 || n_pf_blks <= 0) {
        if (bx < n_dec_blks) {
            is_pf   = false;
            sub_blk = bx;
        } else {
            is_pf   = true;
            sub_blk = bx - n_dec_blks;
        }
        return;
    }
    const int m = (n_dec_blks < n_pf_blks) ? n_dec_blks : n_pf_blks;
    if (bx < (m << 1)) {
        is_pf   = ((bx & 1) != 0);
        sub_blk = bx >> 1;
    } else if (n_dec_blks > n_pf_blks) {
        is_pf   = false;
        sub_blk = m + (bx - (m << 1));
    } else {
        is_pf   = true;
        sub_blk = m + (bx - (m << 1));
    }
}

// ---------------------------------------------------------------------------
// Pure-CPU IEEE-754 Half Helpers & Reference Mirrors for Host Unit Oracles
// ---------------------------------------------------------------------------
#if !defined(__HIP_DEVICE_COMPILE__)
static inline float v05_fp16_bits_to_f32(uint16_t h) noexcept {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127u - 14u;
            while ((m & 0x0400u) == 0u) {
                m <<= 1;
                --e;
            }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

static inline uint16_t v05_f32_to_fp16_bits(float f) noexcept {
    uint32_t bits = 0u;
    std::memcpy(&bits, &f, sizeof(bits));
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = bits & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x00800000u) >> static_cast<uint32_t>(1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u);
    }
    const uint32_t rounded = mant + 0x00001000u;
    if (rounded & 0x00800000u) {
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (rounded >> 13));
}

static inline float v05_pod_half_to_f32(PodHalf h) noexcept {
#if defined(__HIPCC__)
    return __half2float(h);
#else
    return v05_fp16_bits_to_f32(h);
#endif
}

static inline PodHalf v05_f32_to_pod_half(float f) noexcept {
#if defined(__HIPCC__)
    return __float2half(f);
#else
    return v05_f32_to_fp16_bits(f);
#endif
}

static inline float v05_sigm_host(float x) noexcept {
    return 1.0f / (1.0f + std::exp(-x));
}

// Pure-CPU mirror of `k_hyb_compact_lmhead_rows_v05<Spec>` for offline verification.
template <typename Spec>
static inline void compact_lmhead_rows_cpu_ref(const float* R_hyb, float* R_lm,
                                               const int32_t* lm_rows, int32_t n_lm,
                                               int32_t T_hyb) noexcept {
    static constexpr int kD = Spec::kD;
    for (int32_t o = 0; o < n_lm; ++o) {
        const int32_t src = lm_rows[o];
        if (src < 0 || src >= T_hyb) continue;
        std::memcpy(R_lm + static_cast<size_t>(o) * static_cast<size_t>(kD),
                    R_hyb + static_cast<size_t>(src) * static_cast<size_t>(kD),
                    static_cast<size_t>(kD) * sizeof(float));
    }
}

// Pure-CPU exact mirror of `k_hyb_qsa_split_dispatch_v05<Spec>` + decode split-KV merge.
// Mirrors the exact CTA mapping (`pod_map_cta_v05`), `kPodKvTile = 64` tiling, FP32 online softmax,
// 4-query prefill micro-tiling, causal masking, sparse/dense selection, and split-KV reduction.
template <typename Spec>
static inline void pod_qsa_split_dispatch_cpu_ref(const PodQsaDesc& d) noexcept {
    static constexpr int   HD     = Spec::kQsaHeadDim;
    static constexpr float kScale = 0.0625f;  // 1 / sqrt(256)
    static_assert(HD == 256, "pod_qsa_split_dispatch_cpu_ref expects kQsaHeadDim == 256");

    auto load_kv = [&](const PodSlotKv& kv, bool is_v, int kvh, int cell, int dim) -> float {
        if (d.kv_mode == 0) {
            const PodHalf* base = is_v ? kv.vc : kv.kc;
            const size_t idx = (static_cast<size_t>(kvh) * static_cast<size_t>(kv.kv_cap) +
                                static_cast<size_t>(cell)) *
                                   static_cast<size_t>(HD) +
                               static_cast<size_t>(dim);
            return v05_pod_half_to_f32(base[idx]);
        }
        const int8_t*  qptr = is_v ? kv.v8 : kv.k8;
        const PodHalf* sptr = is_v ? kv.vs : kv.ks;
        const size_t c_off =
            static_cast<size_t>(cell) * static_cast<size_t>(Spec::kLocKvHeads) +
            static_cast<size_t>(kvh);
        const float sc = v05_pod_half_to_f32(sptr[c_off * 4u + static_cast<size_t>(dim >> 6)]);
        return sc * static_cast<float>(qptr[c_off * static_cast<size_t>(HD) + static_cast<size_t>(dim)]);
    };

    const int total_blks = d.n_dec_blks + d.n_pf_blks;
    for (int qh = 0; qh < Spec::kLocQHeads; ++qh) {
        const int kvh = (Spec::kLocKvHeads == 1) ? 0 : (qh / Spec::kGqaRatio);
        for (int bx = 0; bx < total_blks; ++bx) {
            bool is_pf = false;
            int  sub   = 0;
            pod_map_cta_v05(bx, d.n_dec_blks, d.n_pf_blks, d.interleave_cta, is_pf, sub);

            if (!is_pf) {
                // Decode split-KV CTA
                const int t  = sub / d.dec_splits;
                const int si = sub - t * d.dec_splits;
                if (t < 0 || t >= d.T_dec) continue;
                const int        sid    = d.tok_slot[t];
                const PodSlotKv& kv     = d.slot_kv[sid];
                const int        nsel   = (d.nsel_t != nullptr) ? d.nsel_t[t] : -1;
                const bool       sparse = (nsel > 0);
                const int        n      = sparse ? nsel : (d.tok_pos[t] + 1);
                const int*       sel    = sparse ? (d.sel_base + static_cast<size_t>(t) * static_cast<size_t>(d.sel_stride)) : nullptr;
                const int        span   = (n + d.dec_splits - 1) / d.dec_splits;
                const int        s0     = si * span;
                const int        s1     = std::min(n, s0 + span);
                float*           pout   = d.dec_part +
                                (static_cast<size_t>(t * Spec::kLocQHeads + qh) *
                                     static_cast<size_t>(d.dec_splits) +
                                 static_cast<size_t>(si)) *
                                    static_cast<size_t>(2 + HD);
                if (s0 >= s1) {
                    pout[0] = -1e30f;
                    pout[1] = 0.0f;
                    for (int dim = 0; dim < HD; ++dim) pout[2 + dim] = 0.0f;
                    continue;
                }
                const float* qv = d.qg_t + static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaQLoc) +
                                  static_cast<size_t>(qh) * static_cast<size_t>(2 * HD);
                float acc[HD] = {};
                float m = -1e30f;
                float l = 0.0f;
                for (int kv0 = s0; kv0 < s1; kv0 += kPodKvTile) {
                    const int cnt = std::min(kPodKvTile, s1 - kv0);
                    float scores[kPodKvTile];
                    int   cells[kPodKvTile];
                    float tmax = -1e30f;
                    for (int c = 0; c < cnt; ++c) {
                        const int cell = sparse ? sel[kv0 + c] : (kv0 + c);
                        cells[c] = cell;
                        float dot = 0.0f;
                        for (int dim = 0; dim < HD; ++dim) {
                            dot = std::fma(qv[dim], load_kv(kv, false, kvh, cell, dim), dot);
                        }
                        scores[c] = dot * kScale;
                        if (scores[c] > tmax) tmax = scores[c];
                    }
                    const bool  has_prev = (l > 0.0f);
                    const float mnew     = has_prev ? std::max(m, tmax) : tmax;
                    const float alpha    = has_prev ? std::exp(m - mnew) : 0.0f;
                    float       tsum     = 0.0f;
                    float       probs[kPodKvTile];
                    for (int c = 0; c < cnt; ++c) {
                        probs[c] = std::exp(scores[c] - mnew);
                        tsum += probs[c];
                    }
                    m = mnew;
                    l = l * alpha + tsum;
                    for (int dim = 0; dim < HD; ++dim) {
                        float a = acc[dim] * alpha;
                        for (int c = 0; c < cnt; ++c) {
                            a = std::fma(probs[c], load_kv(kv, true, kvh, cells[c], dim), a);
                        }
                        acc[dim] = a;
                    }
                }
                pout[0] = m;
                pout[1] = l;
                for (int dim = 0; dim < HD; ++dim) pout[2 + dim] = acc[dim];
            } else {
                // Causal prefill CTA (processes up to pf_blk_rows consecutive prefill rows)
                const int q_start = sub * d.pf_blk_rows;
                const int q_end   = std::min(d.T_pf, q_start + d.pf_blk_rows);
                for (int q_base = q_start; q_base < q_end; q_base += 4) {
                    const int nq = std::min(4, q_end - q_base);
                    const int row0 = d.T_dec + q_base;
                    const PodSlotKv& kv = d.slot_kv[d.tok_slot[row0]];
                    bool any_sparse = false;
                    int  qpos[4] = {-1, -1, -1, -1};
                    int  max_pos = -1;
                    for (int qi = 0; qi < nq; ++qi) {
                        const int row = row0 + qi;
                        qpos[qi] = d.tok_pos[row];
                        if (qpos[qi] > max_pos) max_pos = qpos[qi];
                        if (d.nsel_t != nullptr && d.nsel_t[row] > 0) any_sparse = true;
                    }
                    if (!any_sparse) {
                        float acc[4][HD] = {};
                        float m[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
                        float l[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        const float* qv[4] = {};
                        for (int qi = 0; qi < nq; ++qi) {
                            qv[qi] = d.qg_t + static_cast<size_t>(row0 + qi) * static_cast<size_t>(Spec::kQsaQLoc) +
                                     static_cast<size_t>(qh) * static_cast<size_t>(2 * HD);
                        }
                        for (int kv0 = 0; kv0 <= max_pos; kv0 += kPodKvTile) {
                            const int cnt = std::min(kPodKvTile, max_pos + 1 - kv0);
                            float probs[4][kPodKvTile] = {};
                            float alphas[4] = {1.0f, 1.0f, 1.0f, 1.0f};
                            for (int qi = 0; qi < nq; ++qi) {
                                float scores[kPodKvTile];
                                float tmax = -1e30f;
                                bool  any_v = false;
                                for (int c = 0; c < cnt; ++c) {
                                    const int cell = kv0 + c;
                                    if (cell <= qpos[qi]) {
                                        float dot = 0.0f;
                                        for (int dim = 0; dim < HD; ++dim) {
                                            dot = std::fma(qv[qi][dim], load_kv(kv, false, kvh, cell, dim), dot);
                                        }
                                        scores[c] = dot * kScale;
                                        if (scores[c] > tmax) tmax = scores[c];
                                        any_v = true;
                                    } else {
                                        scores[c] = -1e30f;
                                    }
                                }
                                if (any_v) {
                                    const bool  has_prev = (l[qi] > 0.0f);
                                    const float mnew     = has_prev ? std::max(m[qi], tmax) : tmax;
                                    const float alpha    = has_prev ? std::exp(m[qi] - mnew) : 0.0f;
                                    float       tsum     = 0.0f;
                                    for (int c = 0; c < cnt; ++c) {
                                        if (kv0 + c <= qpos[qi]) {
                                            probs[qi][c] = std::exp(scores[c] - mnew);
                                            tsum += probs[qi][c];
                                        } else {
                                            probs[qi][c] = 0.0f;
                                        }
                                    }
                                    m[qi]      = mnew;
                                    l[qi]      = l[qi] * alpha + tsum;
                                    alphas[qi] = alpha;
                                }
                            }
                            for (int dim = 0; dim < HD; ++dim) {
                                for (int qi = 0; qi < nq; ++qi) acc[qi][dim] *= alphas[qi];
                                for (int c = 0; c < cnt; ++c) {
                                    const float v = load_kv(kv, true, kvh, kv0 + c, dim);
                                    for (int qi = 0; qi < nq; ++qi) {
                                        acc[qi][dim] = std::fma(probs[qi][c], v, acc[qi][dim]);
                                    }
                                }
                            }
                        }
                        for (int qi = 0; qi < nq; ++qi) {
                            const int    row   = row0 + qi;
                            const float  inv_l = (l[qi] > 0.0f) ? (1.0f / l[qi]) : 0.0f;
                            float*       outp  = d.attn_o +
                                          static_cast<size_t>(row) * static_cast<size_t>(Spec::kQsaOutKLoc) +
                                          static_cast<size_t>(qh) * static_cast<size_t>(HD);
                            for (int dim = 0; dim < HD; ++dim) {
                                float val = acc[qi][dim] * inv_l;
                                if (d.apply_gate) val *= v05_sigm_host(qv[qi][HD + dim]);
                                outp[dim] = val;
                            }
                        }
                    } else {
                        for (int qi = 0; qi < nq; ++qi) {
                            const int    row    = row0 + qi;
                            const int    nsel   = (d.nsel_t != nullptr) ? d.nsel_t[row] : -1;
                            const bool   sparse = (nsel > 0);
                            const int    n      = sparse ? nsel : (d.tok_pos[row] + 1);
                            const int*   sel    = sparse ? (d.sel_base + static_cast<size_t>(row) * static_cast<size_t>(d.sel_stride)) : nullptr;
                            const float* qv     = d.qg_t + static_cast<size_t>(row) * static_cast<size_t>(Spec::kQsaQLoc) +
                                              static_cast<size_t>(qh) * static_cast<size_t>(2 * HD);
                            float acc[HD] = {};
                            float m = -1e30f;
                            float l = 0.0f;
                            for (int kv0 = 0; kv0 < n; kv0 += kPodKvTile) {
                                const int cnt = std::min(kPodKvTile, n - kv0);
                                float scores[kPodKvTile];
                                int   cells[kPodKvTile];
                                float tmax = -1e30f;
                                for (int c = 0; c < cnt; ++c) {
                                    const int cell = sparse ? sel[kv0 + c] : (kv0 + c);
                                    cells[c] = cell;
                                    float dot = 0.0f;
                                    for (int dim = 0; dim < HD; ++dim) {
                                        dot = std::fma(qv[dim], load_kv(kv, false, kvh, cell, dim), dot);
                                    }
                                    scores[c] = dot * kScale;
                                    if (scores[c] > tmax) tmax = scores[c];
                                }
                                const bool  has_prev = (l > 0.0f);
                                const float mnew     = has_prev ? std::max(m, tmax) : tmax;
                                const float alpha    = has_prev ? std::exp(m - mnew) : 0.0f;
                                float       tsum     = 0.0f;
                                float       probs[kPodKvTile];
                                for (int c = 0; c < cnt; ++c) {
                                    probs[c] = std::exp(scores[c] - mnew);
                                    tsum += probs[c];
                                }
                                m = mnew;
                                l = l * alpha + tsum;
                                for (int dim = 0; dim < HD; ++dim) {
                                    float a = acc[dim] * alpha;
                                    for (int c = 0; c < cnt; ++c) {
                                        a = std::fma(probs[c], load_kv(kv, true, kvh, cells[c], dim), a);
                                    }
                                    acc[dim] = a;
                                }
                            }
                            const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                            float*      outp  = d.attn_o +
                                         static_cast<size_t>(row) * static_cast<size_t>(Spec::kQsaOutKLoc) +
                                         static_cast<size_t>(qh) * static_cast<size_t>(HD);
                            for (int dim = 0; dim < HD; ++dim) {
                                float val = acc[dim] * inv_l;
                                if (d.apply_gate) val *= v05_sigm_host(qv[HD + dim]);
                                outp[dim] = val;
                            }
                        }
                    }
                }
            }
        }
    }

    // Merge decode split-KV partials into d.attn_o[0 .. T_dec - 1]
    for (int t = 0; t < d.T_dec; ++t) {
        for (int qh = 0; qh < Spec::kLocQHeads; ++qh) {
            const float* base = d.dec_part +
                                static_cast<size_t>(t * Spec::kLocQHeads + qh) *
                                    static_cast<size_t>(d.dec_splits) * static_cast<size_t>(2 + HD);
            float m = -1e30f;
            for (int si = 0; si < d.dec_splits; ++si) {
                const float ms = base[static_cast<size_t>(si) * static_cast<size_t>(2 + HD)];
                if (ms > m) m = ms;
            }
            float l = 0.0f;
            float acc[HD] = {};
            for (int si = 0; si < d.dec_splits; ++si) {
                const float* p  = base + static_cast<size_t>(si) * static_cast<size_t>(2 + HD);
                const float  ls = p[1];
                if (ls <= 0.0f) continue;
                const float wgt = std::exp(p[0] - m);
                l = std::fma(wgt, ls, l);
                for (int dim = 0; dim < HD; ++dim) {
                    acc[dim] = std::fma(wgt, p[2 + dim], acc[dim]);
                }
            }
            const float  inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
            const float* qv    = d.qg_t + static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaQLoc) +
                              static_cast<size_t>(qh) * static_cast<size_t>(2 * HD);
            float*       outp  = d.attn_o +
                          static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaOutKLoc) +
                          static_cast<size_t>(qh) * static_cast<size_t>(HD);
            for (int dim = 0; dim < HD; ++dim) {
                float val = acc[dim] * inv_l;
                if (d.apply_gate) val *= v05_sigm_host(qv[HD + dim]);
                outp[dim] = val;
            }
        }
    }
}

// Pure-CPU exact mirror of `k_moe_uniq_hetero_v05<Spec>` for offline verification.
template <typename Spec>
static inline void moe_uniq_hetero_cpu_ref(
    const int32_t* local_e, const int32_t* nl, int32_t T_hyb,
    const int32_t* ex_loc, int32_t hetero_min_tok, int32_t promote_cap, int32_t sidecar_avail,
    int32_t* uniq_li, int32_t* uniq_cnt, uint8_t* uniq_is_cold, uint8_t* uniq_route,
    uint64_t* uniq_tok_mask, int32_t* ucount) noexcept {
    static constexpr int kLE = Spec::kLocExp;
    int32_t cnt_tbl[kLE] = {};
    int32_t uid_tbl[kLE];
    for (int i = 0; i < kLE; ++i) uid_tbl[i] = -1;

    if (T_hyb <= 0) {
        *ucount = 0;
        return;
    }
    const int32_t T_clamped = std::min<int32_t>(T_hyb, kMaxHybridTokens);
    for (int32_t t = 0; t < T_clamped; ++t) {
        const int32_t n = std::min<int32_t>(nl[t], Spec::kTopK);
        for (int32_t j = 0; j < n; ++j) {
            const int32_t li = tp_local_expert_v05<Spec>(local_e[t * Spec::kTopK + j]);
            if (li >= 0 && li < kLE) {
                cnt_tbl[li] += 1;
            }
        }
    }

    int32_t u = 0;
    int32_t n_elig = 0;
    int32_t max_elig_cnt = 0;
    for (int32_t li = 0; li < kLE; ++li) {
        const int32_t c = cnt_tbl[li];
        if (c <= 0) continue;
        uid_tbl[li]      = u;
        uniq_li[u]       = li;
        uniq_cnt[u]      = c;
        const uint8_t cold = (ex_loc != nullptr && ex_loc[li] < 0) ? 1u : 0u;
        uniq_is_cold[u]  = cold;
        if (!cold) {
            uniq_route[u] = kRouteGpuResident;
        } else if (!sidecar_avail) {
            uniq_route[u] = kRouteGpuPromote;
        } else if (c < hetero_min_tok) {
            uniq_route[u] = kRouteAsyncSidecar;
        } else {
            uniq_route[u] = kRouteGpuPromote;
            ++n_elig;
            if (c > max_elig_cnt) max_elig_cnt = c;
        }
        ++u;
    }
    *ucount = u;

    // Enforce bounded promote_cap strictly in (cnt DESC, li ASC) priority order.
    if (sidecar_avail && promote_cap >= 0 && n_elig > promote_cap) {
        if (promote_cap == 0) {
            for (int32_t i = 0; i < u; ++i) {
                if (uniq_is_cold[i] && uniq_route[i] == kRouteGpuPromote) {
                    uniq_route[i] = kRouteAsyncSidecar;
                }
            }
        } else {
            int32_t lo = hetero_min_tok;
            int32_t hi = max_elig_cnt;
            while (lo < hi) {
                const int32_t mid = (lo + hi) >> 1;
                int32_t gt = 0;
                for (int32_t i = 0; i < u; ++i) {
                    if (uniq_is_cold[i] && uniq_cnt[i] >= hetero_min_tok && uniq_cnt[i] > mid) {
                        ++gt;
                    }
                }
                if (gt > promote_cap) lo = mid + 1;
                else hi = mid;
            }
            const int32_t thr = lo;
            int32_t gt_cnt = 0;
            for (int32_t i = 0; i < u; ++i) {
                if (uniq_is_cold[i] && uniq_cnt[i] >= hetero_min_tok && uniq_cnt[i] > thr) {
                    ++gt_cnt;
                }
            }
            int32_t rem = promote_cap - gt_cnt;
            for (int32_t i = 0; i < u; ++i) {
                if (!uniq_is_cold[i] || uniq_cnt[i] < hetero_min_tok) continue;
                if (uniq_cnt[i] > thr) {
                    uniq_route[i] = kRouteGpuPromote;
                } else if (uniq_cnt[i] == thr && rem > 0) {
                    uniq_route[i] = kRouteGpuPromote;
                    --rem;
                } else {
                    uniq_route[i] = kRouteAsyncSidecar;
                }
            }
        }
    }

    if (uniq_tok_mask != nullptr) {
        std::memset(uniq_tok_mask, 0,
                    static_cast<size_t>(u) * static_cast<size_t>(kHybridMaskWords) * sizeof(uint64_t));
        for (int32_t t = 0; t < T_clamped; ++t) {
            const int32_t n = std::min<int32_t>(nl[t], Spec::kTopK);
            for (int32_t j = 0; j < n; ++j) {
                const int32_t li = tp_local_expert_v05<Spec>(local_e[t * Spec::kTopK + j]);
                if (li >= 0 && li < kLE) {
                    const int32_t ui = uid_tbl[li];
                    if (ui >= 0) {
                        uniq_tok_mask[static_cast<size_t>(ui) * static_cast<size_t>(kHybridMaskWords) +
                                      static_cast<size_t>(t >> 6)] |= (1ULL << static_cast<unsigned>(t & 63));
                    }
                }
            }
        }
    }
}
#endif  // !defined(__HIP_DEVICE_COMPILE__)

// ===========================================================================
// HIP Device Kernels (`gfx1100` Wave32, 0 spills, 0 priv, 0 grid barriers,
// 0 AMDGPUPromoteAlloca, LDS <= 32768 B, GX_KACQ() on every kernel)
// ===========================================================================
#if defined(__HIPCC__)

__device__ __forceinline__ float v05_sigm_dev(float x) noexcept {
    return 1.0f / (1.0f + __expf(-x));
}

// ---------------------------------------------------------------------------
// Kernel 1: `k_hyb_compact_lmhead_rows_v05<Spec>`
//   Float4-vectorized gather of `n_lm` selected rows [0..n_lm-1] from
//   R_hyb[T_hyb, kD] -> R_lm[n_lm, kD] (0 LDS, 0 spills, 0 priv).
//   Grid: dim3((Spec::kD / 4 + 255) / 256, n_lm, 1), Block: 256.
// ---------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_hyb_compact_lmhead_rows_v05(const float* __restrict__ R_hyb,
                              float* __restrict__ R_lm,
                              const int32_t* __restrict__ lm_rows,
                              int32_t n_lm,
                              int32_t T_hyb) {
    GX_KACQ();
    static_assert((Spec::kD & 3) == 0, "k_hyb_compact_lmhead_rows_v05 requires Spec::kD % 4 == 0");
    constexpr int kD4 = Spec::kD >> 2;
    const int row_out = static_cast<int>(blockIdx.y);
    if (row_out >= n_lm) return;
    const int src_row = lm_rows[row_out];
    if (static_cast<unsigned>(src_row) >= static_cast<unsigned>(T_hyb)) return;

    const float4* src4 = reinterpret_cast<const float4*>(
        R_hyb + static_cast<size_t>(src_row) * static_cast<size_t>(Spec::kD));
    float4* dst4 = reinterpret_cast<float4*>(
        R_lm + static_cast<size_t>(row_out) * static_cast<size_t>(Spec::kD));

    const int stride = static_cast<int>(gridDim.x) * 256;
    for (int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
         i < kD4; i += stride) {
        dst4[i] = src4[i];
    }
}

// Device helper: load K or V element (FP16 kv_mode == 0 or INT8 kv_mode == 1)
template <typename Spec>
__device__ __forceinline__ float v05_load_kv_elem(const PodSlotKv& kv, int kv_mode, bool is_v,
                                                  int kvh, int cell, int dim) noexcept {
    static constexpr int HD = Spec::kQsaHeadDim;
    if (kv_mode == 0) {
        const __half* base = is_v ? kv.vc : kv.kc;
        const size_t idx = (static_cast<size_t>(kvh) * static_cast<size_t>(kv.kv_cap) +
                            static_cast<size_t>(cell)) *
                               static_cast<size_t>(HD) +
                           static_cast<size_t>(dim);
        return __half2float(base[idx]);
    }
    const int8_t* qptr = is_v ? kv.v8 : kv.k8;
    const __half* sptr = is_v ? kv.vs : kv.ks;
    const size_t c_off =
        static_cast<size_t>(cell) * static_cast<size_t>(Spec::kLocKvHeads) +
        static_cast<size_t>(kvh);
    const float sc = __half2float(sptr[c_off * 4u + static_cast<size_t>(dim >> 6)]);
    return sc * static_cast<float>(qptr[c_off * static_cast<size_t>(HD) + static_cast<size_t>(dim)]);
}

// ---------------------------------------------------------------------------
// Kernel 2: `k_hyb_qsa_split_dispatch_v05<Spec>`
//   POD-Attention single-launch split-CTA QSA:
//     - blockIdx.x covers BOTH `n_dec_blks` decode split-KV CTAs for [0..T_dec-1]
//       AND `n_pf_blks` causal prefill CTAs for [T_dec..T_hyb-1] via bijective
//       `pod_map_cta_v05` interleaving.
//     - blockIdx.y = qh in [0 .. Spec::kLocQHeads - 1].
//     - Dedicated separate `w_max[8]` and `w_sum[8]` LDS buffers.
//     - Exact FP32 online softmax, zero dynamic register-array indexing
//       (0 AMDGPUPromoteAlloca), 0 VGPR spills, 0 priv, ~5.5 KiB LDS (<= 32768 B).
//   Grid: dim3(n_dec_blks + n_pf_blks, Spec::kLocQHeads, 1), Block: 256.
// ---------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 2)
k_hyb_qsa_split_dispatch_v05(PodQsaDesc d) {
    GX_KACQ();
    static constexpr int   HD     = Spec::kQsaHeadDim;
    static constexpr float kScale = 0.0625f;
    static_assert(HD == 256, "k_hyb_qsa_split_dispatch_v05 expects Spec::kQsaHeadDim == 256");

    const int bx   = static_cast<int>(blockIdx.x);
    const int qh   = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    if (qh >= Spec::kLocQHeads || bx >= (d.n_dec_blks + d.n_pf_blks)) return;

    const int kvh = (Spec::kLocKvHeads == 1) ? 0 : (qh / Spec::kGqaRatio);

    // Total static LDS = 4096 + 1024 + 256 + 32 + 32 + 16 + 16 = 5,472 B (<= 32768 B)
    __shared__ __align__(16) float s_q4[4][HD];         // 4096 B
    __shared__ __align__(16) float s_p4[4][kPodKvTile]; // 1024 B
    __shared__ int                 s_cells[kPodKvTile]; //  256 B
    __shared__ float               w_max[8];            //   32 B (separate live softmax max LDS)
    __shared__ float               w_sum[8];            //   32 B (separate live softmax sum LDS)
    __shared__ float               s_alpha4[4];         //   16 B
    __shared__ int                 s_qpos[4];           //   16 B

    bool is_pf   = false;
    int  sub_blk = 0;
    pod_map_cta_v05(bx, d.n_dec_blks, d.n_pf_blks, d.interleave_cta, is_pf, sub_blk);

    if (!is_pf) {
        // ===================================================================
        // Branch A: Decode Split-KV CTA for [0 .. T_dec - 1]
        // ===================================================================
        if (d.dec_splits <= 0) return;
        const int t  = sub_blk / d.dec_splits;
        const int si = sub_blk - t * d.dec_splits;
        if (t >= d.T_dec) return;

        const int        sid    = d.tok_slot[t];
        const PodSlotKv  kv     = d.slot_kv[sid];
        const int        nsel   = (d.nsel_t != nullptr) ? d.nsel_t[t] : -1;
        const bool       sparse = (nsel > 0);
        const int        n      = sparse ? nsel : (d.tok_pos[t] + 1);
        const int*       sel    = sparse ? (d.sel_base + static_cast<size_t>(t) * static_cast<size_t>(d.sel_stride)) : nullptr;
        const int        span   = (n + d.dec_splits - 1) / d.dec_splits;
        const int        s0     = si * span;
        const int        s1     = (s0 + span < n) ? (s0 + span) : n;

        float* pout = d.dec_part +
                      (static_cast<size_t>(t * Spec::kLocQHeads + qh) *
                           static_cast<size_t>(d.dec_splits) +
                       static_cast<size_t>(si)) *
                          static_cast<size_t>(2 + HD);

        if (s0 >= s1) {
            if (tid == 0) {
                pout[0] = -1e30f;
                pout[1] = 0.0f;
            }
            pout[2 + tid] = 0.0f;
            return;
        }

        const float* qv = d.qg_t + static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaQLoc) +
                          static_cast<size_t>(qh) * static_cast<size_t>(2 * HD);
        s_q4[0][tid] = qv[tid];
        if (tid == 0) {
            w_max[0] = -1e30f;
            w_sum[0] = 0.0f;
        }
        float acc = 0.0f;
        __syncthreads();

        for (int kv0 = s0; kv0 < s1; kv0 += kPodKvTile) {
            const int cnt = (s1 - kv0 < kPodKvTile) ? (s1 - kv0) : kPodKvTile;
            if (tid < cnt) {
                s_cells[tid] = sparse ? sel[kv0 + tid] : (kv0 + tid);
            }
            __syncthreads();

            // 8 waves compute QK^T across up to 64 KV cells (8 steps of 8 cells)
            for (int step = 0; step < 8; ++step) {
                const int c = (step << 3) + wid;
                if (c < cnt) {
                    const int cell = s_cells[c];
                    const float k0 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +   0);
                    const float k1 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  32);
                    const float k2 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  64);
                    const float k3 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  96);
                    const float k4 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 128);
                    const float k5 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 160);
                    const float k6 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 192);
                    const float k7 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 224);

                    float dot = 0.0f;
                    dot = fmaf(s_q4[0][lane +   0], k0, dot);
                    dot = fmaf(s_q4[0][lane +  32], k1, dot);
                    dot = fmaf(s_q4[0][lane +  64], k2, dot);
                    dot = fmaf(s_q4[0][lane +  96], k3, dot);
                    dot = fmaf(s_q4[0][lane + 128], k4, dot);
                    dot = fmaf(s_q4[0][lane + 160], k5, dot);
                    dot = fmaf(s_q4[0][lane + 192], k6, dot);
                    dot = fmaf(s_q4[0][lane + 224], k7, dot);

#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        dot += __shfl_down(dot, off);
                    }
                    if (lane == 0) {
                        s_p4[0][c] = dot * kScale;
                    }
                }
            }
            __syncthreads();

            // Exact FP32 online softmax via dedicated separate w_max[0] / w_sum[0] LDS
            if (wid == 0) {
                const int   ca = lane;
                const int   cb = lane + 32;
                const bool  va = (ca < cnt);
                const bool  vb = (cb < cnt);
                const float sa = va ? s_p4[0][ca] : -1e30f;
                const float sb = vb ? s_p4[0][cb] : -1e30f;
                float tmax = fmaxf(sa, sb);
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tmax = fmaxf(tmax, __shfl_xor(tmax, off));
                }
                const bool  has_prev = (w_sum[0] > 0.0f);
                const float mold     = w_max[0];
                const float mnew     = has_prev ? fmaxf(mold, tmax) : tmax;
                const float alpha    = has_prev ? __expf(mold - mnew) : 0.0f;
                const float pa       = va ? __expf(sa - mnew) : 0.0f;
                const float pb       = vb ? __expf(sb - mnew) : 0.0f;
                float tsum = pa + pb;
#pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    tsum += __shfl_xor(tsum, off);
                }
                s_p4[0][ca] = pa;
                s_p4[0][cb] = pb;
                if (lane == 0) {
                    w_max[0]    = mnew;
                    w_sum[0]    = w_sum[0] * alpha + tsum;
                    s_alpha4[0] = alpha;
                }
            }
            __syncthreads();

            acc *= s_alpha4[0];
            for (int c = 0; c < cnt; ++c) {
                const float v = v05_load_kv_elem<Spec>(kv, d.kv_mode, true, kvh, s_cells[c], tid);
                acc = fmaf(s_p4[0][c], v, acc);
            }
            __syncthreads();
        }

        if (tid == 0) {
            pout[0] = w_max[0];
            pout[1] = w_sum[0];
        }
        pout[2 + tid] = acc;

        // Zero-overhead direct writeback when dec_splits == 1 and attn_o is bound
        if (d.dec_splits == 1 && d.attn_o != nullptr) {
            const float inv_l = (w_sum[0] > 0.0f) ? (1.0f / w_sum[0]) : 0.0f;
            float val = acc * inv_l;
            if (d.apply_gate) val *= v05_sigm_dev(qv[HD + tid]);
            d.attn_o[static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaOutKLoc) +
                     static_cast<size_t>(qh) * static_cast<size_t>(HD) + static_cast<size_t>(tid)] = val;
        }
        return;
    }

    // =======================================================================
    // Branch B: Causal Prefill CTA for [T_dec .. T_hyb - 1]
    //   Processes up to `pf_blk_rows` consecutive prefill rows in 4-query
    //   micro-tiles (4x K/V DRAM reuse in scalar registers, 0 spills).
    // =======================================================================
    if (d.pf_blk_rows <= 0) return;
    const int q_start = sub_blk * d.pf_blk_rows;
    const int q_end   = (q_start + d.pf_blk_rows < d.T_pf) ? (q_start + d.pf_blk_rows) : d.T_pf;
    if (q_start >= q_end) return;

    const PodSlotKv kv = d.slot_kv[d.tok_slot[d.T_dec + q_start]];

    for (int q_base = q_start; q_base < q_end; q_base += 4) {
        const int nq   = (q_end - q_base < 4) ? (q_end - q_base) : 4;
        const int row0 = d.T_dec + q_base;

        bool any_sparse = false;
        int  qpos0 = -1, qpos1 = -1, qpos2 = -1, qpos3 = -1;
        if (nq > 0) {
            qpos0 = d.tok_pos[row0 + 0];
            if (d.nsel_t != nullptr && d.nsel_t[row0 + 0] > 0) any_sparse = true;
        }
        if (nq > 1) {
            qpos1 = d.tok_pos[row0 + 1];
            if (d.nsel_t != nullptr && d.nsel_t[row0 + 1] > 0) any_sparse = true;
        }
        if (nq > 2) {
            qpos2 = d.tok_pos[row0 + 2];
            if (d.nsel_t != nullptr && d.nsel_t[row0 + 2] > 0) any_sparse = true;
        }
        if (nq > 3) {
            qpos3 = d.tok_pos[row0 + 3];
            if (d.nsel_t != nullptr && d.nsel_t[row0 + 3] > 0) any_sparse = true;
        }

        if (!any_sparse) {
            const int max_pos = max(max(qpos0, qpos1), max(qpos2, qpos3));
            if (nq > 0) {
                s_q4[0][tid] = d.qg_t[static_cast<size_t>(row0 + 0) * static_cast<size_t>(Spec::kQsaQLoc) +
                                      static_cast<size_t>(qh) * static_cast<size_t>(2 * HD) + static_cast<size_t>(tid)];
            }
            if (nq > 1) {
                s_q4[1][tid] = d.qg_t[static_cast<size_t>(row0 + 1) * static_cast<size_t>(Spec::kQsaQLoc) +
                                      static_cast<size_t>(qh) * static_cast<size_t>(2 * HD) + static_cast<size_t>(tid)];
            }
            if (nq > 2) {
                s_q4[2][tid] = d.qg_t[static_cast<size_t>(row0 + 2) * static_cast<size_t>(Spec::kQsaQLoc) +
                                      static_cast<size_t>(qh) * static_cast<size_t>(2 * HD) + static_cast<size_t>(tid)];
            }
            if (nq > 3) {
                s_q4[3][tid] = d.qg_t[static_cast<size_t>(row0 + 3) * static_cast<size_t>(Spec::kQsaQLoc) +
                                      static_cast<size_t>(qh) * static_cast<size_t>(2 * HD) + static_cast<size_t>(tid)];
            }
            if (tid == 0) {
                s_qpos[0] = qpos0; s_qpos[1] = qpos1; s_qpos[2] = qpos2; s_qpos[3] = qpos3;
                w_max[0] = -1e30f; w_max[1] = -1e30f; w_max[2] = -1e30f; w_max[3] = -1e30f;
                w_sum[0] = 0.0f;   w_sum[1] = 0.0f;   w_sum[2] = 0.0f;   w_sum[3] = 0.0f;
                s_alpha4[0] = 1.0f; s_alpha4[1] = 1.0f; s_alpha4[2] = 1.0f; s_alpha4[3] = 1.0f;
            }
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            __syncthreads();

            for (int kv0 = 0; kv0 <= max_pos; kv0 += kPodKvTile) {
                const int cnt = (max_pos + 1 - kv0 < kPodKvTile) ? (max_pos + 1 - kv0) : kPodKvTile;

                // QK^T: load K once per cell into 8 scalar VGPRs, dot against all nq queries
                for (int step = 0; step < 8; ++step) {
                    const int c = (step << 3) + wid;
                    if (c < cnt) {
                        const int cell = kv0 + c;
                        const float k0 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +   0);
                        const float k1 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  32);
                        const float k2 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  64);
                        const float k3 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  96);
                        const float k4 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 128);
                        const float k5 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 160);
                        const float k6 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 192);
                        const float k7 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 224);

                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        if (nq > 0) {
                            d0 = fmaf(s_q4[0][lane +   0], k0, d0);
                            d0 = fmaf(s_q4[0][lane +  32], k1, d0);
                            d0 = fmaf(s_q4[0][lane +  64], k2, d0);
                            d0 = fmaf(s_q4[0][lane +  96], k3, d0);
                            d0 = fmaf(s_q4[0][lane + 128], k4, d0);
                            d0 = fmaf(s_q4[0][lane + 160], k5, d0);
                            d0 = fmaf(s_q4[0][lane + 192], k6, d0);
                            d0 = fmaf(s_q4[0][lane + 224], k7, d0);
                        }
                        if (nq > 1) {
                            d1 = fmaf(s_q4[1][lane +   0], k0, d1);
                            d1 = fmaf(s_q4[1][lane +  32], k1, d1);
                            d1 = fmaf(s_q4[1][lane +  64], k2, d1);
                            d1 = fmaf(s_q4[1][lane +  96], k3, d1);
                            d1 = fmaf(s_q4[1][lane + 128], k4, d1);
                            d1 = fmaf(s_q4[1][lane + 160], k5, d1);
                            d1 = fmaf(s_q4[1][lane + 192], k6, d1);
                            d1 = fmaf(s_q4[1][lane + 224], k7, d1);
                        }
                        if (nq > 2) {
                            d2 = fmaf(s_q4[2][lane +   0], k0, d2);
                            d2 = fmaf(s_q4[2][lane +  32], k1, d2);
                            d2 = fmaf(s_q4[2][lane +  64], k2, d2);
                            d2 = fmaf(s_q4[2][lane +  96], k3, d2);
                            d2 = fmaf(s_q4[2][lane + 128], k4, d2);
                            d2 = fmaf(s_q4[2][lane + 160], k5, d2);
                            d2 = fmaf(s_q4[2][lane + 192], k6, d2);
                            d2 = fmaf(s_q4[2][lane + 224], k7, d2);
                        }
                        if (nq > 3) {
                            d3 = fmaf(s_q4[3][lane +   0], k0, d3);
                            d3 = fmaf(s_q4[3][lane +  32], k1, d3);
                            d3 = fmaf(s_q4[3][lane +  64], k2, d3);
                            d3 = fmaf(s_q4[3][lane +  96], k3, d3);
                            d3 = fmaf(s_q4[3][lane + 128], k4, d3);
                            d3 = fmaf(s_q4[3][lane + 160], k5, d3);
                            d3 = fmaf(s_q4[3][lane + 192], k6, d3);
                            d3 = fmaf(s_q4[3][lane + 224], k7, d3);
                        }
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) {
                            d0 += __shfl_down(d0, off);
                            d1 += __shfl_down(d1, off);
                            d2 += __shfl_down(d2, off);
                            d3 += __shfl_down(d3, off);
                        }
                        if (lane == 0) {
                            s_p4[0][c] = (nq > 0 && cell <= qpos0) ? (d0 * kScale) : -1e30f;
                            s_p4[1][c] = (nq > 1 && cell <= qpos1) ? (d1 * kScale) : -1e30f;
                            s_p4[2][c] = (nq > 2 && cell <= qpos2) ? (d2 * kScale) : -1e30f;
                            s_p4[3][c] = (nq > 3 && cell <= qpos3) ? (d3 * kScale) : -1e30f;
                        }
                    }
                }
                __syncthreads();

                // Parallel 4-wave exact FP32 online softmax (1 wave per query, separate w_max/w_sum)
                if (wid < nq) {
                    const int   qpos_w = s_qpos[wid];
                    const int   ca     = lane;
                    const int   cb     = lane + 32;
                    const bool  va     = (ca < cnt) && ((kv0 + ca) <= qpos_w);
                    const bool  vb     = (cb < cnt) && ((kv0 + cb) <= qpos_w);
                    const float sa     = va ? s_p4[wid][ca] : -1e30f;
                    const float sb     = vb ? s_p4[wid][cb] : -1e30f;
                    float tmax = fmaxf(sa, sb);
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        tmax = fmaxf(tmax, __shfl_xor(tmax, off));
                    }
                    const bool  tile_valid = (tmax > -1e29f);
                    const bool  has_prev   = (w_sum[wid] > 0.0f);
                    const float mold       = w_max[wid];
                    float mnew  = mold;
                    float alpha = 1.0f;
                    float pa    = 0.0f;
                    float pb    = 0.0f;
                    if (tile_valid) {
                        mnew  = has_prev ? fmaxf(mold, tmax) : tmax;
                        alpha = has_prev ? __expf(mold - mnew) : 0.0f;
                        pa    = va ? __expf(sa - mnew) : 0.0f;
                        pb    = vb ? __expf(sb - mnew) : 0.0f;
                    }
                    float tsum = pa + pb;
#pragma unroll
                    for (int off = 16; off > 0; off >>= 1) {
                        tsum += __shfl_xor(tsum, off);
                    }
                    s_p4[wid][ca] = pa;
                    s_p4[wid][cb] = pb;
                    if (lane == 0) {
                        w_max[wid]    = mnew;
                        w_sum[wid]    = tile_valid ? (w_sum[wid] * alpha + tsum) : w_sum[wid];
                        s_alpha4[wid] = alpha;
                    }
                }
                __syncthreads();

                acc0 *= s_alpha4[0];
                acc1 *= s_alpha4[1];
                acc2 *= s_alpha4[2];
                acc3 *= s_alpha4[3];

                for (int c = 0; c < cnt; ++c) {
                    const float v = v05_load_kv_elem<Spec>(kv, d.kv_mode, true, kvh, kv0 + c, tid);
                    if (nq > 0) acc0 = fmaf(s_p4[0][c], v, acc0);
                    if (nq > 1) acc1 = fmaf(s_p4[1][c], v, acc1);
                    if (nq > 2) acc2 = fmaf(s_p4[2][c], v, acc2);
                    if (nq > 3) acc3 = fmaf(s_p4[3][c], v, acc3);
                }
                __syncthreads();
            }

            // Write normalized (+ optional sigmoid-gated) outputs for the micro-tile
            auto write_pf_out = [&](int qi, float acc_val) {
                const int    row   = row0 + qi;
                const float  inv_l = (w_sum[qi] > 0.0f) ? (1.0f / w_sum[qi]) : 0.0f;
                float val = acc_val * inv_l;
                if (d.apply_gate) {
                    const float g = d.qg_t[static_cast<size_t>(row) * static_cast<size_t>(Spec::kQsaQLoc) +
                                           static_cast<size_t>(qh) * static_cast<size_t>(2 * HD) +
                                           static_cast<size_t>(HD + tid)];
                    val *= v05_sigm_dev(g);
                }
                d.attn_o[static_cast<size_t>(row) * static_cast<size_t>(Spec::kQsaOutKLoc) +
                         static_cast<size_t>(qh) * static_cast<size_t>(HD) + static_cast<size_t>(tid)] = val;
            };
            if (nq > 0) write_pf_out(0, acc0);
            if (nq > 1) write_pf_out(1, acc1);
            if (nq > 2) write_pf_out(2, acc2);
            if (nq > 3) write_pf_out(3, acc3);
        } else {
            // Sparse prefill fallback: process each row in the micro-tile over its exact sel[] list
            for (int qi = 0; qi < nq; ++qi) {
                const int    row    = row0 + qi;
                const int    nsel   = (d.nsel_t != nullptr) ? d.nsel_t[row] : -1;
                const bool   sparse = (nsel > 0);
                const int    n      = sparse ? nsel : (d.tok_pos[row] + 1);
                const int*   sel    = sparse ? (d.sel_base + static_cast<size_t>(row) * static_cast<size_t>(d.sel_stride)) : nullptr;
                const float* qv     = d.qg_t + static_cast<size_t>(row) * static_cast<size_t>(Spec::kQsaQLoc) +
                                  static_cast<size_t>(qh) * static_cast<size_t>(2 * HD);
                s_q4[0][tid] = qv[tid];
                if (tid == 0) {
                    w_max[0] = -1e30f;
                    w_sum[0] = 0.0f;
                }
                float acc = 0.0f;
                __syncthreads();

                for (int kv0 = 0; kv0 < n; kv0 += kPodKvTile) {
                    const int cnt = (n - kv0 < kPodKvTile) ? (n - kv0) : kPodKvTile;
                    if (tid < cnt) s_cells[tid] = sparse ? sel[kv0 + tid] : (kv0 + tid);
                    __syncthreads();

                    for (int step = 0; step < 8; ++step) {
                        const int c = (step << 3) + wid;
                        if (c < cnt) {
                            const int cell = s_cells[c];
                            const float k0 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +   0);
                            const float k1 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  32);
                            const float k2 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  64);
                            const float k3 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane +  96);
                            const float k4 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 128);
                            const float k5 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 160);
                            const float k6 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 192);
                            const float k7 = v05_load_kv_elem<Spec>(kv, d.kv_mode, false, kvh, cell, lane + 224);
                            float dot = 0.0f;
                            dot = fmaf(s_q4[0][lane +   0], k0, dot);
                            dot = fmaf(s_q4[0][lane +  32], k1, dot);
                            dot = fmaf(s_q4[0][lane +  64], k2, dot);
                            dot = fmaf(s_q4[0][lane +  96], k3, dot);
                            dot = fmaf(s_q4[0][lane + 128], k4, dot);
                            dot = fmaf(s_q4[0][lane + 160], k5, dot);
                            dot = fmaf(s_q4[0][lane + 192], k6, dot);
                            dot = fmaf(s_q4[0][lane + 224], k7, dot);
#pragma unroll
                            for (int off = 16; off > 0; off >>= 1) dot += __shfl_down(dot, off);
                            if (lane == 0) s_p4[0][c] = dot * kScale;
                        }
                    }
                    __syncthreads();

                    if (wid == 0) {
                        const int   ca = lane;
                        const int   cb = lane + 32;
                        const bool  va = (ca < cnt);
                        const bool  vb = (cb < cnt);
                        const float sa = va ? s_p4[0][ca] : -1e30f;
                        const float sb = vb ? s_p4[0][cb] : -1e30f;
                        float tmax = fmaxf(sa, sb);
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) tmax = fmaxf(tmax, __shfl_xor(tmax, off));
                        const bool  has_prev = (w_sum[0] > 0.0f);
                        const float mold     = w_max[0];
                        const float mnew     = has_prev ? fmaxf(mold, tmax) : tmax;
                        const float alpha    = has_prev ? __expf(mold - mnew) : 0.0f;
                        const float pa       = va ? __expf(sa - mnew) : 0.0f;
                        const float pb       = vb ? __expf(sb - mnew) : 0.0f;
                        float tsum = pa + pb;
#pragma unroll
                        for (int off = 16; off > 0; off >>= 1) tsum += __shfl_xor(tsum, off);
                        s_p4[0][ca] = pa;
                        s_p4[0][cb] = pb;
                        if (lane == 0) {
                            w_max[0]    = mnew;
                            w_sum[0]    = w_sum[0] * alpha + tsum;
                            s_alpha4[0] = alpha;
                        }
                    }
                    __syncthreads();

                    acc *= s_alpha4[0];
                    for (int c = 0; c < cnt; ++c) {
                        const float v = v05_load_kv_elem<Spec>(kv, d.kv_mode, true, kvh, s_cells[c], tid);
                        acc = fmaf(s_p4[0][c], v, acc);
                    }
                    __syncthreads();
                }

                const float inv_l = (w_sum[0] > 0.0f) ? (1.0f / w_sum[0]) : 0.0f;
                float val = acc * inv_l;
                if (d.apply_gate) val *= v05_sigm_dev(qv[HD + tid]);
                d.attn_o[static_cast<size_t>(row) * static_cast<size_t>(Spec::kQsaOutKLoc) +
                         static_cast<size_t>(qh) * static_cast<size_t>(HD) + static_cast<size_t>(tid)] = val;
            }
        }
    }
}

// Companion lightweight merge kernel for `k_hyb_qsa_split_dispatch_v05<Spec>` when dec_splits > 1.
// Grid: dim3(Spec::kLocQHeads, T_dec, 1), Block: 256 (0 LDS, 0 spills, 0 priv).
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_hyb_qsa_merge_dec_v05(const float* __restrict__ dec_part,
                        const float* __restrict__ qg_t,
                        float* __restrict__ attn_o,
                        int32_t dec_splits,
                        int32_t apply_gate) {
    GX_KACQ();
    static constexpr int HD = Spec::kQsaHeadDim;
    const int qh  = static_cast<int>(blockIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    const int dim = static_cast<int>(threadIdx.x);
    if (dec_splits <= 0 || qh >= Spec::kLocQHeads || dim >= HD) return;

    const float* base = dec_part +
                        static_cast<size_t>(t * Spec::kLocQHeads + qh) *
                            static_cast<size_t>(dec_splits) * static_cast<size_t>(2 + HD);
    float m = -1e30f;
    for (int s = 0; s < dec_splits; ++s) {
        m = fmaxf(m, base[static_cast<size_t>(s) * static_cast<size_t>(2 + HD)]);
    }
    float acc = 0.0f;
    float l   = 0.0f;
    for (int s = 0; s < dec_splits; ++s) {
        const float* p  = base + static_cast<size_t>(s) * static_cast<size_t>(2 + HD);
        const float  ls = p[1];
        if (ls <= 0.0f) continue;
        const float wgt = __expf(p[0] - m);
        l   = fmaf(wgt, ls, l);
        acc = fmaf(wgt, p[2 + dim], acc);
    }
    const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
    float val = acc * inv_l;
    if (apply_gate) {
        const float g = qg_t[static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaQLoc) +
                             static_cast<size_t>(qh) * static_cast<size_t>(2 * HD) +
                             static_cast<size_t>(HD + dim)];
        val *= v05_sigm_dev(g);
    }
    attn_o[static_cast<size_t>(t) * static_cast<size_t>(Spec::kQsaOutKLoc) +
           static_cast<size_t>(qh) * static_cast<size_t>(HD) + static_cast<size_t>(dim)] = val;
}

// ---------------------------------------------------------------------------
// Kernel 3: `k_moe_uniq_hetero_v05<Spec>`
//   Arbitrary-width (T_hyb <= 512) unique local-expert deduplication + exact
//   token hit count `cnt` using TP=1/TP=2-safe `tp_local_expert_v05<Spec>()`,
//   plus per-expert `is_cold`, `route_class` (`kRouteGpuResident`,
//   `kRouteGpuPromote`, `kRouteAsyncSidecar`), and optional 512-bit token mask.
//   Grid: 1 block, Block: 256 threads (0 spills, 0 priv, <= 4.1 KiB LDS).
// ---------------------------------------------------------------------------
template <typename Spec>
__global__ void __launch_bounds__(256, 4)
k_moe_uniq_hetero_v05(const int32_t* __restrict__ local_e,
                      const int32_t* __restrict__ nl,
                      int32_t T_hyb,
                      const int32_t* __restrict__ ex_loc,
                      int32_t hetero_min_tok,
                      int32_t promote_cap,
                      int32_t sidecar_avail,
                      int32_t* __restrict__ uniq_li,
                      int32_t* __restrict__ uniq_cnt,
                      uint8_t* __restrict__ uniq_is_cold,
                      uint8_t* __restrict__ uniq_route,
                      uint64_t* __restrict__ uniq_tok_mask,
                      int32_t* __restrict__ ucount) {
    GX_KACQ();
    static constexpr int kLE = Spec::kLocExp;
    static_assert(kLE > 0 && kLE <= 512, "k_moe_uniq_hetero_v05 expects 0 < Spec::kLocExp <= 512");

    // Static LDS <= 4,096 B (kLE=512 -> 2048 + 2048 = 4096 B <= 32768 B)
    __shared__ int32_t sh_cnt[kLE];
    __shared__ int32_t sh_uid[kLE];
    __shared__ int32_t sh_ucount;

    const int tid = static_cast<int>(threadIdx.x);
    if (T_hyb <= 0) {
        if (tid == 0) *ucount = 0;
        return;
    }
    const int T_eff = (T_hyb < kMaxHybridTokens) ? T_hyb : kMaxHybridTokens;

    for (int li = tid; li < kLE; li += 256) {
        sh_cnt[li] = 0;
        sh_uid[li] = -1;
    }
    __syncthreads();

    const int tot = T_eff * Spec::kTopK;
    for (int idx = tid; idx < tot; idx += 256) {
        const int t = idx / Spec::kTopK;
        const int j = idx - t * Spec::kTopK;
        if (j < nl[t]) {
            const int li = tp_local_expert_v05<Spec>(local_e[idx]);
            if (static_cast<unsigned>(li) < static_cast<unsigned>(kLE)) {
                atomicAdd(&sh_cnt[li], 1);
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        int32_t u = 0;
        int32_t n_elig = 0;
        int32_t max_elig_cnt = 0;
        for (int32_t li = 0; li < kLE; ++li) {
            const int32_t c = sh_cnt[li];
            if (c <= 0) continue;
            sh_uid[li]      = u;
            uniq_li[u]      = li;
            uniq_cnt[u]     = c;
            const uint8_t cold = (ex_loc != nullptr && ex_loc[li] < 0) ? 1u : 0u;
            uniq_is_cold[u] = cold;
            if (!cold) {
                uniq_route[u] = kRouteGpuResident;
            } else if (!sidecar_avail) {
                uniq_route[u] = kRouteGpuPromote;
            } else if (c < hetero_min_tok) {
                uniq_route[u] = kRouteAsyncSidecar;
            } else {
                uniq_route[u] = kRouteGpuPromote;
                ++n_elig;
                if (c > max_elig_cnt) max_elig_cnt = c;
            }
            ++u;
        }

        // Bounded VRAM staging cap: promote exact top-`promote_cap` eligible cold experts
        // ordered by (cnt DESC, li ASC) using O(log2(T_hyb) * u) threshold search (0 extra LDS).
        if (sidecar_avail && promote_cap >= 0 && n_elig > promote_cap) {
            if (promote_cap == 0) {
                for (int32_t i = 0; i < u; ++i) {
                    if (uniq_is_cold[i] && uniq_route[i] == kRouteGpuPromote) {
                        uniq_route[i] = kRouteAsyncSidecar;
                    }
                }
            } else {
                int32_t lo = hetero_min_tok;
                int32_t hi = max_elig_cnt;
                while (lo < hi) {
                    const int32_t mid = (lo + hi) >> 1;
                    int32_t gt = 0;
                    for (int32_t i = 0; i < u; ++i) {
                        if (uniq_is_cold[i] && uniq_cnt[i] >= hetero_min_tok && uniq_cnt[i] > mid) {
                            ++gt;
                        }
                    }
                    if (gt > promote_cap) lo = mid + 1;
                    else hi = mid;
                }
                const int32_t thr = lo;
                int32_t gt_cnt = 0;
                for (int32_t i = 0; i < u; ++i) {
                    if (uniq_is_cold[i] && uniq_cnt[i] >= hetero_min_tok && uniq_cnt[i] > thr) {
                        ++gt_cnt;
                    }
                }
                int32_t rem = promote_cap - gt_cnt;
                for (int32_t i = 0; i < u; ++i) {
                    if (!uniq_is_cold[i] || uniq_cnt[i] < hetero_min_tok) continue;
                    if (uniq_cnt[i] > thr) {
                        uniq_route[i] = kRouteGpuPromote;
                    } else if (uniq_cnt[i] == thr && rem > 0) {
                        uniq_route[i] = kRouteGpuPromote;
                        --rem;
                    } else {
                        uniq_route[i] = kRouteAsyncSidecar;
                    }
                }
            }
        }
        sh_ucount = u;
        *ucount   = u;
    }
    __syncthreads();

    if (uniq_tok_mask != nullptr) {
        const int n_words = sh_ucount * kHybridMaskWords;
        for (int w = tid; w < n_words; w += 256) {
            uniq_tok_mask[w] = 0ULL;
        }
        __syncthreads();
        for (int idx = tid; idx < tot; idx += 256) {
            const int t = idx / Spec::kTopK;
            const int j = idx - t * Spec::kTopK;
            if (j < nl[t]) {
                const int li = tp_local_expert_v05<Spec>(local_e[idx]);
                if (static_cast<unsigned>(li) < static_cast<unsigned>(kLE)) {
                    const int ui = sh_uid[li];
                    if (ui >= 0) {
                        unsigned long long* dst = reinterpret_cast<unsigned long long*>(
                            &uniq_tok_mask[ui * kHybridMaskWords + (t >> 6)]);
                        atomicOr(dst, 1ULL << static_cast<unsigned>(t & 63));
                    }
                }
            }
        }
    }
}

#endif  // defined(__HIPCC__)

}  // namespace v05
}  // namespace gx
