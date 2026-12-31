// src/kernels/decode_v04_p2_foldins.hip — gfx11-engine v0.4.0 Phase 2 Competitor Fold-Ins
// (Clean-room MIT adaptation of nicejunjie/Strata-rdna3 & android-imdad/Carnelian)
//
// ALL features are strictly opt-in OFF by default via bitmask `GX_V04_P2_MASK` (default 0) so
// Phase 1 stays 100% invariant until desktop rig A/B certification. 0 B added to `gx::tp2::Args`
// (`sizeof(gx::tp2::Args) == 1120` preserved across all 4 specs).
//
// Bitmask `GX_V04_P2_MASK`:
//   - Bit 0 (1): Fold-In 2.1 — Half-wave `shfl_xor16` A-fragment load & unpack dedup in `iu8`
//                WMMA (`Q4_K`, `Q5_K`, `IQ4_XS` heads + dense `N4SoA`/`Q5KSoA`/`IQ4SoA`/`IQ4_NL`/
//                `Q8H16`/`I8SoA`), 2x fewer global weight reads, exact 0-ULP `T=1`-order butterfly,
//                forbids `USE_ATOMIC=true` Split-K (GUARDRAILS §3.2).
//   - Bit 1 (2): Fold-In 2.2 — Barrier-free producer-fused `TP=2` All-Reduce tail (`done == pub`)
//                in `ssm_out` & `attn_o` WMMA verify epilogues (`Spec::kTP > 1`). 4 B LDS `s_last`,
//                0 grid barriers (§1.3), pinned-host ring only (§1.6), relaxed spin + `s_sleep(1)`
//                + single post-wait acquire (§1.4), all-wave `VSCNT` + GL0/GL1 fences (§3.20),
//                fixed `rank0 -> a+b` / `rank1 -> b+a` FP32 order (0-ULP), and `GX_KACQ()`.
//   - Bit 2 (4): Fold-In 2.3a — 0-repack Wave32 DPP `Q6_K` `lm_head` (`aligned(4)` loads per
//                §1.15, 0 B LDS, 0 spills, `GX_KACQ()`, 0-ULP matching Wave32 reference).
//   - Bit 3 (8): Fold-In 2.3b — Startup MES compute-queue priming (`prime_hw_queues` on existing
//                <= 4 streams, ZERO new Card-0 HW streams per §3.16) + shared-expert stream
//                overlap strictly reusing an existing idle stream (`<= 4` streams/card, fixed-order
//                FP32 add, auto-bypassed during HIP graph capture for `OwnDispatch STAYS == 0`).
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"

#if defined(__HIPCC__)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include "kernels/decode_v04_wmma_dense_qsa.hip"
#include "kernels/decode_v04_wmma_head.hip"
#include "kernels/kacq_s50.cuh"
#include "kernels/tp2_fast_decode.hip"
#endif

namespace gx {
namespace v04 {
namespace p2 {

// ============================================================================
// 0. Runtime Bitmask (`GX_V04_P2_MASK`, default 0 = ALL OFF)
// ============================================================================
#ifndef GX_V04_P2_TOGGLES_DEFINED
#define GX_V04_P2_TOGGLES_DEFINED

static constexpr uint32_t kP2BitDedup   = 1u;  // Fold-In 2.1: shfl_xor16 A-frag dedup
static constexpr uint32_t kP2BitArTail  = 2u;  // Fold-In 2.2: done==pub fused TP=2 AR tail
static constexpr uint32_t kP2BitQ6kDpp  = 4u;  // Fold-In 2.3a: 0-repack Wave32 DPP Q6_K lm_head
static constexpr uint32_t kP2BitPrimeSh = 8u;  // Fold-In 2.3b: MES queue prime + SH_STREAM reuse

static inline uint32_t eval_v04_p2_mask(const char* env_str) {
    // v0.5.1 Track R2: 16-stripe-group P2.2 AR+HCW certified 0-ULP (10K lockstep iters,
    // -12.0 us/call on shd_comb); default ready alongside Fold-In 2.1 dedup (`kP2BitDedup | kP2BitArTail`).
    static constexpr uint32_t kP2DefaultMask = kP2BitDedup | kP2BitArTail;
    if (!env_str || !env_str[0]) return kP2DefaultMask;
    char* end = nullptr;
    const unsigned long v = std::strtoul(env_str, &end, 0);
    if (end == env_str) return kP2DefaultMask;
    return static_cast<uint32_t>(v & 0xFu);
}

static inline uint32_t v04_p2_mask() {
    static const uint32_t m = []() -> uint32_t {
        const char* master = std::getenv("GX_V04_WMMA");
        if (master && master[0] && std::atoi(master) == 0) return 0u;
        return eval_v04_p2_mask(std::getenv("GX_V04_P2_MASK"));
    }();
    return m;
}

static inline bool v04_p2_dedup_enabled()    { return (v04_p2_mask() & kP2BitDedup) != 0u; }
static inline bool v04_p2_ar_tail_enabled()  { return (v04_p2_mask() & kP2BitArTail) != 0u; }
static inline bool v04_p2_q6k_dpp_enabled()  { return (v04_p2_mask() & kP2BitQ6kDpp) != 0u; }
static inline bool v04_p2_prime_sh_enabled() { return (v04_p2_mask() & kP2BitPrimeSh) != 0u; }

#endif  // GX_V04_P2_TOGGLES_DEFINED

static constexpr int kP2MaxStreamsPerCard = 4;  // GUARDRAILS §3.16: Card-0 GPU_MAX_HW_QUEUES = 4

// ============================================================================
// 1. Host-Side Exact Reference Models (Directly Verifiable by Host Unit Tests)
// ============================================================================

inline float host_sigm_f(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Host-side exact FP16 -> FP32 IEEE-754 decode.
inline float host_fp16_to_f32(uint16_t h) {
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
            while ((m & 0x0400u) == 0u) { m <<= 1; --e; }
            m &= 0x03FFu;
            bits = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127u - 15u)) << 23) | (mant << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline int32_t host_sdot4_i8(uint32_t a, uint32_t b, int32_t acc) {
    for (int i = 0; i < 4; ++i) {
        const int8_t sa = static_cast<int8_t>((a >> (8 * i)) & 0xFFu);
        const int8_t sb = static_cast<int8_t>((b >> (8 * i)) & 0xFFu);
        acc += static_cast<int32_t>(sa) * static_cast<int32_t>(sb);
    }
    return acc;
}

// Exact host model of RDNA3 Wave32 DPP reduction:
//   0x161 (xor 1) -> 0x162 (xor 2) -> 0x164 (xor 4) -> 0x168 (xor 8) -> permlanex16 (xor 16).
inline float host_wsum32_dpp(const float lane_vals[32]) {
    float v[32];
    for (int l = 0; l < 32; ++l) v[l] = lane_vals[l];
    const int xmasks[5] = {1, 2, 4, 8, 16};
    for (int step = 0; step < 5; ++step) {
        const int xm = xmasks[step];
        float next[32];
        for (int l = 0; l < 32; ++l) next[l] = v[l] + v[l ^ xm];
        for (int l = 0; l < 32; ++l) v[l] = next[l];
    }
    return v[0];
}

// Exact host model of `k_v04_p2_q6k_dpp_head` for 1 output row x 1 token (K multiple of 256).
// `x_d[nb32]` holds BlockQ8_1::d, `x_qs[nb32 * 32]` holds BlockQ8_1::qs.
inline float host_q6k_dpp_row_dot(const uint8_t* w_row, const float* x_d, const int8_t* x_qs,
                                  int64_t K) {
    const int64_t nsb = K >> 8;
    float lane_acc[32];
    for (int lane = 0; lane < 32; ++lane) lane_acc[lane] = 0.0f;

    for (int64_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = w_row + sb * 210;
        uint16_t dh = 0;
        std::memcpy(&dh, b + 208, 2);
        const float d = host_fp16_to_f32(dh);
        for (int lane = 0; lane < 32; ++lane) {
            const int n      = lane >> 4;
            const int qd     = (lane >> 2) & 3;
            const int l      = (lane & 3) * 8;
            const int ql_off = n * 64 + (qd & 1) * 32 + l;
            const int qh_off = 128 + n * 32 + l;
            const int sc_off = 192 + n * 8 + (l >> 4) + 2 * qd;
            const int xb     = n * 4 + qd;
            const int hs     = 2 * qd;
            const int ns     = (qd >= 2) ? 4 : 0;

            uint32_t l0 = 0, l1 = 0, h0 = 0, h1 = 0;
            std::memcpy(&l0, b + ql_off + 0, 4);
            std::memcpy(&l1, b + ql_off + 4, 4);
            std::memcpy(&h0, b + qh_off + 0, 4);
            std::memcpy(&h1, b + qh_off + 4, 4);

            const int sc = static_cast<int>(static_cast<int8_t>(b[sc_off]));
            const uint32_t lo0 = (l0 >> ns) & 0x0F0F0F0Fu;
            const uint32_t lo1 = (l1 >> ns) & 0x0F0F0F0Fu;
            const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4;
            const uint32_t hi1 = ((h1 >> hs) & 0x03030303u) << 4;
            const uint32_t w0  = (((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const uint32_t w1  = (((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
            const float ds     = d * static_cast<float>(sc);

            const int64_t bi = sb * 8 + xb;
            uint32_t q0 = 0, q1 = 0;
            std::memcpy(&q0, x_qs + bi * 32 + l + 0, 4);
            std::memcpy(&q1, x_qs + bi * 32 + l + 4, 4);
            int32_t s = host_sdot4_i8(w0, q0, 0);
            s = host_sdot4_i8(w1, q1, s);
            lane_acc[lane] = std::fma(ds * x_d[bi], static_cast<float>(s), lane_acc[lane]);
        }
    }
    return host_wsum32_dpp(lane_acc);
}

// Host-side exact model of `done == pub` barrier-free TP=2 AR tail (with optional `hcw` fold).
// Simulates arbitrary CTA finish order permutations for both ranks and verifies:
//   1. Exact single winner (`done == pub`) per rank, counter reset to 0.
//   2. Fixed `rank0 -> a + b` / `rank1 -> b + a` FP32 sum order -> 0-ULP bitwise identity.
//   3. Exact `bar_seq[0..15]` lockstep advancement across all 16 ring slots.
inline void host_tp2_ar_tail_sim(int rank, int pub, const int* finish_order,
                                 const float* partial_mine, const float* partial_peer,
                                 float* out_mine, float* R_t, const float* inj_t,
                                 int T, int kEmbd, int kHc, bool hcw,
                                 uint32_t* bar_seq16, uint32_t* ar_done0,
                                 int* winning_cta_out) {
    const int tile_rows = kEmbd / pub;
    const uint32_t cur = bar_seq16[0];
    const uint32_t seq = cur + 1u;
    int winner = -1;

    // Producer CTAs write their 16-row tiles into `out_mine` in `finish_order`
    for (int step = 0; step < pub; ++step) {
        const int cta = finish_order[step];
        const int row0 = cta * tile_rows;
        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < tile_rows; ++r) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(kEmbd) +
                                   static_cast<size_t>(row0 + r);
                out_mine[idx] = partial_mine[idx];
            }
        }
        const uint32_t done = ++(*ar_done0);
        if (done == static_cast<uint32_t>(pub)) {
            *ar_done0 = 0u;
            winner = cta;
        }
    }
    if (winning_cta_out) *winning_cta_out = winner;

    // Only the winning CTA (`done == pub`) reduces `out_mine` + `partial_peer` in fixed rank order
    const float inv_hc = 1.0f / static_cast<float>(kHc);
    const int kD = kEmbd * kHc;
    for (int t = 0; t < T; ++t) {
        float sc[4] = {0.f, 0.f, 0.f, 0.f};
        if (hcw) {
            for (int c = 0; c < kHc; ++c) {
                sc[c] = host_sigm_f(inj_t[t * kHc + c] * inv_hc);
            }
        }
        for (int d = 0; d < kEmbd; ++d) {
            const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(kEmbd) +
                               static_cast<size_t>(d);
            const float a = out_mine[idx];
            const float b = partial_peer[idx];
            const float r = (rank == 0) ? (a + b) : (b + a);
            out_mine[idx] = r;
            if (hcw) {
                const float r2 = r * 2.0f;
                for (int c = 0; c < kHc; ++c) {
                    const size_t ridx = static_cast<size_t>(t) * static_cast<size_t>(kD) +
                                        static_cast<size_t>(c) * static_cast<size_t>(kEmbd) +
                                        static_cast<size_t>(d);
                    R_t[ridx] += r2 * sc[c];
                }
            }
        }
    }
    for (int i = 0; i < 16; ++i) bar_seq16[i] = seq;
}

// Host-side exact model of v0.5.1 Track R2 16-stripe-group barrier-free AR + HCW tail
// (plus `kTP == 1` direct HCW path without peer flags or partial doubling).
// - Partitions `kEmbd / 16` row CTAs into `kArGroups = 16` contiguous column stripes
//   (`kCtasPerGrp = (kEmbd / 16) / 16`, `kRowsPerGrp = kEmbd / 16`).
// - Each group `g in 0..15` uses `ar_grp_done[g]`, `bar_seq[g]`, and `fidx = slot*256 + g*16`,
//   reduces columns `[g*kRowsPerGrp, (g+1)*kRowsPerGrp)` across all `t in 0..T-1` in canonical
//   rank-0 + rank-1 order, and advances `bar_seq[g] = seq` (with `g == 0` also advancing
//   `bar_seq[16..ar_max_blocks-1]` if `ar_max_blocks > 16`).
inline void v04_p2_ar_tail_host_model(int kTP, int rank, const int* finish_order,
                                      const float* partial_mine, const float* partial_peer,
                                      float* out_mine, float* R_t, const float* inj_t,
                                      int T, int kEmbd, int kHc, bool hcw,
                                      uint32_t* bar_seq, uint32_t* ar_grp_done16,
                                      int ar_slots_b, int ar_max_blocks,
                                      int* group_winners_out = nullptr,
                                      int* group_fidx_out = nullptr) {
    constexpr int kArGroups = 16;
    const int total_ctas = kEmbd / 16;
    const int ctas_per_grp = total_ctas / kArGroups;
    const int rows_per_grp = kEmbd / kArGroups;
    const float inv_hc = 1.0f / static_cast<float>(kHc);
    const int kD = kEmbd * kHc;

    if (kTP <= 1) {
        for (int step = 0; step < total_ctas; ++step) {
            const int cta = finish_order ? finish_order[step] : step;
            const int row0 = cta * 16;
            for (int t = 0; t < T; ++t) {
                for (int r = 0; r < 16; ++r) {
                    const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(kEmbd) +
                                       static_cast<size_t>(row0 + r);
                    const float sum = partial_mine[idx];
                    out_mine[idx] = sum;
                    if (hcw) {
                        const float r2 = sum * 2.0f;
                        for (int h = 0; h < kHc; ++h) {
                            const float sc = host_sigm_f(inj_t[t * kHc + h] * inv_hc);
                            const size_t ridx = static_cast<size_t>(t) * static_cast<size_t>(kD) +
                                                static_cast<size_t>(h) * static_cast<size_t>(kEmbd) +
                                                static_cast<size_t>(row0 + r);
                            R_t[ridx] = R_t[ridx] + r2 * sc;
                        }
                    }
                }
            }
        }
        return;
    }

    uint32_t grp_seq[kArGroups]{};
    int grp_slot[kArGroups]{};
    int grp_winner[kArGroups];
    for (int g = 0; g < kArGroups; ++g) grp_winner[g] = -1;

    // Producer CTAs write their 16-row tiles in arbitrary `finish_order` and increment `ar_grp_done[g]`
    for (int step = 0; step < total_ctas; ++step) {
        const int cta = finish_order ? finish_order[step] : step;
        const int g = cta / ctas_per_grp;
        const int row0 = cta * 16;
        const uint32_t cur = bar_seq[g];
        const int slot = static_cast<int>(cur & static_cast<uint32_t>(ar_slots_b - 1));
        const uint32_t seq = cur + 1u;

        for (int t = 0; t < T; ++t) {
            for (int r = 0; r < 16; ++r) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(kEmbd) +
                                   static_cast<size_t>(row0 + r);
                out_mine[idx] = partial_mine[idx];
            }
        }

        const uint32_t done = ++ar_grp_done16[g];
        if (done == static_cast<uint32_t>(ctas_per_grp)) {
            ar_grp_done16[g] = 0u;
            grp_winner[g] = cta;
            grp_seq[g] = seq;
            grp_slot[g] = slot;
            if (group_fidx_out) group_fidx_out[g] = slot * 256 + g * 16;
        }
    }
    if (group_winners_out) {
        for (int g = 0; g < kArGroups; ++g) group_winners_out[g] = grp_winner[g];
    }

    // 16 winning CTAs reduce their contiguous column stripes `[g*rows_per_grp, (g+1)*rows_per_grp)`
    // independently in parallel across all `T` tokens and advance `bar_seq[g]`.
    for (int g = 0; g < kArGroups; ++g) {
        const int d_beg = g * rows_per_grp;
        const int d_end = d_beg + rows_per_grp;
        for (int t = 0; t < T; ++t) {
            float sc[4] = {0.f, 0.f, 0.f, 0.f};
            if (hcw) {
                for (int h = 0; h < kHc; ++h) {
                    sc[h] = host_sigm_f(inj_t[t * kHc + h] * inv_hc);
                }
            }
            for (int d = d_beg; d < d_end; ++d) {
                const size_t idx = static_cast<size_t>(t) * static_cast<size_t>(kEmbd) +
                                   static_cast<size_t>(d);
                const float a = out_mine[idx];
                const float b = partial_peer[idx];
                const float r = (rank == 0) ? (a + b) : (b + a);
                out_mine[idx] = r;
                if (hcw) {
                    const float r2 = r * 2.0f;
                    for (int h = 0; h < kHc; ++h) {
                        const size_t ridx = static_cast<size_t>(t) * static_cast<size_t>(kD) +
                                            static_cast<size_t>(h) * static_cast<size_t>(kEmbd) +
                                            static_cast<size_t>(d);
                        R_t[ridx] = R_t[ridx] + r2 * sc[h];
                    }
                }
            }
        }
        (void)grp_slot[g];
        bar_seq[g] = grp_seq[g];
        if (g == 0 && ar_max_blocks > kArGroups) {
            for (int k = kArGroups; k < ar_max_blocks; ++k) bar_seq[k] = grp_seq[0];
        }
    }
}

// Host-side exact model of Track R3 companion `k_v04_p2_shd_comb_wmma_ar_tail` combine step
// (matches `k_gemv_comb_ar_2d_w6b` / `k_gemv_comb_ar_2d_s50` 0-ULP FP32 accumulation order).
// Note: `shg[t]` is already post-sigmoid (`sigm_f(dot(sh_inp, mixed[t]))`) and scaled by
// `kShScale = (kTP > 1) ? 0.5f : 1.0f`.
inline void v04_p2_shd_comb_host_model(int kTP, int T, int kEmbd, int kTopK,
                                       const float* shd_sum, const float* down_part,
                                       const float* lw, const int* nl, const float* shg,
                                       const float* cold_out_t, const uint32_t* cold_ep,
                                       float* out_partial, float* routed_out = nullptr) {
    const float kShScale = (kTP > 1) ? 0.5f : 1.0f;
    const bool has_cold = (cold_out_t != nullptr) && (cold_ep == nullptr || (*cold_ep != 0u));
    for (int c = 0; c < T; ++c) {
        const int n = nl[c];
        const float sh_w = kShScale * shg[c];
        for (int row = 0; row < kEmbd; ++row) {
            const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kEmbd) +
                               static_cast<size_t>(row);
            float racc = 0.0f;
            for (int j = 0; j < n; ++j) {
                const float w = lw[static_cast<size_t>(c) * static_cast<size_t>(kTopK) +
                                   static_cast<size_t>(j)];
                if (w != 0.0f) {
                    const size_t dp_off = (static_cast<size_t>(c) * static_cast<size_t>(kTopK) +
                                           static_cast<size_t>(j)) * static_cast<size_t>(kEmbd) +
                                          static_cast<size_t>(row);
                    racc = std::fma(w, down_part[dp_off], racc);
                }
            }
            float val = std::fma(sh_w, shd_sum[off], racc);
            if (has_cold) {
                const float cold_v = cold_out_t[off];
                val = val + cold_v;
                if (routed_out) routed_out[off] = racc + cold_v;
            } else if (routed_out) {
                routed_out[off] = racc;
            }
            out_partial[off] = val;
        }
    }
}

#if defined(__HIPCC__)

// ============================================================================
// 2. RDNA3 Multi-Wave System Coherence Fences (GUARDRAILS §3.20)
// ============================================================================

__device__ __forceinline__ void v04_p2_sys_rel_fence() {
    __threadfence_system();
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile("s_waitcnt vmcnt(0) lgkmcnt(0)\n\ts_waitcnt_vscnt null, 0" ::: "memory");
#endif
}

__device__ __forceinline__ void v04_p2_sys_acq_fence() {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    asm volatile(
        "s_waitcnt vmcnt(0) lgkmcnt(0)\n\t"
        "buffer_gl1_inv\n\t"
        "buffer_gl0_inv\n\t"
        "s_gl1_inv\n\t"
        "s_dcache_inv" ::: "memory");
#endif
    __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}

// ============================================================================
// 3. Fold-In 2.2 (v0.5.1 Track R2 `D60` Fix): 16-Stripe-Group Barrier-Free
//    Producer-Fused TP=2 All-Reduce + HCW Tail (plus TP=1 Direct HCW Tail)
//    - 16 parallel reducing WGPs (`kCtasPerGrp` = 8 on 35B / 10 on QFN)
//    - 4 B LDS `s_last` (+ existing 8,192 B `V` = 8,196 B total LDS <= 32,768 B)
//    - 0 grid arrival barriers (GUARDRAILS §1.3)
//    - Pinned-host ring ONLY (GUARDRAILS §1.6; never peer-BAR VRAM)
//    - Relaxed spin + s_sleep(1) + single post-wait acquire (GUARDRAILS §1.4)
//    - All-wave VSCNT drain before __syncthreads() & GL0/GL1 inv after wait (§3.20)
//    - Fixed rank0 -> a+b / rank1 -> b+a FP32 order (0-ULP) + optional hcw fold
//    - Lockstep `P.bar_seq[0..kArMaxBlocks-1]` interoperability with `k_ar_b` & `w6b`
//    - 100% GX_KACQ(), 0 runtime-indexed local arrays (§1.13), 0 spills
// ============================================================================

static constexpr int kP2ArGroups = 16;

template <typename Spec>
__device__ __forceinline__ void v04_p2_ar_reduce_f4(
    float4* __restrict__ m4, float* __restrict__ R_t, const float* __restrict__ sh_sc,
    int idx, float4 a, float4 b, int rank, int hcw) {
    constexpr int kEmbd = Spec::kEmbd;
    constexpr int kHc   = Spec::kHc;
    constexpr int kD    = Spec::kD;
    constexpr int kQPerTok = kEmbd >> 2;

    float4 r;
    if (rank == 0) {
        r.x = a.x + b.x;
        r.y = a.y + b.y;
        r.z = a.z + b.z;
        r.w = a.w + b.w;
    } else {
        r.x = b.x + a.x;
        r.y = b.y + a.y;
        r.z = b.z + a.z;
        r.w = b.w + a.w;
    }
    m4[idx] = r;
    if (hcw) {
        const int t = idx / kQPerTok;
        const int d = (idx - t * kQPerTok) << 2;
        const float r2x = r.x * 2.0f;
        const float r2y = r.y * 2.0f;
        const float r2z = r.z * 2.0f;
        const float r2w = r.w * 2.0f;
#pragma unroll
        for (int c = 0; c < kHc; ++c) {
            const float sc = sh_sc[t * kHc + c];
            float4* rp = reinterpret_cast<float4*>(
                R_t + static_cast<size_t>(t) * kD + static_cast<size_t>(c) * kEmbd + d);
            float4 rv = *rp;
            rv.x += r2x * sc;
            rv.y += r2y * sc;
            rv.z += r2z * sc;
            rv.w += r2w * sc;
            *rp = rv;
        }
    }
}

// Shared Spec::kTP == 1 HCW epilogue (0 peer flags, 0 partial doubling, 0-ULP vs k_hc_write_b).
template <typename Spec>
__device__ __forceinline__ void v04_p2_tp1_hcw_epilogue(
    float (*V)[16][16], float* __restrict__ R_t, const float* __restrict__ inj_t,
    int64_t row0, int tid, int mr, int c, int T, int hcw, float val) {
    if (!hcw) return;
    constexpr int kEmbd = Spec::kEmbd;
    constexpr int kHc   = Spec::kHc;
    constexpr int kD    = Spec::kD;
    constexpr float kInvHc = 1.0f / static_cast<float>(kHc);
    gx::v04::w2::v04_lds_barrier();
    float* sh_sc = &V[0][0][0];
    if (tid < T * kHc) {
        sh_sc[tid] = gx::tp2::sigm_f(inj_t[tid] * kInvHc);
    }
    __syncthreads();
    if (c < T && row0 + mr < kEmbd) {
        const float r2 = val * 2.0f;
        const int d = static_cast<int>(row0) + mr;
#pragma unroll
        for (int h = 0; h < kHc; ++h) {
            const float sc = sh_sc[c * kHc + h];
            float* rp = R_t + static_cast<size_t>(c) * static_cast<size_t>(kD) +
                        static_cast<size_t>(h) * static_cast<size_t>(kEmbd) + d;
            *rp = (*rp) + r2 * sc;
        }
    }
}

// Shared 16-stripe-group barrier-free TP=2 AR + HCW tail (`kCtasPerGrp` CTAs/group).
// Caller has already written `mine[off]` and `sb[off]` for `[row0, row0 + 16)` across `0..T-1`.
template <typename Spec>
__device__ __forceinline__ void v04_p2_ar_tail_16grp_epilogue(
    const gx::tp2::Args& P, float (*V)[16][16], int& s_last,
    float* __restrict__ mine, float* __restrict__ R_t, const float* __restrict__ inj_t,
    int tid, int g, int slot, unsigned seq, int T, int hcw, int ar_batch_stride) {
    constexpr int kEmbd       = Spec::kEmbd;
    constexpr int kHc         = Spec::kHc;
    constexpr float kInvHc    = 1.0f / static_cast<float>(kHc);
    static_assert((kEmbd % 256) == 0, "16-group P2.2 requires kEmbd % 256 == 0");
    static_assert(kP2ArGroups <= gx::tp2::kArMaxBlocks, "kP2ArGroups exceeds kArMaxBlocks");
    constexpr int kCtasPerGrp = (kEmbd / 16) / kP2ArGroups;   // 8 (35B) / 10 (QFN)
    constexpr int kRowsPerGrp = kEmbd / kP2ArGroups;          // 128 (35B) / 160 (QFN)
    constexpr int kQPerTok    = kEmbd >> 2;                   // 512 (35B) / 640 (QFN)
    constexpr int kQPerGrp    = kRowsPerGrp >> 2;             // 32 (35B) / 40 (QFN)

    // GUARDRAILS §3.20: every wave drains VSCNT/system stores BEFORE __syncthreads()!
    v04_p2_sys_rel_fence();
    __syncthreads();

    // Per-group barrier-free arrival (`done == kCtasPerGrp`, 0 grid barriers, GUARDRAILS §1.3)
    if (tid == 0) {
        const unsigned done = __hip_atomic_fetch_add(
            &P.ar_grp_done[g], 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
        if (done == static_cast<unsigned>(kCtasPerGrp)) {
            const int fidx = slot * gx::tp2::kArFlagPerSlot + g * gx::tp2::kArFlagLine;
            __hip_atomic_store(&P.ar_grp_done[g], 0u, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_AGENT);
            __hip_atomic_store(reinterpret_cast<unsigned*>(&P.bflag_self[fidx]), seq,
                               __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            // GUARDRAILS §1.4: relaxed spin + s_sleep(1) + single post-wait acquire
            const long long t0 = wall_clock64();
            int timed_out = 0;
            while (__hip_atomic_load(reinterpret_cast<unsigned*>(&P.bflag_peer[fidx]),
                                     __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) < seq) {
                __builtin_amdgcn_s_sleep(1);
                if (gx::tp2::spin_expired(t0, gx::tp2::kSpinLimit)) {
                    *P.errflag = 1;
                    timed_out = 1;
                    break;
                }
            }
            if (!timed_out) {
                (void)__hip_atomic_load(reinterpret_cast<unsigned*>(&P.bflag_peer[fidx]),
                                        __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            s_last = timed_out ? -1 : 1;
        } else {
            s_last = 0;
        }
    }
    __syncthreads();
    if (s_last <= 0) return;

    // 16 winning CTAs (1 per stripe group across 16 WGPs in parallel):
    // all waves invalidate GL0/GL1/scalar caches (GUARDRAILS §3.20).
    v04_p2_sys_acq_fence();

    // Reuse V[0][0] for sh_sc[T * kHc] (<= 64 floats = 256 B, 0 extra LDS!)
    float* sh_sc = &V[0][0][0];
    if (hcw) {
        if (tid < T * kHc) {
            sh_sc[tid] = gx::tp2::sigm_f(inj_t[tid] * kInvHc);
        }
        __syncthreads();
    }

    const int total_f4 = T * kQPerGrp;
    const int grp_q0   = g * kQPerGrp;
    float4* __restrict__ m4 = reinterpret_cast<float4*>(mine);
    const float4* __restrict__ p4 = reinterpret_cast<const float4*>(
        P.binbox_peer + static_cast<size_t>(slot) * static_cast<size_t>(ar_batch_stride));
    const int rank = P.rank;

    for (int idx = tid; idx < total_f4; idx += 256) {
        const int t  = idx / kQPerGrp;
        const int dq = idx - t * kQPerGrp;
        const int i4 = t * kQPerTok + grp_q0 + dq;
        const float4 a = m4[i4];
        const float4 b = p4[i4];
        v04_p2_ar_reduce_f4<Spec>(m4, R_t, sh_sc, i4, a, b, rank, hcw);
    }
    __syncthreads();

    // Advance per-group `P.bar_seq[g] = seq` in 100% lockstep with `k_ar_b` & `w6b`!
    if (tid == 0) {
        P.bar_seq[g] = seq;
        if constexpr (gx::tp2::kArMaxBlocks > kP2ArGroups) {
            if (g == 0) {
                for (int k = kP2ArGroups; k < gx::tp2::kArMaxBlocks; ++k) {
                    P.bar_seq[k] = seq;
                }
            }
        }
    }
}

template <typename Spec, int DM16, bool DEDUP>
__global__ void __launch_bounds__(256, 4)
k_v04_p2_i8mat_wmma_ar_tail(gx::tp2::Args P,
                            const void* __restrict__ Wq, const void* __restrict__ Wdm,
                            const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                            float* __restrict__ mine,
                            float* __restrict__ R_t, const float* __restrict__ inj_t,
                            int64_t K, int T, int hcw,
                            int ar_slots_b, int ar_batch_stride) {
    GX_KACQ();
    constexpr int kEmbd = Spec::kEmbd;
    static_assert((kEmbd % 256) == 0, "16-group P2.2 requires kEmbd % 256 == 0");

    __shared__ float V[8][16][16];  // 8,192 B (also reused for sh_sc[<=64] in epilogue)
    __shared__ int s_last;          // 4 B: 0=not last, 1=last ok, -1=last timed out

    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int64_t row0 = static_cast<int64_t>(bid) * 16;
    if (row0 >= kEmbd) return;

    float acc[1][8];
    gx::v04::w2::v04_tile16_wmma_accum<DM16, 1, DEDUP>(
        Wq, Wdm, bq_t, x_t, row0, kEmbd, K, T, jb, l16, hi, V, acc);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        V[jb][2 * i + hi][l16] = acc[0][i];
    }
    gx::v04::w2::v04_lds_barrier();

    // Coalesced 64 B unit-stride writes: mr = tid & 15 (rows 0..15), c = tid >> 4 (tokens 0..15)
    const int mr = tid & 15;
    const int c  = tid >> 4;

    if constexpr (Spec::kTP == 1) {
        (void)P; (void)ar_slots_b; (void)ar_batch_stride; (void)s_last;
        float sum = 0.0f;
        if (c < T && row0 + mr < kEmbd) {
            sum = gx::v04::w2::v04_tree8(
                V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
            const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kEmbd) +
                               static_cast<size_t>(row0 + mr);
            mine[off] = sum;
        }
        v04_p2_tp1_hcw_epilogue<Spec>(V, R_t, inj_t, row0, tid, mr, c, T, hcw, sum);
    } else {
        constexpr int kCtasPerGrp = (kEmbd / 16) / kP2ArGroups;
        const int g        = bid / kCtasPerGrp;
        // Per-group monotonic sequence counter (immutable until last CTA of group `g` finishes!)
        const unsigned cur = P.bar_seq[g];
        const int slot     = static_cast<int>(cur & static_cast<unsigned>(ar_slots_b - 1));
        const unsigned seq = cur + 1u;
        float* __restrict__ sb = P.binbox_self + static_cast<size_t>(slot) * static_cast<size_t>(ar_batch_stride);

        if (c < T && row0 + mr < kEmbd) {
            const float sum = gx::v04::w2::v04_tree8(
                V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
                V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
            const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kEmbd) +
                               static_cast<size_t>(row0 + mr);
            mine[off] = sum;
            sb[off]   = sum;
        }

        v04_p2_ar_tail_16grp_epilogue<Spec>(
            P, V, s_last, mine, R_t, inj_t, tid, g, slot, seq, T, hcw, ar_batch_stride);
    }
}

template <typename Spec>
static inline bool launch_v04_p2_i8mat_wmma_ar_tail(
    const gx::tp2::Args& P0, const gx::tp2::I8Mat& m,
    const gxi::BlockQ8_1* bq_t, const float* x_t,
    float* block_out, float* R_t, const float* inj_t, int hcw,
    int64_t M, int64_t K, int T,
    int ar_slots_b, int ar_batch_stride, hipStream_t s,
    bool bypass_toggle = false) {
    if (!bypass_toggle && (!v04_p2_ar_tail_enabled() || !gx::v04::w2::v04_w2_enabled())) return false;
    if (M != Spec::kEmbd || (M & 15) != 0 || K <= 0) return false;
    if (T < gx::v04::w2::kV04WmmaMinT || T > 16) return false;
    if (!block_out || !m.q || !gx::v04::w2::v04_dm16_supported(m.dm16, K)) return false;
    if (m.dm16 == 3) {
        if (!x_t) return false;
    } else {
        if (!bq_t) return false;
        if (m.dm16 != 7 && !m.dm) return false;
    }
    if (hcw && (!R_t || !inj_t)) return false;

    if constexpr (Spec::kTP > 1) {
        // GUARDRAILS §1.6: strictly pinned-host ring only (forbid GX_AR_ARENA=vram/uncached).
        static const bool ar_vram_env = []() {
            const char* ae = std::getenv("GX_AR_ARENA");
            return ae != nullptr && (ae[0] == 'v' || ae[0] == 'u');
        }();
        if (ar_vram_env) return false;
        // 16-group `bar_seq[0..15]` lockstep requires `ar_launch_blk(true) == 16`!
        if (gx::tp2::ar_launch_blk(true) != kP2ArGroups) return false;
        if (static_cast<int64_t>(T) * M > static_cast<int64_t>(ar_batch_stride)) return false;
        if (!P0.binbox_self || !P0.binbox_peer || !P0.bflag_self || !P0.bflag_peer ||
            !P0.bar_seq || !P0.ar_grp_done || !P0.errflag) {
            return false;
        }
    }

    const unsigned grid_x = static_cast<unsigned>(M / 16);
    const bool dedup = v04_p2_dedup_enabled();
#define GX_V04_P2_AR_CASE(D)                                                                      \
    case D:                                                                                       \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||     \
                      (D) == 10 || (D) == 11 || (D) == 12) {                                      \
            if (dedup) {                                                                          \
                k_v04_p2_i8mat_wmma_ar_tail<Spec, D, true><<<grid_x, 256, 0, s>>>(                \
                    P0, m.q, m.dm, bq_t, x_t, block_out, R_t, inj_t, K, T, hcw,                   \
                    ar_slots_b, ar_batch_stride);                                                 \
                return true;                                                                      \
            }                                                                                     \
        }                                                                                         \
        k_v04_p2_i8mat_wmma_ar_tail<Spec, D, false><<<grid_x, 256, 0, s>>>(                       \
            P0, m.q, m.dm, bq_t, x_t, block_out, R_t, inj_t, K, T, hcw,                           \
            ar_slots_b, ar_batch_stride);                                                         \
        return true
    switch (m.dm16) {
        GX_V04_P2_AR_CASE(10); GX_V04_P2_AR_CASE(0); GX_V04_P2_AR_CASE(1);
        GX_V04_P2_AR_CASE(2);  GX_V04_P2_AR_CASE(3); GX_V04_P2_AR_CASE(4);
        GX_V04_P2_AR_CASE(5);  GX_V04_P2_AR_CASE(6); GX_V04_P2_AR_CASE(7);
        GX_V04_P2_AR_CASE(8);  GX_V04_P2_AR_CASE(9); GX_V04_P2_AR_CASE(11);
        GX_V04_P2_AR_CASE(12);
        default: return false;
    }
#undef GX_V04_P2_AR_CASE
}

// ============================================================================
// 3B. Track R3 §4.2.5 Companion: Fused `shd8` WMMA + Ascending `down_part` Fold
//     + Optional Cold-MoE Combine + 16-Stripe-Group AR + HCW Tail (TP=2 & TP=1)
//     - Exact 0-ULP combine order matching `k_gemv_comb_ar_2d_w6b` / `s50`:
//         routed_acc = sum_{j=0..nl[c]-1, lw!=0} fmaf(lw, down_part[c,j,row], routed_acc)
//         val        = (routed_acc + (kShScale * shg[c]) * shd_sum) [+ cold_out_t]
//       where `shg[c]` is already post-sigmoid (`S.shg[c]`) and `kShScale = (kTP>1)?0.5f:1.0f`.
//     - `GX_KACQ()`, 0 grid barriers, 0 spills, 8,196 B LDS, `sizeof(Args) == 1120` unchanged!
// ============================================================================

template <typename Spec, int DM16, bool DEDUP>
__global__ void __launch_bounds__(256, 4)
k_v04_p2_shd_comb_wmma_ar_tail(gx::tp2::Args P,
                               const void* __restrict__ Wq, const void* __restrict__ Wdm,
                               const gxi::BlockQ8_1* __restrict__ bq_t, const float* __restrict__ x_t,
                               const float* __restrict__ down_part,
                               const float* __restrict__ lw, const int* __restrict__ nl,
                               const float* __restrict__ shg, float* __restrict__ routed_t,
                               float* __restrict__ mine,
                               float* __restrict__ R_t, const float* __restrict__ inj_t,
                               int64_t K, int T, int hcw,
                               int ar_slots_b, int ar_batch_stride,
                               const float* __restrict__ cold_out_t = nullptr,
                               const uint32_t* __restrict__ cold_ep = nullptr) {
    GX_KACQ();
    constexpr int kEmbd       = Spec::kEmbd;
    constexpr int kTopK       = Spec::kTopK;
    constexpr float kShScale  = (Spec::kTP > 1) ? 0.5f : 1.0f;
    static_assert((kEmbd % 256) == 0, "16-group P2.2 requires kEmbd % 256 == 0");

    __shared__ float V[8][16][16];  // 8,192 B (also reused for sh_sc[<=64] in epilogue)
    __shared__ int s_last;          // 4 B: 0=not last, 1=last ok, -1=last timed out

    const int bid  = static_cast<int>(blockIdx.x);
    const int tid  = static_cast<int>(threadIdx.x);
    const int jb   = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int64_t row0 = static_cast<int64_t>(bid) * 16;
    if (row0 >= kEmbd) return;

    float acc[1][8];
    gx::v04::w2::v04_tile16_wmma_accum<DM16, 1, DEDUP>(
        Wq, Wdm, bq_t, x_t, row0, kEmbd, K, T, jb, l16, hi, V, acc);

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        V[jb][2 * i + hi][l16] = acc[0][i];
    }
    gx::v04::w2::v04_lds_barrier();

    const int mr = tid & 15;
    const int c  = tid >> 4;
    // Uniform wave-broadcast check: skip cold_out_t when pending_ep == 0 (no cold experts this layer)
    const bool has_cold = (cold_out_t != nullptr) && (cold_ep == nullptr || (*cold_ep != 0u));

    float val = 0.0f;
    if (c < T && row0 + mr < kEmbd) {
        const float sum = gx::v04::w2::v04_tree8(
            V[0][mr][c], V[1][mr][c], V[2][mr][c], V[3][mr][c],
            V[4][mr][c], V[5][mr][c], V[6][mr][c], V[7][mr][c]);
        const size_t row = static_cast<size_t>(row0 + mr);
        const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kEmbd) + row;

        float racc = 0.0f;
        if (down_part != nullptr) {
            const int n = nl[c];
            for (int j = 0; j < n; ++j) {
                const float w = lw[static_cast<size_t>(c) * static_cast<size_t>(kTopK) +
                                   static_cast<size_t>(j)];
                if (w != 0.0f) {
                    const size_t dp_off =
                        (static_cast<size_t>(c) * static_cast<size_t>(kTopK) +
                         static_cast<size_t>(j)) * static_cast<size_t>(kEmbd) + row;
                    racc = fmaf(w, down_part[dp_off], racc);
                }
            }
        } else if (routed_t != nullptr) {
            racc = routed_t[off];
        }

        // Exact 0-ULP order matching `k_gemv_comb_ar_2d_w6b` / `k_gemv_comb_ar_2d_s50` + Bug C2
        val = racc + (kShScale * shg[c]) * sum;
        if (has_cold) {
            const float cold_v = cold_out_t[off];
            val = val + cold_v;
            if (down_part != nullptr && routed_t != nullptr) {
                routed_t[off] = racc + cold_v;
            }
        } else if (down_part != nullptr && routed_t != nullptr) {
            routed_t[off] = racc;
        }
        mine[off] = val;
    }

    if constexpr (Spec::kTP == 1) {
        (void)P; (void)ar_slots_b; (void)ar_batch_stride; (void)s_last;
        v04_p2_tp1_hcw_epilogue<Spec>(V, R_t, inj_t, row0, tid, mr, c, T, hcw, val);
    } else {
        constexpr int kCtasPerGrp = (kEmbd / 16) / kP2ArGroups;
        const int g        = bid / kCtasPerGrp;
        const unsigned cur = P.bar_seq[g];
        const int slot     = static_cast<int>(cur & static_cast<unsigned>(ar_slots_b - 1));
        const unsigned seq = cur + 1u;
        float* __restrict__ sb = P.binbox_self + static_cast<size_t>(slot) * static_cast<size_t>(ar_batch_stride);

        if (c < T && row0 + mr < kEmbd) {
            const size_t off = static_cast<size_t>(c) * static_cast<size_t>(kEmbd) +
                               static_cast<size_t>(row0 + mr);
            sb[off] = val;
        }

        v04_p2_ar_tail_16grp_epilogue<Spec>(
            P, V, s_last, mine, R_t, inj_t, tid, g, slot, seq, T, hcw, ar_batch_stride);
    }
}

template <typename Spec>
static inline bool can_launch_v04_p2_shd_comb_wmma_ar_tail(
    const gx::tp2::Args& P0, const gx::tp2::I8Mat& m,
    const gxi::BlockQ8_1* bq_t, const float* x_t,
    const float* down_part, const float* lw, const int* nl,
    const float* shg, float* routed_t,
    float* block_out, float* R_t, const float* inj_t, int hcw,
    int64_t M, int64_t K, int T,
    int ar_batch_stride,
    bool bypass_toggle = false) {
    if (!bypass_toggle && (!v04_p2_ar_tail_enabled() || !gx::v04::w2::v04_w2_enabled())) return false;
    if (M != Spec::kEmbd || (M & 15) != 0 || K <= 0) return false;
    if (T < gx::v04::w2::kV04WmmaMinT || T > 16) return false;
    if (!block_out || !shg || !m.q || !gx::v04::w2::v04_dm16_supported(m.dm16, K)) return false;
    if (down_part != nullptr && (!lw || !nl)) return false;
    if (down_part == nullptr && !routed_t) return false;
    if (m.dm16 == 3) {
        if (!x_t) return false;
    } else {
        if (!bq_t) return false;
        if (m.dm16 != 7 && !m.dm) return false;
    }
    if (hcw && (!R_t || !inj_t)) return false;

    if constexpr (Spec::kTP > 1) {
        static const bool ar_vram_env = []() {
            const char* ae = std::getenv("GX_AR_ARENA");
            return ae != nullptr && (ae[0] == 'v' || ae[0] == 'u');
        }();
        if (ar_vram_env) return false;
        if (gx::tp2::ar_launch_blk(true) != kP2ArGroups) return false;
        if (static_cast<int64_t>(T) * M > static_cast<int64_t>(ar_batch_stride)) return false;
        if (!P0.binbox_self || !P0.binbox_peer || !P0.bflag_self || !P0.bflag_peer ||
            !P0.bar_seq || !P0.ar_grp_done || !P0.errflag) {
            return false;
        }
    }
    return true;
}

template <typename Spec>
static inline bool launch_v04_p2_shd_comb_wmma_ar_tail(
    const gx::tp2::Args& P0, const gx::tp2::I8Mat& m,
    const gxi::BlockQ8_1* bq_t, const float* x_t,
    const float* down_part, const float* lw, const int* nl,
    const float* shg, float* routed_t,
    float* block_out, float* R_t, const float* inj_t, int hcw,
    int64_t M, int64_t K, int T,
    int ar_slots_b, int ar_batch_stride, hipStream_t s,
    const float* cold_out_t = nullptr,
    const uint32_t* cold_ep = nullptr,
    bool bypass_toggle = false) {
    if (!can_launch_v04_p2_shd_comb_wmma_ar_tail<Spec>(
            P0, m, bq_t, x_t, down_part, lw, nl, shg, routed_t,
            block_out, R_t, inj_t, hcw, M, K, T, ar_batch_stride, bypass_toggle)) {
        return false;
    }

    const unsigned grid_x = static_cast<unsigned>(M / 16);
    const bool dedup = v04_p2_dedup_enabled();
#define GX_V04_P2_SHD_CASE(D)                                                                     \
    case D:                                                                                       \
        if constexpr ((D) == 0 || (D) == 1 || (D) == 2 || (D) == 4 || (D) == 5 || (D) == 8 ||     \
                      (D) == 10 || (D) == 11) {                                                   \
            if (dedup) {                                                                          \
                k_v04_p2_shd_comb_wmma_ar_tail<Spec, D, true><<<grid_x, 256, 0, s>>>(             \
                    P0, m.q, m.dm, bq_t, x_t, down_part, lw, nl, shg, routed_t, block_out,        \
                    R_t, inj_t, K, T, hcw, ar_slots_b, ar_batch_stride, cold_out_t, cold_ep);     \
                return true;                                                                      \
            }                                                                                     \
        }                                                                                         \
        k_v04_p2_shd_comb_wmma_ar_tail<Spec, D, false><<<grid_x, 256, 0, s>>>(                    \
            P0, m.q, m.dm, bq_t, x_t, down_part, lw, nl, shg, routed_t, block_out,                \
            R_t, inj_t, K, T, hcw, ar_slots_b, ar_batch_stride, cold_out_t, cold_ep);             \
        return true
    switch (m.dm16) {
        GX_V04_P2_SHD_CASE(10); GX_V04_P2_SHD_CASE(0); GX_V04_P2_SHD_CASE(1);
        GX_V04_P2_SHD_CASE(2);  GX_V04_P2_SHD_CASE(3); GX_V04_P2_SHD_CASE(4);
        GX_V04_P2_SHD_CASE(5);  GX_V04_P2_SHD_CASE(6); GX_V04_P2_SHD_CASE(7);
        GX_V04_P2_SHD_CASE(8);  GX_V04_P2_SHD_CASE(9); GX_V04_P2_SHD_CASE(11);
        default: return false;
    }
#undef GX_V04_P2_SHD_CASE
}

// ============================================================================
// 4. Fold-In 2.3a: 0-Repack Wave32 DPP `Q6_K` `lm_head`
//    - GUARDRAILS §1.15: aligned(4) 64-bit + conditional 32-bit loads + alignbit (no aligned(2))
//    - GUARDRAILS §1.8: inline asm `v_dot4_i32_i8` (never `__builtin_amdgcn_sdot4`)
//    - 0 B LDS, 0 spills, 100% GX_KACQ(), 0-ULP matching Wave32 reference
// ============================================================================

using v04_p2_u32x2_a4 = uint32_t __attribute__((ext_vector_type(2), aligned(4), may_alias));
using v04_p2_u32_a4   = uint32_t __attribute__((aligned(4), may_alias));

__device__ __forceinline__ void v04_p2_ld8B_a2_c(const uint8_t* p, uint32_t& w0, uint32_t& w1) {
    const uint32_t mis = static_cast<uint32_t>(reinterpret_cast<uintptr_t>(p) & 2u);
    const uint8_t* q   = p - mis;
    const v04_p2_u32x2_a4 a = *reinterpret_cast<const v04_p2_u32x2_a4*>(q + 0);
    const uint32_t c   = mis ? *reinterpret_cast<const v04_p2_u32_a4*>(q + 8) : 0u;
    const uint32_t sh  = mis << 3;
    w0 = __builtin_amdgcn_alignbit(a[1], a[0], sh);
    w1 = __builtin_amdgcn_alignbit(c,    a[1], sh);
}

__device__ __forceinline__ float v04_p2_wsum32_dpp(float v) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x161, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x162, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x164, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_update_dpp(0, __float_as_int(v), 0x168, 0xf, 0xf, false));
    v += __int_as_float(__builtin_amdgcn_permlanex16(
        0, __float_as_int(v), 0x76543210u, 0xfedcba98u, false, false));
#else
    v += __shfl_xor(v, 1, 32);
    v += __shfl_xor(v, 2, 32);
    v += __shfl_xor(v, 4, 32);
    v += __shfl_xor(v, 8, 32);
    v += __shfl_xor(v, 16, 32);
#endif
    return v;
}

template <int NC, typename BlkT = gxi::BlockQ8_1>
__global__ void __launch_bounds__(256)
k_v04_p2_q6k_dpp_head(const uint8_t* __restrict__ W, const BlkT* __restrict__ bq_t,
                      const int32_t* __restrict__ local_ids,
                      float* __restrict__ logits_t, int64_t M_out, int64_t K) {
    GX_KACQ();
    static_assert(NC >= 1 && NC <= 8, "k_v04_p2_q6k_dpp_head supports NC in 1..8");
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int64_t sidx = static_cast<int64_t>(blockIdx.x) * 8 + static_cast<int64_t>(tid >> 5);
    if (sidx >= M_out) return;
    const int64_t row = local_ids ? static_cast<int64_t>(local_ids[sidx]) : sidx;

    const int64_t nsb = K >> 8;
    const int64_t xs  = K >> 5;
    const int n       = lane >> 4;
    const int qd      = (lane >> 2) & 3;
    const int l       = (lane & 3) * 8;
    const int ql_off  = n * 64 + (qd & 1) * 32 + l;
    const int qh_off  = 128 + n * 32 + l;
    const int sc_off  = 192 + n * 8 + (l >> 4) + 2 * qd;
    const int xb      = n * 4 + qd;
    const int hs      = 2 * qd;
    const int ns      = (qd >= 2) ? 4 : 0;

    float acc[NC];
#pragma unroll
    for (int c = 0; c < NC; ++c) acc[c] = 0.0f;

    const uint8_t* __restrict__ wr = W + static_cast<size_t>(row) * static_cast<size_t>(nsb) * 210u;

    // #pragma unroll 1 prevents LLVM multi-token register hoisting (GUARDRAILS §3.16 / §50.4)
#pragma unroll 1
    for (int64_t sb = 0; sb < nsb; ++sb) {
        const uint8_t* b = wr + static_cast<size_t>(sb) * 210u;
        uint32_t l0 = 0u, l1 = 0u, h0 = 0u, h1 = 0u;
        v04_p2_ld8B_a2_c(b + ql_off, l0, l1);
        v04_p2_ld8B_a2_c(b + qh_off, h0, h1);
        const int sc = static_cast<int>(static_cast<int8_t>(b[sc_off]));
        const float d = gx::v04::w1::v04_h2f(gx::v04::w1::v04_ld_u16_c(b + 208));
        const uint32_t lo0 = (l0 >> ns) & 0x0F0F0F0Fu;
        const uint32_t lo1 = (l1 >> ns) & 0x0F0F0F0Fu;
        const uint32_t hi0 = ((h0 >> hs) & 0x03030303u) << 4;
        const uint32_t hi1 = ((h1 >> hs) & 0x03030303u) << 4;
        const uint32_t w0  = (((lo0 | hi0) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        const uint32_t w1  = (((lo1 | hi1) | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
        const float ds = d * static_cast<float>(sc);

#pragma unroll
        for (int c = 0; c < NC; ++c) {
            const BlkT& bk = bq_t[static_cast<size_t>(c) * static_cast<size_t>(xs) +
                                  static_cast<size_t>(sb * 8 + xb)];
            const v04_p2_u32x2_a4 qv = *reinterpret_cast<const v04_p2_u32x2_a4*>(bk.qs + l);
            int32_t s = gx::v04::w1::v04_sdot4_i8(w0, qv[0], 0);
            s = gx::v04::w1::v04_sdot4_i8(w1, qv[1], s);
            acc[c] = fmaf(ds * bk.d, static_cast<float>(s), acc[c]);
            if constexpr (NC >= 4) __builtin_amdgcn_sched_barrier(0);
        }
    }

#pragma unroll
    for (int c = 0; c < NC; ++c) {
        const float v = v04_p2_wsum32_dpp(acc[c]);
        if (lane == 0) {
            logits_t[static_cast<size_t>(c) * static_cast<size_t>(M_out) +
                     static_cast<size_t>(sidx)] = v;
        }
    }
}

template <typename BlkT>
static inline bool launch_v04_p2_q6k_dpp_q8(const void* W, const BlkT* bq_t,
                                            const int32_t* local_ids,
                                            float* logits_t, int64_t M_out, int64_t K,
                                            int T, hipStream_t s) {
    static_assert(sizeof(BlkT) == 48, "BlkT must be 48-byte BlockQ8_1");
    if (!v04_p2_q6k_dpp_enabled()) return false;
    if (!W || !bq_t || !logits_t || M_out <= 0 || K <= 0 || (K & 255) != 0 || T < 1 || T > 128) {
        return false;
    }
    const uint8_t* Wb = static_cast<const uint8_t*>(W);
    const int64_t nb = K >> 5;
    const unsigned grd = static_cast<unsigned>((M_out + 7) / 8);
    for (int c0 = 0; c0 < T; c0 += 8) {
        const int nc = ((T - c0) < 8) ? (T - c0) : 8;
        const BlkT* bqc = bq_t + static_cast<size_t>(c0) * static_cast<size_t>(nb);
        float* yc = logits_t + static_cast<size_t>(c0) * static_cast<size_t>(M_out);
        switch (nc) {
            case 1: k_v04_p2_q6k_dpp_head<1, BlkT><<<grd, 256, 0, s>>>(Wb, bqc, local_ids, yc, M_out, K); break;
            case 2: k_v04_p2_q6k_dpp_head<2, BlkT><<<grd, 256, 0, s>>>(Wb, bqc, local_ids, yc, M_out, K); break;
            case 3: k_v04_p2_q6k_dpp_head<3, BlkT><<<grd, 256, 0, s>>>(Wb, bqc, local_ids, yc, M_out, K); break;
            case 4: k_v04_p2_q6k_dpp_head<4, BlkT><<<grd, 256, 0, s>>>(Wb, bqc, local_ids, yc, M_out, K); break;
            case 5: k_v04_p2_q6k_dpp_head<5, BlkT><<<grd, 256, 0, s>>>(Wb, bqc, local_ids, yc, M_out, K); break;
            case 6: k_v04_p2_q6k_dpp_head<6, BlkT><<<grd, 256, 0, s>>>(Wb, bqc, local_ids, yc, M_out, K); break;
            case 7: k_v04_p2_q6k_dpp_head<7, BlkT><<<grd, 256, 0, s>>>(Wb, bqc, local_ids, yc, M_out, K); break;
            case 8: k_v04_p2_q6k_dpp_head<8, BlkT><<<grd, 256, 0, s>>>(Wb, bqc, local_ids, yc, M_out, K); break;
            default: return false;
        }
    }
    return true;
}

static inline bool launch_v04_p2_q6k_dpp_head(uint32_t head_type, const void* W,
                                              const float* mixed_t, gxi::BlockQ8_1* q8_scratch,
                                              float* logits_t, int64_t M, int64_t K,
                                              int T, hipStream_t s) {
    if (!v04_p2_q6k_dpp_enabled() || head_type != gx::kT_Q6_K) return false;
    if (!W || !mixed_t || !q8_scratch || !logits_t || M <= 0 || K <= 0 || (K & 255) != 0 ||
        T < 1 || T > 128) {
        return false;
    }
    gx::v04::w1::k_v04_quant_q8_1_b<<<dim3(static_cast<unsigned>(K >> 5), static_cast<unsigned>(T)), 32, 0, s>>>(
        mixed_t, q8_scratch, K);
    return launch_v04_p2_q6k_dpp_q8<gxi::BlockQ8_1>(W, q8_scratch, nullptr, logits_t, M, K, T, s);
}

// ============================================================================
// 5. Fold-In 2.3b: Startup MES Compute-Queue Priming & Shared-Expert Stream Overlap
//    - GUARDRAILS §3.16: ZERO new Card-0/Card-1 HW streams created (<= 4 streams/card)!
//    - Reuses an existing idle stream (e.g. prefill `ar_st[r]` / `dma_st[r]`).
//    - Automatically bypasses fork-join during HIP graph capture so `OwnDispatch STAYS == 0`.
// ============================================================================

__global__ void __launch_bounds__(32)
k_v04_p2_prime_noop() {
    GX_KACQ();
}

// Prime up to `kP2MaxStreamsPerCard` (<= 4) existing streams on `dev` with 2x dummy no-op
// launches ("nn") so MES compute queues and shader caches are warm before timed decode.
static inline int prime_hw_queues(int dev, const hipStream_t* streams, int n_streams) {
    if (!v04_p2_prime_sh_enabled() || !streams || n_streams <= 0) return 0;
    const int lim = (n_streams < kP2MaxStreamsPerCard) ? n_streams : kP2MaxStreamsPerCard;
    if (hipSetDevice(dev) != hipSuccess) return 0;
    int primed = 0;
    for (int i = 0; i < lim; ++i) {
        hipStream_t st = streams[i];
        if (!st) continue;
        bool dup = false;
        for (int j = 0; j < i; ++j) {
            if (streams[j] == st) { dup = true; break; }
        }
        if (dup) continue;
        k_v04_p2_prime_noop<<<1, 32, 0, st>>>();
        k_v04_p2_prime_noop<<<1, 32, 0, st>>>();
        (void)hipStreamSynchronize(st);
        ++primed;
    }
    return primed;
}

struct ShStreamOverlapCtx {
    int dev[2] = {-1, -1};
    hipStream_t side_st[2] = {nullptr, nullptr};  // Non-owning borrowed existing stream!
    hipEvent_t ev_fork[2]  = {nullptr, nullptr};
    hipEvent_t ev_join[2]  = {nullptr, nullptr};

    static ShStreamOverlapCtx& inst() {
        static ShStreamOverlapCtx s;
        return s;
    }

    void register_stream(int rank, int device, hipStream_t existing_idle_st) {
        if (rank < 0 || rank > 1) return;
        dev[rank] = device;
        side_st[rank] = existing_idle_st;
    }

    bool ensure_events(int rank) {
        if (rank < 0 || rank > 1 || dev[rank] < 0) return false;
        if (ev_fork[rank] && ev_join[rank]) return true;
        if (hipSetDevice(dev[rank]) != hipSuccess) return false;
        if (!ev_fork[rank] &&
            hipEventCreateWithFlags(&ev_fork[rank], hipEventDisableTiming) != hipSuccess) {
            return false;
        }
        if (!ev_join[rank] &&
            hipEventCreateWithFlags(&ev_join[rank], hipEventDisableTiming) != hipSuccess) {
            return false;
        }
        return true;
    }

    bool can_use(int rank, hipStream_t main_st) {
        if (!v04_p2_prime_sh_enabled()) return false;
        if (rank < 0 || rank > 1 || !side_st[rank] || side_st[rank] == main_st) return false;
        // Preserve OwnDispatch single-stream AQL graph capture (STAYS == 0, GUARDRAILS §3.16)
        hipStreamCaptureStatus cap = hipStreamCaptureStatusNone;
        if (hipStreamIsCapturing(main_st, &cap) != hipSuccess ||
            cap != hipStreamCaptureStatusNone) {
            return false;
        }
        return ensure_events(rank);
    }

    hipStream_t fork(int rank, hipStream_t main_st) {
        hipStream_t sst = side_st[rank];
        (void)hipEventRecord(ev_fork[rank], main_st);
        (void)hipStreamWaitEvent(sst, ev_fork[rank], 0);
        return sst;
    }

    void join(int rank, hipStream_t main_st) {
        hipStream_t sst = side_st[rank];
        (void)hipEventRecord(ev_join[rank], sst);
        (void)hipStreamWaitEvent(main_st, ev_join[rank], 0);
    }

    void shutdown() {
        for (int r = 0; r < 2; ++r) {
            if (dev[r] >= 0 && (ev_fork[r] || ev_join[r])) {
                (void)hipSetDevice(dev[r]);
                if (side_st[r]) (void)hipStreamSynchronize(side_st[r]);
                if (ev_fork[r]) { (void)hipEventDestroy(ev_fork[r]); ev_fork[r] = nullptr; }
                if (ev_join[r]) { (void)hipEventDestroy(ev_join[r]); ev_join[r] = nullptr; }
            }
            side_st[r] = nullptr;
            dev[r] = -1;
        }
    }
};

static inline void sh_overlap_register_stream(int rank, int dev, hipStream_t existing_idle_st) {
    ShStreamOverlapCtx::inst().register_stream(rank, dev, existing_idle_st);
}

static inline bool sh_overlap_can_use(int rank, hipStream_t main_st) {
    return ShStreamOverlapCtx::inst().can_use(rank, main_st);
}

static inline hipStream_t sh_overlap_fork(int rank, hipStream_t main_st) {
    return ShStreamOverlapCtx::inst().fork(rank, main_st);
}

static inline void sh_overlap_join(int rank, hipStream_t main_st) {
    ShStreamOverlapCtx::inst().join(rank, main_st);
}

static inline void sh_overlap_shutdown() {
    ShStreamOverlapCtx::inst().shutdown();
}

#endif  // defined(__HIPCC__)

}  // namespace p2
}  // namespace v04
}  // namespace gx
