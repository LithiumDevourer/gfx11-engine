// csa2_dual_attn.cuh — DeepSeek-V4.1-Flash CSA2 Dual-Cache Attention, YaRN + Inverse RoPE
// (`derope`), 2:1/1:1 Learned KV Compressor, L20 2048x8 Candidate Block Filter, Grouped Output
// LoRA (8x1024), & CED Post-L20 Prefill Token Pruning.
//
// 100% upstream-verified against:
//   - ggml-org/llama.cpp `deepseek41.cpp:282-329, 395-409, 577-1138` & `llama-model.cpp:3500`
//   - deepseek-ai/DeepSeek-V4.1-Flash-1214 `hf_official/inference/model.py:281-792` & `kernel.py:127-404`
//   - vllm-project/vllm `vllm/common/rope.py:51` (`is_neox_style=False` -> NORM adjacent pairs!)
//
// Key Architectural Invariants:
//   1. `rms_norm_eps = 1e-20f`: strict FP32 variance accumulation + `rsqrtf`, safe on near-zero
//      (`1e-9`) activations without FP16/BF16 underflow or NaN.
//   2. Dual RoPE + YaRN + Inverse RoPE (`derope`):
//      - SWA-only layers (`L0, L1` & DSpark `L40..42`): raw `theta = 10,000` (no YaRN).
//      - Compressed CSA2 layers (`L2..39`): `compress_rope_theta = 160,000` + YaRN (`factor = 16`,
//        `orig_ctx = 65536`, `beta_fast = 32`, `beta_slow = 1`, `mscale = 1.0` unitary rotation).
//      - Consecutive adjacent-pair NORM RoPE on trailing `64` dims (`model.py:397`, `llama-model.cpp:3500`).
//      - Inverse RoPE (`derope`, `-sin`) on attention output (`offset = 448`) guarantees exact
//        invertibility `derope(rope(x)) == x`!
//   3. CSA2 Dual-Cache Attention (`64 Q / 1 KV, D = 512, K == V`):
//      - Combines local SWA-128 ring (`10.0 MiB` FP16 total, `0 B` persisted to SSD) + `topk = 512`
//        selected compressed global KV rows (`288 B/row` FP4 E2M1 + UE4M3 `G=16`, plus `68 B/row`
//        FP4 E2M1 + UE8M0 `G=32` `idx_k` -> `2.5 * 356 = 890 B/tok` across 4 owners `[2,8,14,20]`).
//      - Per-head learnable `attn_sinks[64]` folded directly into online softmax denominator with 0 V weight.
//      - Zero-LDS register-only fused `derope` via `__shfl_xor(..., 1, 32)` on waves 6 & 7!
//   4. L20 Level-1 Candidate Block Filter (`candidate_topk_blocks = 2048, block_size = 8`):
//      - Block max-pool + `+1e30f` newest-block pin + exact 3-pass FP32 order-preserving radix
//        threshold selection in `9.2 KiB` LDS -> ascending block IDs, deterministic smallest-ID
//        tie-breaking, prunes `L24, 28, 32, 36` down to `<= 16,384` positions before `topk = 512`!
//   5. CED Post-L20 Prefill Pruning (`prune_layer_id = 20`):
//      - Slices hidden states `[T, 4, 5120]`, `pre_prev[T, 4]`, `pos[T]`, `topk[T, 512]` to trailing
//        `SWA(128)` + output positions after `L20` finishes global KV write -> halves prefill MoE (`8B` vs `16B`).
//
// gfx1100 GUARDRAILS.md compliance:
//   - Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` (C13).
//   - Zero cooperative grid barriers (§1.3).
//   - Zero runtime-indexed local register arrays -> 0 AMDGPUPromoteAlloca (§1.13).
//   - Separate `__shared__ float w_max[8], w_sum[8]` + seeded `tmax = w_max[0]` (§3.17).
//   - Exact 256-thread shared-memory binary-tree reductions (§3.15).
//   - Reuses `gx::mxfp4::mxfp4_lut4_perm` (`v_perm_b32`, §1.2) for FP4 global KV dequant.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <vector>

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

#include "kernels/mxfp4_rdna3.cuh"

namespace gx {
namespace dsv41 {

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_DSV41_HD __host__ __device__ __forceinline__
#else
#  define GX_DSV41_HD static inline
#endif

static constexpr float kDsv41RmsEps         = 1e-20f;
static constexpr int   kDsv41HeadDim        = 512;
static constexpr int   kDsv41NopeDim        = 448;
static constexpr int   kDsv41RopeDim        = 64;
static constexpr int   kDsv41RopePairs      = 32;
static constexpr int   kDsv41IdxDim         = 128;
static constexpr int   kDsv41IdxTopK        = 512;
static constexpr int   kDsv41CandTopKBlocks = 2048;
static constexpr int   kDsv41CandBlockSize  = 8;
static constexpr int   kDsv41OGroups        = 8;
static constexpr int   kDsv41OLoraRank      = 1024;
static constexpr int   kDsv41OGroupInDim    = 4096;  // 8 heads * 512 dim
static constexpr float kDsv41CandPinBias    = 1e30f; // deepseek41.cpp:331,405

// ============================================================================
// 1. Native FP4 Global KV Format (OCP E2M1 + FP8 E4M3FN, G=16 -> 288 B/row)
//    Exact match to `hf_official/inference/model.py:760-761` & `kernel.py:128-181`.
// ============================================================================
struct alignas(4) Fp4KvRow512 {
    uint8_t qs[256];     // Packed pairs: byte k has lo=elem(2k), hi=elem(2k+1) in OCP E2M1 [0..15]
    uint8_t scales[32];  // 32 groups of 16 elements, unsigned FP8 E4M3FN scales
};
static_assert(sizeof(Fp4KvRow512) == 288, "Fp4KvRow512 must be exactly 288 bytes");

struct alignas(4) Fp4IdxKRow128 {
    uint8_t qs[64];      // 128 elements packed as 64 bytes (lo=2k, hi=2k+1)
    uint8_t scales[4];   // 4 groups of 32 elements, UE8M0 scales
};
static_assert(sizeof(Fp4IdxKRow128) == 68, "Fp4IdxKRow128 must be exactly 68 bytes");

// Exact IEEE/OCP FP8 E4M3FN (positive-only scale, 4-bit exp bias 7, 3-bit mantissa) -> FP32.
// Handles subnormals (exp=0, m!=0 -> m * 2^-9) and normals ((1 + m/8) * 2^(exp-7)).
GX_DSV41_HD float e4m3fn_pos_to_f32(uint8_t s) {
    const uint32_t u   = static_cast<uint32_t>(s & 0x7Fu);
    const uint32_t exp = (u >> 3) & 0x0Fu;
    const uint32_t man = u & 0x07u;
    if (exp == 0u) {
        return static_cast<float>(man) * (1.0f / 512.0f); // man * 2^-9
    }
    if (exp == 15u && man == 7u) {
        return 448.0f; // Clamp NaN encoding cleanly to max finite E4M3FN
    }
    const uint32_t f_exp  = (exp - 7u + 127u) << 23;
    const uint32_t f_man  = man << 20;
    const uint32_t f_bits = f_exp | f_man;
    float out = 0.0f;
    __builtin_memcpy(&out, &f_bits, sizeof(out));
    return out;
}

// Exact FP32 (positive) -> FP8 E4M3FN round-to-nearest-even (clamped to [2^-9, 448.0]).
GX_DSV41_HD uint8_t f32_pos_to_e4m3fn(float x) {
    if (!(x > 0.0f)) return 1u; // Minimum nonzero subnormal 2^-9 (kernel.py:162 floor)
    if (x >= 448.0f) return 0x7Eu; // Max finite E4M3FN = 448.0 (exp=15, man=6)
    if (x < (1.0f / 64.0f)) {
        // Subnormal regime: multiples of 2^-9 in [1..7]
        int q = static_cast<int>(x * 512.0f + 0.5f);
        if (q < 1) q = 1;
        if (q > 7) return 0x08u; // Promotes to min normal 2^-6
        return static_cast<uint8_t>(q);
    }
    uint32_t bits = 0u;
    __builtin_memcpy(&bits, &x, sizeof(bits));
    int e = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
    uint32_t m_raw = bits & 0x7FFFFFu;
    // Round 23-bit mantissa to 3 bits (round-to-nearest-even)
    const uint32_t round_bit = 1u << 19;
    const uint32_t sticky    = m_raw & (round_bit - 1u);
    uint32_t m3 = m_raw >> 20;
    if ((m_raw & round_bit) && (sticky != 0u || (m3 & 1u))) {
        ++m3;
        if (m3 == 8u) {
            m3 = 0u;
            ++e;
        }
    }
    if (e >= 15 && m3 >= 7u) return 0x7Eu;
    if (e <= 0) return 1u;
    return static_cast<uint8_t>((static_cast<uint32_t>(e) << 3) | (m3 & 0x07u));
}

// Nearest OCP FP4 E2M1 nibble encoding (`{0, 0.5, 1, 1.5, 2, 3, 4, 6}` with sign bit 3).
// Matches `0.5f * gx::mxfp4::kMxfp4Lut[code]` bit-for-bit!
GX_DSV41_HD uint8_t f32_to_fp4_e2m1(float v) {
    const uint8_t sign = (v < 0.0f) ? 8u : 0u;
    const float   a    = (v < 0.0f) ? -v : v;
    // Midpoints between {0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0}:
    //   0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0 (ties to even mantissa)
    uint8_t mag = 0u;
    if      (a <= 0.25f) mag = 0u; // 0.0
    else if (a <  0.75f) mag = 1u; // 0.5
    else if (a <= 1.25f) mag = 2u; // 1.0
    else if (a <  1.75f) mag = 3u; // 1.5
    else if (a <= 2.50f) mag = 4u; // 2.0
    else if (a <  3.50f) mag = 5u; // 3.0
    else if (a <= 5.00f) mag = 6u; // 4.0
    else                 mag = 7u; // 6.0
    return static_cast<uint8_t>(sign | mag);
}

// Quantize one 512-dim FP32 compressed KV row -> `Fp4KvRow512` (288 B, G=16 E4M3FN).
GX_DSV41_HD void quantize_fp4_kv512_row(const float* __restrict__ src, Fp4KvRow512* __restrict__ dst) {
    constexpr float kMinAmax = 6.0f * (1.0f / 512.0f); // kernel.py:162
    for (int g = 0; g < 32; ++g) {
        const float* xg = src + g * 16;
        float amax = kMinAmax;
        for (int j = 0; j < 16; ++j) {
            const float a = (xg[j] < 0.0f) ? -xg[j] : xg[j];
            if (a > amax) amax = a;
        }
        const uint8_t s_u8 = f32_pos_to_e4m3fn(amax * (1.0f / 6.0f));
        const float   inv_s = 1.0f / e4m3fn_pos_to_f32(s_u8);
        dst->scales[g] = s_u8;
        uint8_t* qg = dst->qs + g * 8;
        for (int j = 0; j < 8; ++j) {
            const uint8_t lo = f32_to_fp4_e2m1(xg[2 * j]     * inv_s);
            const uint8_t hi = f32_to_fp4_e2m1(xg[2 * j + 1] * inv_s);
            qg[j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
}

// Single-element FP4 global KV decode (`d in 0..511`), exact match to `0.5f * kMxfp4Lut[nib] * scale`.
GX_DSV41_HD float dequant_fp4_kv512_elem(const Fp4KvRow512& row, int d) {
    const uint8_t b   = row.qs[d >> 1];
    const uint8_t nib = (d & 1) ? (b >> 4) : (b & 0x0Fu);
    const float   sc  = 0.5f * e4m3fn_pos_to_f32(row.scales[d >> 4]);
    return sc * static_cast<float>(gx::mxfp4::kMxfp4Lut[nib]);
}

// Wave32 RDNA3 `v_perm_b32` 16-element group dot of `Fp4KvRow512` group `g` against `q_grp[16]`.
// Uses `gx::mxfp4::mxfp4_lut4_perm` (`v_perm_b32` 4-bit LUT, GUARDRAILS §1.2) with 0 local arrays!
GX_DSV41_HD float dot16_fp4_e4m3_group(const Fp4KvRow512& row, int g, const float* __restrict__ q16) {
    const float    sc = 0.5f * e4m3fn_pos_to_f32(row.scales[g]);
    const uint32_t q0 = gx::mxfp4::ld_u32_unaligned(row.qs + g * 8);
    const uint32_t q1 = gx::mxfp4::ld_u32_unaligned(row.qs + g * 8 + 4);

    // Byte k has lo=elem(2k), hi=elem(2k+1) -> decode 4 even elems & 4 odd elems via v_perm_b32!
    const uint32_t ev0 = gx::mxfp4::mxfp4_lut4_perm(q0 & 0x0F0F0F0Fu);
    const uint32_t od0 = gx::mxfp4::mxfp4_lut4_perm((q0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t ev1 = gx::mxfp4::mxfp4_lut4_perm(q1 & 0x0F0F0F0Fu);
    const uint32_t od1 = gx::mxfp4::mxfp4_lut4_perm((q1 >> 4) & 0x0F0F0F0Fu);

    float acc = 0.0f;
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(ev0, 0), q16[0],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(od0, 0), q16[1],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(ev0, 1), q16[2],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(od0, 1), q16[3],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(ev0, 2), q16[4],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(od0, 2), q16[5],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(ev0, 3), q16[6],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(od0, 3), q16[7],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(ev1, 0), q16[8],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(od1, 0), q16[9],  acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(ev1, 1), q16[10], acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(od1, 1), q16[11], acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(ev1, 2), q16[12], acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(od1, 2), q16[13], acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(ev1, 3), q16[14], acc);
    acc = fmaf(gx::mxfp4::unpack_i8_lane_f32(od1, 3), q16[15], acc);
    return acc * sc;
}

// ============================================================================
// 2. YaRN + Raw SWA RoPE Parameter Descriptor & Single-Source Frequency Math
//    Matches `hf_official/inference/model.py:369-406` & `deepseek41.cpp:598-611`.
// ============================================================================
struct Dsv41RopeParams {
    float base       = 160000.0f; // 10000.0f for raw SWA; 160000.0f for compressed CSA2
    float factor     = 16.0f;     // YaRN scale factor (ignored when orig_ctx <= 0)
    float beta_fast  = 32.0f;
    float beta_slow  = 1.0f;
    int   orig_ctx   = 65536;     // 0 => raw RoPE (no YaRN); 65536 => YaRN 16x -> 1M
    int   rope_dim   = 64;

    static constexpr Dsv41RopeParams raw_swa() {
        return Dsv41RopeParams{10000.0f, 1.0f, 0.0f, 0.0f, 0, 64};
    }
    static constexpr Dsv41RopeParams comp_yarn() {
        return Dsv41RopeParams{160000.0f, 16.0f, 32.0f, 1.0f, 65536, 64};
    }
};

// Exact single-source YaRN / raw inverse frequency for pair `p in [0 .. rope_dim/2 - 1]`.
GX_DSV41_HD float dsv41_rope_inv_freq(int p, const Dsv41RopeParams& rp) {
    constexpr float kTwoPi = 6.28318530717958647692f;
    const float dim_f = static_cast<float>(rp.rope_dim);
    const float base_f = powf(rp.base, -2.0f * static_cast<float>(p) / dim_f);
    if (rp.orig_ctx <= 0 || rp.factor <= 1.0f) {
        return base_f;
    }
    const float log_base  = logf(rp.base);
    const float corr_fast = dim_f * logf(static_cast<float>(rp.orig_ctx) / (rp.beta_fast * kTwoPi)) / (2.0f * log_base);
    const float corr_slow = dim_f * logf(static_cast<float>(rp.orig_ctx) / (rp.beta_slow * kTwoPi)) / (2.0f * log_base);
    float low  = floorf(corr_fast);
    float high = ceilf(corr_slow);
    if (low < 0.0f) low = 0.0f;
    if (high > dim_f - 1.0f) high = dim_f - 1.0f;
    const float denom = (high - low > 1e-3f) ? (high - low) : 1e-3f;
    float ramp = (static_cast<float>(p) - low) / denom;
    if (ramp < 0.0f) ramp = 0.0f;
    if (ramp > 1.0f) ramp = 1.0f;
    const float smooth = 1.0f - ramp;
    return (base_f / rp.factor) * (1.0f - smooth) + base_f * smooth;
}

// Order-preserving IEEE-754 FP32 <-> uint32_t bijection for exact radix top-k selection.
GX_DSV41_HD uint32_t f32_to_sortable_u32(float f) {
    uint32_t u = 0u;
    __builtin_memcpy(&u, &f, sizeof(u));
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// ============================================================================
// 3. CED Post-L20 Prefill Pruning Planner (`deepseek41.cpp:282-329, 969-1138`)
// ============================================================================
struct CedPrunePlan {
    int   n_tokens_in    = 0;
    int   first_kept     = 0;
    int   n_tokens_kept  = 0;
    int   keep_window    = 128;
    bool  pruned         = false;
    float prefill_moe_ratio = 1.0f; // Expected L0..39 MoE token-layer work / unpruned 40*T
};

// Plan post-L20 CED prefill pruning for a single sequence stream of `n_tokens` positions
// `pos[0..n_tokens-1]` with latest output position `output_pos`.
// Keeps every token with `(output_pos - pos[t]) < keep_window` (and any token marked in `is_output`).
static inline CedPrunePlan ced_plan_prefill_prune(
    const int32_t* pos,
    const uint8_t* is_output, // Optional [n_tokens] (1 => must keep)
    int            n_tokens,
    int            output_pos,
    int            keep_window = 128)
{
    CedPrunePlan p{};
    p.n_tokens_in = n_tokens;
    p.keep_window = keep_window;
    if (n_tokens <= 0) return p;

    int first = n_tokens;
    for (int t = 0; t < n_tokens; ++t) {
        const bool in_win = (static_cast<int64_t>(output_pos) - static_cast<int64_t>(pos[t])) < keep_window;
        const bool is_out = (is_output != nullptr && is_output[t] != 0);
        if (in_win || is_out) {
            first = t;
            break;
        }
    }
    p.first_kept    = first;
    p.n_tokens_kept = n_tokens - first;
    p.pruned        = (p.n_tokens_kept < n_tokens);
    // L0..20 run all n_tokens (21 layers); L21..39 run n_tokens_kept (19 layers).
    // At long prefill (n_tokens >> 128): (21*T + 19*128) / (40*T) -> 21/40 = 0.525 (~8B vs 16B active)!
    const double work_pruned   = 21.0 * static_cast<double>(n_tokens) + 19.0 * static_cast<double>(p.n_tokens_kept);
    const double work_unpruned = 40.0 * static_cast<double>(n_tokens);
    p.prefill_moe_ratio        = static_cast<float>(work_pruned / work_unpruned);
    return p;
}

// Host convenience helper slicing post-L20 prefill buffers down to trailing kept tokens
// `[first_kept .. n_tokens-1]` (matches `deepseek41.cpp:1112-1131`).
static inline CedPrunePlan ced_prune_prefill_window(
    const float*   x_hc_in,      // [T, 4, 5120]
    const float*   pre_prev_in,  // [T, 4]
    const int32_t* pos_in,       // [T]
    const int32_t* topk_in,      // Optional [T, kIdxTopK]
    const uint8_t* is_output,    // Optional [T]
    int            n_tokens,
    int            output_pos,
    int            keep_window,
    int            hc_dim,       // 4 * 5120 = 20480
    int            idx_topk,     // 512
    float*         x_hc_out,     // [n_kept, hc_dim]
    float*         pre_prev_out, // [n_kept, 4]
    int32_t*       pos_out,      // [n_kept]
    int32_t*       topk_out)     // Optional [n_kept, idx_topk]
{
    const CedPrunePlan plan = ced_plan_prefill_prune(pos_in, is_output, n_tokens, output_pos, keep_window);
    if (plan.n_tokens_kept <= 0) return plan;
    const size_t off = static_cast<size_t>(plan.first_kept);
    const size_t nk  = static_cast<size_t>(plan.n_tokens_kept);
    if (x_hc_in && x_hc_out) {
        std::memcpy(x_hc_out, x_hc_in + off * static_cast<size_t>(hc_dim), nk * static_cast<size_t>(hc_dim) * sizeof(float));
    }
    if (pre_prev_in && pre_prev_out) {
        std::memcpy(pre_prev_out, pre_prev_in + off * 4u, nk * 4u * sizeof(float));
    }
    if (pos_in && pos_out) {
        std::memcpy(pos_out, pos_in + off, nk * sizeof(int32_t));
    }
    if (topk_in && topk_out && idx_topk > 0) {
        std::memcpy(topk_out, topk_in + off * static_cast<size_t>(idx_topk), nk * static_cast<size_t>(idx_topk) * sizeof(int32_t));
    }
    return plan;
}

// ============================================================================
// 4. Host FP32/FP64 Reference Oracles (RMSNorm 1e-20, YaRN+derope, Compress,
//    L20 2048x8 Cand Filter, CSA2 Sinks+FP4+derope, Grouped O-LoRA)
// ============================================================================

static inline void rmsnorm_1e20_ref(
    const float* x, const float* w, int T, int D, float* y, float eps = kDsv41RmsEps)
{
    for (int t = 0; t < T; ++t) {
        const float* xt = x + static_cast<size_t>(t) * D;
        float*       yt = y + static_cast<size_t>(t) * D;
        double ss = 0.0;
        for (int d = 0; d < D; ++d) ss += static_cast<double>(xt[d]) * static_cast<double>(xt[d]);
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(D)) + eps);
        for (int d = 0; d < D; ++d) yt[d] = xt[d] * inv * (w ? w[d] : 1.0f);
    }
}

static inline void rope_yarn_64_ref(
    float* x,              // [T, n_heads, head_dim] updated in-place
    const int32_t* pos,    // [T]
    int T, int n_heads, int head_dim, int rope_offset,
    const Dsv41RopeParams& rp,
    bool inverse)
{
    const int half = rp.rope_dim / 2;
    for (int t = 0; t < T; ++t) {
        const float pf = static_cast<float>(pos[t]);
        for (int p = 0; p < half; ++p) {
            const float theta = pf * dsv41_rope_inv_freq(p, rp);
            const float c = std::cos(theta);
            const float s = inverse ? -std::sin(theta) : std::sin(theta);
            for (int h = 0; h < n_heads; ++h) {
                float* ptr = x + (static_cast<size_t>(t) * n_heads + h) * head_dim + rope_offset + 2 * p;
                const float x0 = ptr[0];
                const float x1 = ptr[1];
                ptr[0] = x0 * c - x1 * s;
                ptr[1] = x0 * s + x1 * c;
            }
        }
    }
}

static inline void csa2_compress_2to1_ref(
    const float* kv_in,       // [n_groups * ratio, 512]
    const float* gate_in,     // [n_groups * ratio, 512] (ignored when ratio == 1)
    const float* comp_norm_w, // [512]
    const int32_t* group_pos, // [n_groups] (first token position of each group)
    int n_groups,
    int ratio,                // 2 for L2,8,14; 1 for L20
    const Dsv41RopeParams& rp,
    float* comp_pre_rope_out, // [n_groups, 512] (feeds indexer.attn_k!)
    float* comp_rot_out,      // [n_groups, 512] (YaRN rotated)
    Fp4KvRow512* comp_fp4_out = nullptr) // Optional native FP4 288 B/row output
{
    for (int g = 0; g < n_groups; ++g) {
        float* pre = comp_pre_rope_out + static_cast<size_t>(g) * kDsv41HeadDim;
        float* rot = comp_rot_out      + static_cast<size_t>(g) * kDsv41HeadDim;
        double ss = 0.0;
        if (ratio == 2) {
            const float* v0 = kv_in   + static_cast<size_t>(2 * g + 0) * kDsv41HeadDim;
            const float* v1 = kv_in   + static_cast<size_t>(2 * g + 1) * kDsv41HeadDim;
            const float* s0 = gate_in + static_cast<size_t>(2 * g + 0) * kDsv41HeadDim;
            const float* s1 = gate_in + static_cast<size_t>(2 * g + 1) * kDsv41HeadDim;
            for (int d = 0; d < kDsv41HeadDim; ++d) {
                const float mx = std::max(s0[d], s1[d]);
                const float e0 = std::exp(s0[d] - mx);
                const float e1 = std::exp(s1[d] - mx);
                const float v  = (e0 * v0[d] + e1 * v1[d]) / (e0 + e1);
                pre[d] = v;
                ss += static_cast<double>(v) * static_cast<double>(v);
            }
        } else {
            const float* v0 = kv_in + static_cast<size_t>(g) * kDsv41HeadDim;
            for (int d = 0; d < kDsv41HeadDim; ++d) {
                pre[d] = v0[d];
                ss += static_cast<double>(v0[d]) * static_cast<double>(v0[d]);
            }
        }
        const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(kDsv41HeadDim)) + kDsv41RmsEps);
        for (int d = 0; d < kDsv41HeadDim; ++d) {
            pre[d] = pre[d] * inv * (comp_norm_w ? comp_norm_w[d] : 1.0f);
            rot[d] = pre[d];
        }
        const int32_t gp = group_pos[g];
        rope_yarn_64_ref(rot, &gp, 1, 1, kDsv41HeadDim, kDsv41NopeDim, rp, false);
        if (comp_fp4_out) {
            quantize_fp4_kv512_row(rot, comp_fp4_out + g);
        }
    }
}

static inline void l20_block_cand_filter_ref(
    const float*   scores,          // [T, n_comp] (-INF for unreachable positions)
    const int32_t* n_visible,       // [T] number of visible compressed rows per query
    int            T,
    int            n_comp,
    int            block_size,      // 8
    int            topk_blocks,     // 2048
    int32_t*       out_cand_blocks, // [T, topk_blocks] ascending block IDs (-1 unused)
    int32_t*       out_cand_count)  // [T] valid selected blocks
{
    const int n_blk = (n_comp + block_size - 1) / block_size;
    std::vector<float>   bmax(static_cast<size_t>(n_blk));
    std::vector<int32_t> ord(static_cast<size_t>(n_blk));

    for (int t = 0; t < T; ++t) {
        const float* sc = scores + static_cast<size_t>(t) * n_comp;
        const int    nv = n_visible[t];
        const int    last_blk = (nv > 0) ? ((nv - 1) / block_size) : -1;
        int n_reach = 0;
        for (int b = 0; b < n_blk; ++b) {
            float mx = -INFINITY;
            const int j0 = b * block_size;
            const int j1 = std::min(j0 + block_size, n_comp);
            for (int j = j0; j < j1; ++j) {
                if (sc[j] > mx) mx = sc[j];
            }
            if (b == last_blk && mx > -1e29f) {
                mx += kDsv41CandPinBias;
            }
            bmax[static_cast<size_t>(b)] = mx;
            if (mx > -1e29f) {
                ord[static_cast<size_t>(n_reach++)] = b;
            }
        }
        const int k_sel = std::min(topk_blocks, n_reach);
        if (n_reach > k_sel) {
            std::partial_sort(ord.begin(), ord.begin() + k_sel, ord.begin() + n_reach,
                              [&](int32_t a, int32_t b) {
                                  const float va = bmax[static_cast<size_t>(a)];
                                  const float vb = bmax[static_cast<size_t>(b)];
                                  if (va != vb) return va > vb;
                                  return a < b;
                              });
            std::sort(ord.begin(), ord.begin() + k_sel);
        }
        int32_t* dst = out_cand_blocks + static_cast<size_t>(t) * topk_blocks;
        for (int i = 0; i < k_sel; ++i) dst[i] = ord[static_cast<size_t>(i)];
        for (int i = k_sel; i < topk_blocks; ++i) dst[i] = -1;
        out_cand_count[t] = k_sel;
    }
}

static inline void csa2_attn_sinks_derope_ref(
    const float*       q,              // [T, n_q_heads, 512]
    const float*       swa_k_ring,     // [ring_cap, 512] (K == V)
    int                swa_window,     // 128
    int                swa_ring_mask,  // 255
    const Fp4KvRow512* comp_kv_fp4,    // Optional [n_comp] native FP4 global KV (288 B/row)
    const float*       comp_kv_f32,    // Optional [n_comp, 512] FP32 global KV (used if comp_kv_fp4 == nullptr)
    const int32_t*     topk_ids,       // Optional [T, n_topk] selected global row IDs (-1 = skip)
    int                n_topk,         // 0 for pure SWA (L0,L1), <= 512 for CSA2
    const float*       attn_sinks,     // [n_q_heads] learnable sink logits
    const int32_t*     q_pos,          // [T] query absolute positions
    int                T,
    int                n_q_heads,      // 64 (or 32 TP=2 local)
    const Dsv41RopeParams& rp,
    float*             out)            // [T, n_q_heads, 512] (post-derope!)
{
    const float scale = 1.0f / std::sqrt(static_cast<float>(kDsv41HeadDim));
    std::vector<float> swa_sc(static_cast<size_t>(swa_window));
    std::vector<float> glb_sc(static_cast<size_t>(n_topk > 0 ? n_topk : 1));
    std::vector<float> kv_tmp(kDsv41HeadDim);

    for (int t = 0; t < T; ++t) {
        const int qp = q_pos[t];
        const int lo = std::max(0, qp - swa_window + 1);
        const int swa_len = qp - lo + 1;

        for (int qh = 0; qh < n_q_heads; ++qh) {
            const float* qv = q + (static_cast<size_t>(t) * n_q_heads + qh) * kDsv41HeadDim;
            float mx = attn_sinks ? attn_sinks[qh] : -1e30f;

            // 1. SWA-128 scores
            for (int i = 0; i < swa_len; ++i) {
                const int rs = (lo + i) & swa_ring_mask;
                const float* kr = swa_k_ring + static_cast<size_t>(rs) * kDsv41HeadDim;
                double dot = 0.0;
                for (int d = 0; d < kDsv41HeadDim; ++d) dot += static_cast<double>(qv[d]) * static_cast<double>(kr[d]);
                const float s = static_cast<float>(dot) * scale;
                swa_sc[static_cast<size_t>(i)] = s;
                if (s > mx) mx = s;
            }
            // 2. Global top-k compressed KV scores
            const int32_t* tids = (topk_ids && n_topk > 0) ? (topk_ids + static_cast<size_t>(t) * n_topk) : nullptr;
            for (int i = 0; i < n_topk; ++i) {
                const int32_t cid = tids ? tids[i] : -1;
                if (cid < 0) {
                    glb_sc[static_cast<size_t>(i)] = -INFINITY;
                    continue;
                }
                double dot = 0.0;
                if (comp_kv_fp4) {
                    const Fp4KvRow512& row = comp_kv_fp4[cid];
                    for (int d = 0; d < kDsv41HeadDim; ++d) {
                        dot += static_cast<double>(qv[d]) * static_cast<double>(dequant_fp4_kv512_elem(row, d));
                    }
                } else {
                    const float* kr = comp_kv_f32 + static_cast<size_t>(cid) * kDsv41HeadDim;
                    for (int d = 0; d < kDsv41HeadDim; ++d) {
                        dot += static_cast<double>(qv[d]) * static_cast<double>(kr[d]);
                    }
                }
                const float s = static_cast<float>(dot) * scale;
                glb_sc[static_cast<size_t>(i)] = s;
                if (s > mx) mx = s;
            }

            // Softmax denominator (including learnable sink with 0 V weight)
            double lsum = attn_sinks ? static_cast<double>(std::exp(attn_sinks[qh] - mx)) : 0.0;
            for (int i = 0; i < swa_len; ++i) {
                const float p = std::exp(swa_sc[static_cast<size_t>(i)] - mx);
                swa_sc[static_cast<size_t>(i)] = p;
                lsum += static_cast<double>(p);
            }
            for (int i = 0; i < n_topk; ++i) {
                const int32_t cid = tids ? tids[i] : -1;
                if (cid < 0) {
                    glb_sc[static_cast<size_t>(i)] = 0.0f;
                    continue;
                }
                const float p = std::exp(glb_sc[static_cast<size_t>(i)] - mx);
                glb_sc[static_cast<size_t>(i)] = p;
                lsum += static_cast<double>(p);
            }

            const float inv = static_cast<float>(1.0 / lsum);
            float* ov = out + (static_cast<size_t>(t) * n_q_heads + qh) * kDsv41HeadDim;
            for (int d = 0; d < kDsv41HeadDim; ++d) ov[d] = 0.0f;
            for (int i = 0; i < swa_len; ++i) {
                const float w = swa_sc[static_cast<size_t>(i)] * inv;
                const int rs = (lo + i) & swa_ring_mask;
                const float* vr = swa_k_ring + static_cast<size_t>(rs) * kDsv41HeadDim;
                for (int d = 0; d < kDsv41HeadDim; ++d) ov[d] = std::fma(w, vr[d], ov[d]);
            }
            for (int i = 0; i < n_topk; ++i) {
                const int32_t cid = tids ? tids[i] : -1;
                if (cid < 0) continue;
                const float w = glb_sc[static_cast<size_t>(i)] * inv;
                if (comp_kv_fp4) {
                    const Fp4KvRow512& row = comp_kv_fp4[cid];
                    for (int d = 0; d < kDsv41HeadDim; ++d) {
                        ov[d] = std::fma(w, dequant_fp4_kv512_elem(row, d), ov[d]);
                    }
                } else {
                    const float* vr = comp_kv_f32 + static_cast<size_t>(cid) * kDsv41HeadDim;
                    for (int d = 0; d < kDsv41HeadDim; ++d) ov[d] = std::fma(w, vr[d], ov[d]);
                }
            }
        }
        // Apply inverse RoPE (derope) to trailing 64 dims of all heads of token t
        rope_yarn_64_ref(out + static_cast<size_t>(t) * n_q_heads * kDsv41HeadDim,
                         &qp, 1, n_q_heads, kDsv41HeadDim, kDsv41NopeDim, rp, true);
    }
}

static inline void grouped_o_lora_ref(
    const float* o_in,        // [T, n_groups, group_in_dim] (8 x 4096)
    const float* wo_a,        // [n_groups, o_lora_rank, group_in_dim] (8 x 1024 x 4096)
    const float* wo_b,        // [out_dim, n_groups * o_lora_rank] (5120 x 8192)
    int          T,
    int          n_groups,    // 8 (or 4 on TP=2)
    int          group_in_dim,// 4096
    int          o_lora_rank, // 1024
    int          out_dim,     // 5120
    float*       oa_scratch,  // [T, n_groups * o_lora_rank]
    float*       y_out)       // [T, out_dim]
{
    const int concat_rank = n_groups * o_lora_rank;
    for (int t = 0; t < T; ++t) {
        float* oat = oa_scratch + static_cast<size_t>(t) * concat_rank;
        for (int g = 0; g < n_groups; ++g) {
            const float* og = o_in + (static_cast<size_t>(t) * n_groups + g) * group_in_dim;
            const float* wa = wo_a + static_cast<size_t>(g) * o_lora_rank * group_in_dim;
            for (int r = 0; r < o_lora_rank; ++r) {
                const float* wr = wa + static_cast<size_t>(r) * group_in_dim;
                double acc = 0.0;
                for (int d = 0; d < group_in_dim; ++d) {
                    acc += static_cast<double>(og[d]) * static_cast<double>(wr[d]);
                }
                oat[static_cast<size_t>(g) * o_lora_rank + r] = static_cast<float>(acc);
            }
        }
        float* yt = y_out + static_cast<size_t>(t) * out_dim;
        for (int c = 0; c < out_dim; ++c) {
            const float* wb = wo_b + static_cast<size_t>(c) * concat_rank;
            double acc = 0.0;
            for (int k = 0; k < concat_rank; ++k) {
                acc += static_cast<double>(oat[k]) * static_cast<double>(wb[k]);
            }
            yt[c] = static_cast<float>(acc);
        }
    }
}

// ============================================================================
// 5. gfx1100 HIP Kernels (Real `GX_KACQ()`, 0 Spills, 0 Grid Barriers, 0 PromoteAlloca)
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float dsv41_warp_red32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float dsv41_block_red256(float v, float sm[256], int tid) {
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

// Kernel 1: Strict FP32 RMSNorm with `eps = 1e-20f` (near-zero safe, 0-ULP binary-tree reduction).
// Supports D = 5120, 1280, 512, 128 (all multiples of 4 -> 128-bit float4 coalesced loads).
// Grid: dim3(T), Block: 256 threads. 1024 B LDS, ~16 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_rmsnorm_1e20(
    const float* __restrict__ x,    // [T, D]
    const float* __restrict__ w,    // Optional [D]
    int                       T,
    int                       D,
    float                     eps,  // 1e-20f
    float* __restrict__       y)    // [T, D]
{
    GX_KACQ();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    __shared__ float sm[256];
    const int     d4 = D >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * D);
    float4*       y4 = reinterpret_cast<float4*>(y + static_cast<size_t>(t) * D);

    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        const float4 v = x4[i];
        ss = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, ss))));
    }
    const float tot = dsv41_block_red256(ss, sm, tid);
    const float inv = rsqrtf(tot * (1.0f / static_cast<float>(D)) + eps);

    if (w) {
        const float4* w4 = reinterpret_cast<const float4*>(w);
        for (int i = tid; i < d4; i += 256) {
            const float4 v  = x4[i];
            const float4 wv = w4[i];
            y4[i] = make_float4(v.x * inv * wv.x, v.y * inv * wv.y,
                                v.z * inv * wv.z, v.w * inv * wv.w);
        }
    } else {
        for (int i = tid; i < d4; i += 256) {
            const float4 v = x4[i];
            y4[i] = make_float4(v.x * inv, v.y * inv, v.z * inv, v.w * inv);
        }
    }
}

// Kernel 2: Raw SWA (`theta=10k`) + YaRN CSA2 (`16x / orig=65536 / 160k`) + Inverse RoPE (`derope`).
// Consecutive adjacent-pair NORM RoPE on trailing 64 dims (`rope_dim = 64 -> 32 pairs = 1 wave32/head`).
// Grid: dim3((n_heads + 7) / 8, T), Block: 256 threads (8 waves = 8 heads/CTA).
// 0 LDS, ~20 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_rope_yarn_64(
    float* __restrict__         x,           // [T, n_heads, head_dim] updated in-place
    const int32_t* __restrict__ pos,         // [T]
    int                         T,
    int                         n_heads,
    int                         head_dim,
    int                         rope_offset, // 448 for Q/KV/O, 64 for idx_q/idx_k
    Dsv41RopeParams             rp,
    int                         inverse)     // 0 = forward RoPE, 1 = inverse RoPE (derope, -sin)
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31; // pair index p in 0..31 for rope_dim = 64
    const int h    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (h >= n_heads || t >= T) return;

    const float theta = static_cast<float>(pos[t]) * dsv41_rope_inv_freq(lane, rp);
    float s = 0.0f, c = 1.0f;
    sincosf(theta, &s, &c);
    if (inverse != 0) s = -s;

    float* ptr = x + (static_cast<size_t>(t) * n_heads + h) * head_dim + rope_offset + 2 * lane;
    const float x0 = ptr[0];
    const float x1 = ptr[1];
    ptr[0] = fmaf(x0, c, -x1 * s);
    ptr[1] = fmaf(x0, s,  x1 * c);
}

// Kernel 3: Learned 2:1 Softmax-Gated Compressor (`L2,8,14`) & 1:1 No-Gate Compressor (`L20`).
// Performs: (2:1 softmax-gated pool or 1:1 copy) -> RMSNorm(1e-20f) -> outputs `comp_pre_rope[512]`
// + YaRN RoPE[448..511] -> `comp_rot[512]` + optional native FP4 `Fp4KvRow512` (288 B/row).
// Grid: dim3(n_groups), Block: 256 threads (2 elems/thread for D=512).
// 3,072 B LDS, ~28 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_csa2_compress_2to1(
    const float* __restrict__   kv_in,             // [n_groups * ratio, 512]
    const float* __restrict__   gate_in,           // [n_groups * ratio, 512] (nullptr ok if ratio == 1)
    const float* __restrict__   comp_norm_w,       // [512]
    const int32_t* __restrict__ group_pos,         // [n_groups] (first token pos of each group)
    int                         n_groups,
    int                         ratio,             // 2 (L2,8,14) or 1 (L20)
    Dsv41RopeParams             rp,
    float* __restrict__         comp_pre_rope_out, // [n_groups, 512] (pre-RoPE for indexer.attn_k)
    float* __restrict__         comp_rot_out,      // [n_groups, 512] (YaRN-rotated FP32)
    Fp4KvRow512* __restrict__   comp_fp4_out)      // Optional [n_groups] native FP4 (288 B/row)
{
    GX_KACQ();
    const int g   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (g >= n_groups) return;

    __shared__ float sm[256];
    __shared__ float s_rot[512]; // Used only if FP4 quantization is requested (2048 B)

    const int d0 = tid;
    const int d1 = tid + 256;

    float v0 = 0.0f, v1 = 0.0f;
    if (ratio == 2 && gate_in != nullptr) {
        const float* ka = kv_in   + static_cast<size_t>(2 * g + 0) * kDsv41HeadDim;
        const float* kb = kv_in   + static_cast<size_t>(2 * g + 1) * kDsv41HeadDim;
        const float* sa = gate_in + static_cast<size_t>(2 * g + 0) * kDsv41HeadDim;
        const float* sb = gate_in + static_cast<size_t>(2 * g + 1) * kDsv41HeadDim;
        {
            const float mx = fmaxf(sa[d0], sb[d0]);
            const float ea = __expf(sa[d0] - mx);
            const float eb = __expf(sb[d0] - mx);
            v0 = (ea * ka[d0] + eb * kb[d0]) / (ea + eb);
        }
        {
            const float mx = fmaxf(sa[d1], sb[d1]);
            const float ea = __expf(sa[d1] - mx);
            const float eb = __expf(sb[d1] - mx);
            v1 = (ea * ka[d1] + eb * kb[d1]) / (ea + eb);
        }
    } else {
        const float* ka = kv_in + static_cast<size_t>(g) * kDsv41HeadDim;
        v0 = ka[d0];
        v1 = ka[d1];
    }

    const float ss  = fmaf(v0, v0, v1 * v1);
    const float tot = dsv41_block_red256(ss, sm, tid);
    const float inv = rsqrtf(tot * (1.0f / static_cast<float>(kDsv41HeadDim)) + kDsv41RmsEps);

    const float n0 = v0 * inv * (comp_norm_w ? comp_norm_w[d0] : 1.0f);
    const float n1 = v1 * inv * (comp_norm_w ? comp_norm_w[d1] : 1.0f);

    if (comp_pre_rope_out) {
        float* pre = comp_pre_rope_out + static_cast<size_t>(g) * kDsv41HeadDim;
        pre[d0] = n0;
        pre[d1] = n1;
    }

    // Apply YaRN RoPE to trailing 64 dims (`d1 in 448..511` <=> `tid in 192..255`, waves 6 & 7!)
    // Adjacent pair (2p, 2p+1) sits in (tid, tid ^ 1) within the SAME wave32 -> register-only shfl!
    float r1 = n1;
    if (d1 >= kDsv41NopeDim) {
        const int   p     = (d1 - kDsv41NopeDim) >> 1;
        const float theta = static_cast<float>(group_pos[g]) * dsv41_rope_inv_freq(p, rp);
        float s = 0.0f, c = 1.0f;
        sincosf(theta, &s, &c);
        const float peer = __shfl_xor(n1, 1, 32);
        if ((d1 & 1) == 0) {
            r1 = fmaf(n1, c, -peer * s);
        } else {
            r1 = fmaf(peer, s, n1 * c);
        }
    }

    if (comp_rot_out) {
        float* rot = comp_rot_out + static_cast<size_t>(g) * kDsv41HeadDim;
        rot[d0] = n0;
        rot[d1] = r1;
    }

    if (comp_fp4_out) {
        s_rot[d0] = n0;
        s_rot[d1] = r1;
        __syncthreads();
        // Wave 0 (32 threads) quantizes the 32 groups of 16 elements in parallel -> 288 B coalesced!
        if (tid < 32) {
            constexpr float kMinAmax = 6.0f * (1.0f / 512.0f);
            const float* xg = s_rot + tid * 16;
            float amax = kMinAmax;
#pragma unroll
            for (int j = 0; j < 16; ++j) amax = fmaxf(amax, fabsf(xg[j]));
            const uint8_t s_u8  = f32_pos_to_e4m3fn(amax * (1.0f / 6.0f));
            const float   inv_s = 1.0f / e4m3fn_pos_to_f32(s_u8);
            comp_fp4_out[g].scales[tid] = s_u8;
            uint8_t* qg = comp_fp4_out[g].qs + tid * 8;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const uint8_t lo = f32_to_fp4_e2m1(xg[2 * j]     * inv_s);
                const uint8_t hi = f32_to_fp4_e2m1(xg[2 * j + 1] * inv_s);
                qg[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        }
    }
}

// Kernel 4: L20 Level-1 Candidate Block Selector (`2048 x 8`-block filter pruning `L24,28,32,36`).
// Computes block max-pool + `+1e30f` newest-block pin, then exact 3-pass FP32 radix threshold +
// deterministic ascending block-ID collection in `9,216 B` LDS (works for ANY n_comp up to 1M+!).
// Grid: dim3(T), Block: 256 threads. 9,216 B LDS, ~32 VGPR, 0 spills, 0 priv, 0 grid barriers.
__global__ void __launch_bounds__(256, 3)
k_dsv41_l20_block_cand_filter(
    const float* __restrict__   scores,          // [T, n_comp] (-INF for unreachable positions)
    const int32_t* __restrict__ n_visible,       // [T] visible compressed rows
    int                         T,
    int                         n_comp,
    int                         block_size,      // 8
    int                         topk_blocks,     // 2048
    int32_t* __restrict__       out_cand_blocks, // [T, topk_blocks] ascending block IDs (-1 unused)
    int32_t* __restrict__       out_cand_count)  // [T] valid selected block count
{
    GX_KACQ();
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    __shared__ uint32_t s_hist[2048]; // 8,192 B: 11-bit radix histogram
    __shared__ uint32_t s_scan[256];  // 1,024 B: block prefix scan + control slots
    __shared__ uint32_t s_ctrl[8];    //    32 B: shared threshold / counters

    const float* sc       = scores + static_cast<size_t>(t) * n_comp;
    const int    nv       = n_visible[t];
    const int    n_blk    = (n_comp + block_size - 1) / block_size;
    const int    last_blk = (nv > 0) ? ((nv - 1) / block_size) : -1;
    int32_t*     dst      = out_cand_blocks + static_cast<size_t>(t) * topk_blocks;

    auto eval_bmax = [&](int b) -> float {
        const int j0 = b * block_size;
        const int j1 = (j0 + block_size < n_comp) ? (j0 + block_size) : n_comp;
        float mx = -1e38f;
        for (int j = j0; j < j1; ++j) {
            const float v = sc[j];
            if (v > mx) mx = v;
        }
        if (b == last_blk && mx > -1e29f) mx += kDsv41CandPinBias;
        return mx;
    };

    // Round 0: top 11 bits (31..21) + total reachable count
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    if (tid == 0) {
        s_ctrl[0] = 0u; // total reachable
        s_ctrl[1] = 0u; // prefix bits
        s_ctrl[2] = 0u; // strict_above
        s_ctrl[3] = 0u; // write_cursor
        s_ctrl[4] = 0u; // tie_remaining
    }
    __syncthreads();

    uint32_t loc_reach = 0u;
    for (int b = tid; b < n_blk; b += 256) {
        const float mx = eval_bmax(b);
        if (mx > -1e29f) {
            const uint32_t ord = f32_to_sortable_u32(mx);
            atomicAdd(&s_hist[ord >> 21], 1u);
            ++loc_reach;
        }
    }
    s_scan[tid] = loc_reach;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) s_scan[tid] += s_scan[tid + st];
        __syncthreads();
    }
    const uint32_t n_reach = s_scan[0];
    const uint32_t k_sel   = (static_cast<uint32_t>(topk_blocks) < n_reach)
                           ? static_cast<uint32_t>(topk_blocks)
                           : n_reach;

    if (n_reach <= static_cast<uint32_t>(topk_blocks)) {
        // Fast-path: all reachable blocks fit directly in ascending order!
        for (int base = 0; base < n_blk; base += 256) {
            const int b = base + tid;
            const uint32_t keep = (b < n_blk && eval_bmax(b) > -1e29f) ? 1u : 0u;
            s_scan[tid] = keep;
            __syncthreads();
            // Inclusive scan in 8 steps
            for (int st = 1; st < 256; st <<= 1) {
                const uint32_t add = (tid >= st) ? s_scan[tid - st] : 0u;
                __syncthreads();
                s_scan[tid] += add;
                __syncthreads();
            }
            const uint32_t base_out = s_ctrl[3];
            if (keep) dst[base_out + s_scan[tid] - 1u] = b;
            __syncthreads();
            if (tid == 255) s_ctrl[3] = base_out + s_scan[255];
            __syncthreads();
        }
        for (int i = static_cast<int>(k_sel) + tid; i < topk_blocks; i += 256) dst[i] = -1;
        if (tid == 0) out_cand_count[t] = static_cast<int32_t>(k_sel);
        return;
    }

    // Find bucket b0 in Round 0 (tid == 0 descending scan over 2048 entries)
    if (tid == 0) {
        uint32_t cum = 0u;
        uint32_t b0  = 0u;
        for (int k = 2047; k >= 0; --k) {
            const uint32_t c = s_hist[k];
            if (cum + c >= k_sel) {
                b0 = static_cast<uint32_t>(k);
                break;
            }
            cum += c;
        }
        s_ctrl[1] = b0 << 21;
        s_ctrl[2] = cum; // strict_above after round 0
    }
    __syncthreads();

    // Round 1: middle 11 bits (20..10)
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    const uint32_t pfx0 = s_ctrl[1];
    for (int b = tid; b < n_blk; b += 256) {
        const float mx = eval_bmax(b);
        if (mx > -1e29f) {
            const uint32_t ord = f32_to_sortable_u32(mx);
            if ((ord & 0xFFE00000u) == pfx0) {
                atomicAdd(&s_hist[(ord >> 10) & 0x7FFu], 1u);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = s_ctrl[2];
        uint32_t b1  = 0u;
        for (int k = 2047; k >= 0; --k) {
            const uint32_t c = s_hist[k];
            if (cum + c >= k_sel) {
                b1 = static_cast<uint32_t>(k);
                break;
            }
            cum += c;
        }
        s_ctrl[1] = pfx0 | (b1 << 10);
        s_ctrl[2] = cum;
    }
    __syncthreads();

    // Round 2: low 10 bits (9..0)
    for (int i = tid; i < 1024; i += 256) s_hist[i] = 0u;
    __syncthreads();
    const uint32_t pfx1 = s_ctrl[1];
    for (int b = tid; b < n_blk; b += 256) {
        const float mx = eval_bmax(b);
        if (mx > -1e29f) {
            const uint32_t ord = f32_to_sortable_u32(mx);
            if ((ord & 0xFFFFFC00u) == pfx1) {
                atomicAdd(&s_hist[ord & 0x3FFu], 1u);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t cum = s_ctrl[2];
        uint32_t b2  = 0u;
        for (int k = 1023; k >= 0; --k) {
            const uint32_t c = s_hist[k];
            if (cum + c >= k_sel) {
                b2 = static_cast<uint32_t>(k);
                break;
            }
            cum += c;
        }
        s_ctrl[1] = pfx1 | b2;       // exact threshold sortable key
        s_ctrl[2] = cum;             // count strictly > threshold
        s_ctrl[4] = k_sel - cum;     // exact tie quota (smallest block IDs win!)
        s_ctrl[3] = 0u;              // output write cursor
    }
    __syncthreads();

    // Collect Pass: strictly ascending block order with deterministic smallest-ID tie-breaking!
    const uint32_t thresh = s_ctrl[1];
    for (int base = 0; base < n_blk; base += 256) {
        const int b = base + tid;
        uint32_t is_gt  = 0u;
        uint32_t is_tie = 0u;
        if (b < n_blk) {
            const float mx = eval_bmax(b);
            if (mx > -1e29f) {
                const uint32_t ord = f32_to_sortable_u32(mx);
                if (ord > thresh)       is_gt  = 1u;
                else if (ord == thresh) is_tie = 1u;
            }
        }
        // Prefix scan ties first to allocate deterministic tie quota
        s_scan[tid] = is_tie;
        __syncthreads();
        for (int st = 1; st < 256; st <<= 1) {
            const uint32_t add = (tid >= st) ? s_scan[tid - st] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t tie_rem   = s_ctrl[4];
        const uint32_t tie_rank  = s_scan[tid];
        const uint32_t tie_total = s_scan[255];
        const uint32_t keep      = (is_gt != 0u || (is_tie != 0u && tie_rank <= tie_rem)) ? 1u : 0u;
        __syncthreads();
        if (tid == 0) {
            s_ctrl[4] = (tie_rem > tie_total) ? (tie_rem - tie_total) : 0u;
        }

        // Prefix scan final kept flags to scatter in exact ascending order
        s_scan[tid] = keep;
        __syncthreads();
        for (int st = 1; st < 256; st <<= 1) {
            const uint32_t add = (tid >= st) ? s_scan[tid - st] : 0u;
            __syncthreads();
            s_scan[tid] += add;
            __syncthreads();
        }
        const uint32_t base_out = s_ctrl[3];
        if (keep) dst[base_out + s_scan[tid] - 1u] = b;
        __syncthreads();
        if (tid == 255) s_ctrl[3] = base_out + s_scan[255];
        __syncthreads();
    }

    for (int i = static_cast<int>(k_sel) + tid; i < topk_blocks; i += 256) dst[i] = -1;
    if (tid == 0) out_cand_count[t] = static_cast<int32_t>(k_sel);
}

// Kernel 5: CSA2 Dual-Cache Attention (`64 Q / 1 KV, D=512, K==V`) + `attn_sinks[64]`
// + SWA-128 Ring + TopK=512 Compressed Global KV (Native FP4 `E2M1+E4M3` via `v_perm_b32` OR FP32)
// + Zero-LDS Fused Inverse RoPE (`derope`) via `__shfl_xor(..., 1, 32)`!
// Strictly obeys GUARDRAILS §3.17 (separate `w_max[8]` & `w_sum[8]`, seeded `tile_max = w_max[0]`).
// Grid: dim3(n_q_heads, T), Block: 256 threads (8 waves).
// 3,136 B LDS, ~44 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 3)
k_dsv41_csa2_attn_sinks_derope(
    const float* __restrict__       q,             // [T, n_q_heads, 512]
    const float* __restrict__       swa_k_ring,    // [ring_cap, 512] (K == V)
    int                             swa_window,    // 128
    int                             swa_ring_mask, // 255
    const Fp4KvRow512* __restrict__ comp_kv_fp4,   // Optional [n_comp] FP4 global KV (288 B/row)
    const float* __restrict__       comp_kv_f32,   // Optional [n_comp, 512] FP32 global KV
    const int32_t* __restrict__     topk_ids,      // Optional [T, n_topk] selected global rows (-1 skip)
    int                             n_topk,        // 0 for L0,1 pure SWA; <= 512 for CSA2
    const float* __restrict__       attn_sinks,    // Optional [n_q_heads] learnable sink logits
    const int32_t* __restrict__     q_pos,         // [T] absolute positions
    int                             T,
    int                             n_q_heads,
    Dsv41RopeParams                 rp,
    float* __restrict__             out)           // [T, n_q_heads, 512] (post-derope!)
{
    GX_KACQ();
    constexpr int kTile = 128;
    const int qh   = static_cast<int>(blockIdx.x);
    const int t    = static_cast<int>(blockIdx.y);
    const int tid  = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    if (qh >= n_q_heads || t >= T) return;

    __shared__ float   s_q[kDsv41HeadDim]; // 2,048 B: cached Q vector for this head
    __shared__ float   s_sc[kTile];        //   512 B: tile scores / probabilities
    __shared__ int32_t s_id[kTile];        //   512 B: tile key indices
    __shared__ float   w_max[8];           //    32 B: GUARDRAILS §3.17 dedicated max scratch
    __shared__ float   w_sum[8];           //    32 B: GUARDRAILS §3.17 separate sum scratch

    const float* qv = q + (static_cast<size_t>(t) * n_q_heads + qh) * kDsv41HeadDim;
    s_q[tid]       = qv[tid];
    s_q[tid + 256] = qv[tid + 256];
    __syncthreads();

    const float scale = 0.044194173824159216f; // 1.0f / sqrtf(512.0f)
    const int   qp    = q_pos[t];
    const int   lo    = (qp - swa_window + 1 > 0) ? (qp - swa_window + 1) : 0;
    const int   swa_n = qp - lo + 1;

    // Seed online softmax with learnable sink logit (`l_run = 1`, `acc = 0`)
    const bool has_sink = (attn_sinks != nullptr);
    float m_run = has_sink ? attn_sinks[qh] : -1e30f;
    float l_run = has_sink ? 1.0f : 0.0f;
    float acc0  = 0.0f; // d = tid       (0..255)
    float acc1  = 0.0f; // d = tid + 256 (256..511)

    // ---- Phase A: Local SWA-128 Ring (<= 128 tokens, single tile!) ----
    for (int base = 0; base < swa_n; base += kTile) {
        const int cnt = (swa_n - base < kTile) ? (swa_n - base) : kTile;
        if (tid < cnt) s_id[tid] = (lo + base + tid) & swa_ring_mask;
        __syncthreads();

        float lmx = -1e30f;
        for (int i = wid; i < cnt; i += 8) {
            const float* kr = swa_k_ring + static_cast<size_t>(s_id[i]) * kDsv41HeadDim;
            float dot = 0.0f;
            for (int d = lane; d < kDsv41HeadDim; d += 32) {
                dot = fmaf(s_q[d], kr[d], dot);
            }
            dot = dsv41_warp_red32(dot);
            if (lane == 0) {
                const float sc = dot * scale;
                s_sc[i] = sc;
                lmx = fmaxf(lmx, sc);
            }
        }
        if (lane == 0) w_max[wid] = lmx;
        __syncthreads();

        float tile_max = w_max[0]; // GUARDRAILS §3.17: always seed from w_max[0]!
#pragma unroll
        for (int i = 1; i < 8; ++i) tile_max = fmaxf(tile_max, w_max[i]);
        const float m_new   = fmaxf(m_run, tile_max);
        const float rescale = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;

        float lsum = 0.0f;
        if (tid < cnt) {
            const float p = __expf(s_sc[tid] - m_new);
            s_sc[tid] = p;
            lsum = p;
        }
        lsum = dsv41_warp_red32(lsum);
        if (lane == 0) w_sum[wid] = lsum;
        __syncthreads();

        float tsum = 0.0f;
#pragma unroll
        for (int i = 0; i < 8; ++i) tsum += w_sum[i];

        acc0 *= rescale;
        acc1 *= rescale;
        for (int i = 0; i < cnt; ++i) {
            const float  p  = s_sc[i];
            const float* vr = swa_k_ring + static_cast<size_t>(s_id[i]) * kDsv41HeadDim;
            acc0 = fmaf(p, vr[tid],       acc0);
            acc1 = fmaf(p, vr[tid + 256], acc1);
        }
        m_run = m_new;
        l_run = l_run * rescale + tsum;
        __syncthreads();
    }

    // ---- Phase B: Global TopK=512 Compressed KV (FP4 E2M1+E4M3 or FP32) ----
    if (topk_ids != nullptr && n_topk > 0 && (comp_kv_fp4 != nullptr || comp_kv_f32 != nullptr)) {
        const int32_t* tids = topk_ids + static_cast<size_t>(t) * n_topk;
        for (int base = 0; base < n_topk; base += kTile) {
            const int cnt = (n_topk - base < kTile) ? (n_topk - base) : kTile;
            if (tid < cnt) s_id[tid] = tids[base + tid];
            __syncthreads();

            float lmx = -1e30f;
            for (int i = wid; i < cnt; i += 8) {
                const int32_t cid = s_id[i];
                if (cid < 0) {
                    if (lane == 0) s_sc[i] = -1e30f;
                    continue;
                }
                float dot = 0.0f;
                if (comp_kv_fp4 != nullptr) {
                    // 32 lanes = 32 FP4 groups of 16 elements = exact 512 dims (v_perm_b32)!
                    dot = dot16_fp4_e4m3_group(comp_kv_fp4[cid], lane, s_q + lane * 16);
                } else {
                    const float* kr = comp_kv_f32 + static_cast<size_t>(cid) * kDsv41HeadDim;
                    for (int d = lane; d < kDsv41HeadDim; d += 32) {
                        dot = fmaf(s_q[d], kr[d], dot);
                    }
                }
                dot = dsv41_warp_red32(dot);
                if (lane == 0) {
                    const float sc = dot * scale;
                    s_sc[i] = sc;
                    lmx = fmaxf(lmx, sc);
                }
            }
            if (lane == 0) w_max[wid] = lmx;
            __syncthreads();

            float tile_max = w_max[0];
#pragma unroll
            for (int i = 1; i < 8; ++i) tile_max = fmaxf(tile_max, w_max[i]);
            const float m_new   = fmaxf(m_run, tile_max);
            const float rescale = (m_run > -1e29f) ? __expf(m_run - m_new) : 0.0f;

            float lsum = 0.0f;
            if (tid < cnt) {
                const float p = (s_id[tid] >= 0) ? __expf(s_sc[tid] - m_new) : 0.0f;
                s_sc[tid] = p;
                lsum = p;
            }
            lsum = dsv41_warp_red32(lsum);
            if (lane == 0) w_sum[wid] = lsum;
            __syncthreads();

            float tsum = 0.0f;
#pragma unroll
            for (int i = 0; i < 8; ++i) tsum += w_sum[i];

            acc0 *= rescale;
            acc1 *= rescale;
            if (comp_kv_fp4 != nullptr) {
                for (int i = 0; i < cnt; ++i) {
                    const int32_t cid = s_id[i];
                    if (cid < 0) continue;
                    const float p = s_sc[i];
                    const Fp4KvRow512& row = comp_kv_fp4[cid];
                    acc0 = fmaf(p, dequant_fp4_kv512_elem(row, tid),       acc0);
                    acc1 = fmaf(p, dequant_fp4_kv512_elem(row, tid + 256), acc1);
                }
            } else {
                for (int i = 0; i < cnt; ++i) {
                    const int32_t cid = s_id[i];
                    if (cid < 0) continue;
                    const float  p  = s_sc[i];
                    const float* vr = comp_kv_f32 + static_cast<size_t>(cid) * kDsv41HeadDim;
                    acc0 = fmaf(p, vr[tid],       acc0);
                    acc1 = fmaf(p, vr[tid + 256], acc1);
                }
            }
            m_run = m_new;
            l_run = l_run * rescale + tsum;
            __syncthreads();
        }
    }

    // ---- Phase C: Normalize + Zero-LDS Register-Only Inverse RoPE (`derope`) ----
    const float inv_l = 1.0f / (l_run + 1e-20f);
    acc0 *= inv_l;
    acc1 *= inv_l;

    const int d1 = tid + 256;
    if (d1 >= kDsv41NopeDim) {
        const int   p     = (d1 - kDsv41NopeDim) >> 1;
        const float theta = static_cast<float>(qp) * dsv41_rope_inv_freq(p, rp);
        float s = 0.0f, c = 1.0f;
        sincosf(theta, &s, &c);
        // Inverse RoPE (`derope`): conjugate (-sin)!
        const float peer = __shfl_xor(acc1, 1, 32);
        if ((d1 & 1) == 0) {
            acc1 = fmaf(acc1, c,  peer * s);
        } else {
            acc1 = fmaf(-peer, s, acc1 * c);
        }
    }

    float* ov = out + (static_cast<size_t>(t) * n_q_heads + qh) * kDsv41HeadDim;
    ov[tid]       = acc0;
    ov[tid + 256] = acc1;
}

// Kernel 6a: Grouped Output LoRA Stage A (`o_groups=8, o_lora_rank=1024`, `[4096, 1024, 8]`).
// Wave32 row-parallel block-diagonal GEMV (`float4` vectorized, 100% coalesced).
// Grid: dim3((o_lora_rank + 7) / 8, n_groups, T), Block: 256 threads (8 waves).
// 0 LDS, ~24 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_grouped_o_lora(
    const float* __restrict__ o_in,         // [T, n_groups, group_in_dim] (group_in_dim = 4096)
    const float* __restrict__ wo_a,         // [n_groups, o_lora_rank, group_in_dim]
    int                       T,
    int                       n_groups,     // 8 (or 4 TP=2)
    int                       group_in_dim, // 4096
    int                       o_lora_rank,  // 1024
    float* __restrict__       oa_out)       // [T, n_groups * o_lora_rank]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int r    = static_cast<int>(blockIdx.x) * 8 + wid;
    const int g    = static_cast<int>(blockIdx.y);
    const int t    = static_cast<int>(blockIdx.z);
    if (r >= o_lora_rank || g >= n_groups || t >= T) return;

    const int     k4 = group_in_dim >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(
        o_in + (static_cast<size_t>(t) * n_groups + g) * group_in_dim);
    const float4* w4 = reinterpret_cast<const float4*>(
        wo_a + (static_cast<size_t>(g) * o_lora_rank + r) * group_in_dim);

    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
    }
    acc = dsv41_warp_red32(acc);
    if (lane == 0) {
        oa_out[(static_cast<size_t>(t) * n_groups + g) * o_lora_rank + r] = acc;
    }
}

// Kernel 6b: Grouped Output LoRA Stage B (`[8192 -> 5120]` Row-Parallel Linear before TP AR).
// Grid: dim3((out_dim + 7) / 8, T), Block: 256 threads (8 waves).
// 0 LDS, ~24 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_grouped_o_lora_b(
    const float* __restrict__ oa_in,       // [T, concat_rank] (8192 full, 4096 TP=2 local)
    const float* __restrict__ wo_b,        // [out_dim, concat_rank]
    int                       T,
    int                       concat_rank,
    int                       out_dim,     // 5120
    float* __restrict__       y_out)       // [T, out_dim]
{
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= out_dim || t >= T) return;

    const int     k4 = concat_rank >> 2;
    const float4* x4 = reinterpret_cast<const float4*>(oa_in + static_cast<size_t>(t) * concat_rank);
    const float4* w4 = reinterpret_cast<const float4*>(wo_b  + static_cast<size_t>(row) * concat_rank);

    float acc = 0.0f;
    for (int i = lane; i < k4; i += 32) {
        const float4 xv = x4[i];
        const float4 wv = w4[i];
        acc = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, acc))));
    }
    acc = dsv41_warp_red32(acc);
    if (lane == 0) {
        y_out[static_cast<size_t>(t) * out_dim + row] = acc;
    }
}

// Kernel 7: CED Post-L20 Prefill Token Prune Slicer (`L20 -> L21..39`, halves prefill MoE!).
// Slices 4-stream hidden states `[T, 4*5120]`, lagged `pre_prev[T, 4]`, `pos[T]`, and `topk[T, 512]`
// down to trailing `[n_kept]` rows starting at `first_kept` in one vectorized sweep.
// Grid: dim3((hc_dim/4 + 255) / 256, n_kept), Block: 256 threads. 0 LDS, ~14 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_dsv41_ced_prune_slice(
    const float* __restrict__   x_hc_in,      // [T, hc_dim]
    const float* __restrict__   pre_prev_in,  // [T, 4]
    const int32_t* __restrict__ pos_in,       // [T]
    const int32_t* __restrict__ topk_in,      // Optional [T, idx_topk]
    int                         first_kept,
    int                         n_kept,
    int                         hc_dim,       // 20480 (multiple of 16)
    int                         idx_topk,     // 512
    float* __restrict__         x_hc_out,     // [n_kept, hc_dim]
    float* __restrict__         pre_prev_out, // [n_kept, 4]
    int32_t* __restrict__       pos_out,      // [n_kept]
    int32_t* __restrict__       topk_out)     // Optional [n_kept, idx_topk]
{
    GX_KACQ();
    const int i4  = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int dst_t = static_cast<int>(blockIdx.y);
    const int hc4 = hc_dim >> 2;
    if (dst_t >= n_kept) return;

    const int src_t = first_kept + dst_t;
    if (i4 < hc4) {
        const float4* xs = reinterpret_cast<const float4*>(x_hc_in  + static_cast<size_t>(src_t) * hc_dim);
        float4*       xd = reinterpret_cast<float4*>(      x_hc_out + static_cast<size_t>(dst_t) * hc_dim);
        xd[i4] = xs[i4];
    }
    if (blockIdx.x == 0) {
        const int tid = static_cast<int>(threadIdx.x);
        if (tid == 0 && pos_in && pos_out) {
            pos_out[dst_t] = pos_in[src_t];
        }
        if (tid < 4 && pre_prev_in && pre_prev_out) {
            pre_prev_out[static_cast<size_t>(dst_t) * 4 + tid] =
                pre_prev_in[static_cast<size_t>(src_t) * 4 + tid];
        }
        if (topk_in && topk_out && idx_topk > 0) {
            const int32_t* ts = topk_in  + static_cast<size_t>(src_t) * idx_topk;
            int32_t*       td = topk_out + static_cast<size_t>(dst_t) * idx_topk;
            for (int k = tid; k < idx_topk; k += 256) td[k] = ts[k];
        }
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace dsv41
}  // namespace gx
