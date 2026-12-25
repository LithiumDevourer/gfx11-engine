// src/kernels/kv_nvfp4.hip — Roadmap v4 Wave 7B:
// Native `NVFP4` (`E2M1 + UE4M3`, `G=16`) KV Cache Pack/Unpack & Attention Dot Helpers for `gfx1100`
//
// Training-native `Qwen4-35B-A3B` NVFP4 KV format (`--kv nvfp4`, 8 GiB / 1M ctx on 2x 7900 XTX;
// `--kv int8` stays hard floor on `QFN` per Roadmap v4 Wave 7B):
//   - Per-cell layout (`kHeadDim = 256` -> 16 groups of G=16):
//       * `codes[128]` uint8_t  (256 x 4-bit E2M1 packed 2/byte: low nibble = even, high = odd)
//       * `sc[16]`     uint8_t  (16 x unsigned E4M3FN block scales, exp bias 7, range [0..448])
//       * `cell_sc`    float    (per-cell FP32 global scale so dynamic range is unbounded FP32)
//     Total = 148 B/vector (padded to 160 B or split SoA: 128 B codes + 16 B sc + 4 B cell_sc).
//   - 1-cycle RDNA3 `v_perm_b32` FP16 unpack:
//       Every E2M1 magnitude {0, 0.5, 1, 1.5, 2, 3, 4, 6} has FP16 low byte == 0x00 and high byte
//       in {0x00, 0x38, 0x3C, 0x3E, 0x40, 0x42, 0x44, 0x46} — ALL 8 fit in two uint32 constants!
//       1x `v_perm_b32` + 1x `v_or_b32` unpacks 2 complete IEEE-754 FP16 values with 0 `v_cvt`, 0 LDS!
//   - Zero spills, zero runtime-indexed register arrays (GUARDRAILS §1.13).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace gx {
namespace nvfp4 {

using v2f16 = _Float16 __attribute__((ext_vector_type(2)));

static constexpr uint32_t kE2m1Lo = 0x3E3C3800u;  // FP16 hi bytes for {0.0, 0.5, 1.0, 1.5}
static constexpr uint32_t kE2m1Hi = 0x46444240u;  // FP16 hi bytes for {2.0, 3.0, 4.0, 6.0}
static constexpr float    kE4m3Max = 448.0f;
static constexpr float    kE2m1Max = 6.0f;

__device__ __forceinline__ v2f16 u32_to_h2(uint32_t u) {
    v2f16 h;
    __builtin_memcpy(&h, &u, 4);
    return h;
}

// 1-cycle RDNA3 `v_perm_b32` E2M1 pair unpack -> exact IEEE-754 FP16 pair `v2f16`!
// `q_byte`: low nibble = element 0, high nibble = element 1.
__device__ __forceinline__ v2f16 unpack_e2m1_pair_f16(uint32_t q_byte) {
    const uint32_t m0 = q_byte & 7u;
    const uint32_t m1 = (q_byte >> 4) & 7u;
    const uint32_t sel = (m0 << 8) | (m1 << 24);
    const uint32_t mag = __builtin_amdgcn_perm(kE2m1Hi, kE2m1Lo, sel);
    const uint32_t sgn = ((q_byte & 0x08u) << 12) | ((q_byte & 0x80u) << 24);
    return u32_to_h2(mag | sgn);
}

// Exact unsigned E4M3FN byte (0x00..0x7E, exp bias 7, no sign bit) -> float32.
__host__ __device__ __forceinline__ float ue4m3_to_f32(uint8_t b) {
    const uint32_t u = (uint32_t)b & 0x7Fu;
    const uint32_t exp = u >> 3;
    const uint32_t man = u & 7u;
    if (exp == 0u) return (float)man * (1.0f / 512.0f);
    // Exact FP16 bit construction (exp + 8, man << 7) or exact FP32 bit construction (exp + 120, man << 20):
    const uint32_t f32_bits = ((exp + 120u) << 23) | (man << 20);
    float f;
    __builtin_memcpy(&f, &f32_bits, 4);
    return f;
}

// Round-to-nearest-even positive float -> unsigned E4M3FN byte (0x00..0x7E, clamped to [0, 448]).
__host__ __device__ __forceinline__ uint8_t f32_to_ue4m3(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= kE4m3Max) return 0x7Eu;
    // Subnormal E4M3 threshold: 2^-6 = 0.015625 (mantissa step 2^-9 = 1/512)
    if (v < (1.0f / 64.0f)) {
        const int q = (int)rintf(v * 512.0f);
        if (q <= 0) return 0u;
        if (q >= 8) return 0x08u;  // rounds up to smallest normal 2^-6
        return (uint8_t)q;
    }
    uint32_t bits;
    __builtin_memcpy(&bits, &v, 4);
    int exp = (int)((bits >> 23) & 0xFFu) - 127 + 7;  // E4M3 unbiased + bias 7
    const uint32_t frac = bits & 0x7FFFFFu;
    // Round 23-bit mantissa to 3-bit mantissa (RNE around bit 20)
    uint32_t man = frac >> 20;
    const uint32_t rem = frac & 0xFFFFFu;
    if (rem > 0x80000u || (rem == 0x80000u && (man & 1u))) {
        ++man;
        if (man == 8u) { man = 0u; ++exp; }
    }
    if (exp <= 0) return 0x08u;
    if (exp > 15 || (exp == 15 && man >= 7u)) return 0x7Eu;
    return (uint8_t)((exp << 3) | man);
}

// Nearest E2M1 nibble (0..15) for scaled float `x` (midpoint boundaries: 0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0).
__host__ __device__ __forceinline__ uint8_t f32_to_e2m1(float x) {
    const uint8_t sgn = (x < 0.0f) ? 8u : 0u;
    const float a = fabsf(x);
    uint8_t m;
    if      (a < 0.25f) m = 0u;  // 0.0
    else if (a < 0.75f) m = 1u;  // 0.5
    else if (a < 1.25f) m = 2u;  // 1.0
    else if (a < 1.75f) m = 3u;  // 1.5
    else if (a < 2.50f) m = 4u;  // 2.0
    else if (a < 3.50f) m = 5u;  // 3.0
    else if (a < 5.00f) m = 6u;  // 4.0
    else                m = 7u;  // 6.0
    return (uint8_t)(sgn | m);
}

// ============================================================================
// Pack 256-dim FP32 K or V vector -> NVFP4 (G=16: 128 B codes + 16 B UE4M3 + 1 FP32 cell_sc)
// Block: 128 threads (or 16 threads/warp: 1 thread per G=16 group -> 16 threads/vector!)
// ============================================================================
// 1 warp (32 threads) packs 2 vectors (or 1 K + 1 V of head_dim=256 simultaneously!
// Lanes 0..15 pack K groups 0..15; Lanes 16..31 pack V groups 0..15 -> 1 single warp per KV cell!).
__device__ __forceinline__ void pack_kv256_warp(const float* __restrict__ k_in,
                                                const float* __restrict__ v_in,
                                                uint8_t* __restrict__ k_codes,
                                                uint8_t* __restrict__ k_sc,
                                                float* __restrict__ k_gsc,
                                                uint8_t* __restrict__ v_codes,
                                                uint8_t* __restrict__ v_sc,
                                                float* __restrict__ v_gsc,
                                                int lane) {
    const int is_v = lane >> 4;   // 0 = K, 1 = V
    const int grp  = lane & 15;   // 0..15 (each owns 16 floats)
    const float* src = (is_v ? v_in : k_in) + (grp << 4);

    float vals[16];
    float gmax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        vals[i] = src[i];
        gmax = fmaxf(gmax, fabsf(vals[i]));
    }
    // Half-warp (16-lane) max reduction to compute cell-wide global scale `cell_sc = cmax / (6 * 448)`
    float cmax = gmax;
    cmax = fmaxf(cmax, __shfl_xor(cmax, 8, 16));
    cmax = fmaxf(cmax, __shfl_xor(cmax, 4, 16));
    cmax = fmaxf(cmax, __shfl_xor(cmax, 2, 16));
    cmax = fmaxf(cmax, __shfl_xor(cmax, 1, 16));

    const float cell_sc = (cmax > 0.0f) ? (cmax / (kE2m1Max * kE4m3Max)) : 0.0f;
    const float inv_cell = (cell_sc > 0.0f) ? (1.0f / cell_sc) : 0.0f;
    const float raw_bs = (gmax / kE2m1Max) * inv_cell;
    const uint8_t b_sc = f32_to_ue4m3(raw_bs);
    const float eff_sc = cell_sc * ue4m3_to_f32(b_sc);
    const float inv_eff = (eff_sc > 0.0f) ? (1.0f / eff_sc) : 0.0f;

    uint8_t* dst_c = (is_v ? v_codes : k_codes) + (grp << 3);
    uint8_t* dst_s = (is_v ? v_sc : k_sc);
    if (grp == 0) {
        if (is_v) *v_gsc = cell_sc;
        else      *k_gsc = cell_sc;
    }
    dst_s[grp] = b_sc;

    uint32_t w0 = 0u, w1 = 0u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q0 = f32_to_e2m1(vals[2 * i + 0] * inv_eff);
        const uint32_t q1 = f32_to_e2m1(vals[2 * i + 1] * inv_eff);
        w0 |= (q0 | (q1 << 4)) << (8 * i);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t q0 = f32_to_e2m1(vals[8 + 2 * i + 0] * inv_eff);
        const uint32_t q1 = f32_to_e2m1(vals[8 + 2 * i + 1] * inv_eff);
        w1 |= (q0 | (q1 << 4)) << (8 * i);
    }
    uint2 out_u2 = make_uint2(w0, w1);
    __builtin_memcpy(dst_c, &out_u2, 8);
}

// ============================================================================
// Fast Dot Product: FP32 Q[256] . NVFP4 K[256] across 16 lanes (1 group of 16 per lane!)
// Uses 1-cycle `v_perm_b32` FP16 unpack -> FP32 FMA accumulation!
// ============================================================================
__device__ __forceinline__ float dot_q256_nvfp4_lane16(const float q16[16],
                                                       const uint8_t* __restrict__ k_codes_grp,
                                                       uint8_t k_sc_grp,
                                                       float k_gsc) {
    uint2 u;
    __builtin_memcpy(&u, k_codes_grp, 8);
    float acc = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const v2f16 h = unpack_e2m1_pair_f16((u.x >> (8 * i)) & 0xFFu);
        acc = fmaf((float)h[0], q16[2 * i + 0], acc);
        acc = fmaf((float)h[1], q16[2 * i + 1], acc);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const v2f16 h = unpack_e2m1_pair_f16((u.y >> (8 * i)) & 0xFFu);
        acc = fmaf((float)h[0], q16[8 + 2 * i + 0], acc);
        acc = fmaf((float)h[1], q16[8 + 2 * i + 1], acc);
    }
    return acc * (k_gsc * ue4m3_to_f32(k_sc_grp));
}

// Fast V accumulation: out16[16] += prob * NVFP4 V[16] for 1 group of 16 per lane!
__device__ __forceinline__ void acc_v256_nvfp4_lane16(float out16[16], float prob,
                                                      const uint8_t* __restrict__ v_codes_grp,
                                                      uint8_t v_sc_grp,
                                                      float v_gsc) {
    uint2 u;
    __builtin_memcpy(&u, v_codes_grp, 8);
    const float sc = prob * (v_gsc * ue4m3_to_f32(v_sc_grp));
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const v2f16 h = unpack_e2m1_pair_f16((u.x >> (8 * i)) & 0xFFu);
        out16[2 * i + 0] = fmaf(sc, (float)h[0], out16[2 * i + 0]);
        out16[2 * i + 1] = fmaf(sc, (float)h[1], out16[2 * i + 1]);
    }
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const v2f16 h = unpack_e2m1_pair_f16((u.y >> (8 * i)) & 0xFFu);
        out16[8 + 2 * i + 0] = fmaf(sc, (float)h[0], out16[8 + 2 * i + 0]);
        out16[8 + 2 * i + 1] = fmaf(sc, (float)h[1], out16[8 + 2 * i + 1]);
    }
}

}  // namespace nvfp4
}  // namespace gx
