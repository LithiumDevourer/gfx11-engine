// mxfp4_rdna3.cuh — Exact GGML MXFP4 (GGML_TYPE_MXFP4 = 39) RDNA3 & x86-64 Primitives.
//
// Highest-leverage shared primitive across Phase 7 frontier native-MXFP4 MoE families:
//   - Mistral 5 Nano / NemoChonk-Nano-95B : 512 routed experts in native MXFP4, non-gated
//                                           Up -> relu(16 * tanh(x / 16))^2 -> Down (NO gate!)
//   - DeepSeek-V4.1-Flash-1214            : 384 routed experts in native MXFP4, gated
//                                           Gate+Up -> clamped SwiGLU (limit=10.0) -> Down
//   - GLM-5.3-Flash / Hy4.1-Flash         : Clamped SwiGLU (limit=10.0) & MXFP4 Engram/weights
//
// Exact GGML Format (`ggml-common.h` `block_mxfp4`, `ggml-impl.h` `ggml_e8m0_to_fp32_half`,
// `mmproj_loader.hpp:51-79`, `qwen4_vit_hip.hip:45-61`):
//   - 17 bytes / 32 weights:
//       byte  0     : uint8_t e       (UE8M0 biased-127 exponent)
//       bytes 1..16 : uint8_t qs[16]  (low nibbles -> weights [0..15], high nibbles -> [16..31])
//   - kvalues_mxfp4[16] (doubled OCP E2M1):
//       {0, 1, 2, 3, 4, 6, 8, 12,  0, -1, -2, -3, -4, -6, -8, -12}
//   - e8m0_to_fp32_half(e) = 0.5f * 2^(e - 127):
//       e <  2 -> bitcast<float>(0x00200000u << e)   (subnormal 2^-128, 2^-127)
//       e >= 2 -> bitcast<float>((uint32_t)(e - 1u) << 23)
//
// GUARDRAILS.md compliance:
//   - §1.2  : RDNA3 `v_perm_b32` 4-bit LUT masks selectors `& 0x07070707u` and expands high bit
//             via `((nibs4 & 0x08080808u) >> 3) * 0xFFu` (NEVER `* 0x1Fu`!).
//   - §1.3  : Zero cooperative grid barriers.
//   - §1.10 : Unaligned-safe 17-byte block loads via `__builtin_memcpy` (zero UB).
//   - §1.13 : Zero runtime-indexed local register arrays (0 AMDGPUPromoteAlloca).
//   - §3.1  : Zero AVX-512DQ intrinsics (uses `_mm512_extractf64x4_pd`, never `_mm512_extractf32x8_ps`);
//             identical 16-lane FP32 FMA tree across scalar, AVX2, and AVX-512 -> 0 bit diffs!
//   - §3.19 : Strict `noinline, target(...)` isolation on AVX-512 ("avx512" in symbol name,
//             zero nested lambdas) and AVX2 -> `STRAY_NON_AVX512_SYMS == 0` under `-march=x86-64-v3`.
//   - C13   : Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")`.
#pragma once

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>

#if defined(__HIPCC__)
#  include <hip/hip_runtime.h>
#endif

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
#  include <immintrin.h>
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
namespace mxfp4 {

static constexpr uint32_t kGgmlTypeMxfp4 = 39u;
static constexpr int      kBlockElems    = 32;
static constexpr int      kBlockBytes    = 17;

struct BlockMxfp4 {
    uint8_t e;        // UE8M0 biased-127 exponent
    uint8_t qs[16];   // low nibbles -> weights [0..15], high nibbles -> weights [16..31]
};
static_assert(sizeof(BlockMxfp4) == 17, "GGML block_mxfp4 must be exactly 17 bytes");

// Canonical GGML `kvalues_mxfp4[16]` (2x OCP E2M1 table).
static constexpr int8_t kMxfp4Lut[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

// Packed 4-byte two's-complement constants for RDNA3 `v_perm_b32` 16-entry LUT:
//   entries  0.. 3: { 0,  1,  2,  3} -> 0x03020100u
//   entries  4.. 7: { 4,  6,  8, 12} -> 0x0C080604u
//   entries  8..11: { 0, -1, -2, -3} -> 0xFDFEFF00u
//   entries 12..15: {-4, -6, -8,-12} -> 0xF4F8FAFCu
static constexpr uint32_t kLutLo0 = 0x03020100u;
static constexpr uint32_t kLutLo1 = 0x0C080604u;
static constexpr uint32_t kLutHi0 = 0xFDFEFF00u;
static constexpr uint32_t kLutHi1 = 0xF4F8FAFCu;

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_MXFP4_HD __host__ __device__ __forceinline__
#else
#  define GX_MXFP4_HD static inline
#endif

// Exact GGML `ggml_e8m0_to_fp32_half(uint8_t x)` = 0.5f * 2^(x - 127).
// Matches `ggml-impl.h:489-507`, `mmproj_loader.hpp:51-56`, and `qwen4_vit_hip.hip:56-61` bit-for-bit
// across all 256 values of `x` (including subnormals x=0,1 and x=2,127,254,255).
GX_MXFP4_HD float e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : (static_cast<uint32_t>(x - 1u) << 23);
    float f = 0.0f;
    __builtin_memcpy(&f, &bits, sizeof(f));
    return f;
}

// Unaligned-safe 32-bit load (GUARDRAILS §1.10: 17-byte blocks have arbitrary mod-4 offset).
GX_MXFP4_HD uint32_t ld_u32_unaligned(const uint8_t* p) {
    uint32_t v = 0u;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

// Byte-select primitive matching AMD RDNA3 `v_perm_b32 dst, src0_hi, src1_lo, sel`.
// Each byte `s` of `sel` (masked to 0..7) picks byte `s` from the 8-byte concat `{hi, lo}`.
GX_MXFP4_HD uint32_t mxfp4_perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
#if defined(__HIP_DEVICE_COMPILE__)
    uint32_t out;
    asm volatile("v_perm_b32 %0, %1, %2, %3" : "=v"(out) : "v"(hi), "v"(lo), "v"(sel));
    return out;
#else
    const uint64_t tbl = (static_cast<uint64_t>(hi) << 32) | static_cast<uint64_t>(lo);
    const uint32_t b0  = static_cast<uint32_t>((tbl >> ((sel & 0x7u) * 8u)) & 0xFFu);
    const uint32_t b1  = static_cast<uint32_t>((tbl >> (((sel >> 8) & 0x7u) * 8u)) & 0xFFu);
    const uint32_t b2  = static_cast<uint32_t>((tbl >> (((sel >> 16) & 0x7u) * 8u)) & 0xFFu);
    const uint32_t b3  = static_cast<uint32_t>((tbl >> (((sel >> 24) & 0x7u) * 8u)) & 0xFFu);
    return b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
#endif
}

// RDNA3 16-entry `v_perm_b32` 4-bit LUT decoding 4 packed nibbles (each in byte lanes 0..3, 0..15)
// into 4 packed signed `int8_t` GGML `kvalues_mxfp4` values (GUARDRAILS §1.2 compliant!).
GX_MXFP4_HD uint32_t mxfp4_lut4_perm(uint32_t nibs4) {
    const uint32_t sel = nibs4 & 0x07070707u;
    const uint32_t lo  = mxfp4_perm_b32(kLutLo1, kLutLo0, sel);
    const uint32_t hi  = mxfp4_perm_b32(kLutHi1, kLutHi0, sel);
    const uint32_t m   = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

// Exact signed-byte -> float helper (extracts lane `k` in 0..3 from packed `int8x4`).
GX_MXFP4_HD float unpack_i8_lane_f32(uint32_t packed_i8x4, int lane) {
    return static_cast<float>(static_cast<int8_t>((packed_i8x4 >> (lane * 8)) & 0xFFu));
}

// Cross-architecture integer 4-way dot primitive (`int8x4 . int8x4 + acc`) matching:
//   - AMD RDNA3 (`gfx1100`): inline `v_dot4_i32_i8` (GUARDRAILS §1.8: never `__builtin_amdgcn_sdot4`)
//   - NVIDIA Ada (`sm_89`, `CuMoePool` Wave 7.1): `__dp4a(a, b, acc)` over the EXACT same
//     `2 * E2M1` signed-int8 (`{-12..+12}`) packed `int8x4` bytes from `mxfp4_lut4_perm()`
//     paired with `e8m0_to_fp32_half(blk17[0]) = 0.5f * 2^(e - 127)`!
GX_MXFP4_HD int32_t mxfp4_sdot4(uint32_t w_i8x4, uint32_t x_i8x4, int32_t acc) {
#if defined(__HIP_DEVICE_COMPILE__)
    int32_t out;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(out) : "v"(w_i8x4), "v"(x_i8x4), "v"(acc));
    return out;
#elif defined(__CUDA_ARCH__)
    return __dp4a(static_cast<int>(w_i8x4), static_cast<int>(x_i8x4), acc);
#else
    int32_t s = acc;
    for (int lane = 0; lane < 4; ++lane) {
        const int32_t a = static_cast<int8_t>((w_i8x4 >> (lane * 8)) & 0xFFu);
        const int32_t b = static_cast<int8_t>((x_i8x4 >> (lane * 8)) & 0xFFu);
        s += a * b;
    }
    return s;
#endif
}

// Single-block 32-weight quantized int8 dot product over a 17-byte `block_mxfp4` (`blk17`) and
// 32 int8 activations (`xq32`, scaled by `x_scale`), returning exact `e8m0_to_fp32_half(blk17[0])
// * x_scale * dot_i32(2*E2M1_i8, xq32)`. Shared contract for RDNA3 `v_dot4_i32_i8` & `sm_89` `__dp4a`.
GX_MXFP4_HD float dot32_mxfp4_q8_sdot4(const uint8_t* __restrict__ blk17,
                                       const uint32_t* __restrict__ xq_u32_8,
                                       float x_scale) {
    const float d = e8m0_to_fp32_half(blk17[0]);
    const uint32_t q0 = ld_u32_unaligned(blk17 + 1);
    const uint32_t q1 = ld_u32_unaligned(blk17 + 5);
    const uint32_t q2 = ld_u32_unaligned(blk17 + 9);
    const uint32_t q3 = ld_u32_unaligned(blk17 + 13);

    int32_t s = 0;
    s = mxfp4_sdot4(mxfp4_lut4_perm(q0 & 0x0F0F0F0Fu),        xq_u32_8[0], s);
    s = mxfp4_sdot4(mxfp4_lut4_perm(q1 & 0x0F0F0F0Fu),        xq_u32_8[1], s);
    s = mxfp4_sdot4(mxfp4_lut4_perm(q2 & 0x0F0F0F0Fu),        xq_u32_8[2], s);
    s = mxfp4_sdot4(mxfp4_lut4_perm(q3 & 0x0F0F0F0Fu),        xq_u32_8[3], s);
    s = mxfp4_sdot4(mxfp4_lut4_perm((q0 >> 4) & 0x0F0F0F0Fu), xq_u32_8[4], s);
    s = mxfp4_sdot4(mxfp4_lut4_perm((q1 >> 4) & 0x0F0F0F0Fu), xq_u32_8[5], s);
    s = mxfp4_sdot4(mxfp4_lut4_perm((q2 >> 4) & 0x0F0F0F0Fu), xq_u32_8[6], s);
    s = mxfp4_sdot4(mxfp4_lut4_perm((q3 >> 4) & 0x0F0F0F0Fu), xq_u32_8[7], s);
    return (d * x_scale) * static_cast<float>(s);
}

// ============================================================================
// Activations: Clamped SwiGLU (DeepSeek-V4.1 / GLM-5.3 / Hy4.1) & Clamped ReLU^2 (NemoChonk)
// ============================================================================

// Exact DeepSeek-V4.1 / GLM-5.3 / Hy4.1 clamped SwiGLU (`swiglu_limit = 10.0f`):
//   gate = min(gate, limit)                (clamped ONLY from above!)
//   up   = clamp(up, -limit, +limit)       (clamped on BOTH sides!)
//   out  = silu(gate) * up
// Passing `limit <= 0.0f` disables clamping (unclamped SwiGLU).
GX_MXFP4_HD float swiglu_clamp_f32(float gate, float up, float limit) {
    if (limit > 0.0f) {
        gate = (gate > limit) ? limit : gate;
        up   = (up < -limit) ? -limit : ((up > limit) ? limit : up);
    }
#if defined(__HIP_DEVICE_COMPILE__)
    const float sig = 1.0f / (1.0f + __expf(-gate));
#else
    const float sig = 1.0f / (1.0f + std::exp(-gate));
#endif
    return (gate * sig) * up;
}

// Exact Mistral 5 Nano / NemoChonk-Nano-95B non-gated clamped squared-ReLU (`clamp_scale = 16.0f`):
//   out = relu(clamp_scale * tanh(x / clamp_scale))^2
// Verified against `mistral_large5/nvidia/mlp.py:33-35` and `nemochonk.cpp:26`.
GX_MXFP4_HD float relu2_tanh_clamp_f32(float x, float clamp_scale) {
    float c = x;
    if (clamp_scale > 0.0f) {
        const float inv = 1.0f / clamp_scale;
#if defined(__HIP_DEVICE_COMPILE__)
        c = clamp_scale * tanhf(x * inv);
#else
        c = clamp_scale * std::tanh(x * inv);
#endif
    }
    const float r = (c > 0.0f) ? c : 0.0f;
    return r * r;
}

// ============================================================================
// Single-Block 32-Weight MXFP4 Dot Product (0-ULP Bit-Exact Host & Device)
// ============================================================================
// Uses an identical 16-pair binary-tree FP32 reduction matching the 16-lane AVX-512 / AVX2 tree:
//   p[j] = fmaf(w_hi[j], x[j + 16], w_lo[j] * x[j])   for j = 0..15
//   t[0..7] = p[0..7] + p[8..15]
//   u[0..3] = t[0..3] + t[4..7]
//   v[0..1] = u[0..1] + u[2..3]
//   return d * (v[0] + v[1])
// Zero runtime-indexed local arrays -> 0 AMDGPUPromoteAlloca, ~12 VGPRs on gfx1100.
GX_MXFP4_HD float dot32_mxfp4_f32_core(const uint8_t* __restrict__ blk17,
                                       const float* __restrict__ x32) {
    const float d = e8m0_to_fp32_half(blk17[0]);

    const uint32_t q0 = ld_u32_unaligned(blk17 + 1);
    const uint32_t q1 = ld_u32_unaligned(blk17 + 5);
    const uint32_t q2 = ld_u32_unaligned(blk17 + 9);
    const uint32_t q3 = ld_u32_unaligned(blk17 + 13);

    const uint32_t wl0 = mxfp4_lut4_perm(q0 & 0x0F0F0F0Fu);
    const uint32_t wh0 = mxfp4_lut4_perm((q0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t wl1 = mxfp4_lut4_perm(q1 & 0x0F0F0F0Fu);
    const uint32_t wh1 = mxfp4_lut4_perm((q1 >> 4) & 0x0F0F0F0Fu);
    const uint32_t wl2 = mxfp4_lut4_perm(q2 & 0x0F0F0F0Fu);
    const uint32_t wh2 = mxfp4_lut4_perm((q2 >> 4) & 0x0F0F0F0Fu);
    const uint32_t wl3 = mxfp4_lut4_perm(q3 & 0x0F0F0F0Fu);
    const uint32_t wh3 = mxfp4_lut4_perm((q3 >> 4) & 0x0F0F0F0Fu);

    const float p0  = fmaf(unpack_i8_lane_f32(wh0, 0), x32[16], unpack_i8_lane_f32(wl0, 0) * x32[0]);
    const float p1  = fmaf(unpack_i8_lane_f32(wh0, 1), x32[17], unpack_i8_lane_f32(wl0, 1) * x32[1]);
    const float p2  = fmaf(unpack_i8_lane_f32(wh0, 2), x32[18], unpack_i8_lane_f32(wl0, 2) * x32[2]);
    const float p3  = fmaf(unpack_i8_lane_f32(wh0, 3), x32[19], unpack_i8_lane_f32(wl0, 3) * x32[3]);

    const float p4  = fmaf(unpack_i8_lane_f32(wh1, 0), x32[20], unpack_i8_lane_f32(wl1, 0) * x32[4]);
    const float p5  = fmaf(unpack_i8_lane_f32(wh1, 1), x32[21], unpack_i8_lane_f32(wl1, 1) * x32[5]);
    const float p6  = fmaf(unpack_i8_lane_f32(wh1, 2), x32[22], unpack_i8_lane_f32(wl1, 2) * x32[6]);
    const float p7  = fmaf(unpack_i8_lane_f32(wh1, 3), x32[23], unpack_i8_lane_f32(wl1, 3) * x32[7]);

    const float p8  = fmaf(unpack_i8_lane_f32(wh2, 0), x32[24], unpack_i8_lane_f32(wl2, 0) * x32[8]);
    const float p9  = fmaf(unpack_i8_lane_f32(wh2, 1), x32[25], unpack_i8_lane_f32(wl2, 1) * x32[9]);
    const float p10 = fmaf(unpack_i8_lane_f32(wh2, 2), x32[26], unpack_i8_lane_f32(wl2, 2) * x32[10]);
    const float p11 = fmaf(unpack_i8_lane_f32(wh2, 3), x32[27], unpack_i8_lane_f32(wl2, 3) * x32[11]);

    const float p12 = fmaf(unpack_i8_lane_f32(wh3, 0), x32[28], unpack_i8_lane_f32(wl3, 0) * x32[12]);
    const float p13 = fmaf(unpack_i8_lane_f32(wh3, 1), x32[29], unpack_i8_lane_f32(wl3, 1) * x32[13]);
    const float p14 = fmaf(unpack_i8_lane_f32(wh3, 2), x32[30], unpack_i8_lane_f32(wl3, 2) * x32[14]);
    const float p15 = fmaf(unpack_i8_lane_f32(wh3, 3), x32[31], unpack_i8_lane_f32(wl3, 3) * x32[15]);

    const float t0 = p0 + p8;
    const float t1 = p1 + p9;
    const float t2 = p2 + p10;
    const float t3 = p3 + p11;
    const float t4 = p4 + p12;
    const float t5 = p5 + p13;
    const float t6 = p6 + p14;
    const float t7 = p7 + p15;

    const float u0 = t0 + t4;
    const float u1 = t1 + t5;
    const float u2 = t2 + t6;
    const float u3 = t3 + t7;

    const float v0 = u0 + u2;
    const float v1 = u1 + u3;

    return d * (v0 + v1);
}

// ============================================================================
// Host CPU Scalar Reference + Isolated AVX2 + Isolated Zen 4 AVX-512
// ============================================================================

// Exact GGML scalar row dequantizer (0-ULP bit-identical to `mmproj_loader.hpp::dequant_mxfp4_row`).
static inline bool dequant_row_mxfp4_scalar(const uint8_t* __restrict__ src,
                                            float* __restrict__ dst,
                                            int64_t K) {
    if (!src || !dst || K <= 0 || (K % kBlockElems) != 0) return false;
    const int64_t nb = K / kBlockElems;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kBlockBytes;
        const float    d   = e8m0_to_fp32_half(blk[0]);
        const uint8_t* qs  = blk + 1;
        float*         out = dst + static_cast<size_t>(b) * kBlockElems;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            out[j]      = d * static_cast<float>(kMxfp4Lut[byte & 0x0Fu]);
            out[j + 16] = d * static_cast<float>(kMxfp4Lut[byte >> 4]);
        }
    }
    return true;
}

// Canonical 16-lane FP32 scalar dot product: 0-ULP BIT-IDENTICAL to AVX2 and AVX-512!
static inline float dot_row_mxfp4_scalar(const uint8_t* __restrict__ src,
                                         const float* __restrict__ x,
                                         int64_t K) {
    const int64_t nb = K / kBlockElems;
    float acc[16] = {};
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kBlockBytes;
        const float    d   = e8m0_to_fp32_half(blk[0]);
        const uint8_t* qs  = blk + 1;
        const float*   xb  = x + static_cast<size_t>(b) * kBlockElems;
        for (int j = 0; j < 16; ++j) {
            const uint8_t byte = qs[j];
            const float   wlo  = static_cast<float>(kMxfp4Lut[byte & 0x0Fu]);
            const float   whi  = static_cast<float>(kMxfp4Lut[byte >> 4]);
            const float   p    = std::fma(whi, xb[j + 16], wlo * xb[j]);
            acc[j] = std::fma(d, p, acc[j]);
        }
    }
    // Exact 16 -> 8 -> 4 -> 2 -> 1 binary reduction matching hsum256(acc_lo + acc_hi) and hsum512!
    float s8[8];
    for (int i = 0; i < 8; ++i) s8[i] = acc[i] + acc[i + 8];
    float s4[4];
    for (int i = 0; i < 4; ++i) s4[i] = s8[i] + s8[i + 4];
    const float s2_0 = s4[0] + s4[2];
    const float s2_1 = s4[1] + s4[3];
    return s2_0 + s2_1;
}

#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)

static inline bool cpu_hw_avx512_mxfp4() {
    return __builtin_cpu_supports("avx512f") &&
           __builtin_cpu_supports("avx512bw") &&
           __builtin_cpu_supports("avx512vl") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
}

static inline bool cpu_hw_avx2_mxfp4() {
    return __builtin_cpu_supports("avx2") &&
           __builtin_cpu_supports("fma") &&
           __builtin_cpu_supports("f16c");
}

// Isolated AVX2+FMA+F16C helpers (ZERO %zmm / %k / AVX-512 instructions!).
__attribute__((always_inline, target("avx2,fma,f16c")))
static inline float hsum256_ps_avx2(const __m256 v) {
    const __m128 lo = _mm256_castps256_ps128(v);
    const __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((noinline, target("avx2,fma,f16c")))
static bool dequant_row_mxfp4_avx2(const uint8_t* __restrict__ src,
                                   float* __restrict__ dst,
                                   int64_t K) {
    if (!src || !dst || K <= 0 || (K % kBlockElems) != 0) return false;
    const __m128i vlut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const int64_t nb    = K / kBlockElems;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kBlockBytes;
        const __m256   vd  = _mm256_set1_ps(e8m0_to_fp32_half(blk[0]));
        const __m128i  raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m128i  nlo = _mm_and_si128(raw, vmask);
        const __m128i  nhi = _mm_and_si128(_mm_srli_epi16(raw, 4), vmask);
        const __m128i  ilo = _mm_shuffle_epi8(vlut, nlo);
        const __m128i  ihi = _mm_shuffle_epi8(vlut, nhi);

        const __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ilo));
        const __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ilo, 8)));
        const __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ihi));
        const __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ihi, 8)));

        float* out = dst + static_cast<size_t>(b) * kBlockElems;
        _mm256_storeu_ps(out + 0,  _mm256_mul_ps(vd, w00));
        _mm256_storeu_ps(out + 8,  _mm256_mul_ps(vd, w01));
        _mm256_storeu_ps(out + 16, _mm256_mul_ps(vd, w10));
        _mm256_storeu_ps(out + 24, _mm256_mul_ps(vd, w11));
    }
    return true;
}

__attribute__((noinline, target("avx2,fma,f16c")))
static float dot_row_mxfp4_avx2(const uint8_t* __restrict__ src,
                                const float* __restrict__ x,
                                int64_t K) {
    const __m128i vlut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const int64_t nb    = K / kBlockElems;
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kBlockBytes;
        const __m256   vd  = _mm256_set1_ps(e8m0_to_fp32_half(blk[0]));
        const __m128i  raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m128i  nlo = _mm_and_si128(raw, vmask);
        const __m128i  nhi = _mm_and_si128(_mm_srli_epi16(raw, 4), vmask);
        const __m128i  ilo = _mm_shuffle_epi8(vlut, nlo);
        const __m128i  ihi = _mm_shuffle_epi8(vlut, nhi);

        const __m256 w00 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ilo));
        const __m256 w01 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ilo, 8)));
        const __m256 w10 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(ihi));
        const __m256 w11 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(ihi, 8)));

        const float* xb  = x + static_cast<size_t>(b) * kBlockElems;
        const __m256 slo = _mm256_fmadd_ps(w10, _mm256_loadu_ps(xb + 16),
                                           _mm256_mul_ps(w00, _mm256_loadu_ps(xb + 0)));
        const __m256 shi = _mm256_fmadd_ps(w11, _mm256_loadu_ps(xb + 24),
                                           _mm256_mul_ps(w01, _mm256_loadu_ps(xb + 8)));
        acc0 = _mm256_fmadd_ps(vd, slo, acc0);
        acc1 = _mm256_fmadd_ps(vd, shi, acc1);
    }
    return hsum256_ps_avx2(_mm256_add_ps(acc0, acc1));
}

// Isolated Zen 4 AVX-512 helpers (GUARDRAILS §3.1 & §3.19):
//   - "avx512" in every symbol name
//   - STRICTLY NO AVX-512DQ intrinsics (uses `_mm512_extractf64x4_pd`, never `_mm512_extractf32x8_ps`)
//   - STRICTLY NO nested lambdas inside target-attributed functions
__attribute__((always_inline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static inline float hsum512_ps_avx512(const __m512 v) {
    const __m256 lo256 = _mm512_castps512_ps256(v);
    const __m256 hi256 = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(v), 1));
    const __m256 sum8  = _mm256_add_ps(lo256, hi256);
    const __m128 lo128 = _mm256_castps256_ps128(sum8);
    const __m128 hi128 = _mm256_extractf128_ps(sum8, 1);
    __m128 s = _mm_add_ps(lo128, hi128);
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));
    return _mm_cvtss_f32(s);
}

__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static bool dequant_row_mxfp4_avx512(const uint8_t* __restrict__ src,
                                     float* __restrict__ dst,
                                     int64_t K) {
    if (!src || !dst || K <= 0 || (K % kBlockElems) != 0) return false;
    const __m128i vlut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const int64_t nb    = K / kBlockElems;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kBlockBytes;
        const __m512   vd  = _mm512_set1_ps(e8m0_to_fp32_half(blk[0]));
        const __m128i  raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m128i  nlo = _mm_and_si128(raw, vmask);
        const __m128i  nhi = _mm_and_si128(_mm_srli_epi16(raw, 4), vmask);
        const __m128i  ilo = _mm_shuffle_epi8(vlut, nlo);
        const __m128i  ihi = _mm_shuffle_epi8(vlut, nhi);

        const __m512 wlo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ilo));
        const __m512 whi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ihi));

        float* out = dst + static_cast<size_t>(b) * kBlockElems;
        _mm512_storeu_ps(out + 0,  _mm512_mul_ps(vd, wlo));
        _mm512_storeu_ps(out + 16, _mm512_mul_ps(vd, whi));
    }
    return true;
}

__attribute__((noinline, target("avx512f,avx512bw,avx512vl,fma,f16c")))
static float dot_row_mxfp4_avx512(const uint8_t* __restrict__ src,
                                  const float* __restrict__ x,
                                  int64_t K) {
    const __m128i vlut  = _mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                        0, -1, -2, -3, -4, -6, -8, -12);
    const __m128i vmask = _mm_set1_epi8(0x0F);
    const int64_t nb    = K / kBlockElems;
    __m512 acc = _mm512_setzero_ps();
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* blk = src + static_cast<size_t>(b) * kBlockBytes;
        const __m512   vd  = _mm512_set1_ps(e8m0_to_fp32_half(blk[0]));
        const __m128i  raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(blk + 1));
        const __m128i  nlo = _mm_and_si128(raw, vmask);
        const __m128i  nhi = _mm_and_si128(_mm_srli_epi16(raw, 4), vmask);
        const __m128i  ilo = _mm_shuffle_epi8(vlut, nlo);
        const __m128i  ihi = _mm_shuffle_epi8(vlut, nhi);

        const __m512 wlo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ilo));
        const __m512 whi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(ihi));

        const float* xb  = x + static_cast<size_t>(b) * kBlockElems;
        const __m512 vp  = _mm512_fmadd_ps(whi, _mm512_loadu_ps(xb + 16),
                                           _mm512_mul_ps(wlo, _mm512_loadu_ps(xb + 0)));
        acc = _mm512_fmadd_ps(vd, vp, acc);
    }
    return hsum512_ps_avx512(acc);
}

#endif  // !__HIP_DEVICE_COMPILE__ && __x86_64__

// Runtime-dispatched CPU dequant & dot (safe on AVX-512, AVX2-only, and non-x86 hosts).
static inline bool dequant_row_mxfp4_cpu(const uint8_t* __restrict__ src,
                                         float* __restrict__ dst,
                                         int64_t K) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
    if (cpu_hw_avx512_mxfp4()) return dequant_row_mxfp4_avx512(src, dst, K);
    if (cpu_hw_avx2_mxfp4())   return dequant_row_mxfp4_avx2(src, dst, K);
#endif
    return dequant_row_mxfp4_scalar(src, dst, K);
}

static inline float dot_row_mxfp4_cpu(const uint8_t* __restrict__ src,
                                      const float* __restrict__ x,
                                      int64_t K) {
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__x86_64__)
    if (cpu_hw_avx512_mxfp4()) return dot_row_mxfp4_avx512(src, x, K);
    if (cpu_hw_avx2_mxfp4())   return dot_row_mxfp4_avx2(src, x, K);
#endif
    return dot_row_mxfp4_scalar(src, x, K);
}

// ============================================================================
// Host FP32 Reference Oracles for GEMV & MoE Kernels
// ============================================================================
static inline void mxfp4_gemv_ref(const uint8_t* W, const float* X,
                                  int T, int M, int K, float* Y) {
    const size_t row_bytes = static_cast<size_t>(K / kBlockElems) * kBlockBytes;
    for (int t = 0; t < T; ++t) {
        const float* xt = X + static_cast<size_t>(t) * K;
        float*       yt = Y + static_cast<size_t>(t) * M;
        for (int r = 0; r < M; ++r) {
            yt[r] = dot_row_mxfp4_cpu(W + static_cast<size_t>(r) * row_bytes, xt, K);
        }
    }
}

static inline void mxfp4_moe_gu_swiglu_clamp_ref(
    const uint8_t* W_gate,
    const uint8_t* W_up,
    const float*   X,
    const int32_t* exp_ids,
    const int32_t* tok_ids,
    int            n_tasks,
    int            K,
    int            inter,
    float          swiglu_limit,
    float*         H_out)
{
    const size_t row_bytes = static_cast<size_t>(K / kBlockElems) * kBlockBytes;
    const size_t exp_bytes = static_cast<size_t>(inter) * row_bytes;
    for (int u = 0; u < n_tasks; ++u) {
        const int    e  = exp_ids[u];
        const int    t  = tok_ids[u];
        const float* xt = X + static_cast<size_t>(t) * K;
        const uint8_t* wg = W_gate + static_cast<size_t>(e) * exp_bytes;
        const uint8_t* wu = W_up   + static_cast<size_t>(e) * exp_bytes;
        float*         ho = H_out  + static_cast<size_t>(u) * inter;
        for (int r = 0; r < inter; ++r) {
            const float g = dot_row_mxfp4_cpu(wg + static_cast<size_t>(r) * row_bytes, xt, K);
            const float up = dot_row_mxfp4_cpu(wu + static_cast<size_t>(r) * row_bytes, xt, K);
            ho[r] = swiglu_clamp_f32(g, up, swiglu_limit);
        }
    }
}

static inline void mxfp4_moe_up_relu2_clamp_ref(
    const uint8_t* W_up,
    const float*   X,
    const int32_t* exp_ids,
    const int32_t* tok_ids,
    int            n_tasks,
    int            K,
    int            inter,
    float          clamp_scale,
    float*         H_out)
{
    const size_t row_bytes = static_cast<size_t>(K / kBlockElems) * kBlockBytes;
    const size_t exp_bytes = static_cast<size_t>(inter) * row_bytes;
    for (int u = 0; u < n_tasks; ++u) {
        const int      e  = exp_ids[u];
        const int      t  = tok_ids[u];
        const float*   xt = X    + static_cast<size_t>(t) * K;
        const uint8_t* wu = W_up + static_cast<size_t>(e) * exp_bytes;
        float*         ho = H_out + static_cast<size_t>(u) * inter;
        for (int r = 0; r < inter; ++r) {
            const float up = dot_row_mxfp4_cpu(wu + static_cast<size_t>(r) * row_bytes, xt, K);
            ho[r] = relu2_tanh_clamp_f32(up, clamp_scale);
        }
    }
}

static inline void mxfp4_moe_down_add_ref(
    const uint8_t* W_down,       // [n_exp][out_dim][inter/32 * 17 B]
    const float*   H_in,         // [T * top_k][inter]
    const int32_t* exp_ids,      // [T * top_k]
    const float*   weights,      // [T * top_k]
    const float*   bias_add,     // Optional [T][out_dim] (e.g. shared expert output, or nullptr)
    int            T,
    int            top_k,
    int            inter,
    int            out_dim,
    bool           accumulate,
    float*         Y_out)        // [T][out_dim]
{
    const size_t row_bytes = static_cast<size_t>(inter / kBlockElems) * kBlockBytes;
    const size_t exp_bytes = static_cast<size_t>(out_dim) * row_bytes;
    for (int t = 0; t < T; ++t) {
        float* yt = Y_out + static_cast<size_t>(t) * out_dim;
        const float* bt = bias_add ? (bias_add + static_cast<size_t>(t) * out_dim) : nullptr;
        for (int r = 0; r < out_dim; ++r) {
            float acc = accumulate ? yt[r] : (bt ? bt[r] : 0.0f);
            for (int k = 0; k < top_k; ++k) {
                const int      slot = t * top_k + k;
                const int      e    = exp_ids[slot];
                const float    w    = weights[slot];
                const float*   h    = H_in   + static_cast<size_t>(slot) * inter;
                const uint8_t* wd   = W_down + static_cast<size_t>(e) * exp_bytes +
                                      static_cast<size_t>(r) * row_bytes;
                const float    v    = dot_row_mxfp4_cpu(wd, h, inter);
                acc = std::fma(w, v, acc);
            }
            yt[r] = acc;
        }
    }
}

// ============================================================================
// RDNA3 (`gfx1100`) HIP Device Primitives & Zero-Spill Kernels
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float dot32_mxfp4_f32(const uint8_t* __restrict__ blk17,
                                                 const float* __restrict__ x32) {
    return dot32_mxfp4_f32_core(blk17, x32);
}

__device__ __forceinline__ float mxfp4_warp_red32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

// Helper: Wave32 stripe-dot of one MXFP4 row of length K (K % 32 == 0) against FP32 vector `x`.
__device__ __forceinline__ float mxfp4_row_dot_wave32(const uint8_t* __restrict__ w_row,
                                                      const float* __restrict__ x,
                                                      int nb,
                                                      int lane) {
    float acc = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        acc += dot32_mxfp4_f32(w_row + static_cast<size_t>(b) * kBlockBytes,
                               x + static_cast<size_t>(b) * kBlockElems);
    }
    return mxfp4_warp_red32(acc);
}

// Kernel 0: Exact Block-Wise MXFP4 -> FP32 Dequantizer using RDNA3 `v_perm_b32` `lut4`.
// Grid: dim3((n_blocks + 255) / 256), Block: 256 threads (1 thread per 32-weight block).
// 0 LDS, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_mxfp4_dequant_f32(const uint8_t* __restrict__ src,
                    float* __restrict__ dst,
                    int64_t n_blocks) {
    GX_KACQ();
    const int64_t b = static_cast<int64_t>(blockIdx.x) * 256 + static_cast<int64_t>(threadIdx.x);
    if (b >= n_blocks) return;

    const uint8_t* blk = src + static_cast<size_t>(b) * kBlockBytes;
    const float    d   = e8m0_to_fp32_half(blk[0]);
    float*         out = dst + static_cast<size_t>(b) * kBlockElems;

    const uint32_t q0 = ld_u32_unaligned(blk + 1);
    const uint32_t q1 = ld_u32_unaligned(blk + 5);
    const uint32_t q2 = ld_u32_unaligned(blk + 9);
    const uint32_t q3 = ld_u32_unaligned(blk + 13);

    const uint32_t wl0 = mxfp4_lut4_perm(q0 & 0x0F0F0F0Fu);
    const uint32_t wh0 = mxfp4_lut4_perm((q0 >> 4) & 0x0F0F0F0Fu);
    const uint32_t wl1 = mxfp4_lut4_perm(q1 & 0x0F0F0F0Fu);
    const uint32_t wh1 = mxfp4_lut4_perm((q1 >> 4) & 0x0F0F0F0Fu);
    const uint32_t wl2 = mxfp4_lut4_perm(q2 & 0x0F0F0F0Fu);
    const uint32_t wh2 = mxfp4_lut4_perm((q2 >> 4) & 0x0F0F0F0Fu);
    const uint32_t wl3 = mxfp4_lut4_perm(q3 & 0x0F0F0F0Fu);
    const uint32_t wh3 = mxfp4_lut4_perm((q3 >> 4) & 0x0F0F0F0Fu);

    out[0]  = d * unpack_i8_lane_f32(wl0, 0); out[1]  = d * unpack_i8_lane_f32(wl0, 1);
    out[2]  = d * unpack_i8_lane_f32(wl0, 2); out[3]  = d * unpack_i8_lane_f32(wl0, 3);
    out[4]  = d * unpack_i8_lane_f32(wl1, 0); out[5]  = d * unpack_i8_lane_f32(wl1, 1);
    out[6]  = d * unpack_i8_lane_f32(wl1, 2); out[7]  = d * unpack_i8_lane_f32(wl1, 3);
    out[8]  = d * unpack_i8_lane_f32(wl2, 0); out[9]  = d * unpack_i8_lane_f32(wl2, 1);
    out[10] = d * unpack_i8_lane_f32(wl2, 2); out[11] = d * unpack_i8_lane_f32(wl2, 3);
    out[12] = d * unpack_i8_lane_f32(wl3, 0); out[13] = d * unpack_i8_lane_f32(wl3, 1);
    out[14] = d * unpack_i8_lane_f32(wl3, 2); out[15] = d * unpack_i8_lane_f32(wl3, 3);

    out[16] = d * unpack_i8_lane_f32(wh0, 0); out[17] = d * unpack_i8_lane_f32(wh0, 1);
    out[18] = d * unpack_i8_lane_f32(wh0, 2); out[19] = d * unpack_i8_lane_f32(wh0, 3);
    out[20] = d * unpack_i8_lane_f32(wh1, 0); out[21] = d * unpack_i8_lane_f32(wh1, 1);
    out[22] = d * unpack_i8_lane_f32(wh1, 2); out[23] = d * unpack_i8_lane_f32(wh1, 3);
    out[24] = d * unpack_i8_lane_f32(wh2, 0); out[25] = d * unpack_i8_lane_f32(wh2, 1);
    out[26] = d * unpack_i8_lane_f32(wh2, 2); out[27] = d * unpack_i8_lane_f32(wh2, 3);
    out[28] = d * unpack_i8_lane_f32(wh3, 0); out[29] = d * unpack_i8_lane_f32(wh3, 1);
    out[30] = d * unpack_i8_lane_f32(wh3, 2); out[31] = d * unpack_i8_lane_f32(wh3, 3);
}

// Kernel 1: Wave32 Row-Parallel MXFP4 GEMV (`Y[T, M] = X[T, K] @ W[M, K]^T`).
// Grid: dim3((M + 7) / 8, T), Block: 256 threads (8 waves = 8 rows per CTA).
// 0 LDS, ~32 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_mxfp4_gemv_f32(const uint8_t* __restrict__ W,
                 const float* __restrict__   X,
                 int                         M,
                 int                         K,
                 int                         T,
                 float* __restrict__         Y) {
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= M || t >= T) return;

    const int    nb        = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * kBlockBytes;
    const float  acc       = mxfp4_row_dot_wave32(
        W + static_cast<size_t>(row) * row_bytes,
        X + static_cast<size_t>(t) * K,
        nb, lane);
    if (lane == 0) {
        Y[static_cast<size_t>(t) * M + row] = acc;
    }
}

// Kernel 2: Fused MoE Gate+Up + Clamped SwiGLU (`swiglu_limit = 10.0f` for DeepSeek-V4.1 & GLM-5.3).
// Sequential Gate then Up wave32 loops (GUARDRAILS §3.19: prevents VGPR interleaving -> 0 spills).
// Grid: dim3((inter + 7) / 8, n_tasks), Block: 256 threads (8 waves = 8 output rows per CTA).
// 0 LDS, ~36 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_mxfp4_moe_gu_swiglu_clamp(const uint8_t* __restrict__ W_gate,
                            const uint8_t* __restrict__ W_up,
                            const float* __restrict__   X,
                            const int32_t* __restrict__ exp_ids,
                            const int32_t* __restrict__ tok_ids,
                            int                         n_tasks,
                            int                         K,
                            int                         inter,
                            float                       swiglu_limit,
                            float* __restrict__         H_out) {
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int u    = static_cast<int>(blockIdx.y);
    if (row >= inter || u >= n_tasks) return;

    const int    e         = exp_ids[u];
    const int    t         = tok_ids[u];
    const int    nb        = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * kBlockBytes;
    const size_t exp_off   = (static_cast<size_t>(e) * inter + row) * row_bytes;
    const float* xt        = X + static_cast<size_t>(t) * K;

    const float gate_v = mxfp4_row_dot_wave32(W_gate + exp_off, xt, nb, lane);
    const float up_v   = mxfp4_row_dot_wave32(W_up   + exp_off, xt, nb, lane);

    if (lane == 0) {
        H_out[static_cast<size_t>(u) * inter + row] = swiglu_clamp_f32(gate_v, up_v, swiglu_limit);
    }
}

// Kernel 3: Non-Gated MoE Up + Clamped ReLU^2 (`relu(16 * tanh(x / 16))^2` for NemoChonk-Nano-95B).
// Strictly NO `gate` matrix (saves 33% MoE weight bandwidth!).
// Grid: dim3((inter + 7) / 8, n_tasks), Block: 256 threads (8 waves = 8 output rows per CTA).
// 0 LDS, ~32 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_mxfp4_moe_up_relu2_clamp(const uint8_t* __restrict__ W_up,
                           const float* __restrict__   X,
                           const int32_t* __restrict__ exp_ids,
                           const int32_t* __restrict__ tok_ids,
                           int                         n_tasks,
                           int                         K,
                           int                         inter,
                           float                       clamp_scale,
                           float* __restrict__         H_out) {
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int u    = static_cast<int>(blockIdx.y);
    if (row >= inter || u >= n_tasks) return;

    const int    e         = exp_ids[u];
    const int    t         = tok_ids[u];
    const int    nb        = K >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * kBlockBytes;
    const size_t exp_off   = (static_cast<size_t>(e) * inter + row) * row_bytes;
    const float* xt        = X + static_cast<size_t>(t) * K;

    const float up_v = mxfp4_row_dot_wave32(W_up + exp_off, xt, nb, lane);
    if (lane == 0) {
        H_out[static_cast<size_t>(u) * inter + row] = relu2_tanh_clamp_f32(up_v, clamp_scale);
    }
}

// Kernel 4: Router-Weight Weighted MXFP4 Down + Deterministic Ascending Router-Rank FP32 Accum.
// Strictly obeys GUARDRAILS §3.1 / §3.19: zero atomics, ascending k = 0..top_k-1 `fmaf(w, v, acc)`.
// Grid: dim3((out_dim + 7) / 8, T), Block: 256 threads (8 waves = 8 output rows per CTA).
// 0 LDS, ~36 VGPR, 0 spills, 0 priv.
__global__ void __launch_bounds__(256, 4)
k_mxfp4_moe_down_add(const uint8_t* __restrict__ W_down,     // [n_exp][out_dim][inter/32 * 17 B]
                     const float* __restrict__   H_in,       // [T * top_k][inter]
                     const int32_t* __restrict__ exp_ids,    // [T * top_k]
                     const float* __restrict__   weights,    // [T * top_k]
                     const float* __restrict__   bias_add,   // Optional [T][out_dim] (or nullptr)
                     int                         T,
                     int                         top_k,
                     int                         inter,
                     int                         out_dim,
                     int                         accumulate, // 1 => add into Y_out, 0 => overwrite
                     float* __restrict__         Y_out) {    // [T][out_dim]
    GX_KACQ();
    const int tid  = static_cast<int>(threadIdx.x);
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= out_dim || t >= T) return;

    const int    nb        = inter >> 5;
    const size_t row_bytes = static_cast<size_t>(nb) * kBlockBytes;
    const size_t exp_bytes = static_cast<size_t>(out_dim) * row_bytes;
    const size_t out_idx   = static_cast<size_t>(t) * out_dim + row;

    float acc = 0.0f;
    if (lane == 0) {
        if (accumulate) {
            acc = Y_out[out_idx];
        } else if (bias_add != nullptr) {
            acc = bias_add[out_idx];
        }
    }

    for (int k = 0; k < top_k; ++k) {
        const int      slot = t * top_k + k;
        const int      e    = exp_ids[slot];
        const float    w    = weights[slot];
        const float*   h    = H_in + static_cast<size_t>(slot) * inter;
        const uint8_t* wd   = W_down + static_cast<size_t>(e) * exp_bytes +
                              static_cast<size_t>(row) * row_bytes;
        const float v = mxfp4_row_dot_wave32(wd, h, nb, lane);
        if (lane == 0) {
            acc = fmaf(w, v, acc);
        }
    }

    if (lane == 0) {
        Y_out[out_idx] = acc;
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace mxfp4
}  // namespace gx
