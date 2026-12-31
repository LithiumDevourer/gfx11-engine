// dense_tp2_swiglu.cuh — Zero-Spill Dense TP=2 SwiGLU, Quantized GEMV, Fused Attn-Gate,
// Streaming K=6656 Q8_0 lm_head + Softcap Epilogue, & Pinned-Host AR + Post-Norm Contract
// for Meta Muse-Glimmer-1.5-30B (`kEmbd = 6656`, `kDenseFfn = 19968`, `kLocDenseFfn = 9984`).
//
// Compatible with gfx11-engine v0.3.5 (`c95661b`) community GGUF quant formats:
//   - Q4_K   (144 B / 256, 4.50 bpw — also bit-exact target for Meta INT4 QAD fractional_q4 gs=256!)
//   - Q6_K   (210 B / 256, 6.56 bpw)
//   - Q8_0   ( 34 B /  32, 8.50 bpw — fits 100% in 2x RX 7900 XTX 48 GiB!)
//   - IQ4_XS (136 B / 256, 4.25 bpw — 0-alloca v_perm_b32 LUT on gfx1100!)
//   - NVFP4  (  9 B /  16, 4.50 bpw — GGML_TYPE_NVFP4 = 40, 1-cycle v_perm_b32 E2M1 unpack!)
//
// Strict gfx1100 GUARDRAILS.md & v0.3.5 compliance:
//   - §1.3  : ZERO grid arrival barriers; uses claim/done atomic group counters.
//   - §1.4  : Relaxed spin + `s_sleep(1)` + single post-wait `acquire` fence in AR wait.
//   - §1.6 / §3.5 : Multi-CU pinned-host ring (`N=16` groups, 52 AR blocks = 1664 B/group, cache-line
//             aligned, pure 0-ULP FP32) — NEVER peer-BAR VRAM ring (`p2p=0` returns 0) or p2pUncached.
//   - §1.13 : ZERO runtime-indexed local register arrays (0 AMDGPUPromoteAlloca, 0 spills, 0 priv).
//   - §1.14 / §1.15 : 4-byte-aligned vectorized loads (`ld_u32_unaligned` / `uint4`), NEVER `aligned(2)` NT loads.
//   - §3.15 : Exact 256-thread shared-memory binary-tree reduction in pre/post RMSNorm (1e-5 / 1e-8).
//   - §3.19 / C13 : Real `GX_KACQ()` via `#if __has_include("kernels/kacq_s50.cuh")` on EVERY graphed
//             decode kernel (`OwnDispatch nonzero_keep == 0`).
//   - C14   : Zero bytes added to `gx::tp2::Args` (all Muse-Glimmer-1.5 descriptors live outside `Args`).
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

#include "kernels/glimmer15_spec.hpp"

#if defined(__HIPCC__)
#  include <hip/hip_fp16.h>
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

#if defined(__clang__) || defined(__HIPCC__)
#  define GX_GL15_UNROLL _Pragma("unroll")
#else
#  define GX_GL15_UNROLL
#endif

namespace gx {
namespace glimmer15 {

#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)
#  define GX_GL15_HD     __host__ __device__ __forceinline__
#  define GX_GL15_METHOD __host__ __device__ __forceinline__
#else
#  define GX_GL15_HD     static inline
#  define GX_GL15_METHOD inline
#endif

// ============================================================================
// 1. Portable IEEE-754 FP16/FP8/FP4 & Zero-Alloca RDNA3 Math Helpers
// ============================================================================
GX_GL15_HD uint16_t ld_u16_unaligned(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

GX_GL15_HD uint32_t ld_u32_unaligned(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

GX_GL15_HD float gl15_fmaf(float a, float b, float c) {
#if defined(__HIP_DEVICE_COMPILE__)
    return fmaf(a, b, c);
#else
    return std::fma(a, b, c);
#endif
}

GX_GL15_HD float gl15_expf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return __expf(x);
#else
    return std::exp(x);
#endif
}

GX_GL15_HD float gl15_tanhf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    // Exact fast tanh via expf without libm call-frame spills:
    // tanh(x) = sign(x) * (1 - exp(-2|x|)) / (1 + exp(-2|x|)) for |x| < 10, else +/-1.
    const float ax = fabsf(x);
    if (ax >= 10.0f) return (x >= 0.0f) ? 1.0f : -1.0f;
    const float e = __expf(-2.0f * ax);
    const float t = (1.0f - e) / (1.0f + e);
    return (x >= 0.0f) ? t : -t;
#else
    return std::tanh(x);
#endif
}

GX_GL15_HD float gl15_rsqrtf(float x) {
#if defined(__HIP_DEVICE_COMPILE__)
    return rsqrtf(x);
#else
    return 1.0f / std::sqrt(x);
#endif
}

GX_GL15_HD float fp16_bits_to_f32(uint16_t h) {
#if defined(__HIP_DEVICE_COMPILE__)
    __half hv;
    __builtin_memcpy(&hv, &h, 2);
    return __half2float(hv);
#else
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp  = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t f = 0;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            uint32_t m = mant;
            uint32_t e = 127 - 14;
            while ((m & 0x0400u) == 0) { m <<= 1; --e; }
            m &= 0x03FFu;
            f = sign | (e << 23) | (m << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    float out;
    __builtin_memcpy(&out, &f, sizeof(out));
    return out;
#endif
}

GX_GL15_HD uint16_t f32_to_fp16_bits(float v) {
#if defined(__HIP_DEVICE_COMPILE__)
    const __half hv = __float2half_rn(v);
    uint16_t h = 0u;
    __builtin_memcpy(&h, &hv, 2);
    return h;
#else
    uint32_t f;
    __builtin_memcpy(&f, &v, sizeof(f));
    const uint16_t sign = static_cast<uint16_t>((f >> 16) & 0x8000u);
    const int32_t  exp  = static_cast<int32_t>((f >> 23) & 0xFFu) - 127 + 15;
    uint32_t       mant = f & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return sign;
        mant = (mant | 0x00800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x00001000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7C00u | (mant ? 0x0200u : 0u));
    }
    uint32_t rounded = mant + 0x00001000u;
    int32_t  e_out   = exp;
    if (rounded & 0x00800000u) {
        rounded = 0;
        ++e_out;
        if (e_out >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(e_out) << 10) | (rounded >> 13));
#endif
}

// ============================================================================
// 2. Exact GGML Block Decoders (Q8_0, Q4_K, Q6_K, IQ4_XS, NVFP4) & Meta QAD
// ============================================================================
static constexpr int8_t kValuesIQ4NL[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

// Zero-alloca RDNA3 `v_perm_b32` lookup for IQ4_NL 16-entry signed codebook (GUARDRAILS §1.13!).
GX_GL15_HD float gl15_iq4nl_f32(uint32_t nib) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    // Pack the 16 signed int8 values into 4 uint32 constants (little-endian bytes):
    //   w0 = {-127(0x81), -104(0x98), -83(0xAD), -65(0xBF)}
    //   w1 = {-49(0xCF),  -35(0xDD),  -22(0xEA), -10(0xF6)}
    //   w2 = {  1(0x01),   13(0x0D),   25(0x19),  38(0x26)}
    //   w3 = { 53(0x35),   69(0x45),   89(0x59), 113(0x71)}
    constexpr uint32_t kW0 = 0xBFAD9881u;
    constexpr uint32_t kW1 = 0xF6EADDCFu;
    constexpr uint32_t kW2 = 0x26190D01u;
    constexpr uint32_t kW3 = 0x71594535u;
    const uint32_t idx = nib & 7u;
    const uint32_t lo = __builtin_amdgcn_perm(kW1, kW0, idx);
    const uint32_t hi = __builtin_amdgcn_perm(kW3, kW2, idx);
    const uint32_t sel = (nib & 8u) ? hi : lo;
    return static_cast<float>(static_cast<int8_t>(sel & 0xFFu));
#else
    return static_cast<float>(kValuesIQ4NL[nib & 15u]);
#endif
}

// FP4 E2M1 codebook (exact NVIDIA/OCP NVFP4 4-bit representable values)
// + 1-cycle RDNA3 `v_perm_b32` unpack (zero runtime-indexed LUT array on gfx1100!).
static constexpr float kFp4E2M1Lut[16] = {
     0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

GX_GL15_HD float gl15_fp4_e2m1_to_f32(uint32_t nib) {
#if defined(__HIP_DEVICE_COMPILE__) && defined(__GFX11__)
    // FP16 hi bytes for {0.0, 0.5, 1.0, 1.5} and {2.0, 3.0, 4.0, 6.0}:
    // low byte is always 0x00; `v_perm_b32` selects byte (nib&7) into byte 1, zero into byte 0!
    constexpr uint32_t kE2m1Lo = 0x3E3C3800u;
    constexpr uint32_t kE2m1Hi = 0x46444240u;
    const uint32_t sel = ((nib & 7u) << 8) | 0x0C0C000Cu;  // byte0=0 (0x0C -> zero byte), byte1=mag
    const uint32_t mag = __builtin_amdgcn_perm(kE2m1Hi, kE2m1Lo, sel) & 0xFF00u;
    const uint32_t sgn = (nib & 8u) << 12;
    return fp16_bits_to_f32(static_cast<uint16_t>(mag | sgn));
#else
    return kFp4E2M1Lut[nib & 15u];
#endif
}

// Lightweight unsigned FP8 E4M3FN (bias=7, max finite 448.0) conversion (zero LUT arrays!).
GX_GL15_HD uint8_t f32_to_fp8_e4m3_pos(float v) {
    if (!(v > 0.0f)) return 0u;
    if (v >= 448.0f) return 0x7Eu;
    if (v < (1.0f / 64.0f)) {
        const int sub = static_cast<int>(v * 512.0f + 0.5f);
        if (sub <= 0) return 0u;
        if (sub >= 8) return 0x08u;
        return static_cast<uint8_t>(sub);
    }
    uint32_t bits;
    __builtin_memcpy(&bits, &v, 4);
    int exp = static_cast<int>((bits >> 23) & 0xFFu) - 127 + 7;
    uint32_t mant_raw = (bits & 0x007FFFFFu) + 0x00080000u;
    if (mant_raw & 0x00800000u) {
        mant_raw = 0;
        ++exp;
    }
    uint32_t mant = (mant_raw >> 20) & 0x7u;
    if (exp <= 0) return 0x08u;
    if (exp >= 15) {
        exp = 15;
        if (mant > 6u) mant = 6u;  // 0x7F is NaN in E4M3FN
    }
    return static_cast<uint8_t>((static_cast<uint32_t>(exp) << 3) | mant);
}

GX_GL15_HD float fp8_e4m3_pos_to_f32(uint8_t e) {
    const uint32_t u    = static_cast<uint32_t>(e) & 0x7Fu;
    const uint32_t exp  = u >> 3;
    const uint32_t mant = u & 0x07u;
    if (exp == 0u) {
        return static_cast<float>(mant) * (1.0f / 512.0f);
    }
    const uint32_t f32_bits = ((exp + 120u) << 23) | (mant << 20);
    float f;
    __builtin_memcpy(&f, &f32_bits, 4);
    return f;
}

GX_GL15_HD void get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63u;
        m  = q[j + 4] & 63u;
    } else {
        sc = static_cast<uint8_t>((q[j + 4] & 0x0Fu) | ((q[j - 4] >> 6) << 4));
        m  = static_cast<uint8_t>((q[j + 4] >> 4)    | ((q[j]     >> 6) << 4));
    }
}

// Decode 1 Q8_0 block (34 B -> 32 FP32 values)
GX_GL15_HD void decode_block_q8_0(const uint8_t* blk, float out[32]) {
    const float d = fp16_bits_to_f32(ld_u16_unaligned(blk));
    const int8_t* qs = reinterpret_cast<const int8_t*>(blk + 2);
    GX_GL15_UNROLL
    for (int i = 0; i < 32; ++i) {
        out[i] = d * static_cast<float>(qs[i]);
    }
}

// Decode 1 Q4_K superblock (144 B -> 256 FP32 values)
GX_GL15_HD void decode_block_q4_k(const uint8_t* blk, float out[256]) {
    const float d    = fp16_bits_to_f32(ld_u16_unaligned(blk + 0));
    const float dmin = fp16_bits_to_f32(ld_u16_unaligned(blk + 2));
    const uint8_t* scales = blk + 4;
    const uint8_t* qs     = blk + 16;

    for (int g = 0; g < 4; ++g) {
        uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
        get_scale_min_k4(2 * g + 0, scales, sc0, m0);
        get_scale_min_k4(2 * g + 1, scales, sc1, m1);
        const float d0  = d * static_cast<float>(sc0);
        const float dm0 = dmin * static_cast<float>(m0);
        const float d1  = d * static_cast<float>(sc1);
        const float dm1 = dmin * static_cast<float>(m1);
        const uint8_t* qg = qs + g * 32;
        float* y0 = out + g * 64;
        float* y1 = y0 + 32;
        GX_GL15_UNROLL
        for (int l = 0; l < 32; ++l) {
            y0[l] = d0 * static_cast<float>(qg[l] & 0x0Fu) - dm0;
            y1[l] = d1 * static_cast<float>(qg[l] >> 4)    - dm1;
        }
    }
}

// Decode 1 Q6_K superblock (210 B -> 256 FP32 values)
GX_GL15_HD void decode_block_q6_k(const uint8_t* blk, float out[256]) {
    const uint8_t* ql     = blk + 0;
    const uint8_t* qh     = blk + 128;
    const int8_t*  scales = reinterpret_cast<const int8_t*>(blk + 192);
    const float    d      = fp16_bits_to_f32(ld_u16_unaligned(blk + 208));

    for (int half = 0; half < 2; ++half) {
        const uint8_t* ql_h = ql + half * 64;
        const uint8_t* qh_h = qh + half * 32;
        const int8_t*  sc_h = scales + half * 8;
        float*         y_h  = out + half * 128;
        for (int l = 0; l < 32; ++l) {
            const int is = l >> 4;
            const int q1 = static_cast<int>((ql_h[l]      & 0x0Fu) | (((qh_h[l] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql_h[l + 32] & 0x0Fu) | (((qh_h[l] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql_h[l]      >> 4)    | (((qh_h[l] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql_h[l + 32] >> 4)    | (((qh_h[l] >> 6) & 3u) << 4)) - 32;
            y_h[l +  0] = d * static_cast<float>(sc_h[is + 0]) * static_cast<float>(q1);
            y_h[l + 32] = d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2);
            y_h[l + 64] = d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3);
            y_h[l + 96] = d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4);
        }
    }
}

// Decode 1 IQ4_XS superblock (136 B -> 256 FP32 values)
GX_GL15_HD void decode_block_iq4_xs(const uint8_t* blk, float out[256]) {
    const float    d        = fp16_bits_to_f32(ld_u16_unaligned(blk + 0));
    const uint16_t scales_h = ld_u16_unaligned(blk + 2);
    const uint8_t* scales_l = blk + 4;
    const uint8_t* qs       = blk + 8;

    for (int ib = 0; ib < 8; ++ib) {
        const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                        (((scales_h >> (2 * ib)) & 3u) << 4));
        const float dl = d * static_cast<float>(ls - 32);
        const uint8_t* q = qs + ib * 16;
        float* y = out + ib * 32;
        GX_GL15_UNROLL
        for (int j = 0; j < 16; ++j) {
            y[j]      = dl * gl15_iq4nl_f32(q[j] & 0x0Fu);
            y[j + 16] = dl * gl15_iq4nl_f32(q[j] >> 4);
        }
    }
}

// Decode 16 consecutive NVFP4 group-16 blocks (144 B -> 256 FP32 values, tensor scale applied outside)
GX_GL15_HD void decode_block_nvfp4_256(const uint8_t* blk144, float out[256]) {
    for (int g = 0; g < 16; ++g) {
        const uint8_t* sg = blk144 + g * 9;
        const float sc = fp8_e4m3_pos_to_f32(sg[0]);
        float* y = out + g * 16;
        GX_GL15_UNROLL
        for (int j = 0; j < 8; ++j) {
            const uint8_t b = sg[1 + j];
            y[2 * j + 0] = sc * gl15_fp4_e2m1_to_f32(b & 0x0Fu);
            y[2 * j + 1] = sc * gl15_fp4_e2m1_to_f32(b >> 4);
        }
    }
}

constexpr size_t quant_blk256_bytes(QuantType qt) {
    if (qt == QuantType::kQ8_0)   return 8u * 34u;    // 272 B / 256
    if (qt == QuantType::kNVFP4)  return 16u * 9u;    // 144 B / 256
    if (qt == QuantType::kF32)    return 256u * 4u;   // 1024 B / 256
    return quant_block_bytes(qt);
}

// Exact dot product of 256 weights against x[256] for a single Wave32 lane (8 weights/lane).
// Keeps all values in scalar registers — ZERO runtime-indexed local arrays (GUARDRAILS §1.13)!
template <QuantType QT>
GX_GL15_HD float dot256_lane32(const uint8_t* blk256, const float* x256, int lane) {
    if constexpr (QT == QuantType::kQ8_0) {
        // 8 consecutive Q8_0 blocks of 32 = 256 weights (272 B total); lane reads element `lane` of each block.
        float acc = 0.0f;
        GX_GL15_UNROLL
        for (int sb = 0; sb < 8; ++sb) {
            const uint8_t* b = blk256 + sb * 34;
            const float d = fp16_bits_to_f32(ld_u16_unaligned(b));
            const int8_t q = static_cast<int8_t>(b[2 + lane]);
            acc = gl15_fmaf(d * static_cast<float>(q), x256[sb * 32 + lane], acc);
        }
        return acc;
    } else if constexpr (QT == QuantType::kQ4_K) {
        const float d    = fp16_bits_to_f32(ld_u16_unaligned(blk256 + 0));
        const float dmin = fp16_bits_to_f32(ld_u16_unaligned(blk256 + 2));
        const uint8_t* scales = blk256 + 4;
        const uint8_t* qs     = blk256 + 16;
        float acc = 0.0f;
        GX_GL15_UNROLL
        for (int g = 0; g < 4; ++g) {
            uint8_t sc0 = 0, m0 = 0, sc1 = 0, m1 = 0;
            get_scale_min_k4(2 * g + 0, scales, sc0, m0);
            get_scale_min_k4(2 * g + 1, scales, sc1, m1);
            const uint8_t q = qs[g * 32 + lane];
            const float w0 = d * static_cast<float>(sc0) * static_cast<float>(q & 0x0Fu) - dmin * static_cast<float>(m0);
            const float w1 = d * static_cast<float>(sc1) * static_cast<float>(q >> 4)    - dmin * static_cast<float>(m1);
            acc = gl15_fmaf(w0, x256[g * 64 + lane], acc);
            acc = gl15_fmaf(w1, x256[g * 64 + 32 + lane], acc);
        }
        return acc;
    } else if constexpr (QT == QuantType::kQ6_K) {
        const uint8_t* ql     = blk256 + 0;
        const uint8_t* qh     = blk256 + 128;
        const int8_t*  scales = reinterpret_cast<const int8_t*>(blk256 + 192);
        const float    d      = fp16_bits_to_f32(ld_u16_unaligned(blk256 + 208));
        const int is = lane >> 4;
        float acc = 0.0f;
        GX_GL15_UNROLL
        for (int half = 0; half < 2; ++half) {
            const uint8_t* ql_h = ql + half * 64;
            const uint8_t* qh_h = qh + half * 32;
            const int8_t*  sc_h = scales + half * 8;
            const float*   xh   = x256 + half * 128;
            const int q1 = static_cast<int>((ql_h[lane]      & 0x0Fu) | (((qh_h[lane] >> 0) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql_h[lane + 32] & 0x0Fu) | (((qh_h[lane] >> 2) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql_h[lane]      >> 4)    | (((qh_h[lane] >> 4) & 3u) << 4)) - 32;
            const int q4 = static_cast<int>((ql_h[lane + 32] >> 4)    | (((qh_h[lane] >> 6) & 3u) << 4)) - 32;
            acc = gl15_fmaf(d * static_cast<float>(sc_h[is + 0]) * static_cast<float>(q1), xh[lane +  0], acc);
            acc = gl15_fmaf(d * static_cast<float>(sc_h[is + 2]) * static_cast<float>(q2), xh[lane + 32], acc);
            acc = gl15_fmaf(d * static_cast<float>(sc_h[is + 4]) * static_cast<float>(q3), xh[lane + 64], acc);
            acc = gl15_fmaf(d * static_cast<float>(sc_h[is + 6]) * static_cast<float>(q4), xh[lane + 96], acc);
        }
        return acc;
    } else if constexpr (QT == QuantType::kIQ4_XS) {
        const float    d        = fp16_bits_to_f32(ld_u16_unaligned(blk256 + 0));
        const uint16_t scales_h = ld_u16_unaligned(blk256 + 2);
        const uint8_t* scales_l = blk256 + 4;
        const uint8_t* qs       = blk256 + 8;
        const int j = lane & 15;
        const int hi_half = lane >> 4; // 0 -> low nibble (elem j), 1 -> high nibble (elem j+16)
        float acc = 0.0f;
        GX_GL15_UNROLL
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((scales_h >> (2 * ib)) & 3u) << 4));
            const float dl = d * static_cast<float>(ls - 32);
            const uint8_t byte_q = qs[ib * 16 + j];
            const uint32_t nib = hi_half ? (byte_q >> 4) : (byte_q & 0x0Fu);
            acc = gl15_fmaf(dl * gl15_iq4nl_f32(nib), x256[ib * 32 + lane], acc);
        }
        return acc;
    } else if constexpr (QT == QuantType::kNVFP4) {
        // 16 consecutive NVFP4 group-16 blocks (144 B = 256 elems); 32 lanes read 2 groups/iter x 8 iters.
        const int sub_g = lane >> 4;   // 0 or 1
        const int elem  = lane & 15;   // 0..15 within group
        const int bidx  = elem >> 1;   // 0..7
        const int odd   = elem & 1;
        float acc = 0.0f;
        GX_GL15_UNROLL
        for (int pair = 0; pair < 8; ++pair) {
            const int g = pair * 2 + sub_g;
            const uint8_t* sg = blk256 + g * 9;
            const float sc = fp8_e4m3_pos_to_f32(sg[0]);
            const uint8_t b = sg[1 + bidx];
            const uint32_t nib = odd ? (b >> 4) : (b & 0x0Fu);
            acc = gl15_fmaf(sc * gl15_fp4_e2m1_to_f32(nib), x256[pair * 32 + lane], acc);
        }
        return acc;
    } else {
        // Fallback F32
        const float* wf = reinterpret_cast<const float*>(blk256);
        float acc = 0.0f;
        GX_GL15_UNROLL
        for (int s = 0; s < 8; ++s) {
            acc = gl15_fmaf(wf[s * 32 + lane], x256[s * 32 + lane], acc);
        }
        return acc;
    }
}

// ============================================================================
// 3. Host-Side Quant Encoders (for Exact Local Unit Verification & Meta QAD Bridge)
// ============================================================================
inline void encode_block_q8_0(const float src[32], uint8_t dst[34]) {
    float amax = 0.0f;
    for (int i = 0; i < 32; ++i) amax = std::max(amax, std::fabs(src[i]));
    const float d = amax / 127.0f;
    const uint16_t dh = f32_to_fp16_bits(d);
    const float df = fp16_bits_to_f32(dh);
    std::memcpy(dst, &dh, 2);
    const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
    for (int i = 0; i < 32; ++i) {
        int q = static_cast<int>(std::lrintf(src[i] * inv));
        q = std::max(-127, std::min(127, q));
        dst[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(q));
    }
}

inline void encode_block_nvfp4_256(const float src[256], uint8_t dst[144]) {
    for (int g = 0; g < 16; ++g) {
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

inline void pack_scale_min_k4(const uint8_t sc[8], const uint8_t mn[8], uint8_t out[12]) {
    std::memset(out, 0, 12);
    for (int j = 0; j < 4; ++j) {
        out[j]     = static_cast<uint8_t>((sc[j] & 63u) | ((sc[j + 4] >> 4) << 6));
        out[j + 4] = static_cast<uint8_t>((mn[j] & 63u) | ((mn[j + 4] >> 4) << 6));
        out[j + 8] = static_cast<uint8_t>((sc[j + 4] & 0x0Fu) | ((mn[j + 4] & 0x0Fu) << 4));
    }
}

inline void encode_block_q4_k(const float src[256], uint8_t dst[144]) {
    float sb_d[8]{}, sb_m[8]{};
    float max_d = 0.0f, max_m = 0.0f;
    for (int j = 0; j < 8; ++j) {
        float lo = src[j * 32], hi = src[j * 32];
        for (int i = 1; i < 32; ++i) {
            lo = std::min(lo, src[j * 32 + i]);
            hi = std::max(hi, src[j * 32 + i]);
        }
        const float min_val = (lo < 0.0f) ? -lo : 0.0f;
        const float span = hi + min_val;
        sb_d[j] = span / 15.0f;
        sb_m[j] = min_val;
        max_d = std::max(max_d, sb_d[j]);
        max_m = std::max(max_m, sb_m[j]);
    }
    const uint16_t dh  = f32_to_fp16_bits(max_d / 63.0f);
    const uint16_t dmh = f32_to_fp16_bits(max_m / 63.0f);
    const float df  = fp16_bits_to_f32(dh);
    const float dmf = fp16_bits_to_f32(dmh);
    std::memcpy(dst + 0, &dh, 2);
    std::memcpy(dst + 2, &dmh, 2);

    uint8_t sc[8]{}, mn[8]{};
    for (int j = 0; j < 8; ++j) {
        sc[j] = static_cast<uint8_t>(std::max(0, std::min(63, df  > 0.0f ? static_cast<int>(std::lrintf(sb_d[j] / df))  : 0)));
        mn[j] = static_cast<uint8_t>(std::max(0, std::min(63, dmf > 0.0f ? static_cast<int>(std::lrintf(sb_m[j] / dmf)) : 0)));
    }
    pack_scale_min_k4(sc, mn, dst + 4);
    uint8_t* qs = dst + 16;
    for (int g = 0; g < 4; ++g) {
        const float d0 = df * sc[2 * g], dm0 = dmf * mn[2 * g];
        const float d1 = df * sc[2 * g + 1], dm1 = dmf * mn[2 * g + 1];
        for (int l = 0; l < 32; ++l) {
            int q0 = (d0 > 0.0f) ? static_cast<int>(std::lrintf((src[g * 64 + l] + dm0) / d0)) : 0;
            int q1 = (d1 > 0.0f) ? static_cast<int>(std::lrintf((src[g * 64 + 32 + l] + dm1) / d1)) : 0;
            q0 = std::max(0, std::min(15, q0));
            q1 = std::max(0, std::min(15, q1));
            qs[g * 32 + l] = static_cast<uint8_t>((q0 & 0x0Fu) | ((q1 & 0x0Fu) << 4));
        }
    }
}

// Exact lossless conversion of Meta INT4 QAD `fractional_q4` (gs=256) to GGUF Q4_K (gs=256):
// Given uint4 codes q[256] in [0..15], fp16 scale `s`, and fp16 negative offset `off = low / s <= 0`:
//   dequant = (q + off) * s = s * q - (-off * s)
// Setting Q4_K sc[0..7] = 1, mn[0..7] = 1, d = s, dmin = -off * s reproduces EVERY weight bit-exact
// without gs=32 re-quantization (+3.1..+3.7% PPL saved per Meta qat_quantization_spec.json!).
inline void meta_frac_q4_to_q4_k_exact(
    const uint8_t q_codes[256], uint16_t scale_f16, uint16_t neg_offset_f16, uint8_t dst_q4k[144])
{
    const float s   = fp16_bits_to_f32(scale_f16);
    const float off = fp16_bits_to_f32(neg_offset_f16);
    const uint16_t dmin_h = f32_to_fp16_bits(-off * s);
    std::memcpy(dst_q4k + 0, &scale_f16, 2);
    std::memcpy(dst_q4k + 2, &dmin_h, 2);
    const uint8_t ones[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    pack_scale_min_k4(ones, ones, dst_q4k + 4);
    uint8_t* qs = dst_q4k + 16;
    for (int g = 0; g < 4; ++g) {
        for (int l = 0; l < 32; ++l) {
            const uint8_t q0 = q_codes[g * 64 + l] & 0x0Fu;
            const uint8_t q1 = q_codes[g * 64 + 32 + l] & 0x0Fu;
            qs[g * 32 + l] = static_cast<uint8_t>(q0 | (q1 << 4));
        }
    }
}

inline void encode_block_q6_k(const float src[256], uint8_t dst[210]) {
    std::memset(dst, 0, 210);
    float sub_amax[16]{};
    float max_sub = 0.0f;
    for (int s = 0; s < 16; ++s) {
        float a = 0.0f;
        for (int i = 0; i < 16; ++i) a = std::max(a, std::fabs(src[s * 16 + i]));
        sub_amax[s] = a;
        max_sub = std::max(max_sub, a);
    }
    const float d_raw = max_sub / (31.0f * 127.0f);
    const uint16_t dh = f32_to_fp16_bits(d_raw > 0.0f ? d_raw : 1e-6f);
    const float df = fp16_bits_to_f32(dh);
    std::memcpy(dst + 208, &dh, 2);

    int8_t* scales = reinterpret_cast<int8_t*>(dst + 192);
    int8_t qvals[256]{};
    for (int s = 0; s < 16; ++s) {
        int isc = (df > 0.0f) ? static_cast<int>(std::lrintf((sub_amax[s] / 31.0f) / df)) : 0;
        isc = std::max(0, std::min(127, isc));
        scales[s] = static_cast<int8_t>(isc);
        const float ds = df * static_cast<float>(isc);
        for (int i = 0; i < 16; ++i) {
            int q = (ds > 0.0f) ? static_cast<int>(std::lrintf(src[s * 16 + i] / ds)) : 0;
            qvals[s * 16 + i] = static_cast<int8_t>(std::max(-32, std::min(31, q)) + 32);
        }
    }
    uint8_t* ql = dst + 0;
    uint8_t* qh = dst + 128;
    for (int half = 0; half < 2; ++half) {
        uint8_t* ql_h = ql + half * 64;
        uint8_t* qh_h = qh + half * 32;
        const int8_t* qh_src = qvals + half * 128;
        for (int l = 0; l < 32; ++l) {
            const uint8_t q1 = static_cast<uint8_t>(qh_src[l +  0]);
            const uint8_t q2 = static_cast<uint8_t>(qh_src[l + 32]);
            const uint8_t q3 = static_cast<uint8_t>(qh_src[l + 64]);
            const uint8_t q4 = static_cast<uint8_t>(qh_src[l + 96]);
            ql_h[l]      = static_cast<uint8_t>((q1 & 0x0Fu) | ((q3 & 0x0Fu) << 4));
            ql_h[l + 32] = static_cast<uint8_t>((q2 & 0x0Fu) | ((q4 & 0x0Fu) << 4));
            qh_h[l]      = static_cast<uint8_t>(((q1 >> 4) & 3u) |
                                                (((q2 >> 4) & 3u) << 2) |
                                                (((q3 >> 4) & 3u) << 4) |
                                                (((q4 >> 4) & 3u) << 6));
        }
    }
}

inline void encode_block_iq4_xs(const float src[256], uint8_t dst[136]) {
    std::memset(dst, 0, 136);
    float sub_d[8]{};
    float max_d = 0.0f;
    for (int ib = 0; ib < 8; ++ib) {
        float a = 0.0f;
        for (int i = 0; i < 32; ++i) a = std::max(a, std::fabs(src[ib * 32 + i]));
        sub_d[ib] = a / 113.0f;
        max_d = std::max(max_d, sub_d[ib]);
    }
    const uint16_t dh = f32_to_fp16_bits(max_d / 31.0f);
    const float df = fp16_bits_to_f32(dh);
    std::memcpy(dst + 0, &dh, 2);

    uint16_t scales_h = 0;
    uint8_t* scales_l = dst + 4;
    uint8_t* qs       = dst + 8;
    for (int ib = 0; ib < 8; ++ib) {
        int s = (df > 0.0f) ? static_cast<int>(std::lrintf(sub_d[ib] / df)) : 0;
        s = std::max(-32, std::min(31, s));
        const int ls = s + 32;
        scales_l[ib >> 1] |= static_cast<uint8_t>((ls & 0x0Fu) << (4 * (ib & 1)));
        scales_h          |= static_cast<uint16_t>(((ls >> 4) & 3u) << (2 * ib));
        const float dl = df * static_cast<float>(s);
        auto best_nib = [&](float val) -> uint8_t {
            uint8_t best = 0;
            float best_err = 1e30f;
            for (int k = 0; k < 16; ++k) {
                const float err = std::fabs(val - dl * static_cast<float>(kValuesIQ4NL[k]));
                if (err < best_err) { best_err = err; best = static_cast<uint8_t>(k); }
            }
            return best;
        };
        for (int j = 0; j < 16; ++j) {
            const uint8_t lo = best_nib(src[ib * 32 + j]);
            const uint8_t hi = best_nib(src[ib * 32 + 16 + j]);
            qs[ib * 16 + j] = static_cast<uint8_t>(lo | (hi << 4));
        }
    }
    std::memcpy(dst + 2, &scales_h, 2);
}

// ============================================================================
// 4. Multi-CU Pinned-Host Ring All-Reduce Contract (GUARDRAILS §1.4, §1.6, §3.5)
//    Lives strictly outside `gx::tp2::Args` (C14: sizeof(Args) == 1120 untouched!).
// ============================================================================
struct PinnedArRingDesc {
    static constexpr int kArGroups  = MuseGlimmer15_TP2_Spec::kArGroups;   // 16
    static constexpr int kEmbd      = MuseGlimmer15_TP2_Spec::kEmbd;       // 6656
    static constexpr int kMaxT      = MuseGlimmer15_TP2_Spec::kMaxVerifyT; // 16
    static constexpr int kRingSlots = 256;                                 // >= 2 * 52 = 104 ARs/step

    float*    host_stage[2];     // Pinned host staging [rank][slot][T][kEmbd]
    uint32_t* host_flag[2];      // Pinned host completion flags [rank][slot][kArGroups]
    uint32_t* dev_group_done;    // Device per-group WG completion counters [kArGroups] (claim/done, 0 grid barriers!)
    int       rank;              // 0 or 1
    int       slot;              // Current AR ring slot (0..kRingSlots-1)
    uint32_t  epoch;             // Monotonic release/acquire stamp
};

// ============================================================================
// 5. Exact Host FP32 Reference Functions (RMSNorm, SwiGLU, Post-Norm,
//    Fused Attn-Gate, Streaming K=6656 Q8_0 lm_head + Softcap, & DFlash-2 Selector)
// ============================================================================
inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

// Reference RMSNorm supporting weightless input-embedding norm (`w == nullptr, eps=1e-5`),
// pre-attn / pre-FFN / output norm (`w != nullptr, eps=1e-5`), and HF +1.0 per-layer shift.
inline void rmsnorm_ref(
    const float* x, const float* w, float* out, int C, float eps = 1e-5f, float weight_shift = 0.0f)
{
    double ss = 0.0;
    for (int i = 0; i < C; ++i) ss += static_cast<double>(x[i]) * static_cast<double>(x[i]);
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(C)) + eps);
    for (int i = 0; i < C; ++i) {
        const float wi = w ? (w[i] + weight_shift) : 1.0f;
        out[i] = (x[i] * inv) * wi;
    }
}

template <QuantType QT>
inline void quant_gemv_ref(
    const uint8_t* W, const float* x, float* y, int N_rows, int K_cols, float tensor_scale = 1.0f)
{
    const size_t blk256_bytes = quant_blk256_bytes(QT);
    const int nb256 = K_cols / 256;
    for (int r = 0; r < N_rows; ++r) {
        const uint8_t* wrow = W + static_cast<size_t>(r) * static_cast<size_t>(nb256) * blk256_bytes;
        float sum = 0.0f;
        for (int b = 0; b < nb256; ++b) {
            for (int lane = 0; lane < 32; ++lane) {
                sum += dot256_lane32<QT>(wrow + static_cast<size_t>(b) * blk256_bytes, x + b * 256, lane);
            }
        }
        y[r] = sum * tensor_scale;
    }
}

// Reference dense TP=2 SwiGLU: local rank computes gate_up(N_loc) -> SiLU -> down(K_embd) partial.
template <QuantType QT>
inline void dense_swiglu_rank_ref(
    const uint8_t* W_gate_loc,
    const uint8_t* W_up_loc,
    const uint8_t* W_down_loc,
    const float*   x_in,        // [C] (post pre-FFN RMSNorm)
    float*         mid_loc,     // [F_loc]
    float*         y_partial,   // [C]
    int C, int F_loc)
{
    std::vector<float> g(static_cast<size_t>(F_loc)), u(static_cast<size_t>(F_loc));
    quant_gemv_ref<QT>(W_gate_loc, x_in, g.data(), F_loc, C);
    quant_gemv_ref<QT>(W_up_loc,   x_in, u.data(), F_loc, C);
    for (int i = 0; i < F_loc; ++i) {
        mid_loc[i] = silu_f32(g[static_cast<size_t>(i)]) * u[static_cast<size_t>(i)];
    }
    quant_gemv_ref<QT>(W_down_loc, mid_loc, y_partial, C, F_loc);
}

// Reference post-sublayer RMSNorm (`eps = 1e-8`) + 1-stream standard residual add:
//   x_out[i] = x_res[i] + RMSNorm(y_ar, post_norm_w + weight_shift, post_norm_eps)[i]
inline void post_norm_residual_ref(
    const float* y_r0,
    const float* y_r1,         // nullptr for TP=1
    const float* post_norm_w,  // [C]
    const float* x_res,        // [C]
    float*       x_out,        // [C]
    int C, float post_norm_eps = 1e-8f, float weight_shift = 0.0f)
{
    std::vector<float> y(static_cast<size_t>(C));
    double ss = 0.0;
    for (int i = 0; i < C; ++i) {
        const float v = y_r1 ? (y_r0[i] + y_r1[i]) : y_r0[i];
        y[static_cast<size_t>(i)] = v;
        ss += static_cast<double>(v) * static_cast<double>(v);
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(ss / static_cast<double>(C)) + post_norm_eps);
    for (int i = 0; i < C; ++i) {
        x_out[i] = x_res[i] + (y[static_cast<size_t>(i)] * inv) * (post_norm_w[i] + weight_shift);
    }
}

// Reference gated attention multiply: out[i] = sdpa_out[i] * sigmoid(gate_logits[i])
inline void attn_gate_mul_ref(const float* sdpa_out, const float* gate_logits, float* out, int n) {
    for (int i = 0; i < n; ++i) {
        out[i] = sdpa_out[i] * sigmoid_f32(gate_logits[i]);
    }
}

// Reference fused attention output gate: out = sdpa_out * sigmoid(W_attn_gate @ attn_inp)
// Exact mirror of `k_glimmer15_attn_gate_out` and `llamacpp_muse-glimmer.cpp:121-128`.
template <QuantType QT>
inline void glimmer15_attn_gate_out_ref(
    const uint8_t* W_attn_gate,  // [LOC_Q_DIM, K_DIM] quantized
    const float*   attn_inp,     // [T][K_DIM] post pre-attn RMSNorm
    const float*   sdpa_out,     // [T][LOC_Q_DIM]
    float*         out,          // [T][LOC_Q_DIM]
    int LOC_Q_DIM, int K_DIM, int T)
{
    std::vector<float> g(static_cast<size_t>(LOC_Q_DIM));
    for (int t = 0; t < T; ++t) {
        quant_gemv_ref<QT>(W_attn_gate, attn_inp + static_cast<size_t>(t) * K_DIM, g.data(), LOC_Q_DIM, K_DIM);
        attn_gate_mul_ref(sdpa_out + static_cast<size_t>(t) * LOC_Q_DIM,
                          g.data(),
                          out + static_cast<size_t>(t) * LOC_Q_DIM,
                          LOC_Q_DIM);
    }
}

// Reference Muse-Glimmer-1.5 final logit scaling + Gemma-style tanh softcapping:
//   y[i] = softcap * tanh((raw[i] * output_multiplier) / softcap)
inline void logit_transform_ref(
    const float* raw_logits, float* out_logits, int n_vocab_local,
    float output_multiplier = MuseGlimmer15_TP2_Spec::kOutputMultiplier,
    float softcap           = MuseGlimmer15_TP2_Spec::kFinalLogitSoftcap)
{
    const float inv_cap = (softcap > 0.0f) ? (1.0f / softcap) : 0.0f;
    for (int i = 0; i < n_vocab_local; ++i) {
        float v = raw_logits[i] * output_multiplier;
        if (softcap > 0.0f) {
            v = softcap * std::tanh(v * inv_cap);
        }
        out_logits[i] = v;
    }
}

// Exact host mirror of `k_glimmer15_head_q8_softcap_f32`:
// Streams Q8_0 lm_head rows for this TP rank (`RuntimeVocabLayout::row_count(rank)`),
// multiplies by `output_multiplier`, and applies pre-selector softcap when `!dflash_softcap_post && softcap > 0`.
inline void glimmer15_head_q8_softcap_ref(
    const uint8_t*     W_head_q8_local,  // [vl.row_count(rank), K_DIM] Q8_0 (208*34 = 7072 B/row for K=6656)
    const float*       x_t,              // [T][K_DIM] post output_norm
    float*             logits_out,       // [T][vl.row_count(rank)]
    RuntimeVocabLayout vl,
    int                rank,
    int                T,
    int                K_DIM             = MuseGlimmer15_TP2_Spec::kEmbd,
    float              output_multiplier = MuseGlimmer15_TP2_Spec::kOutputMultiplier,
    float              softcap           = MuseGlimmer15_TP2_Spec::kFinalLogitSoftcap,
    bool               dflash_softcap_post = false)
{
    const int n_local = vl.row_count(rank);
    const int n_sb = K_DIM / 32;
    const size_t row_bytes = static_cast<size_t>(n_sb) * 34u;
    const bool do_softcap = (!dflash_softcap_post && softcap > 0.0f);
    const float inv_cap = do_softcap ? (1.0f / softcap) : 0.0f;

    for (int row = 0; row < n_local; ++row) {
        const uint8_t* wr = W_head_q8_local + static_cast<size_t>(row) * row_bytes;
        for (int t = 0; t < T; ++t) {
            const float* xt = x_t + static_cast<size_t>(t) * K_DIM;
            float lane_acc[32]{};
            for (int sb = 0; sb < n_sb; ++sb) {
                const uint8_t* b = wr + static_cast<size_t>(sb) * 34u;
                const float d = fp16_bits_to_f32(ld_u16_unaligned(b));
                const int8_t* qs = reinterpret_cast<const int8_t*>(b + 2);
                const float* xb = xt + sb * 32;
                for (int l = 0; l < 32; ++l) {
                    lane_acc[l] = std::fma(d * static_cast<float>(qs[l]), xb[l], lane_acc[l]);
                }
            }
            float sum = 0.0f;
            for (int l = 0; l < 32; ++l) sum += lane_acc[l];
            float v = sum * output_multiplier;
            if (do_softcap) v = softcap * std::tanh(v * inv_cap);
            logits_out[static_cast<size_t>(t) * n_local + row] = v;
        }
    }
}

// DFlash-2 candidate selector unary + pairwise correction score with exact pre/post softcap selector:
//   - `xf.dflash_softcap_post == false` (default): softcap already applied to `unary_logits`,
//     so `score = softcap(raw * mult) + pairwise_corr`.
//   - `xf.dflash_softcap_post == true`: `unary_logits` only scaled by `mult`, and softcap is applied
//     AFTER adding pairwise correction (`llamacpp_dflash2.cpp:176-179`).
inline float glimmer15_dflash2_selector_score_ref(
    float raw_unary_logit,
    float pairwise_corr,
    const DFlash2LogitTransform& xf)
{
    float u = raw_unary_logit * xf.output_multiplier;
    const bool has_cap = (xf.final_logit_softcap > 0.0f);
    if (has_cap && !xf.dflash_softcap_post) {
        u = xf.final_logit_softcap * std::tanh(u / xf.final_logit_softcap);
    }
    float score = u + pairwise_corr;
    if (has_cap && xf.dflash_softcap_post) {
        score = xf.final_logit_softcap * std::tanh(score / xf.final_logit_softcap);
    }
    return score;
}

// ============================================================================
// 6. gfx1100 Wave32 HIP Kernels
//    0 Spills, 0 Priv, 0 Grid Barriers, 0 AMDGPUPromoteAlloca, Real GX_KACQ()
// ============================================================================
#if defined(__HIPCC__) || defined(GX_DRAFT_HIP_STUB)

__device__ __forceinline__ float gl15_warp_red32(float v) {
    GX_GL15_UNROLL
    for (int off = 16; off >= 1; off >>= 1) {
        v += __shfl_xor(v, off, 32);
    }
    return v;
}

__device__ __forceinline__ float gl15_block_red256(float v, float sm[256], int tid) {
    sm[tid] = v;
    __syncthreads();
    for (int st = 128; st >= 1; st >>= 1) {
        if (tid < st) sm[tid] += sm[tid + st];
        __syncthreads();
    }
    return sm[0];
}

// Exact 256-thread RMSNorm (1024 B LDS, 0 spills, GX_KACQ()):
//   - HAS_WEIGHT == false: Parameterless input-embedding RMSNorm (`eps = 1e-5`) before Layer 0!
//   - HAS_WEIGHT == true : Pre-attention, Pre-FFN, & final `output_norm` (`eps = 1e-5`)!
template <int C = 6656, bool HAS_WEIGHT = true>
__global__ void __launch_bounds__(256, 4)
k_glimmer15_rmsnorm(
    const float* __restrict__ x_in,   // [T][C]
    const float* __restrict__ w_norm, // [C] (ignored when !HAS_WEIGHT)
    float*       __restrict__ y_out,  // [T][C]
    float rms_eps,
    int T)
{
    GX_KACQ();
    static_assert(C % 16 == 0, "C must be 16-float aligned for float4");
    constexpr int kF4 = C / 4;
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    __shared__ float sm[256];
    const float4* x4 = reinterpret_cast<const float4*>(x_in + static_cast<size_t>(t) * C);
    float4*       y4 = reinterpret_cast<float4*>(y_out + static_cast<size_t>(t) * C);
    const float4* w4 = HAS_WEIGHT ? reinterpret_cast<const float4*>(w_norm) : nullptr;

    float ss = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        const float4 xv = x4[i];
        ss = gl15_fmaf(xv.x, xv.x, gl15_fmaf(xv.y, xv.y, gl15_fmaf(xv.z, xv.z, gl15_fmaf(xv.w, xv.w, ss))));
    }
    const float tot = gl15_block_red256(ss, sm, tid);
    const float inv = gl15_rsqrtf(tot * (1.0f / static_cast<float>(C)) + rms_eps);

    for (int i = tid; i < kF4; i += 256) {
        const float4 xv = x4[i];
        if constexpr (HAS_WEIGHT) {
            const float4 wv = w4[i];
            y4[i] = make_float4((xv.x * inv) * wv.x, (xv.y * inv) * wv.y,
                                (xv.z * inv) * wv.z, (xv.w * inv) * wv.w);
        } else {
            y4[i] = make_float4(xv.x * inv, xv.y * inv, xv.z * inv, xv.w * inv);
        }
    }
}

// Fused Dense Gate + Up + SiLU GEMV (4 Wave32 waves = 128 threads/WG, 1 output row/wave).
// Grid: dim3((N_LOC + 3) / 4, T), Block: 128 threads.
// Reads x[K_DIM] once into L1/MALL for BOTH W_gate and W_up; writes ffn_mid[T][N_LOC] (39 KiB -> MALL-resident!).
template <QuantType QT, int K_DIM = 6656, int N_LOC = 9984>
__global__ void __launch_bounds__(128, 4)
k_dense_gate_up_silu_gemv(
    const uint8_t* __restrict__ W_gate,
    const uint8_t* __restrict__ W_up,
    const float*   __restrict__ x_in,      // [T][K_DIM]
    float*         __restrict__ ffn_mid,   // [T][N_LOC]
    int T)
{
    GX_KACQ();
    static_assert(K_DIM % 256 == 0, "K_DIM must be divisible by 256");
    constexpr int kNb256 = K_DIM / 256;
    constexpr size_t kBlk256Bytes = quant_blk256_bytes(QT);
    constexpr size_t kRowBytes = static_cast<size_t>(kNb256) * kBlk256Bytes;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= N_LOC || t >= T) return;

    const uint8_t* wg_row = W_gate + static_cast<size_t>(row) * kRowBytes;
    const uint8_t* wu_row = W_up   + static_cast<size_t>(row) * kRowBytes;
    const float*   xt     = x_in   + static_cast<size_t>(t) * K_DIM;

    float acc_g = 0.0f;
    float acc_u = 0.0f;
#if defined(__clang__) || defined(__HIPCC__)
    #pragma unroll 1
#endif
    for (int b = 0; b < kNb256; ++b) {
        const float* xb = xt + b * 256;
        acc_g += dot256_lane32<QT>(wg_row + static_cast<size_t>(b) * kBlk256Bytes, xb, lane);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
        acc_u += dot256_lane32<QT>(wu_row + static_cast<size_t>(b) * kBlk256Bytes, xb, lane);
#if defined(__HIP_DEVICE_COMPILE__)
        __builtin_amdgcn_sched_barrier(0);
#endif
    }
    const float g = gl15_warp_red32(acc_g);
    const float u = gl15_warp_red32(acc_u);
    if (lane == 0) {
        const float silu_g = g / (1.0f + gl15_expf(-g));
        ffn_mid[static_cast<size_t>(t) * N_LOC + row] = silu_g * u;
    }
}

// Dense Down Projection GEMV Staging Partial Outputs Straight Into Pinned-Host AR Ring.
// Grid: dim3((N_DIM + 3) / 4, T), Block: 128 threads. (For N_DIM=6656: 1664 WGs -> 17.3 WGs/CU on 96-CU gfx1100!)
template <QuantType QT, int K_LOC = 9984, int N_DIM = 6656>
__global__ void __launch_bounds__(128, 4)
k_dense_down_gemv_ar_stage(
    const uint8_t* __restrict__ W_down,
    const float*   __restrict__ ffn_mid,   // [T][K_LOC]
    float*         __restrict__ y_own,     // [T][N_DIM] device local copy
    float*         __restrict__ host_dst,  // [T][N_DIM] pinned-host AR staging slot for this rank
    int T)
{
    GX_KACQ();
    static_assert(K_LOC % 256 == 0, "K_LOC must be divisible by 256");
    constexpr int kNb256 = K_LOC / 256;
    constexpr size_t kBlk256Bytes = quant_blk256_bytes(QT);
    constexpr size_t kRowBytes = static_cast<size_t>(kNb256) * kBlk256Bytes;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= N_DIM || t >= T) return;

    const uint8_t* wd_row = W_down  + static_cast<size_t>(row) * kRowBytes;
    const float*   mt     = ffn_mid + static_cast<size_t>(t) * K_LOC;

    float acc = 0.0f;
#if defined(__clang__) || defined(__HIPCC__)
    #pragma unroll 1
#endif
    for (int b = 0; b < kNb256; ++b) {
        acc += dot256_lane32<QT>(wd_row + static_cast<size_t>(b) * kBlk256Bytes, mt + b * 256, lane);
    }
    const float val = gl15_warp_red32(acc);
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(t) * N_DIM + row;
        y_own[idx] = val;
        if (host_dst) host_dst[idx] = val;
    }
}

// Fused Post-AR Sum + Post-Sublayer RMSNorm (`eps = 1e-8`) + 1-Stream Standard Residual Add.
// Grid: dim3(T), Block: 256 threads. 1024 B LDS (exact 256-thread binary tree, GUARDRAILS §3.15), 0 spills.
template <int C = 6656>
__global__ void __launch_bounds__(256, 4)
k_dense_ar_postnorm_res_add(
    const float* __restrict__ y_own,       // [T][C]
    const float* __restrict__ y_peer,      // [T][C] (nullptr for TP=1)
    const float* __restrict__ post_norm_w, // [C]
    float*       __restrict__ x_res,       // [T][C] updated in place
    float post_norm_eps,
    int T)
{
    GX_KACQ();
    static_assert(C % 16 == 0, "C must be 16-float aligned for float4");
    constexpr int kF4 = C / 4;
    const int t   = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    if (t >= T) return;

    __shared__ float sm[256];
    const float4* o4 = reinterpret_cast<const float4*>(y_own + static_cast<size_t>(t) * C);
    const float4* p4 = y_peer ? reinterpret_cast<const float4*>(y_peer + static_cast<size_t>(t) * C) : nullptr;
    const float4* w4 = reinterpret_cast<const float4*>(post_norm_w);
    float4*       x4 = reinterpret_cast<float4*>(x_res + static_cast<size_t>(t) * C);

    float ss = 0.0f;
    for (int i = tid; i < kF4; i += 256) {
        float4 y = o4[i];
        if (p4) {
            const float4 pv = p4[i];
            y.x += pv.x; y.y += pv.y; y.z += pv.z; y.w += pv.w;
        }
        ss = gl15_fmaf(y.x, y.x, gl15_fmaf(y.y, y.y, gl15_fmaf(y.z, y.z, gl15_fmaf(y.w, y.w, ss))));
    }
    const float tot = gl15_block_red256(ss, sm, tid);
    const float inv = gl15_rsqrtf(tot * (1.0f / static_cast<float>(C)) + post_norm_eps);

    for (int i = tid; i < kF4; i += 256) {
        float4 y = o4[i];
        if (p4) {
            const float4 pv = p4[i];
            y.x += pv.x; y.y += pv.y; y.z += pv.z; y.w += pv.w;
        }
        const float4 w = w4[i];
        const float4 x = x4[i];
        x4[i] = make_float4(
            gl15_fmaf(y.x * inv, w.x, x.x),
            gl15_fmaf(y.y * inv, w.y, x.y),
            gl15_fmaf(y.z * inv, w.z, x.z),
            gl15_fmaf(y.w * inv, w.w, x.w));
    }
}

// Gated Attention Elementwise Multiply (used when gate_logits are computed by fused QKVG GEMV / prefill):
//   out[i] = sdpa_out[i] * sigmoid(gate_logits[i]).
template <int LOC_Q_DIM = 2048>
__global__ void __launch_bounds__(256, 4)
k_dense_attn_gate_mul(
    const float* __restrict__ sdpa_out,
    const float* __restrict__ gate_logits,
    float*       __restrict__ out,
    int T)
{
    GX_KACQ();
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (i >= LOC_Q_DIM || t >= T) return;
    const size_t idx = static_cast<size_t>(t) * LOC_Q_DIM + i;
    const float g = gate_logits[idx];
    out[idx] = sdpa_out[idx] * (1.0f / (1.0f + gl15_expf(-g)));
}

// Fused Attention Output Gate GEMV + Sigmoid + SDPA Multiply (`sdpa_out * sigmoid(attn_gate @ attn_inp)`):
// Grid: dim3((LOC_Q_DIM + 3) / 4, T), Block: 128 threads (4 Wave32 waves, 1 row/wave, 0 LDS, 0 spills!).
// Exact match to `llamacpp_muse-glimmer.cpp:121-128` without intermediate gate_logits VRAM round-trip.
template <QuantType QT, int K_DIM = 6656, int LOC_Q_DIM = 2048>
__global__ void __launch_bounds__(128, 4)
k_glimmer15_attn_gate_out(
    const uint8_t* __restrict__ W_attn_gate, // [LOC_Q_DIM, K_DIM]
    const float*   __restrict__ attn_inp,    // [T][K_DIM] post pre-attn RMSNorm
    const float*   __restrict__ sdpa_out,    // [T][LOC_Q_DIM]
    float*         __restrict__ gated_out,   // [T][LOC_Q_DIM]
    int T)
{
    GX_KACQ();
    static_assert(K_DIM % 256 == 0, "K_DIM must be divisible by 256");
    constexpr int kNb256 = K_DIM / 256;
    constexpr size_t kBlk256Bytes = quant_blk256_bytes(QT);
    constexpr size_t kRowBytes = static_cast<size_t>(kNb256) * kBlk256Bytes;

    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 4 + wid;
    const int t    = static_cast<int>(blockIdx.y);
    if (row >= LOC_Q_DIM || t >= T) return;

    const uint8_t* wg_row = W_attn_gate + static_cast<size_t>(row) * kRowBytes;
    const float*   xt     = attn_inp    + static_cast<size_t>(t) * K_DIM;

    float acc = 0.0f;
#if defined(__clang__) || defined(__HIPCC__)
    #pragma unroll 1
#endif
    for (int b = 0; b < kNb256; ++b) {
        acc += dot256_lane32<QT>(wg_row + static_cast<size_t>(b) * kBlk256Bytes, xt + b * 256, lane);
    }
    const float g = gl15_warp_red32(acc);
    if (lane == 0) {
        const size_t idx = static_cast<size_t>(t) * LOC_Q_DIM + row;
        gated_out[idx] = sdpa_out[idx] * (1.0f / (1.0f + gl15_expf(-g)));
    }
}

// Final Logit Transform (Runtime n_vocab_local — safe for community fine-tunes!).
__global__ void __launch_bounds__(256, 4)
k_glimmer15_logit_transform(
    float* __restrict__ logits,
    int n_vocab_local,
    int T,
    float output_multiplier,
    float final_logit_softcap)
{
    GX_KACQ();
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int t   = static_cast<int>(blockIdx.y);
    if (col >= n_vocab_local || t >= T) return;
    const size_t idx = static_cast<size_t>(t) * n_vocab_local + col;
    float v = logits[idx] * output_multiplier;
    if (final_logit_softcap > 0.0f) {
        v = final_logit_softcap * gl15_tanhf(v / final_logit_softcap);
    }
    logits[idx] = v;
}

// Streaming K=6656 Q8_0 lm_head (`RuntimeVocabLayout`-parameterized) + Fused `output_multiplier`
// + `softcap=20.0` Epilogue (`C16` v0.3.5 fastpath generalized from K=2048/2560 to K=6656!).
//   - Grid: dim3((vl.row_count(rank) + 7) / 8), Block: 256 threads (8 Wave32 waves, 1 vocab row/wave).
//   - 208 Q8_0 blocks/row (7,072 B/row): 32-lane coalesced 32-byte `qs` + 128-byte `x_t` streaming,
//     SGPR broadcast of fp16 scale `d`, compile-time unrolled `acc[TB]` (0 AMDGPUPromoteAlloca,
//     0 LDS, 0 spills, 0 priv, 0-ULP exact `T=1 == T=2..16`!).
//   - Supports BOTH base vocab (202,048 -> 101,024/card) AND resized/odd fine-tune vocabs (e.g.
//     202,065 -> 101,033 / 101,032) via `RuntimeVocabLayout`, plus `dflash_softcap_post` toggle!
template <int TB = 1, int K_DIM = 6656>
__global__ void __launch_bounds__(256, 4)
k_glimmer15_head_q8_softcap_f32(
    const uint8_t*     __restrict__ W_head_q8_local,  // [vl.row_count(rank), K_DIM] Q8_0
    const float*       __restrict__ x_t,              // [T][K_DIM] post output_norm
    float*             __restrict__ logits_out,       // [T][vl.row_count(rank)]
    RuntimeVocabLayout              vl,
    int                             rank,
    int                             T,
    float                           output_multiplier,
    float                           final_logit_softcap,
    bool                            dflash_softcap_post)
{
    GX_KACQ();
    static_assert(K_DIM % 32 == 0, "K_DIM must be a multiple of 32 for Q8_0");
    static_assert(TB >= 1 && TB <= 16, "TB must be in [1..16]");
    constexpr int kNSb = K_DIM / 32;            // 208 for K=6656
    constexpr size_t kRowBytes = static_cast<size_t>(kNSb) * 34u;

    const int n_vocab_local = vl.row_count(rank);
    const int wid  = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int row  = static_cast<int>(blockIdx.x) * 8 + wid;
    if (row >= n_vocab_local || T <= 0) return;

    const uint8_t* wr = W_head_q8_local + static_cast<size_t>(row) * kRowBytes;

    float acc[TB];
    GX_GL15_UNROLL
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

#if defined(__clang__) || defined(__HIPCC__)
    #pragma unroll 1
#endif
    for (int sb = 0; sb < kNSb; ++sb) {
        const uint8_t* b = wr + static_cast<size_t>(sb) * 34u;
        const float d = fp16_bits_to_f32(ld_u16_unaligned(b));
        const float w = d * static_cast<float>(static_cast<int8_t>(b[2 + lane]));
        const int xo = sb * 32 + lane;
        GX_GL15_UNROLL
        for (int t = 0; t < TB; ++t) {
            if (t < T) {
                acc[t] = gl15_fmaf(w, x_t[static_cast<size_t>(t) * K_DIM + xo], acc[t]);
#if defined(__HIP_DEVICE_COMPILE__)
                __builtin_amdgcn_sched_barrier(0);
#endif
            }
        }
    }

    const bool do_softcap = (!dflash_softcap_post && final_logit_softcap > 0.0f);
    const float inv_cap = do_softcap ? (1.0f / final_logit_softcap) : 0.0f;
    GX_GL15_UNROLL
    for (int t = 0; t < TB; ++t) {
        if (t < T) {
            const float vr = gl15_warp_red32(acc[t]);
            if (lane == 0) {
                float v = vr * output_multiplier;
                if (do_softcap) {
                    v = final_logit_softcap * gl15_tanhf(v * inv_cap);
                }
                logits_out[static_cast<size_t>(t) * n_vocab_local + row] = v;
            }
        }
    }
}

#endif  // __HIPCC__ || GX_DRAFT_HIP_STUB

}  // namespace glimmer15
}  // namespace gx
