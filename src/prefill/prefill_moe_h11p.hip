// src/prefill/prefill_moe_h11p.hip — Roadmap v4 Wave 6D.4 (§48.4e):
// Compile-Time Quant-Specialized 128x128x64 FP16-Codebook WMMA Prefill MoE (`h11p`)
//
// Distilled from Carnelian v0.2.29 `native_h11p_kernel` (`reference/papers/carnelian-card.md §1.1`)
// and adapted natively to `gfx11-engine` (`Spec::*`-parameterized for QFN 2560x640 & Qwen4-35B 2048x512,
// TP=2 + True DP Prefill via optional `ex_ptrs` indirection):
//   - 256 threads (8 wave32s, 4x2 warp grid), 128x128x64 tile (4x higher WMMA/dequant ratio vs v4).
//   - Compile-time `template <int K_E, int K_FF, int WT>` eliminates runtime quant-type switches.
//   - Pre-staged FP16 LDS codebooks (`sgrid` + 128 B nibble `ssign`) + `v_perm_b32` / IEEE-754 `0x6400`
//     packed `half2` unpack (0 `v_cvt`, 0 global LUT reads, 0 `tmp[32]` stack arrays).
//   - All 256 threads participate in weight dequant (1 sub-block of 32 weights/thread) & X/H loads.
//   - `STRATA_NH_COLSKIP` skips empty 16-token WMMA columns via compile-time constant indexing
//     (zero `AMDGPUPromoteAlloca` per GUARDRAILS.md §1.13).
//   - Exact `kPfRoutedScale = 2^17` + `[-1600, 1600]` clamp matching `k_pfc_moe_combine_i32`.
//
// Precision: FP16 weights x FP16 activations -> FP32 WMMA (`v_wmma_f32_16x16x16_f16_w32`), zero
// activation quantization error.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>

#include "common/iq_decode.hpp"
#include "common/iq_tables.hpp"
#include "common/model_spec.hpp"
#include "common/quant_all.hpp"

namespace gx_h11p {

using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32  = float    __attribute__((ext_vector_type(8)));
using v2f16  = _Float16 __attribute__((ext_vector_type(2)));

static constexpr int   kT_Q2_SOA    = -1;
static constexpr float kRoutedScale = 131072.0f;

// Minimal POD argument view shared by both standalone `tests/probe_moe_h11p.hip` and
// `src/prefill/tp2_prefill.hip` (supports both TP=2 `ex_loc` resolution and DP `ex_ptrs`).
struct H11pArgs {
    // Optional explicit per-local-expert base pointer table (used by DP streaming & probes).
    // When non-null, expert `j` reads from `ex_ptrs[j]`; otherwise uses `ex_vram`/`ex_ovf`/`ex_host`/`ex_loc`.
    const uint8_t* const* ex_ptrs = nullptr;
    const void* ex_vram = nullptr;
    const void* ex_ovf  = nullptr;
    const void* ex_host = nullptr;
    const int*  ex_loc  = nullptr;
    int64_t ex_gb = 0, ex_ub = 0, ex_db = 0;
    int64_t ex_rbg = 0, ex_rbu = 0, ex_rbd = 0;
    // Q2SoA custom layout strides (used only when WT == kT_Q2_SOA):
    int64_t q2_ex_bytes  = 0;  // 3 * q2_mat_bytes
    int64_t q2_mat_bytes = 0;  // K_FF*(K_E/4) + K_FF*(K_E/64)*2
    // Bucket arrays:
    const int*   ecnt = nullptr;
    const int*   eoff = nullptr;
    const int*   etok = nullptr;
    const float* ew   = nullptr;
};

__device__ __forceinline__ uint16_t ld_u16(const uint8_t* p) {
    uint16_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ uint32_t ld_u32(const uint8_t* p) {
    uint32_t v;
    __builtin_memcpy(&v, p, sizeof(v));
    return v;
}

__device__ __forceinline__ float h16_to_f32(uint16_t h) {
    __half hh;
    __builtin_memcpy(&hh, &h, 2);
    return __half2float(hh);
}

__device__ __forceinline__ v2f16 u32_to_h2(uint32_t u) {
    v2f16 h;
    __builtin_memcpy(&h, &u, 4);
    return h;
}

__device__ __forceinline__ uint32_t h2_to_u32(v2f16 h) {
    uint32_t u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ v2f16 splat_h2_u16(uint16_t h16) {
    return u32_to_h2((uint32_t)h16 | ((uint32_t)h16 << 16));
}

__device__ __forceinline__ v2f16 splat_h2_f32(float f) {
    const _Float16 h = (_Float16)f;
    return v2f16{h, h};
}

__device__ __forceinline__ v16f16 u4x2(uint4 lo, uint4 hi) {
    v16f16 out;
    uint4 pair[2] = {lo, hi};
    __builtin_memcpy(&out, pair, 32);
    return out;
}

__device__ __forceinline__ uint32_t byte_at3(uint32_t s0, uint32_t s1, uint32_t s2, int idx) {
    const uint32_t w = (idx < 4) ? s0 : ((idx < 8) ? s1 : s2);
    return (w >> ((idx & 3) * 8)) & 0xFFu;
}

__device__ __forceinline__ void get_scale_min_k4_reg(int j, uint32_t s0, uint32_t s1, uint32_t s2,
                                                     uint32_t& sc, uint32_t& m) {
    if (j < 4) {
        sc = byte_at3(s0, s1, s2, j) & 63u;
        m  = byte_at3(s0, s1, s2, j + 4) & 63u;
    } else {
        const uint32_t b4 = byte_at3(s0, s1, s2, j + 4);
        sc = (b4 & 0x0Fu) | ((byte_at3(s0, s1, s2, j - 4) >> 6) << 4);
        m  = (b4 >> 4)    | ((byte_at3(s0, s1, s2, j)     >> 6) << 4);
    }
}

__device__ __forceinline__ const uint8_t* resolve_ex_base(const H11pArgs& A, int j, bool is_q2soa) {
    if (A.ex_ptrs) return A.ex_ptrs[j];
    if (is_q2soa) return A.ex_vram ? ((const uint8_t*)A.ex_vram + (int64_t)j * A.q2_ex_bytes) : nullptr;
    const int s = A.ex_loc ? A.ex_loc[j] : j;
    const int64_t stride = A.ex_gb + A.ex_ub + A.ex_db;
    if (s >= gx::kExOvfBase) return A.ex_ovf ? ((const uint8_t*)A.ex_ovf + (int64_t)(s - gx::kExOvfBase) * stride) : nullptr;
    if (s >= 0)   return A.ex_vram ? ((const uint8_t*)A.ex_vram + (int64_t)s * stride) : nullptr;
    return A.ex_host ? ((const uint8_t*)A.ex_host + (int64_t)(-s - 1) * stride) : nullptr;
}

// ============================================================================
// Compile-Time LDS Codebooks (only allocated for quant types that need them)
// ============================================================================
__device__ __forceinline__ void init_ssign16(uint2 ssign[16], int tid) {
    if (tid < 16) {
        const uint32_t lo = ((tid & 1) ? 0x00008000u : 0u) | ((tid & 2) ? 0x80000000u : 0u);
        const uint32_t hi = ((tid & 4) ? 0x00008000u : 0u) | ((tid & 8) ? 0x80000000u : 0u);
        ssign[tid] = make_uint2(lo, hi);
    }
}

template <int WT>
struct H11pLut {
    uint32_t unused_;
    __device__ __forceinline__ void init(int) {}
};

template <>
struct H11pLut<(int)gx::kT_IQ3_S> {
    uint2 sgrid[512];  // 4,096 B: 512 x 4 FP16 exact odd integers
    uint2 ssign[16];   // 128 B
    __device__ __forceinline__ void init(int tid) {
#pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int idx = tid + i * 256;
            const uint32_t g = gxiq::iq3s_grid[idx];
            const _Float16 h[4] = {
                (_Float16)(float)(g & 0xFFu),
                (_Float16)(float)((g >> 8) & 0xFFu),
                (_Float16)(float)((g >> 16) & 0xFFu),
                (_Float16)(float)((g >> 24) & 0xFFu),
            };
            uint2 u;
            __builtin_memcpy(&u, h, 8);
            sgrid[idx] = u;
        }
        init_ssign16(ssign, tid);
    }
};

template <>
struct H11pLut<(int)gx::kT_IQ3_XXS> {
    uint2   sgrid[256];    // 2,048 B: pre-scaled by 0.5f (exact integers {2,6,10,...,31})
    uint2   ssign[16];     // 128 B
    uint8_t sksigns[128];  // 128 B
    __device__ __forceinline__ void init(int tid) {
        const uint32_t g = gxiq::iq3xxs_grid[tid];
        const _Float16 h[4] = {
            (_Float16)(0.5f * (float)(g & 0xFFu)),
            (_Float16)(0.5f * (float)((g >> 8) & 0xFFu)),
            (_Float16)(0.5f * (float)((g >> 16) & 0xFFu)),
            (_Float16)(0.5f * (float)((g >> 24) & 0xFFu)),
        };
        uint2 u;
        __builtin_memcpy(&u, h, 8);
        sgrid[tid] = u;
        if (tid < 128) sksigns[tid] = gxiq::ksigns_iq2xs[tid];
        init_ssign16(ssign, tid);
    }
};

template <>
struct H11pLut<(int)gx::kT_IQ2_S> {
    uint4 sgrid[1024];  // 16,384 B: pre-scaled by 0.25f (exact FP16, avoids subnormal db)
    uint2 ssign[16];    // 128 B
    __device__ __forceinline__ void init(int tid) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const uint64_t g = gxiq::iq2s_grid[idx];
            const _Float16 h[8] = {
                (_Float16)(0.25f * (float)((g >> 0)  & 0xFFull)),
                (_Float16)(0.25f * (float)((g >> 8)  & 0xFFull)),
                (_Float16)(0.25f * (float)((g >> 16) & 0xFFull)),
                (_Float16)(0.25f * (float)((g >> 24) & 0xFFull)),
                (_Float16)(0.25f * (float)((g >> 32) & 0xFFull)),
                (_Float16)(0.25f * (float)((g >> 40) & 0xFFull)),
                (_Float16)(0.25f * (float)((g >> 48) & 0xFFull)),
                (_Float16)(0.25f * (float)((g >> 56) & 0xFFull)),
            };
            uint4 u;
            __builtin_memcpy(&u, h, 16);
            sgrid[idx] = u;
        }
        init_ssign16(ssign, tid);
    }
};

template <>
struct H11pLut<(int)gx::kT_IQ4_NL> {
    _Float16 siq4[16];
    __device__ __forceinline__ void init(int tid) {
        if (tid < 16) siq4[tid] = (_Float16)(float)gxiq::kvalues_iq4nl[tid];
    }
};

template <>
struct H11pLut<(int)gx::kT_IQ4_XS> {
    _Float16 siq4[16];
    __device__ __forceinline__ void init(int tid) {
        if (tid < 16) siq4[tid] = (_Float16)(float)gxiq::kvalues_iq4nl[tid];
    }
};

// ============================================================================
// Fast Packed FP16 Unpackers (32 weights -> 4 XOR-swizzled uint4s in smW)
// ============================================================================
__device__ __forceinline__ uint2 q2_unpack4(uint32_t c8, v2f16 d2) {
    const v2f16 s256 = {(_Float16)(1.0f / 256.0f), (_Float16)(1.0f / 256.0f)};
    const v2f16 m5   = {(_Float16)(-5.0f), (_Float16)(-5.0f)};
    const uint32_t sel0 = 0x00040004u | ((c8 & 3u) << 8) | (((c8 >> 2) & 3u) << 24);
    const uint32_t sel1 = 0x00040004u | (((c8 >> 4) & 3u) << 8) | (((c8 >> 6) & 3u) << 24);
    const uint32_t r0 = __builtin_amdgcn_perm(0u, 0x67666564u, sel0);
    const uint32_t r1 = __builtin_amdgcn_perm(0u, 0x67666564u, sel1);
    const v2f16 h0 = (u32_to_h2(r0) * s256 + m5) * d2;
    const v2f16 h1 = (u32_to_h2(r1) * s256 + m5) * d2;
    return make_uint2(h2_to_u32(h0), h2_to_u32(h1));
}

// Convert 2 unsigned bytes packed in (u0 in low byte, u1 in byte 2 of u) -> exact FP16 via 0x6400|u
__device__ __forceinline__ v2f16 u8pair_to_h2_bias(uint32_t b0, uint32_t b1, v2f16 bias) {
    const uint32_t raw = (0x6400u | (b0 & 0xFFu)) | ((0x6400u | (b1 & 0xFFu)) << 16);
    return u32_to_h2(raw) + bias;
}

template <int WT, int K_IN>
struct H11pRowCache {
    const uint8_t* row;
    const uint16_t* q2_sc;  // Q2SoA scales ptr
    // Cached 256-superblock header across 4 consecutive 64-K stages:
    const uint8_t* blk;
    float d;
    float dmin;
    uint32_t aux0, aux1, aux2;

    __device__ __forceinline__ void init(const uint8_t* rptr, const uint16_t* scptr) {
        row = rptr;
        q2_sc = scptr;
        blk = nullptr;
        d = 0.0f;
        dmin = 0.0f;
        aux0 = aux1 = aux2 = 0u;
    }

    __device__ __forceinline__ void load_and_store32(int ks, int w_r, int w_h,
                                                     const H11pLut<WT>& lut,
                                                     uint4 smW[128][8]) {
        const int cbase = w_h << 2;   // 0 or 4
        const int swz   = w_r & 7;
        const int sb    = (ks << 1) | w_h;

        if constexpr (WT == kT_Q2_SOA) {
            const uint8_t* p = row + (size_t)ks * 16u + (size_t)w_h * 8u;
            const uint32_t w0 = ld_u32(p);
            const uint32_t w1 = ld_u32(p + 4);
            const v2f16 d2 = splat_h2_u16(q2_sc[ks]);
            const uint2 a0 = q2_unpack4(w0, d2);
            const uint2 a1 = q2_unpack4(w0 >> 8, d2);
            const uint2 a2 = q2_unpack4(w0 >> 16, d2);
            const uint2 a3 = q2_unpack4(w0 >> 24, d2);
            const uint2 b0 = q2_unpack4(w1, d2);
            const uint2 b1 = q2_unpack4(w1 >> 8, d2);
            const uint2 b2 = q2_unpack4(w1 >> 16, d2);
            const uint2 b3 = q2_unpack4(w1 >> 24, d2);
            smW[w_r][(cbase + 0) ^ swz] = make_uint4(a0.x, a0.y, a1.x, a1.y);
            smW[w_r][(cbase + 1) ^ swz] = make_uint4(a2.x, a2.y, a3.x, a3.y);
            smW[w_r][(cbase + 2) ^ swz] = make_uint4(b0.x, b0.y, b1.x, b1.y);
            smW[w_r][(cbase + 3) ^ swz] = make_uint4(b2.x, b2.y, b3.x, b3.y);
        } else if constexpr (WT == (int)gx::kT_Q2_0) {
            const uint8_t* b = row + (size_t)ks * 18u;
            const v2f16 d2 = splat_h2_u16(ld_u16(b));
            const uint8_t* p = b + 2 + (size_t)w_h * 8u;
            const uint32_t w0 = ld_u32(p);
            const uint32_t w1 = ld_u32(p + 4);
            const uint2 a0 = q2_unpack4(w0, d2);
            const uint2 a1 = q2_unpack4(w0 >> 8, d2);
            const uint2 a2 = q2_unpack4(w0 >> 16, d2);
            const uint2 a3 = q2_unpack4(w0 >> 24, d2);
            const uint2 b0 = q2_unpack4(w1, d2);
            const uint2 b1 = q2_unpack4(w1 >> 8, d2);
            const uint2 b2 = q2_unpack4(w1 >> 16, d2);
            const uint2 b3 = q2_unpack4(w1 >> 24, d2);
            smW[w_r][(cbase + 0) ^ swz] = make_uint4(a0.x, a0.y, a1.x, a1.y);
            smW[w_r][(cbase + 1) ^ swz] = make_uint4(a2.x, a2.y, a3.x, a3.y);
            smW[w_r][(cbase + 2) ^ swz] = make_uint4(b0.x, b0.y, b1.x, b1.y);
            smW[w_r][(cbase + 3) ^ swz] = make_uint4(b2.x, b2.y, b3.x, b3.y);
        } else if constexpr (WT == (int)gx::kT_IQ3_S && (K_IN % 256 == 0)) {
            const int ib = sb & 7;
            if ((ks & 3) == 0) {
                blk  = row + (size_t)(ks >> 2) * 110u;
                d    = h16_to_f32(ld_u16(blk));
                aux0 = ld_u32(blk + 106);  // scales[4]
            }
            const int pair = ib >> 1;
            const int half = ib & 1;
            const uint32_t scb = (aux0 >> (8 * pair)) & 0xFFu;
            const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0xFu) : (scb >> 4)));
            const v2f16 sc2 = splat_h2_f32(db);
            const uint32_t qhb = blk[66 + ib];
            const uint32_t sg4 = ld_u32(blk + 74 + 4 * ib);
            const uint32_t qs0 = ld_u32(blk + 2 + 8 * ib);
            const uint32_t qs1 = ld_u32(blk + 2 + 8 * ib + 4);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qp = (l < 2) ? (qs0 >> (16 * l)) : (qs1 >> (16 * (l - 2)));
                const uint32_t i1 = (qp & 0xFFu) | ((qhb << (8 - 2 * l)) & 256u);
                const uint32_t i2 = ((qp >> 8) & 0xFFu) | ((qhb << (7 - 2 * l)) & 256u);
                const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
                const uint2 g1 = lut.sgrid[i1];
                const uint2 g2 = lut.sgrid[i2];
                const uint2 s1 = lut.ssign[sg & 0xFu];
                const uint2 s2 = lut.ssign[sg >> 4];
                const uint32_t o0 = h2_to_u32(u32_to_h2(g1.x ^ s1.x) * sc2);
                const uint32_t o1 = h2_to_u32(u32_to_h2(g1.y ^ s1.y) * sc2);
                const uint32_t o2 = h2_to_u32(u32_to_h2(g2.x ^ s2.x) * sc2);
                const uint32_t o3 = h2_to_u32(u32_to_h2(g2.y ^ s2.y) * sc2);
                smW[w_r][(cbase + l) ^ swz] = make_uint4(o0, o1, o2, o3);
            }
        } else if constexpr (WT == (int)gx::kT_IQ3_XXS && (K_IN % 256 == 0)) {
            const int ib = sb & 7;
            if ((ks & 3) == 0) {
                blk = row + (size_t)(ks >> 2) * 98u;
                d   = h16_to_f32(ld_u16(blk));
            }
            const uint32_t aux32 = ld_u32(blk + 66 + 4 * ib);
            // lut.sgrid is pre-scaled by 0.5f -> db = d * (0.5f + (aux32 >> 28))
            const float db = d * (0.5f + (float)(aux32 >> 28));
            const v2f16 sc2 = splat_h2_f32(db);
            const uint32_t qs0 = ld_u32(blk + 2 + 8 * ib);
            const uint32_t qs1 = ld_u32(blk + 2 + 8 * ib + 4);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t qp = (l < 2) ? (qs0 >> (16 * l)) : (qs1 >> (16 * (l - 2)));
                const uint32_t sg = lut.sksigns[(aux32 >> (7 * l)) & 127u];
                const uint2 g1 = lut.sgrid[qp & 0xFFu];
                const uint2 g2 = lut.sgrid[(qp >> 8) & 0xFFu];
                const uint2 s1 = lut.ssign[sg & 0xFu];
                const uint2 s2 = lut.ssign[sg >> 4];
                const uint32_t o0 = h2_to_u32(u32_to_h2(g1.x ^ s1.x) * sc2);
                const uint32_t o1 = h2_to_u32(u32_to_h2(g1.y ^ s1.y) * sc2);
                const uint32_t o2 = h2_to_u32(u32_to_h2(g2.x ^ s2.x) * sc2);
                const uint32_t o3 = h2_to_u32(u32_to_h2(g2.y ^ s2.y) * sc2);
                smW[w_r][(cbase + l) ^ swz] = make_uint4(o0, o1, o2, o3);
            }
        } else if constexpr (WT == (int)gx::kT_IQ2_S && (K_IN % 256 == 0)) {
            const int ib = sb & 7;
            if ((ks & 3) == 0) {
                blk  = row + (size_t)(ks >> 2) * 82u;
                d    = h16_to_f32(ld_u16(blk));
                aux0 = ld_u32(blk + 74);  // scales[0..3]
                aux1 = ld_u32(blk + 78);  // scales[4..7]
            }
            const uint32_t scb = (((ib < 4) ? aux0 : aux1) >> (8 * (ib & 3))) & 0xFFu;
            // lut.sgrid is pre-scaled by 0.25f -> db = d * (0.5f + nib)
            const v2f16 sc2_0 = splat_h2_f32(d * (0.5f + (float)(scb & 0xFu)));
            const v2f16 sc2_1 = splat_h2_f32(d * (0.5f + (float)(scb >> 4)));
            const uint32_t qhb = blk[66 + ib];
            const uint32_t qg4 = ld_u32(blk + 2 + 4 * ib);
            const uint32_t sg4 = ld_u32(blk + 34 + 4 * ib);
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const v2f16 sc2 = (l < 2) ? sc2_0 : sc2_1;
                const uint32_t gi = ((qg4 >> (8 * l)) & 0xFFu) | ((qhb << (8 - 2 * l)) & 0x300u);
                const uint32_t sg = (sg4 >> (8 * l)) & 0xFFu;
                const uint4 g = lut.sgrid[gi & 1023u];
                const uint2 s1 = lut.ssign[sg & 0xFu];
                const uint2 s2 = lut.ssign[sg >> 4];
                const uint32_t o0 = h2_to_u32(u32_to_h2(g.x ^ s1.x) * sc2);
                const uint32_t o1 = h2_to_u32(u32_to_h2(g.y ^ s1.y) * sc2);
                const uint32_t o2 = h2_to_u32(u32_to_h2(g.z ^ s2.x) * sc2);
                const uint32_t o3 = h2_to_u32(u32_to_h2(g.w ^ s2.y) * sc2);
                smW[w_r][(cbase + l) ^ swz] = make_uint4(o0, o1, o2, o3);
            }
        } else if constexpr (WT == (int)gx::kT_IQ4_NL) {
            const uint8_t* b = row + (size_t)sb * 18u;
            const v2f16 d2 = splat_h2_u16(ld_u16(b));
            const uint32_t q0 = ld_u32(b + 2);
            const uint32_t q1 = ld_u32(b + 6);
            const uint32_t q2 = ld_u32(b + 10);
            const uint32_t q3 = ld_u32(b + 14);
            auto pack4_lo = [&](uint32_t x, uint32_t y) -> uint4 {
                const v2f16 a = v2f16{lut.siq4[x & 0xFu], lut.siq4[(x >> 8) & 0xFu]} * d2;
                const v2f16 c = v2f16{lut.siq4[(x >> 16) & 0xFu], lut.siq4[(x >> 24) & 0xFu]} * d2;
                const v2f16 e = v2f16{lut.siq4[y & 0xFu], lut.siq4[(y >> 8) & 0xFu]} * d2;
                const v2f16 g = v2f16{lut.siq4[(y >> 16) & 0xFu], lut.siq4[(y >> 24) & 0xFu]} * d2;
                return make_uint4(h2_to_u32(a), h2_to_u32(c), h2_to_u32(e), h2_to_u32(g));
            };
            auto pack4_hi = [&](uint32_t x, uint32_t y) -> uint4 {
                const v2f16 a = v2f16{lut.siq4[(x >> 4) & 0xFu], lut.siq4[(x >> 12) & 0xFu]} * d2;
                const v2f16 c = v2f16{lut.siq4[(x >> 20) & 0xFu], lut.siq4[(x >> 28) & 0xFu]} * d2;
                const v2f16 e = v2f16{lut.siq4[(y >> 4) & 0xFu], lut.siq4[(y >> 12) & 0xFu]} * d2;
                const v2f16 g = v2f16{lut.siq4[(y >> 20) & 0xFu], lut.siq4[(y >> 28) & 0xFu]} * d2;
                return make_uint4(h2_to_u32(a), h2_to_u32(c), h2_to_u32(e), h2_to_u32(g));
            };
            smW[w_r][(cbase + 0) ^ swz] = pack4_lo(q0, q1);
            smW[w_r][(cbase + 1) ^ swz] = pack4_lo(q2, q3);
            smW[w_r][(cbase + 2) ^ swz] = pack4_hi(q0, q1);
            smW[w_r][(cbase + 3) ^ swz] = pack4_hi(q2, q3);
        } else if constexpr (WT == (int)gx::kT_IQ4_XS && (K_IN % 256 == 0)) {
            const int ib = sb & 7;
            if ((ks & 3) == 0) {
                blk  = row + (size_t)(ks >> 2) * 136u;
                d    = h16_to_f32(ld_u16(blk));
                aux0 = ld_u16(blk + 2);  // scales_h
                aux1 = ld_u32(blk + 4);  // scales_l[4]
            }
            const int ls = (int)((aux1 >> (4 * ib)) & 0xFu) | (int)(((aux0 >> (2 * ib)) & 3u) << 4);
            const v2f16 d2 = splat_h2_f32(d * (float)(ls - 32));
            const uint8_t* qs = blk + 8 + 16 * ib;
            const uint32_t q0 = ld_u32(qs);
            const uint32_t q1 = ld_u32(qs + 4);
            const uint32_t q2 = ld_u32(qs + 8);
            const uint32_t q3 = ld_u32(qs + 12);
            auto pack4_lo = [&](uint32_t x, uint32_t y) -> uint4 {
                const v2f16 a = v2f16{lut.siq4[x & 0xFu], lut.siq4[(x >> 8) & 0xFu]} * d2;
                const v2f16 c = v2f16{lut.siq4[(x >> 16) & 0xFu], lut.siq4[(x >> 24) & 0xFu]} * d2;
                const v2f16 e = v2f16{lut.siq4[y & 0xFu], lut.siq4[(y >> 8) & 0xFu]} * d2;
                const v2f16 g = v2f16{lut.siq4[(y >> 16) & 0xFu], lut.siq4[(y >> 24) & 0xFu]} * d2;
                return make_uint4(h2_to_u32(a), h2_to_u32(c), h2_to_u32(e), h2_to_u32(g));
            };
            auto pack4_hi = [&](uint32_t x, uint32_t y) -> uint4 {
                const v2f16 a = v2f16{lut.siq4[(x >> 4) & 0xFu], lut.siq4[(x >> 12) & 0xFu]} * d2;
                const v2f16 c = v2f16{lut.siq4[(x >> 20) & 0xFu], lut.siq4[(x >> 28) & 0xFu]} * d2;
                const v2f16 e = v2f16{lut.siq4[(y >> 4) & 0xFu], lut.siq4[(y >> 12) & 0xFu]} * d2;
                const v2f16 g = v2f16{lut.siq4[(y >> 20) & 0xFu], lut.siq4[(y >> 28) & 0xFu]} * d2;
                return make_uint4(h2_to_u32(a), h2_to_u32(c), h2_to_u32(e), h2_to_u32(g));
            };
            smW[w_r][(cbase + 0) ^ swz] = pack4_lo(q0, q1);
            smW[w_r][(cbase + 1) ^ swz] = pack4_lo(q2, q3);
            smW[w_r][(cbase + 2) ^ swz] = pack4_hi(q0, q1);
            smW[w_r][(cbase + 3) ^ swz] = pack4_hi(q2, q3);
        } else if constexpr (WT == (int)gx::kT_Q5_0) {
            const uint8_t* b = row + (size_t)sb * 22u;
            const v2f16 d2 = splat_h2_u16(ld_u16(b));
            const v2f16 m1040 = {(_Float16)(-1040.0f), (_Float16)(-1040.0f)};
            const uint32_t qh = ld_u32(b + 2);
            const uint32_t q0 = ld_u32(b + 6);
            const uint32_t q1 = ld_u32(b + 10);
            const uint32_t q2 = ld_u32(b + 14);
            const uint32_t q3 = ld_u32(b + 18);
            auto pack8_lo = [&](uint32_t x, uint32_t y, int j0) -> uint4 {
                auto mk = [&](uint32_t w, int k, int jb) -> uint32_t {
                    const uint32_t v0 = ((w >> (8 * k)) & 0xFu) | (((qh >> (jb + k)) << 4) & 0x10u);
                    const uint32_t v1 = ((w >> (8 * (k + 1))) & 0xFu) | (((qh >> (jb + k + 1)) << 4) & 0x10u);
                    return h2_to_u32(u8pair_to_h2_bias(v0, v1, m1040) * d2);
                };
                return make_uint4(mk(x, 0, j0), mk(x, 2, j0), mk(y, 0, j0 + 4), mk(y, 2, j0 + 4));
            };
            auto pack8_hi = [&](uint32_t x, uint32_t y, int j0) -> uint4 {
                auto mk = [&](uint32_t w, int k, int jb) -> uint32_t {
                    const uint32_t v0 = ((w >> (8 * k + 4)) & 0xFu) | ((qh >> (jb + k + 12)) & 0x10u);
                    const uint32_t v1 = ((w >> (8 * (k + 1) + 4)) & 0xFu) | ((qh >> (jb + k + 13)) & 0x10u);
                    return h2_to_u32(u8pair_to_h2_bias(v0, v1, m1040) * d2);
                };
                return make_uint4(mk(x, 0, j0), mk(x, 2, j0), mk(y, 0, j0 + 4), mk(y, 2, j0 + 4));
            };
            smW[w_r][(cbase + 0) ^ swz] = pack8_lo(q0, q1, 0);
            smW[w_r][(cbase + 1) ^ swz] = pack8_lo(q2, q3, 8);
            smW[w_r][(cbase + 2) ^ swz] = pack8_hi(q0, q1, 0);
            smW[w_r][(cbase + 3) ^ swz] = pack8_hi(q2, q3, 8);
        } else if constexpr (WT == (int)gx::kT_Q5_1) {
            const uint8_t* b = row + (size_t)sb * 24u;
            const v2f16 d2 = splat_h2_u16(ld_u16(b));
            const v2f16 m2 = splat_h2_u16(ld_u16(b + 2));
            const v2f16 m1024 = {(_Float16)(-1024.0f), (_Float16)(-1024.0f)};
            const uint32_t qh = ld_u32(b + 4);
            const uint32_t q0 = ld_u32(b + 8);
            const uint32_t q1 = ld_u32(b + 12);
            const uint32_t q2 = ld_u32(b + 16);
            const uint32_t q3 = ld_u32(b + 20);
            auto pack8_lo = [&](uint32_t x, uint32_t y, int j0) -> uint4 {
                auto mk = [&](uint32_t w, int k, int jb) -> uint32_t {
                    const uint32_t v0 = ((w >> (8 * k)) & 0xFu) | (((qh >> (jb + k)) << 4) & 0x10u);
                    const uint32_t v1 = ((w >> (8 * (k + 1))) & 0xFu) | (((qh >> (jb + k + 1)) << 4) & 0x10u);
                    return h2_to_u32(u8pair_to_h2_bias(v0, v1, m1024) * d2 + m2);
                };
                return make_uint4(mk(x, 0, j0), mk(x, 2, j0), mk(y, 0, j0 + 4), mk(y, 2, j0 + 4));
            };
            auto pack8_hi = [&](uint32_t x, uint32_t y, int j0) -> uint4 {
                auto mk = [&](uint32_t w, int k, int jb) -> uint32_t {
                    const uint32_t v0 = ((w >> (8 * k + 4)) & 0xFu) | ((qh >> (jb + k + 12)) & 0x10u);
                    const uint32_t v1 = ((w >> (8 * (k + 1) + 4)) & 0xFu) | ((qh >> (jb + k + 13)) & 0x10u);
                    return h2_to_u32(u8pair_to_h2_bias(v0, v1, m1024) * d2 + m2);
                };
                return make_uint4(mk(x, 0, j0), mk(x, 2, j0), mk(y, 0, j0 + 4), mk(y, 2, j0 + 4));
            };
            smW[w_r][(cbase + 0) ^ swz] = pack8_lo(q0, q1, 0);
            smW[w_r][(cbase + 1) ^ swz] = pack8_lo(q2, q3, 8);
            smW[w_r][(cbase + 2) ^ swz] = pack8_hi(q0, q1, 0);
            smW[w_r][(cbase + 3) ^ swz] = pack8_hi(q2, q3, 8);
        } else if constexpr (WT == (int)gx::kT_Q4_0) {
            const uint8_t* b = row + (size_t)sb * 18u;
            const v2f16 d2 = splat_h2_u16(ld_u16(b));
            const v2f16 m1032 = {(_Float16)(-1032.0f), (_Float16)(-1032.0f)};
            const uint32_t q0 = ld_u32(b + 2);
            const uint32_t q1 = ld_u32(b + 6);
            const uint32_t q2 = ld_u32(b + 10);
            const uint32_t q3 = ld_u32(b + 14);
            auto pack8 = [&](uint32_t x, uint32_t y, int sh) -> uint4 {
                const uint32_t a = h2_to_u32(u8pair_to_h2_bias((x >> sh) & 0xFu, (x >> (sh + 8)) & 0xFu, m1032) * d2);
                const uint32_t c = h2_to_u32(u8pair_to_h2_bias((x >> (sh + 16)) & 0xFu, (x >> (sh + 24)) & 0xFu, m1032) * d2);
                const uint32_t e = h2_to_u32(u8pair_to_h2_bias((y >> sh) & 0xFu, (y >> (sh + 8)) & 0xFu, m1032) * d2);
                const uint32_t g = h2_to_u32(u8pair_to_h2_bias((y >> (sh + 16)) & 0xFu, (y >> (sh + 24)) & 0xFu, m1032) * d2);
                return make_uint4(a, c, e, g);
            };
            smW[w_r][(cbase + 0) ^ swz] = pack8(q0, q1, 0);
            smW[w_r][(cbase + 1) ^ swz] = pack8(q2, q3, 0);
            smW[w_r][(cbase + 2) ^ swz] = pack8(q0, q1, 4);
            smW[w_r][(cbase + 3) ^ swz] = pack8(q2, q3, 4);
        } else if constexpr (WT == (int)gx::kT_Q8_0) {
            const uint8_t* b = row + (size_t)sb * 34u;
            const v2f16 d2 = splat_h2_u16(ld_u16(b));
            const v2f16 m1152 = {(_Float16)(-1152.0f), (_Float16)(-1152.0f)};
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q0 = ld_u32(b + 2 + 8 * l) ^ 0x80808080u;
                const uint32_t q1 = ld_u32(b + 2 + 8 * l + 4) ^ 0x80808080u;
                const uint32_t p0 = __builtin_amdgcn_perm(0x00000064u, q0, 0x04010400u);
                const uint32_t p1 = __builtin_amdgcn_perm(0x00000064u, q0, 0x04030402u);
                const uint32_t p2 = __builtin_amdgcn_perm(0x00000064u, q1, 0x04010400u);
                const uint32_t p3 = __builtin_amdgcn_perm(0x00000064u, q1, 0x04030402u);
                smW[w_r][(cbase + l) ^ swz] = make_uint4(
                    h2_to_u32((u32_to_h2(p0) + m1152) * d2),
                    h2_to_u32((u32_to_h2(p1) + m1152) * d2),
                    h2_to_u32((u32_to_h2(p2) + m1152) * d2),
                    h2_to_u32((u32_to_h2(p3) + m1152) * d2));
            }
        } else if constexpr (WT == (int)gx::kT_Q4_K && (K_IN % 256 == 0)) {
            const int ib = sb & 7;
            if ((ks & 3) == 0) {
                blk  = row + (size_t)(ks >> 2) * 144u;
                d    = h16_to_f32(ld_u16(blk));
                dmin = h16_to_f32(ld_u16(blk + 2));
                aux0 = ld_u32(blk + 4);
                aux1 = ld_u32(blk + 8);
                aux2 = ld_u32(blk + 12);
            }
            uint32_t sc = 0, m = 0;
            get_scale_min_k4_reg(ib, aux0, aux1, aux2, sc, m);
            const v2f16 d1 = splat_h2_f32(d * (float)sc);
            const v2f16 nm = splat_h2_f32(-(dmin * (float)m));
            const v2f16 m1024 = {(_Float16)(-1024.0f), (_Float16)(-1024.0f)};
            const uint8_t* qp = blk + 16 + (ib >> 1) * 32;
            const int sh = (ib & 1) ? 4 : 0;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q0 = (ld_u32(qp + 8 * l) >> sh) & 0x0F0F0F0Fu;
                const uint32_t q1 = (ld_u32(qp + 8 * l + 4) >> sh) & 0x0F0F0F0Fu;
                const uint32_t p0 = __builtin_amdgcn_perm(0x00000064u, q0, 0x04010400u);
                const uint32_t p1 = __builtin_amdgcn_perm(0x00000064u, q0, 0x04030402u);
                const uint32_t p2 = __builtin_amdgcn_perm(0x00000064u, q1, 0x04010400u);
                const uint32_t p3 = __builtin_amdgcn_perm(0x00000064u, q1, 0x04030402u);
                smW[w_r][(cbase + l) ^ swz] = make_uint4(
                    h2_to_u32((u32_to_h2(p0) + m1024) * d1 + nm),
                    h2_to_u32((u32_to_h2(p1) + m1024) * d1 + nm),
                    h2_to_u32((u32_to_h2(p2) + m1024) * d1 + nm),
                    h2_to_u32((u32_to_h2(p3) + m1024) * d1 + nm));
            }
        } else if constexpr (WT == (int)gx::kT_Q5_K && (K_IN % 256 == 0)) {
            const int ib = sb & 7;
            if ((ks & 3) == 0) {
                blk  = row + (size_t)(ks >> 2) * 176u;
                d    = h16_to_f32(ld_u16(blk));
                dmin = h16_to_f32(ld_u16(blk + 2));
                aux0 = ld_u32(blk + 4);
                aux1 = ld_u32(blk + 8);
                aux2 = ld_u32(blk + 12);
            }
            uint32_t sc = 0, m = 0;
            get_scale_min_k4_reg(ib, aux0, aux1, aux2, sc, m);
            const v2f16 d1 = splat_h2_f32(d * (float)sc);
            const v2f16 nm = splat_h2_f32(-(dmin * (float)m));
            const v2f16 m1024 = {(_Float16)(-1024.0f), (_Float16)(-1024.0f)};
            const uint8_t* qhp = blk + 16;
            const uint8_t* qlp = blk + 48 + (ib >> 1) * 32;
            const int sh = (ib & 1) ? 4 : 0;
            const uint32_t um = 0x01010101u << ib;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t ql0 = (ld_u32(qlp + 8 * l) >> sh) & 0x0F0F0F0Fu;
                const uint32_t ql1 = (ld_u32(qlp + 8 * l + 4) >> sh) & 0x0F0F0F0Fu;
                const uint32_t qh0 = ((ld_u32(qhp + 8 * l) & um) >> ib) << 4;
                const uint32_t qh1 = ((ld_u32(qhp + 8 * l + 4) & um) >> ib) << 4;
                const uint32_t q0 = ql0 | qh0;
                const uint32_t q1 = ql1 | qh1;
                const uint32_t p0 = __builtin_amdgcn_perm(0x00000064u, q0, 0x04010400u);
                const uint32_t p1 = __builtin_amdgcn_perm(0x00000064u, q0, 0x04030402u);
                const uint32_t p2 = __builtin_amdgcn_perm(0x00000064u, q1, 0x04010400u);
                const uint32_t p3 = __builtin_amdgcn_perm(0x00000064u, q1, 0x04030402u);
                smW[w_r][(cbase + l) ^ swz] = make_uint4(
                    h2_to_u32((u32_to_h2(p0) + m1024) * d1 + nm),
                    h2_to_u32((u32_to_h2(p1) + m1024) * d1 + nm),
                    h2_to_u32((u32_to_h2(p2) + m1024) * d1 + nm),
                    h2_to_u32((u32_to_h2(p3) + m1024) * d1 + nm));
            }
        } else if constexpr (WT == (int)gx::kT_Q6_K && (K_IN % 256 == 0)) {
            const int ib = sb & 7;
            if ((ks & 3) == 0) {
                blk = row + (size_t)(ks >> 2) * 210u;
                d   = h16_to_f32(ld_u16(blk + 208));
            }
            const int n = ib >> 2;
            const int qtr = ib & 3;
            const uint8_t* qlp = blk + n * 64 + ((qtr & 1) ? 32 : 0);
            const uint8_t* qhp = blk + 128 + n * 32;
            const int8_t sc0 = (int8_t)blk[192 + n * 8 + 2 * qtr];
            const int8_t sc1 = (int8_t)blk[192 + n * 8 + 2 * qtr + 1];
            const v2f16 d0 = splat_h2_f32(d * (float)sc0);
            const v2f16 d1 = splat_h2_f32(d * (float)sc1);
            const v2f16 m1056 = {(_Float16)(-1056.0f), (_Float16)(-1056.0f)};
            const int sh4 = (qtr < 2) ? 0 : 4;
            const int sh2 = 2 * qtr;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const v2f16 ds = (l < 2) ? d0 : d1;
                const uint32_t ql0 = (ld_u32(qlp + 8 * l) >> sh4) & 0x0F0F0F0Fu;
                const uint32_t ql1 = (ld_u32(qlp + 8 * l + 4) >> sh4) & 0x0F0F0F0Fu;
                const uint32_t qh0 = ((ld_u32(qhp + 8 * l) >> sh2) & 0x03030303u) << 4;
                const uint32_t qh1 = ((ld_u32(qhp + 8 * l + 4) >> sh2) & 0x03030303u) << 4;
                const uint32_t q0 = ql0 | qh0;
                const uint32_t q1 = ql1 | qh1;
                const uint32_t p0 = __builtin_amdgcn_perm(0x00000064u, q0, 0x04010400u);
                const uint32_t p1 = __builtin_amdgcn_perm(0x00000064u, q0, 0x04030402u);
                const uint32_t p2 = __builtin_amdgcn_perm(0x00000064u, q1, 0x04010400u);
                const uint32_t p3 = __builtin_amdgcn_perm(0x00000064u, q1, 0x04030402u);
                smW[w_r][(cbase + l) ^ swz] = make_uint4(
                    h2_to_u32((u32_to_h2(p0) + m1056) * ds),
                    h2_to_u32((u32_to_h2(p1) + m1056) * ds),
                    h2_to_u32((u32_to_h2(p2) + m1056) * ds),
                    h2_to_u32((u32_to_h2(p3) + m1056) * ds));
            }
        }
    }
};

// ============================================================================
// 1. 128x128x64 Gate + Up + SwiGLU WMMA Kernel (`k_pfc_moe_gu_h11p`)
//    Grid: (K_FF / 64, n_experts), Block: 256 threads
// ============================================================================
template <int K_E, int K_FF, int WT>
__global__ void __launch_bounds__(256, 2)
k_pfc_moe_gu_h11p(const H11pArgs A, const __half* __restrict__ xh,
                  _Float16* __restrict__ hb16) {
    static_assert((K_E % 64) == 0 && (K_FF % 64) == 0, "h11p requires 64-aligned dims");
    const int j = (int)blockIdx.y;
    const int cnt = A.ecnt[j];
    if (cnt == 0) return;

    const int m0   = (int)blockIdx.x * 64;
    const int tid  = (int)threadIdx.x;  // 0..255
    const int wid  = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid & 3;           // 0..3 -> +0,16,32,48 rows
    const int w_n  = wid >> 2;          // 0..1 -> +0,64 tokens

    __shared__ uint4 smW[128][8];       // 16,384 B: [0..63]=gate, [64..127]=up
    __shared__ uint4 smX[128][8];       // 16,384 B: 128 tokens x 64 K
    __shared__ int   smTok[128];        // 512 B
    __shared__ H11pLut<WT> lut;

    lut.init(tid);
    __syncthreads();

    const uint8_t* ex_base = resolve_ex_base(A, j, WT == kT_Q2_SOA);
    if (!ex_base) return;
    const int w_r = tid >> 1;           // 0..127
    const int w_h = tid & 1;            // 0..1 (32-weight half of BK=64)
    const int is_up = (w_r >= 64) ? 1 : 0;
    const int my_r  = m0 + (w_r & 63);

    H11pRowCache<WT, K_E> rc;
    if constexpr (WT == kT_Q2_SOA) {
        const uint8_t* mat = is_up ? (ex_base + A.q2_mat_bytes) : ex_base;
        constexpr int64_t cb = K_E >> 2;
        constexpr int64_t nb = K_E >> 6;
        rc.init(mat + (size_t)my_r * cb,
                (const uint16_t*)(mat + (size_t)K_FF * cb) + (size_t)my_r * nb);
    } else {
        const uint8_t* rptr = is_up
            ? (ex_base + A.ex_gb + (int64_t)my_r * A.ex_rbu)
            : (ex_base + (int64_t)my_r * A.ex_rbg);
        rc.init(rptr, nullptr);
    }

    const int s0 = A.eoff[j];
    constexpr int nks  = K_E >> 6;      // 40 (QFN) / 32 (35B)
    constexpr int k_u4 = K_E >> 3;      // 320 (QFN) / 256 (35B)

    const int x_c  = tid & 7;
    const int x_r0 = tid >> 3;          // 0..31
    const int x_r1 = x_r0 + 32;
    const int x_r2 = x_r0 + 64;
    const int x_r3 = x_r0 + 96;
    const int x_s0 = x_c ^ (x_r0 & 7);
    const int x_s1 = x_c ^ (x_r1 & 7);
    const int x_s2 = x_c ^ (x_r2 & 7);
    const int x_s3 = x_c ^ (x_r3 & 7);
    const uint4* xh_u4 = (const uint4*)xh;

    const int wr_g = w_m * 16 + l16;
    const int wr_u = 64 + wr_g;
    const int ws   = wr_g & 7;
    const int tb0  = w_n * 64;
    const int tr0  = tb0 + l16;
    const int tr1  = tb0 + 16 + l16;
    const int tr2  = tb0 + 32 + l16;
    const int tr3  = tb0 + 48 + l16;
    const int xs0  = tr0 & 7;
    const int xs1  = tr1 & 7;
    const int xs2  = tr2 & 7;
    const int xs3  = tr3 & 7;

    for (int s_base = 0; s_base < cnt; s_base += 128) {
        const int t_cnt = (cnt - s_base) < 128 ? (cnt - s_base) : 128;
        const int t_pad = (t_cnt + 15) & ~15;
        if (tid < t_cnt) smTok[tid] = A.etok[s0 + s_base + tid];
        __syncthreads();

        const int tok0 = (x_r0 < t_cnt) ? smTok[x_r0] : -1;
        const int tok1 = (x_r1 < t_cnt) ? smTok[x_r1] : -1;
        const int tok2 = (x_r2 < t_cnt) ? smTok[x_r2] : -1;
        const int tok3 = (x_r3 < t_cnt) ? smTok[x_r3] : -1;

        const int rem_n = t_cnt - tb0;
        const int ncol = (rem_n <= 0) ? 0 : ((rem_n >= 64) ? 4 : ((rem_n + 15) >> 4));

        v8f32 ag0 = {0,0,0,0,0,0,0,0}, ag1 = {0,0,0,0,0,0,0,0};
        v8f32 ag2 = {0,0,0,0,0,0,0,0}, ag3 = {0,0,0,0,0,0,0,0};
        v8f32 au0 = {0,0,0,0,0,0,0,0}, au1 = {0,0,0,0,0,0,0,0};
        v8f32 au2 = {0,0,0,0,0,0,0,0}, au3 = {0,0,0,0,0,0,0,0};

        for (int ks = 0; ks < nks; ++ks) {
            rc.load_and_store32(ks, w_r, w_h, lut, smW);
            const int kc = (ks << 3) + x_c;
            if (x_r0 < t_pad) smX[x_r0][x_s0] = (tok0 >= 0) ? xh_u4[(int64_t)tok0 * k_u4 + kc] : make_uint4(0,0,0,0);
            if (x_r1 < t_pad) smX[x_r1][x_s1] = (tok1 >= 0) ? xh_u4[(int64_t)tok1 * k_u4 + kc] : make_uint4(0,0,0,0);
            if (x_r2 < t_pad) smX[x_r2][x_s2] = (tok2 >= 0) ? xh_u4[(int64_t)tok2 * k_u4 + kc] : make_uint4(0,0,0,0);
            if (x_r3 < t_pad) smX[x_r3][x_s3] = (tok3 >= 0) ? xh_u4[(int64_t)tok3 * k_u4 + kc] : make_uint4(0,0,0,0);
            __syncthreads();

            if (ncol > 0) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int c0 = kk * 2;
                    const int c1 = kk * 2 + 1;
                    const v16f16 bg = u4x2(smW[wr_g][c0 ^ ws], smW[wr_g][c1 ^ ws]);
                    const v16f16 bu = u4x2(smW[wr_u][c0 ^ ws], smW[wr_u][c1 ^ ws]);
                    {
                        const v16f16 ax0 = u4x2(smX[tr0][c0 ^ xs0], smX[tr0][c1 ^ xs0]);
                        ag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bg, ag0);
                        au0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bu, au0);
                    }
                    if (ncol > 1) {
                        const v16f16 ax1 = u4x2(smX[tr1][c0 ^ xs1], smX[tr1][c1 ^ xs1]);
                        ag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bg, ag1);
                        au1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bu, au1);
                    }
                    if (ncol > 2) {
                        const v16f16 ax2 = u4x2(smX[tr2][c0 ^ xs2], smX[tr2][c1 ^ xs2]);
                        ag2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax2, bg, ag2);
                        au2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax2, bu, au2);
                    }
                    if (ncol > 3) {
                        const v16f16 ax3 = u4x2(smX[tr3][c0 ^ xs3], smX[tr3][c1 ^ xs3]);
                        ag3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax3, bg, ag3);
                        au3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax3, bu, au3);
                    }
                }
            }
            __syncthreads();
        }

        const int r = m0 + wr_g;
        auto emit = [&](int tb, const v8f32& g, const v8f32& u) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = tb + i * 2 + half;
                if (t < t_cnt) {
                    const int slot = s0 + s_base + t;
                    const float gv = g[i];
                    // Match tp2_fast_decode.hip:76 silu_f() exact ISA (`x * (1.0f / (1.0f + __expf(-x)))`)
                    const float hv = (gv * (1.0f / (1.0f + __expf(-gv)))) * u[i];
                    hb16[(int64_t)slot * K_FF + r] = (_Float16)fmaxf(-65000.f, fminf(65000.f, hv));
                }
            }
        };
        if (ncol > 0) emit(tb0,      ag0, au0);
        if (ncol > 1) emit(tb0 + 16, ag1, au1);
        if (ncol > 2) emit(tb0 + 32, ag2, au2);
        if (ncol > 3) emit(tb0 + 48, ag3, au3);
        __syncthreads();
    }
}

// ============================================================================
// 2. 128x128x64 Down + Int32 Fixed-Point Scatter-Add WMMA (`k_pfc_moe_down_h11p`)
//    Grid: (K_E / 128, n_experts), Block: 256 threads
// ============================================================================
template <int K_E, int K_FF, int WT>
__global__ void __launch_bounds__(256, 2)
k_pfc_moe_down_h11p(const H11pArgs A, const _Float16* __restrict__ hb16,
                    int32_t* __restrict__ routed32,
                    uint32_t* __restrict__ dbgmax = nullptr) {
    static_assert((K_E % 128) == 0 && (K_FF % 64) == 0, "h11p down requires 128/64-aligned dims");
    const int j = (int)blockIdx.y;
    const int cnt = A.ecnt[j];
    if (cnt == 0) return;

    const int m0   = (int)blockIdx.x * 128;
    const int tid  = (int)threadIdx.x;  // 0..255
    const int wid  = tid >> 5;          // 0..7
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid & 3;           // 0..3 -> +0,32,64,96 rows (2 M-tiles/warp)
    const int w_n  = wid >> 2;          // 0..1 -> +0,64 tokens

    __shared__ uint4 smW[128][8];       // 16,384 B
    __shared__ uint4 smH[128][8];       // 16,384 B
    __shared__ int   smTok[128];        // 512 B
    __shared__ float smWt[128];         // 512 B
    __shared__ H11pLut<WT> lut;

    lut.init(tid);
    __syncthreads();

    const uint8_t* ex_base = resolve_ex_base(A, j, WT == kT_Q2_SOA);
    if (!ex_base) return;
    const int w_r  = tid >> 1;          // 0..127
    const int w_h  = tid & 1;           // 0..1
    const int my_r = m0 + w_r;

    H11pRowCache<WT, K_FF> rc;
    if constexpr (WT == kT_Q2_SOA) {
        const uint8_t* mat = ex_base + 2 * A.q2_mat_bytes;
        constexpr int64_t cb = K_FF >> 2;
        constexpr int64_t nb = K_FF >> 6;
        rc.init(mat + (size_t)my_r * cb,
                (const uint16_t*)(mat + (size_t)K_E * cb) + (size_t)my_r * nb);
    } else {
        const uint8_t* exd = ex_base + A.ex_gb + A.ex_ub;
        rc.init(exd + (int64_t)my_r * A.ex_rbd, nullptr);
    }

    const int s0 = A.eoff[j];
    constexpr int nks  = K_FF >> 6;     // 10 (QFN) / 8 (35B)
    constexpr int k_u4 = K_FF >> 3;     // 80 (QFN) / 64 (35B)

    const int h_c  = tid & 7;
    const int h_r0 = tid >> 3;          // 0..31
    const int h_r1 = h_r0 + 32;
    const int h_r2 = h_r0 + 64;
    const int h_r3 = h_r0 + 96;
    const int h_s0 = h_c ^ (h_r0 & 7);
    const int h_s1 = h_c ^ (h_r1 & 7);
    const int h_s2 = h_c ^ (h_r2 & 7);
    const int h_s3 = h_c ^ (h_r3 & 7);
    const uint4* hb_u4 = (const uint4*)hb16;

    const int wr0 = w_m * 32 + l16;
    const int wr1 = wr0 + 16;
    const int ws  = wr0 & 7;
    const int tb0 = w_n * 64;
    const int tr0 = tb0 + l16;
    const int tr1 = tb0 + 16 + l16;
    const int tr2 = tb0 + 32 + l16;
    const int tr3 = tb0 + 48 + l16;
    const int hs0 = tr0 & 7;
    const int hs1 = tr1 & 7;
    const int hs2 = tr2 & 7;
    const int hs3 = tr3 & 7;

    for (int s_base = 0; s_base < cnt; s_base += 128) {
        const int t_cnt = (cnt - s_base) < 128 ? (cnt - s_base) : 128;
        const int t_pad = (t_cnt + 15) & ~15;
        if (tid < t_cnt) {
            smTok[tid] = A.etok[s0 + s_base + tid];
            smWt[tid]  = A.ew[s0 + s_base + tid];
        }
        __syncthreads();

        const int rem_n = t_cnt - tb0;
        const int ncol = (rem_n <= 0) ? 0 : ((rem_n >= 64) ? 4 : ((rem_n + 15) >> 4));

        v8f32 a0_0 = {0,0,0,0,0,0,0,0}, a0_1 = {0,0,0,0,0,0,0,0};
        v8f32 a0_2 = {0,0,0,0,0,0,0,0}, a0_3 = {0,0,0,0,0,0,0,0};
        v8f32 a1_0 = {0,0,0,0,0,0,0,0}, a1_1 = {0,0,0,0,0,0,0,0};
        v8f32 a1_2 = {0,0,0,0,0,0,0,0}, a1_3 = {0,0,0,0,0,0,0,0};

        for (int ks = 0; ks < nks; ++ks) {
            rc.load_and_store32(ks, w_r, w_h, lut, smW);
            const int kc = (ks << 3) + h_c;
            if (h_r0 < t_pad) smH[h_r0][h_s0] = (h_r0 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r0) * k_u4 + kc] : make_uint4(0,0,0,0);
            if (h_r1 < t_pad) smH[h_r1][h_s1] = (h_r1 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r1) * k_u4 + kc] : make_uint4(0,0,0,0);
            if (h_r2 < t_pad) smH[h_r2][h_s2] = (h_r2 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r2) * k_u4 + kc] : make_uint4(0,0,0,0);
            if (h_r3 < t_pad) smH[h_r3][h_s3] = (h_r3 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r3) * k_u4 + kc] : make_uint4(0,0,0,0);
            __syncthreads();

            if (ncol > 0) {
#pragma unroll
                for (int kk = 0; kk < 4; ++kk) {
                    const int c0 = kk * 2;
                    const int c1 = kk * 2 + 1;
                    const v16f16 bd0 = u4x2(smW[wr0][c0 ^ ws], smW[wr0][c1 ^ ws]);
                    const v16f16 bd1 = u4x2(smW[wr1][c0 ^ ws], smW[wr1][c1 ^ ws]);
                    {
                        const v16f16 ah0 = u4x2(smH[tr0][c0 ^ hs0], smH[tr0][c1 ^ hs0]);
                        a0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, bd0, a0_0);
                        a1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, bd1, a1_0);
                    }
                    if (ncol > 1) {
                        const v16f16 ah1 = u4x2(smH[tr1][c0 ^ hs1], smH[tr1][c1 ^ hs1]);
                        a0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, bd0, a0_1);
                        a1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, bd1, a1_1);
                    }
                    if (ncol > 2) {
                        const v16f16 ah2 = u4x2(smH[tr2][c0 ^ hs2], smH[tr2][c1 ^ hs2]);
                        a0_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah2, bd0, a0_2);
                        a1_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah2, bd1, a1_2);
                    }
                    if (ncol > 3) {
                        const v16f16 ah3 = u4x2(smH[tr3][c0 ^ hs3], smH[tr3][c1 ^ hs3]);
                        a0_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah3, bd0, a0_3);
                        a1_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah3, bd1, a1_3);
                    }
                }
            }
            __syncthreads();
        }

        const int r0 = m0 + wr0;
        const int r1 = m0 + wr1;
        auto emit = [&](int tb, const v8f32& v0, const v8f32& v1) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = tb + i * 2 + half;
                if (t < t_cnt) {
                    const int tok = smTok[t];
                    const float wt = smWt[t];
                    const float pv0 = wt * v0[i];
                    const float pv1 = wt * v1[i];
                    if (dbgmax) {
                        atomicMax(&dbgmax[0], __float_as_uint(fabsf(pv0)));
                        atomicMax(&dbgmax[0], __float_as_uint(fabsf(pv1)));
                    }
                    const float c0 = fmaxf(-1600.0f, fminf(1600.0f, pv0));
                    const float c1 = fmaxf(-1600.0f, fminf(1600.0f, pv1));
                    atomicAdd(&routed32[(int64_t)tok * K_E + r0], __float2int_rn(c0 * kRoutedScale));
                    atomicAdd(&routed32[(int64_t)tok * K_E + r1], __float2int_rn(c1 * kRoutedScale));
                }
            }
        };
        if (ncol > 0) emit(tb0,      a0_0, a1_0);
        if (ncol > 1) emit(tb0 + 16, a0_1, a1_1);
        if (ncol > 2) emit(tb0 + 32, a0_2, a1_2);
        if (ncol > 3) emit(tb0 + 48, a0_3, a1_3);
        __syncthreads();
    }
}

// ============================================================================
// Runtime Dispatch Helpers (returns true if handled; false -> fallback to v4)
// ============================================================================
template <int K_E, int K_FF>
static inline bool launch_gu_h11p(int wt, const H11pArgs& A, int n_exp,
                                  const __half* xh, _Float16* hb16, hipStream_t s) {
    const dim3 grd(K_FF / 64, (unsigned)n_exp);
    switch (wt) {
        case kT_Q2_SOA:
            k_pfc_moe_gu_h11p<K_E, K_FF, kT_Q2_SOA><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
        case (int)gx::kT_Q2_0:
            k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_Q2_0><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
        case (int)gx::kT_IQ4_NL:
            k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_IQ4_NL><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
        case (int)gx::kT_Q5_0:
            k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_Q5_0><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
        case (int)gx::kT_Q5_1:
            k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_Q5_1><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
        case (int)gx::kT_Q4_0:
            k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_Q4_0><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
        case (int)gx::kT_Q8_0:
            k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_Q8_0><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
        default: break;
    }
    if constexpr ((K_E % 256) == 0) {
        switch (wt) {
            case (int)gx::kT_IQ3_S:
                k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_IQ3_S><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
            case (int)gx::kT_IQ3_XXS:
                k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_IQ3_XXS><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
            case (int)gx::kT_IQ2_S:
                k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_IQ2_S><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
            case (int)gx::kT_IQ4_XS:
                k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_IQ4_XS><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
            case (int)gx::kT_Q4_K:
                k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_Q4_K><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
            case (int)gx::kT_Q5_K:
                k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_Q5_K><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
            case (int)gx::kT_Q6_K:
                k_pfc_moe_gu_h11p<K_E, K_FF, (int)gx::kT_Q6_K><<<grd, 256, 0, s>>>(A, xh, hb16); return true;
            default: break;
        }
    }
    return false;
}

template <int K_E, int K_FF>
static inline bool launch_down_h11p(int wt, const H11pArgs& A, int n_exp,
                                    const _Float16* hb16, int32_t* routed32,
                                    uint32_t* dbgmax, hipStream_t s) {
    const dim3 grd(K_E / 128, (unsigned)n_exp);
    switch (wt) {
        case kT_Q2_SOA:
            k_pfc_moe_down_h11p<K_E, K_FF, kT_Q2_SOA><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_Q2_0:
            k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_Q2_0><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_IQ4_NL:
            k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_IQ4_NL><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_Q5_0:
            k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_Q5_0><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_Q5_1:
            k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_Q5_1><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_Q4_0:
            k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_Q4_0><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_Q8_0:
            k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_Q8_0><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
        default: break;
    }
    if constexpr ((K_FF % 256) == 0) {
        switch (wt) {
            case (int)gx::kT_IQ3_S:
                k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_IQ3_S><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_IQ3_XXS:
                k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_IQ3_XXS><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_IQ2_S:
                k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_IQ2_S><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_IQ4_XS:
                k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_IQ4_XS><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_Q4_K:
                k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_Q4_K><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_Q5_K:
                k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_Q5_K><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_Q6_K:
                k_pfc_moe_down_h11p<K_E, K_FF, (int)gx::kT_Q6_K><<<grd, 256, 0, s>>>(A, hb16, routed32, dbgmax); return true;
            default: break;
        }
    }
    return false;
}

}  // namespace gx_h11p
