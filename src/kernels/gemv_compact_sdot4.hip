// src/kernels/gemv_compact_sdot4.hip -- §44.32 Lossless Compact Native-Format sdot4 GEMV
//
// Extends I8Mat::dm16 (0/1=I8SoA, 2=N4SoA, 3=Q2SoA) with three 100%-weight-lossless compact
// SoA layouts decoded directly into hardware v_dot4_i32_i8 (sdot4) against standard BlockQ8_1:
//   dm16 == 4: IQ4SoA  (IQ4_XS / IQ4_NL, 0.5625 B/w) -- AMD v_perm_b32 16-entry register LUT
//   dm16 == 5: Q5KSoA  (Q5_K,            0.7500 B/w) -- planar qh bit-assembly + half2 (d, m)
//   dm16 == 6: Q6KSoA  (Q6_K,            0.8750 B/w) -- planar uint2 qh + half2 (d0, d1)
//
// Every format uses exact 32-lane warp striping (b = lane; b < nb; b += 32) so T=1 direct-L1
// (producer-fused BlockQ8_1) and T=2..8 batched LDS kernels are 0-ULP BIT-IDENTICAL.
// Also provides host packers with automatic f16 scale-range guards (falling back cleanly to
// I8SoA if any tensor has denormal/overflow scales) and an f32 dequantizer for chunked prefill.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/gemv_i8soa_sdot4.hip"
#include "kernels/kacq_s50.cuh"

namespace gx {
static inline int s2_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_S2_MASK");
        return e ? std::atoi(e) : 3;   // 44.34: bit 2 (2-barrier sdot4 HC) is opt-in (T=1 slower)  // bit0=compact(4,5,6), bit1=producer-fused L1 Q8_1, bit2=batched compact
    }();
    return v;
}
// §44.33 bit0 = f16-subnormal compact unlock (all IQ4_XS dense/shared), bit1 = producer-folded AR.
static inline int s3_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_S3_MASK");
        return e ? std::atoi(e) : 3;
    }();
    return v;
}
// §44.34 bit0 = Q3KSoA (dm16=7) + Q5_0 -> Q5KSoA, bit1 = local-fence 4-group AR epilogue,
// bit2 = 2-barrier uint4+sdot4 Q8 HC read (T=1 k_hc_read_q8_sdot4 + T=2..8 batched).
static inline int s4_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_S4_MASK");
        return e ? std::atoi(e) : 3;   // 44.34: bit 2 (2-barrier sdot4 HC) is opt-in (T=1 slower)
    }();
    return v;
}
// 44.40: T=2..8 verify-window safety bits. bit0 = zero shared-expert T=1 fallback + fused
// router tail/uniq (proven 0-ULP, -18 % on a window), bit1 = batched QSA indexer + single-launch
// split attention (no D2D copies), bit2 = captured MTP step/front graphs + 36L GDN rollback/snap.
static inline int s5_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_S5_MASK");
        return e ? std::atoi(e) : 1;   // 44.40: bit 0 shipped; bits 1/2 not wired yet
    }();
    return v;
}
}  // namespace gx

namespace gxi {

// ------------------------------------------------------------------ layout geometry (__host__ __device__)
GX_HD inline size_t cmp_align256(size_t n) { return (n + 255u) & ~(size_t)255u; }

GX_HD inline size_t compact_codes_bytes(int64_t M, int64_t K) {
    return cmp_align256((size_t)M * (size_t)(K >> 1));
}
GX_HD inline size_t iq4xs_sc_bytes(int64_t M, int64_t K) {
    return cmp_align256((size_t)M * (size_t)(K >> 5));
}
GX_HD inline size_t iq4xs_exact_bytes(int64_t M, int64_t K) {
    return compact_codes_bytes(M, K) + iq4xs_sc_bytes(M, K) + 2u * (size_t)M * (size_t)(K >> 8);
}
GX_HD inline size_t iq4nl_exact_bytes(int64_t M, int64_t K) {
    return compact_codes_bytes(M, K) + 2u * (size_t)M * (size_t)(K >> 5);
}
GX_HD inline size_t q5k_qh_bytes(int64_t M, int64_t K) {
    return cmp_align256(4u * (size_t)M * (size_t)(K >> 5));
}
GX_HD inline size_t q5k_scm_bytes(int64_t M, int64_t K) {
    return cmp_align256(2u * (size_t)M * (size_t)(K >> 5));
}
GX_HD inline size_t q5k_exact_bytes(int64_t M, int64_t K) {
    return compact_codes_bytes(M, K) + q5k_qh_bytes(M, K) + q5k_scm_bytes(M, K) +
           4u * (size_t)M * (size_t)(K >> 8);
}
// Q4KSoA (dm16 == 12): 100% weight-lossless Q4_K compact SoA = Q5KSoA without qh!
// Layout: ql[M][K/2] + u16 scm[M*K/32] + half2 ddmin[M*K/256] = 148 B / 256 = 0.578125 B/w (-23% vs N4SoA!).
GX_HD inline size_t q4k_exact_bytes(int64_t M, int64_t K) {
    return compact_codes_bytes(M, K) + q5k_scm_bytes(M, K) +
           4u * (size_t)M * (size_t)(K >> 8);
}
GX_HD inline size_t q50_exact_bytes(int64_t M, int64_t K) {
    return compact_codes_bytes(M, K) + q5k_qh_bytes(M, K) + 2u * (size_t)M * (size_t)(K >> 5);
}
GX_HD inline size_t nvfp4_dm11_exact_bytes(int64_t M, int64_t K) {
    return compact_codes_bytes(M, K) + 16u + (size_t)M * (size_t)(K >> 4);
}
GX_HD inline size_t q6ksoa_qh_bytes(int64_t M, int64_t K) {
    return cmp_align256(8u * (size_t)M * (size_t)(K >> 5));
}
GX_HD inline size_t q6k_sc_bytes(int64_t M, int64_t K) {
    return cmp_align256(2u * (size_t)M * (size_t)(K >> 5));
}
GX_HD inline size_t q6k_exact_bytes(int64_t M, int64_t K) {
    return compact_codes_bytes(M, K) + q6ksoa_qh_bytes(M, K) + q6k_sc_bytes(M, K) +
           2u * (size_t)M * (size_t)(K >> 8);
}
GX_HD inline size_t q3ksoa_bytes(int64_t M, int64_t K) {
    return (size_t)M * (size_t)(K >> 1);  // 16 B (1 uint4) per 32 weights = 0.50 B/w
}


// §50.1: Q8H16 (dm16 == 10): lossless int8[M*K] + native fp16 d[M*K/32] (34 B/32 vs 40 B/32 I8SoA).
inline bool q8h16_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_Q8H16");
        return !(e && e[0] == '0');
    }();
    return on;
}
using cmp_u32x4_t = unsigned int __attribute__((ext_vector_type(4)));
__device__ __forceinline__ uint4 cmp_ld_nt_u4(const void* p) {
    const cmp_u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const cmp_u32x4_t*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}
__device__ __forceinline__ uint16_t cmp_ld_nt_u16(const uint16_t* p) {
    return __builtin_nontemporal_load(p);
}

inline bool q4ksoa_enabled() {
    static const bool on = []() {
        const char* e = std::getenv("GX_Q4KSOA");
        return !(e && e[0] == '0');
    }();
    return on;
}

inline bool compact_type_ok(uint32_t type) {
    if (type == gx::kT_Q8_0 && q8h16_enabled()) return true;
#if GX_ACTIVE_IS_GLIMMER15
    if (type == gx::kT_Q4_K && q4ksoa_enabled()) return true;
#endif
    if (type == gx::kT_IQ4_XS || type == gx::kT_IQ4_NL || type == gx::kT_Q5_K ||
        type == gx::kT_Q6_K || type == gx::kT_NVFP4)
        return true;
    if ((gx::s4_mask() & 1) && (type == gx::kT_Q3_K || type == gx::kT_Q5_0)) return true;
    return false;
}

// ------------------------------------------------------------------ device primitives
__device__ __forceinline__ float cmp_h2f(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}
__device__ __forceinline__ float2 cmp_h22f2(uint32_t u) {
    return __half22float2(*reinterpret_cast<const __half2*>(&u));
}

// 0-ULP bit-identical to ibq_make / ibq_make_warp, taking value directly from a register (for
// producer-fused emission in k_hc_read_q_fused, k_gdn_ssm_fused_t2, k_qsa_attn_*_comb).
__device__ __forceinline__ void ibq_make_reg_warp(float x, BlockQ8_1* __restrict__ o, int lane) {
    float amax = fabsf(x);
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) amax = fmaxf(amax, __shfl_xor(amax, off));
    const float d = amax / 127.0f;
    const float inv = (d != 0.0f) ? (1.0f / d) : 0.0f;
    int q = (int)rintf(x * inv);
    q = q < -127 ? -127 : (q > 127 ? 127 : q);
    o->qs[lane] = (int8_t)q;
    int qs = q;
    qs += __shfl_down(qs, 8);
    qs += __shfl_down(qs, 4);
    qs += __shfl_down(qs, 2);
    qs += __shfl_down(qs, 1);
    if (lane == 0) {
        o->d = d;
        o->sy0 = (float)qs;
        o->pad_ = 0.0f;
    }
    if (lane == 16) {
        o->sy1 = (float)qs;
    }
}

// AMD RDNA3 16-entry register LUT for kvalues_iq4nl via v_perm_b32 (zero memory loads).
// kvalues_iq4nl[16] = {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113}
__device__ __forceinline__ uint32_t iq4nl_lut4_perm(uint32_t idx4) {
    constexpr uint32_t kT0 = 0xbfad9881u;
    constexpr uint32_t kT1 = 0xf6eaddcfu;
    constexpr uint32_t kT2 = 0x26190d01u;
    constexpr uint32_t kT3 = 0x71594535u;
    const uint32_t s = idx4 & 0x07070707u;
    const uint32_t lo = __builtin_amdgcn_perm(kT1, kT0, s);
    const uint32_t hi = __builtin_amdgcn_perm(kT3, kT2, s);
    const uint32_t m = __builtin_amdgcn_perm(0xFFFFFFFFu, 0u, (idx4 & 0x08080808u) >> 1);
    return (hi & m) | (lo & ~m);
}

// Decode 32 weights of one compact block into 8 int8x4 dwords w[0..7] (0..15 in w[0..3], 16..31 in w[4..7]).
__device__ __forceinline__ void decode_iq4_32(uint4 v, int w[8]) {
    w[0] = (int)iq4nl_lut4_perm(v.x & 0x0f0f0f0fu);
    w[1] = (int)iq4nl_lut4_perm(v.y & 0x0f0f0f0fu);
    w[2] = (int)iq4nl_lut4_perm(v.z & 0x0f0f0f0fu);
    w[3] = (int)iq4nl_lut4_perm(v.w & 0x0f0f0f0fu);
    w[4] = (int)iq4nl_lut4_perm((v.x >> 4) & 0x0f0f0f0fu);
    w[5] = (int)iq4nl_lut4_perm((v.y >> 4) & 0x0f0f0f0fu);
    w[6] = (int)iq4nl_lut4_perm((v.z >> 4) & 0x0f0f0f0fu);
    w[7] = (int)iq4nl_lut4_perm((v.w >> 4) & 0x0f0f0f0fu);
}

__device__ __forceinline__ void decode_q5k_32(uint4 v, uint32_t qh, int w[8]) {
    w[0] = (int)((v.x & 0x0f0f0f0fu) | ((qh << 4) & 0x10101010u));
    w[1] = (int)((v.y & 0x0f0f0f0fu) | ((qh << 3) & 0x10101010u));
    w[2] = (int)((v.z & 0x0f0f0f0fu) | ((qh << 2) & 0x10101010u));
    w[3] = (int)((v.w & 0x0f0f0f0fu) | ((qh << 1) & 0x10101010u));
    w[4] = (int)(((v.x >> 4) & 0x0f0f0f0fu) | (qh & 0x10101010u));
    w[5] = (int)(((v.y >> 4) & 0x0f0f0f0fu) | ((qh >> 1) & 0x10101010u));
    w[6] = (int)(((v.z >> 4) & 0x0f0f0f0fu) | ((qh >> 2) & 0x10101010u));
    w[7] = (int)(((v.w >> 4) & 0x0f0f0f0fu) | ((qh >> 3) & 0x10101010u));
}

__device__ __forceinline__ void decode_q6k_32(uint4 v, uint2 qh, int w[8]) {
    w[0] = (int)((v.x & 0x0f0f0f0fu) | ((qh.x << 4) & 0x30303030u));
    w[1] = (int)((v.y & 0x0f0f0f0fu) | ((qh.x << 2) & 0x30303030u));
    w[2] = (int)((v.z & 0x0f0f0f0fu) | (qh.x & 0x30303030u));
    w[3] = (int)((v.w & 0x0f0f0f0fu) | ((qh.x >> 2) & 0x30303030u));
    w[4] = (int)(((v.x >> 4) & 0x0f0f0f0fu) | ((qh.y << 4) & 0x30303030u));
    w[5] = (int)(((v.y >> 4) & 0x0f0f0f0fu) | ((qh.y << 2) & 0x30303030u));
    w[6] = (int)(((v.z >> 4) & 0x0f0f0f0fu) | (qh.y & 0x30303030u));
    w[7] = (int)(((v.w >> 4) & 0x0f0f0f0fu) | ((qh.y >> 2) & 0x30303030u));
}

// §44.34: Q3KSoA block = {ql0, ql1, qh_planar, half2(d0,d1)}; 32 weights, value = d*(u-4), u in 0..7.
__device__ __forceinline__ void decode_q3k_32(uint4 blk, int w[8]) {
    w[0] = (int)((blk.x & 0x03030303u) | ((blk.z << 2) & 0x04040404u));
    w[1] = (int)(((blk.x >> 2) & 0x03030303u) | ((blk.z << 1) & 0x04040404u));
    w[2] = (int)(((blk.x >> 4) & 0x03030303u) | (blk.z & 0x04040404u));
    w[3] = (int)(((blk.x >> 6) & 0x03030303u) | ((blk.z >> 1) & 0x04040404u));
    w[4] = (int)((blk.y & 0x03030303u) | ((blk.z >> 2) & 0x04040404u));
    w[5] = (int)(((blk.y >> 2) & 0x03030303u) | ((blk.z >> 3) & 0x04040404u));
    w[6] = (int)(((blk.y >> 4) & 0x03030303u) | ((blk.z >> 4) & 0x04040404u));
    w[7] = (int)(((blk.y >> 6) & 0x03030303u) | ((blk.z >> 5) & 0x04040404u));
}

// Single-row 32-lane warp dot for dm16 in {4, 5, 6} (0-ULP identical to batched kernels).
__device__ __forceinline__ float compact_row_dot_32(int dm16, const void* __restrict__ Wq,
                                                    const void* __restrict__ Wdm,
                                                    const BlockQ8_1* __restrict__ bq,
                                                    int64_t row, int64_t M, int64_t K, int lane) {
    const int64_t nb = K >> 5;
    const int64_t nsb = K >> 8;
    float acc = 0.0f;
    if (dm16 == 10) {
        // §50.1 Q8H16: int8[M*K] + native fp16 d[M*nb] (34 B/32), hoisted 4-way split-load NT.
        const int64_t ng = K >> 4;
        const int8_t* wr = (const int8_t*)Wq + row * K;
        const uint16_t* dr = (const uint16_t*)Wdm + row * nb;
        const int off = (lane & 1) << 4;
        const int swz = (K == 2048) ? (((int)(row >> 3) & 3) << 5) : 0;
        int64_t g = lane;
        for (; g + 96 < ng; g += 128) {
            const int64_t g0 = (K == 2048) ? ((g +  0 + swz) & 127) : (g +  0);
            const int64_t g1 = (K == 2048) ? ((g + 32 + swz) & 127) : (g + 32);
            const int64_t g2 = (K == 2048) ? ((g + 64 + swz) & 127) : (g + 64);
            const int64_t g3 = (K == 2048) ? ((g + 96 + swz) & 127) : (g + 96);
            const uint4 w0 = cmp_ld_nt_u4(wr + (g0 << 4));
            const uint4 w1 = cmp_ld_nt_u4(wr + (g1 << 4));
            const uint4 w2 = cmp_ld_nt_u4(wr + (g2 << 4));
            const uint4 w3 = cmp_ld_nt_u4(wr + (g3 << 4));
            const uint16_t d0 = dr[g0 >> 1];
            const uint16_t d1 = dr[g1 >> 1];
            const uint16_t d2 = dr[g2 >> 1];
            const uint16_t d3 = dr[g3 >> 1];
            const auto step = [&](const uint4& w, uint16_t dh, int64_t gi) {
                const BlockQ8_1& bk = bq[gi >> 1];
                const uint4 qx = *(const uint4*)(bk.qs + off);
                int a = sdot4((int)w.x, (int)qx.x, 0);
                a = sdot4((int)w.y, (int)qx.y, a);
                a = sdot4((int)w.z, (int)qx.z, a);
                a = sdot4((int)w.w, (int)qx.w, a);
                acc = fmaf(cmp_h2f(dh) * bk.d, (float)a, acc);
            };
            step(w0, d0, g0); step(w1, d1, g1); step(w2, d2, g2); step(w3, d3, g3);
        }
        for (; g < ng; g += 32) {
            const uint4 w = cmp_ld_nt_u4(wr + (g << 4));
            const uint16_t dh = dr[g >> 1];
            const BlockQ8_1& bk = bq[g >> 1];
            const uint4 qx = *(const uint4*)(bk.qs + off);
            int a = sdot4((int)w.x, (int)qx.x, 0);
            a = sdot4((int)w.y, (int)qx.y, a);
            a = sdot4((int)w.z, (int)qx.z, a);
            a = sdot4((int)w.w, (int)qx.w, a);
            acc = fmaf(cmp_h2f(dh) * bk.d, (float)a, acc);
        }
        return warp_red(acc);
    }
    const uint8_t* wrow = (const uint8_t*)Wq + row * (K >> 1);
    if (dm16 == 4) {
        // Exact IQ4_XS: ql + int8 sc[M*nb] + native f16 d_sb[M*nsb]
        const int8_t* sc_row = (const int8_t*)Wdm + row * nb;
        const uint16_t* d_row =
            (const uint16_t*)((const uint8_t*)Wdm + iq4xs_sc_bytes(M, K)) + row * nsb;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 v = *(const uint4*)(wrow + (b << 4));
            const BlockQ8_1& bk = bq[b];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int w[8];
            decode_iq4_32(v, w);
            int a = sdot4(w[0], (int)qx0.x, 0);
            a = sdot4(w[1], (int)qx0.y, a);
            a = sdot4(w[2], (int)qx0.z, a);
            a = sdot4(w[3], (int)qx0.w, a);
            a = sdot4(w[4], (int)qx1.x, a);
            a = sdot4(w[5], (int)qx1.y, a);
            a = sdot4(w[6], (int)qx1.z, a);
            a = sdot4(w[7], (int)qx1.w, a);
            const float dl = cmp_h2f(d_row[b >> 3]) * (float)sc_row[b];
            acc = fmaf(dl * bk.d, (float)a, acc);
        }
    } else if (dm16 == 8) {
        // Exact IQ4_NL: ql + native f16 d[M*nb]
        const uint16_t* d_row = (const uint16_t*)Wdm + row * nb;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 v = *(const uint4*)(wrow + (b << 4));
            const BlockQ8_1& bk = bq[b];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int w[8];
            decode_iq4_32(v, w);
            int a = sdot4(w[0], (int)qx0.x, 0);
            a = sdot4(w[1], (int)qx0.y, a);
            a = sdot4(w[2], (int)qx0.z, a);
            a = sdot4(w[3], (int)qx0.w, a);
            a = sdot4(w[4], (int)qx1.x, a);
            a = sdot4(w[5], (int)qx1.y, a);
            a = sdot4(w[6], (int)qx1.z, a);
            a = sdot4(w[7], (int)qx1.w, a);
            acc = fmaf(cmp_h2f(d_row[b]) * bk.d, (float)a, acc);
        }
    } else if (dm16 == 5) {
        // Exact Q5_K: ql + u32 qh[M*nb] + u16 scm[M*nb] + native half2 ddmin[M*nsb]
        const uint32_t* qh_row = (const uint32_t*)Wdm + row * nb;
        const uint16_t* scm_row =
            (const uint16_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K)) + row * nb;
        const uint32_t* dd_row =
            (const uint32_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K) + q5k_scm_bytes(M, K)) +
            row * nsb;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 v = *(const uint4*)(wrow + (b << 4));
            const uint32_t qh = qh_row[b];
            const uint16_t scm = scm_row[b];
            const BlockQ8_1& bk = bq[b];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int w[8];
            decode_q5k_32(v, qh, w);
            int a = sdot4(w[0], (int)qx0.x, 0);
            a = sdot4(w[1], (int)qx0.y, a);
            a = sdot4(w[2], (int)qx0.z, a);
            a = sdot4(w[3], (int)qx0.w, a);
            a = sdot4(w[4], (int)qx1.x, a);
            a = sdot4(w[5], (int)qx1.y, a);
            a = sdot4(w[6], (int)qx1.z, a);
            a = sdot4(w[7], (int)qx1.w, a);
            const float2 dd = cmp_h22f2(dd_row[b >> 3]);
            const float d1 = dd.x * (float)(scm & 0xFFu);
            const float m1 = dd.y * (float)(scm >> 8);
            acc = fmaf(d1 * bk.d, (float)a, acc) - m1 * (bk.d * (bk.sy0 + bk.sy1));
        }
    } else if (dm16 == 12) {
        // Exact Q4KSoA (148 B / 256): NT-streamed ql[M][K/2] + L1/L2-cached u16 scm[M*nb] + half2 ddmin[M*nsb]
        const uint16_t* scm_row = (const uint16_t*)Wdm + row * nb;
        const uint32_t* dd_row =
            (const uint32_t*)((const uint8_t*)Wdm + q5k_scm_bytes(M, K)) + row * nsb;
        auto q4k_step = [&](const uint4& v, int64_t bi) {
            const uint16_t scm = scm_row[bi];
            const BlockQ8_1& bk = bq[bi];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int a = sdot4((int)(v.x & 0x0f0f0f0fu), (int)qx0.x, 0);
            a = sdot4((int)(v.y & 0x0f0f0f0fu), (int)qx0.y, a);
            a = sdot4((int)(v.z & 0x0f0f0f0fu), (int)qx0.z, a);
            a = sdot4((int)(v.w & 0x0f0f0f0fu), (int)qx0.w, a);
            a = sdot4((int)((v.x >> 4) & 0x0f0f0f0fu), (int)qx1.x, a);
            a = sdot4((int)((v.y >> 4) & 0x0f0f0f0fu), (int)qx1.y, a);
            a = sdot4((int)((v.z >> 4) & 0x0f0f0f0fu), (int)qx1.z, a);
            a = sdot4((int)((v.w >> 4) & 0x0f0f0f0fu), (int)qx1.w, a);
            const float2 dd = cmp_h22f2(dd_row[bi >> 3]);
            const float d1 = dd.x * (float)(scm & 0xFFu);
            const float m1 = dd.y * (float)(scm >> 8);
            const float t = fmaf(d1 * bk.d, (float)a, acc);
            acc = fmaf(-m1, bk.d * (bk.sy0 + bk.sy1), t);
        };
        int64_t b = lane;
        for (; b + 96 < nb; b += 128) {
            const uint4 v0 = cmp_ld_nt_u4(wrow + ((b +  0) << 4));
            const uint4 v1 = cmp_ld_nt_u4(wrow + ((b + 32) << 4));
            const uint4 v2 = cmp_ld_nt_u4(wrow + ((b + 64) << 4));
            const uint4 v3 = cmp_ld_nt_u4(wrow + ((b + 96) << 4));
            q4k_step(v0, b +  0);
            q4k_step(v1, b + 32);
            q4k_step(v2, b + 64);
            q4k_step(v3, b + 96);
        }
        for (; b < nb; b += 32) {
            q4k_step(cmp_ld_nt_u4(wrow + (b << 4)), b);
        }
    } else if (dm16 == 9) {
        // Exact Q5_0: ql + u32 qh[M*nb] + native f16 d[M*nb]
        const uint32_t* qh_row = (const uint32_t*)Wdm + row * nb;
        const uint16_t* d_row =
            (const uint16_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K)) + row * nb;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 v = *(const uint4*)(wrow + (b << 4));
            const uint32_t qh = qh_row[b];
            const BlockQ8_1& bk = bq[b];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int w[8];
            decode_q5k_32(v, qh, w);
            int a = sdot4(w[0], (int)qx0.x, 0);
            a = sdot4(w[1], (int)qx0.y, a);
            a = sdot4(w[2], (int)qx0.z, a);
            a = sdot4(w[3], (int)qx0.w, a);
            a = sdot4(w[4], (int)qx1.x, a);
            a = sdot4(w[5], (int)qx1.y, a);
            a = sdot4(w[6], (int)qx1.z, a);
            a = sdot4(w[7], (int)qx1.w, a);
            const float d1 = cmp_h2f(d_row[b]);
            acc = fmaf(d1 * bk.d, (float)a - 16.0f * (bk.sy0 + bk.sy1), acc);
        }
    } else if (dm16 == 7) {
        // Exact Q3_K (1 uint4 / 32 w): blk.w = native d_all_h | (s0 << 16) | (s1 << 24)
        const uint4* brow = (const uint4*)Wq + row * nb;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 blk = brow[b];
            const BlockQ8_1& bk = bq[b];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int w[8];
            decode_q3k_32(blk, w);
            int a0 = sdot4(w[0], (int)qx0.x, 0);
            a0 = sdot4(w[1], (int)qx0.y, a0);
            a0 = sdot4(w[2], (int)qx0.z, a0);
            a0 = sdot4(w[3], (int)qx0.w, a0);
            int a1 = sdot4(w[4], (int)qx1.x, 0);
            a1 = sdot4(w[5], (int)qx1.y, a1);
            a1 = sdot4(w[6], (int)qx1.z, a1);
            a1 = sdot4(w[7], (int)qx1.w, a1);
            const float d_all = cmp_h2f((uint16_t)(blk.w & 0xFFFFu));
            const float dsx = d_all * (float)(int8_t)((blk.w >> 16) & 0xFFu);
            const float dsy = d_all * (float)(int8_t)((blk.w >> 24) & 0xFFu);
            acc = fmaf(dsx * bk.d, (float)a0 - 4.0f * bk.sy0, acc);
            acc = fmaf(dsy * bk.d, (float)a1 - 4.0f * bk.sy1, acc);
        }
    } else {
        // dm16 == 6: Exact Q6_K: ql + u2 qh[M*nb] + u16 sc2[M*nb] + native f16 d_sb[M*nsb]
        const uint2* qh_row = (const uint2*)Wdm + row * nb;
        const uint16_t* sc_row =
            (const uint16_t*)((const uint8_t*)Wdm + q6ksoa_qh_bytes(M, K)) + row * nb;
        const uint16_t* d_row =
            (const uint16_t*)((const uint8_t*)Wdm + q6ksoa_qh_bytes(M, K) + q6k_sc_bytes(M, K)) +
            row * nsb;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 v = *(const uint4*)(wrow + (b << 4));
            const uint2 qh = qh_row[b];
            const uint16_t sc2 = sc_row[b];
            const BlockQ8_1& bk = bq[b];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);
            int w[8];
            decode_q6k_32(v, qh, w);
            int a0 = sdot4(w[0], (int)qx0.x, 0);
            a0 = sdot4(w[1], (int)qx0.y, a0);
            a0 = sdot4(w[2], (int)qx0.z, a0);
            a0 = sdot4(w[3], (int)qx0.w, a0);
            int a1 = sdot4(w[4], (int)qx1.x, 0);
            a1 = sdot4(w[5], (int)qx1.y, a1);
            a1 = sdot4(w[6], (int)qx1.z, a1);
            a1 = sdot4(w[7], (int)qx1.w, a1);
            const float d = cmp_h2f(d_row[b >> 3]);
            const float dsx = d * (float)(int8_t)(sc2 & 0xFFu);
            const float dsy = d * (float)(int8_t)(sc2 >> 8);
            acc = fmaf(dsx * bk.d, (float)a0 - 32.0f * bk.sy0, acc);
            acc = fmaf(dsy * bk.d, (float)a1 - 32.0f * bk.sy1, acc);
        }
    }
    return warp_red(acc);
}


// ------------------------------------------------------------------ T=1 GEMV kernels (direct-L1 & LDS)
// Direct-L1: ZERO LDS, ZERO __syncthreads(), reads pre-quantized BlockQ8_1 straight from L1!
// Handles ALL sdot4 formats: dm16 in {0, 1, 2, 4, 5, 6}!
template <int DM16>
__global__ void k_gemv_sdot4_l1(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                                const BlockQ8_1* __restrict__ bq, float* __restrict__ y,
                                int64_t M, int64_t K, int accum) {
    GX_KACQ();
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    if (row >= M) return;
    float acc = 0.0f;
    if constexpr (DM16 >= 4) {
        acc = compact_row_dot_32(DM16, Wq, Wdm, bq, row, M, K, lane);
    } else if constexpr (DM16 == 2) {
        const int64_t nb = K >> 5;
        const uint8_t* wrow = (const uint8_t*)Wq + row * (K >> 1);
        const float2* drow = (const float2*)Wdm + row * nb;
        for (int64_t b = lane; b < nb; b += 32) {
            const uint4 w = *(const uint4*)(wrow + (b << 4));
            const BlockQ8_1& bk = bq[b];
            const uint4 qx = *(const uint4*)(bk.qs);
            const uint4 qy = *(const uint4*)(bk.qs + 16);
            int a = sdot4((int)(w.x & 0x0F0F0F0Fu), (int)qx.x, 0);
            a = sdot4((int)(w.y & 0x0F0F0F0Fu), (int)qx.y, a);
            a = sdot4((int)(w.z & 0x0F0F0F0Fu), (int)qx.z, a);
            a = sdot4((int)(w.w & 0x0F0F0F0Fu), (int)qx.w, a);
            a = sdot4((int)((w.x >> 4) & 0x0F0F0F0Fu), (int)qy.x, a);
            a = sdot4((int)((w.y >> 4) & 0x0F0F0F0Fu), (int)qy.y, a);
            a = sdot4((int)((w.z >> 4) & 0x0F0F0F0Fu), (int)qy.z, a);
            a = sdot4((int)((w.w >> 4) & 0x0F0F0F0Fu), (int)qy.w, a);
            const float2 dm = drow[b];
            acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * (bk.sy0 + bk.sy1));
        }
        acc = warp_red(acc);
    } else {
        const int64_t ng = K >> 4;
        const int8_t* wrow = (const int8_t*)Wq + row * K;
        const float2* drow = (const float2*)Wdm + row * (DM16 ? (K >> 4) : (K >> 5));
        for (int64_t g = lane; g < ng; g += 32) {
            const uint4 w = *(const uint4*)(wrow + (g << 4));
            const BlockQ8_1& bk = bq[g >> 1];
            const uint4 qx = *(const uint4*)(bk.qs + (((int)g & 1) << 4));
            int a = sdot4((int)w.x, (int)qx.x, 0);
            a = sdot4((int)w.y, (int)qx.y, a);
            a = sdot4((int)w.z, (int)qx.z, a);
            a = sdot4((int)w.w, (int)qx.w, a);
            const float2 dm = drow[DM16 ? g : (g >> 1)];
            const float sy = ((int)g & 1) ? bk.sy1 : bk.sy0;
            acc = fmaf(dm.x * bk.d, (float)a, acc) - dm.y * (bk.d * sy);
        }
        acc = warp_red(acc);
    }
    if (lane == 0) {
        if (accum) y[row] += acc;
        else y[row] = acc;
    }
}

// Self-quantizing fallback for compact formats dm16 in {4, 5, 6} when no pre-quantized xq is given.
template <int DM16>
__global__ void k_gemv_compact_f32(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                                   const float* __restrict__ x, float* __restrict__ y,
                                   int64_t M, int64_t K, int accum, int coop = 0) {
    GX_KACQ();
    extern __shared__ __align__(16) char bq_raw[];
    BlockQ8_1* bq = (BlockQ8_1*)bq_raw;
    const int64_t nb = K >> 5;
    ibq_make_block(x, bq, nb, coop);
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int wid = (int)(threadIdx.x >> 5);
    const int64_t row = (int64_t)blockIdx.x * 8 + wid;
    if (row >= M) return;
    const float acc = compact_row_dot_32(DM16, Wq, Wdm, bq, row, M, K, lane);
    if (lane == 0) {
        if (accum) y[row] += acc;
        else y[row] = acc;
    }
}

// Host dispatch helpers
static inline void gemv_sdot4_l1(const void* Wq, const void* Wdm, int dm16,
                                 const void* xq, float* y, int64_t M, int64_t K, int accum,
                                 hipStream_t s) {
    const int blocks = (int)((M + 7) / 8);
    const BlockQ8_1* bq = (const BlockQ8_1*)xq;
    switch (dm16) {
        case 0: k_gemv_sdot4_l1<0><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 1: k_gemv_sdot4_l1<1><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 2: k_gemv_sdot4_l1<2><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 4: k_gemv_sdot4_l1<4><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 5: k_gemv_sdot4_l1<5><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 6: k_gemv_sdot4_l1<6><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 7: k_gemv_sdot4_l1<7><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 8: k_gemv_sdot4_l1<8><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 9: k_gemv_sdot4_l1<9><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 10: k_gemv_sdot4_l1<10><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        case 12: k_gemv_sdot4_l1<12><<<blocks, 256, 0, s>>>(Wq, Wdm, bq, y, M, K, accum); break;
        default: break;
    }
}

static inline void gemv_compact_f32(const void* Wq, const void* Wdm, int dm16,
                                    const float* x, float* y, int64_t M, int64_t K, int accum,
                                    hipStream_t s) {
    const int blocks = (int)((M + 7) / 8);
    const size_t smem = (size_t)(K >> 5) * sizeof(BlockQ8_1);
    const int coop = (gx::s1_mask() & 2) ? 1 : 0;
    if (dm16 == 4)
        k_gemv_compact_f32<4><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    else if (dm16 == 5)
        k_gemv_compact_f32<5><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    else if (dm16 == 6)
        k_gemv_compact_f32<6><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    else if (dm16 == 7)
        k_gemv_compact_f32<7><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    else if (dm16 == 8)
        k_gemv_compact_f32<8><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    else if (dm16 == 9)
        k_gemv_compact_f32<9><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    else if (dm16 == 10)
        k_gemv_compact_f32<10><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
    else if (dm16 == 12)
        k_gemv_compact_f32<12><<<blocks, 256, smem, s>>>(Wq, Wdm, x, y, M, K, accum, coop);
}

// ------------------------------------------------------------------ f32 dequantizer for chunked prefill
template <int DM16>
__global__ void k_deq_compact_f32(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                                  float* __restrict__ dst, int64_t M, int64_t K) {
    const int64_t nb = K >> 5;
    const int64_t nsb = K >> 8;
    const int64_t tot = M * nb;
    const int64_t idx = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (idx >= tot) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t row = idx / nb;
    const int64_t b = idx - row * nb;
    int q4 = 0;
    if constexpr (DM16 != 7 && DM16 != 10) {
        const uint8_t* wblk = (const uint8_t*)Wq + row * (K >> 1) + (b << 4);
        const uint8_t byte = wblk[lane & 15];
        q4 = (lane < 16) ? (int)(byte & 0x0Fu) : (int)(byte >> 4);
    }
    float val = 0.0f;
    if constexpr (DM16 == 10) {
        const float d = cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
        val = d * (float)((const int8_t*)Wq)[(row * nb + b) * 32 + lane];
    } else if constexpr (DM16 == 7) {
        const uint4 blk = ((const uint4*)Wq)[row * nb + b];
        const int l2 = lane & 15;
        const uint32_t qlw = (lane < 16) ? blk.x : blk.y;
        const int lo2 = (int)((qlw >> ((l2 & 3) * 8 + (l2 >> 2) * 2)) & 3u);
        const int hi1 = (int)(((blk.z >> ((lane & 3) * 8 + (lane >> 2))) & 1u) << 2);
        const float d_all = cmp_h2f((uint16_t)(blk.w & 0xFFFFu));
        const int8_t s = (lane < 16) ? (int8_t)((blk.w >> 16) & 0xFFu)
                                     : (int8_t)((blk.w >> 24) & 0xFFu);
        val = (d_all * (float)s) * (float)((lo2 | hi1) - 4);
    } else if constexpr (DM16 == 4) {
        const int8_t sc = ((const int8_t*)Wdm)[row * nb + b];
        const uint16_t* d_base = (const uint16_t*)((const uint8_t*)Wdm + iq4xs_sc_bytes(M, K));
        const float dl = cmp_h2f(d_base[row * nsb + (b >> 3)]) * (float)sc;
        val = dl * (float)gx::iq4nl_value(q4);
    } else if constexpr (DM16 == 8) {
        const float dl = cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
        val = dl * (float)gx::iq4nl_value(q4);
    } else if constexpr (DM16 == 5) {
        const uint32_t qh = ((const uint32_t*)Wdm)[row * nb + b];
        const uint16_t scm =
            ((const uint16_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K)))[row * nb + b];
        const uint32_t ddu =
            ((const uint32_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K) + q5k_scm_bytes(M, K)))
                [row * nsb + (b >> 3)];
        const float2 dd = cmp_h22f2(ddu);
        const int hi = ((qh >> ((lane & 3) * 8 + (lane >> 2))) & 1u) ? 16 : 0;
        val = (dd.x * (float)(scm & 0xFFu)) * (float)(q4 + hi) - (dd.y * (float)(scm >> 8));
    } else if constexpr (DM16 == 12) {
        const uint16_t scm = ((const uint16_t*)Wdm)[row * nb + b];
        const uint32_t ddu =
            ((const uint32_t*)((const uint8_t*)Wdm + q5k_scm_bytes(M, K)))[row * nsb + (b >> 3)];
        const float2 dd = cmp_h22f2(ddu);
        val = (dd.x * (float)(scm & 0xFFu)) * (float)q4 - (dd.y * (float)(scm >> 8));
    } else if constexpr (DM16 == 9) {
        const uint32_t qh = ((const uint32_t*)Wdm)[row * nb + b];
        const uint16_t dh =
            ((const uint16_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K)))[row * nb + b];
        const int hi = ((qh >> ((lane & 3) * 8 + (lane >> 2))) & 1u) ? 16 : 0;
        val = cmp_h2f(dh) * (float)((q4 + hi) - 16);
    } else {
        // DM16 == 6 (Exact Q6_K)
        const uint2 qh = ((const uint2*)Wdm)[row * nb + b];
        const uint16_t sc2 =
            ((const uint16_t*)((const uint8_t*)Wdm + q6ksoa_qh_bytes(M, K)))[row * nb + b];
        const uint16_t dh =
            ((const uint16_t*)((const uint8_t*)Wdm + q6ksoa_qh_bytes(M, K) + q6k_sc_bytes(M, K)))
                [row * nsb + (b >> 3)];
        const int l2 = lane & 15;
        const uint32_t qhw = (lane < 16) ? qh.x : qh.y;
        const int hi2 = (int)((qhw >> ((l2 & 3) * 8 + (l2 >> 2) * 2)) & 3u);
        const int8_t s = (lane < 16) ? (int8_t)(sc2 & 0xFFu) : (int8_t)(sc2 >> 8);
        val = (cmp_h2f(dh) * (float)s) * (float)((q4 | (hi2 << 4)) - 32);
    }
    dst[(row * nb + b) * 32 + lane] = val;
}



// ------------------------------------------------------------------ f16 dequantizer for chunked prefill (44.44)
// Exact mirror of k_deq_compact_f32 with the store rounded to f16, for the FP16->FP32 WMMA path.
template <int DM16>
__global__ void k_deq_compact_f16(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                                  __half* __restrict__ dst, int64_t M, int64_t K) {
    const int64_t nb = K >> 5;
    const int64_t nsb = K >> 8;
    const int64_t tot = M * nb;
    const int64_t idx = (int64_t)blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (idx >= tot) return;
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t row = idx / nb;
    const int64_t b = idx - row * nb;
    int q4 = 0;
    if constexpr (DM16 != 7 && DM16 != 10) {
        const uint8_t* wblk = (const uint8_t*)Wq + row * (K >> 1) + (b << 4);
        const uint8_t byte = wblk[lane & 15];
        q4 = (lane < 16) ? (int)(byte & 0x0Fu) : (int)(byte >> 4);
    }
    float val = 0.0f;
    if constexpr (DM16 == 10) {
        const float d = cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
        val = d * (float)((const int8_t*)Wq)[(row * nb + b) * 32 + lane];
    } else if constexpr (DM16 == 7) {
        const uint4 blk = ((const uint4*)Wq)[row * nb + b];
        const int l2 = lane & 15;
        const uint32_t qlw = (lane < 16) ? blk.x : blk.y;
        const int lo2 = (int)((qlw >> ((l2 & 3) * 8 + (l2 >> 2) * 2)) & 3u);
        const int hi1 = (int)(((blk.z >> ((lane & 3) * 8 + (lane >> 2))) & 1u) << 2);
        const float d_all = cmp_h2f((uint16_t)(blk.w & 0xFFFFu));
        const int8_t s = (lane < 16) ? (int8_t)((blk.w >> 16) & 0xFFu)
                                     : (int8_t)((blk.w >> 24) & 0xFFu);
        val = (d_all * (float)s) * (float)((lo2 | hi1) - 4);
    } else if constexpr (DM16 == 4) {
        const int8_t sc = ((const int8_t*)Wdm)[row * nb + b];
        const uint16_t* d_base = (const uint16_t*)((const uint8_t*)Wdm + iq4xs_sc_bytes(M, K));
        const float dl = cmp_h2f(d_base[row * nsb + (b >> 3)]) * (float)sc;
        val = dl * (float)gx::iq4nl_value(q4);
    } else if constexpr (DM16 == 8) {
        const float dl = cmp_h2f(((const uint16_t*)Wdm)[row * nb + b]);
        val = dl * (float)gx::iq4nl_value(q4);
    } else if constexpr (DM16 == 5) {
        const uint32_t qh = ((const uint32_t*)Wdm)[row * nb + b];
        const uint16_t scm =
            ((const uint16_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K)))[row * nb + b];
        const uint32_t ddu =
            ((const uint32_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K) + q5k_scm_bytes(M, K)))
                [row * nsb + (b >> 3)];
        const float2 dd = cmp_h22f2(ddu);
        const int hi = ((qh >> ((lane & 3) * 8 + (lane >> 2))) & 1u) ? 16 : 0;
        val = (dd.x * (float)(scm & 0xFFu)) * (float)(q4 + hi) - (dd.y * (float)(scm >> 8));
    } else if constexpr (DM16 == 12) {
        const uint16_t scm = ((const uint16_t*)Wdm)[row * nb + b];
        const uint32_t ddu =
            ((const uint32_t*)((const uint8_t*)Wdm + q5k_scm_bytes(M, K)))[row * nsb + (b >> 3)];
        const float2 dd = cmp_h22f2(ddu);
        val = (dd.x * (float)(scm & 0xFFu)) * (float)q4 - (dd.y * (float)(scm >> 8));
    } else if constexpr (DM16 == 9) {
        const uint32_t qh = ((const uint32_t*)Wdm)[row * nb + b];
        const uint16_t dh =
            ((const uint16_t*)((const uint8_t*)Wdm + q5k_qh_bytes(M, K)))[row * nb + b];
        const int hi = ((qh >> ((lane & 3) * 8 + (lane >> 2))) & 1u) ? 16 : 0;
        val = cmp_h2f(dh) * (float)((q4 + hi) - 16);
    } else {
        const uint2 qh = ((const uint2*)Wdm)[row * nb + b];
        const uint16_t sc2 =
            ((const uint16_t*)((const uint8_t*)Wdm + q6ksoa_qh_bytes(M, K)))[row * nb + b];
        const uint16_t dh =
            ((const uint16_t*)((const uint8_t*)Wdm + q6ksoa_qh_bytes(M, K) + q6k_sc_bytes(M, K)))
                [row * nsb + (b >> 3)];
        const int l2 = lane & 15;
        const uint32_t qhw = (lane < 16) ? qh.x : qh.y;
        const int hi2 = (int)((qhw >> ((l2 & 3) * 8 + (l2 >> 2) * 2)) & 3u);
        const int8_t s = (lane < 16) ? (int8_t)(sc2 & 0xFFu) : (int8_t)(sc2 >> 8);
        val = (cmp_h2f(dh) * (float)s) * (float)((q4 | (hi2 << 4)) - 32);
    }
    dst[(row * nb + b) * 32 + lane] = __float2half_rn(val);
}

// §50.5 Probe #1 & #3 winner: Vectorized 0-ULP f16 dequant (`Q6_K 4.99x`, `Q5_K 4.79x`, `IQ4_XS 2.55x`, `IQ4_NL 2.03x`!)
// 4 threads/32-w block -> 1x uint4 (16 B) coalesced store, 0 64-bit divides, v_perm_b32 for IQ4_XS/IQ4_NL, 0 spills!
__device__ __forceinline__ uint32_t cmp_perm_b32(uint32_t hi, uint32_t lo, uint32_t sel) {
    uint32_t out;
    asm volatile("v_perm_b32 %0, %1, %2, %3" : "=v"(out) : "v"(hi), "v"(lo), "v"(sel));
    return out;
}
__device__ __forceinline__ uint32_t cmp_lut4_iq4nl(uint32_t nibs4) {
    const uint32_t sel = nibs4 & 0x07070707u;
    const uint32_t lo  = cmp_perm_b32(0xF6EADDCFu, 0xBFAD9881u, sel);
    const uint32_t hi  = cmp_perm_b32(0x71594535u, 0x26190D01u, sel);
    const uint32_t m   = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

template <int DM16>
__global__ void __launch_bounds__(256, 4)
k_s505_deq_compact_f16_v8(const void* __restrict__ Wq, const void* __restrict__ Wdm,
                          __half* __restrict__ dst, int64_t M, int64_t K) {
    const int64_t nb = K >> 5;
    const int64_t nsb = K >> 8;
    const int64_t row = (int64_t)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int64_t b = (int64_t)blockIdx.x * 64 + (tid >> 2);
    if (row >= M || b >= nb) return;
    const int sub = tid & 3;
    const int hi_half = sub >> 1;
    const int off8 = (sub & 1) << 3;

    const int64_t blk_idx = row * nb + b;
    const uint8_t* wblk = (const uint8_t*)Wq + (blk_idx << 4);
    const uint2 q8_raw = *reinterpret_cast<const uint2*>(wblk + off8);

    if constexpr (DM16 == 4 || DM16 == 8) {
        float dl = 0.0f;
        if constexpr (DM16 == 4) {
            const int8_t sc = reinterpret_cast<const int8_t*>(Wdm)[blk_idx];
            const uint16_t* d_base = reinterpret_cast<const uint16_t*>(
                (const uint8_t*)Wdm + iq4xs_sc_bytes(M, K));
            dl = cmp_h2f(d_base[row * nsb + (b >> 3)]) * (float)sc;
        } else {
            dl = cmp_h2f(reinterpret_cast<const uint16_t*>(Wdm)[blk_idx]);
        }
        const int sh = hi_half ? 4 : 0;
        const uint32_t v0 = cmp_lut4_iq4nl((q8_raw.x >> sh) & 0x0F0F0F0Fu);
        const uint32_t v1 = cmp_lut4_iq4nl((q8_raw.y >> sh) & 0x0F0F0F0Fu);
        auto pack_h2 = [&](int8_t a, int8_t bv) -> uint32_t {
            __half2 h2 = __halves2half2(__float2half_rn(dl * (float)a), __float2half_rn(dl * (float)bv));
            uint32_t u;
            __builtin_memcpy(&u, &h2, 4);
            return u;
        };
        uint4 out_v;
        out_v.x = pack_h2((int8_t)(v0 & 0xFFu),         (int8_t)((v0 >> 8) & 0xFFu));
        out_v.y = pack_h2((int8_t)((v0 >> 16) & 0xFFu), (int8_t)((v0 >> 24) & 0xFFu));
        out_v.z = pack_h2((int8_t)(v1 & 0xFFu),         (int8_t)((v1 >> 8) & 0xFFu));
        out_v.w = pack_h2((int8_t)((v1 >> 16) & 0xFFu), (int8_t)((v1 >> 24) & 0xFFu));
        *reinterpret_cast<uint4*>(dst + (blk_idx << 5) + (sub << 3)) = out_v;
        return;
    }

    const uint32_t w0 = q8_raw.x;
    const uint32_t w1 = q8_raw.y;
    uint16_t h_out[8];
    if constexpr (DM16 == 6) {
        const uint2 qh = reinterpret_cast<const uint2*>(Wdm)[blk_idx];
        const uint16_t sc2 = reinterpret_cast<const uint16_t*>(
            (const uint8_t*)Wdm + q6ksoa_qh_bytes(M, K))[blk_idx];
        const uint16_t dh = reinterpret_cast<const uint16_t*>(
            (const uint8_t*)Wdm + q6ksoa_qh_bytes(M, K) + q6k_sc_bytes(M, K))
            [row * nsb + (b >> 3)];
        const uint32_t qhw = hi_half ? qh.y : qh.x;
        const int8_t s = hi_half ? (int8_t)(sc2 >> 8) : (int8_t)(sc2 & 0xFFu);
        const float ds = cmp_h2f(dh) * (float)s;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t wb = ((j < 4 ? w0 : w1) >> ((j & 3) * 8)) & 0xFFu;
            const int q4 = hi_half ? (int)(wb >> 4) : (int)(wb & 0x0Fu);
            const int l2 = off8 + j;
            const int hi2 = (int)((qhw >> ((l2 & 3) * 8 + (l2 >> 2) * 2)) & 3u);
            h_out[j] = __half_as_ushort(__float2half_rn(ds * (float)((q4 | (hi2 << 4)) - 32)));
        }
    } else if constexpr (DM16 == 5) {
        const uint32_t qh = reinterpret_cast<const uint32_t*>(Wdm)[blk_idx];
        const uint16_t scm = reinterpret_cast<const uint16_t*>(
            (const uint8_t*)Wdm + q5k_qh_bytes(M, K))[blk_idx];
        const uint32_t ddu = reinterpret_cast<const uint32_t*>(
            (const uint8_t*)Wdm + q5k_qh_bytes(M, K) + q5k_scm_bytes(M, K))
            [row * nsb + (b >> 3)];
        const float2 dd = cmp_h22f2(ddu);
        const float d1 = dd.x * (float)(scm & 0xFFu);
        const float m1 = dd.y * (float)(scm >> 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t wb = ((j < 4 ? w0 : w1) >> ((j & 3) * 8)) & 0xFFu;
            const int q4 = hi_half ? (int)(wb >> 4) : (int)(wb & 0x0Fu);
            const int lane = (sub << 3) + j;
            const int hi = ((qh >> ((lane & 3) * 8 + (lane >> 2))) & 1u) ? 16 : 0;
            h_out[j] = __half_as_ushort(__float2half_rn(d1 * (float)(q4 + hi) - m1));
        }
    } else if constexpr (DM16 == 12) {
        const uint16_t scm = reinterpret_cast<const uint16_t*>(Wdm)[blk_idx];
        const uint32_t ddu = reinterpret_cast<const uint32_t*>(
            (const uint8_t*)Wdm + q5k_scm_bytes(M, K))[row * nsb + (b >> 3)];
        const float2 dd = cmp_h22f2(ddu);
        const float d1 = dd.x * (float)(scm & 0xFFu);
        const float m1 = dd.y * (float)(scm >> 8);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t wb = ((j < 4 ? w0 : w1) >> ((j & 3) * 8)) & 0xFFu;
            const int q4 = hi_half ? (int)(wb >> 4) : (int)(wb & 0x0Fu);
            h_out[j] = __half_as_ushort(__float2half_rn(d1 * (float)q4 - m1));
        }
    }
    uint4 out_v;
    out_v.x = (uint32_t)h_out[0] | ((uint32_t)h_out[1] << 16);
    out_v.y = (uint32_t)h_out[2] | ((uint32_t)h_out[3] << 16);
    out_v.z = (uint32_t)h_out[4] | ((uint32_t)h_out[5] << 16);
    out_v.w = (uint32_t)h_out[6] | ((uint32_t)h_out[7] << 16);
    reinterpret_cast<uint4*>(dst)[(blk_idx << 2) + sub] = out_v;
}

static inline void dequant_compact_f16(const void* Wq, const void* Wdm, int dm16, __half* dst,
                                       int64_t M, int64_t K, hipStream_t s) {
    static const bool use_v8 = [] {
        const char* e = std::getenv("GX_S505_DEQ");
        return !(e && e[0] == '0');
    }();
    if (use_v8 && (K & 255) == 0 && M > 0 && M <= 65535 &&
        (dm16 == 4 || dm16 == 5 || dm16 == 6 || dm16 == 8 || dm16 == 12)) {
        const dim3 grd((unsigned)(((K >> 5) + 63) / 64), (unsigned)M);
        if (dm16 == 4)       k_s505_deq_compact_f16_v8<4><<<grd, 256, 0, s>>>(Wq, Wdm, dst, M, K);
        else if (dm16 == 5)  k_s505_deq_compact_f16_v8<5><<<grd, 256, 0, s>>>(Wq, Wdm, dst, M, K);
        else if (dm16 == 6)  k_s505_deq_compact_f16_v8<6><<<grd, 256, 0, s>>>(Wq, Wdm, dst, M, K);
        else if (dm16 == 12) k_s505_deq_compact_f16_v8<12><<<grd, 256, 0, s>>>(Wq, Wdm, dst, M, K);
        else                 k_s505_deq_compact_f16_v8<8><<<grd, 256, 0, s>>>(Wq, Wdm, dst, M, K);
        return;
    }
    const int64_t tot_blks = M * (K >> 5);
    const int blocks = (int)((tot_blks + 7) / 8);
    if (dm16 == 4)
        k_deq_compact_f16<4><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 5)
        k_deq_compact_f16<5><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 6)
        k_deq_compact_f16<6><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 7)
        k_deq_compact_f16<7><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 8)
        k_deq_compact_f16<8><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 9)
        k_deq_compact_f16<9><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 10)
        k_deq_compact_f16<10><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 12)
        k_deq_compact_f16<12><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
}

static inline void dequant_compact_f32(const void* Wq, const void* Wdm, int dm16, float* dst,
                                       int64_t M, int64_t K, hipStream_t s) {
    const int64_t tot_blks = M * (K >> 5);
    const int blocks = (int)((tot_blks + 7) / 8);
    if (dm16 == 4)
        k_deq_compact_f32<4><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 5)
        k_deq_compact_f32<5><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 6)
        k_deq_compact_f32<6><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 7)
        k_deq_compact_f32<7><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 8)
        k_deq_compact_f32<8><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 9)
        k_deq_compact_f32<9><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 10)
        k_deq_compact_f32<10><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
    else if (dm16 == 12)
        k_deq_compact_f32<12><<<blocks, 256, 0, s>>>(Wq, Wdm, dst, M, K);
}

// ------------------------------------------------------------------ Host lossless packers
inline uint16_t cmp_f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

// Safe f16 range check: rejects overflow (> 65000), and for §44.33 bit 0 accepts exact IEEE f16
// subnormals whenever the rounding error is tiny (<= 1e-6 abs or <= 1e-3 rel).  At the worst
// IQ4_XS scale (min |dl| 4.005e-05) the f16 subnormal error is <= 3e-8, i.e. < 0.075 % rel.
inline bool f16_scale_safe(float v) {
    if (v == 0.0f) return true;
    const float a = std::fabs(v);
    if (!std::isfinite(a) || a > 65000.0f) return false;
    if (!(gx::s3_mask() & 1)) return a >= 6.2e-5f;   // S3 bit 0 off -> §44.32 normal-only guard
    const float r = gx::f16_to_f32(cmp_f32_to_f16(v));
    const float err = std::fabs(r - v);
    return err <= 1.0e-6f || err <= 1.0e-3f * a;
}

// Repack native IQ4_XS / IQ4_NL / Q5_K / Q6_K into lossless compact SoA.
// Returns true and sets *out_dm (4/5/6) on success; returns false with *err empty if a scale
// falls outside safe f16 normal range (caller cleanly falls back to I8SoA!).
inline bool compact_repack(const uint8_t* src, uint32_t type, int64_t ne0, int64_t nrows,
                           std::vector<uint8_t>& out, int* out_dm, std::string* err) {
    if (!src || (ne0 % 32) != 0) {
        if (err) *err = "compact_repack: bad args";
        return false;
    }
    const int64_t rb = gx::row_bytes(type, ne0);
    if (rb <= 0) {
        if (err) *err = "compact_repack: bad row_bytes";
        return false;
    }
    const int64_t nb = ne0 >> 5;
    const size_t cb = compact_codes_bytes(nrows, ne0);

    if (type == gx::kT_Q8_0) {
        const size_t cb8 = i8soa_codes_bytes(nrows, ne0);
        out.assign(cb8 + 2u * (size_t)nrows * (size_t)nb, 0);
        int8_t* codes = (int8_t*)out.data();
        uint16_t* scales = (uint16_t*)(out.data() + cb8);
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            int8_t* crow = codes + (size_t)r * (size_t)ne0;
            uint16_t* srow = scales + (size_t)r * (size_t)nb;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + (size_t)b * 34u;
                srow[b] = gx::u16_load(blk);
                std::memcpy(crow + (size_t)b * 32u, blk + 2, 32);
            }
        }
        *out_dm = 10;
        return true;
    }

    if (type == gx::kT_IQ4_XS) {
        if ((ne0 % 256) != 0) return false;
        const int64_t nsb = ne0 >> 8;
        const size_t sc_b = iq4xs_sc_bytes(nrows, ne0);
        out.assign(iq4xs_exact_bytes(nrows, ne0), 0);
        uint8_t* codes = out.data();
        int8_t* sc_out = (int8_t*)(out.data() + cb);
        uint16_t* d_out = (uint16_t*)(out.data() + cb + sc_b);
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            uint8_t* crow = codes + (size_t)r * (size_t)(ne0 >> 1);
            int8_t* srow = sc_out + (size_t)r * (size_t)nb;
            uint16_t* drow = d_out + (size_t)r * (size_t)nsb;
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = row + (size_t)sb * 136u;
                drow[sb] = gx::u16_load(blk);  // exact native f16 bits
                const uint32_t sh = gx::u16_load(blk + 2);
                const uint8_t* sl = blk + 4;
                const uint8_t* qs = blk + 8;
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t b = sb * 8 + ib;
                    const int ls = (int)((sl[ib / 2] >> (4 * (ib % 2))) & 0xF) |
                                   (int)(((sh >> (2 * ib)) & 3) << 4);
                    srow[b] = (int8_t)(ls - 32);
                    std::memcpy(crow + (size_t)b * 16u, qs + ib * 16, 16);
                }
            }
        }
        *out_dm = 4;
        return true;
    }

    if (type == gx::kT_IQ4_NL) {
        out.assign(iq4nl_exact_bytes(nrows, ne0), 0);
        uint8_t* codes = out.data();
        uint16_t* scales = (uint16_t*)(out.data() + cb);
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            uint8_t* crow = codes + (size_t)r * (size_t)(ne0 >> 1);
            uint16_t* srow = scales + (size_t)r * (size_t)nb;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + (size_t)b * 18u;
                srow[b] = gx::u16_load(blk);
                std::memcpy(crow + (size_t)b * 16u, blk + 2, 16);
            }
        }
        *out_dm = 8;
        return true;
    }

    if (type == gx::kT_Q4_K) {
        if ((ne0 % 256) != 0) return false;
        const int64_t nsb = ne0 >> 8;
        const size_t scm_b = q5k_scm_bytes(nrows, ne0);
        out.assign(q4k_exact_bytes(nrows, ne0), 0);
        uint8_t* ql_out = out.data();
        uint16_t* scm_out = (uint16_t*)(out.data() + cb);
        uint32_t* dd_out = (uint32_t*)(out.data() + cb + scm_b);
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            uint8_t* ql_r = ql_out + (size_t)r * (size_t)(ne0 >> 1);
            uint16_t* scm_r = scm_out + (size_t)r * (size_t)nb;
            uint32_t* dd_r = dd_out + (size_t)r * (size_t)nsb;
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = row + (size_t)sb * 144u;
                dd_r[sb] = gx::u32_load(blk);  // exact native half2 {d, dmin}
                const uint8_t* sc12 = blk + 4;
                const uint8_t* ql_bptr = blk + 16;
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t b = sb * 8 + ib;
                    const int j64 = ib >> 1;
                    const int sub = ib & 1;
                    uint8_t sc = 0, m = 0;
                    gx::get_scale_min_k4(ib, sc12, &sc, &m);
                    uint8_t* dst_ql = ql_r + (size_t)b * 16u;
                    const uint8_t* qs32 = ql_bptr + j64 * 32;
                    if (sub == 0) {
                        for (int j = 0; j < 16; ++j) {
                            dst_ql[j] = (uint8_t)((qs32[j] & 0x0Fu) | ((qs32[j + 16] & 0x0Fu) << 4));
                        }
                    } else {
                        for (int j = 0; j < 16; ++j) {
                            dst_ql[j] = (uint8_t)((qs32[j] >> 4) | (qs32[j + 16] & 0xF0u));
                        }
                    }
                    scm_r[b] = (uint16_t)sc | ((uint16_t)m << 8);
                }
            }
        }
        *out_dm = 12;
        return true;
    }

    if (type == gx::kT_Q5_K) {
        if ((ne0 % 256) != 0) return false;
        const int64_t nsb = ne0 >> 8;
        const size_t qh_b = q5k_qh_bytes(nrows, ne0);
        const size_t scm_b = q5k_scm_bytes(nrows, ne0);
        out.assign(q5k_exact_bytes(nrows, ne0), 0);
        uint8_t* ql_out = out.data();
        uint32_t* qh_out = (uint32_t*)(out.data() + cb);
        uint16_t* scm_out = (uint16_t*)(out.data() + cb + qh_b);
        uint32_t* dd_out = (uint32_t*)(out.data() + cb + qh_b + scm_b);
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            uint8_t* ql_r = ql_out + (size_t)r * (size_t)(ne0 >> 1);
            uint32_t* qh_r = qh_out + (size_t)r * (size_t)nb;
            uint16_t* scm_r = scm_out + (size_t)r * (size_t)nb;
            uint32_t* dd_r = dd_out + (size_t)r * (size_t)nsb;
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = row + (size_t)sb * 176u;
                dd_r[sb] = gx::u32_load(blk);  // exact native half2 {d, dmin}
                const uint8_t* sc12 = blk + 4;
                const uint8_t* qh_bptr = blk + 16;
                const uint8_t* ql_bptr = blk + 48;
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t b = sb * 8 + ib;
                    const int j64 = ib >> 1;
                    const int sub = ib & 1;
                    uint8_t sc = 0, m = 0;
                    gx::get_scale_min_k4(ib, sc12, &sc, &m);
                    uint8_t* dst_ql = ql_r + (size_t)b * 16u;
                    uint32_t qh_pack = 0u;
                    const uint8_t um = (uint8_t)((sub == 0) ? (1u << (2 * j64)) : (2u << (2 * j64)));
                    for (int l = 0; l < 32; ++l) {
                        const int q4 = (sub == 0) ? (ql_bptr[j64 * 32 + l] & 0x0F)
                                                  : (ql_bptr[j64 * 32 + l] >> 4);
                        if (l < 16) dst_ql[l] = (uint8_t)((dst_ql[l] & 0xF0) | q4);
                        else        dst_ql[l - 16] = (uint8_t)((dst_ql[l - 16] & 0x0F) | (q4 << 4));
                        if (qh_bptr[l] & um) qh_pack |= (1u << ((l & 3) * 8 + (l >> 2)));
                    }
                    qh_r[b] = qh_pack;
                    scm_r[b] = (uint16_t)sc | ((uint16_t)m << 8);
                }
            }
        }
        *out_dm = 5;
        return true;
    }

    if (type == gx::kT_Q5_0) {
        const size_t qh_b = q5k_qh_bytes(nrows, ne0);
        out.assign(q50_exact_bytes(nrows, ne0), 0);
        uint8_t* ql_out = out.data();
        uint32_t* qh_out = (uint32_t*)(out.data() + cb);
        uint16_t* d_out = (uint16_t*)(out.data() + cb + qh_b);
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            uint8_t* ql_r = ql_out + (size_t)r * (size_t)(ne0 >> 1);
            uint32_t* qh_r = qh_out + (size_t)r * (size_t)nb;
            uint16_t* d_r = d_out + (size_t)r * (size_t)nb;
            for (int64_t b = 0; b < nb; ++b) {
                const uint8_t* blk = row + (size_t)b * 22u;
                d_r[b] = gx::u16_load(blk);  // exact native f16 bits
                const uint32_t qh = gx::u32_load(blk + 2);
                std::memcpy(ql_r + (size_t)b * 16u, blk + 6, 16);
                uint32_t qh_pack = 0u;
                for (int l = 0; l < 32; ++l)
                    if ((qh >> l) & 1u) qh_pack |= (1u << ((l & 3) * 8 + (l >> 2)));
                qh_r[b] = qh_pack;
            }
        }
        *out_dm = 9;
        return true;
    }

    if (type == gx::kT_Q3_K) {
        if ((ne0 % 256) != 0) return false;
        out.assign(q3ksoa_bytes(nrows, ne0), 0);
        uint4* b_out = (uint4*)out.data();
        const int64_t nsb = ne0 >> 8;
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            uint4* br = b_out + (size_t)r * (size_t)nb;
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = row + (size_t)sb * 110u;
                const uint8_t* hm = blk;
                const uint8_t* q = blk + 32;
                const uint16_t d_all_h = gx::u16_load(blk + 108);  // exact native f16 bits
                int8_t sc[16];
                gx::q3k_scales(blk + 96, sc);
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t b = sb * 8 + ib;
                    const uint8_t s0 = (uint8_t)(int8_t)((int)sc[2 * ib + 0] - 32);
                    const uint8_t s1 = (uint8_t)(int8_t)((int)sc[2 * ib + 1] - 32);
                    uint32_t ql0 = 0u, ql1 = 0u, qh_p = 0u;
                    for (int l = 0; l < 32; ++l) {
                        const int j = ib * 32 + l;
                        const int n = j >> 7;
                        const int e = j & 127;
                        const int jj = e >> 5;
                        const int within = e & 31;
                        const int ll = within & 15;
                        const int half = within >> 4;
                        const int qq = (int)((q[n * 32 + half * 16 + ll] >> (2 * jj)) & 3);
                        const int hi = (hm[half * 16 + ll] & (1u << (4 * n + jj))) ? 0 : 4;
                        const int u = (qq - hi) + 4;
                        if (l < 16) {
                            ql0 |= ((uint32_t)(u & 3) << ((l & 3) * 8 + (l >> 2) * 2));
                        } else {
                            const int l2 = l - 16;
                            ql1 |= ((uint32_t)(u & 3) << ((l2 & 3) * 8 + (l2 >> 2) * 2));
                        }
                        if (u & 4) qh_p |= (1u << ((l & 3) * 8 + (l >> 2)));
                    }
                    const uint32_t meta = (uint32_t)d_all_h | ((uint32_t)s0 << 16) | ((uint32_t)s1 << 24);
                    br[b] = make_uint4(ql0, ql1, qh_p, meta);
                }
            }
        }
        *out_dm = 7;
        return true;
    }

    if (type == gx::kT_Q6_K) {
        if ((ne0 % 256) != 0) return false;
        const int64_t nsb = ne0 >> 8;
        const size_t qh_b = q6ksoa_qh_bytes(nrows, ne0);
        const size_t sc_b = q6k_sc_bytes(nrows, ne0);
        out.assign(q6k_exact_bytes(nrows, ne0), 0);
        uint8_t* ql_out = out.data();
        uint2* qh_out = (uint2*)(out.data() + cb);
        uint16_t* sc_out = (uint16_t*)(out.data() + cb + qh_b);
        uint16_t* d_out = (uint16_t*)(out.data() + cb + qh_b + sc_b);
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            uint8_t* ql_r = ql_out + (size_t)r * (size_t)(ne0 >> 1);
            uint2* qh_r = qh_out + (size_t)r * (size_t)nb;
            uint16_t* sc_r = sc_out + (size_t)r * (size_t)nb;
            uint16_t* d_r = d_out + (size_t)r * (size_t)nsb;
            for (int64_t sb = 0; sb < nsb; ++sb) {
                const uint8_t* blk = row + (size_t)sb * 210u;
                const uint8_t* ql_bptr = blk;
                const uint8_t* qh_bptr = blk + 128;
                const int8_t* sc = (const int8_t*)(blk + 192);
                d_r[sb] = gx::u16_load(blk + 208);  // exact native f16 bits
                for (int ib = 0; ib < 8; ++ib) {
                    const int64_t b = sb * 8 + ib;
                    const int n = ib >> 2;
                    const int qtr = ib & 3;
                    const uint8_t s0 = (uint8_t)sc[n * 8 + 2 * qtr + 0];
                    const uint8_t s1 = (uint8_t)sc[n * 8 + 2 * qtr + 1];
                    sc_r[b] = (uint16_t)s0 | ((uint16_t)s1 << 8);
                    uint8_t* dst_ql = ql_r + (size_t)b * 16u;
                    uint32_t qh0 = 0u, qh1 = 0u;
                    for (int l = 0; l < 32; ++l) {
                        const uint8_t qlb = ql_bptr[n * 64 + l + ((qtr & 1) ? 32 : 0)];
                        const int q4 = (qtr < 2) ? (qlb & 0x0F) : (qlb >> 4);
                        const uint32_t hi2 = (qh_bptr[n * 32 + l] >> (2 * qtr)) & 3u;
                        if (l < 16) {
                            dst_ql[l] = (uint8_t)((dst_ql[l] & 0xF0) | q4);
                            qh0 |= (hi2 << ((l & 3) * 8 + (l >> 2) * 2));
                        } else {
                            const int l2 = l - 16;
                            dst_ql[l2] = (uint8_t)((dst_ql[l2] & 0x0F) | (q4 << 4));
                            qh1 |= (hi2 << ((l2 & 3) * 8 + (l2 >> 2) * 2));
                        }
                    }
                    qh_r[b] = make_uint2(qh0, qh1);
                }
            }
        }
        *out_dm = 6;
        return true;
    }

    if (type == gx::kT_NVFP4) {
        if ((ne0 % 64) != 0) return false;
        out.assign(nvfp4_dm11_exact_bytes(nrows, ne0), 0);
        uint8_t* ql_out = out.data();
        uint8_t* dm_out = out.data() + cb;
        // 16-byte header: float half_tensor_scale (caller may update via nvfp4_dm11_set_tensor_scale).
        const float half_sc = 0.5f;
        std::memcpy(dm_out, &half_sc, 4);
        uint8_t* sc_out = dm_out + 16;
        const int64_t nb64 = ne0 >> 6;
        for (int64_t r = 0; r < nrows; ++r) {
            const uint8_t* row = src + (size_t)r * (size_t)rb;
            uint8_t* ql_r = ql_out + (size_t)r * (size_t)(ne0 >> 1);
            uint8_t* sc_r = sc_out + (size_t)r * (size_t)(ne0 >> 4);
            for (int64_t b64 = 0; b64 < nb64; ++b64) {
                const uint8_t* blk = row + (size_t)b64 * 36u;  // BlockNVFP4: d[4] + qs[32]
                for (int h = 0; h < 2; ++h) {
                    const int s0 = h * 2 + 0;
                    const int s1 = h * 2 + 1;
                    sc_r[b64 * 4 + s0] = blk[s0];
                    sc_r[b64 * 4 + s1] = blk[s1];
                    const uint8_t* q0 = blk + 4 + s0 * 8;
                    const uint8_t* q1 = blk + 4 + s1 * 8;
                    uint8_t* dst16 = ql_r + (size_t)(b64 * 2 + h) * 16u;
                    // Pack 32-elem block: byte j in 0..15 has lo=elem[j] (sub s0), hi=elem[j+16] (sub s1).
                    for (int j = 0; j < 8; ++j) {
                        const uint8_t a_lo = q0[j] & 0x0Fu;
                        const uint8_t a_hi = q0[j] >> 4;
                        const uint8_t b_lo = q1[j] & 0x0Fu;
                        const uint8_t b_hi = q1[j] >> 4;
                        dst16[j]     = (uint8_t)(a_lo | (b_lo << 4));
                        dst16[j + 8] = (uint8_t)(a_hi | (b_hi << 4));
                    }
                }
            }
        }
        *out_dm = 11;
        return true;
    }

    return false;
}

inline void nvfp4_dm11_set_tensor_scale(std::vector<uint8_t>& blob, int64_t nrows, int64_t ne0,
                                        float tensor_scale) {
    const size_t cb = compact_codes_bytes(nrows, ne0);
    if (blob.size() < cb + 16u) return;
    const float half_sc = 0.5f * tensor_scale;
    std::memcpy(blob.data() + cb, &half_sc, 4);
}


}  // namespace gxi
