// src/kernels/gemv_fast_quants.hip — §44.7 Step 3: block-parallel native-quant GEMV.
//
// One warp per output row.  Inside a 256-element K-quant super-block, lane l owns the EIGHT
// consecutive elements j = 8*l .. 8*l+7.  For every block type here that maps to eight
// CONTIGUOUS bytes of the code array, so a warp reads its 256 code bytes as 8 x 32-lane
// coalesced accesses and never re-decodes a scale per element: the (sc, m) / (sc) unpack and
// the hardware __half2float(d) happen ONCE per lane per block instead of 256 times.
//
// Numerics: element-for-element the decode maths is gx::QT<T>::elem verbatim (same nibble/bit
// extraction, same scale arithmetic, same hardware half conversion).  Only the FP32
// ACCUMULATION ORDER differs (per-lane partial sums flattened by a warp tree), exactly as in
// the gx::gemv_quant reference, so the harness gates stay tolerance-based.
#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

#include <cstdint>
#include <cstdlib>
#include <string>
#include <vector>

#include "common/quant_all.hpp"
#include "kernels/kacq_s50.cuh"

#ifndef GX_D2_NT_HELPERS_DEFINED
#define GX_D2_NT_HELPERS_DEFINED
namespace gx {
// Wave D2: T=1-only MALL-bypass (NT=1) streaming weight load toggle (0-ULP exact).
//   bit 0 (1): k_moe_k3 routed Q2SoA weight slabs
//   bit 1 (2): k_hc_read_cd_w4a & k_head_hc_bf16_cd_w4e streaming HC weight slabs
//   bit 2 (4): gemv_fast / gemv_fastr large streaming mats (M >= 65536, lm_head)
// Wave D3A (§47.4 / stage5-47.3 audit): default 7 (proven -1.8% 0-ULP win across all 4
// Gate C paths); GX_D2_NT_MASK=0 restores legacy cached loads for A/B.
static inline int d2_nt_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_D2_NT_MASK");
        return e ? std::atoi(e) : 7;
    }();
    return v;
}

using gx_u32x2_t = unsigned int __attribute__((ext_vector_type(2)));
using gx_u32x4_t = unsigned int __attribute__((ext_vector_type(4)));

template <bool NT>
__device__ __forceinline__ uint8_t gx_ld_nt_u8(const uint8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}
template <bool NT>
__device__ __forceinline__ int8_t gx_ld_nt_i8(const int8_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}
template <bool NT>
__device__ __forceinline__ uint16_t gx_ld_nt_u16(const uint16_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}
template <bool NT>
__device__ __forceinline__ uint32_t gx_ld_nt_u32(const uint32_t* p) {
    if constexpr (NT) return __builtin_nontemporal_load(p);
    else return *p;
}
template <bool NT>
__device__ __forceinline__ uint2 gx_ld_nt_u2(const void* p) {
    if constexpr (NT) {
        const gx_u32x2_t v = __builtin_nontemporal_load(reinterpret_cast<const gx_u32x2_t*>(p));
        return make_uint2(v[0], v[1]);
    } else {
        return *reinterpret_cast<const uint2*>(p);
    }
}
template <bool NT>
__device__ __forceinline__ uint4 gx_ld_nt_u4(const void* p) {
    if constexpr (NT) {
        const gx_u32x4_t v = __builtin_nontemporal_load(reinterpret_cast<const gx_u32x4_t*>(p));
        return make_uint4(v[0], v[1], v[2], v[3]);
    } else {
        return *reinterpret_cast<const uint4*>(p);
    }
}
}  // namespace gx
#endif

namespace gxf {

// --------------------------------------------------------------------------------- helpers
__device__ __forceinline__ float h2f_ld(uint16_t bits) {
    __half h;
    __builtin_memcpy(&h, &bits, 2);
    return __half2float(h);   // v_cvt_f32_f16: exact for denormals, no bit twiddling
}
__device__ __forceinline__ uint16_t u16_at(const uint8_t* p) { return *(const uint16_t*)p; }
template <bool NT = false>
__device__ __forceinline__ uint16_t u16_at_nt(const uint8_t* p) {
    return gx::gx_ld_nt_u16<NT>((const uint16_t*)p);
}
__device__ __forceinline__ uint2 u2_at(const uint8_t* p) { return *(const uint2*)p; }

/// 8 contiguous code bytes as four u16 words (safe for rows whose stride is only 2-byte aligned,
/// e.g. Q3_K 110 B and Q6_K 210 B blocks with an odd block index).
__device__ __forceinline__ void ld8(const uint8_t* p, uint16_t w[4]) {
    w[0] = u16_at(p);
    w[1] = u16_at(p + 2);
    w[2] = u16_at(p + 4);
    w[3] = u16_at(p + 6);
}
__device__ __forceinline__ void ld_x8(const float* p, float x[8]) {
    const float4 a = *(const float4*)p;
    const float4 b = *(const float4*)(p + 4);
    x[0] = a.x; x[1] = a.y; x[2] = a.z; x[3] = a.w;
    x[4] = b.x; x[5] = b.y; x[6] = b.z; x[7] = b.w;
}
__device__ __forceinline__ float warp_reduce_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    return v;
}

/// ggml kvalues_iq4nl, bit-packed into four u32 words and selected arithmetically.  The
/// reference gx::iq4nl_value() is a 16-way switch, which clang lowers to a divergent jump
/// table on gfx1100 and costs ~4x a Q4_K block (measured 60 GB/s vs 276 GB/s).
__device__ __forceinline__ float iq4nl_fast(int i) {
    const uint32_t k0 = 0xBFAD9881u;   // -127, -104,  -83,  -65
    const uint32_t k1 = 0xF6EADDCFu;   //  -49,  -35,  -22,  -10
    const uint32_t k2 = 0x26190D01u;   //    1,   13,   25,   38
    const uint32_t k3 = 0x71594535u;   //   53,   69,   89,  113
    const int s = (i >> 2) & 3;
    uint32_t w = (s == 0) ? k0 : ((s == 1) ? k1 : ((s == 2) ? k2 : k3));
    return (float)(((int32_t)(w << (24 - 8 * (i & 3))) >> 24));
}

// --------------------------------------------------------------------- per-block lane kernels
// Every function below: `b` = pointer to the block, `lane` = 0..31, `x` = the lane's 8 (or 16)
// consecutive activation values.  Returns that lane's contribution to the row's dot product.

// ---- reference-stripe decoders --------------------------------------------------------------
// Lane l owns the elements j = 32*i + l (i = 0..7) of every 256-element super-block, which is
// exactly the stripe gx::dot_row_dev walks, and each lane accumulates in the same i order before
// the same shfl_down(16..1) tree.  The result is therefore BIT-IDENTICAL to the reference GEMV.
// That is not cosmetic: a 1e-7 change in one projection's summation order is enough to flip a
// router tie and take the 48-layer trajectory off the oracle (measured: greedy 271/271/271).
template <bool NT = false>
__device__ __forceinline__ float q4k_lane(float acc, const uint8_t* b, int lane, const float x[8]) {
    const float d = h2f_ld(u16_at_nt<NT>(b));
    const float dmin = h2f_ld(u16_at_nt<NT>(b + 2));
    const uint8_t* scales12 = b + 4;
    const uint8_t* q = b + 16;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j64 = i >> 1;                 // j>>6 for j = 32i + lane
        const int sub = i & 1;                  // (j>>5)&1
        uint8_t sc, m;
        gx::get_scale_min_k4(j64 * 2 + sub, scales12, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t qb = gx::gx_ld_nt_u8<NT>(&q[j64 * 32 + lane]);
        const int qq = sub ? (int)(qb >> 4) : (int)(qb & 0x0F);
        acc += (d1 * (float)qq - m1) * x[i];
    }
    return acc;
}

// ---- Q5_K: d dmin scales12 qh[32] ql[128]                      256 elems / 176 B
template <bool NT = false>
__device__ __forceinline__ float q5k_lane(float acc, const uint8_t* b, int lane, const float x[8]) {
    const float d = h2f_ld(u16_at_nt<NT>(b));
    const float dmin = h2f_ld(u16_at_nt<NT>(b + 2));
    const uint8_t* scales12 = b + 4;
    const uint8_t* qh = b + 16;
    const uint8_t* ql = b + 48;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int j64 = i >> 1;
        const int sub = i & 1;
        uint8_t sc, m;
        gx::get_scale_min_k4(j64 * 2 + sub, scales12, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t u = (uint8_t)(sub ? (2u << (2 * j64)) : (1u << (2 * j64)));
        const int hi = (gx::gx_ld_nt_u8<NT>(&qh[lane]) & u) ? 16 : 0;
        const uint8_t qlb = gx::gx_ld_nt_u8<NT>(&ql[j64 * 32 + lane]);
        const int qq = (sub ? (int)(qlb >> 4) : (int)(qlb & 0x0F)) + hi;
        acc += (d1 * (float)qq - m1) * x[i];
    }
    return acc;
}

// ---- Q3_K: hmask[32] qs[64] scales12[12] d(f16)                256 elems / 110 B
template <bool NT = false>
__device__ __forceinline__ float q3k_lane(float acc, const uint8_t* b, int lane, const float x[8]) {
    const uint8_t* hm = b;
    const uint8_t* q = b + 32;
    const float d_all = h2f_ld(u16_at_nt<NT>(b + 108));
    int8_t sc[16];
    gx::q3k_scales(b + 96, sc);
    const int l = lane & 15;                    // within = e&31 = lane
    const int half = lane >> 4;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = i >> 2;                   // j>>7
        const int jj = i & 3;                   // e>>5
        const int is = n * 8 + 2 * jj + half;   // n*8 + (e>>4)
        const float dl = d_all * (float)((int)sc[is] - 32);
        const int qq = (int)((gx::gx_ld_nt_u8<NT>(&q[n * 32 + half * 16 + l]) >> (2 * jj)) & 3);
        const int hi = (gx::gx_ld_nt_u8<NT>(&hm[half * 16 + l]) & (1u << (4 * n + jj))) ? 0 : 4;
        acc += (dl * (float)(qq - hi)) * x[i];
    }
    return acc;
}

// ---- Q6_K: ql[128] qh[64] scales[16]int8 d(f16)                256 elems / 210 B
template <bool NT = false>
__device__ __forceinline__ float q6k_lane(float acc, const uint8_t* b, int lane, const float x[8]) {
    const uint8_t* ql = b;
    const uint8_t* qh = b + 128;
    const int8_t* sc = (const int8_t*)(b + 192);
    const float d = h2f_ld(u16_at_nt<NT>(b + 208));
    const int l = lane;                         // e&31
    const int is = lane >> 4;                   // l>>4
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int n = i >> 2;
        const int quarter = i & 3;
        const uint8_t qlb = gx::gx_ld_nt_u8<NT>(&ql[n * 64 + l + ((quarter & 1) ? 32 : 0)]);
        const int q5 = (quarter < 2) ? (int)(qlb & 0x0F) : (int)(qlb >> 4);
        const int hi = (int)((gx::gx_ld_nt_u8<NT>(&qh[n * 32 + l]) >> (2 * quarter)) & 3);
        const int qv = (q5 | (hi << 4)) - 32;
        const float dsc = d * (float)gx::gx_ld_nt_i8<NT>(&sc[n * 8 + is + 2 * quarter]);
        acc += (dsc * (float)qv) * x[i];
    }
    return acc;
}

// ---- IQ4_XS: d(f16) scales_h(u16) scales_l[4] qs[128]          256 elems / 136 B
template <bool NT = false>
__device__ __forceinline__ float iq4xs_lane(float acc, const uint8_t* b, int lane, const float x[8]) {
    const float d = h2f_ld(u16_at_nt<NT>(b));
    const uint32_t scales_h = u16_at_nt<NT>(b + 2);
    const uint32_t sl4 = gx::gx_ld_nt_u32<NT>((const uint32_t*)(b + 4));   // scales_l[0..3], 4-B aligned
    const uint8_t* qs = b + 8;
    const int eo = lane;                        // j&31 for j = 32i + lane
    const int hi_half = (eo < 16) ? 0 : 4;
    const uint8_t* qp = qs + (eo & 15);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const uint32_t sb = (sl4 >> (8 * (i >> 1))) & 0xFFu;
        const int ls = (int)((sb >> (4 * (i & 1))) & 0xFu) |
                       (int)(((scales_h >> (2 * i)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const int idx = (int)((gx::gx_ld_nt_u8<NT>(&qp[i * 16]) >> hi_half) & 0x0Fu);
        acc += (dl * (float)iq4nl_fast(idx)) * x[i];
    }
    return acc;
}

// ---- type dispatch -------------------------------------------------------------------------
template <uint32_t T, bool NT = false>
__device__ __forceinline__ float kq_lane(float acc, const uint8_t* b, int lane, const float x[8]) {
    if constexpr (T == gx::kT_Q4_K) return q4k_lane<NT>(acc, b, lane, x);
    else if constexpr (T == gx::kT_Q5_K) return q5k_lane<NT>(acc, b, lane, x);
    else if constexpr (T == gx::kT_Q3_K) return q3k_lane<NT>(acc, b, lane, x);
    else if constexpr (T == gx::kT_Q6_K) return q6k_lane<NT>(acc, b, lane, x);
    else return iq4xs_lane<NT>(acc, b, lane, x);
}

// ---------------------------------------------------------------------------------- kernels
// K must be a multiple of 256 (all gfx11 engine K dims except Q2_0 64-elem / 640 paths).
template <uint32_t T, bool NT = false>
__global__ void gemv_fast_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int64_t M, int64_t K, int accum) {
    GX_KACQ();
    constexpr int BB = gx::QT<T>::kBB;
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t warp = (int64_t)((blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 5);
    if (warp >= M) return;
    const int64_t nb = K >> 8;
    const uint8_t* row = W + warp * (nb * (int64_t)BB);
    const float* xl = x + lane;             // j = 32*i + lane: the dot_row_dev stripe
    float acc = 0.0f;
#pragma unroll 2
    for (int64_t b = 0; b < nb; ++b) {
        float xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xl[(b << 8) + 32 * i];
        acc = kq_lane<T, NT>(acc, row + b * BB, lane, xv);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accum) y[warp] += acc;
        else y[warp] = acc;
    }
}

// ---- R output rows per warp (bit-exact, x reused across the rows) -------------------------------
// EVERY row of a gemv reads the whole x vector (10 KB at K=2560), so a one-row-per-warp kernel
// pulls rows*K*4 bytes of x through L1/L2: for the 124160-row head that is 1.24 GB of x traffic
// against 218 MB of weights, and it is the reason the dense projections sat at 80-150 GB/s.  With R
// rows per warp the same 8-float stripe is loaded once and feeds R decoders, and the per-row
// arithmetic order is unchanged, so results stay bit-identical to the reference gemv.
template <uint32_t T, int R, bool NT = false>
__global__ void gemv_fast_n_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                   float* __restrict__ y, int64_t M, int64_t K, int accum) {
    GX_KACQ_IF(R <= 4);
    constexpr int BB = gx::QT<T>::kBB;
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t warp = (int64_t)((blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 5);
    const int64_t r0 = warp * R;
    if (r0 >= M) return;
    const int64_t nb = K >> 8;
    const int64_t rstride = nb * (int64_t)BB;
    const uint8_t* ra = W + r0 * rstride;
    const float* xl = x + lane;
    const int64_t nrow = (M - r0 < (int64_t)R) ? (M - r0) : (int64_t)R;
    float acc[R];
#pragma unroll
    for (int t = 0; t < R; ++t) acc[t] = 0.0f;
    if (nrow == (int64_t)R) {
        for (int64_t b = 0; b < nb; ++b) {
            float xv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = xl[(b << 8) + 32 * i];
#pragma unroll
            for (int t = 0; t < R; ++t)
                acc[t] = kq_lane<T, NT>(acc[t], ra + t * rstride + b * BB, lane, xv);
        }
    } else {
        for (int64_t b = 0; b < nb; ++b) {
            float xv[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) xv[i] = xl[(b << 8) + 32 * i];
            for (int64_t t = 0; t < nrow; ++t)
                acc[t] = kq_lane<T, NT>(acc[t], ra + t * rstride + b * BB, lane, xv);
        }
    }
#pragma unroll
    for (int t = 0; t < R; ++t) {
        const float v = warp_reduce_sum(acc[t]);
        if (lane == 0 && r0 + t < M) {
            if (accum) y[r0 + t] += v;
            else y[r0 + t] = v;
        }
    }
}

inline int fast_warps_per_block(int64_t M);   // defined below

template <uint32_t T, int R>
inline void launch_fast_n(const uint8_t* W, const float* x, float* y, int64_t M, int64_t K,
                          int accum, hipStream_t stream) {
    const int wpb = fast_warps_per_block(M);
    const int64_t nw = (M + R - 1) / R;
    const int blocks = (int)((nw + wpb - 1) / wpb);
    if constexpr (R <= 4) {
        if ((gx::d2_nt_mask() & 4) && M >= 65536) {
            gemv_fast_n_kernel<T, R, true><<<blocks, wpb * 32, 0, stream>>>(W, x, y, M, K, accum);
            return;
        }
    }
    gemv_fast_n_kernel<T, R, false><<<blocks, wpb * 32, 0, stream>>>(W, x, y, M, K, accum);
}



// ---- Q2_0 native (18 B / 64 values: d f16, qs[16]; y = d*(q-1)) -------------------------------
// Lane l owns the eight consecutive elements j = 8l..8l+7 of each 256-element chunk; those live
// in block (l >> 3) at code bytes 2 + 2*(l&7) .. +1, so the warp reads 4 blocks x 16 B of codes.
// ---- Q2_0 native (18 B / 64 values: d f16, qs[16]; y = (q-1)*d) -------------------------------
// Same stripe as the reference: lane l owns j = l and j = l+32 of every 64-value block.
__global__ void q2_0_gemv_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                 float* __restrict__ y, int64_t M, int64_t K, int accum) {
    GX_KACQ();
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t warp = (int64_t)((blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 5);
    if (warp >= M) return;
    const int64_t nb = K >> 6;                       // 64-value blocks per row
    const uint8_t* row = W + warp * (nb * 18);
    const int lb = lane >> 2;                        // code byte inside the 16-byte qs
    const int sh = 2 * (lane & 3);
    float acc = 0.0f;
    for (int64_t b = 0; b < nb; ++b) {
        const uint8_t* bp = row + b * 18;
        const float d = h2f_ld(u16_at(bp));
        const float* xb = x + (b << 6);
        const int q0 = (int)((bp[2 + lb] >> sh) & 3u);
        const int q1 = (int)((bp[2 + 8 + lb] >> sh) & 3u);
        acc += (float)(q0 - 1) * d * xb[lane];
        acc += (float)(q1 - 1) * d * xb[lane + 32];
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accum) y[warp] += acc;
        else y[warp] = acc;
    }
}

// ---- Q2_0 SoA GEMV: codes[rows][cols/4] then scales[rows][cols/64] f16.
// 4 lanes cooperate on one 64-value block (16 values / uint32 per lane), so a warp covers
// 8 blocks = 512 values per iteration and reads 8 x 16 B = two full 64 B sectors of codes.
__global__ void q2soa_gemv_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                  float* __restrict__ y, int64_t M, int64_t K, int accum) {
    GX_KACQ();
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t warp = (int64_t)((blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 5);
    if (warp >= M) return;
    const int64_t nb = K >> 6;
    const int64_t cpr = K >> 2;                     // code bytes per row
    const uint8_t* row = W + warp * cpr;
    const uint16_t* srow = (const uint16_t*)(W + M * cpr) + warp * nb;
    const int sub = lane >> 2;                      // which of the 8 blocks in this iteration
    const int part = lane & 3;                      // 16-value slice inside the block
    const int64_t xo = 16 * (int64_t)part;
    float acc = 0.0f;
    for (int64_t b = sub; b < nb; b += 8) {
        const uint32_t w = *(const uint32_t*)(row + b * 16 + 4 * part);
        float xv[16];
        ld_x8(x + (b << 6) + xo, xv);
        ld_x8(x + (b << 6) + xo + 8, xv + 8);
        float sq = 0.0f, sx = 0.0f;
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            const uint32_t q = (w >> (2 * k)) & 3u;
            sq += (float)q * xv[k];
            sx += xv[k];
        }
        const float d = h2f_ld(srow[b]);
        acc += d * (sq - sx);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accum) y[warp] += acc;
        else y[warp] = acc;
    }
}

// ---- Q4_0 SoA GEMV: codes[rows][cols/2] then scales[rows][cols/32] f16.
// 4 lanes per 32-value block (8 values each), 8 blocks per warp iteration.  Value j lives in
// byte (j & 15) of the block: low nibble for j < 16, high nibble for j >= 16.
__global__ void q4soa_gemv_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                  float* __restrict__ y, int64_t M, int64_t K, int accum) {
    GX_KACQ();
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t warp = (int64_t)((blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 5);
    if (warp >= M) return;
    const int64_t nb = K >> 5;
    const int64_t cpr = K >> 1;
    const uint8_t* row = W + warp * cpr;
    const uint16_t* srow = (const uint16_t*)(W + M * cpr) + warp * nb;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int64_t xo = 8 * (int64_t)part;
    const int sh = (part & 2) ? 4 : 0;
    float acc = 0.0f;
    for (int64_t b = sub; b < nb; b += 8) {
        const uint2 c = u2_at(row + b * 16 + (part & 1) * 8);
        const uint32_t w[2] = {c.x, c.y};
        float xv[8];
        ld_x8(x + (b << 5) + xo, xv);
        float sq = 0.0f, sx = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t byte = (w[k >> 2] >> ((k & 3) * 8)) & 0xFFu;
            sq += (float)((byte >> sh) & 15u) * xv[k];
            sx += xv[k];
        }
        const float d = h2f_ld(srow[b]);
        acc += d * (sq - 8.0f * sx);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accum) y[warp] += acc;
        else y[warp] = acc;
    }
}

// ---- §44.9 Q4_0 SoA GEMV with x staged in LDS once per 8-row block.
// Same maths and the same per-lane accumulation order as q4soa_gemv_kernel above (bit-identical
// result), but x comes from LDS.  The global form re-reads ALL of x for every output row -- at
// K=2560 a 5120-row projection moves 51 MB of x against 7.4 MB of weights -- which is what held
// the dense GDN/QSA projections at 150-250 GB/s.  Staging once per block cuts the x traffic 8x.
__global__ void q4soa_gemv_lds_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                      float* __restrict__ y, int64_t M, int64_t K, int accum) {
    GX_KACQ();
    extern __shared__ float xs[];
    for (int64_t i = (int64_t)threadIdx.x; i < K; i += (int64_t)blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t warp = (int64_t)((blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 5);
    if (warp >= M) return;
    const int64_t nb = K >> 5;
    const int64_t cpr = K >> 1;
    const uint8_t* row = W + warp * cpr;
    const uint16_t* srow = (const uint16_t*)(W + M * cpr) + warp * nb;
    const int sub = lane >> 2;
    const int part = lane & 3;
    const int xo = 8 * part;
    const int sh = (part & 2) ? 4 : 0;
    float acc = 0.0f;
    for (int64_t b = sub; b < nb; b += 8) {
        const uint2 c = u2_at(row + b * 16 + (part & 1) * 8);
        const uint32_t w[2] = {c.x, c.y};
        const float4 xa = *(const float4*)(xs + (b << 5) + xo);
        const float4 xb = *(const float4*)(xs + (b << 5) + xo + 4);
        const float xv[8] = {xa.x, xa.y, xa.z, xa.w, xb.x, xb.y, xb.z, xb.w};
        float sq = 0.0f, sx = 0.0f;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint32_t byte = (w[k >> 2] >> ((k & 3) * 8)) & 0xFFu;
            sq += (float)((byte >> sh) & 15u) * xv[k];
            sx += xv[k];
        }
        const float d = h2f_ld(srow[b]);
        acc += d * (sq - 8.0f * sx);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accum) y[warp] += acc;
        else y[warp] = acc;
    }
}

// ------------------------------------------------------------------------------- host launch
inline int fast_warps_per_block(int64_t M) {
    (void)M;
    return 8;
}

/// Fast path for the native K-quant types.  Returns false when the type/shape is not served by
/// this file (caller then falls back to gx::gemv_quant).
// ---- 44.8 Step 2b: identical bit-exact math, but the block stages the whole x vector in
// LDS before the rows start.  Every output row re-reads all of x (10 KB at K=2560), so a
// 512/640-row projection moves ~9x more x bytes than weight bytes -- that, not occupancy,
// is why those launches sat at 13-50 GB/s.  Staging x once per BLOCK (8 rows) cuts the x
// traffic 8x and changes nothing numerically: the LDS copy is exact and the accumulation
// order per row is untouched.
template <uint32_t T>
__global__ void gemv_fast_lds_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                     float* __restrict__ y, int64_t M, int64_t K, int accum) {
    GX_KACQ();
    constexpr int BB = gx::QT<T>::kBB;
    extern __shared__ float xs[];
    for (int64_t i = (int64_t)threadIdx.x; i < K; i += (int64_t)blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t warp = (int64_t)((blockIdx.x * (int64_t)blockDim.x + threadIdx.x) >> 5);
    if (warp >= M) return;
    const int64_t nb = K >> 8;
    const uint8_t* row = W + warp * (nb * (int64_t)BB);
    const float* xl = xs + lane;
    float acc = 0.0f;
#pragma unroll 2
    for (int64_t b = 0; b < nb; ++b) {
        float xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xl[(b << 8) + 32 * i];
        acc = kq_lane<T>(acc, row + b * BB, lane, xv);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) {
        if (accum) y[warp] += acc;
        else y[warp] = acc;
    }
}

template <uint32_t T>
inline void launch_lds(const uint8_t* W, const float* x, float* y, int64_t M, int64_t K,
                       int accum, hipStream_t stream) {
    const int blocks = (int)((M + 7) / 8);
    gemv_fast_lds_kernel<T><<<blocks, 256, (size_t)K * sizeof(float), stream>>>(W, x, y, M, K, accum);
}

#define GX_LDS(TY) \
    case gx::kT_##TY: \
        launch_lds<gx::kT_##TY>(W, d_x, d_y, M, K, accum, stream); \
        break;

inline bool gemv_lds(uint32_t type, const void* d_W, const float* d_x, float* d_y, int64_t M,
                     int64_t K, int accum, hipStream_t stream, bool* handled) {
    if (handled) *handled = false;
    if ((K & 255) != 0 || M <= 0 || K <= 0 || K > 8192) return true;
    const uint8_t* W = (const uint8_t*)d_W;
    switch (type) {
        GX_LDS(Q4_K)
        GX_LDS(Q5_K)
        GX_LDS(Q3_K)
        GX_LDS(Q6_K)
        GX_LDS(IQ4_XS)
        default:
            return true;
    }
    if (handled) *handled = true;
    return true;
}

#undef GX_LDS

// ---- 44.8 Step 2: deterministic split-K for the small-M projections.
// One thread block per output ROW, W warps each taking every W-th 256-element super-block,
// partial sums reduced through LDS in fixed warp order 0..W-1.  No atomics, no scratch
// buffer, no second launch -- and M blocks instead of M/8, which is what the 256/640-row
// matrices needed (8-20 blocks on 96 CUs was 13-50 GB/s).
// NOTE: the FP32 association differs from the 1-warp-per-row path, so every tensor that
// uses it must be gated individually (see TP2_SPLITK_OFF).
template <uint32_t T, int NW>
__global__ void gemv_fast_splitk_kernel(const uint8_t* __restrict__ W, const float* __restrict__ x,
                                        float* __restrict__ y, int64_t M, int64_t K, int accum) {
    GX_KACQ();
    constexpr int BB = gx::QT<T>::kBB;
    __shared__ float red[NW];
    const int lane = (int)(threadIdx.x & 31u);
    const int warp = (int)(threadIdx.x >> 5);
    const int64_t r = (int64_t)blockIdx.x;
    if (r >= M) return;
    const int64_t nb = K >> 8;
    const uint8_t* row = W + r * (nb * (int64_t)BB);
    const float* xl = x + lane;
    float acc = 0.0f;
    for (int64_t b = warp; b < nb; b += NW) {
        float xv[8];
#pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = xl[(b << 8) + 32 * i];
        acc = kq_lane<T>(acc, row + b * BB, lane, xv);
    }
    acc = warp_reduce_sum(acc);
    if (lane == 0) red[warp] = acc;
    __syncthreads();
    if (threadIdx.x == 0) {
        float t = red[0];
#pragma unroll
        for (int i = 1; i < NW; ++i) t += red[i];
        if (accum) y[r] += t;
        else y[r] = t;
    }
}

template <uint32_t T, int NW>
inline void launch_splitk(const uint8_t* W, const float* x, float* y, int64_t M, int64_t K,
                          int accum, hipStream_t stream) {
    gemv_fast_splitk_kernel<T, NW><<<(unsigned)M, NW * 32, 0, stream>>>(W, x, y, M, K, accum);
}

#define GX_SPLITK(TY) \
    case gx::kT_##TY: \
        launch_splitk<gx::kT_##TY, 8>(W, d_x, d_y, M, K, accum, stream); \
        break;

inline bool gemv_splitk(uint32_t type, const void* d_W, const float* d_x, float* d_y, int64_t M,
                        int64_t K, int accum, hipStream_t stream, bool* handled) {
    if (handled) *handled = false;
    if ((K & 255) != 0 || M <= 0 || K <= 0) return true;
    const uint8_t* W = (const uint8_t*)d_W;
    switch (type) {
        GX_SPLITK(Q4_K)
        GX_SPLITK(Q5_K)
        GX_SPLITK(Q3_K)
        GX_SPLITK(Q6_K)
        GX_SPLITK(IQ4_XS)
        default:
            return true;  // not served: caller falls back
    }
    if (handled) *handled = true;
    return true;
}

#undef GX_SPLITK

inline bool gemv_fast(uint32_t type, const void* d_W, const float* d_x, float* d_y, int64_t M,
                      int64_t K, int accum, hipStream_t stream, bool* handled) {
    if (handled) *handled = false;
    if ((K & 255) != 0 || M <= 0 || K <= 0) return true;
    const uint8_t* W = (const uint8_t*)d_W;
    const int wpb = fast_warps_per_block(M);
    const int64_t blocks64 = (M + wpb - 1) / wpb;
    if (blocks64 > 2147483000LL) return false;
    const int blocks = (int)blocks64;
    const bool nt = ((gx::d2_nt_mask() & 4) != 0) && (M >= 65536);
#define GX_FAST_CASE(TY)                                                                            \
    case gx::kT_##TY:                                                                               \
        if (nt)                                                                                     \
            gemv_fast_kernel<gx::kT_##TY, true><<<blocks, wpb * 32, 0, stream>>>(W, d_x, d_y, M, K, \
                                                                                 accum);            \
        else                                                                                        \
            gemv_fast_kernel<gx::kT_##TY, false><<<blocks, wpb * 32, 0, stream>>>(W, d_x, d_y, M,   \
                                                                                  K, accum);        \
        break;
    switch (type) {
        GX_FAST_CASE(Q4_K)
        GX_FAST_CASE(Q5_K)
        GX_FAST_CASE(Q3_K)
        GX_FAST_CASE(Q6_K)
        GX_FAST_CASE(IQ4_XS)
        case gx::kT_Q2_0:
            q2_0_gemv_kernel<<<blocks, wpb * 32, 0, stream>>>(W, d_x, d_y, M, K, accum);
            break;
        default:
            return true;   // not handled; caller falls back
    }
#undef GX_FAST_CASE
    if (handled) *handled = true;
    return hipSuccess == hipGetLastError();
}

/// R rows per warp (\R\ in {1,2,4,8}) for the same types as gemv_fast().  Bit-exact: the
/// per-row arithmetic order is untouched, only the x stripe is shared between the rows.
inline bool gemv_fastr(uint32_t type, const void* d_W, const float* d_x, float* d_y, int64_t M,
                       int64_t K, int accum, int R, hipStream_t stream, bool* handled) {
    if (handled) *handled = false;
    if (M <= 0 || K <= 0 || (K & 255) != 0) return true;
    const uint8_t* W = (const uint8_t*)d_W;
#define GX_FASTR(TY)                                                                           \
    switch (R) {                                                                               \
        case 1: launch_fast_n<TY, 1>(W, d_x, d_y, M, K, accum, stream); break;                  \
        case 2: launch_fast_n<TY, 2>(W, d_x, d_y, M, K, accum, stream); break;                  \
        case 4: launch_fast_n<TY, 4>(W, d_x, d_y, M, K, accum, stream); break;                  \
        case 8: launch_fast_n<TY, 8>(W, d_x, d_y, M, K, accum, stream); break;                  \
        default: return true;                                                                   \
    }
    switch (type) {
        case gx::kT_Q4_K: GX_FASTR(gx::kT_Q4_K); break;
        case gx::kT_Q5_K: GX_FASTR(gx::kT_Q5_K); break;
        case gx::kT_Q3_K: GX_FASTR(gx::kT_Q3_K); break;
        case gx::kT_Q6_K: GX_FASTR(gx::kT_Q6_K); break;
        case gx::kT_IQ4_XS: GX_FASTR(gx::kT_IQ4_XS); break;
        default: return true;
    }
#undef GX_FASTR
    if (handled) *handled = true;
    return hipSuccess == hipGetLastError();
}

// 44.14 Step 3.2: native Q2_0 (18 B / 64 values: f16 d + qs[16]) -> Q2SoA
// (codes[M][K/4] then f16 scales[M][K/64]).  The 16 code bytes of every block are copied
// verbatim -- the two layouts agree on the per-block code order (byte t of the block holds the
// 2-bit codes of values 4t..4t+3, which is exactly the dword the SoA kernel reads) -- so the
// decoded weights are bit-identical by construction; only the accumulation order changes.
// 4.44x smaller than the I8SoA form it replaces (0.28125 vs 1.25 B/weight).
inline bool q2soa_repack(const void* src, uint32_t ty, int64_t K, int64_t M,
                         std::vector<uint8_t>& dst, std::string* err) {
    if (ty != gx::kT_Q2_0) {
        if (err && err->empty()) *err = "q2soa_repack: source is not Q2_0";
        return false;
    }
    if ((K & 63) != 0 || K <= 0 || M <= 0) {
        if (err && err->empty()) *err = "q2soa_repack: K must be a multiple of 64";
        return false;
    }
    const int64_t nb = K >> 6;                  // 64-value blocks per row
    const int64_t cpr = K >> 2;                 // code bytes per row
    dst.assign((size_t)(M * cpr) + (size_t)(M * nb) * 2, 0);
    uint8_t* codes = dst.data();
    uint16_t* scales = (uint16_t*)(dst.data() + (size_t)(M * cpr));
    const uint8_t* s = (const uint8_t*)src;
    for (int64_t r = 0; r < M; ++r) {
        const uint8_t* srow = s + (size_t)r * (size_t)nb * 18;
        uint8_t* crow = codes + (size_t)r * (size_t)cpr;
        uint16_t* drow = scales + (size_t)r * (size_t)nb;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* bp = srow + b * 18;
            __builtin_memcpy(crow + b * 16, bp + 2, 16);
            drow[b] = (uint16_t)((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
        }
    }
    // exact self-check: for the first and the last row, every block's compact code bytes and f16
    // scale must be a byte-for-byte copy of the native block
    const int64_t rows[2] = {0, M - 1};
    for (int k = 0; k < 2; ++k) {
        const int64_t r = rows[k];
        const uint8_t* srow = s + (size_t)r * (size_t)nb * 18;
        const uint8_t* crow = codes + (size_t)r * (size_t)cpr;
        const uint16_t* drow = scales + (size_t)r * (size_t)nb;
        for (int64_t b = 0; b < nb; ++b) {
            const uint8_t* bp = srow + b * 18;
            const uint16_t db = (uint16_t)((uint16_t)bp[0] | ((uint16_t)bp[1] << 8));
            if (drow[b] != db || __builtin_memcmp(crow + b * 16, bp + 2, 16) != 0) {
                if (err) *err = "q2soa_repack: compact layout does not reproduce the native block";
                return false;
            }
        }
    }
    return true;
}

inline bool q2soa_gemv(const void* d_W, const float* d_x, float* d_y, int64_t M, int64_t K,
                       int accum, hipStream_t stream) {
    if ((K & 63) != 0 || M <= 0 || K <= 0) return false;
    const int wpb = fast_warps_per_block(M);
    const int blocks = (int)((M + wpb - 1) / wpb);
    q2soa_gemv_kernel<<<blocks, wpb * 32, 0, stream>>>((const uint8_t*)d_W, d_x, d_y, M, K,
                                                       accum);
    return hipSuccess == hipGetLastError();
}

inline bool q4soa_gemv(const void* d_W, const float* d_x, float* d_y, int64_t M, int64_t K,
                       int accum, hipStream_t stream) {
    if ((K & 31) != 0 || M <= 0 || K <= 0) return false;
    const int wpb = fast_warps_per_block(M);
    const int blocks = (int)((M + wpb - 1) / wpb);
    q4soa_gemv_kernel<<<blocks, wpb * 32, 0, stream>>>((const uint8_t*)d_W, d_x, d_y, M, K,
                                                       accum);
    return hipSuccess == hipGetLastError();
}

// §44.9: LDS-staged variant (8 rows per block, x staged once).  Same result bit-for-bit as
// q4soa_gemv above; use it whenever M is large enough to amortise the staging loop.
inline bool q4soa_gemv_lds(const void* d_W, const float* d_x, float* d_y, int64_t M, int64_t K,
                           int accum, hipStream_t stream) {
    if ((K & 31) != 0 || M <= 0 || K <= 0 || K > 16384) return false;
    const int blocks = (int)((M + 7) / 8);
    q4soa_gemv_lds_kernel<<<blocks, 256, (size_t)K * sizeof(float), stream>>>(
        (const uint8_t*)d_W, d_x, d_y, M, K, accum);
    return hipSuccess == hipGetLastError();
}

}  // namespace gxf
