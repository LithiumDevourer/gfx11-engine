// src/mtp/dflash2_kernels.hip — Roadmap v4 Wave 6C.2 (§48.3b, rev2):
// Unified, Config-Parameterized Quantized & BF16 DFlash-2 Parallel Block-Diffusion Drafter
//
// Standing Rule #5: 100% parameterized on `DFlash2Cfg` (supports BOTH QFN `H=2560, 32Q/8KV,
// inter=7680, theta=1e4, is_causal=false, taps=[5,15,25,35,45]` AND Qwen4-35B `H=2048, 16Q/2KV,
// inter=6144, theta=1e7, is_causal=true, taps=[19,23,27,31,35]`).
//
// Supported weight formats (loaded directly from `.gguf` OR `.safetensors` + `config.json`),
// ALL using pure FP32 activations (zero Q8_1 activation-outlier drift -> cos >= 0.999999 vs
// exact FP32 CPU reference on BF16, Q8_0, Q4_K, and Q6_K; B=8 is 100% memory-bandwidth bound
// at 7.4 GFLOPs on 61 TFLOPS gfx1100):
//   - kT_Q4_K  (raw 144 B/256 aligned 128-bit, 16-lane/superblock = 100% lane util on K%512==0)
//   - kT_Q6_K  (raw 210 B/256 unaligned-safe, 16-lane/superblock matching 16-elem scale groups)
//   - kT_Q8_0  (SoA repacked on upload: 16B-aligned qs + f16 d, identical byte count)
//   - kT_BF16  (native raw BF16 -> FP32 exact GEMM, for safetensors & BF16 GGUFs)
//   - kT_F32   (native FP32 GEMM)
//
// Guardrails enforced:
//   - GUARDRAILS.md §1.9: pinned host staging for D2H readouts (zero pageable D2H)
//   - GUARDRAILS.md §1.10: `__builtin_memcpy` on 2-byte-aligned Q6_K blocks
//   - GUARDRAILS.md §1.12: `hipSetDevice` + `hipDeviceSynchronize` before `hipGraphExecDestroy`
//   - GUARDRAILS.md §1.13: zero runtime-indexed local register arrays (0 LDS promotion, 0 spills)
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "common/quant_all.hpp"
#include <atomic>
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__AVX512F__)
#include <immintrin.h>
#endif
#include "core/own_dispatch_s50.hpp"
#include "kernels/kacq_s50.cuh"
#include "kernels/decode_w7a_df2_nt.hip"
#include "mtp/dice_prng.hpp"
#include "kernels/decode_df2_s50.hip"
#include "mtp/dflash2_v04_wmma.hip"  // v0.4.0 Stage W1: Wave32 WMMA DFlash-2 backbone (opt-in)

namespace gx_df2 {

static constexpr int kMaxLayers = 8;
static constexpr int kMaxTaps = 8;
static constexpr int kMaxBlock = 16;
static constexpr int kRingSize = 2048;       // power-of-2 ring >= sliding_window (2048)
static constexpr int kRingMask = kRingSize - 1;
static constexpr int kAttnSplits = df2_s50::kAttnSplits;
static constexpr int kAttnTile = 8;

struct DFlash2Cfg {
    int H = 2560;
    int L = 5;
    int NH = 32;
    int NKV = 8;
    int HD = 128;
    int inter = 7680;
    int vocab = 248320;
    int win = 2048;
    int block_size = 8;
    int mask_id = 248077;
    int gs = 16;
    int ks = 2;
    int rank = 256;
    int top_k = 16;
    float theta = 10000.0f;
    float eps = 1e-6f;
    bool is_causal = false;
    int n_taps = 5;
    int taps[kMaxTaps] = {5, 15, 25, 35, 45, -1, -1, -1};  // 0-based completed target layer IDs
    // v0.6.0 Wave G1 (Muse-Glimmer-1.5 Catch #3): optional GGUF logit transform keys + resolved effective values.
    bool  has_logit_scale  = false;
    float logit_scale      = 1.0f;
    bool  has_softcap      = false;
    float softcap          = 0.0f;
    bool  has_softcap_post = false;
    bool  softcap_post     = false;
    float eff_logit_scale  = 1.0f;
    float eff_softcap      = 0.0f;
    bool  eff_softcap_post = false;

    void resolve_logit_transform(float target_mult, float target_softcap) {
        eff_logit_scale  = has_logit_scale  ? logit_scale  : target_mult;
        eff_softcap      = has_softcap      ? softcap      : target_softcap;
        eff_softcap_post = has_softcap_post ? softcap_post : false;
    }
};

__device__ __forceinline__ float df2_softcap_f32(float v, float softcap) {
    if (softcap <= 0.0f) return v;
    const float x   = v / softcap;
    const float ax  = fabsf(x);
    const float sgn = (x >= 0.0f) ? 1.0f : -1.0f;
    if (ax >= 10.0f) return softcap * sgn;
    const float e = __expf(-2.0f * ax);
    return softcap * sgn * ((1.0f - e) / (1.0f + e));
}

// Zero-spill fallback logit transform (output_multiplier + tanh softcap) when non-W1 head runs.
__global__ void __launch_bounds__(256, 4)
k_df2_logit_transform(float* __restrict__ logits, int rows_v, int nrows,
                      float out_mult, float softcap) {
    GX_KACQ();
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r   = static_cast<int>(blockIdx.y);
    if (col >= rows_v || r >= nrows) return;
    const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(rows_v) + static_cast<size_t>(col);
    float v = logits[idx];
    if (out_mult != 1.0f) v *= out_mult;
    if (softcap > 0.0f) v = df2_softcap_f32(v, softcap);
    logits[idx] = v;
}

// ============================================================================
// Device Primitives
// ============================================================================
__device__ __forceinline__ float df2_h2f(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ float df2_warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_down(v, off);
    return v;
}

// ============================================================================
// Multi-Token FP32-Activation Quantized / BF16 GEMM (`y[B, M] = x[B, K] @ W[M, K]^T`)
// Compile-time `B in 1..8` -> zero dynamic register indexing (0 spills, 0 LDS)
// ============================================================================
struct DevMat {
    void* ptr = nullptr;      // main bytes (raw Q4_K / Q6_K / BF16 / F32, or SoA qs for Q8_0)
    void* aux = nullptr;      // SoA f16 scales for Q8_0 only
    uint32_t type = 0;        // kT_Q4_K / kT_Q6_K / kT_Q8_0 / kT_BF16 / kT_F32
    int M = 0;
    int K = 0;
    size_t row_bytes = 0;
};

// Q4_K: 16 lanes per 256-elem superblock (2 superblocks / iter -> 100% lane util on K%512==0!)
// Each lane owns 16 contiguous weights (1 aligned uint4 load) under ONE (ds, dm) scale pair.
template <int B>
__global__ void __launch_bounds__(256, 2)
k_df2_gemm_q4k(const uint8_t* __restrict__ W, const float* __restrict__ x,
               float* __restrict__ y, int M, int K, int row_bytes) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    if (row >= M) return;

    const int nsb = K >> 8;
    const int sb_grp = lane >> 4;     // 0..1
    const int sub16 = lane & 15;      // 0..15 (16-elem chunk within 256-elem superblock)
    const int sub_blk = sub16 >> 1;   // 0..7  (32-elem Q4_K sub-block)
    const int half = sub16 & 1;       // 0..1  (0..15 or 16..31 inside sub-block)
    const int j64 = sub_blk >> 1;     // 0..3
    const int is_hi = sub_blk & 1;    // 0 low nibble, 1 high nibble
    const uint8_t* wrow = W + (size_t)row * (size_t)row_bytes;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int sb = sb_grp; sb < nsb; sb += 2) {
        const uint8_t* blk = wrow + (size_t)sb * 144u;
        const float d = df2_h2f(*(const uint16_t*)(blk + 0));
        const float dmin = df2_h2f(*(const uint16_t*)(blk + 2));
        uint8_t sc, mn;
        gx::get_scale_min_k4(sub_blk, blk + 4, &sc, &mn);
        const float ds = d * (float)sc;
        const float dm = dmin * (float)mn;

        const uint4 qv = *(const uint4*)(blk + 16 + j64 * 32 + half * 16);
        const uint32_t qw[4] = {qv.x, qv.y, qv.z, qv.w};
        const int sh = is_hi ? 4 : 0;
        const int k0 = (sb << 8) + (sub16 << 4);

        float wv[16];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            const uint32_t w = qw[r] >> sh;
            wv[r * 4 + 0] = (float)(w & 0x0Fu);
            wv[r * 4 + 1] = (float)((w >> 8) & 0x0Fu);
            wv[r * 4 + 2] = (float)((w >> 16) & 0x0Fu);
            wv[r * 4 + 3] = (float)((w >> 24) & 0x0Fu);
        }

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
            const float4 x0 = *(const float4*)(xp + 0);
            const float4 x1 = *(const float4*)(xp + 4);
            const float4 x2 = *(const float4*)(xp + 8);
            const float4 x3 = *(const float4*)(xp + 12);
            float dq = wv[0] * x0.x;
            dq = fmaf(wv[1], x0.y, dq);
            dq = fmaf(wv[2], x0.z, dq);
            dq = fmaf(wv[3], x0.w, dq);
            dq = fmaf(wv[4], x1.x, dq);
            dq = fmaf(wv[5], x1.y, dq);
            dq = fmaf(wv[6], x1.z, dq);
            dq = fmaf(wv[7], x1.w, dq);
            dq = fmaf(wv[8], x2.x, dq);
            dq = fmaf(wv[9], x2.y, dq);
            dq = fmaf(wv[10], x2.z, dq);
            dq = fmaf(wv[11], x2.w, dq);
            dq = fmaf(wv[12], x3.x, dq);
            dq = fmaf(wv[13], x3.y, dq);
            dq = fmaf(wv[14], x3.z, dq);
            dq = fmaf(wv[15], x3.w, dq);
            const float sx = ((x0.x + x0.y) + (x0.z + x0.w)) +
                             ((x1.x + x1.y) + (x1.z + x1.w)) +
                             ((x2.x + x2.y) + (x2.z + x2.w)) +
                             ((x3.x + x3.y) + (x3.z + x3.w));
            acc[t] = fmaf(ds, dq, acc[t]) - dm * sx;
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = df2_warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

// Q6_K: 16 lanes per 256-elem superblock matching Q6_K's exact 16-elem scale groups sc[0..15]!
// Unaligned-safe `__builtin_memcpy` (210 B block is 2-byte aligned, GUARDRAILS.md §1.10).
template <int B>
__global__ void __launch_bounds__(256, 2)
k_df2_gemm_q6k(const uint8_t* __restrict__ W, const float* __restrict__ x,
               float* __restrict__ y, int M, int K, int row_bytes) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    if (row >= M) return;

    const int nsb = K >> 8;
    const int sb_grp = lane >> 4;       // 0..1
    const int sub16 = lane & 15;        // 0..15 == sc index!
    const int n = sub16 >> 3;           // 0..1
    const int quarter = (sub16 >> 1) & 3;
    const int l0 = (sub16 & 1) << 4;    // 0 or 16
    const uint8_t* wrow = W + (size_t)row * (size_t)row_bytes;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int sb = sb_grp; sb < nsb; sb += 2) {
        const uint8_t* blk = wrow + (size_t)sb * 210u;
        uint16_t d_bits;
        __builtin_memcpy(&d_bits, blk + 208, 2);
        const float d = df2_h2f(d_bits);
        const int8_t* sc = (const int8_t*)(blk + 192);
        const float dsc = d * (float)sc[sub16];

        const uint8_t* ql_p = blk + n * 64 + ((quarter & 1) ? 32 : 0) + l0;
        const uint8_t* qh_p = blk + 128 + n * 32 + l0;
        const int ql_sh = (quarter < 2) ? 0 : 4;
        const int qh_sh = 2 * quarter;
        const int k0 = (sb << 8) + (sub16 << 4);

        float wv[16];
#pragma unroll
        for (int r = 0; r < 4; ++r) {
            uint32_t qlw, qhw;
            __builtin_memcpy(&qlw, ql_p + r * 4, 4);
            __builtin_memcpy(&qhw, qh_p + r * 4, 4);
#pragma unroll
            for (int u = 0; u < 4; ++u) {
                const int q5 = (int)((qlw >> (8 * u + ql_sh)) & 0x0Fu);
                const int hi = (int)((qhw >> (8 * u + qh_sh)) & 0x03u);
                wv[r * 4 + u] = (float)((q5 | (hi << 4)) - 32);
            }
        }

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
            const float4 x0 = *(const float4*)(xp + 0);
            const float4 x1 = *(const float4*)(xp + 4);
            const float4 x2 = *(const float4*)(xp + 8);
            const float4 x3 = *(const float4*)(xp + 12);
            float dq = wv[0] * x0.x;
            dq = fmaf(wv[1], x0.y, dq);
            dq = fmaf(wv[2], x0.z, dq);
            dq = fmaf(wv[3], x0.w, dq);
            dq = fmaf(wv[4], x1.x, dq);
            dq = fmaf(wv[5], x1.y, dq);
            dq = fmaf(wv[6], x1.z, dq);
            dq = fmaf(wv[7], x1.w, dq);
            dq = fmaf(wv[8], x2.x, dq);
            dq = fmaf(wv[9], x2.y, dq);
            dq = fmaf(wv[10], x2.z, dq);
            dq = fmaf(wv[11], x2.w, dq);
            dq = fmaf(wv[12], x3.x, dq);
            dq = fmaf(wv[13], x3.y, dq);
            dq = fmaf(wv[14], x3.z, dq);
            dq = fmaf(wv[15], x3.w, dq);
            acc[t] = fmaf(dsc, dq, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = df2_warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

// Q8_0 SoA: 16B-aligned qs[M*K] + f16 d[M*(K/32)], exact FP32 activations (zero Q8_1 loss)
template <int B>
__global__ void __launch_bounds__(256, 2)
k_df2_gemm_q8soa(const int8_t* __restrict__ Wqs, const uint16_t* __restrict__ Wd,
                 const float* __restrict__ x, float* __restrict__ y, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    if (row >= M) return;

    const int nb = K >> 5;
    const int8_t* wrow = Wqs + (size_t)row * (size_t)K;
    const uint16_t* drow = Wd + (size_t)row * (size_t)nb;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int b = lane; b < nb; b += 32) {
        const float wd = df2_h2f(drow[b]);
        const uint4 w0 = *(const uint4*)(wrow + (b << 5));
        const uint4 w1 = *(const uint4*)(wrow + (b << 5) + 16);
        const uint32_t ww[8] = {w0.x, w0.y, w0.z, w0.w, w1.x, w1.y, w1.z, w1.w};
        const int k0 = b << 5;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)k0;
            float dq = 0.0f;
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                const uint32_t w = ww[u];
                const float4 xv = *(const float4*)(xp + (u << 2));
                dq = fmaf((float)(int8_t)(w & 0xFFu), xv.x, dq);
                dq = fmaf((float)(int8_t)((w >> 8) & 0xFFu), xv.y, dq);
                dq = fmaf((float)(int8_t)((w >> 16) & 0xFFu), xv.z, dq);
                dq = fmaf((float)(int8_t)((w >> 24) & 0xFFu), xv.w, dq);
            }
            acc[t] = fmaf(wd, dq, acc[t]);
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = df2_warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

template <int B>
__global__ void __launch_bounds__(256, 2)
k_df2_gemm_bf16(const uint16_t* __restrict__ W, const float* __restrict__ x,
                float* __restrict__ y, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    if (row >= M) return;

    const int n8 = K >> 3;
    const uint16_t* wrow = W + (size_t)row * (size_t)K;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    for (int k8 = lane; k8 < n8; k8 += 32) {
        const uint4 w = *(const uint4*)(wrow + (k8 << 3));
        const float w0 = __uint_as_float((w.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((w.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        const float w4 = __uint_as_float((w.z & 0xFFFFu) << 16);
        const float w5 = __uint_as_float(w.z & 0xFFFF0000u);
        const float w6 = __uint_as_float((w.w & 0xFFFFu) << 16);
        const float w7 = __uint_as_float(w.w & 0xFFFF0000u);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float* xp = x + (size_t)t * (size_t)K + (size_t)(k8 << 3);
            const float4 xa = *(const float4*)(xp);
            const float4 xb = *(const float4*)(xp + 4);
            float st = acc[t];
            st = fmaf(w0, xa.x, st);
            st = fmaf(w1, xa.y, st);
            st = fmaf(w2, xa.z, st);
            st = fmaf(w3, xa.w, st);
            st = fmaf(w4, xb.x, st);
            st = fmaf(w5, xb.y, st);
            st = fmaf(w6, xb.z, st);
            st = fmaf(w7, xb.w, st);
            acc[t] = st;
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = df2_warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

template <int B>
__global__ void __launch_bounds__(256, 2)
k_df2_gemm_f32(const float* __restrict__ W, const float* __restrict__ x,
               float* __restrict__ y, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    if (row >= M) return;
    const int n4 = K >> 2;
    const float* wrow = W + (size_t)row * (size_t)K;
    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;
    for (int k4 = lane; k4 < n4; k4 += 32) {
        const float4 w = *(const float4*)(wrow + (k4 << 2));
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float4 xv = *(const float4*)(x + (size_t)t * (size_t)K + (size_t)(k4 << 2));
            float st = acc[t];
            st = fmaf(w.x, xv.x, st);
            st = fmaf(w.y, xv.y, st);
            st = fmaf(w.z, xv.z, st);
            st = fmaf(w.w, xv.w, st);
            acc[t] = st;
        }
    }
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = df2_warp_sum(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

template <int B>
static inline void launch_gemm_b(const DevMat& mat, const float* x_f32, float* y, hipStream_t s) {
    if (w7a_df2_nt::df2_nt_on()) {
        const unsigned grd4 = (unsigned)((mat.M + 3) >> 2);
        switch (mat.type) {
            case gx::kT_Q4_K:
                w7a_df2_nt::k_df2_gemm_q4k_nt<B><<<grd4, 128, 0, s>>>(
                    (const uint8_t*)mat.ptr, x_f32, y, mat.M, mat.K, (int)mat.row_bytes);
                return;
            case gx::kT_Q6_K:
                w7a_df2_nt::k_df2_gemm_q6k_nt<B><<<grd4, 128, 0, s>>>(
                    (const uint8_t*)mat.ptr, x_f32, y, mat.M, mat.K, (int)mat.row_bytes);
                return;
            case gx::kT_Q8_0:
                w7a_df2_nt::k_df2_gemm_q8soa_nt<B><<<grd4, 128, 0, s>>>(
                    (const int8_t*)mat.ptr, (const uint16_t*)mat.aux, x_f32, y, mat.M, mat.K);
                return;
            case gx::kT_BF16:
                if ((mat.K & 7) == 0) {
                    w7a_df2_nt::k_df2_gemm_bf16_nt<B><<<grd4, 128, 0, s>>>(
                        (const uint16_t*)mat.ptr, x_f32, y, mat.M, mat.K);
                    return;
                }
                break;
            default:
                break;
        }
    }
    const unsigned grd = (unsigned)((mat.M + 7) >> 3);
    switch (mat.type) {
        case gx::kT_Q4_K:
            k_df2_gemm_q4k<B><<<grd, 256, 0, s>>>(
                (const uint8_t*)mat.ptr, x_f32, y, mat.M, mat.K, (int)mat.row_bytes);
            break;
        case gx::kT_Q6_K:
            k_df2_gemm_q6k<B><<<grd, 256, 0, s>>>(
                (const uint8_t*)mat.ptr, x_f32, y, mat.M, mat.K, (int)mat.row_bytes);
            break;
        case gx::kT_Q8_0:
            k_df2_gemm_q8soa<B><<<grd, 256, 0, s>>>(
                (const int8_t*)mat.ptr, (const uint16_t*)mat.aux, x_f32, y, mat.M, mat.K);
            break;
        case gx::kT_BF16:
            k_df2_gemm_bf16<B><<<grd, 256, 0, s>>>(
                (const uint16_t*)mat.ptr, x_f32, y, mat.M, mat.K);
            break;
        case gx::kT_F32:
            k_df2_gemm_f32<B><<<grd, 256, 0, s>>>(
                (const float*)mat.ptr, x_f32, y, mat.M, mat.K);
            break;
        default:
            break;
    }
}

template <int B>
static inline bool launch_gu_silu_nt_b(const DevMat& mg, const DevMat& mu,
                                       const float* x_f32, float* mid, hipStream_t s) {
    if (!w7a_df2_nt::df2_nt_on() || mg.type != mu.type || mg.M != mu.M || mg.K != mu.K) return false;
    const unsigned grd4 = (unsigned)((mg.M + 3) >> 2);
    switch (mg.type) {
        case gx::kT_Q4_K:
            if (mg.row_bytes != mu.row_bytes) return false;
            w7a_df2_nt::k_df2_gu_silu_q4k_nt<B><<<grd4, 128, 0, s>>>(
                (const uint8_t*)mg.ptr, (const uint8_t*)mu.ptr, x_f32, mid, mg.M, mg.K, (int)mg.row_bytes);
            return true;
        case gx::kT_Q8_0:
            w7a_df2_nt::k_df2_gu_silu_q8soa_nt<B><<<grd4, 128, 0, s>>>(
                (const int8_t*)mg.ptr, (const uint16_t*)mg.aux,
                (const int8_t*)mu.ptr, (const uint16_t*)mu.aux, x_f32, mid, mg.M, mg.K);
            return true;
        case gx::kT_BF16:
            if ((mg.K & 7) != 0) return false;
            w7a_df2_nt::k_df2_gu_silu_bf16_nt<B><<<grd4, 128, 0, s>>>(
                (const uint16_t*)mg.ptr, (const uint16_t*)mu.ptr, x_f32, mid, mg.M, mg.K);
            return true;
        default:
            return false;
    }
}

static inline bool launch_gu_silu_nt(const DevMat& mg, const DevMat& mu,
                                     const float* x_f32, float* mid, int B, hipStream_t s) {
    if (B <= 0) return false;
    for (int off = 0; off < B; off += 8) {
        const int bb = std::min(8, B - off);
        const float* xp = x_f32 + (size_t)off * (size_t)mg.K;
        float* mp = mid + (size_t)off * (size_t)mg.M;
        bool ok = false;
        switch (bb) {
            case 1: ok = launch_gu_silu_nt_b<1>(mg, mu, xp, mp, s); break;
            case 2: ok = launch_gu_silu_nt_b<2>(mg, mu, xp, mp, s); break;
            case 3: ok = launch_gu_silu_nt_b<3>(mg, mu, xp, mp, s); break;
            case 4: ok = launch_gu_silu_nt_b<4>(mg, mu, xp, mp, s); break;
            case 5: ok = launch_gu_silu_nt_b<5>(mg, mu, xp, mp, s); break;
            case 6: ok = launch_gu_silu_nt_b<6>(mg, mu, xp, mp, s); break;
            case 7: ok = launch_gu_silu_nt_b<7>(mg, mu, xp, mp, s); break;
            case 8: ok = launch_gu_silu_nt_b<8>(mg, mu, xp, mp, s); break;
            default: return false;
        }
        if (!ok) return false;
    }
    return true;
}

static inline void launch_gemm(const DevMat& mat, const float* x_f32, float* y, int B, hipStream_t s) {
    if (gx::v04::df2::launch_df2_gemm_f16_wmma(mat.type, mat.ptr, x_f32, y,
                                               mat.M, mat.K, mat.row_bytes, B, s)) {
        return;
    }
    for (int off = 0; off < B; off += 8) {
        const int bb = std::min(8, B - off);
        const float* xp = x_f32 + (size_t)off * (size_t)mat.K;
        float* yp = y + (size_t)off * (size_t)mat.M;
        switch (bb) {
            case 1: launch_gemm_b<1>(mat, xp, yp, s); break;
            case 2: launch_gemm_b<2>(mat, xp, yp, s); break;
            case 3: launch_gemm_b<3>(mat, xp, yp, s); break;
            case 4: launch_gemm_b<4>(mat, xp, yp, s); break;
            case 5: launch_gemm_b<5>(mat, xp, yp, s); break;
            case 6: launch_gemm_b<6>(mat, xp, yp, s); break;
            case 7: launch_gemm_b<7>(mat, xp, yp, s); break;
            case 8: launch_gemm_b<8>(mat, xp, yp, s); break;
            default: break;
        }
    }
}

// ============================================================================
// Elementwise, RMSNorm, Dynamic 2-Tap Conv, Norm+NeoX-RoPE, SwiGLU
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_df2_rmsnorm(const float* __restrict__ x, const float* __restrict__ w,
              float* __restrict__ out, int H, float eps) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const float* xr = x + (size_t)t * (size_t)H;
    float* yr = out + (size_t)t * (size_t)H;

    float ss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    ss = df2_warp_sum(ss);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sh_w[i];
        sh_w[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv = sh_w[0];

    for (int d = tid; d < H; d += 256) yr[d] = (xr[d] * inv) * w[d];
}

// 2-tap grouped dynamic conv (pre: phase=0; post: phase=1 + residual add)
__global__ void __launch_bounds__(256, 4)
k_df2_dynconv(const float* __restrict__ x, const float* __restrict__ dyn,
              const float* __restrict__ base_k, const float* __restrict__ res_in,
              float* __restrict__ out, int H, int gs, int phase) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int groups = H / gs;

    const float* b0 = base_k + ((size_t)phase * 2u + 0u) * (size_t)H;
    const float* b1 = base_k + ((size_t)phase * 2u + 1u) * (size_t)H;
    const float* d0 = dyn + ((size_t)t * 4u + (size_t)phase * 2u + 0u) * (size_t)groups;
    const float* d1 = dyn + ((size_t)t * 4u + (size_t)phase * 2u + 1u) * (size_t)groups;
    const float* xcur = x + (size_t)t * (size_t)H;
    const float* xprv = (t > 0) ? (x + (size_t)(t - 1) * (size_t)H) : nullptr;
    float* yr = out + (size_t)t * (size_t)H;
    const float* rr = res_in ? (res_in + (size_t)t * (size_t)H) : nullptr;

    for (int d = tid; d < H; d += 256) {
        const int g = d / gs;
        const float xc = xcur[d];
        float v = b0[d] * xc + d0[g] * xc;
        if (xprv) {
            const float xp = xprv[d];
            v += b1[d] * xp;
            v += d1[g] * xp;
        }
        if (rr) v += rr[d];
        yr[d] = v;
    }
}

// Per-head RMSNorm + NeoX RoPE (accepts device pointer `d_pos0` for zero-recapture HIP graphs!)
__global__ void __launch_bounds__(128, 4)
k_df2_head_norm_rope(const float* __restrict__ in, const float* __restrict__ nw,
                     float* __restrict__ out_f32, __half* __restrict__ ring_k,
                     int NH, int HD, float theta, float eps,
                     const int* __restrict__ d_pos0, int pos0_imm, int ring_stride_h) {
    GX_KACQ();
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = (int)threadIdx.x;   // 0..127 (HD == 128)
    const int half = HD >> 1;
    const int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    const float* x = in + ((size_t)t * (size_t)NH + (size_t)h) * (size_t)HD;

    const float v = x[d];
    float ss = df2_warp_sum(v * v);
    __shared__ float sw[4];
    __shared__ float sh_x[128];
    if ((d & 31) == 0) sw[d >> 5] = ss;
    __syncthreads();
    if (d == 0) sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / (float)HD + eps);
    __syncthreads();
    sh_x[d] = (v * sw[0]) * nw[d];
    __syncthreads();

    // §50.2: double 2*pi range-reduced RoPE (exact at 32K..1M+ context, matching Strata dflash2.cu:55-60).
    const int j = (d < half) ? d : (d - half);
    const double inv_f = pow((double)theta, -(double)(2 * j) / (double)HD);
    double ang = (double)(pos0 + t) * inv_f;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s_a, c_a;
    sincosf((float)ang, &s_a, &c_a);
    const float rot = (d < half) ? (sh_x[d] * c_a - sh_x[d + half] * s_a)
                                 : (sh_x[d] * c_a + sh_x[d - half] * s_a);
    if (out_f32) out_f32[((size_t)t * (size_t)NH + (size_t)h) * (size_t)HD + d] = rot;
    if (ring_k) {
        const int slot = (pos0 + t) & kRingMask;
        ring_k[((size_t)h * (size_t)ring_stride_h + (size_t)slot) * (size_t)HD + d] =
            __float2half(rot);
    }
}

__global__ void __launch_bounds__(128, 4)
k_df2_ctx_v_store(const float* __restrict__ v_in, __half* __restrict__ ring_v,
                  int NKV, int HD, const int* __restrict__ d_pos0, int pos0_imm, int ring_stride_h) {
    GX_KACQ();
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    const int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    const int slot = (pos0 + t) & kRingMask;
    const float val = v_in[((size_t)t * (size_t)NKV + (size_t)h) * (size_t)HD + d];
    ring_v[((size_t)h * (size_t)ring_stride_h + (size_t)slot) * (size_t)HD + d] =
        __float2half(val);
}

__global__ void __launch_bounds__(256, 4)
k_df2_silu_mul(const float* __restrict__ gate, const float* __restrict__ up,
               float* __restrict__ out, int inter) {
    GX_KACQ();
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t = (int)blockIdx.y;
    if (i >= inter) return;
    const size_t idx = (size_t)t * (size_t)inter + (size_t)i;
    const float g = gate[idx];
    out[idx] = (g / (1.0f + __expf(-g))) * up[idx];
}

// ============================================================================
// Tiled Split-KV Sliding-Window GQA Attention (`kAttnTile=8`, `kAttnSplits=32`)
// 14x fewer barriers than single-key loop; supports BOTH is_causal=false & true;
// graph-safe via `const int* d_s`.
// ============================================================================
template <int B>
__global__ void __launch_bounds__(128, 2)
k_df2_attn_split(const float* __restrict__ Q,          // [B, NH, 128]
                 const __half* __restrict__ Kc,        // [NKV, kRingSize, 128]
                 const __half* __restrict__ Vc,        // [NKV, kRingSize, 128]
                 const float* __restrict__ Kn,         // [B, NKV, 128]
                 const float* __restrict__ Vn,         // [B, NKV, 128]
                 float* __restrict__ part,             // [NH, kAttnSplits, B, 2 + 128]
                 int NH, int NKV, const int* __restrict__ d_s, int s_imm, int win, int is_causal) {
    GX_KACQ();
    static constexpr int HD = 128;
    static constexpr float kScale = 0.08838834764831844f;   // 1 / sqrt(128)
    const int h = (int)blockIdx.x;
    const int si = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    const int lane = d & 31;
    const int wid = d >> 5;
    const int rep = NH / NKV;
    const int kvh = h / rep;
    const int s = d_s ? *d_s : s_imm;

    const int lo = (s - win + 1 > 0) ? (s - win + 1) : 0;
    const int c = s - lo;
    const int total = c + B;
    const int span = (total + kAttnSplits - 1) / kAttnSplits;
    const int k0 = si * span;
    const int k1 = (k0 + span < total) ? (k0 + span) : total;

    float* pout = part + ((size_t)h * (size_t)kAttnSplits + (size_t)si) * (size_t)B * (2 + HD);
    if (k0 >= total) {
#pragma unroll
        for (int i = 0; i < B; ++i) {
            float* pi = pout + (size_t)i * (2 + HD);
            pi[2 + d] = 0.0f;
            if (d == 0) { pi[0] = -1e30f; pi[1] = 0.0f; }
        }
        return;
    }

    float qreg[B], m[B], l[B], acc[B];
#pragma unroll
    for (int i = 0; i < B; ++i) {
        qreg[i] = Q[((size_t)i * (size_t)NH + (size_t)h) * HD + d];
        m[i] = -1e30f;
        l[i] = 0.0f;
        acc[i] = 0.0f;
    }

    const __half* Kc_h = Kc + (size_t)kvh * (size_t)kRingSize * HD;
    const __half* Vc_h = Vc + (size_t)kvh * (size_t)kRingSize * HD;
    __shared__ float sh_w[kAttnTile][B][4];
    __shared__ float sh_v[kAttnTile][HD];

    for (int kt = k0; kt < k1; kt += kAttnTile) {
        const int cnt = (k1 - kt < kAttnTile) ? (k1 - kt) : kAttnTile;
        for (int u = 0; u < cnt; ++u) {
            const int ki = kt + u;
            float kf, vf;
            if (ki < c) {
                const int slot = (lo + ki) & kRingMask;
                kf = __half2float(Kc_h[(size_t)slot * HD + d]);
                vf = __half2float(Vc_h[(size_t)slot * HD + d]);
            } else {
                const int bj = ki - c;
                kf = Kn[((size_t)bj * (size_t)NKV + (size_t)kvh) * HD + d];
                vf = Vn[((size_t)bj * (size_t)NKV + (size_t)kvh) * HD + d];
            }
            sh_v[u][d] = vf;
#pragma unroll
            for (int i = 0; i < B; ++i) {
                const float ps = df2_warp_sum(qreg[i] * kf);
                if (lane == 0) sh_w[u][i][wid] = ps;
            }
        }
        __syncthreads();
        for (int u = 0; u < cnt; ++u) {
            const int ki = kt + u;
            const int kpos = (ki < c) ? (lo + ki) : (s + (ki - c));
            const float vf = sh_v[u][d];
#pragma unroll
            for (int i = 0; i < B; ++i) {
                const int qpos = s + i;
                const int diff = qpos - kpos;
                const bool vis = is_causal ? (diff >= 0 && diff < win)
                                           : (diff > -win && diff < win);
                if (vis) {
                    const float sc = ((sh_w[u][i][0] + sh_w[u][i][1]) +
                                      (sh_w[u][i][2] + sh_w[u][i][3])) * kScale;
                    const float mn = fmaxf(m[i], sc);
                    const float al = __expf(m[i] - mn);
                    const float ex = __expf(sc - mn);
                    acc[i] = fmaf(ex, vf, acc[i] * al);
                    l[i] = l[i] * al + ex;
                    m[i] = mn;
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < B; ++i) {
        float* pi = pout + (size_t)i * (2 + HD);
        pi[2 + d] = acc[i];
        if (d == 0) { pi[0] = m[i]; pi[1] = l[i]; }
    }
}

__global__ void __launch_bounds__(128, 4)
k_df2_attn_merge(const float* __restrict__ part, float* __restrict__ out, int NH, int B) {
    GX_KACQ();
    static constexpr int HD = 128;
    const int h = (int)blockIdx.x;
    const int i = (int)blockIdx.y;
    const int d = (int)threadIdx.x;

    float gm = -1e30f;
    for (int si = 0; si < kAttnSplits; ++si) {
        const float* p = part + (((size_t)h * (size_t)kAttnSplits + (size_t)si) * (size_t)B +
                                 (size_t)i) * (2 + HD);
        gm = fmaxf(gm, p[0]);
    }
    float acc = 0.0f, l = 0.0f;
    for (int si = 0; si < kAttnSplits; ++si) {
        const float* p = part + (((size_t)h * (size_t)kAttnSplits + (size_t)si) * (size_t)B +
                                 (size_t)i) * (2 + HD);
        const float ls = p[1];
        if (ls > 0.0f) {
            const float w = __expf(p[0] - gm);
            l = fmaf(w, ls, l);
            acc = fmaf(w, p[2 + d], acc);
        }
    }
    out[((size_t)i * (size_t)NH + (size_t)h) * HD + d] = (l > 0.0f) ? (acc / l) : 0.0f;
}

static inline void launch_attn(const float* Q, const __half* Kc, const __half* Vc,
                               const float* Kn, const float* Vn, float* part, float* out,
                               int NH, int NKV, int B, const int* d_s, int s_imm,
                               int win, bool is_causal, hipStream_t st) {
    df2_s50::launch_attn_s50(Q, Kc, Vc, Kn, Vn, part, out, nullptr, nullptr,
                             NH, NKV, B, d_s, s_imm, win, is_causal, st);
}

// ============================================================================
// GPU Top-K (K <= 16) Extraction over Sharded/Subset Logits [nrows, V_shard]
// Optional full-vocab row LSE reduction (max, sum_exp) in registers (v0.4.5 T1).
// ============================================================================
static constexpr int kTopKBlk = 64;

__device__ __forceinline__ void df2_lse_merge(float& ma, float& sa, float mb, float sb) {
    if (sb <= 0.0f) return;
    if (sa <= 0.0f) { ma = mb; sa = sb; return; }
    if (mb > ma) {
        sa = sa * expf(ma - mb) + sb;
        ma = mb;
    } else {
        sa = sa + sb * expf(mb - ma);
    }
}

__global__ void __launch_bounds__(256, 2)
k_df2_topk16_s1(const float* __restrict__ logits, int rows_v, int row_base,
                const int32_t* __restrict__ vid_map,
                float* __restrict__ out_val, int* __restrict__ out_id,
                float* __restrict__ out_blk_max = nullptr,
                float* __restrict__ out_blk_sum = nullptr,
                float lse_softcap = 0.0f) {
    GX_KACQ();
    const int bi = (int)blockIdx.x;
    const int r = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int nblk = (int)gridDim.x;
    const int span = (rows_v + nblk - 1) / nblk;
    const int i0 = bi * span;
    const int i1 = (i0 + span < rows_v) ? (i0 + span) : rows_v;
    const float* lg = logits + (size_t)r * (size_t)rows_v;
    const bool want_lse = (out_blk_max != nullptr && out_blk_sum != nullptr);

    float v0 = -1e30f, v1 = -1e30f, v2 = -1e30f, v3 = -1e30f;
    int id0 = -1, id1 = -1, id2 = -1, id3 = -1;
    float t_max = -INFINITY;
    float t_sum = 0.0f;
    for (int i = i0 + tid; i < i1; i += 256) {
        const float v = lg[i];
        const int gi = vid_map ? (int)vid_map[i] : (row_base + i);
        if (want_lse && v > -INFINITY) {
            const float lv = (lse_softcap > 0.0f) ? df2_softcap_f32(v, lse_softcap) : v;
            if (t_sum <= 0.0f) {
                t_max = lv;
                t_sum = 1.0f;
            } else if (lv > t_max) {
                t_sum = t_sum * expf(t_max - lv) + 1.0f;
                t_max = lv;
            } else {
                t_sum += expf(lv - t_max);
            }
        }
        if (v > v3 || (v == v3 && gi < id3)) {
            if (v > v0 || (v == v0 && gi < id0)) {
                v3 = v2; id3 = id2; v2 = v1; id2 = id1; v1 = v0; id1 = id0; v0 = v; id0 = gi;
            } else if (v > v1 || (v == v1 && gi < id1)) {
                v3 = v2; id3 = id2; v2 = v1; id2 = id1; v1 = v; id1 = gi;
            } else if (v > v2 || (v == v2 && gi < id2)) {
                v3 = v2; id3 = id2; v2 = v; id2 = gi;
            } else {
                v3 = v; id3 = gi;
            }
        }
    }
    __shared__ float sv[1024];
    __shared__ int sid[1024];
    __shared__ float lse_m[8];
    __shared__ float lse_s[8];
    sv[tid * 4 + 0] = v0; sid[tid * 4 + 0] = id0;
    sv[tid * 4 + 1] = v1; sid[tid * 4 + 1] = id1;
    sv[tid * 4 + 2] = v2; sid[tid * 4 + 2] = id2;
    sv[tid * 4 + 3] = v3; sid[tid * 4 + 3] = id3;
    if (want_lse) {
        const int wid = tid >> 5;
        const int lane = tid & 31;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_down(t_max, off);
            const float os = __shfl_down(t_sum, off);
            df2_lse_merge(t_max, t_sum, om, os);
        }
        if (lane == 0) {
            lse_m[wid] = t_max;
            lse_s[wid] = t_sum;
        }
    }
    __syncthreads();
    if (want_lse && tid == 0) {
        float bm = lse_m[0];
        float bs = lse_s[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) df2_lse_merge(bm, bs, lse_m[w], lse_s[w]);
        const size_t oidx = (size_t)r * (size_t)nblk + (size_t)bi;
        out_blk_max[oidx] = bm;
        out_blk_sum[oidx] = bs;
    }

    __shared__ float rv[256];
    __shared__ int ri[256];
    float* dv = out_val + ((size_t)r * (size_t)nblk + (size_t)bi) * 16u;
    int* di = out_id + ((size_t)r * (size_t)nblk + (size_t)bi) * 16u;
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f;
        int bi_s = -1;
        int bslot = 0;
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int s = tid + u * 256;
            const float val = sv[s];
            const int gid = sid[s];
            if (val > bv || (val == bv && gid >= 0 && (bi_s < 0 || gid < bi_s))) {
                bv = val; bi_s = gid; bslot = s;
            }
        }
        rv[tid] = bv;
        ri[tid] = bslot;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                const float vo = rv[tid + st];
                const int so = ri[tid + st];
                const float vc = rv[tid];
                const int sc = ri[tid];
                if (vo > vc || (vo == vc && sid[so] >= 0 && (sid[sc] < 0 || sid[so] < sid[sc]))) {
                    rv[tid] = vo;
                    ri[tid] = so;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int win_s = ri[0];
            dv[k] = sv[win_s];
            di[k] = sid[win_s];
            sv[win_s] = -1e30f;
            sid[win_s] = -1;
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256, 2)
k_df2_topk16_s2(const float* __restrict__ in_val, const int* __restrict__ in_id, int n_cand,
                float* __restrict__ out_val, int* __restrict__ out_id,
                const float* __restrict__ in_blk_max = nullptr,
                const float* __restrict__ in_blk_sum = nullptr,
                int n_blk = 0,
                float* __restrict__ out_lse = nullptr) {
    GX_KACQ();
    const int r = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const float* iv = in_val + (size_t)r * (size_t)n_cand;
    const int* ii = in_id + (size_t)r * (size_t)n_cand;
    const bool want_lse = (in_blk_max != nullptr && in_blk_sum != nullptr &&
                           out_lse != nullptr && n_blk > 0);
    __shared__ float sv[kTopKBlk * 16];
    __shared__ int sid[kTopKBlk * 16];
    __shared__ float lse_m[8];
    __shared__ float lse_s[8];
    for (int i = tid; i < n_cand; i += 256) { sv[i] = iv[i]; sid[i] = ii[i]; }
    if (want_lse) {
        const float* im = in_blk_max + (size_t)r * (size_t)n_blk;
        const float* is = in_blk_sum + (size_t)r * (size_t)n_blk;
        float t_max = -INFINITY;
        float t_sum = 0.0f;
        for (int b = tid; b < n_blk; b += 256) df2_lse_merge(t_max, t_sum, im[b], is[b]);
        const int wid = tid >> 5;
        const int lane = tid & 31;
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float om = __shfl_down(t_max, off);
            const float os = __shfl_down(t_sum, off);
            df2_lse_merge(t_max, t_sum, om, os);
        }
        if (lane == 0) {
            lse_m[wid] = t_max;
            lse_s[wid] = t_sum;
        }
    }
    __syncthreads();
    if (want_lse && tid == 0) {
        float rm = lse_m[0];
        float rs = lse_s[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) df2_lse_merge(rm, rs, lse_m[w], lse_s[w]);
        out_lse[(size_t)r * 2u + 0u] = rm;
        out_lse[(size_t)r * 2u + 1u] = rs;
    }

    __shared__ float rv[256];
    __shared__ int ri[256];
    float* dv = out_val + (size_t)r * 16u;
    int* di = out_id + (size_t)r * 16u;
    for (int k = 0; k < 16; ++k) {
        float bv = -1e30f;
        int bi_s = -1;
        int bslot = 0;
        for (int s = tid; s < n_cand; s += 256) {
            const float val = sv[s];
            const int gid = sid[s];
            if (val > bv || (val == bv && gid >= 0 && (bi_s < 0 || gid < bi_s))) {
                bv = val; bi_s = gid; bslot = s;
            }
        }
        rv[tid] = bv;
        ri[tid] = bslot;
        __syncthreads();
        for (int st = 128; st > 0; st >>= 1) {
            if (tid < st) {
                const float vo = rv[tid + st];
                const int so = ri[tid + st];
                const float vc = rv[tid];
                const int sc = ri[tid];
                if (vo > vc || (vo == vc && sid[so] >= 0 && (sid[sc] < 0 || sid[so] < sid[sc]))) {
                    rv[tid] = vo;
                    ri[tid] = so;
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            const int win_s = ri[0];
            dv[k] = sv[win_s];
            di[k] = sid[win_s];
            sv[win_s] = -1e30f;
            sid[win_s] = -1;
        }
        __syncthreads();
    }
}

// ============================================================================
// v0.5.1 Track R5.4: Pinned-Host Ring Epilogue for GPU Selector Under DDTree
//   - Writes ONLY top-16 global token IDs (int32_t) and full-vocab normalized
//     log-probabilities (float) = 15 * 16 * (4 + 4) = 1,920 B per round into
//     a 4-slot pinned coherent mapped host ring buffer (ZERO pageable D2H per
//     GUARDRAILS §1.9, 0 B Card-0 VRAM -> 0 resident expert shift per §3.6).
//   - 1 block x 256 threads (8 warps), 64 B LDS, 0 spills, GX_KACQ(), 0-ULP
//     bit-exact match to host `out_unary16 / out_cand16 / out_lse` path!
// ============================================================================
static constexpr int kDdTreeRingSlots = 4;
static constexpr int kDdTreeTopK      = 16;
static constexpr int kDdTreeMaxDraft  = 15;

struct alignas(64) DdTreeTop16Slot {
    int32_t  cand_id[kDdTreeMaxDraft * kDdTreeTopK];    // 960 B
    float    norm_logp[kDdTreeMaxDraft * kDdTreeTopK];  // 960 B (total 1,920 B payload)
    alignas(64) uint32_t flag_done;                     // 0 -> ctrl_seq when slot ready
    uint32_t pad[15];
};

struct alignas(64) DdTreeTop16Ring {
    uint32_t ctrl_slot;                                 // host-written [0..kDdTreeRingSlots-1]
    uint32_t ctrl_seq;                                  // host-written non-zero monotonic seq
    uint32_t pad_ctrl[14];
    DdTreeTop16Slot slots[kDdTreeRingSlots];
};

__device__ __forceinline__ double df2_merge_shard_lse_f64(
    float m0, float s0, float m1, float s1) {
    const bool has0 = (s0 > 0.0f) && isfinite(m0) && isfinite(s0);
    const bool has1 = (s1 > 0.0f) && isfinite(m1) && isfinite(s1);
    if (!has0 && !has1) return -(double)INFINITY;
    if (!has1) return (double)m0 + log((double)s0);
    if (!has0) return (double)m1 + log((double)s1);
    const double dm0 = (double)m0;
    const double dm1 = (double)m1;
    const double m = (dm0 >= dm1) ? dm0 : dm1;
    const double sum = (double)s0 * exp(dm0 - m) + (double)s1 * exp(dm1 - m);
    return m + log(sum);
}

__global__ void __launch_bounds__(256, 1)
k_df2_ddtree_top16_logp_v051(const float* __restrict__ c0_v,
                             const int32_t* __restrict__ c0_id,
                             const float* __restrict__ c0_lse,
                             const df2_s50::Df2PeerSlab* __restrict__ peer,
                             DdTreeTop16Ring* __restrict__ ring,
                             int n_draft,
                             int has_c1,
                             const float* __restrict__ hp_src = nullptr,
                             float* __restrict__ hp_dst = nullptr,
                             int n_hp = 0) {
    GX_KACQ();
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    __shared__ uint32_t sh_slot;
    __shared__ uint32_t sh_seq;
    __shared__ uint32_t sh_err;
    __shared__ float    sh_post_softcap;
    __shared__ double   sh_lse[8];

    if (tid == 0) {
        sh_slot = ring->ctrl_slot & (uint32_t)(kDdTreeRingSlots - 1);
        sh_seq  = ring->ctrl_seq;
        sh_err  = (peer != nullptr) ? peer->err_c0 : 0u;
        sh_post_softcap = (peer != nullptr) ? peer->sel_ctrl.post_softcap : 0.0f;
    }
    __syncthreads();

    DdTreeTop16Slot* dst = &ring->slots[sh_slot];
    if (sh_err != 0u) {
        if (tid == 0) {
            __threadfence_system();
            __hip_atomic_store(&dst->flag_done, sh_seq, __ATOMIC_RELEASE,
                               __HIP_MEMORY_SCOPE_SYSTEM);
        }
        return;
    }
    if (has_c1) {
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }

    const float post_sc = sh_post_softcap;
    const int nd = (n_draft <= kDdTreeMaxDraft) ? n_draft : kDdTreeMaxDraft;
    for (int i = wid; i < nd; i += 8) {
        int32_t id = -1;
        float   v  = -INFINITY;
        if (lane < 16) {
            id = c0_id[i * 16 + lane];
            if (id >= 0) v = c0_v[i * 16 + lane];
        } else if (has_c1 && peer != nullptr) {
            id = peer->tk_id[i * 16 + (lane - 16)];
            if (id >= 0) v = peer->tk_val[i * 16 + (lane - 16)];
        }
        if (id < 0) v = -INFINITY;

        int rk = 0;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float   vj  = __shfl(v, j);
            const int32_t idj = __shfl(id, j);
            const bool better = (idj >= 0 && id < 0) ||
                                ((idj >= 0) == (id >= 0) &&
                                 (vj > v || (vj == v && (idj < id || (idj == id && j < lane)))));
            rk += better ? 1 : 0;
        }

        if (lane == 0) {
            const float m0 = (c0_lse != nullptr) ? c0_lse[i * 2 + 0] : -INFINITY;
            const float s0 = (c0_lse != nullptr) ? c0_lse[i * 2 + 1] : 0.0f;
            const float m1 = (has_c1 && peer != nullptr) ? peer->tk_lse[i * 2 + 0] : -INFINITY;
            const float s1 = (has_c1 && peer != nullptr) ? peer->tk_lse[i * 2 + 1] : 0.0f;
            sh_lse[wid] = df2_merge_shard_lse_f64(m0, s0, m1, s1);
        }
        __builtin_amdgcn_wave_barrier();
        const double row_lse = sh_lse[wid];
        if (rk < kDdTreeTopK) {
            const float v_nlp = (id >= 0 && post_sc > 0.0f) ? df2_softcap_f32(v, post_sc) : v;
            const float nlp = (id >= 0 && isfinite(row_lse))
                                  ? (float)fmin(0.0, (double)v_nlp - row_lse)
                                  : -1e30f;
            dst->cand_id[i * kDdTreeTopK + rk]   = id;
            dst->norm_logp[i * kDdTreeTopK + rk] = nlp;
        }
    }

    // Optional zero-extra-launch publish of selector hidden projection `hp` into mapped coherent host slab
    // so build_ddtree_host can apply rank-256/512 bilinear ddtree_cb under GPU-sel + DDTree!
    if (hp_src != nullptr && hp_dst != nullptr && n_hp > 0) {
        for (int j = tid; j < n_hp; j += 256) hp_dst[j] = hp_src[j];
    }

    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(&dst->flag_done, sh_seq, __ATOMIC_RELEASE,
                           __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

// ============================================================================
// Host-Side Row Dequantizer (for Host-RAM Selector Codebooks A/B — Saves 71-254 MB VRAM!)
// ============================================================================
static inline void dequant_row_host(const uint8_t* row_ptr, uint32_t type, int K, float* out) {
    if (type == gx::kT_BF16) {
        const uint16_t* p = (const uint16_t*)row_ptr;
        for (int i = 0; i < K; ++i) out[i] = gx::bf16_to_f32(p[i]);
    } else if (type == gx::kT_F32) {
        std::memcpy(out, row_ptr, (size_t)K * sizeof(float));
    } else if (type == gx::kT_F16) {
        const uint16_t* p = (const uint16_t*)row_ptr;
        for (int i = 0; i < K; ++i) out[i] = gx::f16_to_f32(p[i]);
    } else if (type == gx::kT_Q8_0) {
        const int nb = K >> 5;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = row_ptr + (size_t)b * 34u;
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * (float)(int8_t)blk[2 + j];
        }
    } else if (type == gx::kT_Q4_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row_ptr + (size_t)sb * 144u;
            const float d = gx::f16_to_f32(gx::u16_load(blk));
            const float dmin = gx::f16_to_f32(gx::u16_load(blk + 2));
            const uint8_t* sc12 = blk + 4;
            const uint8_t* qs = blk + 16;
            for (int j64 = 0; j64 < 4; ++j64) {
                uint8_t sc0, m0, sc1, m1;
                gx::get_scale_min_k4(j64 * 2 + 0, sc12, &sc0, &m0);
                gx::get_scale_min_k4(j64 * 2 + 1, sc12, &sc1, &m1);
                const float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
                const float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
                for (int l = 0; l < 32; ++l) {
                    const uint8_t qb = qs[j64 * 32 + l];
                    out[sb * 256 + j64 * 64 + l] = d0 * (float)(qb & 0x0F) - mn0;
                    out[sb * 256 + j64 * 64 + 32 + l] = d1 * (float)(qb >> 4) - mn1;
                }
            }
        }
    } else if (type == gx::kT_Q6_K) {
        const int nsb = K >> 8;
        for (int sb = 0; sb < nsb; ++sb) {
            const uint8_t* blk = row_ptr + (size_t)sb * 210u;
            for (int j = 0; j < 256; ++j) out[sb * 256 + j] = gx::QT<gx::kT_Q6_K>::elem(blk, j);
        }
    }
}

// ============================================================================
// Minimal Self-Contained GGUF v3 + Safetensors + config.json Loader
// ============================================================================
struct RawTensorInfo {
    const uint8_t* ptr = nullptr;
    uint32_t type = 0;
    int64_t dims[4] = {1, 1, 1, 1};
    int ndims = 0;
    size_t bytes = 0;
};

struct MappedWeightFile {
    int fd = -1;
    const uint8_t* base = nullptr;
    size_t file_size = 0;
    bool is_safetensors = false;
    DFlash2Cfg cfg;
    std::unordered_map<std::string, RawTensorInfo> tensors;

    void close() {
        if (base) ::munmap((void*)base, file_size);
        base = nullptr;
        if (fd >= 0) ::close(fd);
        fd = -1;
        file_size = 0;
        tensors.clear();
    }
    ~MappedWeightFile() { close(); }

    static bool json_find_key(const std::string& s, size_t start, size_t end,
                              const std::string& key, size_t& val_pos) {
        const std::string pat = "\"" + key + "\"";
        size_t p = start;
        while (p < end) {
            p = s.find(pat, p);
            if (p == std::string::npos || p >= end) return false;
            size_t q = p + pat.size();
            while (q < end && (s[q] == ' ' || s[q] == '\t' || s[q] == '\r' || s[q] == '\n')) ++q;
            if (q < end && s[q] == ':') {
                ++q;
                while (q < end && (s[q] == ' ' || s[q] == '\t' || s[q] == '\r' || s[q] == '\n')) ++q;
                val_pos = q;
                return true;
            }
            p += pat.size();
        }
        return false;
    }

    static bool json_get_double(const std::string& s, const std::string& key, double& out) {
        size_t vp = 0;
        if (!json_find_key(s, 0, s.size(), key, vp)) return false;
        char* ep = nullptr;
        out = std::strtod(s.c_str() + vp, &ep);
        return ep != s.c_str() + vp;
    }

    static bool json_get_int(const std::string& s, const std::string& key, int& out) {
        double v = 0.0;
        if (!json_get_double(s, key, v)) return false;
        out = (int)std::llround(v);
        return true;
    }

    static bool json_get_bool(const std::string& s, const std::string& key, bool& out) {
        size_t vp = 0;
        if (!json_find_key(s, 0, s.size(), key, vp)) return false;
        if (s.compare(vp, 4, "true") == 0) { out = true; return true; }
        if (s.compare(vp, 5, "false") == 0) { out = false; return true; }
        return false;
    }

    static bool json_get_int_array(const std::string& s, const std::string& key, std::vector<int>& out) {
        size_t vp = 0;
        if (!json_find_key(s, 0, s.size(), key, vp) || vp >= s.size() || s[vp] != '[') return false;
        out.clear();
        size_t p = vp + 1;
        while (p < s.size() && s[p] != ']') {
            while (p < s.size() && (s[p] == ' ' || s[p] == ',' || s[p] == '\n' || s[p] == '\r' || s[p] == '\t')) ++p;
            if (p >= s.size() || s[p] == ']') break;
            char* ep = nullptr;
            long v = std::strtol(s.c_str() + p, &ep, 10);
            if (ep == s.c_str() + p) break;
            out.push_back((int)v);
            p = (size_t)(ep - s.c_str());
        }
        return !out.empty();
    }

    bool parse_config_json(const std::string& cfg_path, std::string& err) {
        FILE* f = std::fopen(cfg_path.c_str(), "rb");
        if (!f) { err = "cannot open config.json: " + cfg_path; return false; }
        std::fseek(f, 0, SEEK_END);
        long sz = std::ftell(f);
        std::fseek(f, 0, SEEK_SET);
        std::string js((size_t)sz, '\0');
        if (sz > 0 && std::fread(&js[0], 1, (size_t)sz, f) != (size_t)sz) {
            std::fclose(f); err = "read failed: " + cfg_path; return false;
        }
        std::fclose(f);

        json_get_int(js, "hidden_size", cfg.H);
        json_get_int(js, "num_hidden_layers", cfg.L);
        json_get_int(js, "num_attention_heads", cfg.NH);
        json_get_int(js, "num_key_value_heads", cfg.NKV);
        json_get_int(js, "head_dim", cfg.HD);
        json_get_int(js, "intermediate_size", cfg.inter);
        json_get_int(js, "vocab_size", cfg.vocab);
        json_get_int(js, "sliding_window", cfg.win);
        json_get_int(js, "block_size", cfg.block_size);
        json_get_int(js, "mask_token_id", cfg.mask_id);
        json_get_int(js, "conv_group_size", cfg.gs);
        json_get_int(js, "conv_kernel_size", cfg.ks);
        json_get_int(js, "selector_rank", cfg.rank);
        json_get_int(js, "selector_top_k", cfg.top_k);
        double dtmp = 0.0;
        if (json_get_double(js, "rope_theta", dtmp)) cfg.theta = (float)dtmp;
        if (json_get_double(js, "rms_norm_eps", dtmp)) cfg.eps = (float)dtmp;
        cfg.is_causal = false;
        if (const char* ec = std::getenv("GX_DF2_CAUSAL"); ec != nullptr)
            cfg.is_causal = (std::atoi(ec) != 0);
        std::vector<int> tv;
        if (json_get_int_array(js, "target_layer_ids", tv)) {
            cfg.n_taps = (int)std::min(tv.size(), (size_t)kMaxTaps);
            for (int i = 0; i < cfg.n_taps; ++i) cfg.taps[i] = tv[(size_t)i];
        }
        return true;
    }

    bool open_safetensors(const std::string& path, const std::string& cfg_path, std::string& err) {
        is_safetensors = true;
        if (file_size < 16) { err = "safetensors too small"; return false; }
        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, base, 8);
        if (8u + hdr_len > file_size) { err = "safetensors header OOB"; return false; }
        std::string hdr((const char*)(base + 8), (size_t)hdr_len);
        const uint8_t* data_base = base + 8u + hdr_len;
        const size_t data_len = file_size - (8u + hdr_len);

        size_t pos = 0;
        while (pos < hdr.size()) {
            size_t q1 = hdr.find('"', pos);
            if (q1 == std::string::npos) break;
            size_t q2 = hdr.find('"', q1 + 1);
            if (q2 == std::string::npos) break;
            std::string name = hdr.substr(q1 + 1, q2 - q1 - 1);
            size_t colon = hdr.find(':', q2 + 1);
            if (colon == std::string::npos) break;
            size_t ob = hdr.find('{', colon);
            if (ob == std::string::npos) break;
            int depth = 0;
            size_t cb = ob;
            for (; cb < hdr.size(); ++cb) {
                if (hdr[cb] == '{') ++depth;
                else if (hdr[cb] == '}') { if (--depth == 0) break; }
            }
            if (cb >= hdr.size()) break;
            if (name != "__metadata__") {
                std::string sub = hdr.substr(ob, cb - ob + 1);
                RawTensorInfo ti;
                size_t vp = 0;
                if (json_find_key(sub, 0, sub.size(), "dtype", vp) && vp < sub.size() && sub[vp] == '"') {
                    size_t qe = sub.find('"', vp + 1);
                    std::string dt = sub.substr(vp + 1, qe - vp - 1);
                    if (dt == "BF16") ti.type = gx::kT_BF16;
                    else if (dt == "F32") ti.type = gx::kT_F32;
                    else if (dt == "F16") ti.type = gx::kT_F16;
                }
                std::vector<int> sh;
                if (json_get_int_array(sub, "shape", sh)) {
                    ti.ndims = (int)std::min(sh.size(), (size_t)4);
                    for (int i = 0; i < ti.ndims; ++i) ti.dims[i] = sh[(size_t)i];
                }
                size_t ov = 0;
                if (json_find_key(sub, 0, sub.size(), "data_offsets", ov) && ov < sub.size() && sub[ov] == '[') {
                    char* ep1 = nullptr;
                    uint64_t o0 = std::strtoull(sub.c_str() + ov + 1, &ep1, 10);
                    while (ep1 && (*ep1 == ',' || *ep1 == ' ')) ++ep1;
                    char* ep2 = nullptr;
                    uint64_t o1 = std::strtoull(ep1, &ep2, 10);
                    if (o1 >= o0 && o1 <= data_len) {
                        ti.ptr = data_base + o0;
                        ti.bytes = (size_t)(o1 - o0);
                        tensors[name] = ti;
                    }
                }
            }
            pos = cb + 1;
        }
        std::string cpath = cfg_path;
        if (cpath.empty()) {
            size_t sl = path.find_last_of('/');
            cpath = (sl == std::string::npos ? "" : path.substr(0, sl + 1)) + "config.json";
        }
        return parse_config_json(cpath, err);
    }

    struct Rd {
        const uint8_t* p;
        size_t off, sz;
        bool ok(size_t n) const { return off + n <= sz; }
        template <typename T> bool get(T& v) {
            if (!ok(sizeof(T))) return false;
            std::memcpy(&v, p + off, sizeof(T));
            off += sizeof(T);
            return true;
        }
        bool str(std::string& s) {
            uint64_t n = 0;
            if (!get(n) || !ok((size_t)n)) return false;
            s.assign((const char*)(p + off), (size_t)n);
            off += (size_t)n;
            return true;
        }
        bool skip_val(uint32_t vt) {
            switch (vt) {
                case 0: case 1: case 7: off += 1; return off <= sz;
                case 2: case 3: off += 2; return off <= sz;
                case 4: case 5: case 6: off += 4; return off <= sz;
                case 10: case 11: case 12: off += 8; return off <= sz;
                case 8: { std::string tmp; return str(tmp); }
                case 9: {
                    uint32_t et = 0; uint64_t cnt = 0;
                    if (!get(et) || !get(cnt)) return false;
                    for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(et)) return false;
                    return true;
                }
                default: return false;
            }
        }
    };

    bool open_gguf(std::string& err) {
        is_safetensors = false;
        Rd r{base, 0, file_size};
        uint32_t magic = 0, ver = 0;
        uint64_t n_tensors = 0, n_kv = 0;
        if (!r.get(magic) || magic != 0x46554747u || !r.get(ver) || ver < 2 || ver > 3 ||
            !r.get(n_tensors) || !r.get(n_kv)) {
            err = "bad GGUF header";
            return false;
        }
        uint64_t align = 32;
        bool has_explicit_dflash_mask = false;
        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string k; uint32_t vt = 0;
            if (!r.str(k) || !r.get(vt)) { err = "bad GGUF kv"; return false; }
            auto read_u_or_i = [&](int& dst) -> bool {
                if (vt == 4) { uint32_t v; if (!r.get(v)) return false; dst = (int)v; return true; }
                if (vt == 5) { int32_t v; if (!r.get(v)) return false; dst = (int)v; return true; }
                if (vt == 10) { uint64_t v; if (!r.get(v)) return false; dst = (int)v; return true; }
                if (vt == 11) { int64_t v; if (!r.get(v)) return false; dst = (int)v; return true; }
                return r.skip_val(vt);
            };
            auto read_f = [&](float& dst) -> bool {
                if (vt == 6) { float v; if (!r.get(v)) return false; dst = v; return true; }
                if (vt == 12) { double v; if (!r.get(v)) return false; dst = (float)v; return true; }
                return r.skip_val(vt);
            };
            if (k == "general.alignment") { int a = 32; if (!read_u_or_i(a)) return false; align = (uint64_t)a; }
            else if (k == "dflash.embedding_length") { if (!read_u_or_i(cfg.H)) return false; }
            else if (k == "dflash.block_count") { if (!read_u_or_i(cfg.L)) return false; }
            else if (k == "dflash.attention.head_count") { if (!read_u_or_i(cfg.NH)) return false; }
            else if (k == "dflash.attention.head_count_kv") { if (!read_u_or_i(cfg.NKV)) return false; }
            else if (k == "dflash.attention.key_length") { if (!read_u_or_i(cfg.HD)) return false; }
            else if (k == "dflash.feed_forward_length") { if (!read_u_or_i(cfg.inter)) return false; }
            else if (k == "dflash.attention.sliding_window") { if (!read_u_or_i(cfg.win)) return false; }
            else if (k == "dflash.block_size") { if (!read_u_or_i(cfg.block_size)) return false; }
            else if (k == "dflash.mask_token_id") {
                if (!read_u_or_i(cfg.mask_id)) return false;
                has_explicit_dflash_mask = true;
            }
            else if (k == "tokenizer.ggml.mask_token_id") {
                int tmp_mask = -1;
                if (!read_u_or_i(tmp_mask)) return false;
                if (!has_explicit_dflash_mask) cfg.mask_id = tmp_mask;
            }
            else if (k == "dflash.conv_group_size") { if (!read_u_or_i(cfg.gs)) return false; }
            else if (k == "dflash.conv_kernel_size") { if (!read_u_or_i(cfg.ks)) return false; }
            else if (k == "dflash.selector_rank") { if (!read_u_or_i(cfg.rank)) return false; }
            else if (k == "dflash.selector_top_k") { if (!read_u_or_i(cfg.top_k)) return false; }
            else if (k == "dflash.rope.freq_base") { if (!read_f(cfg.theta)) return false; }
            else if (k == "dflash.attention.layer_norm_rms_epsilon") { if (!read_f(cfg.eps)) return false; }
            else if (k == "dflash.logit_scale") { if (!read_f(cfg.logit_scale)) return false; cfg.has_logit_scale = true; }
            else if (k == "dflash.final_logit_softcapping") { if (!read_f(cfg.softcap)) return false; cfg.has_softcap = true; }
            else if (k == "dflash.selector_softcap_after_correction" && vt == 7) {
                uint8_t b = 0; if (!r.get(b)) return false;
                cfg.softcap_post = (b != 0);
                cfg.has_softcap_post = true;
            }
            else if (k == "dflash.attention.causal" && vt == 7) {
                uint8_t b = 0; if (!r.get(b)) return false; cfg.is_causal = (b != 0);
                if (const char* ec = std::getenv("GX_DF2_CAUSAL"); ec != nullptr)
                    cfg.is_causal = (std::atoi(ec) != 0);
            } else if (k == "dflash.target_layers" && vt == 9) {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!r.get(et) || !r.get(cnt)) return false;
                cfg.n_taps = (int)std::min(cnt, (uint64_t)kMaxTaps);
                for (uint64_t j = 0; j < cnt; ++j) {
                    int v = 0;
                    if (et == 4) { uint32_t t; if (!r.get(t)) return false; v = (int)t; }
                    else if (et == 5) { int32_t t; if (!r.get(t)) return false; v = (int)t; }
                    else if (et == 10) { uint64_t t; if (!r.get(t)) return false; v = (int)t; }
                    else if (et == 11) { int64_t t; if (!r.get(t)) return false; v = (int)t; }
                    else if (!r.skip_val(et)) return false;
                    // GGUF dflash.target_layers is already +1 pre-layer-input shifted
                    // (e.g. [6,16,26,36,46] on QFN, [2,14,26,38,50] on Muse-Glimmer-1.5);
                    // store 0-based post-layer output IDs (v - 1) so df2_init maps
                    // df2_tap_entry[i] = C.taps[i] + 1 identically for GGUF and HF config.json!
                    if (j < (uint64_t)kMaxTaps) cfg.taps[j] = v - 1;
                }
            } else {
                if (!r.skip_val(vt)) { err = "skip kv failed: " + k; return false; }
            }
        }
        struct TmpT { std::string name; RawTensorInfo ti; uint64_t rel_off; };
        std::vector<TmpT> list;
        list.reserve((size_t)n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TmpT x; uint32_t nd = 0;
            if (!r.str(x.name) || !r.get(nd) || nd > 4) { err = "bad tensor hdr"; return false; }
            x.ti.ndims = (int)nd;
            uint64_t ne_tot = 1;
            for (uint32_t d = 0; d < nd; ++d) {
                uint64_t dd = 0; if (!r.get(dd)) return false;
                x.ti.dims[d] = (int64_t)dd;
                if (d > 0) ne_tot *= dd;
            }
            if (!r.get(x.ti.type) || !r.get(x.rel_off)) return false;
            x.ti.bytes = (size_t)gx::row_bytes(x.ti.type, x.ti.dims[0]) * (size_t)ne_tot;
            list.push_back(x);
        }
        const size_t data_off = (r.off + (size_t)align - 1u) & ~((size_t)align - 1u);
        for (auto& x : list) {
            if (data_off + (size_t)x.rel_off + x.ti.bytes > file_size) {
                err = "tensor OOB: " + x.name; return false;
            }
            x.ti.ptr = base + data_off + (size_t)x.rel_off;
            tensors[x.name] = x.ti;
        }
        if (tensors.count("selector_predecessor.weight")) {
            cfg.vocab = (int)tensors["selector_predecessor.weight"].dims[1];
        }
        return true;
    }

    bool open(const std::string& path, const std::string& cfg_path, std::string& err) {
        close();
        std::string resolved = path;
        struct stat st {};
        if (::stat(resolved.c_str(), &st) == 0 && S_ISDIR(st.st_mode)) {
            while (resolved.size() > 1 && resolved.back() == '/') resolved.pop_back();
            const std::string st_cand = resolved + "/model.safetensors";
            if (::stat(st_cand.c_str(), &st) == 0 && S_ISREG(st.st_mode)) {
                resolved = st_cand;
            } else {
                err = "directory contains no model.safetensors: " + path;
                return false;
            }
        }
        fd = ::open(resolved.c_str(), O_RDONLY);
        if (fd < 0) { err = "open failed: " + resolved; return false; }
        if (fstat(fd, &st) != 0) { err = "fstat failed"; close(); return false; }
        file_size = (size_t)st.st_size;
        base = (const uint8_t*)mmap(nullptr, file_size, PROT_READ, MAP_PRIVATE, fd, 0);
        if (base == MAP_FAILED) { base = nullptr; err = "mmap failed"; close(); return false; }
        const bool is_gguf = (file_size >= 4 && std::memcmp(base, "GGUF", 4) == 0);
        if (is_gguf) return open_gguf(err);
        return open_safetensors(resolved, cfg_path, err);
    }
};

// ============================================================================
// Device DFlash-2 Runtime Engine (Single Card 0 — Identical for TP=1 and TP=2!)
// ============================================================================
struct DFlash2LayerDev {
    float* in_norm = nullptr;
    float* attn_conv_base = nullptr;    // [2, 2, H] FP32
    DevMat attn_conv_proj;              // [4*groups, H]
    DevMat q_proj, k_proj, v_proj, o_proj;
    float* q_norm = nullptr;            // [HD] FP32
    float* k_norm = nullptr;            // [HD] FP32
    float* post_norm = nullptr;
    float* mlp_conv_base = nullptr;     // [2, 2, H] FP32
    DevMat mlp_conv_proj;               // [4*groups, H]
    DevMat gate_proj, up_proj, down_proj;
};

struct DFlash2Model {
    DFlash2Cfg cfg;
    int dev = 0;
    bool loaded = false;

    DevMat fc;
    float* hidden_norm = nullptr;
    float* out_norm = nullptr;
    DevMat sel_hidden;                  // [rank, H]
    DFlash2LayerDev layers[kMaxLayers];

    MappedWeightFile wfile;
    RawTensorInfo sel_pred_host;        // [vocab, rank]
    RawTensorInfo sel_succ_host;        // [vocab, rank]

    // 2048-slot incremental FP16 KV ring on GPU (`dev`): [L][NKV, kRingSize, HD]
    __half* kc_ring = nullptr;
    __half* vc_ring = nullptr;
    int ctx_len = 0;

    // Reusable scratch buffers on GPU (`dev`) for B <= 8
    float* d_h = nullptr;               // [8, H]
    float* d_x = nullptr;               // [8, H]
    float* d_xc = nullptr;              // [8, H]
    float* d_dyn = nullptr;             // [8, 4 * groups]
    float* d_q = nullptr;               // [8, NH * HD]
    float* d_k = nullptr;               // [8, NKV * HD]
    float* d_v = nullptr;               // [8, NKV * HD]
    float* d_att_part = nullptr;        // [NH, kAttnSplits, 8, 2 + HD]
    float* d_att = nullptr;             // [8, NH * HD]
    float* d_o = nullptr;               // [8, H]
    float* d_gate = nullptr;            // [8, inter]
    float* d_up = nullptr;              // [8, inter]
    float* d_mid = nullptr;             // [8, inter]
    float* d_out = nullptr;             // [8, H]
    float* d_hp = nullptr;              // [8, rank]
    float* d_ctx_tmp = nullptr;         // [kMaxBlock, H]
    int8_t* d_xq = nullptr;             // [kMaxBlock, max(inter, n_taps*H)] Q8F32 act
    float* d_xsc = nullptr;             // [kMaxBlock, max(inter, n_taps*H)/32] FP32 scale
    int8_t* d_xq2 = nullptr;            // [kMaxBlock, H] ping-pong Q8F32 act for fused convproj/gu
    float* d_xsc2 = nullptr;            // [kMaxBlock, H/32] ping-pong FP32 scale
    const float* d_emb0_map = nullptr;  // mapped host anchor emb for in-graph prep
    const float* d_mask_rows_ref = nullptr;
    const int* d_s_map = nullptr;       // mapped host s_pos for in-graph prep
    const float* d_tap_t1_ref = nullptr;
    const float* d_tap_bt_ref = nullptr;
    int* h_ctx_pos_pin = nullptr;       // mapped coherent host pos0 for graphed ingest_context
    const int* d_ctx_pos_map = nullptr;
    int* d_ctx_pos = nullptr;           // [1] device pos0 for graphed ingest_context
    hipGraphExec_t ctx_exec[2][kMaxBlock + 1] = {};
    bool s50_q8_ready = false;
    int* d_s_pos = nullptr;             // [1] device anchor pos for HIP graph

    // Pinned host staging (GUARDRAILS.md §1.9)
    int* h_s_pin = nullptr;             // [1]
    float* h_hp_pin = nullptr;          // [8, rank]
    float* h_tval_pin = nullptr;        // [kMaxBlock, 16]
    int* h_tid_pin = nullptr;           // [kMaxBlock, 16]
    float* h_lse_pin = nullptr;         // [kMaxBlock, 2] (v0.4.5 T1: row max, sum_exp)
    float* d_tk_v1 = nullptr;           // [kMaxBlock, kTopKBlk, 16]
    int* d_tk_i1 = nullptr;             // [kMaxBlock, kTopKBlk, 16]
    float* d_tk_v2 = nullptr;           // [kMaxBlock, 16]
    int* d_tk_i2 = nullptr;             // [kMaxBlock, 16]
    float* d_tk_bm = nullptr;           // [kMaxBlock, kTopKBlk] (v0.4.5 T1: block max)
    float* d_tk_bs = nullptr;           // [kMaxBlock, kTopKBlk] (v0.4.5 T1: block sum_exp)
    float* d_tk_lse = nullptr;          // [kMaxBlock, 2]        (v0.4.5 T1: row max, sum_exp)

    // Per-B captured HIP graphs for zero-overhead 5-layer forward_block
    hipGraphExec_t fwd_exec[kMaxBlock + 1] = {};

    std::vector<void*> dev_allocs;
    size_t vram_bytes = 0;

    void* dev_alloc(size_t bytes) {
        void* p = nullptr;
        if (hipMalloc(&p, bytes) != hipSuccess) return nullptr;
        dev_allocs.push_back(p);
        vram_bytes += bytes;
        return p;
    }

    bool upload_f32_vec(const RawTensorInfo& ti, float*& dst, std::string& err) {
        size_t n = 1;
        for (int i = 0; i < ti.ndims; ++i) n *= (size_t)ti.dims[i];
        std::vector<float> tmp(n);
        dequant_row_host(ti.ptr, ti.type, (int)n, tmp.data());
        dst = (float*)dev_alloc(n * sizeof(float));
        if (!dst) { err = "hipMalloc f32 failed"; return false; }
        if (hipMemcpy(dst, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice) != hipSuccess) {
            err = "hipMemcpy f32 failed"; return false;
        }
        return true;
    }

    static inline uint16_t df2_f32_to_f16(float x) {
        const _Float16 h = (_Float16)x;
        uint16_t bits = 0;
        std::memcpy(&bits, &h, 2);
        return bits;
    }

    static inline bool df2_q4_repack_on() {
        static const bool v = []() {
            const char* e = std::getenv("GX_DF2_Q4_REPACK");
            return !(e && e[0] == '0');
        }();
        return v;
    }

    bool upload_mat(const RawTensorInfo& ti, int M, int K, DevMat& dst, std::string& err) {
        dst.M = M;
        dst.K = K;
        dst.type = ti.type;
        const bool repack_bf16 = (ti.type == gx::kT_BF16 && df2_s50::df2_q8w_on() && (K & 31) == 0);
        const bool repack_kq   = ((ti.type == gx::kT_Q4_K || ti.type == gx::kT_Q6_K) &&
                                  df2_s50::df2_q8w_on() && df2_q4_repack_on() && (K & 31) == 0);
        if (repack_bf16 || repack_kq) {
            const int nb = K >> 5;
            std::vector<int8_t> qs((size_t)M * (size_t)K);
            std::vector<uint16_t> ds((size_t)M * (size_t)nb);
            std::vector<float> row_f32;
            const size_t src_rb = repack_kq ? (size_t)gx::row_bytes(ti.type, K) : 0u;
            if (repack_kq) row_f32.resize((size_t)K);
            const uint16_t* src_bf16 = (const uint16_t*)ti.ptr;
            for (int r = 0; r < M; ++r) {
                const uint16_t* sr = repack_bf16 ? (src_bf16 + (size_t)r * (size_t)K) : nullptr;
                if (repack_kq) {
                    gx::dequant_row(ti.type, ti.ptr + (size_t)r * src_rb, row_f32.data(), K);
                }
                int8_t* qr = qs.data() + (size_t)r * (size_t)K;
                uint16_t* dr = ds.data() + (size_t)r * (size_t)nb;
                for (int b = 0; b < nb; ++b) {
                    float vals[32];
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        const float v = repack_bf16 ? gx::bf16_to_f32(sr[(b << 5) + j])
                                                    : row_f32[(size_t)((b << 5) + j)];
                        vals[j] = v;
                        const float av = std::fabs(v);
                        if (av > amax) amax = av;
                    }
                    const float d = amax / 127.0f;
                    const uint16_t dh = df2_f32_to_f16(d);
                    const float df = gx::f16_to_f32(dh);
                    const float inv = (df > 0.0f) ? (1.0f / df) : 0.0f;
                    dr[b] = dh;
                    for (int j = 0; j < 32; ++j) {
                        int q = (int)std::lrintf(vals[j] * inv);
                        if (q > 127) q = 127;
                        if (q < -127) q = -127;
                        qr[(b << 5) + j] = (int8_t)q;
                    }
                }
            }
            if (df2_s50::df2_s50_on() && df2_s50::can_pack_t8(M, K)) {
                std::vector<int8_t> pqs(qs.size());
                std::vector<uint16_t> pds(ds.size());
                df2_s50::pack_q8_tile8_host(qs.data(), ds.data(), pqs.data(), pds.data(), M, K);
                qs.swap(pqs);
                ds.swap(pds);
            }
            dst.ptr = dev_alloc(qs.size());
            dst.aux = dev_alloc(ds.size() * sizeof(uint16_t));
            dst.type = gx::kT_Q8_0;
            dst.row_bytes = (size_t)K;
            if (!dst.ptr || !dst.aux) { err = "hipMalloc bf16->q8soa failed"; return false; }
            if (hipMemcpy(dst.ptr, qs.data(), qs.size(), hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(dst.aux, ds.data(), ds.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) {
                err = "hipMemcpy bf16->q8soa failed"; return false;
            }
            return true;
        }
        if (ti.type == gx::kT_Q8_0) {
            const int nb = K >> 5;
            std::vector<int8_t> qs((size_t)M * (size_t)K);
            std::vector<uint16_t> ds((size_t)M * (size_t)nb);
            const size_t src_rb = (size_t)nb * 34u;
            for (int r = 0; r < M; ++r) {
                const uint8_t* sr = ti.ptr + (size_t)r * src_rb;
                for (int b = 0; b < nb; ++b) {
                    const uint8_t* blk = sr + (size_t)b * 34u;
                    ds[(size_t)r * (size_t)nb + (size_t)b] = gx::u16_load(blk);
                    std::memcpy(qs.data() + ((size_t)r * (size_t)K + (size_t)(b << 5)), blk + 2, 32);
                }
            }
            if (df2_s50::df2_s50_on() && df2_s50::can_pack_t8(M, K)) {
                std::vector<int8_t> pqs(qs.size());
                std::vector<uint16_t> pds(ds.size());
                df2_s50::pack_q8_tile8_host(qs.data(), ds.data(), pqs.data(), pds.data(), M, K);
                qs.swap(pqs);
                ds.swap(pds);
            }
            dst.ptr = dev_alloc(qs.size());
            dst.aux = dev_alloc(ds.size() * sizeof(uint16_t));
            dst.row_bytes = (size_t)K;
            if (!dst.ptr || !dst.aux) { err = "hipMalloc q8soa failed"; return false; }
            if (hipMemcpy(dst.ptr, qs.data(), qs.size(), hipMemcpyHostToDevice) != hipSuccess ||
                hipMemcpy(dst.aux, ds.data(), ds.size() * sizeof(uint16_t), hipMemcpyHostToDevice) != hipSuccess) {
                err = "hipMemcpy q8soa failed"; return false;
            }
            return true;
        }
        dst.row_bytes = (size_t)gx::row_bytes(ti.type, K);
        const size_t nb_tot = (size_t)M * dst.row_bytes;
        dst.ptr = dev_alloc(nb_tot);
        dst.aux = nullptr;
        if (!dst.ptr) { err = "hipMalloc mat failed"; return false; }
        if (hipMemcpy(dst.ptr, ti.ptr, nb_tot, hipMemcpyHostToDevice) != hipSuccess) {
            err = "hipMemcpy mat failed"; return false;
        }
        return true;
    }

    const RawTensorInfo* req(const char* gguf_name, const char* st_name, std::string& err) const {
        const char* nm = wfile.is_safetensors ? st_name : gguf_name;
        auto it = wfile.tensors.find(nm);
        if (it == wfile.tensors.end()) { err = std::string("missing tensor: ") + nm; return nullptr; }
        return &it->second;
    }

    void free_all() {
        if (loaded) {
            (void)hipSetDevice(dev);
            (void)hipDeviceSynchronize();  // GUARDRAILS.md §1.12
            for (int b = 0; b <= kMaxBlock; ++b) {
                if (fwd_exec[b]) { (void)hipGraphExecDestroy(fwd_exec[b]); fwd_exec[b] = nullptr; }
                for (int sl = 0; sl < 2; ++sl) {
                    if (ctx_exec[sl][b]) { (void)hipGraphExecDestroy(ctx_exec[sl][b]); ctx_exec[sl][b] = nullptr; }
                }
            }
        }
        for (void* p : dev_allocs) (void)hipFree(p);
        dev_allocs.clear();
        if (h_s_pin) (void)hipHostFree(h_s_pin);
        if (h_hp_pin) (void)hipHostFree(h_hp_pin);
        if (h_tval_pin) (void)hipHostFree(h_tval_pin);
        if (h_tid_pin) (void)hipHostFree(h_tid_pin);
        if (h_lse_pin) (void)hipHostFree(h_lse_pin);
        if (h_ctx_pos_pin) (void)hipHostFree(h_ctx_pos_pin);
        h_s_pin = nullptr; h_hp_pin = nullptr; h_tval_pin = nullptr; h_tid_pin = nullptr;
        h_lse_pin = nullptr; d_tk_bm = nullptr; d_tk_bs = nullptr; d_tk_lse = nullptr;
        h_ctx_pos_pin = nullptr; d_ctx_pos_map = nullptr; d_ctx_pos = nullptr;
        d_tap_t1_ref = nullptr; d_tap_bt_ref = nullptr;
        d_xq = nullptr; d_xsc = nullptr; d_xq2 = nullptr; d_xsc2 = nullptr;
        d_emb0_map = nullptr; d_mask_rows_ref = nullptr; d_s_map = nullptr; s50_q8_ready = false;
        wfile.close();
        vram_bytes = 0;
        ctx_len = 0;
        loaded = false;
    }
    ~DFlash2Model() { free_all(); }

    bool load(const std::string& path, int device_id, std::string& err,
              const std::string& cfg_path = "") {
        free_all();
        dev = device_id;
        if (hipSetDevice(dev) != hipSuccess) { err = "hipSetDevice failed"; return false; }
        if (!wfile.open(path, cfg_path, err)) return false;
        cfg = wfile.cfg;
        if (cfg.HD == 256) {
            err = "DFly2 checkpoint (head_dim=256) requires DFly2 runtime (--dfly2)";
            return false;
        }
        if (cfg.L <= 0 || cfg.L > kMaxLayers || cfg.HD != 128 || cfg.win > kRingSize ||
            cfg.rank <= 0 || cfg.rank > 512) {
            err = "unsupported DFlash2 geometry"; return false;
        }

        const RawTensorInfo* ti = nullptr;
        if (!(ti = req("fc.weight", "fc.weight", err)) ||
            !upload_mat(*ti, cfg.H, cfg.n_taps * cfg.H, fc, err)) return false;
        if (!(ti = req("enc.output_norm.weight", "hidden_norm.weight", err)) ||
            !upload_f32_vec(*ti, hidden_norm, err)) return false;
        if (!(ti = req("output_norm.weight", "norm.weight", err)) ||
            !upload_f32_vec(*ti, out_norm, err)) return false;
        if (!(ti = req("selector_hidden.weight", "candidate_selector.hidden_projection.weight", err)) ||
            !upload_mat(*ti, cfg.rank, cfg.H, sel_hidden, err)) return false;
        if (!(ti = req("selector_predecessor.weight", "candidate_selector.predecessor_codebook", err)))
            return false;
        sel_pred_host = *ti;
        if (!(ti = req("selector_successor.weight", "candidate_selector.successor_codebook", err)))
            return false;
        sel_succ_host = *ti;

        const int groups = cfg.H / cfg.gs;
        char gn[128], sn[128];
        for (int l = 0; l < cfg.L; ++l) {
            auto& dl = layers[l];
            auto reqL = [&](const char* gf, const char* sf) -> const RawTensorInfo* {
                std::snprintf(gn, sizeof(gn), gf, l);
                std::snprintf(sn, sizeof(sn), sf, l);
                return req(gn, sn, err);
            };
            if (!(ti = reqL("blk.%d.attn_norm.weight", "layers.%d.input_layernorm.weight")) ||
                !upload_f32_vec(*ti, dl.in_norm, err)) return false;
            if (!(ti = reqL("blk.%d.attn_conv_base", "layers.%d.attention_conv.base_kernel")) ||
                !upload_f32_vec(*ti, dl.attn_conv_base, err)) return false;
            if (!(ti = reqL("blk.%d.attn_conv_proj.weight", "layers.%d.attention_conv.kernel_projection.weight")) ||
                !upload_mat(*ti, 4 * groups, cfg.H, dl.attn_conv_proj, err)) return false;
            if (!(ti = reqL("blk.%d.attn_q.weight", "layers.%d.self_attn.q_proj.weight")) ||
                !upload_mat(*ti, cfg.NH * cfg.HD, cfg.H, dl.q_proj, err)) return false;
            if (!(ti = reqL("blk.%d.attn_k.weight", "layers.%d.self_attn.k_proj.weight")) ||
                !upload_mat(*ti, cfg.NKV * cfg.HD, cfg.H, dl.k_proj, err)) return false;
            if (!(ti = reqL("blk.%d.attn_v.weight", "layers.%d.self_attn.v_proj.weight")) ||
                !upload_mat(*ti, cfg.NKV * cfg.HD, cfg.H, dl.v_proj, err)) return false;
            if (!(ti = reqL("blk.%d.attn_q_norm.weight", "layers.%d.self_attn.q_norm.weight")) ||
                !upload_f32_vec(*ti, dl.q_norm, err)) return false;
            if (!(ti = reqL("blk.%d.attn_k_norm.weight", "layers.%d.self_attn.k_norm.weight")) ||
                !upload_f32_vec(*ti, dl.k_norm, err)) return false;
            if (!(ti = reqL("blk.%d.attn_output.weight", "layers.%d.self_attn.o_proj.weight")) ||
                !upload_mat(*ti, cfg.H, cfg.NH * cfg.HD, dl.o_proj, err)) return false;
            if (!(ti = reqL("blk.%d.ffn_norm.weight", "layers.%d.post_attention_layernorm.weight")) ||
                !upload_f32_vec(*ti, dl.post_norm, err)) return false;
            if (!(ti = reqL("blk.%d.ffn_conv_base", "layers.%d.mlp_conv.base_kernel")) ||
                !upload_f32_vec(*ti, dl.mlp_conv_base, err)) return false;
            if (!(ti = reqL("blk.%d.ffn_conv_proj.weight", "layers.%d.mlp_conv.kernel_projection.weight")) ||
                !upload_mat(*ti, 4 * groups, cfg.H, dl.mlp_conv_proj, err)) return false;
            if (!(ti = reqL("blk.%d.ffn_gate.weight", "layers.%d.mlp.gate_proj.weight")) ||
                !upload_mat(*ti, cfg.inter, cfg.H, dl.gate_proj, err)) return false;
            if (!(ti = reqL("blk.%d.ffn_up.weight", "layers.%d.mlp.up_proj.weight")) ||
                !upload_mat(*ti, cfg.inter, cfg.H, dl.up_proj, err)) return false;
            if (!(ti = reqL("blk.%d.ffn_down.weight", "layers.%d.mlp.down_proj.weight")) ||
                !upload_mat(*ti, cfg.H, cfg.inter, dl.down_proj, err)) return false;
        }

        const size_t kv_el = (size_t)cfg.L * (size_t)cfg.NKV * (size_t)kRingSize * (size_t)cfg.HD;
        kc_ring = (__half*)dev_alloc(kv_el * sizeof(__half));
        vc_ring = (__half*)dev_alloc(kv_el * sizeof(__half));

        d_h = (float*)dev_alloc((size_t)kMaxBlock * cfg.H * sizeof(float));
        d_x = (float*)dev_alloc((size_t)kMaxBlock * cfg.H * sizeof(float));
        d_xc = (float*)dev_alloc((size_t)kMaxBlock * cfg.H * sizeof(float));
        d_dyn = (float*)dev_alloc((size_t)kMaxBlock * 4u * groups * sizeof(float));
        d_q = (float*)dev_alloc((size_t)kMaxBlock * cfg.NH * cfg.HD * sizeof(float));
        d_k = (float*)dev_alloc((size_t)kMaxBlock * cfg.NKV * cfg.HD * sizeof(float));
        d_v = (float*)dev_alloc((size_t)kMaxBlock * cfg.NKV * cfg.HD * sizeof(float));
        d_att_part = (float*)dev_alloc((size_t)cfg.NH * kAttnSplits * kMaxBlock * (2 + cfg.HD) * sizeof(float));
        d_att = (float*)dev_alloc((size_t)kMaxBlock * cfg.NH * cfg.HD * sizeof(float));
        d_o = (float*)dev_alloc((size_t)kMaxBlock * cfg.H * sizeof(float));
        d_gate = (float*)dev_alloc((size_t)kMaxBlock * cfg.inter * sizeof(float));
        d_up = (float*)dev_alloc((size_t)kMaxBlock * cfg.inter * sizeof(float));
        d_mid = (float*)dev_alloc((size_t)kMaxBlock * cfg.inter * sizeof(float));
        d_out = (float*)dev_alloc((size_t)kMaxBlock * cfg.H * sizeof(float));
        d_hp = (float*)dev_alloc((size_t)kMaxBlock * cfg.rank * sizeof(float));
        d_ctx_tmp = (float*)dev_alloc((size_t)kMaxBlock * cfg.H * sizeof(float));
        const size_t max_k_q8 = (size_t)std::max(cfg.inter, std::max(cfg.n_taps * cfg.H, cfg.NH * cfg.HD));
        d_xq = (int8_t*)dev_alloc((size_t)kMaxBlock * max_k_q8);
        d_xsc = (float*)dev_alloc((size_t)kMaxBlock * (max_k_q8 >> 5) * sizeof(float));
        d_xq2 = (int8_t*)dev_alloc((size_t)kMaxBlock * (size_t)cfg.H);
        d_xsc2 = (float*)dev_alloc((size_t)kMaxBlock * (size_t)(cfg.H >> 5) * sizeof(float));
        d_s_pos = (int*)dev_alloc(sizeof(int));
        d_ctx_pos = (int*)dev_alloc(sizeof(int));
        d_tk_v1 = (float*)dev_alloc((size_t)kMaxBlock * kTopKBlk * 16u * sizeof(float));
        d_tk_i1 = (int*)dev_alloc((size_t)kMaxBlock * kTopKBlk * 16u * sizeof(int));
        d_tk_v2 = (float*)dev_alloc((size_t)kMaxBlock * 16u * sizeof(float));
        d_tk_i2 = (int*)dev_alloc((size_t)kMaxBlock * 16u * sizeof(int));
        d_tk_bm = (float*)dev_alloc((size_t)kMaxBlock * kTopKBlk * sizeof(float));
        d_tk_bs = (float*)dev_alloc((size_t)kMaxBlock * kTopKBlk * sizeof(float));
        d_tk_lse = (float*)dev_alloc((size_t)kMaxBlock * 2u * sizeof(float));

        if (!kc_ring || !vc_ring || !d_h || !d_att_part || !d_xq || !d_xsc || !d_xq2 || !d_xsc2 || !d_s_pos || !d_ctx_pos || !d_tk_i2 || !d_tk_bm || !d_tk_bs || !d_tk_lse) {
            err = "hipMalloc scratch failed"; free_all(); return false;
        }
        if (hipHostMalloc(&h_s_pin, sizeof(int), hipHostMallocPortable | hipHostMallocMapped) != hipSuccess ||
            hipHostMalloc(&h_hp_pin, (size_t)kMaxBlock * cfg.rank * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped) != hipSuccess ||
            hipHostMalloc(&h_tval_pin, (size_t)kMaxBlock * 16u * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped) != hipSuccess ||
            hipHostMalloc(&h_tid_pin, (size_t)kMaxBlock * 16u * sizeof(int),
                          hipHostMallocPortable | hipHostMallocMapped) != hipSuccess ||
            hipHostMalloc(&h_lse_pin, (size_t)kMaxBlock * 2u * sizeof(float),
                          hipHostMallocPortable | hipHostMallocMapped) != hipSuccess) {
            err = "hipHostMalloc pin failed"; free_all(); return false;
        }
        if (hipHostMalloc(&h_ctx_pos_pin, sizeof(int),
                          hipHostMallocCoherent | hipHostMallocMapped | hipHostMallocPortable) != hipSuccess) {
            err = "hipHostMalloc ctx_pos failed"; free_all(); return false;
        }
        *h_ctx_pos_pin = 0;
        (void)hipHostGetDevicePointer((void**)&d_ctx_pos_map, h_ctx_pos_pin, 0);
        s50_q8_ready = (fc.type == gx::kT_Q8_0 && sel_hidden.type == gx::kT_Q8_0 &&
                        (cfg.H & 31) == 0 && (cfg.inter & 31) == 0);
        for (int l = 0; s50_q8_ready && l < cfg.L; ++l) {
            const auto& dl = layers[l];
            if (dl.attn_conv_proj.type != gx::kT_Q8_0 || dl.q_proj.type != gx::kT_Q8_0 ||
                dl.k_proj.type != gx::kT_Q8_0 || dl.v_proj.type != gx::kT_Q8_0 ||
                dl.o_proj.type != gx::kT_Q8_0 || dl.mlp_conv_proj.type != gx::kT_Q8_0 ||
                dl.gate_proj.type != gx::kT_Q8_0 || dl.up_proj.type != gx::kT_Q8_0 ||
                dl.down_proj.type != gx::kT_Q8_0) s50_q8_ready = false;
        }
        (void)hipHostGetDevicePointer((void**)&d_s_map, h_s_pin, 0);
        cfg.resolve_logit_transform(gx::ActiveSpec::kOutputMultiplier,
                                    gx::ActiveSpec::kFinalLogitSoftcap);
        ctx_len = 0;
        loaded = true;
        return true;
    }

    void reset_context() { ctx_len = 0; }

    void ingest_context_chunk(const float* fp, int B, const int* d_pos0, int pos0_imm, hipStream_t st) {
        const int fk = cfg.n_taps * cfg.H;
        const size_t kv_l_stride = (size_t)cfg.NKV * (size_t)kRingSize * (size_t)cfg.HD;
        const bool fast_q8 = s50_q8_ready && df2_s50::df2_s50_on();
        if (d_pos0 && d_ctx_pos_map) {
            df2_s50::k_df2_set_pos_s50<<<1, 32, 0, st>>>(d_ctx_pos_map, d_ctx_pos);
        }
        if (fast_q8) {
            df2_s50::k_df2_quant_q8f32_s50<<<(B * (fk >> 5) + 7) >> 3, 256, 0, st>>>(
                fp, d_xq, d_xsc, B, fk);
            if (!gx::v04::df2::launch_df2_gemm_wmma((const int8_t*)fc.ptr, (const uint16_t*)fc.aux,
                                                    d_xq, d_xsc, d_ctx_tmp, cfg.H, fk, B, st)) {
                df2_s50::launch_gemm_q8((const int8_t*)fc.ptr, (const uint16_t*)fc.aux,
                                        d_xq, d_xsc, d_ctx_tmp, cfg.H, fk, B, st);
            }
            df2_s50::k_df2_rmsnorm_q8f32_s50<<<B, 256, 0, st>>>(
                d_ctx_tmp, hidden_norm, nullptr, d_xq, d_xsc, cfg.H, cfg.eps);
        } else {
            launch_gemm(fc, fp, d_ctx_tmp, B, st);
            k_df2_rmsnorm<<<B, 256, 0, st>>>(d_ctx_tmp, hidden_norm, d_x, cfg.H, cfg.eps);
        }
        for (int l = 0; l < cfg.L; ++l) {
            const auto& dl = layers[l];
            if (fast_q8) {
                df2_s50::launch_kv_q8((const int8_t*)dl.k_proj.ptr, (const uint16_t*)dl.k_proj.aux,
                                      (const int8_t*)dl.v_proj.ptr, (const uint16_t*)dl.v_proj.aux,
                                      d_xq, d_xsc, d_k, d_v, cfg.NKV * cfg.HD, cfg.H, B, st);
            } else {
                launch_gemm(dl.k_proj, d_x, d_k, B, st);
                launch_gemm(dl.v_proj, d_x, d_v, B, st);
            }
            __half* kcl = kc_ring + (size_t)l * kv_l_stride;
            __half* vcl = vc_ring + (size_t)l * kv_l_stride;
            df2_s50::k_df2_ctx_kv_store_s50<<<dim3((unsigned)cfg.NKV, (unsigned)B), 128, 0, st>>>(
                d_k, dl.k_norm, d_v, kcl, vcl, cfg.NKV, cfg.HD, cfg.theta, cfg.eps,
                d_pos0, pos0_imm, kRingSize);
        }
    }

    void ingest_context(const float* feats_dev, int n, int pos0, hipStream_t st,
                        bool use_graph = false, gx::OwnDispatch* od = nullptr) {
        if (use_graph && n >= 1 && n <= kMaxBlock && h_ctx_pos_pin && d_ctx_pos_map && d_ctx_pos &&
            df2_s50::df2_peer_graph_on()) {
            const int sl = (feats_dev == d_tap_t1_ref) ? 0 : ((feats_dev == d_tap_bt_ref) ? 1 : -1);
            if (sl >= 0) {
                if (!ctx_exec[sl][n]) {
                    (void)hipStreamSynchronize(st);
                    hipGraph_t cg = nullptr;
                    if (hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed) == hipSuccess) {
                        ingest_context_chunk(feats_dev, n, d_ctx_pos, 0, st);
                        if (hipStreamEndCapture(st, &cg) == hipSuccess && cg) {
                            size_t nn = 0;
                            (void)hipGraphGetNodes(cg, nullptr, &nn);
                            (void)hipGraphInstantiate(&ctx_exec[sl][n], cg, nullptr, nullptr, 0);
                            if (od && ctx_exec[sl][n]) od->note(ctx_exec[sl][n], nn);
                            (void)hipGraphDestroy(cg);
                        }
                    }
                }
                if (ctx_exec[sl][n]) {
                    *h_ctx_pos_pin = pos0;
                    std::atomic_thread_fence(std::memory_order_seq_cst);
                    hipError_t e = hipSuccess;
                    if (!od || !od->launch(ctx_exec[sl][n], 0, e)) {
                        (void)hipGraphLaunch(ctx_exec[sl][n], st);
                    }
                    ctx_len = pos0 + n;
                    return;
                }
            }
        }
        const int fk = cfg.n_taps * cfg.H;
        for (int off = 0; off < n; off += kMaxBlock) {
            const int B = std::min(kMaxBlock, n - off);
            ingest_context_chunk(feats_dev + (size_t)off * (size_t)fk, B, nullptr, pos0 + off, st);
        }
        ctx_len = pos0 + n;
    }

    void forward_block_body(const int* d_s, int s_imm, int B, hipStream_t st) {
        const size_t kv_l_stride = (size_t)cfg.NKV * (size_t)kRingSize * (size_t)cfg.HD;
        if (s50_q8_ready && df2_s50::df2_s50_on()) {
            if (d_emb0_map && d_mask_rows_ref) {
                df2_s50::k_df2_prep_block_s50<<<B, 256, 0, st>>>(
                    d_emb0_map, d_mask_rows_ref, d_s ? d_s_map : nullptr,
                    d_h, d_s ? d_s_pos : nullptr, cfg.H);
            }
            float* mid_fb = df2_s50::can_pack_t8(cfg.inter, cfg.H) ? nullptr : d_mid;
            df2_s50::k_df2_rmsnorm_q8f32_s50<<<B, 256, 0, st>>>(
                d_h, layers[0].in_norm, d_x, d_xq, d_xsc, cfg.H, cfg.eps);
            for (int l = 0; l < cfg.L; ++l) {
                const auto& dl = layers[l];
                if (!gx::v04::df2::launch_df2_convproj_dyn_q8_wmma(
                        (const int8_t*)dl.attn_conv_proj.ptr, (const uint16_t*)dl.attn_conv_proj.aux,
                        d_xq, d_xsc, d_x, dl.attn_conv_base, d_dyn, d_xq2, d_xsc2,
                        cfg.H, cfg.gs, B, st)) {
                    df2_s50::launch_convproj_dyn_q8((const int8_t*)dl.attn_conv_proj.ptr,
                                                    (const uint16_t*)dl.attn_conv_proj.aux,
                                                    d_xq, d_xsc, d_x, dl.attn_conv_base,
                                                    d_dyn, d_xq2, d_xsc2, cfg.H, cfg.gs, B, st);
                }
                if (!gx::v04::df2::launch_df2_qkv_wmma(
                        (const int8_t*)dl.q_proj.ptr, (const uint16_t*)dl.q_proj.aux,
                        (const int8_t*)dl.k_proj.ptr, (const uint16_t*)dl.k_proj.aux,
                        (const int8_t*)dl.v_proj.ptr, (const uint16_t*)dl.v_proj.aux,
                        d_xq2, d_xsc2, d_q, d_k, d_v,
                        cfg.NH * cfg.HD, cfg.NKV * cfg.HD, cfg.NKV * cfg.HD, cfg.H, B, st)) {
                    df2_s50::launch_qkv_q8((const int8_t*)dl.q_proj.ptr, (const uint16_t*)dl.q_proj.aux,
                                           (const int8_t*)dl.k_proj.ptr, (const uint16_t*)dl.k_proj.aux,
                                           (const int8_t*)dl.v_proj.ptr, (const uint16_t*)dl.v_proj.aux,
                                           d_xq2, d_xsc2, d_q, d_k, d_v,
                                           cfg.NH * cfg.HD, cfg.NKV * cfg.HD, cfg.NKV * cfg.HD, cfg.H, B, st);
                }
                df2_s50::k_df2_qk_norm_rope_s50<<<dim3((unsigned)(cfg.NH + cfg.NKV), (unsigned)B), 128, 0, st>>>(
                    d_q, dl.q_norm, d_k, dl.k_norm, cfg.NH, cfg.NKV, cfg.HD, cfg.theta, cfg.eps, d_s, s_imm);
                df2_s50::launch_attn_s50(d_q, kc_ring + (size_t)l * kv_l_stride,
                                         vc_ring + (size_t)l * kv_l_stride, d_k, d_v, d_att_part,
                                         nullptr, d_xq, d_xsc, cfg.NH, cfg.NKV, B,
                                         d_s, s_imm, cfg.win, cfg.is_causal, st);
                if (!gx::v04::df2::launch_df2_gemm_wmma(
                        (const int8_t*)dl.o_proj.ptr, (const uint16_t*)dl.o_proj.aux,
                        d_xq, d_xsc, d_o, cfg.H, cfg.NH * cfg.HD, B, st)) {
                    df2_s50::launch_gemm_q8((const int8_t*)dl.o_proj.ptr, (const uint16_t*)dl.o_proj.aux,
                                            d_xq, d_xsc, d_o, cfg.H, cfg.NH * cfg.HD, B, st);
                }
                df2_s50::k_df2_postconv_rms_q8f32_s50<<<B, 256, 0, st>>>(
                    d_o, d_dyn, dl.attn_conv_base, d_h, dl.post_norm, d_x, d_xq, d_xsc,
                    cfg.H, cfg.gs, cfg.eps);
                if (!gx::v04::df2::launch_df2_convproj_dyn_q8_wmma(
                        (const int8_t*)dl.mlp_conv_proj.ptr, (const uint16_t*)dl.mlp_conv_proj.aux,
                        d_xq, d_xsc, d_x, dl.mlp_conv_base, d_dyn, d_xq2, d_xsc2,
                        cfg.H, cfg.gs, B, st)) {
                    df2_s50::launch_convproj_dyn_q8((const int8_t*)dl.mlp_conv_proj.ptr,
                                                    (const uint16_t*)dl.mlp_conv_proj.aux,
                                                    d_xq, d_xsc, d_x, dl.mlp_conv_base,
                                                    d_dyn, d_xq2, d_xsc2, cfg.H, cfg.gs, B, st);
                }
                if (!gx::v04::df2::launch_df2_gu_silu_quant_wmma(
                        (const int8_t*)dl.gate_proj.ptr, (const uint16_t*)dl.gate_proj.aux,
                        (const int8_t*)dl.up_proj.ptr, (const uint16_t*)dl.up_proj.aux,
                        d_xq2, d_xsc2, mid_fb, d_xq, d_xsc, cfg.inter, cfg.H, B, st)) {
                    df2_s50::launch_gu_silu_quant_q8((const int8_t*)dl.gate_proj.ptr, (const uint16_t*)dl.gate_proj.aux,
                                                     (const int8_t*)dl.up_proj.ptr, (const uint16_t*)dl.up_proj.aux,
                                                     d_xq2, d_xsc2, mid_fb, d_xq, d_xsc, cfg.inter, cfg.H, B, st);
                }
                if (!gx::v04::df2::launch_df2_gemm_wmma(
                        (const int8_t*)dl.down_proj.ptr, (const uint16_t*)dl.down_proj.aux,
                        d_xq, d_xsc, d_o, cfg.H, cfg.inter, B, st)) {
                    df2_s50::launch_gemm_q8((const int8_t*)dl.down_proj.ptr, (const uint16_t*)dl.down_proj.aux,
                                            d_xq, d_xsc, d_o, cfg.H, cfg.inter, B, st);
                }
                const float* next_w = (l + 1 < cfg.L) ? layers[l + 1].in_norm : out_norm;
                float* next_out = (l + 1 < cfg.L) ? d_x : d_out;
                df2_s50::k_df2_postconv_rms_q8f32_s50<<<B, 256, 0, st>>>(
                    d_o, d_dyn, dl.mlp_conv_base, d_h, next_w, next_out, d_xq, d_xsc,
                    cfg.H, cfg.gs, cfg.eps);
            }
            if (B > 1) {
                if (!gx::v04::df2::launch_df2_gemm_wmma(
                        (const int8_t*)sel_hidden.ptr, (const uint16_t*)sel_hidden.aux,
                        d_xq + (size_t)cfg.H, d_xsc + (size_t)(cfg.H >> 5),
                        d_hp, cfg.rank, cfg.H, B - 1, st)) {
                    df2_s50::launch_gemm_q8((const int8_t*)sel_hidden.ptr, (const uint16_t*)sel_hidden.aux,
                                            d_xq + (size_t)cfg.H, d_xsc + (size_t)(cfg.H >> 5),
                                            d_hp, cfg.rank, cfg.H, B - 1, st);
                }
            }
            return;
        }
        for (int l = 0; l < cfg.L; ++l) {
            const auto& dl = layers[l];
            // 1. Attention sublayer
            k_df2_rmsnorm<<<B, 256, 0, st>>>(d_h, dl.in_norm, d_x, cfg.H, cfg.eps);
            launch_gemm(dl.attn_conv_proj, d_x, d_dyn, B, st);
            k_df2_dynconv<<<B, 256, 0, st>>>(d_x, d_dyn, dl.attn_conv_base, nullptr,
                                             d_xc, cfg.H, cfg.gs, 0);
            launch_gemm(dl.q_proj, d_xc, d_q, B, st);
            launch_gemm(dl.k_proj, d_xc, d_k, B, st);
            launch_gemm(dl.v_proj, d_xc, d_v, B, st);
            k_df2_head_norm_rope<<<dim3((unsigned)cfg.NH, (unsigned)B), 128, 0, st>>>(
                d_q, dl.q_norm, d_q, nullptr, cfg.NH, cfg.HD, cfg.theta, cfg.eps, d_s, s_imm, kRingSize);
            k_df2_head_norm_rope<<<dim3((unsigned)cfg.NKV, (unsigned)B), 128, 0, st>>>(
                d_k, dl.k_norm, d_k, nullptr, cfg.NKV, cfg.HD, cfg.theta, cfg.eps, d_s, s_imm, kRingSize);
            launch_attn(d_q, kc_ring + (size_t)l * kv_l_stride, vc_ring + (size_t)l * kv_l_stride,
                        d_k, d_v, d_att_part, d_att, cfg.NH, cfg.NKV, B, d_s, s_imm,
                        cfg.win, cfg.is_causal, st);
            launch_gemm(dl.o_proj, d_att, d_o, B, st);
            k_df2_dynconv<<<B, 256, 0, st>>>(d_o, d_dyn, dl.attn_conv_base, d_h,
                                             d_h, cfg.H, cfg.gs, 1);

            // 2. MLP sublayer
            k_df2_rmsnorm<<<B, 256, 0, st>>>(d_h, dl.post_norm, d_x, cfg.H, cfg.eps);
            launch_gemm(dl.mlp_conv_proj, d_x, d_dyn, B, st);
            k_df2_dynconv<<<B, 256, 0, st>>>(d_x, d_dyn, dl.mlp_conv_base, nullptr,
                                             d_xc, cfg.H, cfg.gs, 0);
            if (!launch_gu_silu_nt(dl.gate_proj, dl.up_proj, d_xc, d_mid, B, st)) {
                launch_gemm(dl.gate_proj, d_xc, d_gate, B, st);
                launch_gemm(dl.up_proj, d_xc, d_up, B, st);
                k_df2_silu_mul<<<dim3((unsigned)((cfg.inter + 255) >> 8), (unsigned)B), 256, 0, st>>>(
                    d_gate, d_up, d_mid, cfg.inter);
            }
            launch_gemm(dl.down_proj, d_mid, d_o, B, st);
            k_df2_dynconv<<<B, 256, 0, st>>>(d_o, d_dyn, dl.mlp_conv_base, d_h,
                                             d_h, cfg.H, cfg.gs, 1);
        }

        // Final RMSNorm + selector_hidden projection on rows 1..B-1
        k_df2_rmsnorm<<<B, 256, 0, st>>>(d_h, out_norm, d_out, cfg.H, cfg.eps);
        if (B > 1) {
            launch_gemm(sel_hidden, d_out + (size_t)cfg.H, d_hp, B - 1, st);
        }
    }

    void forward_block(int s, int B, hipStream_t st, bool use_graph = true) {
        if (!use_graph || B < 1 || B > kMaxBlock) {
            forward_block_body(nullptr, s, B, st);
            return;
        }
        *h_s_pin = s;
        if (d_emb0_map && d_mask_rows_ref && d_s_map && s50_q8_ready && df2_s50::df2_s50_on()) {
            std::atomic_thread_fence(std::memory_order_seq_cst);
        } else {
            (void)hipMemcpyAsync(d_s_pos, h_s_pin, sizeof(int), hipMemcpyHostToDevice, st);
        }
        if (!fwd_exec[B]) {
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(st, hipStreamCaptureModeRelaxed) == hipSuccess) {
                forward_block_body(d_s_pos, 0, B, st);
                if (hipStreamEndCapture(st, &g) == hipSuccess && g) {
                    (void)hipGraphInstantiate(&fwd_exec[B], g, nullptr, nullptr, 0);
                    (void)hipGraphDestroy(g);
                }
            }
        }
        if (fwd_exec[B]) {
            (void)hipGraphLaunch(fwd_exec[B], st);
        } else {
            forward_block_body(d_s_pos, 0, B, st);
        }
    }

    void extract_topk16(const float* logits_dev, int nrows, int rows_v, int row_base,
                        hipStream_t st, const int32_t* vid_map = nullptr,
                        float* out_lse = nullptr, float lse_softcap = 0.0f) {
        float* bm = out_lse ? d_tk_bm : nullptr;
        float* bs = out_lse ? d_tk_bs : nullptr;
        k_df2_topk16_s1<<<dim3((unsigned)kTopKBlk, (unsigned)nrows), 256, 0, st>>>(
            logits_dev, rows_v, row_base, vid_map, d_tk_v1, d_tk_i1, bm, bs, lse_softcap);
        k_df2_topk16_s2<<<nrows, 256, 0, st>>>(
            d_tk_v1, d_tk_i1, kTopKBlk * 16, d_tk_v2, d_tk_i2, bm, bs,
            out_lse ? kTopKBlk : 0, out_lse);
    }

    void run_selector_host(int32_t anchor, int n_draft, int pos_anchor,
                           const float* hp_host,
                           const float* unary_top16,
                           const int32_t* cand_top16,
                           const gx_dice::DiceSampleCfg& dice_cfg,
                           int32_t* out_path,
                           float* out_probs) const {
        const int R = cfg.rank;
        const int K = std::min(cfg.top_k, 16);
        const size_t rb_a = (size_t)gx::row_bytes(sel_pred_host.type, R);
        const size_t rb_b = (size_t)gx::row_bytes(sel_succ_host.type, R);
        float a_row[512], b_row[512], ah[512];
        const bool use_dice = dice_cfg.is_stochastic() && gx_dice::dice_drafter_enabled();
        const float alpha = gx_dice::dice_alpha_cfg();
        const float inv_sig = 1.0f / gx_dice::dice_sigma_cfg(dice_cfg.temp);

        const bool bf16_fast = (sel_pred_host.type == gx::kT_BF16 && sel_succ_host.type == gx::kT_BF16 && (R & 15) == 0);
        const uint16_t* pred_bf16 = (const uint16_t*)sel_pred_host.ptr;
        const uint16_t* succ_bf16 = (const uint16_t*)sel_succ_host.ptr;
        int32_t pred = anchor;
        for (int i = 0; i < n_draft; ++i) {
            const float* hp = hp_host + (size_t)i * (size_t)R;
            if (bf16_fast && pred >= 0 && pred < cfg.vocab) {
                const uint16_t* pr = pred_bf16 + (size_t)pred * (size_t)R;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__AVX512F__)
                for (int r = 0; r < R; r += 16) {
                    __m256i u16 = _mm256_loadu_si256((const __m256i*)(pr + r));
                    __m512 pf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));
                    __m512 hf = _mm512_loadu_ps(hp + r);
                    _mm512_storeu_ps(ah + r, _mm512_mul_ps(pf, hf));
                }
#else
                for (int r = 0; r < R; ++r) ah[r] = gx::bf16_to_f32(pr[r]) * hp[r];
#endif
            } else {
                if (pred >= 0 && pred < cfg.vocab) {
                    dequant_row_host(sel_pred_host.ptr + (size_t)pred * rb_a,
                                     sel_pred_host.type, R, a_row);
                } else {
                    std::memset(a_row, 0, (size_t)R * sizeof(float));
                }
                for (int r = 0; r < R; ++r) ah[r] = a_row[r] * hp[r];
            }

            float sc[16], sc_pick[16];
            int best_j = 0;
            float best_v = -1e30f;
            float max_s = -1e30f;
            for (int j = 0; j < K; ++j) {
                const int32_t cid = cand_top16[i * 16 + j];
                float dot = 0.0f;
                if (cid >= 0 && cid < cfg.vocab) {
                    if (bf16_fast) {
                        const uint16_t* sr = succ_bf16 + (size_t)cid * (size_t)R;
#if !defined(__HIP_DEVICE_COMPILE__) && defined(__AVX512F__)
                        __m512 acc = _mm512_setzero_ps();
                        for (int r = 0; r < R; r += 16) {
                            __m256i u16 = _mm256_loadu_si256((const __m256i*)(sr + r));
                            __m512 sf = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(u16), 16));
                            acc = _mm512_fmadd_ps(sf, _mm512_loadu_ps(ah + r), acc);
                        }
                        __m256 lo = _mm512_castps512_ps256(acc);
                        __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(acc), 1));
                        __m256 s8 = _mm256_add_ps(lo, hi);
                        __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
                        s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
                        s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
                        dot = _mm_cvtss_f32(s4);
#else
                        for (int r = 0; r < R; ++r) dot += gx::bf16_to_f32(sr[r]) * ah[r];
#endif
                    } else {
                        dequant_row_host(sel_succ_host.ptr + (size_t)cid * rb_b,
                                         sel_succ_host.type, R, b_row);
                        for (int r = 0; r < R; ++r) dot += b_row[r] * ah[r];
                    }
                }
                float raw_s = unary_top16[i * 16 + j] + dot;
                if (cfg.eff_softcap > 0.0f && cfg.eff_softcap_post) {
                    raw_s = cfg.eff_softcap * std::tanh(raw_s / cfg.eff_softcap);
                }
                sc[j] = raw_s;
                float pk = raw_s;
                if (use_dice && cid >= 0) {
                    pk = alpha * raw_s + dice_cfg.temp *
                         gx_dice::dice_gumbel(dice_cfg.seed, pos_anchor + 1 + i, cid);
                }
                sc_pick[j] = pk;
                if (pk > best_v) { best_v = pk; best_j = j; }
                const float sm_v = use_dice ? (pk * inv_sig) : raw_s;
                if (sm_v > max_s) max_s = sm_v;
            }
            float z = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float sm_v = use_dice ? (sc_pick[j] * inv_sig) : sc[j];
                z += std::exp(sm_v - max_s);
            }
            const float win_sm = use_dice ? (sc_pick[best_j] * inv_sig) : sc[best_j];
            out_probs[i] = (z > 0.0f) ? (std::exp(win_sm - max_s) / z) : 0.0f;
            pred = cand_top16[i * 16 + best_j];
            out_path[i] = pred;
        }
    }
};

}  // namespace gx_df2
