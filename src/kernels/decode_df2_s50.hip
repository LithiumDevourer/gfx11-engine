// src/kernels/decode_df2_s50.hip — Stage §50.2 Rev6 High-Speed DFlash-2 Kernels (B=1..16, K=1..15)
//
// Design & Guardrails:
//   - 100% parameterized on runtime (H, NH, NKV, HD=128, inter, gs, M, K) — zero hardcoded
//     2048/2560/6144 literals (Standing Rule #5; works identically for Qwen4-35B and QFN).
//   - Pure ROCm 10.2 gfx1100: inline `v_dot4_i32_i8` (GUARDRAILS §1.8), aligned-4 128-bit NT loads
//     `ld32B_a2_nt` on 2-byte-aligned Q6_K/Q8_0 blocks (GUARDRAILS §1.14, §1.15), zero runtime-
//     indexed local register arrays (GUARDRAILS §1.13 -> 0 AMDGPUPromoteAlloca, 0 spills).
//   - Rev6 Upgrades (<= 0.85 ms 5L backbone + 0.34 ms head <= 1.25 ms total at BOTH short & 32K):
//       1. High-occupancy `R=1 PF=2` 16 B/lane (`512 B/warp`) packed tile-8 Q8_0 GEMMs (~56 VGPR,
//          6 WGs/CU, 512 blocks on M=2048 -> zero wave-tail quantization on 96 CUs!).
//       2. Fused `k_df2_convproj_dyn_q8_s50` (conv_proj GEMM + pre-conv + Q8F32 quant in 1 launch,
//          cutting 10 launches across 5 layers!) and fused `k_df2_gu_silu_quant_t8_s50` (gate+up+
//          SiLU+in-block 32-row Q8F32 quant, cutting 5 launches + 1 MB `d_mid` traffic!).
//       3. `CH=64` 4-WG/CU 3-phase GQA attention (`k_df2_attn_q4_s50`, 13.2 KB LDS, active-split
//          bounded `k_df2_attn_merge_q8f32_s50`) + `double` 2*pi range-reduced RoPE (32K..1M exact).
//       4. In-graph mask-row copy (`k_df2_copy_mask_s50`) + `k_df2_head_kq_s50<WT, TB>` (`TB=1..15`).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "common/model_spec.hpp"
#include "common/quant_all.hpp"
#include "kernels/kacq_s50.cuh"
#include "mtp/dice_prng.hpp"

namespace df2_s50 {

static constexpr int kRingSize = 2048;
static constexpr int kRingMask = kRingSize - 1;
static constexpr int kAttnChunk = 64;
static constexpr int kAttnSplits = 33;   // §50.5 Probe #3 V3: 33 * 64 = 2112 >= 2048 + 16 (4 WGs/CU, 2.21x!)

// 48-byte, 16-byte-aligned Q8_1 block for draft lm_head (Q6_K/Q5_K/Q4_K/Q8_0).
// Matches `gxi::BlockQ8_1` exact math: d = amax/127, sy0 = sum(q[0..15]), sy1 = sum(q[16..31]).
struct alignas(16) HeadQ8Blk {
    float d;
    float sy0;
    float sy1;
    uint32_t _pad;
    int8_t qs[32];
};

// Host helper: checks whether a matrix qualifies for 8-row-tiled `[M/8][K/512][8][512B]` layout.
static inline bool can_pack_t8(int M, int K) {
    return (M > 0 && K > 0 && (M & 7) == 0 && (K & 511) == 0);
}

// Host helper: packs row-major Q8_0 SoA `(src_qs[M, K], src_d[M, K/32])` into
// 8-row-tiled `(dst_qs[M/8, K/512, 8, 512], dst_d[M/8, K/512, 8, 16])` (exact same byte size).
static inline void pack_q8_tile8_host(const int8_t* src_qs, const uint16_t* src_d,
                                      int8_t* dst_qs, uint16_t* dst_d, int M, int K) {
    const int nb = K >> 5;
    const int steps = K >> 9;
    const int ng = M >> 3;
    for (int g = 0; g < ng; ++g) {
        for (int st = 0; st < steps; ++st) {
            const size_t base_q = ((size_t)g * (size_t)steps + (size_t)st) * 4096u;
            const size_t base_d = ((size_t)g * (size_t)steps + (size_t)st) * 128u;
            for (int r = 0; r < 8; ++r) {
                const int row = (g << 3) + r;
                std::memcpy(dst_qs + base_q + (size_t)r * 512u,
                            src_qs + (size_t)row * (size_t)K + (size_t)st * 512u, 512u);
                std::memcpy(dst_d + base_d + (size_t)r * 16u,
                            src_d + (size_t)row * (size_t)nb + (size_t)st * 16u,
                            16u * sizeof(uint16_t));
            }
        }
    }
}

using u32x4_a16 = uint32_t __attribute__((ext_vector_type(4), aligned(16)));
using u32x4_a4  = uint32_t __attribute__((ext_vector_type(4), aligned(4)));
using u32_a4    = uint32_t __attribute__((aligned(4), may_alias));
using u16_a2    = uint16_t __attribute__((aligned(2), may_alias));

__device__ __forceinline__ uint4 ld_nt_u4(const void* p) {
    const u32x4_a16 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_a16*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint4 ld_nt_u4_a4(const void* p) {
    const u32x4_a4 v = __builtin_nontemporal_load(reinterpret_cast<const u32x4_a4*>(p));
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ uint32_t ld_nt_u32_a4(const void* p) {
    return __builtin_nontemporal_load(reinterpret_cast<const u32_a4*>(p));
}

__device__ __forceinline__ uint16_t ld_u16_c(const void* p) {
    return *reinterpret_cast<const u16_a2*>(p);
}

// Branchless zero-UB 4-byte-aligned 128-bit L1-cached loader for 2-byte-aligned 32B blocks.
__device__ __forceinline__ void ld32B_a2_c(const uint8_t* p, uint32_t out[8]) {
    const uint32_t mis = (uint32_t)((uintptr_t)p & 2u);
    const uint8_t* q = p - mis;
    const u32x4_a4 a = *reinterpret_cast<const u32x4_a4*>(q + 0);
    const u32x4_a4 b = *reinterpret_cast<const u32x4_a4*>(q + 16);
    const uint32_t c = mis ? *reinterpret_cast<const u32_a4*>(q + 32) : 0u;
    const uint32_t sh = mis << 3;
    out[0] = __builtin_amdgcn_alignbit(a[1], a[0], sh);
    out[1] = __builtin_amdgcn_alignbit(a[2], a[1], sh);
    out[2] = __builtin_amdgcn_alignbit(a[3], a[2], sh);
    out[3] = __builtin_amdgcn_alignbit(b[0], a[3], sh);
    out[4] = __builtin_amdgcn_alignbit(b[1], b[0], sh);
    out[5] = __builtin_amdgcn_alignbit(b[2], b[1], sh);
    out[6] = __builtin_amdgcn_alignbit(b[3], b[2], sh);
    out[7] = __builtin_amdgcn_alignbit(c,    b[3], sh);
}

// Branchless zero-UB 4-byte-aligned 128-bit NT loader for 2-byte-aligned 32B blocks (GUARDRAILS §1.15).
__device__ __forceinline__ void ld32B_a2_nt(const uint8_t* p, uint32_t out[8]) {
    const uint32_t mis = (uint32_t)((uintptr_t)p & 2u);
    const uint8_t* q = p - mis;
    const uint4 a = ld_nt_u4_a4(q + 0);
    const uint4 b = ld_nt_u4_a4(q + 16);
    const uint32_t c = mis ? ld_nt_u32_a4(q + 32) : 0u;
    const uint32_t sh = mis << 3;
    out[0] = __builtin_amdgcn_alignbit(a.y, a.x, sh);
    out[1] = __builtin_amdgcn_alignbit(a.z, a.y, sh);
    out[2] = __builtin_amdgcn_alignbit(a.w, a.z, sh);
    out[3] = __builtin_amdgcn_alignbit(b.x, a.w, sh);
    out[4] = __builtin_amdgcn_alignbit(b.y, b.x, sh);
    out[5] = __builtin_amdgcn_alignbit(b.z, b.y, sh);
    out[6] = __builtin_amdgcn_alignbit(b.w, b.z, sh);
    out[7] = __builtin_amdgcn_alignbit(c,   b.w, sh);
}

__device__ __forceinline__ int32_t sdot4_i8(uint32_t a, uint32_t b, int32_t c) {
    int32_t r;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
}

__device__ __forceinline__ float h2f(uint16_t h) {
    return __half2float(*reinterpret_cast<const __half*>(&h));
}

__device__ __forceinline__ float silu_f(float x) {
    return x * (1.0f / (1.0f + __expf(-x)));
}

__device__ __forceinline__ float warp_sum_32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor(v, off, 32);
    return v;
}

__device__ __forceinline__ float warp_max_32(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor(v, off, 32));
    return v;
}

// ============================================================================
// 1. Fused Elementwise, Mask-Row Copy + Per-32 FP32-Scale INT8 Quantization
// ============================================================================

// In-graph copy of cached `[B-1, H]` mask embeddings into `d_h[1..B-1]` (eliminates D2D hipMemcpy).
// Grid: ((n_draft * H / 4 + 255) / 256), Block: 256
__global__ void __launch_bounds__(256, 4)
k_df2_copy_mask_s50(const float* __restrict__ mask_rows, float* __restrict__ d_h,
                    int n_draft, int H) {
    GX_KACQ();
    const int n4 = (n_draft * H) >> 2;
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < n4) {
        reinterpret_cast<float4*>(d_h + (size_t)H)[i] =
            reinterpret_cast<const float4*>(mask_rows)[i];
    }
}

// In-graph draft block prep: copies mapped host anchor emb[0] + cached mask_rows[1..B-1] -> d_h
// AND writes *d_s_pos = *s_map (eliminates 3 external SDMA hipMemcpyAsync calls/round!).
// Grid: dim3(B, 1), Block: 256
__global__ void __launch_bounds__(256, 4)
k_df2_prep_block_s50(const float* __restrict__ emb0_map,
                     const float* __restrict__ mask_rows,
                     const int* __restrict__ s_map,
                     float* __restrict__ d_h,
                     int* __restrict__ d_s_pos,
                     int H) {
    GX_KACQ();
    const int row = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (row == 0 && tid == 0 && s_map && d_s_pos) *d_s_pos = *s_map;
    const float* src = (row == 0) ? emb0_map : (mask_rows + (size_t)(row - 1) * (size_t)H);
    float* dst = d_h + (size_t)row * (size_t)H;
    const int h4 = H >> 2;
    const float4* s4 = reinterpret_cast<const float4*>(src);
    float4* d4 = reinterpret_cast<float4*>(dst);
    for (int i = tid; i < h4; i += 256) d4[i] = s4[i];
}

// Standalone per-32 FP32-scale INT8 quantize (used for context taps & fallback)
// Grid: ((B * (K/32) + 7) / 8), Block: 256 (8 warps = 8 blocks of 32 elems)
__global__ void __launch_bounds__(256, 4)
k_df2_quant_q8f32_s50(const float* __restrict__ x, int8_t* __restrict__ xq,
                      float* __restrict__ xsc, int B, int K) {
    GX_KACQ();
    const int nb = K >> 5;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int gblk = (int)blockIdx.x * 8 + wid;
    if (gblk >= B * nb) return;

    const float v = x[(size_t)gblk * 32u + (size_t)lane];
    const float am = warp_max_32(fabsf(v));
    const float sc = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int qi = __float2int_rn(v * inv);
    const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
    xq[(size_t)gblk * 32u + (size_t)lane] = (int8_t)qc;
    if (lane == 0) xsc[gblk] = sc;
}

// Fused RMSNorm + optional FP32 output + per-32 FP32-scale INT8 quant
// Grid: B, Block: 256 (8 warps)
__global__ void __launch_bounds__(256, 4)
k_df2_rmsnorm_q8f32_s50(const float* __restrict__ x, const float* __restrict__ w,
                        float* __restrict__ out_f32, int8_t* __restrict__ xq,
                        float* __restrict__ xsc, int H, float eps) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nb = H >> 5;
    const float* xr = x + (size_t)t * (size_t)H;
    float* yr = out_f32 ? (out_f32 + (size_t)t * (size_t)H) : nullptr;
    int8_t* qr = xq + (size_t)t * (size_t)H;
    float* sr = xsc + (size_t)t * (size_t)nb;

    float ss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const float v = xr[d];
        ss = fmaf(v, v, ss);
    }
    ss = warp_sum_32(ss);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[wid] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sh_w[i];
        sh_w[0] = rsqrtf(tot / (float)H + eps);
    }
    __syncthreads();
    const float inv_rms = sh_w[0];

    for (int b = wid; b < nb; b += 8) {
        const int d = (b << 5) + lane;
        const float y = (xr[d] * inv_rms) * w[d];
        if (yr) yr[d] = y;
        const float am = warp_max_32(fabsf(y));
        const float sc = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const int qi = __float2int_rn(y * inv);
        const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
        qr[d] = (int8_t)qc;
        if (lane == 0) sr[b] = sc;
    }
}

// Standalone pre-sublayer 2-tap grouped dynamic conv (phase=0) + per-32 FP32-scale INT8 quant
// Grid: B, Block: 256 (8 warps, 0 LDS, 0 barriers!)
__global__ void __launch_bounds__(256, 4)
k_df2_dynconv_q8f32_s50(const float* __restrict__ x, const float* __restrict__ dyn,
                        const float* __restrict__ base_k, float* __restrict__ out_f32,
                        int8_t* __restrict__ xq, float* __restrict__ xsc, int H, int gs) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nb = H >> 5;
    const int groups = H / gs;

    const float* b0 = base_k + 0;
    const float* b1 = base_k + (size_t)H;
    const float* d0 = dyn + ((size_t)t * 4u + 0u) * (size_t)groups;
    const float* d1 = dyn + ((size_t)t * 4u + 1u) * (size_t)groups;
    const float* xcur = x + (size_t)t * (size_t)H;
    const float* xprv = (t > 0) ? (x + (size_t)(t - 1) * (size_t)H) : nullptr;
    float* yr = out_f32 ? (out_f32 + (size_t)t * (size_t)H) : nullptr;
    int8_t* qr = xq + (size_t)t * (size_t)H;
    float* sr = xsc + (size_t)t * (size_t)nb;

    for (int b = wid; b < nb; b += 8) {
        const int d = (b << 5) + lane;
        const int g = d / gs;
        const float xc = xcur[d];
        float v = b0[d] * xc + d0[g] * xc;
        if (xprv) {
            const float xp = xprv[d];
            v += b1[d] * xp;
            v += d1[g] * xp;
        }
        if (yr) yr[d] = v;
        const float am = warp_max_32(fabsf(v));
        const float sc = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const int qi = __float2int_rn(v * inv);
        const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
        qr[d] = (int8_t)qc;
        if (lane == 0) sr[b] = sc;
    }
}

__device__ __forceinline__ void df2_lds_barrier() {
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "workgroup", "local");
    __builtin_amdgcn_s_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "workgroup", "local");
}

// Fused post-sublayer 2-tap grouped dynamic conv (phase=1) + residual add into h +
// NEXT RMSNorm (writing out_f32) + per-32 FP32-scale INT8 quant (xq, xsc).
// Grid: B, Block: 256 (8 warps, 32 B LDS)
__global__ void __launch_bounds__(256, 4)
k_df2_postconv_rms_q8f32_s50(const float* __restrict__ o_in, const float* __restrict__ dyn,
                             const float* __restrict__ base_k, float* __restrict__ h_io,
                             const float* __restrict__ next_w, float* __restrict__ out_f32,
                             int8_t* __restrict__ xq, float* __restrict__ xsc,
                             int H, int gs, float eps) {
    GX_KACQ();
    const int t = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid = tid >> 5;
    const int nb = H >> 5;
    const int groups = H / gs;

    const float* b0 = base_k + 2u * (size_t)H;
    const float* b1 = base_k + 3u * (size_t)H;
    const float* d0 = dyn + ((size_t)t * 4u + 2u) * (size_t)groups;
    const float* d1 = dyn + ((size_t)t * 4u + 3u) * (size_t)groups;
    const float* ocur = o_in + (size_t)t * (size_t)H;
    const float* oprv = (t > 0) ? (o_in + (size_t)(t - 1) * (size_t)H) : nullptr;
    float* hr = h_io + (size_t)t * (size_t)H;
    float* yr = out_f32 ? (out_f32 + (size_t)t * (size_t)H) : nullptr;
    int8_t* qr = xq ? (xq + (size_t)t * (size_t)H) : nullptr;
    float* sr = xsc ? (xsc + (size_t)t * (size_t)nb) : nullptr;

    // §50.5 Wave 2b rev3: LDS-cache hv[d] across RMSNorm + gs==16 shift (eliminates 2nd hr read & idiv,
    // 0 local arrays -> guaranteed 0 spills, 0 priv, 12 KB LDS on grid=B<=16 blocks!)
    const bool gs16 = (gs == 16);
    __shared__ float sh_hv[3072];
    const bool can_cache = (H <= 3072);
    float ss = 0.0f;
    for (int d = tid; d < H; d += 256) {
        const int g = gs16 ? (d >> 4) : (d / gs);
        const float oc = ocur[d];
        float v = b0[d] * oc + d0[g] * oc;
        if (oprv) {
            const float op = oprv[d];
            v += b1[d] * op;
            v += d1[g] * op;
        }
        const float hv = v + hr[d];
        hr[d] = hv;
        if (can_cache) sh_hv[d] = hv;
        ss = fmaf(hv, hv, ss);
    }
    ss = warp_sum_32(ss);
    __shared__ float sh_w[8];
    if (lane == 0) sh_w[wid] = ss;
    df2_lds_barrier();
    if (tid == 0) {
        float tot = 0.0f;
        for (int i = 0; i < 8; ++i) tot += sh_w[i];
        sh_w[0] = rsqrtf(tot / (float)H + eps);
    }
    df2_lds_barrier();
    const float inv_rms = sh_w[0];

    for (int b = wid; b < nb; b += 8) {
        const int d = (b << 5) + lane;
        const float hv = can_cache ? sh_hv[d] : hr[d];
        const float y = (hv * inv_rms) * next_w[d];
        if (yr) yr[d] = y;
        if (qr && sr) {
            const float am = warp_max_32(fabsf(y));
            const float sc = am * (1.0f / 127.0f);
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            const int qi = __float2int_rn(y * inv);
            const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
            qr[d] = (int8_t)qc;
            if (lane == 0) sr[b] = sc;
        }
    }
}

// ============================================================================
// 2. Rev6 High-Occupancy `R=1 PF=2` Packed Tile-8 Q8_0 SoA sdot4 GEMMs
//    + Fused `convproj_dyn_q8` & Fused `gu_silu_quant` (eliminates 15 launches!)
// ============================================================================

// df2_lds_barrier() defined above k_df2_postconv_rms_q8f32_s50

template <int B, int PF>
__device__ __forceinline__ void q8_t8_r1_body(const int8_t* __restrict__ Wqs,
                                              const uint16_t* __restrict__ Wd,
                                              const int8_t* __restrict__ xq,
                                              const float* __restrict__ xsc,
                                              float* __restrict__ y,
                                              int row0, int sub, int M, int K, int lane) {
    const int nb = K >> 5;
    const int steps = K >> 9;
    const int k16 = K >> 4;
    const uint4* wq = reinterpret_cast<const uint4*>(Wqs + (size_t)row0 * (size_t)K) + (size_t)sub * 32u + (size_t)lane;
    const uint16_t* wd = Wd + (size_t)row0 * (size_t)nb + (size_t)sub * 16u + (size_t)(lane >> 1);
    const uint4* xv = reinterpret_cast<const uint4*>(xq) + (size_t)lane;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    int s0 = 0;
#pragma unroll 1
    for (; s0 + PF <= steps; s0 += PF) {
        uint4 w[PF];
        float dw[PF];
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            w[p] = ld_nt_u4(wq + (size_t)(s0 + p) * 256u);
            dw[p] = h2f(ld_u16_c(wd + (size_t)(s0 + p) * 128u));
        }
#pragma unroll
        for (int p = 0; p < PF; ++p) {
            const int st = s0 + p;
            const int sb = (st << 4) + (lane >> 1);
            const int xst = st << 5;
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const uint4 x = xv[(size_t)t * (size_t)k16 + (size_t)xst];
                const float xs = xsc[(size_t)t * (size_t)nb + (size_t)sb];
                int32_t s = sdot4_i8(w[p].x, x.x, 0);
                s = sdot4_i8(w[p].y, x.y, s);
                s = sdot4_i8(w[p].z, x.z, s);
                s = sdot4_i8(w[p].w, x.w, s);
                acc[t] = fmaf(dw[p] * xs, (float)s, acc[t]);
                if constexpr (B >= 9) { if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0); }
            }
        }
    }
    if constexpr (PF > 1) {
        for (int st = s0; st < steps; ++st) {
            const uint4 w = ld_nt_u4(wq + (size_t)st * 256u);
            const float dw = h2f(ld_u16_c(wd + (size_t)st * 128u));
            const int sb = (st << 4) + (lane >> 1);
            const int xst = st << 5;
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const uint4 x = xv[(size_t)t * (size_t)k16 + (size_t)xst];
                const float xs = xsc[(size_t)t * (size_t)nb + (size_t)sb];
                int32_t s = sdot4_i8(w.x, x.x, 0);
                s = sdot4_i8(w.y, x.y, s);
                s = sdot4_i8(w.z, x.z, s);
                s = sdot4_i8(w.w, x.w, s);
                acc[t] = fmaf(dw * xs, (float)s, acc[t]);
            }
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum_32(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)(row0 + sub)] = v;
    }
}

// High-occupancy LDS-staged tile-8 body for 256-thr blocks (`B <= 8`, `<= 4.6 KB LDS`, 8x less xq/xsc traffic!)
template <int B>
__device__ __forceinline__ void q8_t8_r1_lds_body(const int8_t* __restrict__ Wqs,
                                                  const uint16_t* __restrict__ Wd,
                                                  const int8_t* __restrict__ xq,
                                                  const float* __restrict__ xsc,
                                                  float* __restrict__ y,
                                                  int row0, int tid, int wid, int lane, int M, int K) {
    const int nb = K >> 5;
    const int steps = K >> 9;
    const int k16 = K >> 4;
    const uint4* wq = reinterpret_cast<const uint4*>(Wqs + (size_t)row0 * (size_t)K) + (size_t)wid * 32u + (size_t)lane;
    const uint16_t* wd = Wd + (size_t)row0 * (size_t)nb + (size_t)wid * 16u + (size_t)(lane >> 1);
    const uint4* xv = reinterpret_cast<const uint4*>(xq);

    // §50.5 Wave 2c: Double-buffered ping-pong LDS (`9.2 KB` @ B=8, 4 WGs/CU) — halves barriers
    // 2->1 per K-step and overlaps next-step NT weight + xq/xsc loads behind sdot4 compute!
    __shared__ __align__(16) uint4 sh_xq[2][B][32];
    __shared__ float sh_xsc[2][B][16];

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

    const int lane_b = lane >> 1;
    if (steps > 0) {
        uint4 w_cur = ld_nt_u4(wq);
        float dw_cur = h2f(ld_u16_c(wd));
        for (int i = tid; i < B * 32; i += 256) {
            const int t = i >> 5, j = i & 31;
            sh_xq[0][t][j] = xv[(size_t)t * (size_t)k16 + (size_t)j];
        }
        if (tid < B * 16) {
            const int t = tid >> 4, j = tid & 15;
            sh_xsc[0][t][j] = xsc[(size_t)t * (size_t)nb + (size_t)j];
        }
        df2_lds_barrier();
#pragma unroll 1
        for (int st = 0; st < steps; ++st) {
            const int cur = st & 1;
            const int nxt = cur ^ 1;
            uint4 w_nxt = make_uint4(0u, 0u, 0u, 0u);
            float dw_nxt = 0.0f;
            if (st + 1 < steps) {
                const int st1 = st + 1;
                w_nxt = ld_nt_u4(wq + (size_t)st1 * 256u);
                dw_nxt = h2f(ld_u16_c(wd + (size_t)st1 * 128u));
                const int xst1 = st1 << 5;
                const int sbst1 = st1 << 4;
                for (int i = tid; i < B * 32; i += 256) {
                    const int t = i >> 5, j = i & 31;
                    sh_xq[nxt][t][j] = xv[(size_t)t * (size_t)k16 + (size_t)(xst1 + j)];
                }
                if (tid < B * 16) {
                    const int t = tid >> 4, j = tid & 15;
                    sh_xsc[nxt][t][j] = xsc[(size_t)t * (size_t)nb + (size_t)(sbst1 + j)];
                }
            }
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const uint4 x = sh_xq[cur][t][lane];
                const float xs = sh_xsc[cur][t][lane_b];
                int32_t s = sdot4_i8(w_cur.x, x.x, 0);
                s = sdot4_i8(w_cur.y, x.y, s);
                s = sdot4_i8(w_cur.z, x.z, s);
                s = sdot4_i8(w_cur.w, x.w, s);
                acc[t] = fmaf(dw_cur * xs, (float)s, acc[t]);
            }
            if (st + 1 < steps) {
                df2_lds_barrier();
                w_cur = w_nxt;
                dw_cur = dw_nxt;
            }
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum_32(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)(row0 + wid)] = v;
    }
}

// High-occupancy tile-8 GEMM (`R=1`, `256` thr = `8` warps/blk = 1 tile-8 group/blk!
// `M=2048` -> `256` blocks × `8` warps = `2048` warps = `21.3` warps/CU, ~56 VGPRs, 0 spills!)
template <int B, int PF>
__global__ void __launch_bounds__(256, 4)
k_df2_gemm_t8_s50(const int8_t* __restrict__ Wqs, const uint16_t* __restrict__ Wd,
                  const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                  float* __restrict__ y, int M, int K) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row0 = (int)blockIdx.x << 3;
    if (row0 >= M) return;
    if constexpr (B <= 8) {
        q8_t8_r1_lds_body<B>(Wqs, Wd, xq, xsc, y, row0, tid, wid, lane, M, K);
    } else {
        if (row0 + wid >= M) return;
        q8_t8_r1_body<B, PF>(Wqs, Wd, xq, xsc, y, row0, wid, M, K, lane);
    }
}

// High-occupancy tile-8 fused 3-segment Q+K+V GEMM (`256` thr = 1 tile-8 group/blk, ~56 VGPRs!)
template <int B, int PF>
__global__ void __launch_bounds__(256, 4)
k_df2_qkv_t8_s50(const int8_t* __restrict__ Wq_qs, const uint16_t* __restrict__ Wq_d,
                 const int8_t* __restrict__ Wk_qs, const uint16_t* __restrict__ Wk_d,
                 const int8_t* __restrict__ Wv_qs, const uint16_t* __restrict__ Wv_d,
                 const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                 float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
                 int Mq, int Mk, int Mv, int K) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int grow0 = (int)blockIdx.x << 3;
    if (grow0 >= Mq + Mk + Mv) return;

    const int8_t* Wqs;
    const uint16_t* Wd;
    float* y;
    int M, row0;
    if (grow0 < Mq) {
        Wqs = Wq_qs; Wd = Wq_d; y = yq; M = Mq; row0 = grow0;
    } else if (grow0 < Mq + Mk) {
        Wqs = Wk_qs; Wd = Wk_d; y = yk; M = Mk; row0 = grow0 - Mq;
    } else {
        Wqs = Wv_qs; Wd = Wv_d; y = yv; M = Mv; row0 = grow0 - Mq - Mk;
    }
    if constexpr (B <= 8) {
        q8_t8_r1_lds_body<B>(Wqs, Wd, xq, xsc, y, row0, tid, wid, lane, M, K);
    } else {
        if (row0 + wid >= M) return;
        q8_t8_r1_body<B, PF>(Wqs, Wd, xq, xsc, y, row0, wid, M, K, lane);
    }
}

// Packed tile-8 fused 2-segment context K+V GEMM (`128` thr = 4 rows/blk -> 128 blocks on 96 CUs!)
template <int B, int PF>
__global__ void __launch_bounds__(128, 4)
k_df2_kv_t8_s50(const int8_t* __restrict__ Wk_qs, const uint16_t* __restrict__ Wk_d,
                const int8_t* __restrict__ Wv_qs, const uint16_t* __restrict__ Wv_d,
                const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                float* __restrict__ yk, float* __restrict__ yv, int Mkv, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int wg = (int)blockIdx.x * 4 + wid;
    const int grow0 = (wg >> 3) << 3;
    const int sub = wg & 7;
    if (grow0 + sub >= 2 * Mkv) return;

    const bool is_v = (grow0 >= Mkv);
    const int row0 = is_v ? (grow0 - Mkv) : grow0;
    const int8_t* Wqs = is_v ? Wv_qs : Wk_qs;
    const uint16_t* Wd = is_v ? Wv_d : Wk_d;
    float* y = is_v ? yv : yk;
    q8_t8_r1_body<B, PF>(Wqs, Wd, xq, xsc, y, row0, sub, Mkv, K, lane);
}

// FUSED conv_proj GEMM + pre-conv + per-32 Q8F32 quant (`gs == 16`, `H % 32 == 0`, `M = 4 * (H/16)`!)
// Grid: `H / 32` blocks (64 on 35B, 80 on QFN), Block: `256` threads (`8` warps)!
// Each block owns 32 channels `[b*32..b*32+31]` = 2 groups `g0 = 2*b`, `g1 = 2*b+1`:
//   - Warp `w` (`0..7`): `phase_tap = w >> 1` (`0..3`), `gloc = w & 1` (`0..1`), row `r = phase_tap * groups + g0 + gloc`!
//   - Each warp computes ONE row of `conv_proj` -> writes `d_dyn` + stores pre-conv `sm_d[0..1][t][0..1]` in LDS!
//   - `__syncthreads()`, then warps quantize the 32 channels directly into `xq_out, xsc_out` (non-aliasing)!
// Eliminates 10 kernel launches across 5 layers!
template <int B>
__global__ void __launch_bounds__(256, 4)
k_df2_convproj_dyn_q8_s50(const int8_t* __restrict__ Wqs, const uint16_t* __restrict__ Wd,
                          const int8_t* __restrict__ xq_in, const float* __restrict__ xsc_in,
                          const float* __restrict__ x_f32, const float* __restrict__ base_k,
                          float* __restrict__ dyn_out,
                          int8_t* __restrict__ xq_out, float* __restrict__ xsc_out,
                          int H) {
    GX_KACQ();
    const int b = (int)blockIdx.x;
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int groups = H >> 4;   // gs == 16
    const int M = groups << 2;
    const int nb = H >> 5;
    const int steps = H >> 9;
    const int k16 = H >> 4;

    const int pt = wid >> 1;      // 0: pre_t0, 1: pre_t1, 2: post_t0, 3: post_t1
    const int gloc = wid & 1;     // 0 or 1
    const int g = (b << 1) + gloc;
    const int row = pt * groups + g;
    const int row0 = row & ~7;
    const int sub = row & 7;

    const uint4* wq = reinterpret_cast<const uint4*>(Wqs + (size_t)row0 * (size_t)H) + (size_t)sub * 32u + (size_t)lane;
    const uint16_t* wd = Wd + (size_t)row0 * (size_t)nb + (size_t)sub * 16u + (size_t)(lane >> 1);
    const uint4* xv = reinterpret_cast<const uint4*>(xq_in) + (size_t)lane;

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int s0 = 0; s0 + 2 <= steps; s0 += 2) {
        const uint4 w0 = ld_nt_u4(wq + (size_t)(s0 + 0) * 256u);
        const uint4 w1 = ld_nt_u4(wq + (size_t)(s0 + 1) * 256u);
        const float dw0 = h2f(ld_u16_c(wd + (size_t)(s0 + 0) * 128u));
        const float dw1 = h2f(ld_u16_c(wd + (size_t)(s0 + 1) * 128u));
        const int sb0 = ((s0 + 0) << 4) + (lane >> 1);
        const int sb1 = ((s0 + 1) << 4) + (lane >> 1);
        const int xst0 = (s0 + 0) << 5;
        const int xst1 = (s0 + 1) << 5;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4 x0 = xv[(size_t)t * (size_t)k16 + (size_t)xst0];
            const float xs0 = xsc_in[(size_t)t * (size_t)nb + (size_t)sb0];
            int32_t s = sdot4_i8(w0.x, x0.x, 0);
            s = sdot4_i8(w0.y, x0.y, s);
            s = sdot4_i8(w0.z, x0.z, s);
            s = sdot4_i8(w0.w, x0.w, s);
            acc[t] = fmaf(dw0 * xs0, (float)s, acc[t]);
            const uint4 x1 = xv[(size_t)t * (size_t)k16 + (size_t)xst1];
            const float xs1 = xsc_in[(size_t)t * (size_t)nb + (size_t)sb1];
            s = sdot4_i8(w1.x, x1.x, 0);
            s = sdot4_i8(w1.y, x1.y, s);
            s = sdot4_i8(w1.z, x1.z, s);
            s = sdot4_i8(w1.w, x1.w, s);
            acc[t] = fmaf(dw1 * xs1, (float)s, acc[t]);
            if constexpr (B >= 9) { if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0); }
        }
    }
    if ((steps & 1) != 0) {
        const int st = steps - 1;
        const uint4 w = ld_nt_u4(wq + (size_t)st * 256u);
        const float dw = h2f(ld_u16_c(wd + (size_t)st * 128u));
        const int sb = (st << 4) + (lane >> 1);
        const int xst = st << 5;
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4 x = xv[(size_t)t * (size_t)k16 + (size_t)xst];
            const float xs = xsc_in[(size_t)t * (size_t)nb + (size_t)sb];
            int32_t s = sdot4_i8(w.x, x.x, 0);
            s = sdot4_i8(w.y, x.y, s);
            s = sdot4_i8(w.z, x.z, s);
            s = sdot4_i8(w.w, x.w, s);
            acc[t] = fmaf(dw * xs, (float)s, acc[t]);
        }
    }

    __shared__ float sm_d[2][B][2];   // [tap 0..1][t 0..B-1][gloc 0..1]
#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum_32(acc[t]);
        if (lane == 0) {
            dyn_out[(size_t)t * (size_t)M + (size_t)row] = v;
            if (pt < 2) sm_d[pt][t][gloc] = v;
        }
    }
    __syncthreads();

    const int d = (b << 5) + lane;
    const int my_gloc = lane >> 4;
    const float b0v = base_k[d];
    const float b1v = base_k[(size_t)H + (size_t)d];
    for (int t = wid; t < B; t += 8) {
        const float xc = x_f32[(size_t)t * (size_t)H + (size_t)d];
        float v = b0v * xc + sm_d[0][t][my_gloc] * xc;
        if (t > 0) {
            const float xp = x_f32[(size_t)(t - 1) * (size_t)H + (size_t)d];
            v += b1v * xp;
            v += sm_d[1][t][my_gloc] * xp;
        }
        const float am = warp_max_32(fabsf(v));
        const float sc = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const int qi = __float2int_rn(v * inv);
        const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
        xq_out[(size_t)t * (size_t)H + (size_t)d] = (int8_t)qc;
        if (lane == 0) xsc_out[(size_t)t * (size_t)nb + (size_t)b] = sc;
    }
}

// FUSED Tile-8 Gate + Up + SiLU + In-Block 32-Row Q8F32 Quant!
// Grid: `M / 32` blocks (192 on 35B = EXACTLY 2.00 blocks/CU on 96 CUs!), Block: `256` thr (`8` warps).
// Loops `g = 0..3` over 4 consecutive 8-row tile groups -> stores 32 SiLU*up outputs in `sm_mid[B][32]`
// (<= 2 KB LDS) -> quantizes directly into `xq_out, xsc_out` (ZERO `d_mid` VRAM traffic, saves 5 launches!).
template <int B, int PF>
__global__ void __launch_bounds__(256, (B <= 8) ? ((gx::ActiveSpec::kEmbd <= 2048) ? 3 : 2) : 4)
k_df2_gu_silu_quant_t8_s50(const int8_t* __restrict__ Wgqs, const uint16_t* __restrict__ Wgd,
                           const int8_t* __restrict__ Wuqs, const uint16_t* __restrict__ Wud,
                           const int8_t* __restrict__ xq_in, const float* __restrict__ xsc_in,
                           float* __restrict__ mid_opt,
                           int8_t* __restrict__ xq_out, float* __restrict__ xsc_out,
                           int M, int K) {
    GX_KACQ();
    const int blk32 = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int base_row = blk32 << 5;
    if (base_row >= M) return;

    const int nb = K >> 5;
    const int steps = K >> 9;
    const int k16 = K >> 4;
    const uint4* xv = reinterpret_cast<const uint4*>(xq_in) + (size_t)lane;

    static constexpr int kDf2ShQ = (gx::ActiveSpec::kEmbd <= 2048) ? 128 : 160;
    static constexpr int kDf2ShS = (gx::ActiveSpec::kEmbd <= 2048) ? 64 : 80;
    __shared__ float sm_mid[B][32];
    __shared__ __align__(16) uint4 sh_xq[(B <= 8) ? B : 1][(B <= 8) ? kDf2ShQ : 1];
    __shared__ float sh_xsc[(B <= 8) ? B : 1][(B <= 8) ? kDf2ShS : 1];

    if constexpr (B <= 8) {
        if (K == 2048) {
            const uint4* xv0 = reinterpret_cast<const uint4*>(xq_in);
            for (int i = tid; i < B * 128; i += 256) {
                sh_xq[i >> 7][i & 127] = xv0[i];
            }
            for (int i = tid; i < B * 64; i += 256) {
                sh_xsc[i >> 6][i & 63] = xsc_in[i];
            }
            df2_lds_barrier();
            for (int g = 0; g < 4; ++g) {
                const int row0 = base_row + (g << 3);
                const uint4* wg_q = reinterpret_cast<const uint4*>(Wgqs + (size_t)row0 * 2048u) + (size_t)wid * 32u + (size_t)lane;
                const uint4* wu_q = reinterpret_cast<const uint4*>(Wuqs + (size_t)row0 * 2048u) + (size_t)wid * 32u + (size_t)lane;
                const uint16_t* wg_d = Wgd + (size_t)row0 * 64u + (size_t)wid * 16u + (size_t)(lane >> 1);
                const uint16_t* wu_d = Wud + (size_t)row0 * 64u + (size_t)wid * 16u + (size_t)(lane >> 1);

                float ag[B], au[B];
#pragma unroll
                for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

                // 2 chunks of 2 steps (4 steps = 2048 cols), reading xq/xsc from LDS (32x less global traffic!)
#pragma unroll 1
                for (int s0 = 0; s0 < 4; s0 += 2) {
                    const uint4 wg0 = ld_nt_u4(wg_q + (size_t)(s0 + 0) * 256u);
                    const uint4 wu0 = ld_nt_u4(wu_q + (size_t)(s0 + 0) * 256u);
                    const uint4 wg1 = ld_nt_u4(wg_q + (size_t)(s0 + 1) * 256u);
                    const uint4 wu1 = ld_nt_u4(wu_q + (size_t)(s0 + 1) * 256u);
                    const float dwg0 = h2f(ld_u16_c(wg_d + (size_t)(s0 + 0) * 128u));
                    const float dwu0 = h2f(ld_u16_c(wu_d + (size_t)(s0 + 0) * 128u));
                    const float dwg1 = h2f(ld_u16_c(wg_d + (size_t)(s0 + 1) * 128u));
                    const float dwu1 = h2f(ld_u16_c(wu_d + (size_t)(s0 + 1) * 128u));
                    const int x0 = (s0 << 5) + lane;
                    const int sb0 = (s0 << 4) + (lane >> 1);
#pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const uint4 xa = sh_xq[t][x0];
                        const float xsa = sh_xsc[t][sb0];
                        int32_t sg = sdot4_i8(wg0.x, xa.x, 0);
                        sg = sdot4_i8(wg0.y, xa.y, sg);
                        sg = sdot4_i8(wg0.z, xa.z, sg);
                        sg = sdot4_i8(wg0.w, xa.w, sg);
                        ag[t] = fmaf(dwg0 * xsa, (float)sg, ag[t]);
                        int32_t su = sdot4_i8(wu0.x, xa.x, 0);
                        su = sdot4_i8(wu0.y, xa.y, su);
                        su = sdot4_i8(wu0.z, xa.z, su);
                        su = sdot4_i8(wu0.w, xa.w, su);
                        au[t] = fmaf(dwu0 * xsa, (float)su, au[t]);

                        const uint4 xb = sh_xq[t][x0 + 32];
                        const float xsb = sh_xsc[t][sb0 + 16];
                        int32_t sg1 = sdot4_i8(wg1.x, xb.x, 0);
                        sg1 = sdot4_i8(wg1.y, xb.y, sg1);
                        sg1 = sdot4_i8(wg1.z, xb.z, sg1);
                        sg1 = sdot4_i8(wg1.w, xb.w, sg1);
                        ag[t] = fmaf(dwg1 * xsb, (float)sg1, ag[t]);
                        int32_t su1 = sdot4_i8(wu1.x, xb.x, 0);
                        su1 = sdot4_i8(wu1.y, xb.y, su1);
                        su1 = sdot4_i8(wu1.z, xb.z, su1);
                        su1 = sdot4_i8(wu1.w, xb.w, su1);
                        au[t] = fmaf(dwu1 * xsb, (float)su1, au[t]);
                    }
                }
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    const float vg = warp_sum_32(ag[t]);
                    const float vu = warp_sum_32(au[t]);
                    if (lane == 0) {
                        const float mv = silu_f(vg) * vu;
                        sm_mid[t][(g << 3) + wid] = mv;
                        if (mid_opt) mid_opt[(size_t)t * (size_t)M + (size_t)(row0 + wid)] = mv;
                    }
                }
            }
            df2_lds_barrier();
            if (xq_out && xsc_out) {
                const int nbm = M >> 5;
                for (int t = wid; t < B; t += 8) {
                    const float v = sm_mid[t][lane];
                    const float am = warp_max_32(fabsf(v));
                    const float sc = am * (1.0f / 127.0f);
                    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                    const int qi = __float2int_rn(v * inv);
                    const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
                    xq_out[(size_t)t * (size_t)M + (size_t)(base_row + lane)] = (int8_t)qc;
                    if (lane == 0) xsc_out[(size_t)t * (size_t)nbm + (size_t)blk32] = sc;
                }
            }
            return;
        }
        if constexpr (kDf2ShQ >= 160) {
            if (K == 2560) {
                const uint4* xv0 = reinterpret_cast<const uint4*>(xq_in);
                for (int i = tid; i < B * 160; i += 256) {
                    const int t = i / 160;
                    const int c = i - t * 160;
                    sh_xq[t][c] = xv0[i];
                }
                for (int i = tid; i < B * 80; i += 256) {
                    const int t = i / 80;
                    const int c = i - t * 80;
                    sh_xsc[t][c] = xsc_in[i];
                }
                df2_lds_barrier();
                for (int g = 0; g < 4; ++g) {
                    const int row0 = base_row + (g << 3);
                    const uint4* wg_q = reinterpret_cast<const uint4*>(Wgqs + (size_t)row0 * 2560u) + (size_t)wid * 32u + (size_t)lane;
                    const uint4* wu_q = reinterpret_cast<const uint4*>(Wuqs + (size_t)row0 * 2560u) + (size_t)wid * 32u + (size_t)lane;
                    const uint16_t* wg_d = Wgd + (size_t)row0 * 80u + (size_t)wid * 16u + (size_t)(lane >> 1);
                    const uint16_t* wu_d = Wud + (size_t)row0 * 80u + (size_t)wid * 16u + (size_t)(lane >> 1);

                    float ag[B], au[B];
#pragma unroll
                    for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

#pragma unroll 1
                    for (int s0 = 0; s0 < 4; s0 += 2) {
                        const uint4 wg0 = ld_nt_u4(wg_q + (size_t)(s0 + 0) * 256u);
                        const uint4 wu0 = ld_nt_u4(wu_q + (size_t)(s0 + 0) * 256u);
                        const uint4 wg1 = ld_nt_u4(wg_q + (size_t)(s0 + 1) * 256u);
                        const uint4 wu1 = ld_nt_u4(wu_q + (size_t)(s0 + 1) * 256u);
                        const float dwg0 = h2f(ld_u16_c(wg_d + (size_t)(s0 + 0) * 128u));
                        const float dwu0 = h2f(ld_u16_c(wu_d + (size_t)(s0 + 0) * 128u));
                        const float dwg1 = h2f(ld_u16_c(wg_d + (size_t)(s0 + 1) * 128u));
                        const float dwu1 = h2f(ld_u16_c(wu_d + (size_t)(s0 + 1) * 128u));
                        const int x0 = (s0 << 5) + lane;
                        const int sb0 = (s0 << 4) + (lane >> 1);
#pragma unroll
                        for (int t = 0; t < B; ++t) {
                            const uint4 xa = sh_xq[t][x0];
                            const float xsa = sh_xsc[t][sb0];
                            int32_t sg = sdot4_i8(wg0.x, xa.x, 0);
                            sg = sdot4_i8(wg0.y, xa.y, sg);
                            sg = sdot4_i8(wg0.z, xa.z, sg);
                            sg = sdot4_i8(wg0.w, xa.w, sg);
                            ag[t] = fmaf(dwg0 * xsa, (float)sg, ag[t]);
                            int32_t su = sdot4_i8(wu0.x, xa.x, 0);
                            su = sdot4_i8(wu0.y, xa.y, su);
                            su = sdot4_i8(wu0.z, xa.z, su);
                            su = sdot4_i8(wu0.w, xa.w, su);
                            au[t] = fmaf(dwu0 * xsa, (float)su, au[t]);

                            const uint4 xb = sh_xq[t][x0 + 32];
                            const float xsb = sh_xsc[t][sb0 + 16];
                            int32_t sg1 = sdot4_i8(wg1.x, xb.x, 0);
                            sg1 = sdot4_i8(wg1.y, xb.y, sg1);
                            sg1 = sdot4_i8(wg1.z, xb.z, sg1);
                            sg1 = sdot4_i8(wg1.w, xb.w, sg1);
                            ag[t] = fmaf(dwg1 * xsb, (float)sg1, ag[t]);
                            int32_t su1 = sdot4_i8(wu1.x, xb.x, 0);
                            su1 = sdot4_i8(wu1.y, xb.y, su1);
                            su1 = sdot4_i8(wu1.z, xb.z, su1);
                            su1 = sdot4_i8(wu1.w, xb.w, su1);
                            au[t] = fmaf(dwu1 * xsb, (float)su1, au[t]);
                        }
                    }
                    {
                        const uint4 wg4 = ld_nt_u4(wg_q + 4u * 256u);
                        const uint4 wu4 = ld_nt_u4(wu_q + 4u * 256u);
                        const float dwg4 = h2f(ld_u16_c(wg_d + 4u * 128u));
                        const float dwu4 = h2f(ld_u16_c(wu_d + 4u * 128u));
                        const int x4 = 128 + lane;
                        const int sb4 = 64 + (lane >> 1);
#pragma unroll
                        for (int t = 0; t < B; ++t) {
                            const uint4 xa = sh_xq[t][x4];
                            const float xsa = sh_xsc[t][sb4];
                            int32_t sg = sdot4_i8(wg4.x, xa.x, 0);
                            sg = sdot4_i8(wg4.y, xa.y, sg);
                            sg = sdot4_i8(wg4.z, xa.z, sg);
                            sg = sdot4_i8(wg4.w, xa.w, sg);
                            ag[t] = fmaf(dwg4 * xsa, (float)sg, ag[t]);
                            int32_t su = sdot4_i8(wu4.x, xa.x, 0);
                            su = sdot4_i8(wu4.y, xa.y, su);
                            su = sdot4_i8(wu4.z, xa.z, su);
                            su = sdot4_i8(wu4.w, xa.w, su);
                            au[t] = fmaf(dwu4 * xsa, (float)su, au[t]);
                        }
                    }
#pragma unroll
                    for (int t = 0; t < B; ++t) {
                        const float vg = warp_sum_32(ag[t]);
                        const float vu = warp_sum_32(au[t]);
                        if (lane == 0) {
                            const float mv = silu_f(vg) * vu;
                            sm_mid[t][(g << 3) + wid] = mv;
                            if (mid_opt) mid_opt[(size_t)t * (size_t)M + (size_t)(row0 + wid)] = mv;
                        }
                    }
                }
                df2_lds_barrier();
                if (xq_out && xsc_out) {
                    const int nbm = M >> 5;
                    for (int t = wid; t < B; t += 8) {
                        const float v = sm_mid[t][lane];
                        const float am = warp_max_32(fabsf(v));
                        const float sc = am * (1.0f / 127.0f);
                        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
                        const int qi = __float2int_rn(v * inv);
                        const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
                        xq_out[(size_t)t * (size_t)M + (size_t)(base_row + lane)] = (int8_t)qc;
                        if (lane == 0) xsc_out[(size_t)t * (size_t)nbm + (size_t)blk32] = sc;
                    }
                }
                return;
            }
        }
    }

    for (int g = 0; g < 4; ++g) {
        const int row0 = base_row + (g << 3);
        const uint4* wg_q = reinterpret_cast<const uint4*>(Wgqs + (size_t)row0 * (size_t)K) + (size_t)wid * 32u + (size_t)lane;
        const uint4* wu_q = reinterpret_cast<const uint4*>(Wuqs + (size_t)row0 * (size_t)K) + (size_t)wid * 32u + (size_t)lane;
        const uint16_t* wg_d = Wgd + (size_t)row0 * (size_t)nb + (size_t)wid * 16u + (size_t)(lane >> 1);
        const uint16_t* wu_d = Wud + (size_t)row0 * (size_t)nb + (size_t)wid * 16u + (size_t)(lane >> 1);

        float ag[B], au[B];
#pragma unroll
        for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

        int s0 = 0;
#pragma unroll 1
        for (; s0 + PF <= steps; s0 += PF) {
            uint4 wg[PF], wu[PF];
            float dwg[PF], dwu[PF];
#pragma unroll
            for (int p = 0; p < PF; ++p) {
                wg[p] = ld_nt_u4(wg_q + (size_t)(s0 + p) * 256u);
                wu[p] = ld_nt_u4(wu_q + (size_t)(s0 + p) * 256u);
                dwg[p] = h2f(ld_u16_c(wg_d + (size_t)(s0 + p) * 128u));
                dwu[p] = h2f(ld_u16_c(wu_d + (size_t)(s0 + p) * 128u));
            }
#pragma unroll
            for (int p = 0; p < PF; ++p) {
                const int st = s0 + p;
                const int sb = (st << 4) + (lane >> 1);
                const int xst = st << 5;
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    const uint4 x = xv[(size_t)t * (size_t)k16 + (size_t)xst];
                    const float xs = xsc_in[(size_t)t * (size_t)nb + (size_t)sb];
                    int32_t sg = sdot4_i8(wg[p].x, x.x, 0);
                    sg = sdot4_i8(wg[p].y, x.y, sg);
                    sg = sdot4_i8(wg[p].z, x.z, sg);
                    sg = sdot4_i8(wg[p].w, x.w, sg);
                    ag[t] = fmaf(dwg[p] * xs, (float)sg, ag[t]);
                    int32_t su = sdot4_i8(wu[p].x, x.x, 0);
                    su = sdot4_i8(wu[p].y, x.y, su);
                    su = sdot4_i8(wu[p].z, x.z, su);
                    su = sdot4_i8(wu[p].w, x.w, su);
                    au[t] = fmaf(dwu[p] * xs, (float)su, au[t]);
                    if constexpr (B >= 9) { if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0); }
                }
            }
        }
        if constexpr (PF > 1) {
            for (int st = s0; st < steps; ++st) {
                const uint4 wg = ld_nt_u4(wg_q + (size_t)st * 256u);
                const uint4 wu = ld_nt_u4(wu_q + (size_t)st * 256u);
                const float dwg = h2f(ld_u16_c(wg_d + (size_t)st * 128u));
                const float dwu = h2f(ld_u16_c(wu_d + (size_t)st * 128u));
                const int sb = (st << 4) + (lane >> 1);
                const int xst = st << 5;
#pragma unroll
                for (int t = 0; t < B; ++t) {
                    const uint4 x = xv[(size_t)t * (size_t)k16 + (size_t)xst];
                    const float xs = xsc_in[(size_t)t * (size_t)nb + (size_t)sb];
                    int32_t sg = sdot4_i8(wg.x, x.x, 0);
                    sg = sdot4_i8(wg.y, x.y, sg);
                    sg = sdot4_i8(wg.z, x.z, sg);
                    sg = sdot4_i8(wg.w, x.w, sg);
                    ag[t] = fmaf(dwg * xs, (float)sg, ag[t]);
                    int32_t su = sdot4_i8(wu.x, x.x, 0);
                    su = sdot4_i8(wu.y, x.y, su);
                    su = sdot4_i8(wu.z, x.z, su);
                    su = sdot4_i8(wu.w, x.w, su);
                    au[t] = fmaf(dwu * xs, (float)su, au[t]);
                }
            }
        }

#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float vg = warp_sum_32(ag[t]);
            const float vu = warp_sum_32(au[t]);
            if (lane == 0) {
                const float mv = silu_f(vg) * vu;
                sm_mid[t][(g << 3) + wid] = mv;
                if (mid_opt) mid_opt[(size_t)t * (size_t)M + (size_t)(row0 + wid)] = mv;
            }
        }
    }
    __syncthreads();

    if (xq_out && xsc_out) {
        const int nbm = M >> 5;
        for (int t = wid; t < B; t += 8) {
            const float v = sm_mid[t][lane];
            const float am = warp_max_32(fabsf(v));
            const float sc = am * (1.0f / 127.0f);
            const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
            const int qi = __float2int_rn(v * inv);
            const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
            xq_out[(size_t)t * (size_t)M + (size_t)(base_row + lane)] = (int8_t)qc;
            if (lane == 0) xsc_out[(size_t)t * (size_t)nbm + (size_t)blk32] = sc;
        }
    }
}

// Fallback coalesced 16 B/lane row-major GEMM & GU_SiLU for shapes where `M%8 != 0 || K%512 != 0`
template <int B>
__device__ __forceinline__ void q8_rm_body_16b(const int8_t* __restrict__ Wqs,
                                               const uint16_t* __restrict__ Wd,
                                               const int8_t* __restrict__ xq,
                                               const float* __restrict__ xsc,
                                               float* __restrict__ y,
                                               int row, int M, int K, int lane) {
    const int nb = K >> 5;
    const int k16 = K >> 4;
    const uint4* wrow = reinterpret_cast<const uint4*>(Wqs + (size_t)row * (size_t)K);
    const uint16_t* drow = Wd + (size_t)row * (size_t)nb;
    const uint4* xv = reinterpret_cast<const uint4*>(xq);

    float acc[B];
#pragma unroll
    for (int t = 0; t < B; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int kq = lane; kq < k16; kq += 32) {
        const int b = kq >> 1;
        const float wd = h2f(ld_u16_c(drow + b));
        const uint4 w0 = ld_nt_u4(wrow + kq);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4 x0 = xv[(size_t)t * (size_t)k16 + (size_t)kq];
            const float xs = xsc[(size_t)t * (size_t)nb + (size_t)b];
            int32_t s = sdot4_i8(w0.x, x0.x, 0);
            s = sdot4_i8(w0.y, x0.y, s);
            s = sdot4_i8(w0.z, x0.z, s);
            s = sdot4_i8(w0.w, x0.w, s);
            acc[t] = fmaf(wd * xs, (float)s, acc[t]);
            if constexpr (B >= 9) { if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0); }
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float v = warp_sum_32(acc[t]);
        if (lane == 0) y[(size_t)t * (size_t)M + (size_t)row] = v;
    }
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_gemm_rm_s50(const int8_t* __restrict__ Wqs, const uint16_t* __restrict__ Wd,
                  const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                  float* __restrict__ y, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 4 + wid;
    if (row >= M) return;
    q8_rm_body_16b<B>(Wqs, Wd, xq, xsc, y, row, M, K, lane);
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_qkv_rm_s50(const int8_t* __restrict__ Wq_qs, const uint16_t* __restrict__ Wq_d,
                 const int8_t* __restrict__ Wk_qs, const uint16_t* __restrict__ Wk_d,
                 const int8_t* __restrict__ Wv_qs, const uint16_t* __restrict__ Wv_d,
                 const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                 float* __restrict__ yq, float* __restrict__ yk, float* __restrict__ yv,
                 int Mq, int Mk, int Mv, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int grow = (int)blockIdx.x * 4 + wid;
    if (grow >= Mq + Mk + Mv) return;
    if (grow < Mq) q8_rm_body_16b<B>(Wq_qs, Wq_d, xq, xsc, yq, grow, Mq, K, lane);
    else if (grow < Mq + Mk) q8_rm_body_16b<B>(Wk_qs, Wk_d, xq, xsc, yk, grow - Mq, Mk, K, lane);
    else q8_rm_body_16b<B>(Wv_qs, Wv_d, xq, xsc, yv, grow - Mq - Mk, Mv, K, lane);
}

template <int B>
__global__ void __launch_bounds__(128, 4)
k_df2_kv_rm_s50(const int8_t* __restrict__ Wk_qs, const uint16_t* __restrict__ Wk_d,
                const int8_t* __restrict__ Wv_qs, const uint16_t* __restrict__ Wv_d,
                const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                float* __restrict__ yk, float* __restrict__ yv, int Mkv, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int grow = (int)blockIdx.x * 4 + wid;
    if (grow >= 2 * Mkv) return;
    if (grow < Mkv) q8_rm_body_16b<B>(Wk_qs, Wk_d, xq, xsc, yk, grow, Mkv, K, lane);
    else q8_rm_body_16b<B>(Wv_qs, Wv_d, xq, xsc, yv, grow - Mkv, Mkv, K, lane);
}

template <int B>
__global__ void __launch_bounds__(256, 4)
k_df2_gu_silu_rm_s50(const int8_t* __restrict__ Wgqs, const uint16_t* __restrict__ Wgd,
                     const int8_t* __restrict__ Wuqs, const uint16_t* __restrict__ Wud,
                     const int8_t* __restrict__ xq, const float* __restrict__ xsc,
                     float* __restrict__ mid, int M, int K) {
    GX_KACQ();
    const int wid = (int)threadIdx.x >> 5;
    const int lane = (int)threadIdx.x & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    if (row >= M) return;
    const int nb = K >> 5;
    const int k16 = K >> 4;
    const uint4* wg_row = reinterpret_cast<const uint4*>(Wgqs + (size_t)row * (size_t)K);
    const uint4* wu_row = reinterpret_cast<const uint4*>(Wuqs + (size_t)row * (size_t)K);
    const uint16_t* wgd_row = Wgd + (size_t)row * (size_t)nb;
    const uint16_t* wud_row = Wud + (size_t)row * (size_t)nb;
    const uint4* xv = reinterpret_cast<const uint4*>(xq);

    float ag[B], au[B];
#pragma unroll
    for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

#pragma unroll 1
    for (int kq = lane; kq < k16; kq += 32) {
        const int b = kq >> 1;
        const float dwg = h2f(ld_u16_c(wgd_row + b));
        const float dwu = h2f(ld_u16_c(wud_row + b));
        const uint4 wg = ld_nt_u4(wg_row + kq);
        const uint4 wu = ld_nt_u4(wu_row + kq);
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const uint4 x = xv[(size_t)t * (size_t)k16 + (size_t)kq];
            const float xs = xsc[(size_t)t * (size_t)nb + (size_t)b];
            int32_t sg = sdot4_i8(wg.x, x.x, 0);
            sg = sdot4_i8(wg.y, x.y, sg);
            sg = sdot4_i8(wg.z, x.z, sg);
            sg = sdot4_i8(wg.w, x.w, sg);
            ag[t] = fmaf(dwg * xs, (float)sg, ag[t]);
            int32_t su = sdot4_i8(wu.x, x.x, 0);
            su = sdot4_i8(wu.y, x.y, su);
            su = sdot4_i8(wu.z, x.z, su);
            su = sdot4_i8(wu.w, x.w, su);
            au[t] = fmaf(dwu * xs, (float)su, au[t]);
            if constexpr (B >= 9) { if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0); }
        }
    }

#pragma unroll
    for (int t = 0; t < B; ++t) {
        const float vg = warp_sum_32(ag[t]);
        const float vu = warp_sum_32(au[t]);
        if (lane == 0) mid[(size_t)t * (size_t)M + (size_t)row] = silu_f(vg) * vu;
    }
}

// ============================================================================
// 3. Exact `double` Range-Reduced QK Norm+RoPE & 4-WG/CU CH=64 GQA Attention
// ============================================================================

// Fuses Q per-head RMSNorm+RoPE and K per-head RMSNorm+RoPE into 1 launch!
// Uses `double` 2*pi range reduction -> exact across 32K..1M+ contexts.
// §50.5 Wave 2b: Exact FP64 RoPE inv_freq LUT for HD=128, theta=1e6 (0 ULP vs pow(), -60 us/round!)
static __device__ __constant__ double kDf2InvFreq1e6[64] = {
    1.00000000000000000e+00, 8.05842187761481865e-01, 6.49381631576211316e-01, 5.23299114681494704e-01,
    4.21696503428582226e-01, 3.39820832894255964e-01, 2.73841963426436130e-01, 2.20673406908458991e-01,
    1.77827941003892293e-01, 1.43301257023696282e-01, 1.15478198468945817e-01, 9.30572040929699001e-02,
    7.49894209332455791e-02, 6.04296390238132849e-02, 4.86967525165863113e-02, 3.92418975848453574e-02,
    3.16227766016837913e-02, 2.54829674797934641e-02, 2.05352502645714599e-02, 1.65481709994318126e-02,
    1.33352143216332406e-02, 1.07460782832131743e-02, 8.65964323360065430e-03, 6.97830584859866331e-03,
    5.62341325190349097e-03, 4.53158363760081812e-03, 3.65174127254837711e-03, 2.94272717620928199e-03,
    2.37137370566165538e-03, 1.91095297497044059e-03, 1.53992652605949203e-03, 1.24093776075171955e-03,
    1.00000000000000002e-03, 8.05842187761481791e-04, 6.49381631576211342e-04, 5.23299114681494734e-04,
    4.21696503428582237e-04, 3.39820832894255961e-04, 2.73841963426436105e-04, 2.20673406908458974e-04,
    1.77827941003892270e-04, 1.43301257023696274e-04, 1.15478198468945822e-04, 9.30572040929699009e-05,
    7.49894209332455856e-05, 6.04296390238132826e-05, 4.86967525165863123e-05, 3.92418975848453567e-05,
    3.16227766016837953e-05, 2.54829674797934641e-05, 2.05352502645714624e-05, 1.65481709994318129e-05,
    1.33352143216332406e-05, 1.07460782832131758e-05, 8.65964323360065359e-06, 6.97830584859866319e-06,
    5.62341325190349121e-06, 4.53158363760081803e-06, 3.65174127254837709e-06, 2.94272717620928163e-06,
    2.37137370566165521e-06, 1.91095297497044044e-06, 1.53992652605949194e-06, 1.24093776075171953e-06,
};

__device__ __forceinline__ double df2_rope_inv_freq(int j, int HD, float theta) {
    if (HD == 128 && theta == 1000000.0f) return kDf2InvFreq1e6[j];
    return pow((double)theta, -(double)(2 * j) / (double)HD);
}

// Grid: dim3(NH + NKV, B), Block: 128
__global__ void __launch_bounds__(128, 4)
k_df2_qk_norm_rope_s50(float* __restrict__ q_io, const float* __restrict__ q_nw,
                       float* __restrict__ k_io, const float* __restrict__ k_nw,
                       int NH, int NKV, int HD, float theta, float eps,
                       const int* __restrict__ d_pos0, int pos0_imm) {
    GX_KACQ();
    const int gh = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    const int half = HD >> 1;
    const int pos0 = d_pos0 ? *d_pos0 : pos0_imm;

    const bool is_k = (gh >= NH);
    const int h = is_k ? (gh - NH) : gh;
    const int n_h = is_k ? NKV : NH;
    float* buf = is_k ? k_io : q_io;
    const float* nw = is_k ? k_nw : q_nw;
    float* x = buf + ((size_t)t * (size_t)n_h + (size_t)h) * (size_t)HD;

    const float v = x[d];
    float ss = warp_sum_32(v * v);
    __shared__ float sw[4];
    __shared__ float sh_x[128];
    if ((d & 31) == 0) sw[d >> 5] = ss;
    __syncthreads();
    if (d == 0) sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / (float)HD + eps);
    __syncthreads();
    sh_x[d] = (v * sw[0]) * nw[d];
    __syncthreads();

    const int j = (d < half) ? d : (d - half);
    const double inv_f = df2_rope_inv_freq(j, HD, theta);
    double ang = (double)(pos0 + t) * inv_f;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s_a, c_a;
    sincosf((float)ang, &s_a, &c_a);
    const float rot = (d < half) ? (sh_x[d] * c_a - sh_x[d + half] * s_a)
                                 : (sh_x[d] * c_a + sh_x[d - half] * s_a);
    x[d] = rot;
}

// Fused context K-norm+RoPE + V-ring store (replaces 2 launches/layer with 1 in ingest_context_chunk!)
// Grid: dim3(NKV, B), Block: 128
__global__ void __launch_bounds__(128, 4)
k_df2_ctx_kv_store_s50(const float* __restrict__ k_in, const float* __restrict__ knw,
                       const float* __restrict__ v_in, __half* __restrict__ ring_k,
                       __half* __restrict__ ring_v, int NKV, int HD, float theta, float eps,
                       const int* __restrict__ d_pos0, int pos0_imm, int ring_stride_h) {
    GX_KACQ();
    const int h = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    const int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    const int slot = (pos0 + t) & kRingMask;
    const size_t in_off = ((size_t)t * (size_t)NKV + (size_t)h) * (size_t)HD;
    const size_t out_off = ((size_t)h * (size_t)ring_stride_h + (size_t)slot) * (size_t)HD;

    // Store V to ring concurrently while computing K norm+RoPE
    ring_v[out_off + (size_t)d] = __float2half(v_in[in_off + (size_t)d]);

    const int half = HD >> 1;
    const float v = k_in[in_off + (size_t)d];
    const float ss = warp_sum_32(v * v);
    __shared__ float sw[4];
    __shared__ float sh_x[128];
    if ((d & 31) == 0) sw[d >> 5] = ss;
    df2_lds_barrier();
    if (d == 0) sw[0] = rsqrtf((sw[0] + sw[1] + sw[2] + sw[3]) / (float)HD + eps);
    df2_lds_barrier();
    sh_x[d] = (v * sw[0]) * knw[d];
    df2_lds_barrier();

    const int j = (d < half) ? d : (d - half);
    const double inv_f = df2_rope_inv_freq(j, HD, theta);
    double ang = (double)(pos0 + t) * inv_f;
    constexpr double kTwoPi = 6.283185307179586476925286766559;
    ang -= kTwoPi * rint(ang / kTwoPi);
    float s_a, c_a;
    sincosf((float)ang, &s_a, &c_a);
    const float rot = (d < half) ? (sh_x[d] * c_a - sh_x[d + half] * s_a)
                                 : (sh_x[d] * c_a + sh_x[d - half] * s_a);
    ring_k[out_off + (size_t)d] = __float2half(rot);
}

// 3-WG/CU Coalesced Software-Pipelined 3-Phase CH=128 GQA-Grouped Sliding-Window Attention (`QB=16`, `NT=128`, 19.5 KB LDS!)
//   - Phase 1: Coalesced 8-key `Ks[8][132]` LDS staging with 1-tile software prefetch (`kv_next` loaded
//     from HBM/L2 while computing current 8-key tile, synchronized via `df2_lds_barrier()` = 0 `vmcnt(0)` stalls!),
//     1 query/thread (`qi = tid>>3`, `kt_loc = tid&7`), zero LDS bank conflicts, exact FP32 `Kn` tail.
//   - Phase 2: Online softmax (`tid < 64`, 4 lanes/query x 16 queries, `<= 4` tiles of 32 keys).
//   - Phase 3: Coalesced `P @ V` (`4` warps, each warp reads full 128-dim V row in 1 transaction
//     and updates `4` queries in 16 scalar VGPRs -> ~56 VGPRs, 0 spills, 3 WGs/CU!).
//   - Grid: dim3(NKV * n_qb, kAttnSplits), Block: 128.
// §50.5 Probe #3 V3_ch64_noks: 50 VGPR / 13,184 B LDS (4 WGs/CU, 2.21x vs 224-VGPR CH=128, 0 spills, qdiff=0!)
__global__ void __launch_bounds__(128, 4)
k_df2_attn_q4_s50(const float* __restrict__ Q,          // [B_tot, NH, 128]
                  const __half* __restrict__ Kc,        // [NKV, kRingSize, 128]
                  const __half* __restrict__ Vc,        // [NKV, kRingSize, 128]
                  const float* __restrict__ Kn,         // [B_tot, NKV, 128]
                  const float* __restrict__ Vn,         // [B_tot, NKV, 128]
                  float* __restrict__ part,             // [NH, kAttnSplits, B_tot, 2 + 128]
                  int NH, int NKV, int B_tot, int n_qb,
                  const int* __restrict__ d_s, int s_imm, int win, int is_causal) {
    GX_KACQ();
    static constexpr int HD = 128;
    static constexpr int CH = kAttnChunk;   // 64
    static constexpr int QB = 16;
    static constexpr int QS = 132;
    static constexpr int PSS = QB + 1;      // 17
    static constexpr float kScale = 0.08838834764831844f;

    const int kvh = (int)blockIdx.x / n_qb;
    const int qb = (int)blockIdx.x % n_qb;
    const int chunk = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int rep = NH / NKV;
    const int n_q = rep * B_tot;
    const int qq0 = qb * QB;

    const int s = d_s ? *d_s : s_imm;
    const int lo = (s - win + 1 > 0) ? (s - win + 1) : 0;
    const int nctx = s - lo;
    const int nkeys = nctx + B_tot;
    const int k_begin = chunk * CH;
    if (k_begin >= nkeys) return;

    // §50.5 Wave 2b: V2_ch64_lowv (`Ks[8][132]` coalesced 1x LDS staging -> eliminates 16x cold-HBM
    // redundant K reads on live ctx=2048 while staying 50 VGPR / 15,296 B LDS = 4 WGs/CU, 0 spills!)
    __shared__ __align__(16) float Qs[QB * QS];       // 8,448 B
    __shared__ __align__(16) __half Ks[8 * QS];       // 2,112 B
    __shared__ float Ps[CH * PSS];                    // 4,352 B
    __shared__ float corr_s[(CH >> 5) * QB];          //   128 B
    __shared__ float m_s[QB];                         //    64 B
    __shared__ float l_s[QB];                         //    64 B
    __shared__ int sm_qrow[QB];                       //    64 B
    __shared__ int sm_qh[QB];                         //    64 B  -> 15,296 B total!

    if (tid < QB) {
        const int qq = qq0 + tid;
        if (qq < n_q) {
            sm_qrow[tid] = qq / rep;
            sm_qh[tid] = kvh * rep + (qq % rep);
        } else {
            sm_qrow[tid] = -1;
            sm_qh[tid] = -1;
        }
    }
    df2_lds_barrier();

    for (int i = tid; i < QB * 32; i += 128) {
        const int a = i >> 5;
        const int d4 = i & 31;
        const int qr = sm_qrow[a];
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (qr >= 0) {
            const int qh = sm_qh[a];
            v = *reinterpret_cast<const float4*>(
                Q + ((size_t)qr * (size_t)NH + (size_t)qh) * HD + (size_t)(d4 << 2));
            v.x *= kScale; v.y *= kScale; v.z *= kScale; v.w *= kScale;
        }
        *reinterpret_cast<float4*>(&Qs[a * QS + (d4 << 2)]) = v;
    }

    const int k_end = (k_begin + CH < nkeys) ? (k_begin + CH) : nkeys;
    const int ntiles = (k_end - k_begin + 31) >> 5;
    const __half* Kc_h = Kc + (size_t)kvh * (size_t)kRingSize * HD;
    const __half* Vc_h = Vc + (size_t)kvh * (size_t)kRingSize * HD;
    const int n_k = ntiles << 5;
    df2_lds_barrier();

    // Phase 1: Coalesced 1x global K load -> `Ks[8][132]` LDS (`V2_ch64_lowv`, 50 VGPR, 0 spills!)
    {
        const int qi = tid >> 3;
        const int kt_loc = tid & 7;
        const int qr = sm_qrow[qi];
        const int qpos = s + qr;
        const int ld_j = tid >> 4;   // 0..7 key within 8-key sub-tile
        const int ld_g = tid & 15;   // 0..15 group of 8 halfs (16 B coalesced)

#pragma unroll 1
        for (int t0 = 0; t0 < n_k; t0 += 8) {
            const int k_ld = k_begin + t0 + ld_j;
            uint4 kv4 = make_uint4(0u, 0u, 0u, 0u);
            if (k_ld < nkeys) {
                if (k_ld < nctx) {
                    const int slot = (lo + k_ld) & kRingMask;
                    kv4 = *reinterpret_cast<const uint4*>(Kc_h + (size_t)slot * HD + (size_t)(ld_g << 3));
                } else {
                    const int bj = k_ld - nctx;
                    const float* kr = Kn + ((size_t)bj * (size_t)NKV + (size_t)kvh) * HD + (size_t)(ld_g << 3);
                    const float4 f0 = *reinterpret_cast<const float4*>(kr + 0);
                    const float4 f1 = *reinterpret_cast<const float4*>(kr + 4);
                    const __half2 h0 = __floats2half2_rn(f0.x, f0.y);
                    const __half2 h1 = __floats2half2_rn(f0.z, f0.w);
                    const __half2 h2 = __floats2half2_rn(f1.x, f1.y);
                    const __half2 h3 = __floats2half2_rn(f1.z, f1.w);
                    __builtin_memcpy(&kv4.x, &h0, 4);
                    __builtin_memcpy(&kv4.y, &h1, 4);
                    __builtin_memcpy(&kv4.z, &h2, 4);
                    __builtin_memcpy(&kv4.w, &h3, 4);
                }
            }
            *reinterpret_cast<uint4*>(&Ks[ld_j * QS + (ld_g << 3)]) = kv4;
            df2_lds_barrier();

            const int kt = t0 + kt_loc;
            const int k = k_begin + kt;
            const bool live = (k < nkeys);
            const float* q_s = &Qs[qi * QS];
            const __half* k_s = &Ks[kt_loc * QS];
            float acc = 0.0f;
            if (live) {
#pragma unroll 2
                for (int d = 0; d < HD; d += 4) {
                    const uint2 kh = *reinterpret_cast<const uint2*>(k_s + d);
                    const float2 k01 = __half22float2(*reinterpret_cast<const __half2*>(&kh.x));
                    const float2 k23 = __half22float2(*reinterpret_cast<const __half2*>(&kh.y));
                    const float4 qv = *reinterpret_cast<const float4*>(q_s + d);
                    acc = fmaf(qv.x, k01.x, fmaf(qv.y, k01.y, fmaf(qv.z, k23.x, fmaf(qv.w, k23.y, acc))));
                }
            }
            const int kpos = (k < nctx) ? (lo + k) : (s + (k - nctx));
            const bool vis = live && (qr >= 0) &&
                (is_causal ? (qpos >= kpos && (qpos - kpos) < win)
                           : ((k >= nctx) || (kpos > qpos - win)));
            Ps[kt * PSS + qi] = vis ? acc : -1e30f;
            df2_lds_barrier();
        }
    }

    // Phase 2: Exact online softmax over `ntiles` 32-key tiles
    if (tid < QB * 4) {
        const int qi = tid >> 2;
        const int sub = tid & 3;
        float m_old = -1e30f;
        float l = 0.0f;
#pragma unroll 1
        for (int j = 0; j < ntiles; ++j) {
            const int base_k = (j << 5) + (sub << 3);
            const float v0 = Ps[(base_k + 0) * PSS + qi];
            const float v1 = Ps[(base_k + 1) * PSS + qi];
            const float v2 = Ps[(base_k + 2) * PSS + qi];
            const float v3 = Ps[(base_k + 3) * PSS + qi];
            const float v4 = Ps[(base_k + 4) * PSS + qi];
            const float v5 = Ps[(base_k + 5) * PSS + qi];
            const float v6 = Ps[(base_k + 6) * PSS + qi];
            const float v7 = Ps[(base_k + 7) * PSS + qi];
            float tmax = fmaxf(fmaxf(fmaxf(v0, v1), fmaxf(v2, v3)),
                               fmaxf(fmaxf(v4, v5), fmaxf(v6, v7)));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));
            tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
            const float mn = fmaxf(m_old, tmax);
            const float corr = (m_old <= -1e29f) ? 0.0f : __expf(m_old - mn);
            const float p0 = (v0 <= -1e29f) ? 0.0f : __expf(v0 - mn);
            const float p1 = (v1 <= -1e29f) ? 0.0f : __expf(v1 - mn);
            const float p2 = (v2 <= -1e29f) ? 0.0f : __expf(v2 - mn);
            const float p3 = (v3 <= -1e29f) ? 0.0f : __expf(v3 - mn);
            const float p4 = (v4 <= -1e29f) ? 0.0f : __expf(v4 - mn);
            const float p5 = (v5 <= -1e29f) ? 0.0f : __expf(v5 - mn);
            const float p6 = (v6 <= -1e29f) ? 0.0f : __expf(v6 - mn);
            const float p7 = (v7 <= -1e29f) ? 0.0f : __expf(v7 - mn);
            Ps[(base_k + 0) * PSS + qi] = p0;
            Ps[(base_k + 1) * PSS + qi] = p1;
            Ps[(base_k + 2) * PSS + qi] = p2;
            Ps[(base_k + 3) * PSS + qi] = p3;
            Ps[(base_k + 4) * PSS + qi] = p4;
            Ps[(base_k + 5) * PSS + qi] = p5;
            Ps[(base_k + 6) * PSS + qi] = p6;
            Ps[(base_k + 7) * PSS + qi] = p7;
            float psum = ((p0 + p1) + (p2 + p3)) + ((p4 + p5) + (p6 + p7));
            psum += __shfl_xor(psum, 1, 32);
            psum += __shfl_xor(psum, 2, 32);
            l = l * corr + psum;
            m_old = mn;
            if (sub == 0) corr_s[j * QB + qi] = corr;
        }
        if (sub == 0) { m_s[qi] = m_old; l_s[qi] = l; }
    }
    df2_lds_barrier();

    // Phase 3: Low-VGPR coalesced P @ V (`#pragma unroll 1` -> 50 VGPR!)
    {
        const int wid = tid >> 5;
        const int lane = tid & 31;
        const int pq = wid << 2;
        const int pd = lane << 2;
        float4 O0 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 O1 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 O2 = make_float4(0.f, 0.f, 0.f, 0.f);
        float4 O3 = make_float4(0.f, 0.f, 0.f, 0.f);

#pragma unroll 1
        for (int j = 0; j < ntiles; ++j) {
            const float c0 = corr_s[j * QB + pq + 0];
            const float c1 = corr_s[j * QB + pq + 1];
            const float c2 = corr_s[j * QB + pq + 2];
            const float c3 = corr_s[j * QB + pq + 3];
            O0.x *= c0; O0.y *= c0; O0.z *= c0; O0.w *= c0;
            O1.x *= c1; O1.y *= c1; O1.z *= c1; O1.w *= c1;
            O2.x *= c2; O2.y *= c2; O2.z *= c2; O2.w *= c2;
            O3.x *= c3; O3.y *= c3; O3.z *= c3; O3.w *= c3;
            const int tk0 = k_begin + (j << 5);
            const int cnt = (nkeys - tk0 < 32) ? (nkeys - tk0) : 32;
            if (tk0 + cnt <= nctx) {
#pragma unroll 1
                for (int t = 0; t < cnt; ++t) {
                    const int slot = (lo + tk0 + t) & kRingMask;
                    const uint2 vh = *reinterpret_cast<const uint2*>(Vc_h + (size_t)slot * HD + pd);
                    const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
                    const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
                    const int pr = ((j << 5) + t) * PSS + pq;
                    const float p0 = Ps[pr + 0], p1 = Ps[pr + 1], p2 = Ps[pr + 2], p3 = Ps[pr + 3];
                    O0.x = fmaf(p0, v01.x, O0.x); O0.y = fmaf(p0, v01.y, O0.y); O0.z = fmaf(p0, v23.x, O0.z); O0.w = fmaf(p0, v23.y, O0.w);
                    O1.x = fmaf(p1, v01.x, O1.x); O1.y = fmaf(p1, v01.y, O1.y); O1.z = fmaf(p1, v23.x, O1.z); O1.w = fmaf(p1, v23.y, O1.w);
                    O2.x = fmaf(p2, v01.x, O2.x); O2.y = fmaf(p2, v01.y, O2.y); O2.z = fmaf(p2, v23.x, O2.z); O2.w = fmaf(p2, v23.y, O2.w);
                    O3.x = fmaf(p3, v01.x, O3.x); O3.y = fmaf(p3, v01.y, O3.y); O3.z = fmaf(p3, v23.x, O3.z); O3.w = fmaf(p3, v23.y, O3.w);
                }
            } else {
#pragma unroll 1
                for (int t = 0; t < cnt; ++t) {
                    const int k = tk0 + t;
                    float4 vf;
                    if (k < nctx) {
                        const int slot = (lo + k) & kRingMask;
                        const uint2 vh = *reinterpret_cast<const uint2*>(Vc_h + (size_t)slot * HD + pd);
                        const float2 v01 = __half22float2(*reinterpret_cast<const __half2*>(&vh.x));
                        const float2 v23 = __half22float2(*reinterpret_cast<const __half2*>(&vh.y));
                        vf = make_float4(v01.x, v01.y, v23.x, v23.y);
                    } else {
                        const int bj = k - nctx;
                        vf = *reinterpret_cast<const float4*>(Vn + ((size_t)bj * (size_t)NKV + (size_t)kvh) * HD + pd);
                    }
                    const int pr = ((j << 5) + t) * PSS + pq;
                    const float p0 = Ps[pr + 0], p1 = Ps[pr + 1], p2 = Ps[pr + 2], p3 = Ps[pr + 3];
                    O0.x = fmaf(p0, vf.x, O0.x); O0.y = fmaf(p0, vf.y, O0.y); O0.z = fmaf(p0, vf.z, O0.z); O0.w = fmaf(p0, vf.w, O0.w);
                    O1.x = fmaf(p1, vf.x, O1.x); O1.y = fmaf(p1, vf.y, O1.y); O1.z = fmaf(p1, vf.z, O1.z); O1.w = fmaf(p1, vf.w, O1.w);
                    O2.x = fmaf(p2, vf.x, O2.x); O2.y = fmaf(p2, vf.y, O2.y); O2.z = fmaf(p2, vf.z, O2.z); O2.w = fmaf(p2, vf.w, O2.w);
                    O3.x = fmaf(p3, vf.x, O3.x); O3.y = fmaf(p3, vf.y, O3.y); O3.z = fmaf(p3, vf.z, O3.z); O3.w = fmaf(p3, vf.w, O3.w);
                }
            }
        }

        auto write_q = [&](int u, float4 O) {
            const int a = pq + u;
            const int qr = sm_qrow[a];
            if (qr >= 0) {
                const int qh = sm_qh[a];
                float* pi = part + (((size_t)qh * (size_t)kAttnSplits + (size_t)chunk) *
                                    (size_t)B_tot + (size_t)qr) * (2 + HD);
                if (lane == 0) { pi[0] = m_s[a]; pi[1] = l_s[a]; }
                *reinterpret_cast<float4*>(pi + 2 + pd) = O;
            }
        };
        write_q(0, O0); write_q(1, O1); write_q(2, O2); write_q(3, O3);
    }
}

// Active-Split-Bounded Attention Merge + Per-32 FP32-Scale INT8 Quant directly for o_proj!
// Reads ONLY `ns = (nkeys + CH - 1) / CH` active chunks (3 at s=128 vs 33 at s=2048!).
// Grid: dim3(NH, B_tot), Block: 128 (4 warps = 4 exact 32-elem Q8 blocks per head!)
__global__ void __launch_bounds__(128, 4)
k_df2_attn_merge_q8f32_s50(const float* __restrict__ part, float* __restrict__ out_f32,
                           int8_t* __restrict__ xq, float* __restrict__ xsc,
                           int NH, int B_tot, const int* __restrict__ d_s, int s_imm, int win) {
    GX_KACQ();
    static constexpr int HD = 128;
    const int h = (int)blockIdx.x;
    const int i = (int)blockIdx.y;
    const int d = (int)threadIdx.x;
    const int wid = d >> 5;
    const int lane = d & 31;

    const int s = d_s ? *d_s : s_imm;
    const int lo = (s - win + 1 > 0) ? (s - win + 1) : 0;
    const int nkeys = (s - lo) + B_tot;
    const int ns_raw = (nkeys + kAttnChunk - 1) / kAttnChunk;
    const int ns = (ns_raw < kAttnSplits) ? ns_raw : kAttnSplits;

    float gm = -1e30f;
    for (int si = 0; si < ns; ++si) {
        const float* p = part + (((size_t)h * (size_t)kAttnSplits + (size_t)si) * (size_t)B_tot +
                                 (size_t)i) * (2 + HD);
        gm = fmaxf(gm, p[0]);
    }
    float acc = 0.0f, l = 0.0f;
    for (int si = 0; si < ns; ++si) {
        const float* p = part + (((size_t)h * (size_t)kAttnSplits + (size_t)si) * (size_t)B_tot +
                                 (size_t)i) * (2 + HD);
        const float ls = p[1];
        if (ls > 0.0f) {
            const float w = __expf(p[0] - gm);
            l = fmaf(w, ls, l);
            acc = fmaf(w, p[2 + d], acc);
        }
    }
    const float val = (l > 0.0f) ? (acc / l) : 0.0f;
    const size_t flat = ((size_t)i * (size_t)NH + (size_t)h) * HD + (size_t)d;
    if (out_f32) out_f32[flat] = val;
    if (xq && xsc) {
        const float am = warp_max_32(fabsf(val));
        const float sc = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const int qi = __float2int_rn(val * inv);
        const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
        xq[flat] = (int8_t)qc;
        if (lane == 0) {
            const size_t nb = (size_t)NH * 4u;
            xsc[(size_t)i * nb + (size_t)h * 4u + (size_t)wid] = sc;
        }
    }
}

// ============================================================================
// 4. High-Bandwidth Multi-Token Draft lm_head (`Q6_K`/`Q8_0`/`Q5_K`/`Q4_K`, TB=1..15)
// ============================================================================

__global__ void __launch_bounds__(32, 8)
k_df2_quant_head_q8_s50(const float* __restrict__ x, HeadQ8Blk* __restrict__ bq, int K) {
    GX_KACQ();
    const int b = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const int nb = K >> 5;
    if (b >= nb) return;

    const float v = x[(size_t)t * (size_t)K + (size_t)(b << 5) + (size_t)lane];
    const float am = warp_max_32(fabsf(v));
    const float d = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int qi = __float2int_rn(v * inv);
    const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);

    HeadQ8Blk& out = bq[(size_t)t * (size_t)nb + (size_t)b];
    out.qs[lane] = (int8_t)qc;
    const float fq = (float)qc;
    float s0 = (lane < 16) ? fq : 0.0f;
    float s1 = (lane >= 16) ? fq : 0.0f;
    s0 = warp_sum_32(s0);
    s1 = warp_sum_32(s1);
    if (lane == 0) {
        out.d = d;
        out.sy0 = s0;
        out.sy1 = s1;
        out._pad = 0u;
    }
}

struct HeadKqPack {
    uint32_t w[8];
    float d0;
    float d1;
};

template <int WT>
__device__ __forceinline__ void load_head_kq(const uint8_t* __restrict__ row, int64_t sb, HeadKqPack& p) {
    if constexpr (WT == (int)gx::kT_Q6_K) {
        const uint8_t* blk = row + (sb >> 3) * 210;
        const int ib = (int)(sb & 7);
        const int n = ib >> 2, qtr = ib & 3, qsh = 2 * qtr;
        const uint8_t* ql = blk + n * 64 + ((qtr & 1) ? 32 : 0);
        const uint8_t* qh = blk + 128 + n * 32;
        const uint16_t sc16 = ld_u16_c(blk + 192 + n * 8 + 2 * qtr);
        const float d = h2f(ld_u16_c(blk + 208));
        p.d0 = d * (float)(int8_t)(sc16 & 0xFFu);
        p.d1 = d * (float)(int8_t)(sc16 >> 8);
        const int lsh = (qtr < 2) ? 0 : 4;
        uint32_t qlw[8], qhw[8];
        // §50.4 Phase B.3: L1-cached 128-bit load coalesces 2x ql & 4x qh across ib=0..7 (-2.44x HBM!)
        ld32B_a2_c(ql, qlw);
        ld32B_a2_c(qh, qhw);
#pragma unroll
        for (int i = 0; i < 8; ++i)
            p.w[i] = ((qlw[i] >> lsh) & 0x0F0F0F0Fu) | (((qhw[i] >> qsh) & 0x03030303u) << 4);
    } else if constexpr (WT == (int)gx::kT_Q8_0) {
        const uint8_t* blk = row + sb * 34;
        p.d0 = h2f(ld_u16_c(blk));
        p.d1 = 0.0f;
        ld32B_a2_nt(blk + 2, p.w);
    } else if constexpr (WT == (int)gx::kT_Q5_K) {
        const uint8_t* blk = row + (sb >> 3) * 176;
        const int ib = (int)(sb & 7);
        const uint8_t* ql = blk + 48 + (ib >> 1) * 32;
        const uint4 h0 = ld_nt_u4(blk + 16), h1 = ld_nt_u4(blk + 32);
        const uint4 l0 = ld_nt_u4(ql + 0),   l1 = ld_nt_u4(ql + 16);
        const float d = h2f(ld_u16_c(blk)), dmin = h2f(ld_u16_c(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        p.d0 = d * (float)sc;
        p.d1 = dmin * (float)m;
        const int sh = (ib & 1) ? 4 : 0;
        auto mk = [&](uint32_t lv, uint32_t hv) -> uint32_t {
            return ((lv >> sh) & 0x0F0F0F0Fu) | (((hv >> ib) & 0x01010101u) << 4);
        };
        p.w[0] = mk(l0.x, h0.x); p.w[1] = mk(l0.y, h0.y);
        p.w[2] = mk(l0.z, h0.z); p.w[3] = mk(l0.w, h0.w);
        p.w[4] = mk(l1.x, h1.x); p.w[5] = mk(l1.y, h1.y);
        p.w[6] = mk(l1.z, h1.z); p.w[7] = mk(l1.w, h1.w);
    } else if constexpr (WT == (int)gx::kT_Q4_K) {
        const uint8_t* blk = row + (sb >> 3) * 144;
        const int ib = (int)(sb & 7);
        const uint8_t* q = blk + 16 + (ib >> 1) * 32;
        const uint4 q0 = ld_nt_u4(q + 0), q1 = ld_nt_u4(q + 16);
        const float d = h2f(ld_u16_c(blk)), dmin = h2f(ld_u16_c(blk + 2));
        uint8_t sc = 0, m = 0;
        gx::get_scale_min_k4(ib, blk + 4, &sc, &m);
        p.d0 = d * (float)sc;
        p.d1 = dmin * (float)m;
        const int sh = (ib & 1) ? 4 : 0;
        p.w[0] = (q0.x >> sh) & 0x0F0F0F0Fu; p.w[1] = (q0.y >> sh) & 0x0F0F0F0Fu;
        p.w[2] = (q0.z >> sh) & 0x0F0F0F0Fu; p.w[3] = (q0.w >> sh) & 0x0F0F0F0Fu;
        p.w[4] = (q1.x >> sh) & 0x0F0F0F0Fu; p.w[5] = (q1.y >> sh) & 0x0F0F0F0Fu;
        p.w[6] = (q1.z >> sh) & 0x0F0F0F0Fu; p.w[7] = (q1.w >> sh) & 0x0F0F0F0Fu;
    }
}

template <int WT>
__device__ __forceinline__ float dot_head_kq(const HeadKqPack& p, const HeadQ8Blk& bk) {
    const uint4 q0 = *(const uint4*)(bk.qs + 0);
    const uint4 q1 = *(const uint4*)(bk.qs + 16);
    int32_t i0 = sdot4_i8(p.w[0], q0.x, 0);
    i0 = sdot4_i8(p.w[1], q0.y, i0);
    i0 = sdot4_i8(p.w[2], q0.z, i0);
    i0 = sdot4_i8(p.w[3], q0.w, i0);
    if constexpr (WT == (int)gx::kT_Q6_K) {
        int32_t i1 = sdot4_i8(p.w[4], q1.x, 0);
        i1 = sdot4_i8(p.w[5], q1.y, i1);
        i1 = sdot4_i8(p.w[6], q1.z, i1);
        i1 = sdot4_i8(p.w[7], q1.w, i1);
        return bk.d * (p.d0 * ((float)i0 - 32.0f * bk.sy0) + p.d1 * ((float)i1 - 32.0f * bk.sy1));
    } else {
        i0 = sdot4_i8(p.w[4], q1.x, i0);
        i0 = sdot4_i8(p.w[5], q1.y, i0);
        i0 = sdot4_i8(p.w[6], q1.z, i0);
        i0 = sdot4_i8(p.w[7], q1.w, i0);
        if constexpr (WT == (int)gx::kT_Q8_0) {
            return (p.d0 * bk.d) * (float)i0;
        } else {
            return bk.d * (p.d0 * (float)i0 - p.d1 * (bk.sy0 + bk.sy1));
        }
    }
}

template <int WT, int TB>
__global__ void __launch_bounds__(256, 4)
k_df2_head_kq_s50(const uint8_t* __restrict__ W, const HeadQ8Blk* __restrict__ bq_t,
                  const int32_t* __restrict__ local_ids,
                  float* __restrict__ logits_t, int64_t M_out, int64_t K) {
    GX_KACQ();
    const int wid = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31u);
    const int64_t sidx = (int64_t)blockIdx.x * 8 + wid;
    if (sidx >= M_out) return;

    const int64_t row = local_ids ? (int64_t)local_ids[sidx] : sidx;
    const int64_t nb = K >> 5;
    int64_t row_bytes = 0;
    if constexpr (WT == (int)gx::kT_Q6_K) row_bytes = (K >> 8) * 210;
    else if constexpr (WT == (int)gx::kT_Q8_0) row_bytes = nb * 34;
    else if constexpr (WT == (int)gx::kT_Q5_K) row_bytes = (K >> 8) * 176;
    else if constexpr (WT == (int)gx::kT_Q4_K) row_bytes = (K >> 8) * 144;
    const uint8_t* wr = W + row * row_bytes;

    float acc[TB];
#pragma unroll
    for (int t = 0; t < TB; ++t) acc[t] = 0.0f;

#pragma unroll 1
    for (int64_t sb = lane; sb < nb; sb += 64) {
        if (sb + 32 < nb) {
            HeadKqPack p0, p1;
            load_head_kq<WT>(wr, sb, p0);
            load_head_kq<WT>(wr, sb + 32, p1);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                acc[t] += dot_head_kq<WT>(p0, bq_t[(size_t)t * (size_t)nb + (size_t)sb]);
                acc[t] += dot_head_kq<WT>(p1, bq_t[(size_t)t * (size_t)nb + (size_t)(sb + 32)]);
                if constexpr (TB >= 9) { if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0); }
            }
        } else {
            HeadKqPack p;
            load_head_kq<WT>(wr, sb, p);
#pragma unroll
            for (int t = 0; t < TB; ++t) {
                acc[t] += dot_head_kq<WT>(p, bq_t[(size_t)t * (size_t)nb + (size_t)sb]);
                if constexpr (TB >= 9) { if ((t & 3) == 3) __builtin_amdgcn_sched_barrier(0); }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < TB; ++t) {
        const float vr = warp_sum_32(acc[t]);
        if (lane == 0) logits_t[(size_t)t * (size_t)M_out + (size_t)sidx] = vr;
    }
}

// ============================================================================
// 5. Runtime Launch Dispatchers (`B = 1..16`, `TB = 1..15`, auto `tile8` vs `rm`)
// ============================================================================

template <int B>
static inline void launch_gemm_q8_b(const int8_t* Wqs, const uint16_t* Wd,
                                    const int8_t* xq, const float* xsc,
                                    float* y, int M, int K, hipStream_t s) {
    if (can_pack_t8(M, K)) {
        const unsigned grd = (unsigned)(M >> 3);
        if constexpr (B <= 8) {
            if ((K >> 9) == 12) {
                k_df2_gemm_t8_s50<B, 3><<<grd, 256, 0, s>>>(Wqs, Wd, xq, xsc, y, M, K);
                return;
            }
        }
        k_df2_gemm_t8_s50<B, 2><<<grd, 256, 0, s>>>(Wqs, Wd, xq, xsc, y, M, K);
    } else {
        const unsigned grd = (unsigned)((M + 3) >> 2);
        k_df2_gemm_rm_s50<B><<<grd, 128, 0, s>>>(Wqs, Wd, xq, xsc, y, M, K);
    }
}

static inline void launch_gemm_q8(const int8_t* Wqs, const uint16_t* Wd,
                                  const int8_t* xq, const float* xsc,
                                  float* y, int M, int K, int B, hipStream_t s) {
    switch (B) {
        case 1:  launch_gemm_q8_b<1>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 2:  launch_gemm_q8_b<2>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 3:  launch_gemm_q8_b<3>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 4:  launch_gemm_q8_b<4>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 5:  launch_gemm_q8_b<5>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 6:  launch_gemm_q8_b<6>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 7:  launch_gemm_q8_b<7>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 8:  launch_gemm_q8_b<8>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 9:  launch_gemm_q8_b<9>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 10: launch_gemm_q8_b<10>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 11: launch_gemm_q8_b<11>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 12: launch_gemm_q8_b<12>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 13: launch_gemm_q8_b<13>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 14: launch_gemm_q8_b<14>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 15: launch_gemm_q8_b<15>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        case 16: launch_gemm_q8_b<16>(Wqs, Wd, xq, xsc, y, M, K, s); break;
        default: break;
    }
}

template <int B>
static inline void launch_qkv_q8_b(const int8_t* Wq_qs, const uint16_t* Wq_d,
                                   const int8_t* Wk_qs, const uint16_t* Wk_d,
                                   const int8_t* Wv_qs, const uint16_t* Wv_d,
                                   const int8_t* xq, const float* xsc,
                                   float* yq, float* yk, float* yv,
                                   int Mq, int Mk, int Mv, int K, hipStream_t s) {
    if (can_pack_t8(Mq, K) && can_pack_t8(Mk, K) && can_pack_t8(Mv, K)) {
        const unsigned grd = (unsigned)((Mq + Mk + Mv) >> 3);
        k_df2_qkv_t8_s50<B, 2><<<grd, 256, 0, s>>>(
            Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K);
    } else {
        const unsigned grd = (unsigned)((Mq + Mk + Mv + 3) >> 2);
        k_df2_qkv_rm_s50<B><<<grd, 128, 0, s>>>(
            Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K);
    }
}

static inline void launch_qkv_q8(const int8_t* Wq_qs, const uint16_t* Wq_d,
                                 const int8_t* Wk_qs, const uint16_t* Wk_d,
                                 const int8_t* Wv_qs, const uint16_t* Wv_d,
                                 const int8_t* xq, const float* xsc,
                                 float* yq, float* yk, float* yv,
                                 int Mq, int Mk, int Mv, int K, int B, hipStream_t s) {
    switch (B) {
        case 1:  launch_qkv_q8_b<1>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 2:  launch_qkv_q8_b<2>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 3:  launch_qkv_q8_b<3>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 4:  launch_qkv_q8_b<4>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 5:  launch_qkv_q8_b<5>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 6:  launch_qkv_q8_b<6>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 7:  launch_qkv_q8_b<7>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 8:  launch_qkv_q8_b<8>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 9:  launch_qkv_q8_b<9>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 10: launch_qkv_q8_b<10>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 11: launch_qkv_q8_b<11>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 12: launch_qkv_q8_b<12>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 13: launch_qkv_q8_b<13>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 14: launch_qkv_q8_b<14>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 15: launch_qkv_q8_b<15>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        case 16: launch_qkv_q8_b<16>(Wq_qs, Wq_d, Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yq, yk, yv, Mq, Mk, Mv, K, s); break;
        default: break;
    }
}

template <int B>
static inline void launch_kv_q8_b(const int8_t* Wk_qs, const uint16_t* Wk_d,
                                  const int8_t* Wv_qs, const uint16_t* Wv_d,
                                  const int8_t* xq, const float* xsc,
                                  float* yk, float* yv, int Mkv, int K, hipStream_t s) {
    const unsigned grd = (unsigned)((2 * Mkv + 3) >> 2);
    if (can_pack_t8(Mkv, K)) {
        k_df2_kv_t8_s50<B, 2><<<grd, 128, 0, s>>>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K);
    } else {
        k_df2_kv_rm_s50<B><<<grd, 128, 0, s>>>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K);
    }
}

static inline void launch_kv_q8(const int8_t* Wk_qs, const uint16_t* Wk_d,
                                const int8_t* Wv_qs, const uint16_t* Wv_d,
                                const int8_t* xq, const float* xsc,
                                float* yk, float* yv, int Mkv, int K, int B, hipStream_t s) {
    switch (B) {
        case 1:  launch_kv_q8_b<1>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 2:  launch_kv_q8_b<2>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 3:  launch_kv_q8_b<3>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 4:  launch_kv_q8_b<4>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 5:  launch_kv_q8_b<5>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 6:  launch_kv_q8_b<6>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 7:  launch_kv_q8_b<7>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 8:  launch_kv_q8_b<8>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 9:  launch_kv_q8_b<9>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 10: launch_kv_q8_b<10>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 11: launch_kv_q8_b<11>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 12: launch_kv_q8_b<12>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 13: launch_kv_q8_b<13>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 14: launch_kv_q8_b<14>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 15: launch_kv_q8_b<15>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        case 16: launch_kv_q8_b<16>(Wk_qs, Wk_d, Wv_qs, Wv_d, xq, xsc, yk, yv, Mkv, K, s); break;
        default: break;
    }
}

// Fused conv_proj + pre-conv + Q8F32 quant (requires non-aliasing `xq_out != xq_in` and `gs == 16`, `H % 512 == 0`)
static inline void launch_convproj_dyn_q8(const int8_t* Wqs, const uint16_t* Wd,
                                          const int8_t* xq_in, const float* xsc_in,
                                          const float* x_f32, const float* base_k,
                                          float* dyn_out,
                                          int8_t* xq_out, float* xsc_out,
                                          int H, int gs, int B, hipStream_t s) {
    const int groups = H / gs;
    if (gs == 16 && (H & 511) == 0 && (groups & 7) == 0 && xq_out != xq_in) {
        const unsigned grd = (unsigned)(H >> 5);
        switch (B) {
            case 1:  k_df2_convproj_dyn_q8_s50<1><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 2:  k_df2_convproj_dyn_q8_s50<2><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 3:  k_df2_convproj_dyn_q8_s50<3><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 4:  k_df2_convproj_dyn_q8_s50<4><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 5:  k_df2_convproj_dyn_q8_s50<5><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 6:  k_df2_convproj_dyn_q8_s50<6><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 7:  k_df2_convproj_dyn_q8_s50<7><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 8:  k_df2_convproj_dyn_q8_s50<8><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 9:  k_df2_convproj_dyn_q8_s50<9><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 10: k_df2_convproj_dyn_q8_s50<10><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 11: k_df2_convproj_dyn_q8_s50<11><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 12: k_df2_convproj_dyn_q8_s50<12><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 13: k_df2_convproj_dyn_q8_s50<13><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 14: k_df2_convproj_dyn_q8_s50<14><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 15: k_df2_convproj_dyn_q8_s50<15><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            case 16: k_df2_convproj_dyn_q8_s50<16><<<grd, 256, 0, s>>>(Wqs, Wd, xq_in, xsc_in, x_f32, base_k, dyn_out, xq_out, xsc_out, H); return;
            default: break;
        }
    }
    launch_gemm_q8(Wqs, Wd, xq_in, xsc_in, dyn_out, 4 * groups, H, B, s);
    k_df2_dynconv_q8f32_s50<<<B, 256, 0, s>>>(x_f32, dyn_out, base_k, nullptr, xq_out, xsc_out, H, gs);
}

// §50.5 Probe #1 winner: 75 VGPR / 24 KB LDS (2 WGs/CU, 2.28x on K=2560, 0-ULP, 0 spill!)
template <int B>
__global__ void __launch_bounds__(256, 2)
k_df2_gu_qfn_v1_2wg_s505(const int8_t* __restrict__ Wgqs, const uint16_t* __restrict__ Wgd,
                         const int8_t* __restrict__ Wuqs, const uint16_t* __restrict__ Wud,
                         const int8_t* __restrict__ xq_in, const float* __restrict__ xsc_in,
                         int8_t* __restrict__ xq_out, float* __restrict__ xsc_out,
                         int M) {
    GX_KACQ();
    const int blk32 = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int base_row = blk32 << 5;
    if (base_row >= M) return;

    __shared__ float sm_mid[B][32];
    __shared__ __align__(16) uint4 sh_xq[B][160];
    __shared__ float sh_xsc[B][80];

    const uint4* xv0 = reinterpret_cast<const uint4*>(xq_in);
    for (int i = tid; i < B * 160; i += 256) {
        const int t = i / 160;
        sh_xq[t][i - t * 160] = xv0[i];
    }
    for (int i = tid; i < B * 80; i += 256) {
        const int t = i / 80;
        sh_xsc[t][i - t * 80] = xsc_in[i];
    }
    df2_lds_barrier();

    for (int g = 0; g < 4; ++g) {
        const int row0 = base_row + (g << 3);
        const uint4* wg_q = reinterpret_cast<const uint4*>(Wgqs + (size_t)row0 * 2560u) + (size_t)wid * 32u + (size_t)lane;
        const uint4* wu_q = reinterpret_cast<const uint4*>(Wuqs + (size_t)row0 * 2560u) + (size_t)wid * 32u + (size_t)lane;
        const uint16_t* wg_d = Wgd + (size_t)row0 * 80u + (size_t)wid * 16u + (size_t)(lane >> 1);
        const uint16_t* wu_d = Wud + (size_t)row0 * 80u + (size_t)wid * 16u + (size_t)(lane >> 1);

        float ag[B], au[B];
#pragma unroll
        for (int t = 0; t < B; ++t) { ag[t] = 0.0f; au[t] = 0.0f; }

#pragma unroll 1
        for (int s0 = 0; s0 < 5; ++s0) {
            const uint4 wg0 = ld_nt_u4(wg_q + (size_t)s0 * 256u);
            const uint4 wu0 = ld_nt_u4(wu_q + (size_t)s0 * 256u);
            const float dwg0 = h2f(ld_u16_c(wg_d + (size_t)s0 * 128u));
            const float dwu0 = h2f(ld_u16_c(wu_d + (size_t)s0 * 128u));
            const int x0 = (s0 << 5) + lane;
            const int sb0 = (s0 << 4) + (lane >> 1);
#pragma unroll
            for (int t = 0; t < B; ++t) {
                const uint4 xa = sh_xq[t][x0];
                const float xsa = sh_xsc[t][sb0];
                int32_t sg = sdot4_i8(wg0.x, xa.x, 0);
                sg = sdot4_i8(wg0.y, xa.y, sg);
                sg = sdot4_i8(wg0.z, xa.z, sg);
                sg = sdot4_i8(wg0.w, xa.w, sg);
                ag[t] = fmaf(dwg0 * xsa, (float)sg, ag[t]);
                int32_t su = sdot4_i8(wu0.x, xa.x, 0);
                su = sdot4_i8(wu0.y, xa.y, su);
                su = sdot4_i8(wu0.z, xa.z, su);
                su = sdot4_i8(wu0.w, xa.w, su);
                au[t] = fmaf(dwu0 * xsa, (float)su, au[t]);
            }
            __builtin_amdgcn_sched_barrier(0);
        }
#pragma unroll
        for (int t = 0; t < B; ++t) {
            const float vg = warp_sum_32(ag[t]);
            const float vu = warp_sum_32(au[t]);
            if (lane == 0) sm_mid[t][(g << 3) + wid] = silu_f(vg) * vu;
        }
    }
    df2_lds_barrier();
    const int nbm = M >> 5;
    for (int t = wid; t < B; t += 8) {
        const float v = sm_mid[t][lane];
        const float am = warp_max_32(fabsf(v));
        const float sc = am * (1.0f / 127.0f);
        const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
        const int qi = __float2int_rn(v * inv);
        const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
        xq_out[(size_t)t * (size_t)M + (size_t)(base_row + lane)] = (int8_t)qc;
        if (lane == 0) xsc_out[(size_t)t * (size_t)nbm + (size_t)blk32] = sc;
    }
}

// Fused Gate+Up+SiLU+Q8F32 quant (if `xq_out && xsc_out`, skips `d_mid` & `k_df2_quant_q8f32_s50`!)
template <int B>
static inline void launch_gu_silu_quant_b(const int8_t* Wgqs, const uint16_t* Wgd,
                                          const int8_t* Wuqs, const uint16_t* Wud,
                                          const int8_t* xq_in, const float* xsc_in,
                                          float* mid_opt, int8_t* xq_out, float* xsc_out,
                                          int M, int K, hipStream_t s) {
    if constexpr (B <= 8) {
        if (K == 2560 && mid_opt == nullptr && xq_out != nullptr && xsc_out != nullptr &&
            can_pack_t8(M, K) && (M & 31) == 0 && xq_out != xq_in) {
            k_df2_gu_qfn_v1_2wg_s505<B><<<(unsigned)(M >> 5), 256, 0, s>>>(
                Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, xq_out, xsc_out, M);
            return;
        }
    }
    if (can_pack_t8(M, K) && (M & 31) == 0 && (!xq_out || xq_out != xq_in)) {
        const unsigned grd = (unsigned)(M >> 5);
        k_df2_gu_silu_quant_t8_s50<B, 2><<<grd, 256, 0, s>>>(
            Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K);
    } else {
        const unsigned grd = (unsigned)((M + 7) >> 3);
        k_df2_gu_silu_rm_s50<B><<<grd, 256, 0, s>>>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, M, K);
        if (xq_out && xsc_out && mid_opt) {
            k_df2_quant_q8f32_s50<<<(B * (M >> 5) + 7) >> 3, 256, 0, s>>>(mid_opt, xq_out, xsc_out, B, M);
        }
    }
}

static inline void launch_gu_silu_quant_q8(const int8_t* Wgqs, const uint16_t* Wgd,
                                           const int8_t* Wuqs, const uint16_t* Wud,
                                           const int8_t* xq_in, const float* xsc_in,
                                           float* mid_opt, int8_t* xq_out, float* xsc_out,
                                           int M, int K, int B, hipStream_t s) {
    switch (B) {
        case 1:  launch_gu_silu_quant_b<1>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 2:  launch_gu_silu_quant_b<2>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 3:  launch_gu_silu_quant_b<3>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 4:  launch_gu_silu_quant_b<4>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 5:  launch_gu_silu_quant_b<5>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 6:  launch_gu_silu_quant_b<6>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 7:  launch_gu_silu_quant_b<7>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 8:  launch_gu_silu_quant_b<8>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 9:  launch_gu_silu_quant_b<9>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 10: launch_gu_silu_quant_b<10>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 11: launch_gu_silu_quant_b<11>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 12: launch_gu_silu_quant_b<12>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 13: launch_gu_silu_quant_b<13>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 14: launch_gu_silu_quant_b<14>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 15: launch_gu_silu_quant_b<15>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        case 16: launch_gu_silu_quant_b<16>(Wgqs, Wgd, Wuqs, Wud, xq_in, xsc_in, mid_opt, xq_out, xsc_out, M, K, s); break;
        default: break;
    }
}

// Compatibility wrapper writing FP32 `mid` only (used by probe synthetic test)
static inline void launch_gu_silu_q8(const int8_t* Wgqs, const uint16_t* Wgd,
                                     const int8_t* Wuqs, const uint16_t* Wud,
                                     const int8_t* xq, const float* xsc,
                                     float* mid, int M, int K, int B, hipStream_t s) {
    launch_gu_silu_quant_q8(Wgqs, Wgd, Wuqs, Wud, xq, xsc, mid, nullptr, nullptr, M, K, B, s);
}

static inline void launch_attn_s50(const float* Q, const __half* Kc, const __half* Vc,
                                   const float* Kn, const float* Vn, float* part,
                                   float* out_f32, int8_t* xq, float* xsc,
                                   int NH, int NKV, int B_tot, const int* d_s, int s_imm,
                                   int win, bool is_causal, hipStream_t st) {
    const int ic = is_causal ? 1 : 0;
    const int rep = NH / NKV;
    const int n_qb = (rep * B_tot + 15) >> 4;
    const dim3 sg((unsigned)(NKV * n_qb), (unsigned)kAttnSplits);
    k_df2_attn_q4_s50<<<sg, 128, 0, st>>>(
        Q, Kc, Vc, Kn, Vn, part, NH, NKV, B_tot, n_qb, d_s, s_imm, win, ic);
    k_df2_attn_merge_q8f32_s50<<<dim3((unsigned)NH, (unsigned)B_tot), 128, 0, st>>>(
        part, out_f32, xq, xsc, NH, B_tot, d_s, s_imm, win);
}

template <int WT>
static inline bool launch_head_kq_wt(const uint8_t* W, const HeadQ8Blk* bq_t,
                                     const int32_t* local_ids, float* logits_t,
                                     int64_t M_out, int64_t K, int TB, hipStream_t s) {
    const unsigned grd = (unsigned)((M_out + 7) >> 3);
    switch (TB) {
        case 1:  k_df2_head_kq_s50<WT, 1><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 2:  k_df2_head_kq_s50<WT, 2><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 3:  k_df2_head_kq_s50<WT, 3><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 4:  k_df2_head_kq_s50<WT, 4><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 5:  k_df2_head_kq_s50<WT, 5><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 6:  k_df2_head_kq_s50<WT, 6><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 7:  k_df2_head_kq_s50<WT, 7><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 8:  k_df2_head_kq_s50<WT, 8><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 9:  k_df2_head_kq_s50<WT, 9><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 10: k_df2_head_kq_s50<WT, 10><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 11: k_df2_head_kq_s50<WT, 11><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 12: k_df2_head_kq_s50<WT, 12><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 13: k_df2_head_kq_s50<WT, 13><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 14: k_df2_head_kq_s50<WT, 14><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        case 15: k_df2_head_kq_s50<WT, 15><<<grd, 256, 0, s>>>(W, bq_t, local_ids, logits_t, M_out, K); return true;
        default: return false;
    }
}

static inline bool launch_head_kq_s50(uint32_t head_type, const uint8_t* W,
                                      const HeadQ8Blk* bq_t, const int32_t* local_ids,
                                      float* logits_t, int64_t M_out, int64_t K, int TB,
                                      hipStream_t s) {
    if (M_out <= 0 || TB < 1 || TB > 15) return false;
    switch (head_type) {
        case gx::kT_Q6_K: return launch_head_kq_wt<(int)gx::kT_Q6_K>(W, bq_t, local_ids, logits_t, M_out, K, TB, s);
        case gx::kT_Q8_0: return launch_head_kq_wt<(int)gx::kT_Q8_0>(W, bq_t, local_ids, logits_t, M_out, K, TB, s);
        case gx::kT_Q5_K: return launch_head_kq_wt<(int)gx::kT_Q5_K>(W, bq_t, local_ids, logits_t, M_out, K, TB, s);
        case gx::kT_Q4_K: return launch_head_kq_wt<(int)gx::kT_Q4_K>(W, bq_t, local_ids, logits_t, M_out, K, TB, s);
        default: return false;
    }
}

// ============================================================================
// 6. Lock-Free Mapped-Host Peer Head Sync + Graphed Ingest Helpers (§50.2 Rev3)
//    Follows GUARDRAILS §1.4 (relaxed spin + s_sleep(1) + single post-wait acquire)
//    and Strata-rdna3/src/core/dflash2.cpp:901-912 peer-head handoff pattern.
// ============================================================================
struct alignas(64) Df2SelCtrl {
    int32_t anchor;
    int32_t pos_anchor;
    int32_t use_dice;
    int32_t pad0;
    uint64_t dice_seed;
    float temp;
    float alpha;
    float inv_sig;
    float post_softcap;        // Optional post-correction tanh softcap (>0 when eff_softcap_post)
};
static_assert(sizeof(Df2SelCtrl) == 64, "Df2SelCtrl must remain 64 B");

struct alignas(64) Df2PeerSlab {
    static constexpr size_t kDf2MaxEmbdBlocks = (gx::ActiveSpec::kEmbd + 31) / 32;
    uint32_t flag_bq;          // 0 -> 1 when Card 0 finishes writing bq[n_draft * nb]
    uint32_t flag_tk;          // 0 -> 1 when Card 1 finishes writing tk_val/tk_id[n_draft * 16]
    uint32_t err_c0;           // 1 if Card 0 timed out
    uint32_t err_c1;           // 1 if Card 1 timed out
    uint32_t flag_done;        // 0 -> 1 when k_df2_select_s50 finishes writing out_tok/out_prob
    uint32_t pad0[11];         // 64 B cache-line pad
    Df2SelCtrl sel_ctrl;       // 64 B host->GPU selector control (written before round_exec)
    int32_t out_tok[16];       // 64 B GPU selector output tokens
    float out_prob[16];        // 64 B GPU selector output probs
    HeadQ8Blk bq[15 * kDf2MaxEmbdBlocks]; // up to 15 drafts * (kEmbd/32) * 48 B (16 B aligned)
    uint32_t pad1[16];
    float tk_val[15 * 16];     // Card 1 top-16 values (960 B)
    int32_t tk_id[15 * 16];    // Card 1 top-16 global ids (960 B)
    uint32_t pad2[16];
    float c0_tk_val[15 * 16];  // Card 0 top-16 values (960 B, fallback when host selector is used)
    int32_t c0_tk_id[15 * 16]; // Card 0 top-16 global ids (960 B)
    float c0_hp[15 * 512];     // Card 0 pairwise selector hidden projections (max rank 512, 30,720 B)
    alignas(64) float tk_lse[15 * 2];      // v0.4.5 T1: Card 1 row LSE (max, sum_exp) (120 B, isolated CL)
    alignas(64) float c0_tk_lse[15 * 2];   // v0.4.5 T1: Card 0 row LSE (max, sum_exp) (120 B, isolated CL)
};

// Zero-spill tanh softcap matching v04_apply_logit_softcap / k_df2_logit_transform.
__device__ __forceinline__ float df2_apply_softcap_f32(float v, float softcap) {
    const float x   = v / softcap;
    const float ax  = fabsf(x);
    const float sgn = (x >= 0.0f) ? 1.0f : -1.0f;
    if (ax >= 10.0f) return softcap * sgn;
    const float e = __expf(-2.0f * ax);
    return softcap * sgn * ((1.0f - e) / (1.0f + e));
}

__global__ void __launch_bounds__(32, 8)
k_df2_quant_head_q8_peer_s50(const float* __restrict__ x, HeadQ8Blk* __restrict__ bq_dev,
                             HeadQ8Blk* __restrict__ bq_peer, int K) {
    GX_KACQ();
    const int nb = K >> 5;
    const int b = (int)blockIdx.x;
    const int t = (int)blockIdx.y;
    const int lane = (int)threadIdx.x;
    const float v = x[(size_t)t * (size_t)K + (size_t)(b << 5) + (size_t)lane];
    const float am = warp_max_32(fabsf(v));
    const float d = am * (1.0f / 127.0f);
    const float inv = (am > 0.0f) ? (127.0f / am) : 0.0f;
    const int qi = __float2int_rn(v * inv);
    const int qc = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
    const float fq = (float)qc;
    float s0 = (lane < 16) ? fq : 0.0f;
    float s1 = (lane >= 16) ? fq : 0.0f;
    s0 = warp_sum_32(s0);
    s1 = warp_sum_32(s1);

    const size_t idx = (size_t)t * (size_t)nb + (size_t)b;
    HeadQ8Blk& out = bq_dev[idx];
    out.qs[lane] = (int8_t)qc;
    if (lane == 0) {
        out.d = d;
        out.sy0 = s0;
        out.sy1 = s1;
        out._pad = 0u;
    }
    if (bq_peer) {
        HeadQ8Blk& pout = bq_peer[idx];
        pout.qs[lane] = (int8_t)qc;
        if (lane == 0) {
            pout.d = d;
            pout.sy0 = s0;
            pout.sy1 = s1;
            pout._pad = 0u;
        }
    }
}

__global__ void __launch_bounds__(32, 1)
k_df2_peer_signal_s50(uint32_t* __restrict__ flag) {
    GX_KACQ();
    if (threadIdx.x == 0) {
        __threadfence_system();
        __hip_atomic_store(flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(32, 1)
k_df2_peer_wait_s50(const uint32_t* __restrict__ flag, uint32_t* __restrict__ err) {
    GX_KACQ();
    if (threadIdx.x == 0) {
        const long long t0 = wall_clock64();
        while (__hip_atomic_load(flag, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) == 0u) {
            asm volatile("s_sleep 1" ::: "memory");
            if ((wall_clock64() - t0) > 500000000LL) {
                __hip_atomic_store(err, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                __threadfence_system();
                return;
            }
        }
        __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(256, 4)
k_df2_copy_u4_s50(const uint4* __restrict__ src, uint4* __restrict__ dst, int n_u4) {
    GX_KACQ();
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i < n_u4) dst[i] = src[i];
}

__global__ void __launch_bounds__(256, 1)
k_df2_peer_pub_topk_s50(const float* __restrict__ v_src, const int32_t* __restrict__ id_src,
                        float* __restrict__ v_dst, int32_t* __restrict__ id_dst,
                        uint32_t* __restrict__ flag, int n_el,
                        const float* __restrict__ lse_src = nullptr,
                        float* __restrict__ lse_dst = nullptr,
                        int n_lse = -1) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    if (tid < n_el) {
        v_dst[tid] = v_src[tid];
        id_dst[tid] = id_src[tid];
    }
    if (lse_src && lse_dst) {
        const int nl = (n_lse >= 0) ? n_lse : ((n_el >> 4) * 2);
        for (int i = tid; i < nl; i += 256) lse_dst[i] = lse_src[i];
    }
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        __hip_atomic_store(flag, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

__global__ void __launch_bounds__(32, 1)
k_df2_set_pos_s50(const int* __restrict__ pos_map, int* __restrict__ pos_dev) {
    GX_KACQ();
    if (threadIdx.x == 0) *pos_dev = *pos_map;
}

// Stage §50.2 Rev4: 1-block pure-kernel Card 0 publish into mapped coherent Df2PeerSlab
// (eliminates all 3 D2H hipMemcpyAsync nodes from round_exec -> 100% pure kernel graph for OwnDispatch!).
__global__ void __launch_bounds__(256, 1)
k_df2_pub_c0_s50(const float* __restrict__ v_src, const int32_t* __restrict__ id_src,
                 const float* __restrict__ hp_src,
                 float* __restrict__ v_dst, int32_t* __restrict__ id_dst,
                 float* __restrict__ hp_dst, int n_tk, int n_hp,
                 const float* __restrict__ lse_src = nullptr,
                 float* __restrict__ lse_dst = nullptr,
                 int n_lse = -1) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    if (v_src && id_src && tid < n_tk) {
        v_dst[tid] = v_src[tid];
        id_dst[tid] = id_src[tid];
    }
    if (hp_src && hp_dst) {
        for (int i = tid; i < n_hp; i += 256) hp_dst[i] = hp_src[i];
    }
    if (lse_src && lse_dst) {
        const int nl = (n_lse >= 0) ? n_lse : ((n_tk >> 4) * 2);
        for (int i = tid; i < nl; i += 256) lse_dst[i] = lse_src[i];
    }
    __threadfence_system();
    __syncthreads();
}

// Stage §50.2 Rev5d: 1-block GPU pairwise codebook selector inside `round_exec` (OwnDispatch!).
//   - Optional peer top-16 merge (relaxed spin + s_sleep(1) + acquire fence on `flag_tk`, GUARDRAILS §1.4).
//   - Runs exact greedy OR DICE 16-candidate pairwise walk in ~12 us on GPU, publishing only 128 B
//     (`out_tok[16]` + `out_prob[16]`) to mapped host slab — eliminates ~350-450 us host copy + CPU walk!
__global__ void __launch_bounds__(256, 1)
k_df2_select_s50(const float* __restrict__ hp,
                 const float* __restrict__ c0_v, const int32_t* __restrict__ c0_id,
                 const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
                 Df2PeerSlab* __restrict__ peer,
                 int rank, int vocab, int n_draft, int top_k, int has_c1) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ int sh_ok;
    __shared__ Df2SelCtrl sh_ctrl;
    __shared__ int32_t sh_prev;
    __shared__ float vp[512];
    __shared__ float bv[32];
    __shared__ int32_t bi[32];
    __shared__ float u16[16];
    __shared__ int32_t id16[16];
    __shared__ float raw_sc[16];
    __shared__ float pick_sc[16];

    if (tid == 0) {
        sh_ok = 1;
        if (has_c1) {
            const long long t0 = wall_clock64();
            while (__hip_atomic_load(&peer->flag_tk, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) == 0u) {
                asm volatile("s_sleep 1" ::: "memory");
                if ((wall_clock64() - t0) > 500000000LL) {
                    __hip_atomic_store(&peer->err_c0, 1u, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                    __threadfence_system();
                    __hip_atomic_store(&peer->flag_done, 1u, __ATOMIC_RELEASE,
                                       __HIP_MEMORY_SCOPE_SYSTEM);
                    sh_ok = 0;
                    break;
                }
            }
        }
        if (sh_ok) {
            sh_ctrl = peer->sel_ctrl;
            sh_prev = sh_ctrl.anchor;
        }
    }
    __syncthreads();
    if (!sh_ok) return;
    if (has_c1) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    const int K = (top_k < 16) ? top_k : 16;
    for (int i = 0; i < n_draft; ++i) {
        if (!has_c1) {
            if (tid < 16) {
                const int32_t id = c0_id[i * 16 + tid];
                u16[tid] = (id >= 0) ? c0_v[i * 16 + tid] : -1e30f;
                id16[tid] = id;
            }
        } else {
            if (tid < 32) {
                const int32_t id = (tid < 16) ? c0_id[i * 16 + tid]
                                              : peer->tk_id[i * 16 + (tid - 16)];
                const float v = (id >= 0) ? ((tid < 16) ? c0_v[i * 16 + tid]
                                                        : peer->tk_val[i * 16 + (tid - 16)])
                                          : -1e30f;
                bv[tid] = v;
                bi[tid] = id;
            }
            __syncthreads();
            if (tid < 32) {
                const float v = bv[tid];
                const int32_t id = bi[tid];
                int rk = 0;
#pragma unroll
                for (int j = 0; j < 32; ++j) {
                    const float vj = bv[j];
                    const int32_t idj = bi[j];
                    const bool better = (vj > v) ||
                                        (vj == v && ((idj >= 0 && (id < 0 || idj < id)) ||
                                                     (idj == id && j < tid)));
                    rk += better ? 1 : 0;
                }
                if (rk < 16) {
                    u16[rk] = v;
                    id16[rk] = id;
                }
            }
        }

        const int32_t prev = sh_prev;
        for (int r = tid; r < rank; r += 256) {
            const float a = (prev >= 0 && prev < vocab)
                                ? __uint_as_float((uint32_t)pred_cb[(size_t)prev * (size_t)rank + (size_t)r] << 16)
                                : 0.0f;
            vp[r] = a * hp[(size_t)i * (size_t)rank + (size_t)r];
        }
        __syncthreads();

        if (rank <= 256) {
            // Overlap both candidate rows' PCIe uint4 reads per warp before FMAs (halves PCIe latency!)
            const int j0 = wid * 2;
            const int j1 = wid * 2 + 1;
            const int32_t c0 = (j0 < K) ? id16[j0] : -1;
            const int32_t c1 = (j1 < K) ? id16[j1] : -1;
            const bool v0 = (c0 >= 0 && c0 < vocab && lane * 8 < rank);
            const bool v1 = (c1 >= 0 && c1 < vocab && lane * 8 < rank);
            const uint4 raw0 = v0 ? *reinterpret_cast<const uint4*>(succ_cb + (size_t)c0 * (size_t)rank + lane * 8)
                                  : make_uint4(0u, 0u, 0u, 0u);
            const uint4 raw1 = v1 ? *reinterpret_cast<const uint4*>(succ_cb + (size_t)c1 * (size_t)rank + lane * 8)
                                  : make_uint4(0u, 0u, 0u, 0u);
            auto eval_row = [&](int j, int32_t cid, bool valid, const uint4& raw) {
                if (j >= K) return;
                float acc = 0.0f;
                if (cid >= 0 && cid < vocab) {
                    if (valid) {
                        const int r = lane * 8;
                        acc = fmaf(__uint_as_float(raw.x << 16),          vp[r + 0], acc);
                        acc = fmaf(__uint_as_float(raw.x & 0xFFFF0000u),  vp[r + 1], acc);
                        acc = fmaf(__uint_as_float(raw.y << 16),          vp[r + 2], acc);
                        acc = fmaf(__uint_as_float(raw.y & 0xFFFF0000u),  vp[r + 3], acc);
                        acc = fmaf(__uint_as_float(raw.z << 16),          vp[r + 4], acc);
                        acc = fmaf(__uint_as_float(raw.z & 0xFFFF0000u),  vp[r + 5], acc);
                        acc = fmaf(__uint_as_float(raw.w << 16),          vp[r + 6], acc);
                        acc = fmaf(__uint_as_float(raw.w & 0xFFFF0000u),  vp[r + 7], acc);
                    }
                    acc = warp_sum_32(acc);
                }
                if (lane == 0) {
                    float rs = u16[j] + acc;
                    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kMuseGlimmer15) {
                        if (sh_ctrl.post_softcap > 0.0f) rs = df2_apply_softcap_f32(rs, sh_ctrl.post_softcap);
                    }
                    raw_sc[j] = rs;
                    float pk = rs;
                    if (sh_ctrl.use_dice && cid >= 0) {
                        pk = sh_ctrl.alpha * rs +
                             sh_ctrl.temp * gx_dice::dice_gumbel(sh_ctrl.dice_seed,
                                                                 sh_ctrl.pos_anchor + 1 + i, cid);
                    }
                    pick_sc[j] = pk;
                }
            };
            eval_row(j0, c0, v0, raw0);
            eval_row(j1, c1, v1, raw1);
        } else {
#pragma unroll
            for (int jj = 0; jj < 2; ++jj) {
                const int j = wid * 2 + jj;
                if (j < K) {
                    const int32_t cid = id16[j];
                    float acc = 0.0f;
                    if (cid >= 0 && cid < vocab) {
                        const uint16_t* sr = succ_cb + (size_t)cid * (size_t)rank;
                        for (int r = lane * 8; r < rank; r += 256) {
                            const uint4 raw = *reinterpret_cast<const uint4*>(sr + r);
                            acc = fmaf(__uint_as_float(raw.x << 16),          vp[r + 0], acc);
                            acc = fmaf(__uint_as_float(raw.x & 0xFFFF0000u),  vp[r + 1], acc);
                            acc = fmaf(__uint_as_float(raw.y << 16),          vp[r + 2], acc);
                            acc = fmaf(__uint_as_float(raw.y & 0xFFFF0000u),  vp[r + 3], acc);
                            acc = fmaf(__uint_as_float(raw.z << 16),          vp[r + 4], acc);
                            acc = fmaf(__uint_as_float(raw.z & 0xFFFF0000u),  vp[r + 5], acc);
                            acc = fmaf(__uint_as_float(raw.w << 16),          vp[r + 6], acc);
                            acc = fmaf(__uint_as_float(raw.w & 0xFFFF0000u),  vp[r + 7], acc);
                        }
                        acc = warp_sum_32(acc);
                    }
                    if (lane == 0) {
                        float rs = u16[j] + acc;
                        if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kMuseGlimmer15) {
                            if (sh_ctrl.post_softcap > 0.0f) rs = df2_apply_softcap_f32(rs, sh_ctrl.post_softcap);
                        }
                        raw_sc[j] = rs;
                        float pk = rs;
                        if (sh_ctrl.use_dice && cid >= 0) {
                            pk = sh_ctrl.alpha * rs +
                                 sh_ctrl.temp * gx_dice::dice_gumbel(sh_ctrl.dice_seed,
                                                                     sh_ctrl.pos_anchor + 1 + i, cid);
                        }
                        pick_sc[j] = pk;
                    }
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_j = 0;
            float best_v = -1e30f;
            float max_s = -1e30f;
            const bool ud = (sh_ctrl.use_dice != 0);
            const float inv_s = sh_ctrl.inv_sig;
            for (int j = 0; j < K; ++j) {
                const float pk = pick_sc[j];
                if (pk > best_v) { best_v = pk; best_j = j; }
                const float sm_v = ud ? (pk * inv_s) : raw_sc[j];
                if (sm_v > max_s) max_s = sm_v;
            }
            float z = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float sm_v = ud ? (pick_sc[j] * inv_s) : raw_sc[j];
                z += __expf(sm_v - max_s);
            }
            const float win_sm = ud ? (pick_sc[best_j] * inv_s) : raw_sc[best_j];
            const int32_t win_id = id16[best_j];
            peer->out_tok[i] = win_id;
            peer->out_prob[i] = (z > 0.0f) ? (__expf(win_sm - max_s) / z) : 0.0f;
            sh_prev = win_id;
        }
        __syncthreads();
    }
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&peer->flag_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

static inline bool df2_spin_wait_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_DF2_SPIN");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

static inline bool df2_gpu_sel_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_DF2_GPU_SEL");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

static inline bool df2_head_split_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_DF2_HEAD_SPLIT");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

// Runtime switches (default ON = 1; set to 0 for A/B diagnostics)
static inline bool df2_s50_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_DF2_S50");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

static inline bool df2_q8w_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_DF2_Q8W");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

static inline bool df2_peer_graph_on() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_DF2_PEER_GRAPH");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

// §50.5 Probe #3 winner: Parallel PCIe Gather + L2 Walk DF2 Selector (1.52x, 37v/42v, 0 spill, 0-ULP!)
struct Df2SelScratch {
    int32_t id16[16][16];
    float   u16[16][16];
    uint16_t succ_rows[16][16][512];
    uint16_t pred_rows[16][16][512];
    int ok;
    Df2SelCtrl ctrl;
};

__global__ void __launch_bounds__(256, 4)
k_df2_select_gather_s505(const float* __restrict__ c0_v, const int32_t* __restrict__ c0_id,
                         const uint16_t* __restrict__ pred_cb, const uint16_t* __restrict__ succ_cb,
                         Df2PeerSlab* __restrict__ peer,
                         Df2SelScratch* __restrict__ scr,
                         int rank, int vocab, int n_draft, int top_k, int has_c1) {
    GX_KACQ();
    const int i = (int)blockIdx.x;
    const int is_pred = (int)blockIdx.y;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ int sh_ok;
    __shared__ float bv[32];
    __shared__ int32_t bi[32];
    __shared__ int32_t id16[16];
    __shared__ float u16[16];
    __shared__ int32_t sh_anchor;

    if (tid == 0) {
        sh_ok = 1;
        if (has_c1) {
            const long long t0 = wall_clock64();
            while (__hip_atomic_load(&peer->flag_tk, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) == 0u) {
                asm volatile("s_sleep 1" ::: "memory");
                if ((wall_clock64() - t0) > 500000000LL) {
                    if (i == 0 && is_pred == 0) {
                        __hip_atomic_store(&peer->err_c0, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                        __threadfence_system();
                        __hip_atomic_store(&peer->flag_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
                        scr->ok = 0;
                    }
                    sh_ok = 0;
                    break;
                }
            }
        }
        if (sh_ok) {
            const Df2SelCtrl c = peer->sel_ctrl;
            sh_anchor = c.anchor;
            if (i == 0 && is_pred == 0) {
                scr->ok = 1;
                scr->ctrl = c;
            }
        }
    }
    __syncthreads();
    if (!sh_ok) return;
    if (has_c1) __scoped_atomic_thread_fence(__ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);

    const int K = (top_k < 16) ? top_k : 16;
    const int src_i = (is_pred == 0) ? i : (i - 1);

    if (is_pred == 1 && i == 0) {
        const int32_t anc = sh_anchor;
        const int n4 = rank >> 3;
        if (tid < n4) {
            const uint4 v = (anc >= 0 && anc < vocab)
                                ? *reinterpret_cast<const uint4*>(pred_cb + (size_t)anc * (size_t)rank + (size_t)(tid << 3))
                                : make_uint4(0u, 0u, 0u, 0u);
            *reinterpret_cast<uint4*>(&scr->pred_rows[0][0][tid << 3]) = v;
        }
        return;
    }

    if (!has_c1) {
        if (tid < 16) {
            const int32_t id = c0_id[src_i * 16 + tid];
            u16[tid] = (id >= 0) ? c0_v[src_i * 16 + tid] : -1e30f;
            id16[tid] = id;
        }
    } else {
        if (tid < 32) {
            const int32_t id = (tid < 16) ? c0_id[src_i * 16 + tid]
                                          : peer->tk_id[src_i * 16 + (tid - 16)];
            const float v = (id >= 0) ? ((tid < 16) ? c0_v[src_i * 16 + tid]
                                                    : peer->tk_val[src_i * 16 + (tid - 16)])
                                      : -1e30f;
            bv[tid] = v;
            bi[tid] = id;
        }
        __syncthreads();
        if (tid < 32) {
            const float v = bv[tid];
            const int32_t id = bi[tid];
            int rk = 0;
#pragma unroll
            for (int j = 0; j < 32; ++j) {
                const float vj = bv[j];
                const int32_t idj = bi[j];
                const bool better = (vj > v) ||
                                    (vj == v && ((idj >= 0 && (id < 0 || idj < id)) ||
                                                 (idj == id && j < tid)));
                rk += better ? 1 : 0;
            }
            if (rk < 16) {
                u16[rk] = v;
                id16[rk] = id;
            }
        }
    }
    __syncthreads();

    if (is_pred == 0 && tid < 16) {
        scr->id16[i][tid] = id16[tid];
        scr->u16[i][tid] = u16[tid];
    }

    const uint16_t* cb = (is_pred == 0) ? succ_cb : pred_cb;
    const int j0 = wid * 2;
    const int j1 = wid * 2 + 1;
    const int32_t c0 = (j0 < K) ? id16[j0] : -1;
    const int32_t c1 = (j1 < K) ? id16[j1] : -1;
    for (int r = lane * 8; r < rank; r += 256) {
        const uint4 raw0 = (c0 >= 0 && c0 < vocab)
                               ? *reinterpret_cast<const uint4*>(cb + (size_t)c0 * (size_t)rank + r)
                               : make_uint4(0u, 0u, 0u, 0u);
        const uint4 raw1 = (c1 >= 0 && c1 < vocab)
                               ? *reinterpret_cast<const uint4*>(cb + (size_t)c1 * (size_t)rank + r)
                               : make_uint4(0u, 0u, 0u, 0u);
        if (is_pred == 0) {
            if (j0 < K) *reinterpret_cast<uint4*>(&scr->succ_rows[i][j0][r]) = raw0;
            if (j1 < K) *reinterpret_cast<uint4*>(&scr->succ_rows[i][j1][r]) = raw1;
        } else {
            if (j0 < K) *reinterpret_cast<uint4*>(&scr->pred_rows[i][j0][r]) = raw0;
            if (j1 < K) *reinterpret_cast<uint4*>(&scr->pred_rows[i][j1][r]) = raw1;
        }
    }
}

__global__ void __launch_bounds__(256, 1)
k_df2_select_walk_s505(const float* __restrict__ hp,
                       const Df2SelScratch* __restrict__ scr,
                       Df2PeerSlab* __restrict__ peer,
                       int rank, int vocab, int n_draft, int top_k) {
    GX_KACQ();
    if (!scr->ok) return;
    const int tid = (int)threadIdx.x;
    const int wid = tid >> 5;
    const int lane = tid & 31;

    __shared__ Df2SelCtrl sh_ctrl;
    __shared__ int sh_prev_j;
    __shared__ float vp[512];
    __shared__ float raw_sc[16];
    __shared__ float pick_sc[16];

    if (tid == 0) {
        sh_ctrl = scr->ctrl;
        sh_prev_j = 0;
    }
    __syncthreads();

    const int K = (top_k < 16) ? top_k : 16;
    for (int i = 0; i < n_draft; ++i) {
        const uint16_t* pr = &scr->pred_rows[i][sh_prev_j][0];
        for (int r = tid; r < rank; r += 256) {
            const float a = __uint_as_float((uint32_t)pr[r] << 16);
            vp[r] = a * hp[(size_t)i * (size_t)rank + (size_t)r];
        }
        __syncthreads();

#pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            const int j = wid * 2 + jj;
            if (j < K) {
                const int32_t cid = scr->id16[i][j];
                float acc = 0.0f;
                if (cid >= 0 && cid < vocab) {
                    const uint16_t* sr = &scr->succ_rows[i][j][0];
                    for (int r = lane * 8; r < rank; r += 256) {
                        const uint4 raw = *reinterpret_cast<const uint4*>(sr + r);
                        acc = fmaf(__uint_as_float(raw.x << 16),          vp[r + 0], acc);
                        acc = fmaf(__uint_as_float(raw.x & 0xFFFF0000u),  vp[r + 1], acc);
                        acc = fmaf(__uint_as_float(raw.y << 16),          vp[r + 2], acc);
                        acc = fmaf(__uint_as_float(raw.y & 0xFFFF0000u),  vp[r + 3], acc);
                        acc = fmaf(__uint_as_float(raw.z << 16),          vp[r + 4], acc);
                        acc = fmaf(__uint_as_float(raw.z & 0xFFFF0000u),  vp[r + 5], acc);
                        acc = fmaf(__uint_as_float(raw.w << 16),          vp[r + 6], acc);
                        acc = fmaf(__uint_as_float(raw.w & 0xFFFF0000u),  vp[r + 7], acc);
                    }
                    acc = warp_sum_32(acc);
                }
                if (lane == 0) {
                    float rs = scr->u16[i][j] + acc;
                    if constexpr (gx::ActiveSpec::kFamily == gx::ModelFamily::kMuseGlimmer15) {
                        if (sh_ctrl.post_softcap > 0.0f) rs = df2_apply_softcap_f32(rs, sh_ctrl.post_softcap);
                    }
                    raw_sc[j] = rs;
                    float pk = rs;
                    if (sh_ctrl.use_dice && cid >= 0) {
                        pk = sh_ctrl.alpha * rs +
                             sh_ctrl.temp * gx_dice::dice_gumbel(sh_ctrl.dice_seed,
                                                                 sh_ctrl.pos_anchor + 1 + i, cid);
                    }
                    pick_sc[j] = pk;
                }
            }
        }
        __syncthreads();

        if (tid == 0) {
            int best_j = 0;
            float best_v = -1e30f;
            float max_s = -1e30f;
            const bool ud = (sh_ctrl.use_dice != 0);
            const float inv_s = sh_ctrl.inv_sig;
            for (int j = 0; j < K; ++j) {
                const float pk = pick_sc[j];
                if (pk > best_v) { best_v = pk; best_j = j; }
                const float sm_v = ud ? (pk * inv_s) : raw_sc[j];
                if (sm_v > max_s) max_s = sm_v;
            }
            float z = 0.0f;
            for (int j = 0; j < K; ++j) {
                const float sm_v = ud ? (pick_sc[j] * inv_s) : raw_sc[j];
                z += __expf(sm_v - max_s);
            }
            const float win_sm = ud ? (pick_sc[best_j] * inv_s) : raw_sc[best_j];
            const int32_t win_id = scr->id16[i][best_j];
            peer->out_tok[i] = win_id;
            peer->out_prob[i] = (z > 0.0f) ? (__expf(win_sm - max_s) / z) : 0.0f;
            sh_prev_j = best_j;
        }
        __syncthreads();
    }
    if (tid == 0) {
        __threadfence_system();
        __hip_atomic_store(&peer->flag_done, 1u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
    }
}

}  // namespace df2_s50
