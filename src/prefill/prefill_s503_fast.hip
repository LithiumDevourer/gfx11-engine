// src/prefill/prefill_s503_fast.hip — Stage 8 §50.3 Hardware-Floor 35B Prefill Kernel Suite
//
// Strictly Neon-authored, Spec::*-parameterized, 0 spills, 0 AMDGPUPromoteAlloca (GUARDRAILS §1.13),
// 0 grid barriers (§1.3), pure ROCm 10.2 gfx1100 ISA.
//
// Kernel families:
//   1. HC Overhaul:
//      - `k_s503_hc_rms_inj_f16<H, HC, FUSE_WRITE>`: single-pass float4 read of R (optionally fusing
//        prior `hc_write` R += 2*bo*sigm(prev_inj*0.25)), exact 256-lane tree RMSNorm, packed uint2
//        __half2 write to `xh` (eliminates 134 MB `xn` write when xn==nullptr), 128 B LDS -> 4 WG/CU.
//      - `k_s503_hc_up_mix_f16<H, HC, K_RL>`: fused `hc_up` WMMA + `hc_mixed32` + `mixed_xh` cast
//        (eliminates 134 MB `g32`/`C.hcu` write & read + 134 MB `C.xn` read + `k_w6d_hc_mixed32_f16`!).
//   2. QSA Overhaul (`GQA-8`, 2 queries = 16 WMMA rows):
//      - `k_s503_qsa_pair_wmma<KGR, KHD, KQW, KOW, KIDXW, KMAXPOS, ArgsT>`: BKV=128 (8x fewer online
//        softmax rescales & barriers), register-direct K (`v_perm_b32` 0x6400 INT8 & E2M1 NVFP4 ->
//        16 WMMAs/warp with 0 K LDS & 0 smS_red), transposed 0-bank-conflict `ds_load_b128` smV,
//        28.1 KB LDS -> 2 WGs/CU.
//   3. GDN Overhaul:
//      - `k_s503_gdn_conv32_2d<KQKV, TBLK>` + `k_s503_gdn_conv32_st<KQKV>`: 2D time+channel parallel
//        float4 conv1d (0-ULP fmaf order per GUARDRAILS §3.10, 1,024+ blocks vs 64, 0 st race).
//      - `k_s503_gdn_fql_prep`: block-16 parallel T=(I+A)^-1 + WMMA T@K_sc and T@V_sc eliminating
//        `wr[32]/ur[32]` 32.7 KB AMDGPUPromoteAlloca LDS spill + coalesced uint4 KdT stores.
//   4. MoE h11p Upgrade:
//      - `k_s503_moe_plan_tiles` + `k_s503_moe_gu_h11p_flat` + `k_s503_moe_down_h11p_flat`: flat
//        `(expert, tile128)` work-item grid (eliminates Zipf hot-expert straggler tail, largest
//        experts scheduled first) + software-pipelined `xh`/`hb` prefetch + LDS-only barrier (§1.7).
//   5. Host-Fill 4x Slim Embed Broadcast:
//      - `k_s503_embed_bcast4<H, HC>`: expands `[n, H]` FP32 embedding -> `[n, HC, H]` on GPU in <1 ms
//        so `hs_win` / `hs_win2` / `R.hs` shrink 4x (cutting pinned hipHostMalloc & H2D traffic 4x!).
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>

#include "common/model_spec.hpp"
#include "kernels/kv_nvfp4.hip"
#include "prefill/prefill_gdn_flashqla.hip"
#include "prefill/prefill_moe_h11p.hip"
#include "vision/vis_types.hpp"

namespace gx_s503 {

__device__ __forceinline__ int s503_mrope_pos(
    int logical_pos, int i_pair,
    const gx::vis::MropePos3D* pos3d, int pos3d_base, int n_pos3d,
    int32_t prev_delta, gx::vis::MropeOpenGrp prev_open) {
    if (pos3d && logical_pos >= pos3d_base && logical_pos < pos3d_base + n_pos3d) {
        const gx::vis::MropePos3D p = pos3d[logical_pos - pos3d_base];
        const int ax = gx::vis::mrope_axis_for_pair(i_pair);
        return (ax == 0) ? p.t : ((ax == 1) ? p.h : p.w);
    }
    if (prev_open.blk >= 0 && (logical_pos >> 2) == prev_open.blk && (logical_pos & 3) == 0) {
        const int ax = gx::vis::mrope_axis_for_pair(i_pair);
        return (ax == 0) ? prev_open.pos_t : ((ax == 1) ? prev_open.pos_h : prev_open.pos_w);
    }
    return logical_pos + prev_delta;
}

using v16f16 = _Float16 __attribute__((ext_vector_type(16)));
using v8f32  = float    __attribute__((ext_vector_type(8)));
using v2f16  = _Float16 __attribute__((ext_vector_type(2)));

// Bitmask for §50.3 A/B ablation (default 63 = all 6 bits ON for 35B builds; QFN untouched via Spec):
//   bit 0 (1):  HC overhaul (`hc_rms_inj` + `hc_write_rms_inj` + `hc_up_mix`)
//   bit 1 (2):  QSA overhaul (`k_s503_qsa_pair_wmma` BKV=128 + wider sub_cap)
//   bit 2 (4):  GDN conv32 2D parallel (`k_s503_gdn_conv32_2d`)
//   bit 3 (8):  GDN FlashQLA WMMA prep (`k_s503_gdn_fql_prep`)
//   bit 4 (16): MoE flat-tile pipelined h11p (`k_s503_moe_*_h11p_flat`)
//   bit 5 (32): 35B static hipBLASLt dense GEMM priority
static inline int s503_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_PF_S503_MASK");
        return e ? std::atoi(e) : 31;
    }();
    return v;
}

// QSA kernel selector: 0 = auto (quad for FP16/dense, pair BKV=128 for INT8 & NVFP4 sparse),
// 1 = force pair BKV=128, 2 = force 4-query quad BKV=64.
static inline int s503_qsa_mode() {
    static const int v = []() {
        const char* e = std::getenv("GX_PF_S503_QSA_MODE");
        return e ? std::atoi(e) : 0;
    }();
    return v;
}

__device__ __forceinline__ float s503_bf2f(uint16_t b) {
    const uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}

__device__ __forceinline__ uint16_t s503_f2bf16(float f) {
    uint32_t u = __float_as_uint(f);
    const uint32_t rnd = 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)((u + rnd) >> 16);
}

__device__ __forceinline__ float s503_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float s503_silu(float x) { return x * (1.0f / (1.0f + __expf(-x))); }

__device__ __forceinline__ v2f16 s503_u32_to_h2(uint32_t u) {
    v2f16 h;
    __builtin_memcpy(&h, &u, 4);
    return h;
}
__device__ __forceinline__ uint32_t s503_h2_to_u32(v2f16 h) {
    uint32_t u;
    __builtin_memcpy(&u, &h, 4);
    return u;
}

__device__ __forceinline__ v16f16 s503_ld_frag(const _Float16* p) {
    const uint4 lo = *reinterpret_cast<const uint4*>(p);
    const uint4 hi = *reinterpret_cast<const uint4*>(p + 8);
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(v16f16, w);
}

__device__ __forceinline__ v16f16 s503_u4x2_frag(uint4 lo, uint4 hi) {
    const uint32_t w[8] = {lo.x, lo.y, lo.z, lo.w, hi.x, hi.y, hi.z, hi.w};
    return __builtin_bit_cast(v16f16, w);
}

__device__ __forceinline__ void s503_lds_barrier() {
    asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// ============================================================================
// 0. Embed 4x Stream Broadcast (`[n, H]` -> `[n, HC, H]` on GPU)
// ============================================================================
template <int H, int HC>
__global__ void __launch_bounds__(256, 4)
k_s503_embed_bcast4(const float* __restrict__ src, float* __restrict__ dst, int n) {
    static_assert((H & 3) == 0, "H must be multiple of 4");
    constexpr int H4 = H >> 2;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;
    if (i4 >= H4 || t >= n) return;
    const float4 v = reinterpret_cast<const float4*>(src + (int64_t)t * H)[i4];
    float4* d = reinterpret_cast<float4*>(dst + (int64_t)t * (HC * H));
#pragma unroll
    for (int c = 0; c < HC; ++c) d[c * H4 + i4] = v;
}

// ============================================================================
// 0B. 0-ULP Vectorized Q8_0 SoA Dequant (`uint4` 16B -> 2x `uint4` 16 half),
//     Vectorized F32->BF16 (`float4` -> `uint2`), and Fused Vectorized MoE Combine + BF16!
//     All template-gated so QFN emits 0 symbols.
// ============================================================================
template <int TAG = 0>
__global__ void __launch_bounds__(256, 4)
k_s503_deq_q8s_f16_v16(const uint8_t* __restrict__ src, const __half* __restrict__ sc,
                       __half* __restrict__ W, int64_t n16) {
    const uint4* s4 = reinterpret_cast<const uint4*>(src);
    uint4* d4 = reinterpret_cast<uint4*>(W);
    for (int64_t i = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x; i < n16;
         i += (int64_t)gridDim.x * 256) {
        const float sv = __half2float(sc[i >> 1]);
        const uint4 q = s4[i];
        auto pack4 = [&](uint32_t u) -> uint2 {
            const float f0 = sv * (float)(int8_t)(u & 0xFFu);
            const float f1 = sv * (float)(int8_t)((u >> 8) & 0xFFu);
            const float f2 = sv * (float)(int8_t)((u >> 16) & 0xFFu);
            const float f3 = sv * (float)(int8_t)((u >> 24) & 0xFFu);
            const __half2 h0 = __float22half2_rn(make_float2(f0, f1));
            const __half2 h1 = __float22half2_rn(make_float2(f2, f3));
            uint2 r;
            __builtin_memcpy(&r.x, &h0, 4);
            __builtin_memcpy(&r.y, &h1, 4);
            return r;
        };
        const uint2 p0 = pack4(q.x), p1 = pack4(q.y), p2 = pack4(q.z), p3 = pack4(q.w);
        d4[i * 2 + 0] = make_uint4(p0.x, p0.y, p1.x, p1.y);
        d4[i * 2 + 1] = make_uint4(p2.x, p2.y, p3.x, p3.y);
    }
}

template <int TAG = 0>
__global__ void __launch_bounds__(256, 4)
k_s503_f32_to_bf16_v4(const float* __restrict__ src, uint16_t* __restrict__ dst, int64_t n4) {
    const float4* s4 = reinterpret_cast<const float4*>(src);
    uint2* d2 = reinterpret_cast<uint2*>(dst);
    for (int64_t i = (int64_t)blockIdx.x * 256 + (int64_t)threadIdx.x; i < n4;
         i += (int64_t)gridDim.x * 256) {
        const float4 v = s4[i];
        const uint32_t b0 = (uint32_t)s503_f2bf16(v.x) | ((uint32_t)s503_f2bf16(v.y) << 16);
        const uint32_t b1 = (uint32_t)s503_f2bf16(v.z) | ((uint32_t)s503_f2bf16(v.w) << 16);
        d2[i] = make_uint2(b0, b1);
    }
}

template <int KE>
__global__ void __launch_bounds__(256, 4)
k_s503_moe_combine_bf16_v4(int32_t* __restrict__ routed_i32,
                           const float* __restrict__ sh32,
                           const float* __restrict__ shg,
                           float* __restrict__ bo,
                           uint16_t* __restrict__ bo_bf16,
                           int nt, float inv_scale, float sh_scale,
                           int writeback, uint32_t* __restrict__ dbgmax) {
    static_assert((KE & 3) == 0, "KE must be multiple of 4");
    constexpr int KE4 = KE >> 2;
    const int i4 = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int t  = (int)blockIdx.y;
    if (i4 >= KE4 || t >= nt) return;
    const int64_t idx4 = (int64_t)t * KE4 + i4;
    const int4 r4 = reinterpret_cast<const int4*>(routed_i32)[idx4];
    const float4 s4 = reinterpret_cast<const float4*>(sh32)[idx4];
    const float g = sh_scale * shg[t];
    const float rf0 = (float)r4.x * inv_scale;
    const float rf1 = (float)r4.y * inv_scale;
    const float rf2 = (float)r4.z * inv_scale;
    const float rf3 = (float)r4.w * inv_scale;
    if (dbgmax) {
        float am = fmaxf(fmaxf(fabsf(rf0), fabsf(rf1)), fmaxf(fabsf(rf2), fabsf(rf3)));
        for (int st = 16; st > 0; st >>= 1) am = fmaxf(am, __shfl_xor(am, st, 32));
        if ((threadIdx.x & 31) == 0) atomicMax(&dbgmax[1], __float_as_uint(am));
    }
    if (writeback) {
        reinterpret_cast<int4*>(routed_i32)[idx4] =
            make_int4(__float_as_int(rf0), __float_as_int(rf1),
                      __float_as_int(rf2), __float_as_int(rf3));
    }
    const float4 o4 = make_float4(rf0 + g * s4.x, rf1 + g * s4.y, rf2 + g * s4.z, rf3 + g * s4.w);
    reinterpret_cast<float4*>(bo)[idx4] = o4;
    if (bo_bf16) {
        const uint32_t b0 = (uint32_t)s503_f2bf16(o4.x) | ((uint32_t)s503_f2bf16(o4.y) << 16);
        const uint32_t b1 = (uint32_t)s503_f2bf16(o4.z) | ((uint32_t)s503_f2bf16(o4.w) << 16);
        reinterpret_cast<uint2*>(bo_bf16)[idx4] = make_uint2(b0, b1);
    }
}

// ============================================================================
// 0C. 0-ULP 1-Warp-Per-Token Register Top-8 Router (`k_s503_top8_w32`, 0 LDS, 0 barriers!)
//     Exact tie-break (`smaller id`), exact sequential FP32 softmax sum, 8x active warp efficiency.
// ============================================================================
template <int KEXP, int KTK>
__global__ void __launch_bounds__(256, 4)
k_s503_top8_w32(const float* __restrict__ rl, int nt,
                int* __restrict__ ids, float* __restrict__ rw) {
    static_assert(KEXP == 256 && KTK == 8, "k_s503_top8_w32 specialized for 256 experts, top-8");
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int t    = (int)blockIdx.x * 8 + wid;
    if (t >= nt) return;

    const float* row = rl + (int64_t)t * KEXP;
    float v0 = row[lane +   0], v1 = row[lane +  32];
    float v2 = row[lane +  64], v3 = row[lane +  96];
    float v4 = row[lane + 128], v5 = row[lane + 160];
    float v6 = row[lane + 192], v7 = row[lane + 224];

    int   my_bi = 0;
    float my_bv = 0.0f;

#pragma unroll
    for (int k = 0; k < KTK; ++k) {
        float bv = v0; int bi = lane;
        if (v1 > bv) { bv = v1; bi = lane +  32; }
        if (v2 > bv) { bv = v2; bi = lane +  64; }
        if (v3 > bv) { bv = v3; bi = lane +  96; }
        if (v4 > bv) { bv = v4; bi = lane + 128; }
        if (v5 > bv) { bv = v5; bi = lane + 160; }
        if (v6 > bv) { bv = v6; bi = lane + 192; }
        if (v7 > bv) { bv = v7; bi = lane + 224; }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down(bv, off, 32);
            const int   oi = __shfl_down(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        bv = __shfl(bv, 0, 32);
        bi = __shfl(bi, 0, 32);
        if (lane == k) { my_bi = bi; my_bv = bv; }
        if (lane == (bi & 31)) {
            const int slot = bi >> 5;
            if      (slot == 0) v0 = -3.402823466e+38f;
            else if (slot == 1) v1 = -3.402823466e+38f;
            else if (slot == 2) v2 = -3.402823466e+38f;
            else if (slot == 3) v3 = -3.402823466e+38f;
            else if (slot == 4) v4 = -3.402823466e+38f;
            else if (slot == 5) v5 = -3.402823466e+38f;
            else if (slot == 6) v6 = -3.402823466e+38f;
            else                v7 = -3.402823466e+38f;
        }
    }

    const float mx = __shfl(my_bv, 0, 32);
    const float w  = (lane < KTK) ? expf(my_bv - mx) : 0.0f;
    float s = 0.0f;
#pragma unroll
    for (int k = 0; k < KTK; ++k) s += __shfl(w, k, 32);
    const float den = (s > (1.0f / 16384.0f)) ? s : (1.0f / 16384.0f);
    if (lane < KTK) {
        ids[(int64_t)t * KTK + lane] = my_bi;
        rw[(int64_t)t * KTK + lane]  = w / den;
    }
}

// ============================================================================
// 0D. 0-ULP 4-Warp (128-thr) BM=64 x BN=64 x BK=64 Dense WMMA (`k_s503_wmma_64x64x64_w4`)
//     For M=256 (`hc_down` 256x4096x8192 & `router` 256x4096x2048): launches 4x64 = 256 blocks
//     with 18,432 B LDS (3 WGs/CU = 288 slots on 96 CUs -> 1 single wave, ZERO tail-wave waste!),
//     N-major block order (100% MALL L2 reuse of X across all 4 M-tiles!), and linear K=0,16,32...
//     (100% 0-ULP bit-exact to k_w7a_wmma_128x64x64, 0 extra VRAM, 0 KLD delta!).
// ============================================================================
template <int TAG = 0>
__global__ void __launch_bounds__(128, 3)
k_s503_wmma_64x64x64_w4(const __half* __restrict__ W,
                        const __half* __restrict__ X,
                        float* __restrict__ Y,
                        int M, int N, int K) {
    constexpr int BM = 64, BN = 64, BK = 64, LDK = 72;
    __shared__ __align__(16) _Float16 smW[BM][LDK];  // 9,216 B
    __shared__ __align__(16) _Float16 smX[BN][LDK];  // 9,216 B -> 18,432 B total (3 WGs/CU!)

    const int tid  = (int)threadIdx.x;               // 0..127
    const int lane = tid & 31;
    const int wid  = tid >> 5;                       // 0..3
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 1;                        // 0..1 -> +0, 32 weight rows (wm = 0..1)
    const int w_n  = wid >> 1;                       // 0..1 -> +0, 32 tokens (wn = 0..1)

    const int num_m = (M + BM - 1) / BM;
    const int bid   = (int)blockIdx.x;
    const int mt    = bid % num_m;                   // N-major: consecutive blocks share X tile in L2!
    const int nt    = bid / num_m;
    const int m0    = mt * BM;
    const int n0    = nt * BN;
    if (m0 >= M || n0 >= N) return;

    const int sr   = tid >> 3;                       // 0..15 (16 rows per pass, 4 passes = 64 rows)
    const int sq   = tid & 7;                        // 0..7 (8 halves = 16 B per thread)
    const int k_u4 = K >> 3;
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(X);

    auto ldW = [&](int k0, int r) -> uint4 {
        return W_u4[(int64_t)min(m0 + r, M - 1) * k_u4 + (k0 >> 3) + sq];
    };
    auto ldX = [&](int k0, int r) -> uint4 {
        return X_u4[(int64_t)min(n0 + r, N - 1) * k_u4 + (k0 >> 3) + sq];
    };

    uint4 rw0, rw1, rw2, rw3, rx0, rx1, rx2, rx3;
    auto load_stage = [&](int k0) {
        rw0 = ldW(k0, sr);      rw1 = ldW(k0, sr + 16);
        rw2 = ldW(k0, sr + 32); rw3 = ldW(k0, sr + 48);
        rx0 = ldX(k0, sr);      rx1 = ldX(k0, sr + 16);
        rx2 = ldX(k0, sr + 32); rx3 = ldX(k0, sr + 48);
    };
    auto store_stage = [&]() {
        *reinterpret_cast<uint4*>(&smW[sr][8 * sq])      = rw0;
        *reinterpret_cast<uint4*>(&smW[sr + 16][8 * sq]) = rw1;
        *reinterpret_cast<uint4*>(&smW[sr + 32][8 * sq]) = rw2;
        *reinterpret_cast<uint4*>(&smW[sr + 48][8 * sq]) = rw3;
        *reinterpret_cast<uint4*>(&smX[sr][8 * sq])      = rx0;
        *reinterpret_cast<uint4*>(&smX[sr + 16][8 * sq]) = rx1;
        *reinterpret_cast<uint4*>(&smX[sr + 32][8 * sq]) = rx2;
        *reinterpret_cast<uint4*>(&smX[sr + 48][8 * sq]) = rx3;
    };

    v8f32 acc[2][2];
#pragma unroll
    for (int wn = 0; wn < 2; ++wn)
#pragma unroll
        for (int wm = 0; wm < 2; ++wm)
            acc[wn][wm] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    load_stage(0);
    store_stage();
    __syncthreads();

    const int wr = w_m * 32 + l16;
    const int xr = w_n * 32 + l16;

    for (int k0 = 0; k0 < K; k0 += BK) {
        const bool more = (k0 + BK < K);
        if (more) load_stage(k0 + BK);

#pragma unroll 1
        for (int ks = 0; ks < BK; ks += 16) {
            const v16f16 b0 = s503_ld_frag(&smW[wr][ks]);
            const v16f16 b1 = s503_ld_frag(&smW[wr + 16][ks]);
#pragma unroll
            for (int wn = 0; wn < 2; ++wn) {
                const v16f16 a = s503_ld_frag(&smX[xr + wn * 16][ks]);
                acc[wn][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc[wn][0]);
                acc[wn][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc[wn][1]);
            }
        }

        if (more) {
            s503_lds_barrier();
            store_stage();
            __syncthreads();
        }
    }

#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
        for (int wm = 0; wm < 2; ++wm) {
            const int m = m0 + w_m * 32 + wm * 16 + l16;
            if (m < M) {
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const int t = n0 + w_n * 32 + wn * 16 + e * 2 + hi;
                    if (t < N) Y[(int64_t)t * M + m] = acc[wn][wm][e];
                }
            }
        }
    }
}

// ============================================================================
// 0E. §50.5 Pass 8 Verified Elementwise Micro-Wins (0 spills, 0-ULP / exact FP16-xh):
//     - `k_s503_sh_gate_f16_w32<KE>`: 8 tokens/block, smW[KE] in LDS, uint4 ffn_xh loads
//     - `k_s503_qrope_gate32<W, KNROT>`: fuses Q RMSNorm+RoPE + gate copy (kills k_pfc_qgate_copy32!)
//     - `k_s503_ple_conv_2d<KD, TBLK>` + `k_s503_ple_conv_st<KD>`: 2D float4 4-tap FIR (0-ULP!)
// ============================================================================
template <int KE>
__global__ void __launch_bounds__(256, 4)
k_s503_sh_gate_f16_w32(const __half* __restrict__ xh,
                       const uint16_t* __restrict__ sh_inp,
                       int nt, float* __restrict__ out) {
    static_assert((KE & 255) == 0, "KE must be multiple of 256");
    __shared__ float smW[KE];
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;

    for (int i = tid; i < KE; i += 256) smW[i] = s503_bf2f(sh_inp[i]);
    s503_lds_barrier();

    const int t = (int)blockIdx.x * 8 + wid;
    if (t >= nt) return;

    const uint4* x4 = reinterpret_cast<const uint4*>(xh + (int64_t)t * KE);
    float s = 0.0f;
#pragma unroll
    for (int step = 0; step < (KE >> 8); ++step) {
        const int idx4 = step * 32 + lane;
        const uint4 q  = x4[idx4];
        const int base = idx4 << 3;
        const v2f16 h0 = s503_u32_to_h2(q.x);
        const v2f16 h1 = s503_u32_to_h2(q.y);
        const v2f16 h2 = s503_u32_to_h2(q.z);
        const v2f16 h3 = s503_u32_to_h2(q.w);
        s = fmaf(smW[base + 0], (float)h0[0], s);
        s = fmaf(smW[base + 1], (float)h0[1], s);
        s = fmaf(smW[base + 2], (float)h1[0], s);
        s = fmaf(smW[base + 3], (float)h1[1], s);
        s = fmaf(smW[base + 4], (float)h2[0], s);
        s = fmaf(smW[base + 5], (float)h2[1], s);
        s = fmaf(smW[base + 6], (float)h3[0], s);
        s = fmaf(smW[base + 7], (float)h3[1], s);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) s += __shfl_xor(s, off, 32);
    if (lane == 0) out[t] = s503_sigm(s);
}

template <int W, int KNROT>
__global__ void __launch_bounds__(256, 4)
k_s503_qrope_gate32(const float* __restrict__ src, float* __restrict__ dst,
                    const float* __restrict__ gamma, int hstride, int tstride,
                    int pos0, float rms_eps, float rope_base,
                    const gx::vis::MropePos3D* __restrict__ pos3d = nullptr,
                    int pos3d_base = 0, int n_pos3d = 0, int32_t prev_delta = 0,
                    gx::vis::MropeOpenGrp prev_open = gx::vis::kInactiveOpenGrp) {
    static_assert(W == 256, "k_s503_qrope_gate32 specialized for W=256");
    const int t = (int)blockIdx.x;
    const int h = (int)blockIdx.y;
    const int i = (int)threadIdx.x;
    __shared__ float sm[256];
    __shared__ float sm_red[256];

    const float* s = src + (int64_t)t * tstride + (int64_t)h * hstride;
    float* o       = dst + (int64_t)t * tstride + (int64_t)h * hstride;

    const float qv = s[i];
    const float gv = s[256 + i];
    o[256 + i] = gv;

    sm[i] = qv;
    sm_red[i] = qv * qv;
    s503_lds_barrier();
    for (int st = 128; st > 0; st >>= 1) {
        if (i < st) sm_red[i] += sm_red[i + st];
        s503_lds_barrier();
    }
    const float r = rsqrtf(sm_red[0] * (1.0f / (float)W) + rms_eps);
    sm[i] = r * qv * gamma[i];
    s503_lds_barrier();
    if (i < (KNROT >> 1)) {
        const int a = i, b = i + (KNROT >> 1);
        const int rpos = s503_mrope_pos(pos0 + t, i, pos3d, pos3d_base, n_pos3d,
                                        prev_delta, prev_open);
        const float th = (float)rpos * __powf(rope_base, -2.0f * (float)i / (float)KNROT);
        const float cs = __cosf(th), sn = __sinf(th);
        const float xa = sm[a], xb = sm[b];
        sm[a] = xa * cs - xb * sn;
        sm[b] = xa * sn + xb * cs;
    }
    s503_lds_barrier();
    o[i] = sm[i];
}

template <int KD, int TBLK = 64>
__global__ void __launch_bounds__(64, 8)
k_s503_ple_conv_2d(const float* __restrict__ xn,
                   const float* __restrict__ gated,
                   const __half* __restrict__ w,
                   const float* __restrict__ hist,
                   float* __restrict__ R,
                   int nt) {
    static_assert((KD & 3) == 0 && TBLK >= 16, "ple_conv_2d alignment");
    constexpr int D4 = KD >> 2;
    const int c4 = (int)blockIdx.x * 64 + (int)threadIdx.x;
    if (c4 >= D4) return;
    const int c0 = c4 << 2;
    const int t_start = (int)blockIdx.y * TBLK;
    if (t_start >= nt) return;
    const int t_end = (t_start + TBLK < nt) ? (t_start + TBLK) : nt;

    const float4* xn4 = reinterpret_cast<const float4*>(xn);
    const float4* gt4 = reinterpret_cast<const float4*>(gated);
    float4*       R4  = reinterpret_cast<float4*>(R);

    const float w0x = __half2float(w[(int64_t)(c0 + 0) * 4 + 0]), w1x = __half2float(w[(int64_t)(c0 + 0) * 4 + 1]),
                w2x = __half2float(w[(int64_t)(c0 + 0) * 4 + 2]), w3x = __half2float(w[(int64_t)(c0 + 0) * 4 + 3]);
    const float w0y = __half2float(w[(int64_t)(c0 + 1) * 4 + 0]), w1y = __half2float(w[(int64_t)(c0 + 1) * 4 + 1]),
                w2y = __half2float(w[(int64_t)(c0 + 1) * 4 + 2]), w3y = __half2float(w[(int64_t)(c0 + 1) * 4 + 3]);
    const float w0z = __half2float(w[(int64_t)(c0 + 2) * 4 + 0]), w1z = __half2float(w[(int64_t)(c0 + 2) * 4 + 1]),
                w2z = __half2float(w[(int64_t)(c0 + 2) * 4 + 2]), w3z = __half2float(w[(int64_t)(c0 + 2) * 4 + 3]);
    const float w0w = __half2float(w[(int64_t)(c0 + 3) * 4 + 0]), w1w = __half2float(w[(int64_t)(c0 + 3) * 4 + 1]),
                w2w = __half2float(w[(int64_t)(c0 + 3) * 4 + 2]), w3w = __half2float(w[(int64_t)(c0 + 3) * 4 + 3]);

    auto ld_hist = [&](int slot) -> float4 {
        return make_float4(hist[(int64_t)(c0 + 0) * 9 + slot],
                           hist[(int64_t)(c0 + 1) * 9 + slot],
                           hist[(int64_t)(c0 + 2) * 9 + slot],
                           hist[(int64_t)(c0 + 3) * 9 + slot]);
    };
    auto ld_tap = [&](int t, int lag) -> float4 {
        if (t < lag) return ld_hist(9 + t - lag);
        return xn4[(int64_t)(t - lag) * D4 + c4];
    };

    if (t_start >= 9) {
        for (int t = t_start; t < t_end; ++t) {
            const float4 cur = xn4[(int64_t)t * D4 + c4];
            const float4 t3  = xn4[(int64_t)(t - 3) * D4 + c4];
            const float4 t6  = xn4[(int64_t)(t - 6) * D4 + c4];
            const float4 t9  = xn4[(int64_t)(t - 9) * D4 + c4];
            const float4 g   = gt4[(int64_t)t * D4 + c4];
            float4 r         = R4[(int64_t)t * D4 + c4];
            r.x += g.x + s503_silu(fmaf(w3x, cur.x, fmaf(w2x, t3.x, fmaf(w1x, t6.x, w0x * t9.x))));
            r.y += g.y + s503_silu(fmaf(w3y, cur.y, fmaf(w2y, t3.y, fmaf(w1y, t6.y, w0y * t9.y))));
            r.z += g.z + s503_silu(fmaf(w3z, cur.z, fmaf(w2z, t3.z, fmaf(w1z, t6.z, w0z * t9.z))));
            r.w += g.w + s503_silu(fmaf(w3w, cur.w, fmaf(w2w, t3.w, fmaf(w1w, t6.w, w0w * t9.w))));
            R4[(int64_t)t * D4 + c4] = r;
        }
    } else {
        for (int t = t_start; t < t_end; ++t) {
            const float4 cur = xn4[(int64_t)t * D4 + c4];
            const float4 t3  = ld_tap(t, 3);
            const float4 t6  = ld_tap(t, 6);
            const float4 t9  = ld_tap(t, 9);
            const float4 g   = gt4[(int64_t)t * D4 + c4];
            float4 r         = R4[(int64_t)t * D4 + c4];
            r.x += g.x + s503_silu(fmaf(w3x, cur.x, fmaf(w2x, t3.x, fmaf(w1x, t6.x, w0x * t9.x))));
            r.y += g.y + s503_silu(fmaf(w3y, cur.y, fmaf(w2y, t3.y, fmaf(w1y, t6.y, w0y * t9.y))));
            r.z += g.z + s503_silu(fmaf(w3z, cur.z, fmaf(w2z, t3.z, fmaf(w1z, t6.z, w0z * t9.z))));
            r.w += g.w + s503_silu(fmaf(w3w, cur.w, fmaf(w2w, t3.w, fmaf(w1w, t6.w, w0w * t9.w))));
            R4[(int64_t)t * D4 + c4] = r;
        }
    }
}

template <int KD>
__global__ void __launch_bounds__(256, 4)
k_s503_ple_conv_st(const float* __restrict__ xn, float* __restrict__ hist, int nt) {
    const int i = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (i >= KD || nt <= 0) return;
    float* h = hist + (int64_t)i * 9;
    if (nt >= 9) {
#pragma unroll
        for (int r = 0; r < 9; ++r) h[r] = xn[(int64_t)(nt - 9 + r) * KD + i];
    } else {
        for (int r = 0; r < 9; ++r) {
            const int src_t = nt - 9 + r;
            h[r] = (src_t >= 0) ? xn[(int64_t)src_t * KD + i] : h[r + nt];
        }
    }
}

template <int KD>
static inline void launch_s503_ple_conv(const float* xn, const float* gated,
                                        const __half* w, float* hist,
                                        float* R, int nt, hipStream_t s) {
    constexpr int TBLK = 64;
    const dim3 grd((unsigned)((KD / 4 + 63) / 64), (unsigned)((nt + TBLK - 1) / TBLK));
    k_s503_ple_conv_2d<KD, TBLK><<<grd, 64, 0, s>>>(xn, gated, w, hist, R, nt);
    k_s503_ple_conv_st<KD><<<(unsigned)((KD + 255) / 256), 256, 0, s>>>(xn, hist, nt);
}

// ============================================================================
// 1A. HC Single-Pass Float4 RMS + Inject + Optional Fused Prior HC Write (+ BF16 AR Add!)
//     0-ULP BIT-EXACT to `k_w6d4_hc_rms_inj_f16` (exact 256-stride ss/inj + exact 256-elem binary
//     tree reduction via 9,216 B LDS -> STILL 4 WGs/CU!), 100% coalesced float4 R/bo/gamma & uint2 xh!
// ============================================================================
template <int H, int HC, bool FUSE_WRITE>
__global__ void __launch_bounds__(256, 4)
k_s503_hc_rms_inj_f16(float* __restrict__ R,
                      const float* __restrict__ bo,
                      const uint16_t* __restrict__ bnc_bf16,
                      const float* __restrict__ prev_inj,
                      const float* __restrict__ gamma,
                      const uint16_t* __restrict__ inj,
                      float* __restrict__ xn,
                      __half* __restrict__ xh,
                      float* __restrict__ rs,
                      float* __restrict__ inj_out,
                      int C, float rms_eps = 1e-6f) {
    static_assert(HC == 4, "k_s503_hc_rms_inj_f16 expects HC == 4");
    static_assert((H % 512) == 0 && H >= 2048 && H <= 3072,
                  "k_s503_hc_rms_inj_f16 expects H % 512 == 0 in [2048..3072]");
    constexpr int H4    = H >> 2;          // 512 (35B) or 640 (QFN)
    constexpr int DH    = HC * H;          // 8192 (35B) or 10240 (QFN)
    constexpr int kRem  = H4 - 512;        // 0 (35B) or 128 (QFN)
    constexpr int kStr  = H / 256;         // 8 (35B) or 10 (QFN)

    __shared__ __align__(16) float sm[H];  // 8,192 B (35B) or 10,240 B (QFN); reused as sm4[256] at end
    __shared__ float               smr[256]; // 1,024 B (exact 256-elem tree for ss) -> 9.0 / 11.0 KB total (4 WGs/CU!)

    const int t = (int)blockIdx.x;
    if (t >= C) return;
    const int tid = (int)threadIdx.x;

    float4*         R4   = reinterpret_cast<float4*>(R + (int64_t)t * DH);
    float4*         Xn4  = xn ? reinterpret_cast<float4*>(xn + (int64_t)t * DH) : nullptr;
    uint2*          Xh2  = xh ? reinterpret_cast<uint2*>(xh + (int64_t)t * DH) : nullptr;
    const float4*   G4   = reinterpret_cast<const float4*>(gamma);
    const uint16_t* Inj0 = inj + (int64_t)0 * DH;
    const uint16_t* Inj1 = inj + (int64_t)1 * DH;
    const uint16_t* Inj2 = inj + (int64_t)2 * DH;
    const uint16_t* Inj3 = inj + (int64_t)3 * DH;

    float4 b2_0, b2_1, b2_2;
    float p_sg[4];
    if constexpr (FUSE_WRITE) {
        const float4* B4 = reinterpret_cast<const float4*>(bo + (int64_t)t * H);
        float4 raw0 = B4[tid];
        float4 raw1 = B4[tid + 256];
        float4 raw2 = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (kRem > 0) {
            if (tid < kRem) raw2 = B4[tid + 512];
        }
        if (bnc_bf16) {
            const uint2* P2 = reinterpret_cast<const uint2*>(bnc_bf16 + (int64_t)t * H);
            const uint2 u0 = P2[tid];
            const uint2 u1 = P2[tid + 256];
            raw0.x += s503_bf2f((uint16_t)(u0.x & 0xFFFFu));
            raw0.y += s503_bf2f((uint16_t)(u0.x >> 16));
            raw0.z += s503_bf2f((uint16_t)(u0.y & 0xFFFFu));
            raw0.w += s503_bf2f((uint16_t)(u0.y >> 16));
            raw1.x += s503_bf2f((uint16_t)(u1.x & 0xFFFFu));
            raw1.y += s503_bf2f((uint16_t)(u1.x >> 16));
            raw1.z += s503_bf2f((uint16_t)(u1.y & 0xFFFFu));
            raw1.w += s503_bf2f((uint16_t)(u1.y >> 16));
            if constexpr (kRem > 0) {
                if (tid < kRem) {
                    const uint2 u2 = P2[tid + 512];
                    raw2.x += s503_bf2f((uint16_t)(u2.x & 0xFFFFu));
                    raw2.y += s503_bf2f((uint16_t)(u2.x >> 16));
                    raw2.z += s503_bf2f((uint16_t)(u2.y & 0xFFFFu));
                    raw2.w += s503_bf2f((uint16_t)(u2.y >> 16));
                }
            }
        }
        b2_0 = make_float4(raw0.x * 2.0f, raw0.y * 2.0f, raw0.z * 2.0f, raw0.w * 2.0f);
        b2_1 = make_float4(raw1.x * 2.0f, raw1.y * 2.0f, raw1.z * 2.0f, raw1.w * 2.0f);
        if constexpr (kRem > 0) {
            b2_2 = make_float4(raw2.x * 2.0f, raw2.y * 2.0f, raw2.z * 2.0f, raw2.w * 2.0f);
        }
        const float* pi = prev_inj + (int64_t)t * HC;
        p_sg[0] = s503_sigm(pi[0] * 0.25f);
        p_sg[1] = s503_sigm(pi[1] * 0.25f);
        p_sg[2] = s503_sigm(pi[2] * 0.25f);
        p_sg[3] = s503_sigm(pi[3] * 0.25f);
    }

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int c = 0; c < HC; ++c) {
        const int idx0 = c * H4 + tid;
        const int idx1 = idx0 + 256;
        const int idx2 = idx0 + 512;
        float4 v0 = R4[idx0];
        float4 v1 = R4[idx1];
        float4 v2 = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (kRem > 0) {
            if (tid < kRem) v2 = R4[idx2];
        }
        if constexpr (FUSE_WRITE) {
            const float sg = p_sg[c];
            v0.x += b2_0.x * sg; v0.y += b2_0.y * sg; v0.z += b2_0.z * sg; v0.w += b2_0.w * sg;
            v1.x += b2_1.x * sg; v1.y += b2_1.y * sg; v1.z += b2_1.z * sg; v1.w += b2_1.w * sg;
            R4[idx0] = v0;
            R4[idx1] = v1;
            if constexpr (kRem > 0) {
                if (tid < kRem) {
                    v2.x += b2_2.x * sg; v2.y += b2_2.y * sg; v2.z += b2_2.z * sg; v2.w += b2_2.w * sg;
                    R4[idx2] = v2;
                }
            }
        }

        // Exact 256-stride scalar `ss` order matching k_w6d4_hc_rms_inj_f16 bit-for-bit!
        reinterpret_cast<float4*>(sm)[tid]       = make_float4(v0.x * v0.x, v0.y * v0.y, v0.z * v0.z, v0.w * v0.w);
        reinterpret_cast<float4*>(sm)[tid + 256] = make_float4(v1.x * v1.x, v1.y * v1.y, v1.z * v1.z, v1.w * v1.w);
        if constexpr (kRem > 0) {
            if (tid < kRem)
                reinterpret_cast<float4*>(sm)[tid + 512] = make_float4(v2.x * v2.x, v2.y * v2.y, v2.z * v2.z, v2.w * v2.w);
        }
        s503_lds_barrier();

        float ss = 0.0f;
#pragma unroll
        for (int k = 0; k < kStr; ++k) ss += sm[tid + k * 256];

        smr[tid] = ss;
        s503_lds_barrier();
        if (tid < 128) smr[tid] += smr[tid + 128];
        s503_lds_barrier();
        if (tid < 64) smr[tid] += smr[tid + 64];
        s503_lds_barrier();
        if (tid < 32) {
            float x = smr[tid] + smr[tid + 32];
#pragma unroll
            for (int st = 16; st > 0; st >>= 1) x += __shfl_down(x, st, 32);
            if (tid == 0) smr[0] = x;
        }
        s503_lds_barrier();
        const float r = rsqrtf(smr[0] / (float)H + rms_eps);
        if (tid == 0) rs[(int64_t)t * HC + c] = r;

        const float4 g0 = G4[idx0];
        const float4 g1 = G4[idx1];
        const float4 o0 = make_float4(v0.x * r * g0.x, v0.y * r * g0.y, v0.z * r * g0.z, v0.w * r * g0.w);
        const float4 o1 = make_float4(v1.x * r * g1.x, v1.y * r * g1.y, v1.z * r * g1.z, v1.w * r * g1.w);
        float4 o2 = make_float4(0.f, 0.f, 0.f, 0.f);
        if constexpr (kRem > 0) {
            if (tid < kRem) {
                const float4 g2 = G4[idx2];
                o2 = make_float4(v2.x * r * g2.x, v2.y * r * g2.y, v2.z * r * g2.z, v2.w * r * g2.w);
            }
        }
        if (Xn4) {
            Xn4[idx0] = o0;
            Xn4[idx1] = o1;
            if constexpr (kRem > 0) {
                if (tid < kRem) Xn4[idx2] = o2;
            }
        }
        if (Xh2) {
            const __half2 h0a = __float22half2_rn(make_float2(o0.x, o0.y));
            const __half2 h0b = __float22half2_rn(make_float2(o0.z, o0.w));
            uint2 p0; __builtin_memcpy(&p0.x, &h0a, 4); __builtin_memcpy(&p0.y, &h0b, 4);
            Xh2[idx0] = p0;
            const __half2 h1a = __float22half2_rn(make_float2(o1.x, o1.y));
            const __half2 h1b = __float22half2_rn(make_float2(o1.z, o1.w));
            uint2 p1; __builtin_memcpy(&p1.x, &h1a, 4); __builtin_memcpy(&p1.y, &h1b, 4);
            Xh2[idx1] = p1;
            if constexpr (kRem > 0) {
                if (tid < kRem) {
                    const __half2 h2a = __float22half2_rn(make_float2(o2.x, o2.y));
                    const __half2 h2b = __float22half2_rn(make_float2(o2.z, o2.w));
                    uint2 p2; __builtin_memcpy(&p2.x, &h2a, 4); __builtin_memcpy(&p2.y, &h2b, 4);
                    Xh2[idx2] = p2;
                }
            }
        }

        // Exact 256-stride scalar `inj` fmaf order matching k_w6d4_hc_rms_inj_f16 bit-for-bit!
        reinterpret_cast<float4*>(sm)[tid]       = o0;
        reinterpret_cast<float4*>(sm)[tid + 256] = o1;
        if constexpr (kRem > 0) {
            if (tid < kRem) reinterpret_cast<float4*>(sm)[tid + 512] = o2;
        }
        s503_lds_barrier();
        const int coff = c * H;
#pragma unroll
        for (int k = 0; k < kStr; ++k) {
            const float o = sm[tid + k * 256];
            const int j = coff + tid + k * 256;
            a0 = fmaf(s503_bf2f(Inj0[j]), o, a0);
            a1 = fmaf(s503_bf2f(Inj1[j]), o, a1);
            a2 = fmaf(s503_bf2f(Inj2[j]), o, a2);
            a3 = fmaf(s503_bf2f(Inj3[j]), o, a3);
        }
        s503_lds_barrier();
    }

    // Combined 4-channel exact 256-elem binary tree reduction matching k_w6d4_hc_rms_inj_f16 bit-for-bit!
    float4* sm4 = reinterpret_cast<float4*>(sm);
    sm4[tid] = make_float4(a0, a1, a2, a3);
    s503_lds_barrier();
    if (tid < 128) {
        const float4 p = sm4[tid], q = sm4[tid + 128];
        sm4[tid] = make_float4(p.x + q.x, p.y + q.y, p.z + q.z, p.w + q.w);
    }
    s503_lds_barrier();
    if (tid < 64) {
        const float4 p = sm4[tid], q = sm4[tid + 64];
        sm4[tid] = make_float4(p.x + q.x, p.y + q.y, p.z + q.z, p.w + q.w);
    }
    s503_lds_barrier();
    if (tid < 32) {
        const float4 p = sm4[tid], q = sm4[tid + 32];
        float x0 = p.x + q.x, x1 = p.y + q.y, x2 = p.z + q.z, x3 = p.w + q.w;
#pragma unroll
        for (int st = 16; st > 0; st >>= 1) {
            x0 += __shfl_down(x0, st, 32);
            x1 += __shfl_down(x1, st, 32);
            x2 += __shfl_down(x2, st, 32);
            x3 += __shfl_down(x3, st, 32);
        }
        if (tid == 0) {
            inj_out[(int64_t)t * HC + 0] = x0;
            inj_out[(int64_t)t * HC + 1] = x1;
            inj_out[(int64_t)t * HC + 2] = x2;
            inj_out[(int64_t)t * HC + 3] = x3;
        }
    }
}

// ============================================================================
// 1B. Fused `hc_up` WMMA + Exact FP32 `R*psc*gamma` Mix + Coalesced Stores (`k_s503_hc_up_mix_f16`)
//     BM=64 x BN=64 x BK=64, GM=8 L2-swizzled 1D grid, unrolled ks/dt + s503_lds_barrier(),
//     <= 112 VGPRs & 18,432 B LDS -> 2-3 WGs/CU (beats 160-VGPR 1-WG/CU BN=128 cleanly!), 0 spills!
// ============================================================================
template <int H, int HC, int K_RL>
__global__ void __launch_bounds__(256, 2)
k_s503_hc_up_mix_f16(const __half* __restrict__ W_up,
                     const __half* __restrict__ x_down_h,
                     const float*  __restrict__ R,
                     const float*  __restrict__ psc,
                     const float*  __restrict__ gamma,
                     float*        __restrict__ mixed,
                     __half*       __restrict__ mixed_xh,
                     int C) {
    static_assert(HC == 4 && (H % 64) == 0 && (K_RL % 64) == 0, "hc_up_mix dims");
    constexpr int BM = 64, BN = 64, BK = 64, LDK = 72, GM = 8;
    constexpr int k_u4 = K_RL >> 3;
    constexpr int DH = HC * H;

    __shared__ union {
        struct {
            __align__(16) _Float16 W[BM][LDK]; //  9,216 B
            __align__(16) _Float16 X[BN][LDK]; //  9,216 B
        } wx;                                  // 18,432 B (3 WGs/CU!)
        float R[BN][BM + 1];                   // 16,640 B (stride 65 = 0 bank conflicts!)
    } sm;

    const int tid  = (int)threadIdx.x;
    const int lane = tid & 31;
    const int wid  = tid >> 5;
    const int l16  = lane & 15;
    const int hi   = lane >> 4;
    const int w_m  = wid & 3;          // 0..3 -> 4 x 16 = 64 dims
    const int w_n  = wid >> 2;         // 0..1 -> 2 x 32 = 64 tokens

    const int num_m   = H / BM;
    const int num_n   = (C + BN - 1) / BN;
    const int bid     = (int)blockIdx.x;
    const int grp     = bid / (GM * num_n);
    const int first_m = grp * GM;
    const int gsize   = min(GM, num_m - first_m);
    const int rem     = bid - grp * (GM * num_n);
    const int mt      = first_m + (rem % gsize);
    const int nt      = rem / gsize;
    const int i0      = mt * BM;
    const int n0      = nt * BN;
    if (i0 >= H || n0 >= C) return;

    const int sr  = tid >> 3;          // 0..31
    const int sq  = tid & 7;           // 0..7
    const int r_t = tid >> 4;          // 0..15
    const int r_q = tid & 15;          // 0..15 (16 float4 = 64 floats)
    const uint4* W_u4 = reinterpret_cast<const uint4*>(W_up);
    const uint4* X_u4 = reinterpret_cast<const uint4*>(x_down_h);
    const int wr = w_m * 16 + l16;     // 0..63
    const int xr = w_n * 32 + l16;     // 0..47 (+16 for wn=1)

    v8f32 mix_acc[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                        {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    auto ldW = [&](int c_base, int k0, int r) -> uint4 {
        return W_u4[(int64_t)(c_base + i0 + r) * k_u4 + (k0 >> 3) + sq];
    };
    auto ldX = [&](int k0, int r) -> uint4 {
        return X_u4[(int64_t)min(n0 + r, C - 1) * k_u4 + (k0 >> 3) + sq];
    };

#pragma unroll 1
    for (int c = 0; c < HC; ++c) {
        const int c_base = c * H;
        v8f32 g_acc[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                          {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

        uint4 rw0 = ldW(c_base, 0, sr), rw1 = ldW(c_base, 0, sr + 32);
        uint4 rx0 = ldX(0, sr),         rx1 = ldX(0, sr + 32);
        *reinterpret_cast<uint4*>(&sm.wx.W[sr][8 * sq])      = rw0;
        *reinterpret_cast<uint4*>(&sm.wx.W[sr + 32][8 * sq]) = rw1;
        *reinterpret_cast<uint4*>(&sm.wx.X[sr][8 * sq])      = rx0;
        *reinterpret_cast<uint4*>(&sm.wx.X[sr + 32][8 * sq]) = rx1;
        __syncthreads();

#pragma unroll 1
        for (int k0 = 0; k0 < K_RL; k0 += BK) {
            const bool more = (k0 + BK < K_RL);
            if (more) {
                rw0 = ldW(c_base, k0 + BK, sr); rw1 = ldW(c_base, k0 + BK, sr + 32);
                rx0 = ldX(k0 + BK, sr);         rx1 = ldX(k0 + BK, sr + 32);
            }
#pragma unroll 1
            for (int ks = 0; ks < BK; ks += 16) {
                const v16f16 b0 = s503_ld_frag(&sm.wx.W[wr][ks]);
                const v16f16 a0 = s503_ld_frag(&sm.wx.X[xr][ks]);
                const v16f16 a1 = s503_ld_frag(&sm.wx.X[xr + 16][ks]);
                g_acc[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, g_acc[0]);
                g_acc[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, g_acc[1]);
            }
            if (more) {
                s503_lds_barrier();
                *reinterpret_cast<uint4*>(&sm.wx.W[sr][8 * sq])      = rw0;
                *reinterpret_cast<uint4*>(&sm.wx.W[sr + 32][8 * sq]) = rw1;
                *reinterpret_cast<uint4*>(&sm.wx.X[sr][8 * sq])      = rx0;
                *reinterpret_cast<uint4*>(&sm.wx.X[sr + 32][8 * sq]) = rx1;
                __syncthreads();
            }
        }
        s503_lds_barrier();

        const float4 g4 = reinterpret_cast<const float4*>(gamma + c_base + i0)[r_q];
        const int col0 = r_q * 4;
#pragma unroll 1
        for (int dt = 0; dt < BN; dt += 16) {
            const int tr = n0 + dt + r_t;
            if (tr < C) {
                const float sc = psc[(int64_t)tr * HC + c];
                const float4 rv = reinterpret_cast<const float4*>(R + (int64_t)tr * DH + c_base + i0)[r_q];
                sm.R[dt + r_t][col0 + 0] = (rv.x * sc) * g4.x;
                sm.R[dt + r_t][col0 + 1] = (rv.y * sc) * g4.y;
                sm.R[dt + r_t][col0 + 2] = (rv.z * sc) * g4.z;
                sm.R[dt + r_t][col0 + 3] = (rv.w * sc) * g4.w;
            } else {
                sm.R[dt + r_t][col0 + 0] = 0.0f;
                sm.R[dt + r_t][col0 + 1] = 0.0f;
                sm.R[dt + r_t][col0 + 2] = 0.0f;
                sm.R[dt + r_t][col0 + 3] = 0.0f;
            }
        }
        __syncthreads();

#pragma unroll
        for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int t_loc = w_n * 32 + wn * 16 + e * 2 + hi;
                mix_acc[wn][e] += sm.R[t_loc][wr] * s503_sigm(g_acc[wn][e]);
            }
        }
        s503_lds_barrier();
    }

#pragma unroll
    for (int wn = 0; wn < 2; ++wn) {
#pragma unroll
        for (int e = 0; e < 8; ++e) {
            const int t_loc = w_n * 32 + wn * 16 + e * 2 + hi;
            sm.R[t_loc][wr] = 0.25f * mix_acc[wn][e];
        }
    }
    s503_lds_barrier();

    const int col0 = r_q * 4;
#pragma unroll
    for (int dt = 0; dt < BN; dt += 16) {
        const int tr = n0 + dt + r_t;
        if (tr < C) {
            const float4 out4 = make_float4(sm.R[dt + r_t][col0 + 0],
                                            sm.R[dt + r_t][col0 + 1],
                                            sm.R[dt + r_t][col0 + 2],
                                            sm.R[dt + r_t][col0 + 3]);
            reinterpret_cast<float4*>(mixed + (int64_t)tr * H + i0)[r_q] = out4;
            if (mixed_xh) {
                const __half2 ha = __float22half2_rn(make_float2(out4.x, out4.y));
                const __half2 hb = __float22half2_rn(make_float2(out4.z, out4.w));
                uint2 p;
                __builtin_memcpy(&p.x, &ha, 4);
                __builtin_memcpy(&p.y, &hb, 4);
                reinterpret_cast<uint2*>(mixed_xh + (int64_t)tr * H + i0)[r_q] = p;
            }
        }
    }
}

// ============================================================================
// 2. QSA Overhaul: BKV=128 Register-Direct K (Exact FP32 Scaling!) + Transposed ds_load_b128 V
//    Grid: dim3((nt + 1) / 2, KLOC_KVH), Block: 256 threads (8 warps)
//    LDS: 29.6 KB, <= 112 VGPR -> 2 WGs/CU (16 waves/CU!), 0 spills, 0 subnormal scale loss!
// ============================================================================
__device__ __forceinline__ v16f16 s503_unpack_i8_raw_u4(uint4 packed) {
    const v2f16 m1152 = {(_Float16)(-1152.0f), (_Float16)(-1152.0f)};
    const uint32_t q0 = packed.x ^ 0x80808080u;
    const uint32_t q1 = packed.y ^ 0x80808080u;
    const uint32_t q2 = packed.z ^ 0x80808080u;
    const uint32_t q3 = packed.w ^ 0x80808080u;
    uint32_t w[8];
    w[0] = s503_h2_to_u32(s503_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q0, 0x04010400u)) + m1152);
    w[1] = s503_h2_to_u32(s503_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q0, 0x04030402u)) + m1152);
    w[2] = s503_h2_to_u32(s503_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q1, 0x04010400u)) + m1152);
    w[3] = s503_h2_to_u32(s503_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q1, 0x04030402u)) + m1152);
    w[4] = s503_h2_to_u32(s503_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q2, 0x04010400u)) + m1152);
    w[5] = s503_h2_to_u32(s503_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q2, 0x04030402u)) + m1152);
    w[6] = s503_h2_to_u32(s503_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q3, 0x04010400u)) + m1152);
    w[7] = s503_h2_to_u32(s503_u32_to_h2(__builtin_amdgcn_perm(0x00000064u, q3, 0x04030402u)) + m1152);
    return __builtin_bit_cast(v16f16, w);
}

__device__ __forceinline__ v16f16 s503_unpack_nvfp4_raw_u2(uint32_t ux, uint32_t uy) {
    uint32_t w[8];
    w[0] = s503_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16(ux & 0xFFu));
    w[1] = s503_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((ux >> 8) & 0xFFu));
    w[2] = s503_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((ux >> 16) & 0xFFu));
    w[3] = s503_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((ux >> 24) & 0xFFu));
    w[4] = s503_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16(uy & 0xFFu));
    w[5] = s503_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((uy >> 8) & 0xFFu));
    w[6] = s503_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((uy >> 16) & 0xFFu));
    w[7] = s503_h2_to_u32(gx::nvfp4::unpack_e2m1_pair_f16((uy >> 24) & 0xFFu));
    return __builtin_bit_cast(v16f16, w);
}

template <int KV_MODE, int KGR, int KHD, int KQW, int KOW, int KIDXW, int KMAXPOS, typename ArgsT>
__global__ void __launch_bounds__(256, 2)
k_s503_qsa_pair_wmma(const ArgsT A, const float* __restrict__ qf,
                     const int* __restrict__ uid, const uint8_t* __restrict__ ufl,
                     const int* __restrict__ un, int pos0, int nt,
                     float* __restrict__ out, __half* __restrict__ xh) {
    static_assert(KHD == 256 && KGR == 8, "k_s503_qsa_pair_wmma expects GQA-8, KHD=256");

    const int pi  = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int qa  = 2 * pi;
    if (qa >= nt) return;
    const int qb  = qa + 1;
    const bool has_b = (qb < nt);

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;

    const int pos_a = pos0 + qa;
    const int pos_b = has_b ? (pos0 + qb) : pos_a;
    const int un_v  = un ? un[pi] : -1;
    const bool use_union = (un_v >= 0);
    const int n = use_union ? un_v : (pos_b + 1);
    const int*     U = use_union ? (uid + (int64_t)pi * (2 * KIDXW)) : nullptr;
    const uint8_t* F = use_union ? (ufl + (int64_t)pi * (2 * KIDXW)) : nullptr;

    // Exact 32,640 B total LDS (<= 32,768 B -> 2 WGs/CU!), 100% coalesced 256B/128B raw-LDS K loads
    // (eliminates 16x L1 cache-line thrashing!), 0 LDS bank conflicts, <= 104 VGPRs (2 WGs/CU), 0 spills!
    __shared__ __align__(16) _Float16 smQ[16][256];       //  8,192 B (XOR-swizzled u4, 0 conflicts!)
    __shared__ union {
        __align__(16) uint8_t  K_i8[64][256];             // 16,384 B (INT8: 64 keys x 256B, XOR u4!)
        __align__(16) uint2    K_u2[128][16];             // 16,384 B (NVFP4: 128 keys x 128B, XOR u2!)
        __align__(16) _Float16 V[2][16][256];             // 16,384 B (ping-pong XOR-swizzled u4 V!)
    } smKV;                                               // 16,384 B
    __shared__ union {
        __align__(16) _Float16 P[8][16][24];              //  6,144 B (0-conflict ds_load_b128!)
        float    S_half[4][16][16];                       //  4,096 B (Step 1 INT8 split-D combine!)
        uint16_t K_nvsc[128][10];                         //  2,560 B (Step 1 NVFP4 raw 20B scale blocks!)
    } smPS;                                               //  6,144 B
    __shared__ union {
        struct {
            float wmax[8][16];                            //    512 B
            float wsum[8][16];                            //    512 B
        } red;                                            //  1,024 B
        float K_sc[64][4];                                //  1,024 B (Step 1 INT8 4 scales/key!)
    } smR;                                                //  1,024 B
    __shared__ float   sm_m[16];                          //     64 B
    __shared__ float   sm_mnew[16];                       //     64 B (race-free sm_m update)
    __shared__ float   sm_l[16];                          //     64 B
    __shared__ float   sm_alpha[16];                      //     64 B
    __shared__ int     smCell[128];                       //    512 B
    __shared__ uint8_t smFl[128];                         //    128 B

    const float* qA = qf + (int64_t)qa * KQW + (size_t)(kvh * KGR) * 512u;
    const float* qB = has_b ? (qf + (int64_t)qb * KQW + (size_t)(kvh * KGR) * 512u) : nullptr;
    const int q_u4 = tid >> 3;                           // 0..31
    const int q_in = tid & 7;                            // 0..7
#pragma unroll
    for (int h = 0; h < KGR; ++h) {
        const int swz_a = ((q_u4 ^ (h & 7)) << 3) | q_in;
        const float va = qA[(size_t)h * 512u + tid];
        smQ[h][swz_a] = (_Float16)fmaxf(-65000.f, fminf(65000.f, va));
        if (has_b) {
            const float vb = qB[(size_t)h * 512u + tid];
            smQ[KGR + h][swz_a] = (_Float16)fmaxf(-65000.f, fminf(65000.f, vb));
        } else {
            smQ[KGR + h][swz_a] = (_Float16)0.0f;
        }
    }
    if (tid < 16) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 0.0f;
    }

    v8f32 accO[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                     {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    const int ld_j  = tid >> 4;    // 0..15 key within 16-key sub-tile
    const int ld_g  = tid & 15;    // 0..15 dim-group of 16 elems (256B/128B coalesced per cell!)
    const int ld_d0 = ld_g * 16;
    const int ld_sg = ld_g >> 2;   // 0..3 INT8 scale group
    const int v_u4  = ld_g * 2 + (ld_j >> 3);  // 0..31 uint4 index along smKV.V row
    const int v_in  = ld_j & 7;                // 0..7 half within uint4
    const int k_j   = wid * 16 + l16;          // 0..127 key owned by this lane after Step 1!
    const int w_k   = wid & 3;                 // 0..3 (for INT8 64-key split-D)
    const int w_d   = wid >> 2;                // 0..1 (0: dims 0..127, 1: dims 128..255)
    const size_t fp16_kv_off = (KV_MODE == 0) ? ((size_t)gx::tp2::kv_fp16_head(A, kvh) * (size_t)KMAXPOS) : 0u;

    auto fetch_v_raw = [&](int cell, bool valid, uint4& raw, float& sc) {
        raw = make_uint4(0, 0, 0, 0);
        sc = 0.0f;
        if (!valid) return;
        if constexpr (KV_MODE == 2 && gx::tp2::kAllowNvfp4Kv) {
            uint2 u2;
            __builtin_memcpy(&u2, gx::tp2::kv8_v(A, cell, kvh) + ld_g * 8, 8);
            raw.x = u2.x; raw.y = u2.y;
            sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_vsp(A, cell, kvh), ld_g);
        } else if constexpr (KV_MODE == 1) {
            raw = *reinterpret_cast<const uint4*>(gx::tp2::kv8_v(A, cell, kvh) + ld_d0);
            sc  = gx::tp2::kv8_vs(A, cell, ld_sg, kvh);
        }
    };

    auto store_v_to_sm = [&](int buf, int cell, bool valid, uint4 raw, float sc) {
        if (!valid) {
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = v_u4 ^ (dk & 7);
                smKV.V[buf][dk][(swz_u4 << 3) | v_in] = (_Float16)0.0f;
            }
            return;
        }
        if constexpr (KV_MODE == 2 && gx::tp2::kAllowNvfp4Kv) {
            _Float16 tmp[16];
            gx::tp2::kv4_unpack_g16(raw.x, raw.y, sc, tmp);
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = v_u4 ^ (dk & 7);
                smKV.V[buf][dk][(swz_u4 << 3) | v_in] = tmp[dk];
            }
        } else if constexpr (KV_MODE == 1) {
            const v16f16 rv = s503_unpack_i8_raw_u4(raw);
            const _Float16 hsc = (_Float16)sc;
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = v_u4 ^ (dk & 7);
                smKV.V[buf][dk][(swz_u4 << 3) | v_in] = rv[dk] * hsc;
            }
        } else {
            const __half* vr = A.vc + (fp16_kv_off + (size_t)cell) * KHD + ld_d0;
            const uint4 lo = *reinterpret_cast<const uint4*>(vr);
            const uint4 hi = *reinterpret_cast<const uint4*>(vr + 8);
            const v16f16 vv = s503_u4x2_frag(lo, hi);
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = v_u4 ^ (dk & 7);
                smKV.V[buf][dk][(swz_u4 << 3) | v_in] = vv[dk];
            }
        }
    };

    auto ld_v_frag = [&](int buf, int g) -> v16f16 {
        const int swz_lo = ((g * 2) ^ (l16 & 7)) << 3;
        const int swz_hi = ((g * 2 + 1) ^ (l16 & 7)) << 3;
        return s503_u4x2_frag(
            *reinterpret_cast<const uint4*>(&smKV.V[buf][l16][swz_lo]),
            *reinterpret_cast<const uint4*>(&smKV.V[buf][l16][swz_hi]));
    };

    __syncthreads();  // smQ & sm_m/l ready

    for (int t0 = 0; t0 < n; t0 += 128) {
        const int cnt128 = min(128, n - t0);
        const int nsub   = (cnt128 + 15) >> 4;
        if (tid < cnt128) {
            const int idx = t0 + tid;
            if (use_union) {
                smCell[tid] = U[idx];
                smFl[tid]   = F[idx];
            } else {
                smCell[tid] = idx;
                smFl[tid]   = (uint8_t)((idx <= pos_a ? 1u : 0u) | (has_b && idx <= pos_b ? 2u : 0u));
            }
        }
        __syncthreads();

        // ---- Step 1: 100% Coalesced Raw-LDS K + Zero-Conflict WMMA with Exact FP32 Scale fmaf! ----
        const bool k_valid = (k_j < cnt128);
        const uint8_t fl_k = k_valid ? smFl[k_j] : 0u;
        v8f32 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

        if constexpr (KV_MODE == 2 && gx::tp2::kAllowNvfp4Kv) {
            // ALL 128 NVFP4 keys (128 * 128B = 16 KB) load coalesced in ONE burst (1 barrier total!)
#pragma unroll 1
            for (int sub = 0; sub < 8; ++sub) {
                const int r = sub * 16 + ld_j;
                const int swz_g = ld_g ^ (r & 15);
                uint2 u2 = make_uint2(0, 0);
                if (r < cnt128) {
                    __builtin_memcpy(&u2, gx::tp2::kv8_k(A, smCell[r], kvh) + ld_g * 8, 8);
                }
                smKV.K_u2[r][swz_g] = u2;
            }
            if (tid < 128) {
                if (tid < cnt128) {
                    const uint16_t* sp = reinterpret_cast<const uint16_t*>(gx::tp2::kv8_ksp(A, smCell[tid], kvh));
#pragma unroll
                    for (int k = 0; k < 10; ++k) smPS.K_nvsc[tid][k] = sp[k];
                } else {
#pragma unroll
                    for (int k = 0; k < 10; ++k) smPS.K_nvsc[tid][k] = 0u;
                }
            }
            __syncthreads();

#pragma unroll 1
            for (int kg = 0; kg < 16; ++kg) {
                const int swz_lo = ((2 * kg) ^ (l16 & 7)) << 3;
                const int swz_hi = ((2 * kg + 1) ^ (l16 & 7)) << 3;
                const v16f16 aq = s503_u4x2_frag(
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                const uint2 u2 = smKV.K_u2[k_j][kg ^ (k_j & 15)];
                const v16f16 bk = s503_unpack_nvfp4_raw_u2(u2.x, u2.y);
                const float ksc = k_valid ? gx::tp2::kv4_eff_sc(reinterpret_cast<const __half*>(smPS.K_nvsc[k_j]), kg) : 0.0f;
                v8f32 z = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                const v8f32 g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, z);
#pragma unroll
                for (int i = 0; i < 8; ++i) s_acc[i] = fmaf(g_acc[i], ksc, s_acc[i]);
            }
            s503_lds_barrier();
        } else if constexpr (KV_MODE == 1) {
            // Two 64-key coalesced 256B bursts into smKV.K_i8[64][256] (16 KB), all 8 warps 100% active!
#pragma unroll 1
            for (int h64 = 0; h64 < 2; ++h64) {
                const int base64 = h64 * 64;
                if (base64 >= cnt128) break;
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int r = sub * 16 + ld_j;
                    const int idx = base64 + r;
                    const int swz_g = ld_g ^ (r & 7);
                    uint4 qv = make_uint4(0, 0, 0, 0);
                    if (idx < cnt128) {
                        qv = *reinterpret_cast<const uint4*>(gx::tp2::kv8_k(A, smCell[idx], kvh) + ld_d0);
                    }
                    *reinterpret_cast<uint4*>(&smKV.K_i8[r][swz_g * 16]) = qv;
                }
                {
                    const int r  = tid >> 2;
                    const int sg = tid & 3;
                    const int idx = base64 + r;
                    smR.K_sc[r][sg] = (idx < cnt128) ? gx::tp2::kv8_ks(A, smCell[idx], sg, kvh) : 0.0f;
                }
                __syncthreads();

                const int r_loc = w_k * 16 + l16;
                const bool r_ok = (base64 + r_loc < cnt128);
                v8f32 h_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
                for (int sg_i = 0; sg_i < 2; ++sg_i) {
                    const int sg = w_d * 2 + sg_i;
                    const float ksc = r_ok ? smR.K_sc[r_loc][sg] : 0.0f;
                    v8f32 g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
                    for (int sub = 0; sub < 4; ++sub) {
                        const int kg = sg * 4 + sub;
                        const int swz_lo = ((2 * kg) ^ (l16 & 7)) << 3;
                        const int swz_hi = ((2 * kg + 1) ^ (l16 & 7)) << 3;
                        const v16f16 aq = s503_u4x2_frag(
                            *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                            *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                        const int swz_kg = kg ^ (r_loc & 7);
                        const uint4 raw_k = *reinterpret_cast<const uint4*>(&smKV.K_i8[r_loc][swz_kg * 16]);
                        const v16f16 bk = s503_unpack_i8_raw_u4(raw_k);
                        g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, g_acc);
                    }
#pragma unroll
                    for (int i = 0; i < 8; ++i) h_acc[i] = fmaf(g_acc[i], ksc, h_acc[i]);
                }
                if (w_d != h64) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) smPS.S_half[w_k][i * 2 + half][l16] = h_acc[i];
                }
                s503_lds_barrier();
                if (w_d == h64) {
#pragma unroll
                    for (int i = 0; i < 8; ++i) s_acc[i] = h_acc[i] + smPS.S_half[w_k][i * 2 + half][l16];
                }
                s503_lds_barrier();
            }
        } else {
            const int cell_k = k_valid ? smCell[k_j] : 0;
            const __half* kr = k_valid ? (A.kc + (fp16_kv_off + (size_t)cell_k) * KHD) : nullptr;
#pragma unroll 1
            for (int kg = 0; kg < 16; ++kg) {
                const int swz_lo = ((2 * kg) ^ (l16 & 7)) << 3;
                const int swz_hi = ((2 * kg + 1) ^ (l16 & 7)) << 3;
                const v16f16 aq = s503_u4x2_frag(
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_lo]),
                    *reinterpret_cast<const uint4*>(&smQ[l16][swz_hi]));
                v16f16 bk = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                if (k_valid) {
                    const uint4 lo = *reinterpret_cast<const uint4*>(kr + kg * 16);
                    const uint4 hi = *reinterpret_cast<const uint4*>(kr + kg * 16 + 8);
                    bk = s503_u4x2_frag(lo, hi);
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, s_acc);
            }
        }

        // ---- Step 2: 2-Barrier Race-Free 128-Key Online Softmax ----
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = i * 2 + half;
            const bool active = (row < KGR) || has_b;
            const uint8_t qbit = (row < KGR) ? 1u : 2u;
            const float sc = (active && k_valid && ((fl_k & qbit) != 0)) ? (s_acc[i] * 0.0625f) : -1e30f;
            s_acc[i] = sc;
            float rmax = sc;
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
            if (l16 == 0) smR.red.wmax[wid][row] = rmax;
        }
        s503_lds_barrier();

        if (tid < 16) {
            float tmax = fmaxf(fmaxf(fmaxf(smR.red.wmax[0][tid], smR.red.wmax[1][tid]),
                                     fmaxf(smR.red.wmax[2][tid], smR.red.wmax[3][tid])),
                               fmaxf(fmaxf(smR.red.wmax[4][tid], smR.red.wmax[5][tid]),
                                     fmaxf(smR.red.wmax[6][tid], smR.red.wmax[7][tid])));
            const float mold = sm_m[tid];
            const float mnew = fmaxf(mold, tmax);
            sm_mnew[tid] = mnew;
            sm_alpha[tid] = ((tid < KGR) || has_b) ? __expf(mold - mnew) : 0.0f;
        }
        s503_lds_barrier();

#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int row = i * 2 + half;
            const float mnew = sm_mnew[row];
            const float e = (s_acc[i] > -1e29f) ? __expf(s_acc[i] - mnew) : 0.0f;
            smPS.P[wid][row][l16] = (_Float16)e;
            float rsum = e;
            rsum += __shfl_xor(rsum, 8, 32);
            rsum += __shfl_xor(rsum, 4, 32);
            rsum += __shfl_xor(rsum, 2, 32);
            rsum += __shfl_xor(rsum, 1, 32);
            if (l16 == 0) smR.red.wsum[wid][row] = rsum;
        }
        if (t0 > 0) {
#pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
#pragma unroll
                for (int i = 0; i < 8; ++i) accO[dt][i] *= sm_alpha[i * 2 + half];
            }
        }
        s503_lds_barrier();

        if (tid < 16) {
            const float tsum = ((smR.red.wsum[0][tid] + smR.red.wsum[1][tid]) +
                                (smR.red.wsum[2][tid] + smR.red.wsum[3][tid])) +
                               ((smR.red.wsum[4][tid] + smR.red.wsum[5][tid]) +
                                (smR.red.wsum[6][tid] + smR.red.wsum[7][tid]));
            sm_m[tid] = sm_mnew[tid];
            sm_l[tid] = sm_l[tid] * sm_alpha[tid] + tsum;
        }

        // ---- Step 3: Ping-Pong Double-Buffered XOR smKV.V[2] P @ V (ONLY 8 barriers / 128 keys!) ----
        if (nsub > 0) {
            uint4 v_raw;
            float v_sc;
            const bool ok0 = (ld_j < cnt128);
            fetch_v_raw(ok0 ? smCell[ld_j] : 0, ok0, v_raw, v_sc);
            store_v_to_sm(0, ok0 ? smCell[ld_j] : 0, ok0, v_raw, v_sc);
            if (nsub > 1) {
                const int idx1 = 16 + ld_j;
                const bool ok1 = (idx1 < cnt128);
                fetch_v_raw(ok1 ? smCell[idx1] : 0, ok1, v_raw, v_sc);
            }
            s503_lds_barrier();

            for (int s = 0; s < nsub; ++s) {
                const int cur = s & 1;
                const int nxt = cur ^ 1;
                const v16f16 ap  = s503_ld_frag(&smPS.P[s][l16][0]);
                const v16f16 bv0 = ld_v_frag(cur, wid * 2 + 0);
                const v16f16 bv1 = ld_v_frag(cur, wid * 2 + 1);
                accO[0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv0, accO[0]);
                accO[1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv1, accO[1]);
                if (s + 1 < nsub) {
                    const int cur_nxt = (s + 1) * 16 + ld_j;
                    const bool ok_nxt = (cur_nxt < cnt128);
                    store_v_to_sm(nxt, ok_nxt ? smCell[cur_nxt] : 0, ok_nxt, v_raw, v_sc);
                    if (s + 2 < nsub) {
                        const int idx2 = (s + 2) * 16 + ld_j;
                        const bool ok2 = (idx2 < cnt128);
                        fetch_v_raw(ok2 ? smCell[idx2] : 0, ok2, v_raw, v_sc);
                    }
                    s503_lds_barrier();
                }
            }
        }
        if (t0 + 128 < n) s503_lds_barrier();
    }

    // Fused Epilogue: (accO / sm_l) * sigm(gate) -> out (+ optional xh)
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int col_d = wid * 32 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = i * 2 + half;
            if (h < KGR) {
                const float l = sm_l[h];
                const float g = qA[(size_t)h * 512u + KHD + col_d];
                const float val = (l > 0.0f ? (accO[dt][i] / l) : 0.0f) * s503_sigm(g);
                const int64_t oidx = (int64_t)qa * KOW + (size_t)(kvh * KGR + h) * KHD + col_d;
                out[oidx] = val;
                if (xh) xh[oidx] = __float2half_rn(val);
            } else if (has_b) {
                const int hb = h - KGR;
                const float l = sm_l[h];
                const float g = qB[(size_t)hb * 512u + KHD + col_d];
                const float val = (l > 0.0f ? (accO[dt][i] / l) : 0.0f) * s503_sigm(g);
                const int64_t oidx = (int64_t)qb * KOW + (size_t)(kvh * KGR + hb) * KHD + col_d;
                out[oidx] = val;
                if (xh) xh[oidx] = __float2half_rn(val);
            }
        }
    }
}

// ============================================================================
// 2A-QFN. GQA-12 INT8 Pair WMMA FlashAttention (`k_s503_qsa_pair_wmma_gqa12`)
//     2 query tokens x 12 heads = 24 rows, BKV=64, 8 warps = 2 m_passes x 4 k_chunks (0 S_half!).
//     Disjoint-lifetime LDS: smQ[24][256] (12,288) + smKV (16,384) + smPS (3,072) + meta (512)
//     = 32,256 B <= 32,768 B (2 WGs/CU guaranteed!), separate wmax/wsum (§3.16), double-buffered V,
//     and strict Check-A clamping/zeroing of WMMA rows 12..15 on both Q@K^T and P@V passes!
// ============================================================================
template <int KHD, int KQW, int KOW, int KIDXW, int KMAXPOS, typename ArgsT>
__global__ void __launch_bounds__(256, 2)
k_s503_qsa_pair_wmma_gqa12(const ArgsT A, const float* __restrict__ qf,
                           const int* __restrict__ uid, const uint8_t* __restrict__ ufl,
                           const int* __restrict__ un, int pos0, int nt,
                           float* __restrict__ out, __half* __restrict__ xh) {
    static_assert(KHD == 256, "k_s503_qsa_pair_wmma_gqa12 expects KHD=256");
    constexpr int KGR = 12;

    const int pi  = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int qa  = 2 * pi;
    if (qa >= nt) return;
    const int qb  = qa + 1;
    const bool has_b = (qb < nt);

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid >> 2;   // 0..1 (query A vs query B)
    const int w_k  = wid & 3;    // 0..3 (key sub-tile of 16 within BKV=64)

    const int pos_a = pos0 + qa;
    const int pos_b = has_b ? (pos0 + qb) : pos_a;
    const int un_v  = un ? un[pi] : -1;
    const bool use_union = (un_v >= 0);
    const int n = use_union ? un_v : (pos_b + 1);
    const int*     U = use_union ? (uid + (int64_t)pi * (2 * KIDXW)) : nullptr;
    const uint8_t* F = use_union ? (ufl + (int64_t)pi * (2 * KIDXW)) : nullptr;

    // Exact 32,256 B LDS (<= 32,768 B -> 2 WGs/CU!)
    __shared__ __align__(16) _Float16 smQ[24][256];       // 12,288 B (XOR-swizzled u4 by row & 7)
    __shared__ union {
        __align__(16) uint8_t  K_i8[64][256];             // 16,384 B (Step 1: 64 keys x 256B INT8, XOR u4)
        struct {
            float xfer[4][2][12][16];                     //  6,144 B (Step 1b: half-K cross-warp merge)
            float wmax[2][4][12];                         //    384 B (Step 2: separate from wsum!)
            float wsum[2][4][12];                         //    384 B
            float mnew[24];                               //     96 B
            float alpha[24];                              //     96 B
        } soft;                                           //  7,104 B <= 16,384 B (0 extra LDS!)
        __align__(16) _Float16 V[2][16][256];             // 16,384 B (Step 3: double-buffered XOR V)
    } smKV;                                               // 16,384 B
    __shared__ union {
        float    K_sc[64][4];                             //  1,024 B (Step 1: 4 INT8 scales/key)
        __align__(16) _Float16 P[4][24][16];              //  3,072 B (Step 2/3: 4x24x16 FP16 probs)
    } smPS;                                               //  3,072 B
    __shared__ float   sm_m[24];                          //     96 B
    __shared__ float   sm_l[24];                          //     96 B
    __shared__ int     smCell[64];                        //    256 B
    __shared__ uint8_t smFl[64];                          //     64 B

    const float* qA = qf + (int64_t)qa * KQW + (size_t)(kvh * KGR) * 512u;
    const float* qB = has_b ? (qf + (int64_t)qb * KQW + (size_t)(kvh * KGR) * 512u) : nullptr;
    const int q_u4 = tid >> 3;                            // 0..31
    const int q_in = tid & 7;                             // 0..7
#pragma unroll
    for (int h = 0; h < KGR; ++h) {
        const int swz_a = ((q_u4 ^ (h & 7)) << 3) | q_in;
        const float va = qA[(size_t)h * 512u + tid];
        smQ[h][swz_a] = (_Float16)fmaxf(-65000.f, fminf(65000.f, va));
        const int rb = KGR + h;
        const int swz_b = ((q_u4 ^ (rb & 7)) << 3) | q_in;
        if (has_b) {
            const float vb = qB[(size_t)h * 512u + tid];
            smQ[rb][swz_b] = (_Float16)fmaxf(-65000.f, fminf(65000.f, vb));
        } else {
            smQ[rb][swz_b] = (_Float16)0.0f;
        }
    }
    if (tid < 24) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
    }

    v8f32 accO[2][2] = {
        {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}},
        {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}, {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}}
    };

    const int ld_j  = tid >> 4;                   // 0..15 key within 16-key sub-tile
    const int ld_g  = tid & 15;                   // 0..15 dim-group of 16 elems
    const int ld_d0 = ld_g * 16;
    const int ld_sg = ld_g >> 2;                  // 0..3 INT8 scale group
    const int v_u4  = ld_g * 2 + (ld_j >> 3);     // 0..31 uint4 index along smKV.V row
    const int v_in  = ld_j & 7;                   // 0..7 half within uint4
    const int r_loc = w_k * 16 + l16;             // 0..63 key index for Step 1 & Step 2

    auto fetch_v_raw = [&](int cell, bool valid, uint4& raw, float& sc) {
        raw = make_uint4(0, 0, 0, 0);
        sc = 0.0f;
        if (!valid) return;
        raw = *reinterpret_cast<const uint4*>(gx::tp2::kv8_v(A, cell, kvh) + ld_d0);
        sc  = gx::tp2::kv8_vs(A, cell, ld_sg, kvh);
    };

    const int v_in_ev = ld_j & 6;  // 0, 2, 4, 6 (4-byte aligned pair for keys 2*w & 2*w+1!)
    auto store_v_to_sm = [&](int buf, bool valid, uint4 raw, float sc) {
        // §50.5 Lever 4: Warp-paired half2 ds_store_b32 with staggered dk_hi = (i^1)+8 -> 4x fewer LDS cycles, 0-ULP!
        const v16f16 rv = s503_unpack_i8_raw_u4(valid ? raw : make_uint4(0u, 0u, 0u, 0u));
        const _Float16 hsc = valid ? (_Float16)sc : (_Float16)0.0f;
        auto h16_u = [](_Float16 x) -> uint32_t {
            uint16_t u = 0;
            __builtin_memcpy(&u, &x, 2);
            return (uint32_t)u;
        };
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int dk_a = i;
            const int dk_b = (i ^ 1) + 8;
            const uint32_t va = h16_u(rv[dk_a] * hsc);
            const uint32_t vb = h16_u(rv[dk_b] * hsc);
            const uint32_t send = (half == 0) ? vb : va;
            const uint32_t peer = __shfl_xor(send, 16, 32);
            const int dk_out = (half == 0) ? dk_a : dk_b;
            const uint32_t pair32 = (half == 0) ? (va | (peer << 16)) : (peer | (vb << 16));
            const int swz_u4 = v_u4 ^ (dk_out & 7);
            *reinterpret_cast<uint32_t*>(&smKV.V[buf][dk_out][(swz_u4 << 3) | v_in_ev]) = pair32;
        }
    };

    auto ld_v_frag = [&](int buf, int g) -> v16f16 {
        const int swz_lo = ((g * 2) ^ (l16 & 7)) << 3;
        const int swz_hi = ((g * 2 + 1) ^ (l16 & 7)) << 3;
        return s503_u4x2_frag(
            *reinterpret_cast<const uint4*>(&smKV.V[buf][l16][swz_lo]),
            *reinterpret_cast<const uint4*>(&smKV.V[buf][l16][swz_hi]));
    };

    __syncthreads();  // smQ & sm_m/l ready

    for (int t0 = 0; t0 < n; t0 += 64) {
        const int cnt64 = min(64, n - t0);
        const int nsub  = (cnt64 + 15) >> 4;
        if (tid < cnt64) {
            const int idx = t0 + tid;
            if (use_union) {
                smCell[tid] = U[idx];
                smFl[tid]   = F[idx];
            } else {
                smCell[tid] = idx;
                smFl[tid]   = (uint8_t)((idx <= pos_a ? 1u : 0u) | (has_b && idx <= pos_b ? 2u : 0u));
            }
        }
        s503_lds_barrier();

        // ---- Step 1: 64-Key Coalesced Raw-LDS K_i8 + Full-256D WMMA Q@K^T (0 S_half!) ----
#pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            const int r = sub * 16 + ld_j;
            const int swz_g = ld_g ^ (r & 7);
            uint4 qv = make_uint4(0, 0, 0, 0);
            if (r < cnt64) {
                qv = *reinterpret_cast<const uint4*>(gx::tp2::kv8_k(A, smCell[r], kvh) + ld_d0);
            }
            *reinterpret_cast<uint4*>(&smKV.K_i8[r][swz_g * 16]) = qv;
        }
        {
            const int r  = tid >> 2;
            const int sg = tid & 3;
            smPS.K_sc[r][sg] = (r < cnt64) ? gx::tp2::kv8_ks(A, smCell[r], sg, kvh) : 0.0f;
        }
        s503_lds_barrier();

        const bool k_valid = (r_loc < cnt64);
        const uint8_t fl_k = k_valid ? smFl[r_loc] : 0u;
        const bool m_active = (w_m == 0) || has_b;
        v8f32 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        {
            // §50.5 Wave 2b: Split K-dim across w_d=w_m (0->sg 0..1, 1->sg 2..3) and reuse EVERY
            // unpacked K fragment across BOTH query A & query B (2x fewer K unpacks & smKV.K_i8 reads!).
            const int q_ra = (l16 < KGR) ? l16 : 0;
            const int q_rb = (l16 < KGR) ? (KGR + l16) : 0;
            const int q_swa = q_ra & 7;
            const int q_swb = q_rb & 7;
            const int sg0 = w_m * 2;
            float sa[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            float sb[6] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll 1
            for (int sg_loc = 0; sg_loc < 2; ++sg_loc) {
                const int sg = sg0 + sg_loc;
                const float ksc = k_valid ? smPS.K_sc[r_loc][sg] : 0.0f;
                v8f32 ga = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                v8f32 gb = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    const int kg = sg * 4 + sub;
                    const int swz_kg = kg ^ (r_loc & 7);
                    const uint4 raw_k = *reinterpret_cast<const uint4*>(&smKV.K_i8[r_loc][swz_kg * 16]);
                    const v16f16 bk = s503_unpack_i8_raw_u4(raw_k);
                    const v16f16 aqa = s503_u4x2_frag(
                        *reinterpret_cast<const uint4*>(&smQ[q_ra][((2 * kg) ^ q_swa) << 3]),
                        *reinterpret_cast<const uint4*>(&smQ[q_ra][((2 * kg + 1) ^ q_swa) << 3]));
                    ga = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aqa, bk, ga);
                    if (has_b) {
                        const v16f16 aqb = s503_u4x2_frag(
                            *reinterpret_cast<const uint4*>(&smQ[q_rb][((2 * kg) ^ q_swb) << 3]),
                            *reinterpret_cast<const uint4*>(&smQ[q_rb][((2 * kg + 1) ^ q_swb) << 3]));
                        gb = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aqb, bk, gb);
                    }
                }
#pragma unroll
                for (int i = 0; i < 6; ++i) {
                    sa[i] = fmaf(ga[i], ksc, sa[i]);
                    if (has_b) sb[i] = fmaf(gb[i], ksc, sb[i]);
                }
            }
            // smKV.K_i8 & smPS.K_sc now dead -> merge half-K sums via disjoint smKV.soft.xfer!
            s503_lds_barrier();
#pragma unroll
            for (int i = 0; i < 6; ++i) {
                const int h = i * 2 + half;
                smKV.soft.xfer[w_k][w_m][h][l16] = (w_m == 0) ? sb[i] : sa[i];
            }
            s503_lds_barrier();
            if (m_active) {
#pragma unroll
                for (int i = 0; i < 6; ++i) {
                    const int h = i * 2 + half;
                    const float peer = smKV.soft.xfer[w_k][w_m ^ 1][h][l16];
                    s_acc[i] = (w_m == 0) ? (sa[i] + peer) : (peer + sb[i]);
                }
            }
        }

        // ---- Step 2: Race-Free 64-Key Online Softmax (separate wmax & wsum per §3.16) ----
        const uint8_t qbit = (w_m == 0) ? 1u : 2u;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int h = i * 2 + half;  // 0..11
            const float sc = (m_active && k_valid && ((fl_k & qbit) != 0)) ? (s_acc[i] * 0.0625f) : -1e30f;
            s_acc[i] = sc;
            float rmax = sc;
            rmax = fmaxf(rmax, __shfl_xor(rmax, 8, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 4, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 2, 32));
            rmax = fmaxf(rmax, __shfl_xor(rmax, 1, 32));
            if (l16 == 0) smKV.soft.wmax[w_m][w_k][h] = rmax;
        }
        s503_lds_barrier();

        if (tid < 24) {
            const int mp = (tid >= KGR) ? 1 : 0;
            const int h  = tid - mp * KGR;
            const float tmax = fmaxf(fmaxf(smKV.soft.wmax[mp][0][h], smKV.soft.wmax[mp][1][h]),
                                     fmaxf(smKV.soft.wmax[mp][2][h], smKV.soft.wmax[mp][3][h]));
            const float mold = sm_m[tid];
            const float mnew = fmaxf(mold, tmax);
            smKV.soft.mnew[tid]  = mnew;
            smKV.soft.alpha[tid] = ((mp == 0) || has_b) ? __expf(mold - mnew) : 0.0f;
        }
        s503_lds_barrier();

#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int h = i * 2 + half;
            const int row24 = w_m * KGR + h;
            const float mnew = smKV.soft.mnew[row24];
            const float e = (s_acc[i] > -1e29f) ? __expf(s_acc[i] - mnew) : 0.0f;
            smPS.P[w_k][row24][l16] = (_Float16)e;
            float rsum = e;
            rsum += __shfl_xor(rsum, 8, 32);
            rsum += __shfl_xor(rsum, 4, 32);
            rsum += __shfl_xor(rsum, 2, 32);
            rsum += __shfl_xor(rsum, 1, 32);
            if (l16 == 0) smKV.soft.wsum[w_m][w_k][h] = rsum;
        }
        if (t0 > 0) {
#pragma unroll
            for (int mp = 0; mp < 2; ++mp) {
#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
#pragma unroll
                    for (int i = 0; i < 6; ++i) {
                        accO[mp][dt][i] *= smKV.soft.alpha[mp * KGR + i * 2 + half];
                    }
                }
            }
        }
        s503_lds_barrier();

        if (tid < 24) {
            const int mp = (tid >= KGR) ? 1 : 0;
            const int h  = tid - mp * KGR;
            const float tsum = (smKV.soft.wsum[mp][0][h] + smKV.soft.wsum[mp][1][h]) +
                               (smKV.soft.wsum[mp][2][h] + smKV.soft.wsum[mp][3][h]);
            sm_m[tid] = smKV.soft.mnew[tid];
            sm_l[tid] = sm_l[tid] * smKV.soft.alpha[tid] + tsum;
        }
        // Overlap sub-0 global V fetch with Step 2's final LDS barrier (does not touch smKV!)
        uint4 v_raw0;
        float v_sc0;
        const bool ok0 = (nsub > 0) && (ld_j < cnt64);
        if (nsub > 0) fetch_v_raw(ok0 ? smCell[ld_j] : 0, ok0, v_raw0, v_sc0);
        // Barrier required before Step 3 writes smKV.V (shares smKV union with smKV.soft!)
        s503_lds_barrier();

        // ---- Step 3: Double-Buffered Ping-Pong XOR smKV.V[2] P @ V (Check A clamped!) ----
        if (nsub > 0) {
            uint4 v_raw = v_raw0;
            float v_sc  = v_sc0;
            store_v_to_sm(0, ok0, v_raw, v_sc);
            if (nsub > 1) {
                const int idx1 = 16 + ld_j;
                const bool ok1 = (idx1 < cnt64);
                fetch_v_raw(ok1 ? smCell[idx1] : 0, ok1, v_raw, v_sc);
            }
            s503_lds_barrier();

            for (int s = 0; s < nsub; ++s) {
                const int cur = s & 1;
                const int nxt = cur ^ 1;
                const v16f16 bv0 = ld_v_frag(cur, wid * 2 + 0);
                const v16f16 bv1 = ld_v_frag(cur, wid * 2 + 1);
                // Check A (Critical): clamp rows l16 >= 12 to valid row 0 on BOTH mp=0 and mp=1!
                const int p_r0 = (l16 < KGR) ? l16 : 0;
                const v16f16 ap0 = s503_ld_frag(&smPS.P[s][p_r0][0]);
                accO[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap0, bv0, accO[0][0]);
                accO[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap0, bv1, accO[0][1]);
                if (has_b) {
                    const int p_r1 = (l16 < KGR) ? (KGR + l16) : 0;
                    const v16f16 ap1 = s503_ld_frag(&smPS.P[s][p_r1][0]);
                    accO[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap1, bv0, accO[1][0]);
                    accO[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap1, bv1, accO[1][1]);
                }
                if (s + 1 < nsub) {
                    const int cur_nxt = (s + 1) * 16 + ld_j;
                    const bool ok_nxt = (cur_nxt < cnt64);
                    store_v_to_sm(nxt, ok_nxt, v_raw, v_sc);
                    if (s + 2 < nsub) {
                        const int idx2 = (s + 2) * 16 + ld_j;
                        const bool ok2 = (idx2 < cnt64);
                        fetch_v_raw(ok2 ? smCell[idx2] : 0, ok2, v_raw, v_sc);
                    }
                    s503_lds_barrier();
                }
            }
        }
        if (t0 + 64 < n) s503_lds_barrier();
    }

    // Fused Epilogue: (accO / sm_l) * sigm(gate) -> out (+ optional xh)
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int col_d = wid * 32 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 6; ++i) {
            const int h = i * 2 + half;  // 0..11
            const float la = sm_l[h];
            const float ga = qA[(size_t)h * 512u + KHD + col_d];
            const float val_a = (la > 0.0f ? (accO[0][dt][i] / la) : 0.0f) * s503_sigm(ga);
            const int64_t oidx_a = (int64_t)qa * KOW + (size_t)(kvh * KGR + h) * KHD + col_d;
            out[oidx_a] = val_a;
            if (xh) xh[oidx_a] = __float2half_rn(val_a);
            if (has_b) {
                const float lb = sm_l[KGR + h];
                const float gb = qB[(size_t)h * 512u + KHD + col_d];
                const float val_b = (lb > 0.0f ? (accO[1][dt][i] / lb) : 0.0f) * s503_sigm(gb);
                const int64_t oidx_b = (int64_t)qb * KOW + (size_t)(kvh * KGR + h) * KHD + col_d;
                out[oidx_b] = val_b;
                if (xh) xh[oidx_b] = __float2half_rn(val_b);
            }
        }
    }
}

// ============================================================================
// 2B. 4-Query Quad Union (`k_s503_pa_union4`) + Quad QSA WMMA (`k_s503_qsa_quad_wmma`)
//     4 consecutive queries = 32 WMMA rows -> halves KV DRAM fetches vs 2-query pair!
//     Zero extra VRAM: reuses `pair_uid/ufl/un` (`((nt+3)/4) * (4*KIDXW) == nt * KIDXW`).
//     Overflow-proof: caps union at 6144 (< 75% load in H=8192); on synthetic disjoint overflow
//     sets `un[qi] = -2` and `k_s503_qsa_quad_wmma` handles each query's exact `sel[]` in-place!
//     LDS: 16,384 (XOR smQ) + 8,192 (XOR smV) + 6,144 (smP) + 1,728 (meta) = 32,448 B -> 2 WGs/CU!
// ============================================================================
template <int KIDXW>
__global__ void __launch_bounds__(256, 1)
k_s503_pa_union4(const int* __restrict__ sel, const int* __restrict__ nsel,
                 int pos0, int nt, int* __restrict__ uid, uint8_t* __restrict__ ufl,
                 int* __restrict__ un) {
    constexpr int H = 8192;
    constexpr int HMASK = H - 1;
    constexpr int kMaxUnion = 6144;
    __shared__ uint32_t smKey[H];    // 32 KB
    __shared__ uint16_t smIdx[H];    // 16 KB
    __shared__ int      smWarpCnt[8];

    const int qi = (int)blockIdx.x;
    const int q0 = 4 * qi;
    if (q0 >= nt) return;
    const int q_cnt = min(4, nt - q0);
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const uint32_t lane_mask = (lane == 0) ? 0u : ((1u << lane) - 1u);

    int raw_n[4] = {0, 0, 0, 0};
    bool any_sp = false;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        if (k < q_cnt && nsel) raw_n[k] = nsel[q0 + k];
        if (raw_n[k] > 0) any_sp = true;
    }
    if (!any_sp) {
        if (tid == 0) un[qi] = -1;
        return;
    }

    int*     U = uid + (int64_t)qi * (4 * KIDXW);
    uint8_t* F = ufl + (int64_t)qi * (4 * KIDXW);

    for (int i = tid; i < H; i += 256) smKey[i] = 0xFFFFFFFFu;
    __syncthreads();

    auto hash32 = [](uint32_t x) -> uint32_t {
        x ^= x >> 16;
        x *= 0x7feb352du;
        x ^= x >> 15;
        return x;
    };

    const bool sp0 = (raw_n[0] > 0);
    const int n0 = sp0 ? raw_n[0] : (pos0 + q0 + 1);
    if (n0 > kMaxUnion) {
        if (tid == 0) un[qi] = -2;
        return;
    }
    const int* A0 = sel ? (sel + (int64_t)q0 * KIDXW) : nullptr;
    for (int i = tid; i < n0; i += 256) {
        const uint32_t c = (uint32_t)(sp0 ? A0[i] : i);
        U[i] = (int)c;
        F[i] = 1u;
        uint32_t slot = hash32(c) & HMASK;
        while (true) {
            const uint32_t prev = atomicCAS(&smKey[slot], 0xFFFFFFFFu, c);
            if (prev == 0xFFFFFFFFu || prev == c) {
                smIdx[slot] = (uint16_t)i;
                break;
            }
            slot = (slot + 1u) & HMASK;
        }
    }
    __syncthreads();

    int cur_tot = n0;
    for (int k = 1; k < q_cnt; ++k) {
        const bool spk = (raw_n[k] > 0);
        const int nk = spk ? raw_n[k] : (pos0 + q0 + k + 1);
        const int* Ak = sel ? (sel + (int64_t)(q0 + k) * KIDXW) : nullptr;
        const uint8_t bit = (uint8_t)(1u << k);
        for (int j0 = 0; j0 < nk; j0 += 256) {
            const int j = j0 + tid;
            int is_miss = 0;
            uint32_t c = 0u;
            if (j < nk) {
                c = (uint32_t)(spk ? Ak[j] : j);
                uint32_t slot = hash32(c) & HMASK;
                int found = -1;
                while (true) {
                    const uint32_t kv = smKey[slot];
                    if (kv == c) { found = (int)smIdx[slot]; break; }
                    if (kv == 0xFFFFFFFFu) break;
                    slot = (slot + 1u) & HMASK;
                }
                if (found >= 0) {
                    F[found] |= bit;
                } else {
                    is_miss = 1;
                }
            }
            const uint32_t bm = (uint32_t)__ballot(is_miss);
            const int w_off = __popc(bm & lane_mask);
            if (lane == 0) smWarpCnt[wid] = __popc(bm);
            __syncthreads();
            int strip_off = 0, strip_tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                if (w < wid) strip_off += smWarpCnt[w];
                strip_tot += smWarpCnt[w];
            }
            if (cur_tot + strip_tot > kMaxUnion) {
                if (tid == 0) un[qi] = -2;
                return;
            }
            if (is_miss) {
                const int ex = cur_tot + strip_off + w_off;
                U[ex] = (int)c;
                F[ex] = bit;
                uint32_t slot = hash32(c) & HMASK;
                while (true) {
                    const uint32_t prev = atomicCAS(&smKey[slot], 0xFFFFFFFFu, c);
                    if (prev == 0xFFFFFFFFu || prev == c) {
                        smIdx[slot] = (uint16_t)ex;
                        break;
                    }
                    slot = (slot + 1u) & HMASK;
                }
            }
            cur_tot += strip_tot;
            __syncthreads();
        }
    }
    if (tid == 0) un[qi] = cur_tot;
}

template <int KGR, int KHD, int KQW, int KOW, int KIDXW, int KMAXPOS, typename ArgsT>
__global__ void __launch_bounds__(256, 2)
k_s503_qsa_quad_wmma(const ArgsT A, const float* __restrict__ qf,
                     const int* __restrict__ uid, const uint8_t* __restrict__ ufl,
                     const int* __restrict__ un,
                     const int* __restrict__ sel, const int* __restrict__ nsel,
                     int pos0, int nt,
                     float* __restrict__ out, __half* __restrict__ xh) {
    static_assert(KHD == 256 && KGR == 8, "k_s503_qsa_quad_wmma expects GQA-8, KHD=256");

    const int qi  = (int)blockIdx.x;
    const int kvh = (int)blockIdx.y;
    const int q0  = 4 * qi;
    if (q0 >= nt) return;
    const int q_cnt = min(4, nt - q0);

    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid >> 2;   // 0..1 (Q0..1 vs Q2..3)
    const int w_n  = wid & 3;    // 0..3 (4 x 16 = 64 keys)

    const int un_v = un ? un[qi] : -1;
    const bool overflow_fb = (un_v == -2);
    const bool use_union   = (un_v >= 0);
    const int*     U = use_union ? (uid + (int64_t)qi * (4 * KIDXW)) : nullptr;
    const uint8_t* F = use_union ? (ufl + (int64_t)qi * (4 * KIDXW)) : nullptr;

    // Exact 32,576 B LDS (<= 32,768 B) -> guaranteed 2 WGs/CU (16 waves/CU)!
    __shared__ __align__(16) _Float16 smQ[32][256];      // 16,384 B (XOR-swizzled u4, 0 conflicts!)
    __shared__ __align__(16) _Float16 smV[2][16][128];   //  8,192 B (XOR-swizzled u4, 0 conflicts!)
    __shared__ __align__(16) _Float16 smP[4][32][24];    //  6,144 B (stride 48B, 0 conflicts!)
    __shared__ float   sm_wmax[2][4][16];                //    512 B
    __shared__ float   sm_wsum[2][4][16];                //    512 B
    __shared__ float   sm_m[32];                         //    128 B
    __shared__ float   sm_mnew[32];                      //    128 B (race-free sm_m update)
    __shared__ float   sm_l[32];                         //    128 B
    __shared__ float   sm_alpha[32];                     //    128 B
    __shared__ int     smCell[64];                       //    256 B
    __shared__ uint8_t smFl[64];                         //     64 B

    const int q_u4 = tid >> 3;
    const int q_in = tid & 7;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float* qk = (k < q_cnt)
                              ? (qf + (int64_t)(q0 + k) * KQW + (size_t)(kvh * KGR) * 512u)
                              : nullptr;
#pragma unroll
        for (int h = 0; h < KGR; ++h) {
            const int r = k * KGR + h;
            const int swz_d = ((q_u4 ^ (r & 7)) << 3) | q_in;
            if (qk) {
                const float v = qk[(size_t)h * 512u + tid];
                smQ[r][swz_d] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v));
            } else {
                smQ[r][swz_d] = (_Float16)0.0f;
            }
        }
    }
    if (tid < 32) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 1.0f;
    }

    v8f32 accO[2][2];
#pragma unroll
    for (int qm = 0; qm < 2; ++qm)
#pragma unroll
        for (int dt = 0; dt < 2; ++dt)
            accO[qm][dt] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};

    const int ld_j  = tid >> 4;    // 0..15 key within 16-key sub-tile
    const int ld_g  = tid & 15;    // 0..15 dim-group
    const int ld_d0 = ld_g * 16;
    const int ld_sg = ld_g >> 2;
    const int v_hv  = ld_g >> 3;
    const int v_g8  = ld_g & 7;
    const int v_hj  = ld_j >> 3;
    const int v_j8  = ld_j & 7;
    const size_t fp16_kv_off = (size_t)gx::tp2::kv_fp16_head(A, kvh) * (size_t)KMAXPOS;

    auto fetch_v_raw = [&](int cell, bool valid, uint4& raw, float& sc) {
        raw = make_uint4(0, 0, 0, 0);
        sc = 0.0f;
        if (!valid) return;
        if (A.kv_i8) {
            if constexpr (gx::tp2::kAllowNvfp4Kv) {
                if (A.kv_i8 == 2) {
                    uint2 u2;
                    __builtin_memcpy(&u2, gx::tp2::kv8_v(A, cell, kvh) + ld_g * 8, 8);
                    raw.x = u2.x; raw.y = u2.y;
                    sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_vsp(A, cell, kvh), ld_g);
                    return;
                }
            }
            raw = *reinterpret_cast<const uint4*>(gx::tp2::kv8_v(A, cell, kvh) + ld_d0);
            sc  = gx::tp2::kv8_vs(A, cell, ld_sg, kvh);
        }
    };

    auto store_v_to_sm = [&](int cell, bool valid, uint4 raw, float sc) {
        if (!valid) {
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) {
                const int swz_u4 = (v_g8 * 2 + v_hj) ^ (dk & 7);
                smV[v_hv][dk][(swz_u4 << 3) | v_j8] = (_Float16)0.0f;
            }
            return;
        }
        _Float16 tmp[16];
        if (A.kv_i8) {
            if constexpr (gx::tp2::kAllowNvfp4Kv) {
                if (A.kv_i8 == 2) {
                    gx::tp2::kv4_unpack_g16(raw.x, raw.y, sc, tmp);
                } else {
                    const uint32_t w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
                    tmp[ 0] = (_Float16)(sc * (float)(int8_t)(w0 & 0xFFu));
                    tmp[ 1] = (_Float16)(sc * (float)(int8_t)((w0 >> 8) & 0xFFu));
                    tmp[ 2] = (_Float16)(sc * (float)(int8_t)((w0 >> 16) & 0xFFu));
                    tmp[ 3] = (_Float16)(sc * (float)(int8_t)((w0 >> 24) & 0xFFu));
                    tmp[ 4] = (_Float16)(sc * (float)(int8_t)(w1 & 0xFFu));
                    tmp[ 5] = (_Float16)(sc * (float)(int8_t)((w1 >> 8) & 0xFFu));
                    tmp[ 6] = (_Float16)(sc * (float)(int8_t)((w1 >> 16) & 0xFFu));
                    tmp[ 7] = (_Float16)(sc * (float)(int8_t)((w1 >> 24) & 0xFFu));
                    tmp[ 8] = (_Float16)(sc * (float)(int8_t)(w2 & 0xFFu));
                    tmp[ 9] = (_Float16)(sc * (float)(int8_t)((w2 >> 8) & 0xFFu));
                    tmp[10] = (_Float16)(sc * (float)(int8_t)((w2 >> 16) & 0xFFu));
                    tmp[11] = (_Float16)(sc * (float)(int8_t)((w2 >> 24) & 0xFFu));
                    tmp[12] = (_Float16)(sc * (float)(int8_t)(w3 & 0xFFu));
                    tmp[13] = (_Float16)(sc * (float)(int8_t)((w3 >> 8) & 0xFFu));
                    tmp[14] = (_Float16)(sc * (float)(int8_t)((w3 >> 16) & 0xFFu));
                    tmp[15] = (_Float16)(sc * (float)(int8_t)((w3 >> 24) & 0xFFu));
                }
            } else {
                const uint32_t w0 = raw.x, w1 = raw.y, w2 = raw.z, w3 = raw.w;
                tmp[ 0] = (_Float16)(sc * (float)(int8_t)(w0 & 0xFFu));
                tmp[ 1] = (_Float16)(sc * (float)(int8_t)((w0 >> 8) & 0xFFu));
                tmp[ 2] = (_Float16)(sc * (float)(int8_t)((w0 >> 16) & 0xFFu));
                tmp[ 3] = (_Float16)(sc * (float)(int8_t)((w0 >> 24) & 0xFFu));
                tmp[ 4] = (_Float16)(sc * (float)(int8_t)(w1 & 0xFFu));
                tmp[ 5] = (_Float16)(sc * (float)(int8_t)((w1 >> 8) & 0xFFu));
                tmp[ 6] = (_Float16)(sc * (float)(int8_t)((w1 >> 16) & 0xFFu));
                tmp[ 7] = (_Float16)(sc * (float)(int8_t)((w1 >> 24) & 0xFFu));
                tmp[ 8] = (_Float16)(sc * (float)(int8_t)(w2 & 0xFFu));
                tmp[ 9] = (_Float16)(sc * (float)(int8_t)((w2 >> 8) & 0xFFu));
                tmp[10] = (_Float16)(sc * (float)(int8_t)((w2 >> 16) & 0xFFu));
                tmp[11] = (_Float16)(sc * (float)(int8_t)((w2 >> 24) & 0xFFu));
                tmp[12] = (_Float16)(sc * (float)(int8_t)(w3 & 0xFFu));
                tmp[13] = (_Float16)(sc * (float)(int8_t)((w3 >> 8) & 0xFFu));
                tmp[14] = (_Float16)(sc * (float)(int8_t)((w3 >> 16) & 0xFFu));
                tmp[15] = (_Float16)(sc * (float)(int8_t)((w3 >> 24) & 0xFFu));
            }
        } else {
            const __half* vr = A.vc + (fp16_kv_off + (size_t)cell) * KHD + ld_d0;
            const uint4 lo = *reinterpret_cast<const uint4*>(vr);
            const uint4 hi = *reinterpret_cast<const uint4*>(vr + 8);
            const v16f16 vv = s503_u4x2_frag(lo, hi);
#pragma unroll
            for (int dk = 0; dk < 16; ++dk) tmp[dk] = vv[dk];
        }
#pragma unroll
        for (int dk = 0; dk < 16; ++dk) {
            const int swz_u4 = (v_g8 * 2 + v_hj) ^ (dk & 7);
            smV[v_hv][dk][(swz_u4 << 3) | v_j8] = tmp[dk];
        }
    };

    const int q_row = w_m * 16 + l16;
    const int k_j   = w_n * 16 + l16;
    const int v_rd_hv = wid >> 2;
    const int v_rd_g0 = (wid & 3) * 2;
    const int v_rd_g1 = v_rd_g0 + 1;

    __syncthreads();

    auto run_key_stream = [&](const int* cur_U, const uint8_t* cur_F, int cur_n,
                              bool dense_mode, uint8_t fixed_fl) {
        for (int t0 = 0; t0 < cur_n; t0 += 64) {
            const int cnt64 = min(64, cur_n - t0);
            if (tid < cnt64) {
                const int idx = t0 + tid;
                if (dense_mode) {
                    smCell[tid] = idx;
                    uint8_t fl = 0u;
                    if (idx <= pos0 + q0) fl |= 1u;
                    if (q_cnt > 1 && idx <= pos0 + q0 + 1) fl |= 2u;
                    if (q_cnt > 2 && idx <= pos0 + q0 + 2) fl |= 4u;
                    if (q_cnt > 3 && idx <= pos0 + q0 + 3) fl |= 8u;
                    smFl[tid] = fl;
                } else {
                    smCell[tid] = cur_U ? cur_U[idx] : idx;
                    smFl[tid]   = cur_F ? cur_F[idx] : fixed_fl;
                }
            }
            __syncthreads();

            const bool k_valid = (k_j < cnt64);
            const int cell_k = k_valid ? smCell[k_j] : 0;

            v8f32 s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            if (A.kv_i8) {
                const int8_t* kp = k_valid ? gx::tp2::kv8_k(A, cell_k, kvh) : nullptr;
                const uint4* kp4 = reinterpret_cast<const uint4*>(kp);
                if constexpr (gx::tp2::kAllowNvfp4Kv) {
                    if (A.kv_i8 == 2) {
                        const __half* ksp = k_valid ? gx::tp2::kv8_ksp(A, cell_k, kvh) : nullptr;
#pragma unroll 1
                        for (int kg = 0; kg < 16; ++kg) {
                            const int swz_lo = ((2 * kg) ^ (q_row & 7)) << 3;
                            const int swz_hi = ((2 * kg + 1) ^ (q_row & 7)) << 3;
                            const v16f16 aq = s503_u4x2_frag(
                                *reinterpret_cast<const uint4*>(&smQ[q_row][swz_lo]),
                                *reinterpret_cast<const uint4*>(&smQ[q_row][swz_hi]));
                            v16f16 bk = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                            float sc = 0.0f;
                            if (k_valid) {
                                uint2 u2;
                                __builtin_memcpy(&u2, kp + kg * 8, 8);
                                bk = s503_unpack_nvfp4_raw_u2(u2.x, u2.y);
                                sc = gx::tp2::kv4_eff_sc(ksp, kg);
                            }
                            v8f32 g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
                            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, g_acc);
#pragma unroll
                            for (int i = 0; i < 8; ++i) s_acc[i] = fmaf(g_acc[i], sc, s_acc[i]);
                        }
                    } else {
#pragma unroll 1
                        for (int g = 0; g < 4; ++g) {
                            const float sc = k_valid ? gx::tp2::kv8_ks(A, cell_k, g, kvh) : 0.0f;
                            v8f32 g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                            for (int j = 0; j < 4; ++j) {
                                const int kg = g * 4 + j;
                                const int swz_lo = ((2 * kg) ^ (q_row & 7)) << 3;
                                const int swz_hi = ((2 * kg + 1) ^ (q_row & 7)) << 3;
                                const v16f16 aq = s503_u4x2_frag(
                                    *reinterpret_cast<const uint4*>(&smQ[q_row][swz_lo]),
                                    *reinterpret_cast<const uint4*>(&smQ[q_row][swz_hi]));
                                v16f16 bk = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                                if (k_valid) bk = s503_unpack_i8_raw_u4(kp4[kg]);
                                g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, g_acc);
                            }
#pragma unroll
                            for (int i = 0; i < 8; ++i) s_acc[i] = fmaf(g_acc[i], sc, s_acc[i]);
                        }
                    }
                } else {
#pragma unroll 1
                    for (int g = 0; g < 4; ++g) {
                        const float sc = k_valid ? gx::tp2::kv8_ks(A, cell_k, g, kvh) : 0.0f;
                        v8f32 g_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
                        for (int j = 0; j < 4; ++j) {
                            const int kg = g * 4 + j;
                            const int swz_lo = ((2 * kg) ^ (q_row & 7)) << 3;
                            const int swz_hi = ((2 * kg + 1) ^ (q_row & 7)) << 3;
                            const v16f16 aq = s503_u4x2_frag(
                                *reinterpret_cast<const uint4*>(&smQ[q_row][swz_lo]),
                                *reinterpret_cast<const uint4*>(&smQ[q_row][swz_hi]));
                            v16f16 bk = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                            if (k_valid) bk = s503_unpack_i8_raw_u4(kp4[kg]);
                            g_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, g_acc);
                        }
#pragma unroll
                        for (int i = 0; i < 8; ++i) s_acc[i] = fmaf(g_acc[i], sc, s_acc[i]);
                    }
                }
            } else {
                const __half* kr = k_valid ? (A.kc + (fp16_kv_off + (size_t)cell_k) * KHD) : nullptr;
#pragma unroll
                for (int kg = 0; kg < 16; ++kg) {
                    const int swz_lo = ((2 * kg) ^ (q_row & 7)) << 3;
                    const int swz_hi = ((2 * kg + 1) ^ (q_row & 7)) << 3;
                    const v16f16 aq = s503_u4x2_frag(
                        *reinterpret_cast<const uint4*>(&smQ[q_row][swz_lo]),
                        *reinterpret_cast<const uint4*>(&smQ[q_row][swz_hi]));
                    v16f16 bk = {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
                    if (k_valid) {
                        const uint4 lo = *reinterpret_cast<const uint4*>(kr + kg * 16);
                        const uint4 hi = *reinterpret_cast<const uint4*>(kr + kg * 16 + 8);
                        bk = s503_u4x2_frag(lo, hi);
                    }
                    s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, s_acc);
                }
            }

            // Step 2: Masked online softmax across 64 keys (4-way warp reduction per w_m!)
            const uint8_t fl = k_valid ? smFl[k_j] : 0u;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = i * 2 + half;       // 0..15
                const int r = w_m * 16 + h;       // 0..31
                const int qi_loc = r >> 3;        // 0..3
                const bool active_row = (qi_loc < q_cnt);
                const uint8_t qbit = (uint8_t)(1u << qi_loc);
                const bool valid = active_row && k_valid && ((fl & qbit) != 0);
                const float sc = valid ? (s_acc[i] * 0.0625f) : -1e30f;
                s_acc[i] = sc;
                float wm = sc;
                wm = fmaxf(wm, __shfl_xor(wm, 8, 32));
                wm = fmaxf(wm, __shfl_xor(wm, 4, 32));
                wm = fmaxf(wm, __shfl_xor(wm, 2, 32));
                wm = fmaxf(wm, __shfl_xor(wm, 1, 32));
                if (l16 == 0) sm_wmax[w_m][w_n][h] = wm;
            }
            __syncthreads();

#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int h = i * 2 + half;
                const int r = w_m * 16 + h;
                const bool active_row = ((r >> 3) < q_cnt);
                float e = 0.0f;
                if (active_row) {
                    const float gmax = fmaxf(fmaxf(sm_wmax[w_m][0][h], sm_wmax[w_m][1][h]),
                                             fmaxf(sm_wmax[w_m][2][h], sm_wmax[w_m][3][h]));
                    const float mold = sm_m[r];
                    const float mnew = fmaxf(mold, gmax);
                    e = (s_acc[i] > -1e29f) ? __expf(s_acc[i] - mnew) : 0.0f;
                    if (w_n == 0 && l16 == 0) {
                        sm_alpha[r] = __expf(mold - mnew);
                        sm_mnew[r] = mnew;
                    }
                } else if (w_n == 0 && l16 == 0) {
                    sm_alpha[r] = 1.0f;
                    sm_mnew[r] = sm_m[r];
                }
                smP[w_n][r][l16] = (_Float16)e;
                float ws = e;
                ws += __shfl_xor(ws, 8, 32);
                ws += __shfl_xor(ws, 4, 32);
                ws += __shfl_xor(ws, 2, 32);
                ws += __shfl_xor(ws, 1, 32);
                if (l16 == 0) sm_wsum[w_m][w_n][h] = ws;
            }
            __syncthreads();

            if (tid < 32) {
                const int wm_t = tid >> 4;
                const int h_t  = tid & 15;
                const float tot = (sm_wsum[wm_t][0][h_t] + sm_wsum[wm_t][1][h_t]) +
                                  (sm_wsum[wm_t][2][h_t] + sm_wsum[wm_t][3][h_t]);
                sm_m[tid] = sm_mnew[tid];
                sm_l[tid] = sm_l[tid] * sm_alpha[tid] + tot;
            }
#pragma unroll
            for (int qm = 0; qm < 2; ++qm) {
#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        accO[qm][dt][i] *= sm_alpha[qm * 16 + i * 2 + half];
                }
            }

            // Step 3: Pipelined XOR-swizzled P @ V (4 WMMAs per barrier, bv0/bv1 reused 2x!)
            const int nsub = (cnt64 + 15) >> 4;
            uint4 v_raw;
            float v_sc;
            const bool v0_ok = (ld_j < cnt64);
            fetch_v_raw(v0_ok ? smCell[ld_j] : 0, v0_ok, v_raw, v_sc);

            for (int s = 0; s < nsub; ++s) {
                const int cur_idx = s * 16 + ld_j;
                const bool cur_ok = (cur_idx < cnt64);
                store_v_to_sm(cur_ok ? smCell[cur_idx] : 0, cur_ok, v_raw, v_sc);
                __syncthreads();

                if (s + 1 < nsub) {
                    const int nxt_idx = (s + 1) * 16 + ld_j;
                    const bool nxt_ok = (nxt_idx < cnt64);
                    fetch_v_raw(nxt_ok ? smCell[nxt_idx] : 0, nxt_ok, v_raw, v_sc);
                }

                const v16f16 ap0 = s503_ld_frag(&smP[s][l16][0]);
                const v16f16 ap1 = s503_ld_frag(&smP[s][16 + l16][0]);
                const v16f16 bv0 = s503_u4x2_frag(
                    *reinterpret_cast<const uint4*>(&smV[v_rd_hv][l16][((v_rd_g0 * 2 + 0) ^ (l16 & 7)) << 3]),
                    *reinterpret_cast<const uint4*>(&smV[v_rd_hv][l16][((v_rd_g0 * 2 + 1) ^ (l16 & 7)) << 3]));
                const v16f16 bv1 = s503_u4x2_frag(
                    *reinterpret_cast<const uint4*>(&smV[v_rd_hv][l16][((v_rd_g1 * 2 + 0) ^ (l16 & 7)) << 3]),
                    *reinterpret_cast<const uint4*>(&smV[v_rd_hv][l16][((v_rd_g1 * 2 + 1) ^ (l16 & 7)) << 3]));
                accO[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap0, bv0, accO[0][0]);
                accO[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap0, bv1, accO[0][1]);
                accO[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap1, bv0, accO[1][0]);
                accO[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap1, bv1, accO[1][1]);
                s503_lds_barrier();
            }
        }
    };

    if (overflow_fb) {
        // Rare synthetic disjoint-union fallback: process each query's own sel[] exactly
        for (int k = 0; k < q_cnt; ++k) {
            const int rn = nsel ? nsel[q0 + k] : 0;
            const bool sp = (rn > 0);
            const int kn = sp ? rn : (pos0 + q0 + k + 1);
            const int* ks = (sp && sel) ? (sel + (int64_t)(q0 + k) * KIDXW) : nullptr;
            run_key_stream(ks, nullptr, kn, false, (uint8_t)(1u << k));
        }
    } else if (use_union) {
        run_key_stream(U, F, un_v, false, 0u);
    } else {
        run_key_stream(nullptr, nullptr, pos0 + q0 + q_cnt, true, 0u);
    }

    // Fused Epilogue: (accO / sm_l) * sigm(gate) -> out (+ optional xh)
#pragma unroll
    for (int qm = 0; qm < 2; ++qm) {
#pragma unroll
        for (int dt = 0; dt < 2; ++dt) {
            const int col_d = wid * 32 + dt * 16 + l16;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int r = qm * 16 + i * 2 + half;
                const int qi_loc = r >> 3;
                if (qi_loc < q_cnt) {
                    const int h_loc = r & 7;
                    const int q_idx = q0 + qi_loc;
                    const float l = sm_l[r];
                    const float g = qf[(int64_t)q_idx * KQW + (size_t)(kvh * KGR + h_loc) * 512u + KHD + col_d];
                    const float val = (l > 0.0f ? (accO[qm][dt][i] / l) : 0.0f) * s503_sigm(g);
                    const int64_t oidx = (int64_t)q_idx * KOW + (size_t)(kvh * KGR + h_loc) * KHD + col_d;
                    out[oidx] = val;
                    if (xh) xh[oidx] = __float2half_rn(val);
                }
            }
        }
    }
}

// ============================================================================
// 3A. 0-ULP 2D Time+Channel Parallel Float4 GDN Conv1D (`K=4`)
//     Matches k_w6d3_gdn_conv32 0-ULP (exact w0*h0 + w1*h1 + w2*h2 + w3*x).
//     Grid: dim3(KQKV / 256, (C + TBLK - 1) / TBLK), Block: 64 threads (each float4 = 4 ch!)
//     Zero race on `st`: conv kernel reads `st` read-only; tiny 16-block `k_s503_gdn_conv32_st`
//     updates `st[0..2]` afterward in ~1.5 us.
// ============================================================================
template <int KQKV, int TBLK = 64>
__global__ void __launch_bounds__(64, 8)
k_s503_gdn_conv32_2d(const float* __restrict__ qkv,
                     const float* __restrict__ w,
                     const float* __restrict__ st,
                     float* __restrict__ y,
                     int C) {
    static_assert((KQKV & 3) == 0 && TBLK >= 4, "conv32_2d alignment");
    constexpr int Q4 = KQKV >> 2;
    const int c4 = (int)blockIdx.x * 64 + (int)threadIdx.x;
    if (c4 >= Q4) return;
    const int c0 = c4 << 2;
    const int t_start = (int)blockIdx.y * TBLK;
    if (t_start >= C) return;
    const int t_end = (t_start + TBLK < C) ? (t_start + TBLK) : C;

    const float4* qkv4 = reinterpret_cast<const float4*>(qkv);
    float4*       y4   = reinterpret_cast<float4*>(y);

    // Load 4 channels' conv weights (4 taps each)
    const float w0x = w[(size_t)(c0 + 0) * 4 + 0], w1x = w[(size_t)(c0 + 0) * 4 + 1],
                w2x = w[(size_t)(c0 + 0) * 4 + 2], w3x = w[(size_t)(c0 + 0) * 4 + 3];
    const float w0y = w[(size_t)(c0 + 1) * 4 + 0], w1y = w[(size_t)(c0 + 1) * 4 + 1],
                w2y = w[(size_t)(c0 + 1) * 4 + 2], w3y = w[(size_t)(c0 + 1) * 4 + 3];
    const float w0z = w[(size_t)(c0 + 2) * 4 + 0], w1z = w[(size_t)(c0 + 2) * 4 + 1],
                w2z = w[(size_t)(c0 + 2) * 4 + 2], w3z = w[(size_t)(c0 + 2) * 4 + 3];
    const float w0w = w[(size_t)(c0 + 3) * 4 + 0], w1w = w[(size_t)(c0 + 3) * 4 + 1],
                w2w = w[(size_t)(c0 + 3) * 4 + 2], w3w = w[(size_t)(c0 + 3) * 4 + 3];

    float4 h0, h1, h2;
    if (t_start == 0) {
        h0 = make_float4(st[(size_t)(c0 + 0) * 4 + 0], st[(size_t)(c0 + 1) * 4 + 0],
                         st[(size_t)(c0 + 2) * 4 + 0], st[(size_t)(c0 + 3) * 4 + 0]);
        h1 = make_float4(st[(size_t)(c0 + 0) * 4 + 1], st[(size_t)(c0 + 1) * 4 + 1],
                         st[(size_t)(c0 + 2) * 4 + 1], st[(size_t)(c0 + 3) * 4 + 1]);
        h2 = make_float4(st[(size_t)(c0 + 0) * 4 + 2], st[(size_t)(c0 + 1) * 4 + 2],
                         st[(size_t)(c0 + 2) * 4 + 2], st[(size_t)(c0 + 3) * 4 + 2]);
    } else {
        // t_start >= TBLK >= 4, so t_start - 3 >= 1 >= 0!
        h0 = qkv4[(int64_t)(t_start - 3) * Q4 + c4];
        h1 = qkv4[(int64_t)(t_start - 2) * Q4 + c4];
        h2 = qkv4[(int64_t)(t_start - 1) * Q4 + c4];
    }

#pragma unroll 4
    for (int t = t_start; t < t_end; ++t) {
        const float4 x = qkv4[(int64_t)t * Q4 + c4];
        const float sx = w0x * h0.x + w1x * h1.x + w2x * h2.x + w3x * x.x;
        const float sy = w0y * h0.y + w1y * h1.y + w2y * h2.y + w3y * x.y;
        const float sz = w0z * h0.z + w1z * h1.z + w2z * h2.z + w3z * x.z;
        const float sw = w0w * h0.w + w1w * h1.w + w2w * h2.w + w3w * x.w;
        h0 = h1; h1 = h2; h2 = x;
        y4[(int64_t)t * Q4 + c4] = make_float4(s503_silu(sx), s503_silu(sy), s503_silu(sz), s503_silu(sw));
    }
}

template <int KQKV>
__global__ void __launch_bounds__(256, 4)
k_s503_gdn_conv32_st(const float* __restrict__ qkv, float* __restrict__ st, int C) {
    const int c = (int)blockIdx.x * 256 + (int)threadIdx.x;
    if (c >= KQKV || C <= 0) return;
    float* h = st + (size_t)c * 4;
    if (C >= 3) {
        h[0] = qkv[(int64_t)(C - 3) * KQKV + c];
        h[1] = qkv[(int64_t)(C - 2) * KQKV + c];
        h[2] = qkv[(int64_t)(C - 1) * KQKV + c];
    } else if (C == 2) {
        h[0] = h[2];
        h[1] = qkv[(int64_t)0 * KQKV + c];
        h[2] = qkv[(int64_t)1 * KQKV + c];
    } else {
        h[0] = h[1];
        h[1] = h[2];
        h[2] = qkv[(int64_t)0 * KQKV + c];
    }
}

template <int KQKV>
static inline void launch_s503_gdn_conv32(const float* qkv, const float* w,
                                          float* st, float* y, int C, hipStream_t s) {
    constexpr int TBLK = 64;
    const dim3 grd((unsigned)((KQKV / 4 + 63) / 64), (unsigned)((C + TBLK - 1) / TBLK));
    k_s503_gdn_conv32_2d<KQKV, TBLK><<<grd, 64, 0, s>>>(qkv, w, st, y, C);
    k_s503_gdn_conv32_st<KQKV><<<(unsigned)((KQKV + 255) / 256), 256, 0, s>>>(qkv, st, C);
}

// ============================================================================
// 3B. GDN FlashQLA WMMA Prep (`k_s503_gdn_fql_prep`)
//     - Block-16 parallel exact FP32 inverse T = (I + A)^-1
//     - WMMA `W = smTh @ K_sc^T` and `U = smTh @ V_sc^T` (-39 ms vs scalar FP32!)
//     - Coalesced 4x uint4 `G.KdT` stores; 25.8 KB LDS -> 2 WGs/CU, 0 spills, template-gated!
// ============================================================================
template <int TAG = 0>
__global__ void __launch_bounds__(128, 3)
k_s503_gdn_fql_prep(const float* __restrict__ y,
                    const float* __restrict__ ab,
                    gx::gdn_fql::PfGdnFql G, int C, int nchunks) {
    using namespace gx::gdn_fql;
    const int c    = (int)blockIdx.x;
    const int lv   = (int)blockIdx.y;
    const int lqh  = lv % kQKH;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid & 1;
    const int w_n  = wid >> 1;

    const int t0 = c * 32;
    const int L  = (C - t0 < 32) ? (C - t0) : 32;

    // Pass 8 S1: exact 20,996 B LDS (<= 21,845 B -> 3 WGs/CU!) with XOR-swizzled [32][128]
    // and disjoint smU.{qh, T, kt_u4} lifetimes + s503_lds_barrier()!
    __shared__ __align__(16) _Float16 smKh[32][128]; // 8,192 B (XOR u4 by row & 7)
    __shared__ union {
        __align__(16) _Float16 qh[32][128];          // 8,192 B (live step 1 only)
        float T[32][33];                             // 4,224 B (live step 2 only, after qh dead)
        uint4 kt_u4[128][4];                         // 8,192 B (live step 3/4 only, after T -> smTh)
    } smU;                                           // 8,192 B
    __shared__ float smA[32][33];                    // 4,224 B (reused as smTh[32][40])
    __shared__ float smG[32];                        //   128 B
    __shared__ float smB[32];                        //   128 B
    __shared__ float smEg[32];                       //   128 B
    __shared__ float smVsc;                          //     4 B  -> 20,996 B total!

    auto swz128 = [](int r, int col) -> int {
        return (((col >> 3) ^ (r & 7)) << 3) | (col & 7);
    };

    for (int t = wid; t < 32; t += 4) {
        if (t < L) {
            const float* yt = y + (int64_t)(t0 + t) * kQkvW;
            const float* kt = yt + kKOff + (size_t)lqh * 128;
            const float k0 = kt[lane + 0], k1 = kt[lane + 32], k2 = kt[lane + 64], k3 = kt[lane + 96];
            const float kinv = rsqrtf(fql_warp_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + kEps);
            smKh[t][swz128(t, lane + 0)]  = (_Float16)(k0 * kinv);
            smKh[t][swz128(t, lane + 32)] = (_Float16)(k1 * kinv);
            smKh[t][swz128(t, lane + 64)] = (_Float16)(k2 * kinv);
            smKh[t][swz128(t, lane + 96)] = (_Float16)(k3 * kinv);

            const float* qt = yt + (size_t)lqh * 128;
            const float q0 = qt[lane + 0], q1 = qt[lane + 32], q2 = qt[lane + 64], q3 = qt[lane + 96];
            const float qinv = rsqrtf(fql_warp_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + kEps);
            smU.qh[t][swz128(t, lane + 0)]  = (_Float16)(q0 * qinv);
            smU.qh[t][swz128(t, lane + 32)] = (_Float16)(q1 * qinv);
            smU.qh[t][swz128(t, lane + 64)] = (_Float16)(q2 * qinv);
            smU.qh[t][swz128(t, lane + 96)] = (_Float16)(q3 * qinv);
        } else {
            smKh[t][swz128(t, lane + 0)]  = (_Float16)0.0f;
            smKh[t][swz128(t, lane + 32)] = (_Float16)0.0f;
            smKh[t][swz128(t, lane + 64)] = (_Float16)0.0f;
            smKh[t][swz128(t, lane + 96)] = (_Float16)0.0f;
            smU.qh[t][swz128(t, lane + 0)]  = (_Float16)0.0f;
            smU.qh[t][swz128(t, lane + 32)] = (_Float16)0.0f;
            smU.qh[t][swz128(t, lane + 64)] = (_Float16)0.0f;
            smU.qh[t][swz128(t, lane + 96)] = (_Float16)0.0f;
        }
    }
    if (wid == 0) {
        float lg = (lane < L) ? ab[(int64_t)(t0 + lane) * 2 * kVH + kVH + lv] : 0.0f;
        smB[lane] = (lane < L) ? ab[(int64_t)(t0 + lane) * 2 * kVH + lv] : 0.0f;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float prev = __shfl_up(lg, off, 32);
            if (lane >= off) lg += prev;
        }
        smG[lane] = lg;
        smEg[lane] = (lane < L) ? __expf(lg) : 0.0f;
        if (lane == L - 1) {
            G.gsum[(size_t)lv * (size_t)nchunks + (size_t)c] = lg;
            G.gend[(size_t)lv * (size_t)nchunks + (size_t)c] = __expf(lg);
        }
    }
    __syncthreads();

    {
        v8f32 kk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        v8f32 qk = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        const int r_base = w_m * 16 + l16;
        const int c_col  = w_n * 16 + l16;
        const int r_sw   = r_base & 7;
        const int c_sw   = c_col & 7;
#pragma unroll
        for (int ks = 0; ks < 8; ++ks) {
            const int sc0 = ((ks * 2) ^ c_sw) << 3;
            const int sc1 = ((ks * 2 + 1) ^ c_sw) << 3;
            const int sr0 = ((ks * 2) ^ r_sw) << 3;
            const int sr1 = ((ks * 2 + 1) ^ r_sw) << 3;
            const v16f16 b  = s503_u4x2_frag(*reinterpret_cast<const uint4*>(&smKh[c_col][sc0]),
                                             *reinterpret_cast<const uint4*>(&smKh[c_col][sc1]));
            const v16f16 ak = s503_u4x2_frag(*reinterpret_cast<const uint4*>(&smKh[r_base][sr0]),
                                             *reinterpret_cast<const uint4*>(&smKh[r_base][sr1]));
            const v16f16 aq = s503_u4x2_frag(*reinterpret_cast<const uint4*>(&smU.qh[r_base][sr0]),
                                             *reinterpret_cast<const uint4*>(&smU.qh[r_base][sr1]));
            kk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ak, b, kk);
            qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, b, qk);
        }
        _Float16* P_c = G.P + ((size_t)lv * (size_t)nchunks + (size_t)c) * 1024u;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = w_m * 16 + i * 2 + half;
            const int j = c_col;
            if (t < L && j < t) {
                smA[t][j] = smB[t] * __expf(smG[t] - smG[j]) * kk[i];
            } else {
                smA[t][j] = 0.0f;
            }
            if (t < L && j <= t) {
                P_c[t * 32 + j] = (_Float16)(__expf(smG[t] - smG[j]) * qk[i]);
            } else {
                P_c[t * 32 + j] = (_Float16)0.0f;
            }
        }
    }
    {
        _Float16* Qs_lv = G.Qs + (size_t)lv * (size_t)G.Ccap * 128u;
        for (int t = wid; t < L; t += 4) {
            const float eg = smEg[t];
            _Float16* dst = Qs_lv + (size_t)(t0 + t) * 128u;
            dst[lane + 0]  = (_Float16)(eg * (float)smU.qh[t][swz128(t, lane + 0)]);
            dst[lane + 32] = (_Float16)(eg * (float)smU.qh[t][swz128(t, lane + 32)]);
            dst[lane + 64] = (_Float16)(eg * (float)smU.qh[t][swz128(t, lane + 64)]);
            dst[lane + 96] = (_Float16)(eg * (float)smU.qh[t][swz128(t, lane + 96)]);
        }
    }
    s503_lds_barrier();  // smU.qh now dead -> safe to init smU.T!

    for (int idx = tid; idx < 32 * 33; idx += 128) (&smU.T[0][0])[idx] = 0.0f;
    s503_lds_barrier();

    const int L0 = (L < 16) ? L : 16;
    if (tid < L0) {
        const int j = tid;
        smU.T[j][j] = 1.0f;
        for (int t = j + 1; t < L0; ++t) {
            float s = -smA[t][j];
            for (int m = j + 1; m < t; ++m) s = fmaf(-smA[t][m], smU.T[m][j], s);
            smU.T[t][j] = s;
        }
    } else if (tid >= 16 && tid < L) {
        const int j = tid;
        smU.T[j][j] = 1.0f;
        for (int t = j + 1; t < L; ++t) {
            float s = -smA[t][j];
            for (int m = j + 1; m < t; ++m) s = fmaf(-smA[t][m], smU.T[m][j], s);
            smU.T[t][j] = s;
        }
    }
    s503_lds_barrier();

    if (L > 16) {
        const int L1 = L - 16;
        for (int idx = tid; idx < 256; idx += 128) {
            const int r = idx >> 4;
            const int col = idx & 15;
            float s = 0.0f;
            if (r < L1) {
                for (int k = 0; k <= r; ++k) s = fmaf(smU.T[16 + r][16 + k], smA[16 + k][col], s);
            }
            smA[r][16 + col] = s;
        }
        s503_lds_barrier();
        for (int idx = tid; idx < 256; idx += 128) {
            const int r = idx >> 4;
            const int col = idx & 15;
            float s = 0.0f;
            if (r < L1) {
                for (int k = col; k < 16; ++k) s = fmaf(smA[r][16 + k], smU.T[k][col], s);
            }
            smU.T[16 + r][col] = -s;
        }
        s503_lds_barrier();
    }

    _Float16 (*smTh)[40] = reinterpret_cast<_Float16 (*)[40]>(smA);
    for (int idx = tid; idx < 1024; idx += 128) {
        const int r = idx >> 5;
        const int col = idx & 31;
        smTh[r][col] = (r < L && col <= r) ? (_Float16)fmaxf(-65000.f, fminf(65000.f, smU.T[r][col]))
                                           : (_Float16)0.0f;
    }
    s503_lds_barrier();  // smU.T now dead -> safe to write smU.kt_u4!

    {
        const int d = tid;
        const float g_last = smG[L - 1];
        uint4* KdT_u4 = reinterpret_cast<uint4*>(
            G.KdT + (((size_t)lv * (size_t)nchunks + (size_t)c) * 128u + (size_t)d) * 32u);
        const int sw = d & 3;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            _Float16 kd8[8], ks8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = g * 8 + j;
                if (i < L) {
                    const float ki = (float)smKh[i][swz128(i, d)];
                    kd8[j] = (_Float16)(__expf(g_last - smG[i]) * ki);
                    ks8[j] = (_Float16)(smB[i] * smEg[i] * ki);
                } else {
                    kd8[j] = (_Float16)0.0f;
                    ks8[j] = (_Float16)0.0f;
                }
            }
            uint4 u_kd, u_ks;
            __builtin_memcpy(&u_kd, kd8, 16);
            __builtin_memcpy(&u_ks, ks8, 16);
            KdT_u4[g] = u_kd;
            smU.kt_u4[d][g ^ sw] = u_ks;
        }
    }
    s503_lds_barrier();

    {
        const int t_row = w_m * 16 + l16;
        const v16f16 at0 = s503_ld_frag(&smTh[t_row][0]);
        const v16f16 at1 = s503_ld_frag(&smTh[t_row][16]);
        _Float16* W_lv = G.W + (size_t)lv * (size_t)G.Ccap * 128u;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_col = w_n * 64 + dt * 16 + l16;
            const int sw = d_col & 3;
            const v16f16 b0 = s503_u4x2_frag(smU.kt_u4[d_col][0 ^ sw], smU.kt_u4[d_col][1 ^ sw]);
            const v16f16 b1 = s503_u4x2_frag(smU.kt_u4[d_col][2 ^ sw], smU.kt_u4[d_col][3 ^ sw]);
            v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(at0, b0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(at1, b1, acc);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = w_m * 16 + i * 2 + half;
                if (t < L) {
                    W_lv[(size_t)(t0 + t) * 128u + (size_t)d_col] =
                        (_Float16)fmaxf(-65000.f, fminf(65000.f, acc[i]));
                }
            }
        }
    }
    s503_lds_barrier();

    {
        const int d = tid;
        const int sw = d & 3;
        float vmax = 0.0f;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            _Float16 vs8[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int i = g * 8 + j;
                if (i < L) {
                    const float bv = smB[i] * y[(int64_t)(t0 + i) * kQkvW + kVOff + (size_t)lv * 128 + d];
                    vmax = fmaxf(vmax, fabsf(bv));
                    vs8[j] = (_Float16)bv;
                } else {
                    vs8[j] = (_Float16)0.0f;
                }
            }
            uint4 u_vs;
            __builtin_memcpy(&u_vs, vs8, 16);
            smU.kt_u4[d][g ^ sw] = u_vs;
        }
#pragma unroll
        for (int st = 16; st > 0; st >>= 1) vmax = fmaxf(vmax, __shfl_xor(vmax, st, 32));
        if (lane == 0) smG[wid] = vmax;
        s503_lds_barrier();
        if (tid == 0) {
            const float gmax = fmaxf(fmaxf(smG[0], smG[1]), fmaxf(smG[2], smG[3]));
            smVsc = (gmax > 4096.0f) ? (gmax * (1.0f / 4096.0f)) : 1.0f;
        }
        s503_lds_barrier();
        if (__builtin_expect(smVsc > 1.0f, 0)) {
            const float inv_vsc = 1.0f / smVsc;
#pragma unroll
            for (int g = 0; g < 4; ++g) {
                _Float16 vs8[8];
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    const int i = g * 8 + j;
                    if (i < L) {
                        const float bv = smB[i] * y[(int64_t)(t0 + i) * kQkvW + kVOff + (size_t)lv * 128 + d];
                        vs8[j] = (_Float16)(bv * inv_vsc);
                    } else {
                        vs8[j] = (_Float16)0.0f;
                    }
                }
                uint4 u_vs;
                __builtin_memcpy(&u_vs, vs8, 16);
                smU.kt_u4[d][g ^ sw] = u_vs;
            }
            s503_lds_barrier();
        }
    }

    {
        const float vsc = smVsc;
        const int t_row = w_m * 16 + l16;
        const v16f16 at0 = s503_ld_frag(&smTh[t_row][0]);
        const v16f16 at1 = s503_ld_frag(&smTh[t_row][16]);
        float* U_lv = G.U + (size_t)lv * (size_t)G.Ccap * 128u;
#pragma unroll
        for (int dt = 0; dt < 4; ++dt) {
            const int d_col = w_n * 64 + dt * 16 + l16;
            const int sw = d_col & 3;
            const v16f16 b0 = s503_u4x2_frag(smU.kt_u4[d_col][0 ^ sw], smU.kt_u4[d_col][1 ^ sw]);
            const v16f16 b1 = s503_u4x2_frag(smU.kt_u4[d_col][2 ^ sw], smU.kt_u4[d_col][3 ^ sw]);
            v8f32 acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(at0, b0, acc);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(at1, b1, acc);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int t = w_m * 16 + i * 2 + half;
                if (t < L) {
                    U_lv[(size_t)(t0 + t) * 128u + (size_t)d_col] = acc[i] * vsc;
                }
            }
        }
    }
}

template <int TAG = 0>
static inline void pf_gdn_fql_launch_s503(const gx::gdn_fql::PfGdnFql& G,
                                          const float* y, const float* ab,
                                          float* ssm_st, float* out,
                                          int C, hipStream_t s,
                                          int P_override = 0,
                                          float threshold = -10.0f) {
    using namespace gx::gdn_fql;
    const int nchunks = (C + 31) / 32;
    const int P = pf_gdn_fql_choose_P(nchunks, G.P_max, P_override);
    k_s503_gdn_fql_prep<TAG><<<dim3((unsigned)nchunks, kVH), 128, 0, s>>>(y, ab, G, C, nchunks);
    if (P > 1) {
        k_gdn_fql_warmup_plan<<<(unsigned)(P - 1), 32, 0, s>>>(G, nchunks, P, threshold);
        k_gdn_fql_prepare_h<<<dim3(kVH, 4, (unsigned)(2 * (P - 1))), 128, 0, s>>>(
            G, ssm_st, C, nchunks, P);
        k_gdn_fql_correct_h0<<<dim3(kVH, 4), 128, 0, s>>>(G, ssm_st, P);
    }
    k_gdn_fql_main<<<dim3(kVH, 4, (unsigned)P), 128, 0, s>>>(G, ssm_st, out, C, nchunks, P);
}

// ============================================================================
// 4. MoE Flat-Tile Pipelined h11p (Eliminates Zipf Straggler Tail + Overlaps xh/hb Prefetch!)
//    - 1-block `k_s503_moe_plan_tiles` packs `(expert_id, s_base)` for every 128-token slice,
//      scheduling heavy experts (cnt >= 512) first so all 96 CUs finish together!
//    - `k_s503_moe_gu_h11p_flat` & `k_s503_moe_down_h11p_flat` overlap next-stage xh/hb global
//      loads behind the 32 WMMAs via LDS-only barrier (`GUARDRAILS §1.7`).
// ============================================================================
struct MoeTilePlan {
    int* tile_exp   = nullptr;  // [max_tiles]
    int* tile_sbase = nullptr;  // [max_tiles]
    int* total_tiles = nullptr; // [1]
    int  cap_tiles  = 0;
};

template <int TAG = 0>
__global__ void __launch_bounds__(256, 1)
k_s503_moe_plan_tiles(const int* __restrict__ ecnt, int n_exp, int cap_tiles,
                      int* __restrict__ tile_exp, int* __restrict__ tile_sbase,
                      int* __restrict__ total_tiles) {
    if (threadIdx.x != 0) return;
    int pos = 0;
    // Two-pass LPT-bucketed schedule: heavy experts (>= 512 tokens) first, then medium (>= 129),
    // then light (1..128) -> eliminates Zipf straggler tail across all 96 CUs!
    for (int pass = 0; pass < 3; ++pass) {
        for (int j = 0; j < n_exp; ++j) {
            const int cnt = ecnt[j];
            if (cnt <= 0) continue;
            const bool take = (pass == 0) ? (cnt >= 512)
                            : (pass == 1) ? (cnt > 128 && cnt < 512)
                                          : (cnt <= 128);
            if (!take) continue;
            for (int sb = 0; sb < cnt && pos < cap_tiles; sb += 128) {
                tile_exp[pos]   = j;
                tile_sbase[pos] = sb;
                ++pos;
            }
        }
    }
    total_tiles[0] = pos;
}

template <int K_E, int K_FF, int WT>
__global__ void __launch_bounds__(256, 2)
k_s503_moe_gu_h11p_flat(const gx_h11p::H11pArgs A,
                        const int* __restrict__ tile_exp,
                        const int* __restrict__ tile_sbase,
                        const int* __restrict__ total_tiles,
                        const __half* __restrict__ xh,
                        _Float16* __restrict__ hb16) {
    static_assert((K_E % 64) == 0 && (K_FF % 64) == 0, "h11p_flat requires 64-aligned dims");
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    const int j      = tile_exp[tid_tile];
    const int s_base = tile_sbase[tid_tile];
    const int cnt    = A.ecnt[j];
    const int t_cnt  = (cnt - s_base) < 128 ? (cnt - s_base) : 128;
    if (t_cnt <= 0) return;

    const int m0   = (int)blockIdx.x * 64;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid & 3;
    const int w_n  = wid >> 2;

    __shared__ uint4 smW[128][8];       // 16,384 B
    __shared__ uint4 smX[128][8];       // 16,384 B
    __shared__ int   smTok[128];        //    512 B
    __shared__ gx_h11p::H11pLut<WT> lut;

    lut.init(tid);
    const int s0 = A.eoff[j];
    if (tid < t_cnt) smTok[tid] = A.etok[s0 + s_base + tid];
    __syncthreads();

    const uint8_t* ex_base = gx_h11p::resolve_ex_base(A, j, WT == gx_h11p::kT_Q2_SOA);
    if (!ex_base) return;
    const int w_r = tid >> 1;
    const int w_h = tid & 1;
    const int is_up = (w_r >= 64) ? 1 : 0;
    const int my_r  = m0 + (w_r & 63);

    gx_h11p::H11pRowCache<WT, K_E> rc;
    if constexpr (WT == gx_h11p::kT_Q2_SOA) {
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

    constexpr int nks  = K_E >> 6;
    constexpr int k_u4 = K_E >> 3;

    const int x_c  = tid & 7;
    const int x_r0 = tid >> 3;
    const int x_r1 = x_r0 + 32;
    const int x_r2 = x_r0 + 64;
    const int x_r3 = x_r0 + 96;
    const int x_s0 = x_c ^ (x_r0 & 7);
    const int x_s1 = x_c ^ (x_r1 & 7);
    const int x_s2 = x_c ^ (x_r2 & 7);
    const int x_s3 = x_c ^ (x_r3 & 7);
    const uint4* xh_u4 = reinterpret_cast<const uint4*>(xh);

    const int t_pad = (t_cnt + 15) & ~15;
    const int tok0 = (x_r0 < t_cnt) ? smTok[x_r0] : -1;
    const int tok1 = (x_r1 < t_cnt) ? smTok[x_r1] : -1;
    const int tok2 = (x_r2 < t_cnt) ? smTok[x_r2] : -1;
    const int tok3 = (x_r3 < t_cnt) ? smTok[x_r3] : -1;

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

    const int rem_n = t_cnt - tb0;
    const int ncol = (rem_n <= 0) ? 0 : ((rem_n >= 64) ? 4 : ((rem_n + 15) >> 4));

    v8f32 ag0 = {0,0,0,0,0,0,0,0}, ag1 = {0,0,0,0,0,0,0,0};
    v8f32 ag2 = {0,0,0,0,0,0,0,0}, ag3 = {0,0,0,0,0,0,0,0};
    v8f32 au0 = {0,0,0,0,0,0,0,0}, au1 = {0,0,0,0,0,0,0,0};
    v8f32 au2 = {0,0,0,0,0,0,0,0}, au3 = {0,0,0,0,0,0,0,0};

    // Prologue: load stage 0 X into registers + W stage 0 into smW
    uint4 px0 = (x_r0 < t_pad && tok0 >= 0) ? xh_u4[(int64_t)tok0 * k_u4 + x_c] : make_uint4(0,0,0,0);
    uint4 px1 = (x_r1 < t_pad && tok1 >= 0) ? xh_u4[(int64_t)tok1 * k_u4 + x_c] : make_uint4(0,0,0,0);
    uint4 px2 = (x_r2 < t_pad && tok2 >= 0) ? xh_u4[(int64_t)tok2 * k_u4 + x_c] : make_uint4(0,0,0,0);
    uint4 px3 = (x_r3 < t_pad && tok3 >= 0) ? xh_u4[(int64_t)tok3 * k_u4 + x_c] : make_uint4(0,0,0,0);
    rc.load_and_store32(0, w_r, w_h, lut, smW);
    if (x_r0 < t_pad) smX[x_r0][x_s0] = px0;
    if (x_r1 < t_pad) smX[x_r1][x_s1] = px1;
    if (x_r2 < t_pad) smX[x_r2][x_s2] = px2;
    if (x_r3 < t_pad) smX[x_r3][x_s3] = px3;
    s503_lds_barrier();

    for (int ks = 0; ks < nks; ++ks) {
        const bool more = (ks + 1 < nks);
        if (more) {
            const int kc = ((ks + 1) << 3) + x_c;
            px0 = (x_r0 < t_pad && tok0 >= 0) ? xh_u4[(int64_t)tok0 * k_u4 + kc] : make_uint4(0,0,0,0);
            px1 = (x_r1 < t_pad && tok1 >= 0) ? xh_u4[(int64_t)tok1 * k_u4 + kc] : make_uint4(0,0,0,0);
            px2 = (x_r2 < t_pad && tok2 >= 0) ? xh_u4[(int64_t)tok2 * k_u4 + kc] : make_uint4(0,0,0,0);
            px3 = (x_r3 < t_pad && tok3 >= 0) ? xh_u4[(int64_t)tok3 * k_u4 + kc] : make_uint4(0,0,0,0);
        }

        if (ncol > 0) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int c0 = kk * 2;
                const int c1 = kk * 2 + 1;
                const v16f16 bg = gx_h11p::u4x2(smW[wr_g][c0 ^ ws], smW[wr_g][c1 ^ ws]);
                const v16f16 bu = gx_h11p::u4x2(smW[wr_u][c0 ^ ws], smW[wr_u][c1 ^ ws]);
                {
                    const v16f16 ax0 = gx_h11p::u4x2(smX[tr0][c0 ^ xs0], smX[tr0][c1 ^ xs0]);
                    ag0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bg, ag0);
                    au0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax0, bu, au0);
                }
                if (ncol > 1) {
                    const v16f16 ax1 = gx_h11p::u4x2(smX[tr1][c0 ^ xs1], smX[tr1][c1 ^ xs1]);
                    ag1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bg, ag1);
                    au1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax1, bu, au1);
                }
                if (ncol > 2) {
                    const v16f16 ax2 = gx_h11p::u4x2(smX[tr2][c0 ^ xs2], smX[tr2][c1 ^ xs2]);
                    ag2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax2, bg, ag2);
                    au2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax2, bu, au2);
                }
                if (ncol > 3) {
                    const v16f16 ax3 = gx_h11p::u4x2(smX[tr3][c0 ^ xs3], smX[tr3][c1 ^ xs3]);
                    ag3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax3, bg, ag3);
                    au3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ax3, bu, au3);
                }
            }
        }

        if (more) {
            s503_lds_barrier();
            rc.load_and_store32(ks + 1, w_r, w_h, lut, smW);
            if (x_r0 < t_pad) smX[x_r0][x_s0] = px0;
            if (x_r1 < t_pad) smX[x_r1][x_s1] = px1;
            if (x_r2 < t_pad) smX[x_r2][x_s2] = px2;
            if (x_r3 < t_pad) smX[x_r3][x_s3] = px3;
            s503_lds_barrier();
        }
    }

    const int r = m0 + wr_g;
    auto emit = [&](int tb, const v8f32& g, const v8f32& u) {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int t = tb + i * 2 + half;
            if (t < t_cnt) {
                const int slot = s0 + s_base + t;
                const float gv = g[i];
                const float hv = (gv * (1.0f / (1.0f + __expf(-gv)))) * u[i];
                hb16[(int64_t)slot * K_FF + r] = (_Float16)fmaxf(-65000.f, fminf(65000.f, hv));
            }
        }
    };
    if (ncol > 0) emit(tb0,      ag0, au0);
    if (ncol > 1) emit(tb0 + 16, ag1, au1);
    if (ncol > 2) emit(tb0 + 32, ag2, au2);
    if (ncol > 3) emit(tb0 + 48, ag3, au3);
}

template <int K_E, int K_FF, int WT>
__global__ void __launch_bounds__(256, 2)
k_s503_moe_down_h11p_flat(const gx_h11p::H11pArgs A,
                          const int* __restrict__ tile_exp,
                          const int* __restrict__ tile_sbase,
                          const int* __restrict__ total_tiles,
                          const _Float16* __restrict__ hb16,
                          int32_t* __restrict__ routed32,
                          uint32_t* __restrict__ dbgmax = nullptr) {
    static_assert((K_E % 128) == 0 && (K_FF % 64) == 0, "h11p_flat down requires 128/64 dims");
    const int tid_tile = (int)blockIdx.y;
    if (tid_tile >= total_tiles[0]) return;

    const int j      = tile_exp[tid_tile];
    const int s_base = tile_sbase[tid_tile];
    const int cnt    = A.ecnt[j];
    const int t_cnt  = (cnt - s_base) < 128 ? (cnt - s_base) : 128;
    if (t_cnt <= 0) return;

    const int m0   = (int)blockIdx.x * 128;
    const int tid  = (int)threadIdx.x;
    const int wid  = tid >> 5;
    const int lane = tid & 31;
    const int l16  = lane & 15;
    const int half = lane >> 4;
    const int w_m  = wid & 3;
    const int w_n  = wid >> 2;

    __shared__ uint4 smW[128][8];
    __shared__ uint4 smH[128][8];
    __shared__ int   smTok[128];
    __shared__ float smWt[128];
    __shared__ gx_h11p::H11pLut<WT> lut;

    lut.init(tid);
    const int s0 = A.eoff[j];
    if (tid < t_cnt) {
        smTok[tid] = A.etok[s0 + s_base + tid];
        smWt[tid]  = A.ew[s0 + s_base + tid];
    }
    __syncthreads();

    const uint8_t* ex_base = gx_h11p::resolve_ex_base(A, j, WT == gx_h11p::kT_Q2_SOA);
    if (!ex_base) return;
    const int w_r  = tid >> 1;
    const int w_h  = tid & 1;
    const int my_r = m0 + w_r;

    gx_h11p::H11pRowCache<WT, K_FF> rc;
    if constexpr (WT == gx_h11p::kT_Q2_SOA) {
        const uint8_t* mat = ex_base + 2 * A.q2_mat_bytes;
        constexpr int64_t cb = K_FF >> 2;
        constexpr int64_t nb = K_FF >> 6;
        rc.init(mat + (size_t)my_r * cb,
                (const uint16_t*)(mat + (size_t)K_E * cb) + (size_t)my_r * nb);
    } else {
        const uint8_t* exd = ex_base + A.ex_gb + A.ex_ub;
        rc.init(exd + (int64_t)my_r * A.ex_rbd, nullptr);
    }

    constexpr int nks  = K_FF >> 6;
    constexpr int k_u4 = K_FF >> 3;

    const int h_c  = tid & 7;
    const int h_r0 = tid >> 3;
    const int h_r1 = h_r0 + 32;
    const int h_r2 = h_r0 + 64;
    const int h_r3 = h_r0 + 96;
    const int h_s0 = h_c ^ (h_r0 & 7);
    const int h_s1 = h_c ^ (h_r1 & 7);
    const int h_s2 = h_c ^ (h_r2 & 7);
    const int h_s3 = h_c ^ (h_r3 & 7);
    const uint4* hb_u4 = reinterpret_cast<const uint4*>(hb16);

    const int t_pad = (t_cnt + 15) & ~15;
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

    const int rem_n = t_cnt - tb0;
    const int ncol = (rem_n <= 0) ? 0 : ((rem_n >= 64) ? 4 : ((rem_n + 15) >> 4));

    v8f32 a0_0 = {0,0,0,0,0,0,0,0}, a0_1 = {0,0,0,0,0,0,0,0};
    v8f32 a0_2 = {0,0,0,0,0,0,0,0}, a0_3 = {0,0,0,0,0,0,0,0};
    v8f32 a1_0 = {0,0,0,0,0,0,0,0}, a1_1 = {0,0,0,0,0,0,0,0};
    v8f32 a1_2 = {0,0,0,0,0,0,0,0}, a1_3 = {0,0,0,0,0,0,0,0};

    uint4 ph0 = (h_r0 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r0) * k_u4 + h_c] : make_uint4(0,0,0,0);
    uint4 ph1 = (h_r1 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r1) * k_u4 + h_c] : make_uint4(0,0,0,0);
    uint4 ph2 = (h_r2 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r2) * k_u4 + h_c] : make_uint4(0,0,0,0);
    uint4 ph3 = (h_r3 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r3) * k_u4 + h_c] : make_uint4(0,0,0,0);
    rc.load_and_store32(0, w_r, w_h, lut, smW);
    if (h_r0 < t_pad) smH[h_r0][h_s0] = ph0;
    if (h_r1 < t_pad) smH[h_r1][h_s1] = ph1;
    if (h_r2 < t_pad) smH[h_r2][h_s2] = ph2;
    if (h_r3 < t_pad) smH[h_r3][h_s3] = ph3;
    s503_lds_barrier();

    for (int ks = 0; ks < nks; ++ks) {
        const bool more = (ks + 1 < nks);
        if (more) {
            const int kc = ((ks + 1) << 3) + h_c;
            ph0 = (h_r0 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r0) * k_u4 + kc] : make_uint4(0,0,0,0);
            ph1 = (h_r1 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r1) * k_u4 + kc] : make_uint4(0,0,0,0);
            ph2 = (h_r2 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r2) * k_u4 + kc] : make_uint4(0,0,0,0);
            ph3 = (h_r3 < t_cnt) ? hb_u4[(int64_t)(s0 + s_base + h_r3) * k_u4 + kc] : make_uint4(0,0,0,0);
        }

        if (ncol > 0) {
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int c0 = kk * 2;
                const int c1 = kk * 2 + 1;
                const v16f16 bd0 = gx_h11p::u4x2(smW[wr0][c0 ^ ws], smW[wr0][c1 ^ ws]);
                const v16f16 bd1 = gx_h11p::u4x2(smW[wr1][c0 ^ ws], smW[wr1][c1 ^ ws]);
                {
                    const v16f16 ah0 = gx_h11p::u4x2(smH[tr0][c0 ^ hs0], smH[tr0][c1 ^ hs0]);
                    a0_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, bd0, a0_0);
                    a1_0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah0, bd1, a1_0);
                }
                if (ncol > 1) {
                    const v16f16 ah1 = gx_h11p::u4x2(smH[tr1][c0 ^ hs1], smH[tr1][c1 ^ hs1]);
                    a0_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, bd0, a0_1);
                    a1_1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah1, bd1, a1_1);
                }
                if (ncol > 2) {
                    const v16f16 ah2 = gx_h11p::u4x2(smH[tr2][c0 ^ hs2], smH[tr2][c1 ^ hs2]);
                    a0_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah2, bd0, a0_2);
                    a1_2 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah2, bd1, a1_2);
                }
                if (ncol > 3) {
                    const v16f16 ah3 = gx_h11p::u4x2(smH[tr3][c0 ^ hs3], smH[tr3][c1 ^ hs3]);
                    a0_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah3, bd0, a0_3);
                    a1_3 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ah3, bd1, a1_3);
                }
            }
        }

        if (more) {
            s503_lds_barrier();
            rc.load_and_store32(ks + 1, w_r, w_h, lut, smW);
            if (h_r0 < t_pad) smH[h_r0][h_s0] = ph0;
            if (h_r1 < t_pad) smH[h_r1][h_s1] = ph1;
            if (h_r2 < t_pad) smH[h_r2][h_s2] = ph2;
            if (h_r3 < t_pad) smH[h_r3][h_s3] = ph3;
            s503_lds_barrier();
        }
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
                atomicAdd(&routed32[(int64_t)tok * K_E + r0], __float2int_rn(c0 * gx_h11p::kRoutedScale));
                atomicAdd(&routed32[(int64_t)tok * K_E + r1], __float2int_rn(c1 * gx_h11p::kRoutedScale));
            }
        }
    };
    if (ncol > 0) emit(tb0,      a0_0, a1_0);
    if (ncol > 1) emit(tb0 + 16, a0_1, a1_1);
    if (ncol > 2) emit(tb0 + 32, a0_2, a1_2);
    if (ncol > 3) emit(tb0 + 48, a0_3, a1_3);
}

template <int K_E, int K_FF>
static inline bool launch_gu_h11p_flat(int wt, const gx_h11p::H11pArgs& A,
                                       const MoeTilePlan& plan, int max_tiles,
                                       const __half* xh, _Float16* hb16, hipStream_t s) {
    if (!plan.tile_exp || max_tiles <= 0) return false;
    const int nlaunch = (max_tiles < plan.cap_tiles) ? max_tiles : plan.cap_tiles;
    const dim3 grd(K_FF / 64, (unsigned)nlaunch);
    switch (wt) {
        case (int)gx::kT_IQ4_NL:
            k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_IQ4_NL><<<grd, 256, 0, s>>>(
                A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
        case (int)gx::kT_Q2_0:
            k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_Q2_0><<<grd, 256, 0, s>>>(
                A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
        case (int)gx::kT_Q8_0:
            k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_Q8_0><<<grd, 256, 0, s>>>(
                A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
        case (int)gx::kT_Q5_1:
            k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_Q5_1><<<grd, 256, 0, s>>>(
                A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
        default: break;
    }
    if constexpr ((K_E % 256) == 0) {
        switch (wt) {
            case (int)gx::kT_IQ2_S:
                k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_IQ2_S><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
            case (int)gx::kT_IQ3_S:
                k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_IQ3_S><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
            case (int)gx::kT_IQ3_XXS:
                k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_IQ3_XXS><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
            case (int)gx::kT_IQ4_XS:
                k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_IQ4_XS><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
            case (int)gx::kT_Q4_K:
                k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_Q4_K><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
            case (int)gx::kT_Q5_K:
                k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_Q5_K><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
            case (int)gx::kT_Q6_K:
                k_s503_moe_gu_h11p_flat<K_E, K_FF, (int)gx::kT_Q6_K><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, xh, hb16); return true;
            default: break;
        }
    }
    return false;
}

template <int K_E, int K_FF>
static inline bool launch_down_h11p_flat(int wt, const gx_h11p::H11pArgs& A,
                                         const MoeTilePlan& plan, int max_tiles,
                                         const _Float16* hb16, int32_t* routed32,
                                         uint32_t* dbgmax, hipStream_t s) {
    if (!plan.tile_exp || max_tiles <= 0) return false;
    const int nlaunch = (max_tiles < plan.cap_tiles) ? max_tiles : plan.cap_tiles;
    const dim3 grd(K_E / 128, (unsigned)nlaunch);
    switch (wt) {
        case (int)gx::kT_IQ4_NL:
            k_s503_moe_down_h11p_flat<K_E, K_FF, (int)gx::kT_IQ4_NL><<<grd, 256, 0, s>>>(
                A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_Q2_0:
            k_s503_moe_down_h11p_flat<K_E, K_FF, (int)gx::kT_Q2_0><<<grd, 256, 0, s>>>(
                A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_Q8_0:
            k_s503_moe_down_h11p_flat<K_E, K_FF, (int)gx::kT_Q8_0><<<grd, 256, 0, s>>>(
                A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, hb16, routed32, dbgmax); return true;
        case (int)gx::kT_Q5_1:
            k_s503_moe_down_h11p_flat<K_E, K_FF, (int)gx::kT_Q5_1><<<grd, 256, 0, s>>>(
                A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, hb16, routed32, dbgmax); return true;
        default: break;
    }
    if constexpr ((K_FF % 256) == 0) {
        switch (wt) {
            case (int)gx::kT_Q4_K:
                k_s503_moe_down_h11p_flat<K_E, K_FF, (int)gx::kT_Q4_K><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_Q5_K:
                k_s503_moe_down_h11p_flat<K_E, K_FF, (int)gx::kT_Q5_K><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_Q6_K:
                k_s503_moe_down_h11p_flat<K_E, K_FF, (int)gx::kT_Q6_K><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, hb16, routed32, dbgmax); return true;
            case (int)gx::kT_IQ4_XS:
                k_s503_moe_down_h11p_flat<K_E, K_FF, (int)gx::kT_IQ4_XS><<<grd, 256, 0, s>>>(
                    A, plan.tile_exp, plan.tile_sbase, plan.total_tiles, hb16, routed32, dbgmax); return true;
            default: break;
        }
    }
    return false;
}

}  // namespace gx_s503
