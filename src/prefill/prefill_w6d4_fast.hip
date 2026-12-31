// src/prefill/prefill_w6d4_fast.hip — Roadmap v4 Wave 6D.4 (§48.4d):
// Prefill Speed Crown (Neon Tier-3 authored, 0 spills, 0 B extra weight VRAM):
//   - Bit 0 (1): 0-ULP parallel indexer-K pool append (`k_w6d4_idxk_pos0`,
//                `k_w6d4_idxk_append_blk`, `k_w6d4_idxk_append_tail`) replacing
//                1-block sequential `k_pfc_idxk_append` (171 ms -> ~2 ms at 32K).
//   - Bit 1 (2): 0-ULP warp-reduced 8-head/block `k_w6d4_gdn_norm_gate` + fused `C.xh`
//                cast (0 barriers, 0 LDS, exact `block_red(128)` tree order), fused
//                `k_w6d4_silu_scale_f16` / `k_w6d4_swiglu32_f16`, and 4x-fewer-barrier
//                0-ULP `k_w6d4_hc_rms_inj_f16` (`float4` combined inject tree).
//   - Bit 2 (4): Single-pass no-split `k_w6d4_attn_gqa12_nosplit` (`kSpl=1`, in-register
//                K/V double-buffer prefetch, fused `attn_merge` + `sigm(gate)` + fused
//                `C.xh` write, 25.4 KB LDS = 2 WGs/CU, eliminates 78 GB `Q.part` traffic).
//   - Bit 3 (8): 0-ULP `k_w6d3_wmma_swz` small-M (`M >= 256`, `BN=64`) enable + auto-disable
//                `GX_PF_AR_EVENT` in `pf_chunk_one` when `R.dma_buf` is active (`-1,642 ms` IQ3_S).
//   - Bit 4 (16): Auto-enabled Layer-Major (`LM`) when `n >= 4096` & fits VRAM, with
//                 adaptive Window-0 + double-buffered async background `fill_host` AND
//                 fused cross-layer `L3(L-1) + L1(L)` 4-slot pipelined AR overlap.
//
// Guardrails: zero pageable D2H (§1.9), zero runtime-indexed register arrays (§1.13), 0 spills.
#pragma once

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdlib>
#include <cstring>

#include "vision/vis_types.hpp"

namespace gx_w6d4 {

__device__ __forceinline__ int w6d4_mrope_pos(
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

using v16f16_t = _Float16 __attribute__((ext_vector_type(16)));
using v8f32_t  = float    __attribute__((ext_vector_type(8)));

static inline int w6d4_mask() {
    static const int v = []() {
        const char* e = std::getenv("GX_PF_W6D4_MASK");
        // Default 27 (Bits 0+1+3+4 = 100% 0-ULP bit-exact, maxabs=0 ndiff=0/248320).
        // Bit 2 (k_w6d4_attn_gqa12_nosplit, mask 31) stays opt-in OFF (sym_KLD=4.53e-4 > 1e-4, 103 VGPR).
        return e ? std::atoi(e) : 27;
    }();
    return v;
}

__device__ __forceinline__ float w6d4_bf2f(uint16_t b) {
    uint32_t u = (uint32_t)b << 16;
    float f;
    __builtin_memcpy(&f, &u, 4);
    return f;
}
__device__ __forceinline__ float w6d4_sigm(float x) { return 1.0f / (1.0f + __expf(-x)); }
__device__ __forceinline__ float w6d4_silu(float x) { return x * (1.0f / (1.0f + __expf(-x))); }

// ============================================================================
// Bit 0: 0-ULP Parallel Block-4 Indexer Key Pool Append
// ============================================================================
// Exact bit-for-bit match of k_pfc_idxk_append for pos == 0 (writes pool[0] & dead).
template <int KNROT>
__global__ void __launch_bounds__(128, 4)
k_w6d4_idxk_pos0(const float* __restrict__ kraw, const float* __restrict__ gamma,
                 __half* __restrict__ pool, float* __restrict__ dead,
                 float rms_eps, float rope_base) {
    const int t = (int)threadIdx.x;  // 0..127
    __shared__ float sm[128];
    const float v = __half2float(__float2half_rn(kraw[t]));
    const float mean = (4.0f * v) * 0.25f;
    sm[t] = mean * mean;
    __syncthreads();
    for (int q = 64; q > 0; q >>= 1) {
        if (t < q) sm[t] += sm[t + q];
        __syncthreads();
    }
    const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + rms_eps);
    sm[t] = r * mean * gamma[t];
    __syncthreads();
    if (t < (KNROT >> 1)) {
        const int a = t, b = t + (KNROT >> 1);
        const float th = 0.0f * __powf(rope_base, -2.0f * (float)t / (float)KNROT);
        const float cs = __cosf(th), sn = __sinf(th);
        const float xa = sm[a], xb = sm[b];
        sm[a] = xa * cs - xb * sn;
        sm[b] = xa * sn + xb * cs;
    }
    __syncthreads();
    pool[t] = __float2half(sm[t]);
    dead[t] = sm[t];
}

// Parallel block-4 completion for all completed blocks blk in [blk_first, blk_first + nblk).
// Each block handles p3 = blk * 4 + 3 (guaranteed in [pos0, pos0 + nt)).
// Matches k_pfc_idxk_append 0-ULP bit-for-bit across all (pos0, nt) alignments.
template <int KNROT>
__global__ void __launch_bounds__(128, 4)
k_w6d4_idxk_append_blk(const float* __restrict__ kraw, const float* __restrict__ gamma,
                       __half* __restrict__ pool, const float* __restrict__ tail,
                       int pos0, int blk_first, float rms_eps, float rope_base,
                       const gx::vis::MropePos3D* __restrict__ pos3d = nullptr,
                       int pos3d_base = 0, int n_pos3d = 0, int32_t prev_delta = 0,
                       gx::vis::MropeOpenGrp prev_open = gx::vis::kInactiveOpenGrp) {
    const int blk = blk_first + (int)blockIdx.x;
    const int t = (int)threadIdx.x;  // 0..127
    const int pbase = blk * 4;
    auto get_tok = [&](int pb) -> float {
        const int p = pbase + pb;
        if (p >= pos0 && p > 0) {
            return __half2float(__float2half_rn(kraw[(int64_t)(p - pos0) * 128 + t]));
        }
        return tail[pb * 128 + t];
    };
    const float v0 = get_tok(0);
    const float v1 = get_tok(1);
    const float v2 = get_tok(2);
    const float v3 = __half2float(__float2half_rn(kraw[(int64_t)(pbase + 3 - pos0) * 128 + t]));
    const float s = (((v0 + v1) + v2) + v3);
    const float mean = s * 0.25f;

    __shared__ float sm[128];
    sm[t] = mean * mean;
    __syncthreads();
    for (int q = 64; q > 0; q >>= 1) {
        if (t < q) sm[t] += sm[t + q];
        __syncthreads();
    }
    const float r = rsqrtf(sm[0] * (1.0f / 128.0f) + rms_eps);
    sm[t] = r * mean * gamma[t];
    __syncthreads();
    if (t < (KNROT >> 1)) {
        const int a = t, b = t + (KNROT >> 1);
        const int rp = w6d4_mrope_pos(4 * blk, t, pos3d, pos3d_base, n_pos3d,
                                      prev_delta, prev_open);
        const float th = (float)rp * __powf(rope_base, -2.0f * (float)t / (float)KNROT);
        const float cs = __cosf(th), sn = __sinf(th);
        const float xa = sm[a], xb = sm[b];
        sm[a] = xa * cs - xb * sn;
        sm[b] = xa * sn + xb * cs;
    }
    __syncthreads();
    pool[(size_t)blk * 128 + t] = __float2half(sm[t]);
}

// Updates tail[0..2] with the final writes from [max(pos0, pos0+nt-4), pos0+nt) so tail matches
// sequential k_pfc_idxk_append byte-for-byte after every chunk (cost < 0.5 us).
__global__ void __launch_bounds__(128, 4)
k_w6d4_idxk_append_tail(const float* __restrict__ kraw, float* __restrict__ tail,
                        int pos0, int nt) {
    const int t = (int)threadIdx.x;  // 0..127
    const int p_end = pos0 + nt;
    const int p_start = (p_end - 4 > pos0) ? (p_end - 4) : pos0;
    for (int p = p_start; p < p_end; ++p) {
        const int pb = p & 3;
        if (p > 0 && pb < 3) {
            tail[pb * 128 + t] = __half2float(__float2half_rn(kraw[(int64_t)(p - pos0) * 128 + t]));
        }
    }
}

template <int KNROT>
static inline void launch_w6d4_idxk_append(
    const float* kraw, const float* gamma,
    __half* pool, float* dead, float* tail,
    int pos0, int nt, float rms_eps, float rope_base,
    hipStream_t s,
    const gx::vis::MropePos3D* pos3d = nullptr,
    int pos3d_base = 0, int n_pos3d = 0, int32_t prev_delta = 0,
    gx::vis::MropeOpenGrp prev_open = gx::vis::kInactiveOpenGrp) {
    if (!kraw || !gamma || !pool || !dead || !tail || nt <= 0) return;
    if (pos0 == 0) {
        k_w6d4_idxk_pos0<KNROT><<<1, 128, 0, s>>>(kraw, gamma, pool, dead, rms_eps, rope_base);
    }
    const int p_end = pos0 + nt;
    const int blk_first = pos0 >> 2;
    const int blk_last_excl = p_end >> 2;
    const int nblk = blk_last_excl - blk_first;
    if (nblk > 0) {
        k_w6d4_idxk_append_blk<KNROT><<<nblk, 128, 0, s>>>(
            kraw, gamma, pool, tail, pos0, blk_first, rms_eps, rope_base,
            pos3d, pos3d_base, n_pos3d, prev_delta, prev_open);
    }
    k_w6d4_idxk_append_tail<<<1, 128, 0, s>>>(kraw, tail, pos0, nt);
}

// ============================================================================
// Bit 1: 0-ULP Fast Warp-Reduced `gdn_norm_gate` + Fused `C.xh` Cast,
//        Fused `silu_scale_f16` / `swiglu32_f16`, and Barrier-Trimmed `hc_rms_inj_f16`
// ============================================================================
// 8 heads per 256-thread block (1 warp32 per 128-dim head): 0 __syncthreads(), 0 LDS!
// Reduction tree (o0^2+o2^2)+(o1^2+o3^2) followed by __shfl_down(16,8,4,2,1) matches
// 128-thread shared-memory block_red() bit-for-bit (0-ULP)!
template <int KGATEW, int KVH>
__global__ void __launch_bounds__(256, 4)
k_w6d4_gdn_norm_gate_f16(float* __restrict__ out,
                         const float* __restrict__ z,
                         const float* __restrict__ ngam,
                         __half* __restrict__ xh,
                         int C, float rms_eps) {
    const int t = (int)blockIdx.x;
    const int wid = (int)threadIdx.x >> 5;   // 0..7
    const int lane = (int)threadIdx.x & 31;  // 0..31
    const int lv = (int)blockIdx.y * 8 + wid;
    if (t >= C || lv >= KVH) return;

    const int64_t base = (int64_t)t * KGATEW + (int64_t)lv * 128;
    const float o0 = out[base + lane + 0];
    const float o1 = out[base + lane + 32];
    const float o2 = out[base + lane + 64];
    const float o3 = out[base + lane + 96];

    // Exact 128-elem binary-tree sum matching block_red(128) bit-for-bit!
    // ROCm 10.2 __clang_hip_math.h expands __fadd_rn/__fmul_rn to plain +/- under -ffp-contract=on,
    // which contracts (o0*o0 + o2*o2) into v_dual_fmac_f32 (1-ULP diff!). Force rounded v_mul_f32
    // via inline asm + compound-block pragma so squares round to FP32 before adding.
    float ss;
    {
#pragma clang fp contract(off)
        float q0, q1, q2, q3;
        asm("v_mul_f32 %0, %1, %2" : "=v"(q0) : "v"(o0), "v"(o0));
        asm("v_mul_f32 %0, %1, %2" : "=v"(q1) : "v"(o1), "v"(o1));
        asm("v_mul_f32 %0, %1, %2" : "=v"(q2) : "v"(o2), "v"(o2));
        asm("v_mul_f32 %0, %1, %2" : "=v"(q3) : "v"(o3), "v"(o3));
        ss = (q0 + q2) + (q1 + q3);
    }
#pragma unroll
    for (int st = 16; st > 0; st >>= 1) ss += __shfl_down(ss, st, 32);
    ss = __shfl(ss, 0, 32);
    const float inv_rms = rsqrtf(ss / 128.0f + rms_eps);

    const float y0 = o0 * inv_rms * ngam[lane + 0]  * w6d4_sigm(z[base + lane + 0]);
    const float y1 = o1 * inv_rms * ngam[lane + 32] * w6d4_sigm(z[base + lane + 32]);
    const float y2 = o2 * inv_rms * ngam[lane + 64] * w6d4_sigm(z[base + lane + 64]);
    const float y3 = o3 * inv_rms * ngam[lane + 96] * w6d4_sigm(z[base + lane + 96]);

    out[base + lane + 0]  = y0;
    out[base + lane + 32] = y1;
    out[base + lane + 64] = y2;
    out[base + lane + 96] = y3;
    if (xh) {
        xh[base + lane + 0]  = __float2half_rn(y0);
        xh[base + lane + 32] = __float2half_rn(y1);
        xh[base + lane + 64] = __float2half_rn(y2);
        xh[base + lane + 96] = __float2half_rn(y3);
    }
}

__global__ void __launch_bounds__(256, 4)
k_w6d4_silu_scale_f16(float* __restrict__ x, __half* __restrict__ xh, int n, float sc) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int)(blockDim.x * gridDim.x)) {
        const float v = w6d4_silu(x[i] * sc);
        x[i] = v;
        if (xh) xh[i] = __float2half_rn(v);
    }
}

__global__ void __launch_bounds__(256, 4)
k_w6d4_swiglu32_f16(const float* __restrict__ g, const float* __restrict__ u,
                    float* __restrict__ out, __half* __restrict__ xh, int n) {
    for (int i = (int)(blockIdx.x * blockDim.x + threadIdx.x); i < n;
         i += (int)(blockDim.x * gridDim.x)) {
        const float v = w6d4_silu(g[i]) * u[i];
        out[i] = v;
        if (xh) xh[i] = __float2half_rn(v);
    }
}

// Fast 0-ULP 256-elem binary-tree reduction: st=128,64,32 in LDS + st=16..1 in warp 0 (4 barriers vs 10).
__device__ __forceinline__ float w6d4_block_red_fast(float* sm, float v) {
    const int tid = (int)threadIdx.x;
    sm[tid] = v;
    __syncthreads();
    if (tid < 128) sm[tid] += sm[tid + 128];
    __syncthreads();
    if (tid < 64) sm[tid] += sm[tid + 64];
    __syncthreads();
    if (tid < 32) {
        float x = sm[tid] + sm[tid + 32];
#pragma unroll
        for (int st = 16; st > 0; st >>= 1) x += __shfl_down(x, st, 32);
        if (tid == 0) sm[0] = x;
    }
    __syncthreads();
    const float res = sm[0];
    __syncthreads();
    return res;
}

// 4x fewer barriers than k_w6d_hc_rms_inj_f16 (80 -> 20 barriers/tok), exact 0-ULP bit-for-bit!
template <int H, int HC>
__global__ void __launch_bounds__(256, 2)
k_w6d4_hc_rms_inj_f16(const float* __restrict__ R, const float* __restrict__ gamma,
                      const uint16_t* __restrict__ inj,
                      float* __restrict__ xn, __half* __restrict__ xh,
                      float* __restrict__ rs, float* __restrict__ inj_out,
                      int C, float rms_eps = 1e-6f) {
    static_assert(HC == 4, "k_w6d4_hc_rms_inj_f16 expects HC == 4");
    static_assert((H & 255) == 0, "k_w6d4_hc_rms_inj_f16 expects H multiple of 256");
    constexpr int DH = HC * H;
    __shared__ float4 sm4[256];  // 4 KB -> 2 WGs/CU; also reused as float[256] for ss
    float* sm = (float*)sm4;
    const int t = (int)blockIdx.x;
    if (t >= C) return;
    const int tid = (int)threadIdx.x;

    const float* Rt = R + (int64_t)t * DH;
    float* Xnt = xn + (int64_t)t * DH;
    __half* Xht = xh ? (xh + (int64_t)t * DH) : nullptr;
    const uint16_t* Inj0 = inj + (int64_t)0 * DH;
    const uint16_t* Inj1 = inj + (int64_t)1 * DH;
    const uint16_t* Inj2 = inj + (int64_t)2 * DH;
    const uint16_t* Inj3 = inj + (int64_t)3 * DH;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int c = 0; c < HC; ++c) {
        const int coff = c * H;
        const float* xs = Rt + coff;
        const float* gc = gamma + coff;
        float* os = Xnt + coff;
        __half* oh = Xht ? (Xht + coff) : nullptr;

        float ss = 0.0f;
        for (int i = tid; i < H; i += 256) {
            const float v = xs[i];
            ss += v * v;
        }
        ss = w6d4_block_red_fast(sm, ss);
        const float r = rsqrtf(ss / (float)H + rms_eps);
        if (tid == 0) rs[(int64_t)t * HC + c] = r;

        for (int i = tid; i < H; i += 256) {
            const float o = xs[i] * r * gc[i];
            os[i] = o;
            if (oh) oh[i] = __float2half_rn(o);
            const int j = coff + i;
            a0 = fmaf(w6d4_bf2f(Inj0[j]), o, a0);
            a1 = fmaf(w6d4_bf2f(Inj1[j]), o, a1);
            a2 = fmaf(w6d4_bf2f(Inj2[j]), o, a2);
            a3 = fmaf(w6d4_bf2f(Inj3[j]), o, a3);
        }
    }

    // Combined 4-channel exact 256-elem binary tree reduction in 3 barriers total (vs 40)!
    sm4[tid] = make_float4(a0, a1, a2, a3);
    __syncthreads();
    if (tid < 128) {
        const float4 p = sm4[tid], q = sm4[tid + 128];
        sm4[tid] = make_float4(p.x + q.x, p.y + q.y, p.z + q.z, p.w + q.w);
    }
    __syncthreads();
    if (tid < 64) {
        const float4 p = sm4[tid], q = sm4[tid + 64];
        sm4[tid] = make_float4(p.x + q.x, p.y + q.y, p.z + q.z, p.w + q.w);
    }
    __syncthreads();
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
// Bit 2: Single-Pass No-Split GQA-12 WMMA FlashAttention (`kSpl=1`)
//   - Grid: dim3(ns, 1), Block: 256 threads (8 warps)
//   - Eliminates 78 GB `Q.part` write/read, 16x `smQ` reloads, and `k_pfc_attn_merge`
//   - In-register `uint4` K/V double-buffer prefetch hides DRAM latency behind WMMA
//   - Fuses `(accO / sm_l) * sigm(gate)` -> `out` AND optional `xh` (`__half`) cache!
//   - 25.4 KB LDS -> 2 WGs/CU, 0 spills.
// ============================================================================
template <int KQH, int KHD, int KQW, int KOW, int KIDXW, int KMAXPOS, typename ArgsT, int KLKV = 1>
__global__ void __launch_bounds__(256, 2)
k_w6d4_attn_gqa12_nosplit(const ArgsT A, const float* __restrict__ qf,
                          const int* __restrict__ sel, const int* __restrict__ nsel,
                          int pos0, int nt, float* __restrict__ out, __half* __restrict__ xh) {
    constexpr int kGqa = KQH / KLKV;
    static_assert(KHD == 256, "k_w6d4_attn_gqa12_nosplit expects KHD == 256");
    static_assert(kGqa <= 16 && (KQH % KLKV) == 0, "k_w6d4_attn_gqa12_nosplit expects kGqa <= 16");
    const int tk = (int)blockIdx.x;
    if (tk >= nt) return;
    const int kvh = (KLKV == 1) ? 0 : (int)blockIdx.y;
    const int h0  = (KLKV == 1) ? 0 : (kvh * kGqa);
    const int tid = (int)threadIdx.x;   // 0..255
    const int wid = tid >> 5;           // 0..7
    const int lane = tid & 31;          // 0..31
    const int l16 = lane & 15;
    const int half = lane >> 4;

    const int nselv = nsel ? nsel[tk] : -1;
    const int sparse = (nselv > 0) ? 1 : 0;
    const int pos = pos0 + tk;
    const int n = sparse ? nselv : (pos + 1);
    const int* st = sel ? (sel + (int64_t)tk * KIDXW) : nullptr;

    __shared__ _Float16 smQ[16][258];
    __shared__ _Float16 smKV[16][258];
    __shared__ float    smS_red[8][16][16];
    __shared__ _Float16 smP[16][16];
    __shared__ float    sm_m[16];
    __shared__ float    sm_l[16];
    __shared__ float    sm_alpha[16];
    __shared__ int      smCell[2][16];

    const float* q_tok = qf + (int64_t)tk * KQW;
#pragma unroll
    for (int h = 0; h < kGqa; ++h) {
        const float v = q_tok[(size_t)(h0 + h) * 512 + tid];
        smQ[h][tid] = (_Float16)fmaxf(-65000.f, fminf(65000.f, v));
    }
    for (int h = kGqa; h < 16; ++h) smQ[h][tid] = (_Float16)0.0f;
    if (tid < 16) {
        sm_m[tid] = -1e30f;
        sm_l[tid] = 0.0f;
        sm_alpha[tid] = 0.0f;
    }

    v8f32_t accO[2] = {{0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f},
                       {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f}};

    const int ld_j = tid >> 4;    // 0..15
    const int ld_g = tid & 15;    // 0..15 -> dims [ld_g*16 .. ld_g*16+15]
    const int ld_d0 = ld_g * 16;
    const int ld_sg = ld_g >> 2;  // 0..3 (64-element int8 scale group)

    auto kv8_k_ptr = [&](int cell) -> const int8_t* { return gx::tp2::kv8_k(A, cell, kvh); };
    auto kv8_v_ptr = [&](int cell) -> const int8_t* { return gx::tp2::kv8_v(A, cell, kvh); };
    auto kv8_ks_val = [&](int cell, int g) -> float { return gx::tp2::kv8_ks(A, cell, g, kvh); };
    auto kv8_vs_val = [&](int cell, int g) -> float { return gx::tp2::kv8_vs(A, cell, g, kvh); };

    auto unpack_i8_to_sm = [&](uint4 packed, float sc, bool valid) {
        if (valid) {
            if constexpr (gx::tp2::kAllowNvfp4Kv) {
                if (A.kv_i8 == 2) {
                    gx::tp2::kv4_unpack_g16(packed.x, packed.y, sc, &smKV[ld_j][ld_d0]);
                    return;
                }
            }
            const uint32_t w0 = packed.x, w1 = packed.y, w2 = packed.z, w3 = packed.w;
            smKV[ld_j][ld_d0 +  0] = (_Float16)(sc * (float)(int8_t)(w0 & 0xFFu));
            smKV[ld_j][ld_d0 +  1] = (_Float16)(sc * (float)(int8_t)((w0 >> 8) & 0xFFu));
            smKV[ld_j][ld_d0 +  2] = (_Float16)(sc * (float)(int8_t)((w0 >> 16) & 0xFFu));
            smKV[ld_j][ld_d0 +  3] = (_Float16)(sc * (float)(int8_t)((w0 >> 24) & 0xFFu));
            smKV[ld_j][ld_d0 +  4] = (_Float16)(sc * (float)(int8_t)(w1 & 0xFFu));
            smKV[ld_j][ld_d0 +  5] = (_Float16)(sc * (float)(int8_t)((w1 >> 8) & 0xFFu));
            smKV[ld_j][ld_d0 +  6] = (_Float16)(sc * (float)(int8_t)((w1 >> 16) & 0xFFu));
            smKV[ld_j][ld_d0 +  7] = (_Float16)(sc * (float)(int8_t)((w1 >> 24) & 0xFFu));
            smKV[ld_j][ld_d0 +  8] = (_Float16)(sc * (float)(int8_t)(w2 & 0xFFu));
            smKV[ld_j][ld_d0 +  9] = (_Float16)(sc * (float)(int8_t)((w2 >> 8) & 0xFFu));
            smKV[ld_j][ld_d0 + 10] = (_Float16)(sc * (float)(int8_t)((w2 >> 16) & 0xFFu));
            smKV[ld_j][ld_d0 + 11] = (_Float16)(sc * (float)(int8_t)((w2 >> 24) & 0xFFu));
            smKV[ld_j][ld_d0 + 12] = (_Float16)(sc * (float)(int8_t)(w3 & 0xFFu));
            smKV[ld_j][ld_d0 + 13] = (_Float16)(sc * (float)(int8_t)((w3 >> 8) & 0xFFu));
            smKV[ld_j][ld_d0 + 14] = (_Float16)(sc * (float)(int8_t)((w3 >> 16) & 0xFFu));
            smKV[ld_j][ld_d0 + 15] = (_Float16)(sc * (float)(int8_t)((w3 >> 24) & 0xFFu));
        } else {
#pragma unroll
            for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
        }
    };

    if (n > 0) {
        const int cnt0 = min(16, n);
        if (tid < cnt0) smCell[0][tid] = sparse ? st[tid] : tid;
        __syncthreads();

        // Prologue: load K(tile 0) into smKV
        if (A.kv_i8) {
            uint4 k_raw = make_uint4(0, 0, 0, 0);
            float k_sc = 0.0f;
            if (ld_j < cnt0) {
                const int cell = smCell[0][ld_j];
                if constexpr (gx::tp2::kAllowNvfp4Kv) {
                    if (A.kv_i8 == 2) {
                        uint2 u2; __builtin_memcpy(&u2, kv8_k_ptr(cell) + ld_g * 8, 8);
                        k_raw.x = u2.x; k_raw.y = u2.y;
                        k_sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_ksp(A, cell, kvh), ld_g);
                    } else {
                        k_raw = *(const uint4*)(kv8_k_ptr(cell) + ld_d0);
                        k_sc = kv8_ks_val(cell, ld_sg);
                    }
                } else {
                    k_raw = *(const uint4*)(kv8_k_ptr(cell) + ld_d0);
                    k_sc = kv8_ks_val(cell, ld_sg);
                }
            }
            unpack_i8_to_sm(k_raw, k_sc, ld_j < cnt0);
        } else {
            if (ld_j < cnt0) {
                const int cell = smCell[0][ld_j];
                const __half* kr = A.kc + ((size_t)gx::tp2::kv_fp16_head(A, kvh) * KMAXPOS + (size_t)cell) * KHD + ld_d0;
#pragma unroll
                for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)__half2float(kr[k]);
            } else {
#pragma unroll
                for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
            }
        }
        __syncthreads();

        for (int t0 = 0; t0 < n; t0 += 16) {
            const int cur = (t0 >> 4) & 1;
            const int nxt = cur ^ 1;
            const int cnt = min(16, n - t0);
            const bool has_next = (t0 + 16 < n);
            const int cnt_nxt = has_next ? min(16, n - (t0 + 16)) : 0;

            // Issue V(cur) load into registers BEFORE Q@K^T WMMA (hides V DRAM latency!)
            uint4 v_raw = make_uint4(0, 0, 0, 0);
            float v_sc = 0.0f;
            if (A.kv_i8 && ld_j < cnt) {
                const int cell = smCell[cur][ld_j];
                if constexpr (gx::tp2::kAllowNvfp4Kv) {
                    if (A.kv_i8 == 2) {
                        uint2 u2; __builtin_memcpy(&u2, kv8_v_ptr(cell) + ld_g * 8, 8);
                        v_raw.x = u2.x; v_raw.y = u2.y;
                        v_sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_vsp(A, cell, kvh), ld_g);
                    } else {
                        v_raw = *(const uint4*)(kv8_v_ptr(cell) + ld_d0);
                        v_sc = kv8_vs_val(cell, ld_sg);
                    }
                } else {
                    v_raw = *(const uint4*)(kv8_v_ptr(cell) + ld_d0);
                    v_sc = kv8_vs_val(cell, ld_sg);
                }
            }
            if (has_next && tid < cnt_nxt) {
                smCell[nxt][tid] = sparse ? st[t0 + 16 + tid] : (t0 + 16 + tid);
            }

            // Step 1: Q @ K^T via 8 warps splitting D=256 (2 WMMAs/warp)
            v8f32_t s_acc = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int ks = 0; ks < 2; ++ks) {
                const int ko = wid * 32 + ks * 16;
                v16f16_t aq, bk;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    aq[k] = smQ[l16][ko + k];
                    bk[k] = smKV[l16][ko + k];
                }
                s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(aq, bk, s_acc);
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) smS_red[wid][i * 2 + half][l16] = s_acc[i];
            __syncthreads();

            // Step 2: Reduce 8 warps + Online Softmax (16 cells/head in one half-warp)
            {
                const int h = tid >> 4;
                const int j = tid & 15;
                if (h < kGqa) {
                    float sc = ((smS_red[0][h][j] + smS_red[1][h][j]) +
                                (smS_red[2][h][j] + smS_red[3][h][j])) +
                               ((smS_red[4][h][j] + smS_red[5][h][j]) +
                                (smS_red[6][h][j] + smS_red[7][h][j]));
                    sc = (j < cnt) ? (sc * 0.0625f) : -1e30f;

                    float tmax = sc;
                    tmax = fmaxf(tmax, __shfl_xor(tmax, 8, 32));
                    tmax = fmaxf(tmax, __shfl_xor(tmax, 4, 32));
                    tmax = fmaxf(tmax, __shfl_xor(tmax, 2, 32));
                    tmax = fmaxf(tmax, __shfl_xor(tmax, 1, 32));

                    const float mold = sm_m[h];
                    const float mnew = fmaxf(mold, tmax);
                    const float alpha = __expf(mold - mnew);
                    const float e = (j < cnt) ? __expf(sc - mnew) : 0.0f;

                    float tsum = e;
                    tsum += __shfl_xor(tsum, 8, 32);
                    tsum += __shfl_xor(tsum, 4, 32);
                    tsum += __shfl_xor(tsum, 2, 32);
                    tsum += __shfl_xor(tsum, 1, 32);

                    smP[h][j] = (_Float16)e;
                    if (j == 0) {
                        sm_alpha[h] = alpha;
                        sm_m[h] = mnew;
                        sm_l[h] = sm_l[h] * alpha + tsum;
                    }
                } else {
                    smP[h][j] = (_Float16)0.0f;
                    if (j == 0) sm_alpha[h] = 0.0f;
                }
            }

            // Step 3: Populate smKV with V(cur) (for kv_i8, v_raw is already in registers!)
            if (A.kv_i8) {
                unpack_i8_to_sm(v_raw, v_sc, ld_j < cnt);
            } else {
                if (ld_j < cnt) {
                    const int cell = smCell[cur][ld_j];
                    const __half* vr = A.vc + ((size_t)gx::tp2::kv_fp16_head(A, kvh) * KMAXPOS + (size_t)cell) * KHD + ld_d0;
#pragma unroll
                    for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)__half2float(vr[k]);
                } else {
#pragma unroll
                    for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
                }
            }
            __syncthreads();

            // Step 4: Rescale accO + P @ V WMMA (2 WMMAs/warp; keep peak VGPRs <= 96 for 2 WGs/CU)
            {
                v16f16_t ap;
#pragma unroll
                for (int j = 0; j < 16; ++j) ap[j] = smP[l16][j];

#pragma unroll
                for (int dt = 0; dt < 2; ++dt) {
                    if (t0 > 0) {
#pragma unroll
                        for (int i = 0; i < 8; ++i) accO[dt][i] *= sm_alpha[i * 2 + half];
                    }
                    const int col_d = wid * 32 + dt * 16 + l16;
                    v16f16_t bv;
#pragma unroll
                    for (int j = 0; j < 16; ++j) bv[j] = smKV[j][col_d];
                    accO[dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ap, bv, accO[dt]);
                }
            }
            __syncthreads();

            // Step 5: Load K(nxt) into smKV for next iteration
            if (has_next) {
                if (A.kv_i8) {
                    uint4 k_raw = make_uint4(0, 0, 0, 0);
                    float k_sc = 0.0f;
                    if (ld_j < cnt_nxt) {
                        const int cell = smCell[nxt][ld_j];
                        if constexpr (gx::tp2::kAllowNvfp4Kv) {
                            if (A.kv_i8 == 2) {
                                uint2 u2; __builtin_memcpy(&u2, kv8_k_ptr(cell) + ld_g * 8, 8);
                                k_raw.x = u2.x; k_raw.y = u2.y;
                                k_sc = gx::tp2::kv4_eff_sc(gx::tp2::kv8_ksp(A, cell, kvh), ld_g);
                            } else {
                                k_raw = *(const uint4*)(kv8_k_ptr(cell) + ld_d0);
                                k_sc = kv8_ks_val(cell, ld_sg);
                            }
                        } else {
                            k_raw = *(const uint4*)(kv8_k_ptr(cell) + ld_d0);
                            k_sc = kv8_ks_val(cell, ld_sg);
                        }
                    }
                    unpack_i8_to_sm(k_raw, k_sc, ld_j < cnt_nxt);
                } else {
                    if (ld_j < cnt_nxt) {
                        const int cell = smCell[nxt][ld_j];
                        const __half* kr = A.kc + ((size_t)gx::tp2::kv_fp16_head(A, kvh) * KMAXPOS + (size_t)cell) * KHD + ld_d0;
#pragma unroll
                        for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)__half2float(kr[k]);
                    } else {
#pragma unroll
                        for (int k = 0; k < 16; ++k) smKV[ld_j][ld_d0 + k] = (_Float16)0.0f;
                    }
                }
                __syncthreads();
            }
        }
    }

    // Fused Epilogue: (accO / sm_l) * sigm(gate) -> out (+ optional xh __half cache!)
#pragma unroll
    for (int dt = 0; dt < 2; ++dt) {
        const int col_d = wid * 32 + dt * 16 + l16;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int h = i * 2 + half;
            if (h < kGqa) {
                const float l = sm_l[h];
                const float g = q_tok[(size_t)(h0 + h) * 512 + KHD + col_d];
                const float val = (l > 0.0f ? (accO[dt][i] / l) : 0.0f) * w6d4_sigm(g);
                const int64_t oidx = (int64_t)tk * KOW + (size_t)(h0 + h) * KHD + col_d;
                out[oidx] = val;
                if (xh) xh[oidx] = __float2half_rn(val);
            }
        }
    }
}

}  // namespace gx_w6d4
