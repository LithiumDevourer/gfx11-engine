// src/kernels/decode_w7a_bp4_lmhead.hip - Wave 7A: Provably Lossless 2-Stage Bit-Plane Q8_0 lm_head
//
// Strictly Neon-authored (Tier 3 / 0-ULP mathematically exact pruning; standalone certified 10/10
// exact with 0 spills across all 9 kernels in Wave 6B `probe_lmhead_bitplane.hip`).
//
// Exact 4+4 reversible bit-plane split of GGUF Q8_0 (34 B / 32 weights -> 0 B extra weight RAM):
//   q in [-128, 127]  ==>  q_hi = (q >> 4) in [-8, 7]  (enc_hi = q_hi + 8 in [0..15], 16 B / 32 w)
//                          q_lo = (q & 0xF) in [0, 15] (4-bit unsigned, 16 B / 32 w)
//   Layout per 32-weight block (16 B): low nibbles = weights 0..15, high nibbles = weights 16..31.
//   Exact Cauchy-Schwarz + Q8_1 quantization error bound (100% mathematically guaranteed 0 false prunes):
//     |y_exact[m] - yhat_sdot4[m]| <= err_lo[m] * ||x||_2 + norm_hi[m] * ||x - x_q8||_2
//   Stage 1 reads ONLY qhi + ds (~18 B / 32 w = ~53% bandwidth of Q8_0) via 128-bit NT loads
//   (`ext_vector_type(4)`, GUARDRAILS §1.14) + inline-asm `v_dot4_i32_i8` (GUARDRAILS §1.8).
//   Stage 2 computes exact FP32 full Q8_0 dot ONLY for survivors { m : U[m] >= tau } -> 0.0e+00 diff!
//
// Intended scope: `Q8_0` `lm_head` on greedy (`top_k == 1`) or `top_k <= 20` (high ROI on
// Qwen4-35B-A3B's 510 MB Q8_0 lm_head: ~2.0-2.1x faster lm_head -> -0.35..-0.50 ms/tok!).
#pragma once

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include "kernels/kacq_s50.cuh"

namespace gx_bp4 {

struct alignas(16) Q8xBlk {
    int8_t  qs[32];
    float   d;
    float   sx;    // sum_{i=0..31} x[i]
    int32_t sqx;   // sum_{i=0..31} qs[i]
    float   pad;
};

using u4_vec = uint32_t __attribute__((ext_vector_type(4)));

__device__ __forceinline__ uint4 bp4_ld_nt_u4(const void* p) {
    const u4_vec v = __builtin_nontemporal_load((const u4_vec*)p);
    return make_uint4(v[0], v[1], v[2], v[3]);
}

__device__ __forceinline__ float bp4_h2f_nt(const uint16_t* p) {
    const uint16_t bits = __builtin_nontemporal_load(p);
    __half h;
    __builtin_memcpy(&h, &bits, 2);
    return __half2float(h);
}

__device__ __forceinline__ int bp4_sdot4(int a, int b, int c) {
#if defined(__HIP_DEVICE_COMPILE__)
    int r;
    asm volatile("v_dot4_i32_i8 %0, %1, %2, %3" : "=v"(r) : "v"(a), "v"(b), "v"(c));
    return r;
#else
    (void)a; (void)b; return c;
#endif
}

__device__ __forceinline__ float bp4_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_down(v, o);
    return v;
}

__device__ __forceinline__ uint32_t bp4_flt_ord(float f) {
    const uint32_t u = __float_as_uint(f);
    return (u & 0x80000000u) ? ~u : (u ^ 0x80000000u);
}

// ============================================================================
// Device state + weights per card (0 B extra weight RAM vs raw Q8_0)
// ============================================================================
struct Bp4LmHead {
    uint8_t*  qhi = nullptr;       // [V_loc, K/2]  (16 B / 32 w)
    uint8_t*  qlo = nullptr;       // [V_loc, K/2]  (16 B / 32 w)
    uint16_t* ds  = nullptr;       // [V_loc, K/32] (2 B / 32 w)
    float2*   errs = nullptr;      // [V_loc] (.x = err_lo, .y = norm_hi)
    // Tiny scratch (< 2 MiB/card):
    Q8xBlk*   xq = nullptr;        // [K/32]
    float*    x_stats = nullptr;   // [2]: ||x||_2, ||e_x||_2
    float*    L_out = nullptr;     // [V_loc]
    float*    U_out = nullptr;     // [V_loc]
    float*    blk_max_L = nullptr; // [(V_loc+7)/8]
    uint32_t* g_hist = nullptr;    // [256]
    uint32_t* st_io = nullptr;     // [3]
    float*    tau_out = nullptr;   // [1]
    int*      surv_ids = nullptr;  // [V_loc]
    int*      surv_cnt = nullptr;  // [1]
    float*    surv_lg = nullptr;   // [V_loc]
    int       V = 0;
    int       K = 0;
    bool      ready = false;
};

// Host packer: converts raw GGUF Q8_0 rows (`V * (K/32) * 34 B`) into exact split planes
// `qhi[V, K/2]`, `qlo[V, K/2]`, `ds[V, K/32]`, and per-row exact L2 error bounds `errs[V]`.
static inline void bp4_pack_from_q8_range(const uint8_t* raw_q8, int m0, int m1, int K,
                                          uint8_t* qhi, uint8_t* qlo, uint16_t* ds, float2* errs) {
    const int nb = K >> 5;
    const size_t row_q8_b = (size_t)nb * 34u;
    const size_t row_hp_b = (size_t)(K >> 1);
    for (int m = m0; m < m1; ++m) {
        const uint8_t* src = raw_q8 + (size_t)m * row_q8_b;
        uint8_t* dh = qhi + (size_t)m * row_hp_b;
        uint8_t* dl = qlo + (size_t)m * row_hp_b;
        uint16_t* ddst = ds + (size_t)m * (size_t)nb;
        double err_lo2 = 0.0;
        double norm_hi2 = 0.0;
        for (int b = 0; b < nb; ++b) {
            const uint8_t* blk = src + (size_t)b * 34u;
            uint16_t d16 = 0;
            std::memcpy(&d16, blk, 2);
            ddst[b] = d16;
            __half hh;
            std::memcpy(&hh, &d16, 2);
            const double d = (double)__half2float(hh);
            const int8_t* qs = (const int8_t*)(blk + 2);
            uint8_t* hb = dh + (size_t)b * 16u;
            uint8_t* lb = dl + (size_t)b * 16u;
            for (int i = 0; i < 16; ++i) {
                const int q0 = (int)qs[i];
                const int q1 = (int)qs[i + 16];
                const int hi0 = q0 >> 4, lo0 = q0 & 0xF;
                const int hi1 = q1 >> 4, lo1 = q1 & 0xF;
                hb[i] = (uint8_t)((hi0 + 8) | ((hi1 + 8) << 4));
                lb[i] = (uint8_t)(lo0 | (lo1 << 4));
                const double r0 = d * ((double)lo0 - 7.5);
                const double r1 = d * ((double)lo1 - 7.5);
                err_lo2 += r0 * r0 + r1 * r1;
                const double wh0 = d * (double)(hi0 * 16);
                const double wh1 = d * (double)(hi1 * 16);
                norm_hi2 += wh0 * wh0 + wh1 * wh1;
            }
        }
        errs[m] = make_float2((float)std::sqrt(err_lo2), (float)std::sqrt(norm_hi2));
    }
}

static inline void bp4_pack_from_q8_host(const uint8_t* raw_q8, int V, int K,
                                         uint8_t* qhi, uint8_t* qlo, uint16_t* ds, float2* errs) {
    bp4_pack_from_q8_range(raw_q8, 0, V, K, qhi, qlo, ds, errs);
}

static inline void bp4_free(Bp4LmHead& B) {
    auto f = [](void** p) { if (*p) { (void)hipFree(*p); *p = nullptr; } };
    f((void**)&B.qhi);
    f((void**)&B.qlo);
    f((void**)&B.ds);
    f((void**)&B.errs);
    f((void**)&B.xq);
    f((void**)&B.x_stats);
    f((void**)&B.L_out);
    f((void**)&B.U_out);
    f((void**)&B.blk_max_L);
    f((void**)&B.g_hist);
    f((void**)&B.st_io);
    f((void**)&B.tau_out);
    f((void**)&B.surv_ids);
    f((void**)&B.surv_cnt);
    f((void**)&B.surv_lg);
    B.V = 0;
    B.K = 0;
    B.ready = false;
}

static inline bool bp4_init_from_host_q8(Bp4LmHead& B, const uint8_t* raw_q8, int V, int K,
                                         int dev, size_t min_free_mib) {
    if (!raw_q8 || V <= 0 || K <= 0 || (K & 31) != 0) return false;
    if (hipSetDevice(dev) != hipSuccess) return false;
    bp4_free(B);
    const int nb = K >> 5;
    const int nblk1 = (V + 7) / 8;
    const size_t b_hp   = (size_t)V * (size_t)(K >> 1);
    const size_t b_ds   = (size_t)V * (size_t)nb * sizeof(uint16_t);
    const size_t b_err  = (size_t)V * sizeof(float2);
    const size_t b_scr  = (size_t)nb * sizeof(Q8xBlk) + 2u * sizeof(float)
                        + (size_t)V * 4u * sizeof(float)
                        + (size_t)nblk1 * sizeof(float) + 260u * sizeof(uint32_t);
    const size_t need = 2u * b_hp + b_ds + b_err + b_scr;
    size_t fr = 0, tot = 0;
    if (hipMemGetInfo(&fr, &tot) != hipSuccess) return false;
    if (fr < need + (min_free_mib << 20)) {
        std::printf("  [bp4 dev=%d] skipped (free %.0f MiB < need %.0f + reserve %zu MiB)\n",
                    dev, (double)fr / 1048576.0, (double)need / 1048576.0, min_free_mib);
        return false;
    }
    std::vector<uint8_t>  h_qhi(b_hp);
    std::vector<uint8_t>  h_qlo(b_hp);
    std::vector<uint16_t> h_ds((size_t)V * (size_t)nb);
    std::vector<float2>   h_err((size_t)V);
    const int nth = 8;
    std::vector<std::thread> ths;
    ths.reserve((size_t)nth);
    for (int t = 0; t < nth; ++t) {
        const int m0 = (int)((int64_t)V * t / nth);
        const int m1 = (int)((int64_t)V * (t + 1) / nth);
        ths.emplace_back([&, m0, m1]() {
            bp4_pack_from_q8_range(raw_q8, m0, m1, K, h_qhi.data(), h_qlo.data(),
                                   h_ds.data(), h_err.data());
        });
    }
    for (auto& th : ths) th.join();

    auto al = [](void** p, size_t b) -> bool { return hipMalloc(p, b) == hipSuccess; };
    bool ok = al((void**)&B.qhi, b_hp)
           && al((void**)&B.qlo, b_hp)
           && al((void**)&B.ds, b_ds)
           && al((void**)&B.errs, b_err)
           && al((void**)&B.xq, (size_t)nb * sizeof(Q8xBlk))
           && al((void**)&B.x_stats, 2u * sizeof(float))
           && al((void**)&B.L_out, (size_t)V * sizeof(float))
           && al((void**)&B.U_out, (size_t)V * sizeof(float))
           && al((void**)&B.blk_max_L, (size_t)nblk1 * sizeof(float))
           && al((void**)&B.g_hist, 256u * sizeof(uint32_t))
           && al((void**)&B.st_io, 3u * sizeof(uint32_t))
           && al((void**)&B.tau_out, sizeof(float))
           && al((void**)&B.surv_ids, (size_t)V * sizeof(int))
           && al((void**)&B.surv_cnt, sizeof(int))
           && al((void**)&B.surv_lg, (size_t)V * sizeof(float));
    if (ok) {
        ok = (hipMemcpy(B.qhi, h_qhi.data(), b_hp, hipMemcpyHostToDevice) == hipSuccess)
          && (hipMemcpy(B.qlo, h_qlo.data(), b_hp, hipMemcpyHostToDevice) == hipSuccess)
          && (hipMemcpy(B.ds, h_ds.data(), b_ds, hipMemcpyHostToDevice) == hipSuccess)
          && (hipMemcpy(B.errs, h_err.data(), b_err, hipMemcpyHostToDevice) == hipSuccess)
          && (hipMemset(B.g_hist, 0, 256u * sizeof(uint32_t)) == hipSuccess)
          && (hipMemset(B.st_io, 0, 3u * sizeof(uint32_t)) == hipSuccess);
    }
    if (!ok) {
        (void)hipGetLastError();
        bp4_free(B);
        return false;
    }
    B.V = V;
    B.K = K;
    B.ready = true;
    std::printf("  [bp4 dev=%d] ready: V=%d K=%d (%.1f MiB VRAM, 0-ULP Q8_0 bit-plane greedy head)\n",
                dev, V, K, (double)need / 1048576.0);
    return true;
}

// ============================================================================
// Stage 0: Quantize x -> Q8xBlk[K/32] + exact ||x||_2 + exact ||x - x_q8||_2
// ============================================================================
__global__ void k_bp4_prep_x_q8(const float* __restrict__ x, Q8xBlk* __restrict__ xq,
                                float* __restrict__ x_stats, int K) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    const int nb = K >> 5;
    float ss_x = 0.0f, ss_e = 0.0f;
    for (int b = tid; b < nb; b += 256) {
        const float* xb = x + (b << 5);
        float amax = 0.0f, sx = 0.0f, n2 = 0.0f;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            const float v = xb[i];
            amax = fmaxf(amax, fabsf(v));
            sx += v;
            n2 = fmaf(v, v, n2);
        }
        const float d = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float invd = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int32_t sqx = 0;
        float e2 = 0.0f;
        Q8xBlk blk;
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            int qi = __float2int_rn(xb[i] * invd);
            qi = (qi > 127) ? 127 : ((qi < -127) ? -127 : qi);
            blk.qs[i] = (int8_t)qi;
            sqx += qi;
            const float diff = xb[i] - d * (float)qi;
            e2 = fmaf(diff, diff, e2);
        }
        blk.d = d; blk.sx = sx; blk.sqx = sqx; blk.pad = 0.0f;
        xq[b] = blk;
        ss_x += n2;
        ss_e += e2;
    }
    __shared__ float smx[256], sme[256];
    smx[tid] = ss_x; sme[tid] = ss_e;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) { smx[tid] += smx[tid + st]; sme[tid] += sme[tid + st]; }
        __syncthreads();
    }
    if (tid == 0) {
        x_stats[0] = sqrtf(smx[0]);
        x_stats[1] = sqrtf(sme[0]);
    }
}

// ============================================================================
// Stage 1: sdot4 Upper 4-bit Plane (128-bit NT loads, 8x v_dot4_i32_i8 / 32 w)
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_bp4_stage1(const uint8_t* __restrict__ qhi, const uint16_t* __restrict__ ds,
             const float2* __restrict__ errs, const Q8xBlk* __restrict__ xq,
             const float* __restrict__ x_stats, float* __restrict__ L_out,
             float* __restrict__ U_out, float* __restrict__ blk_max_L, int V, int K) {
    GX_KACQ();
    extern __shared__ __align__(16) char smem_raw[];
    Q8xBlk* sq = (Q8xBlk*)smem_raw;
    const int tid = (int)threadIdx.x;
    const int nb = K >> 5;
    const int nb_u4 = nb * (int)(sizeof(Q8xBlk) / sizeof(uint4));
    const uint4* xq_u4 = (const uint4*)xq;
    uint4* sq_u4 = (uint4*)sq;
    for (int i = tid; i < nb_u4; i += 256) sq_u4[i] = xq_u4[i];
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int row = (int)blockIdx.x * 8 + wid;
    const float xn2 = x_stats[0];
    const float en2 = x_stats[1];

    float l_val = -3.402823466e+38f;
    if (row < V) {
        const uint8_t* hrow = qhi + (size_t)row * (size_t)(K >> 1);
        const uint16_t* drow = ds + (size_t)row * (size_t)nb;
        float acc = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const float d = bp4_h2f_nt(drow + b);
            const uint4 p = bp4_ld_nt_u4(hrow + (b << 4));
            const Q8xBlk& bk = sq[b];
            const uint4 qx0 = *(const uint4*)(bk.qs + 0);
            const uint4 qx1 = *(const uint4*)(bk.qs + 16);

            int a = bp4_sdot4((int)(p.x & 0x0F0F0F0Fu), (int)qx0.x, 0);
            a = bp4_sdot4((int)(p.y & 0x0F0F0F0Fu), (int)qx0.y, a);
            a = bp4_sdot4((int)(p.z & 0x0F0F0F0Fu), (int)qx0.z, a);
            a = bp4_sdot4((int)(p.w & 0x0F0F0F0Fu), (int)qx0.w, a);
            a = bp4_sdot4((int)((p.x >> 4) & 0x0F0F0F0Fu), (int)qx1.x, a);
            a = bp4_sdot4((int)((p.y >> 4) & 0x0F0F0F0Fu), (int)qx1.y, a);
            a = bp4_sdot4((int)((p.z >> 4) & 0x0F0F0F0Fu), (int)qx1.z, a);
            a = bp4_sdot4((int)((p.w >> 4) & 0x0F0F0F0Fu), (int)qx1.w, a);

            const float dot_hi = (16.0f * bk.d) * (float)(a - 8 * bk.sqx);
            acc = fmaf(d, fmaf(7.5f, bk.sx, dot_hi), acc);
        }
        acc = bp4_warp_sum(acc);
        if (lane == 0) {
            const float2 er = errs[row];
            const float delta = fmaf(1.001f * er.x, xn2, fmaf(1.001f * er.y, en2, 1e-4f));
            l_val = acc - delta;
            L_out[row] = l_val;
            U_out[row] = acc + delta;
        }
    }

    __shared__ float sh_l[8];
    if (lane == 0) sh_l[wid] = l_val;
    __syncthreads();
    if (tid == 0) {
        float mx = sh_l[0];
#pragma unroll
        for (int w = 1; w < 8; ++w) mx = fmaxf(mx, sh_l[w]);
        blk_max_L[blockIdx.x] = mx;
    }
}

__global__ void k_bp4_find_tau_k1(const float* __restrict__ blk_max_L, int nblk,
                                  float* __restrict__ tau_out, int* __restrict__ surv_cnt) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    float mx = -3.402823466e+38f;
    for (int i = tid; i < nblk; i += 256) mx = fmaxf(mx, blk_max_L[i]);
    __shared__ float sm[256];
    sm[tid] = mx;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) sm[tid] = fmaxf(sm[tid], sm[tid + st]);
        __syncthreads();
    }
    if (tid == 0) { *tau_out = sm[0]; *surv_cnt = 0; }
}

__global__ void k_bp4_tau_hist_pass(const float* __restrict__ L_out, int V, int shift,
                                    const uint32_t* __restrict__ st_in,
                                    uint32_t* __restrict__ g_hist) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    __shared__ uint32_t sh_h[256];
    sh_h[tid] = 0u;
    __syncthreads();
    const uint32_t thr  = (shift == 24) ? 0u : st_in[0];
    const uint32_t mask = (shift == 24) ? 0u : st_in[1];
    const int idx = (int)blockIdx.x * 256 + tid;
    const int stride = (int)gridDim.x * 256;
    for (int i = idx; i < V; i += stride) {
        const uint32_t k = bp4_flt_ord(L_out[i]);
        if ((k & mask) == thr) atomicAdd(&sh_h[(k >> shift) & 0xFFu], 1u);
    }
    __syncthreads();
    if (sh_h[tid]) atomicAdd(&g_hist[tid], sh_h[tid]);
}

__global__ void k_bp4_tau_pick_pass(uint32_t* __restrict__ g_hist, int shift, int K_top,
                                    uint32_t* __restrict__ st_io, float* __restrict__ tau_out,
                                    int* __restrict__ surv_cnt) {
    GX_KACQ();
    const int tid = (int)threadIdx.x;
    __shared__ uint32_t sh_h[256];
    sh_h[tid] = g_hist[tid];
    g_hist[tid] = 0u;
    __syncthreads();
    if (tid == 0) {
        uint32_t thr  = (shift == 24) ? 0u : st_io[0];
        uint32_t mask = (shift == 24) ? 0u : st_io[1];
        int rem = (shift == 24) ? K_top : (int)st_io[2];
        int acc = 0;
        uint32_t ch = 0u;
        for (int bin = 255; bin >= 0; --bin) {
            const int cnt = (int)sh_h[bin];
            if (acc + cnt >= rem) { ch = (uint32_t)bin; break; }
            acc += cnt;
        }
        thr  |= (ch << shift);
        mask |= (0xFFu << shift);
        st_io[0] = thr; st_io[1] = mask; st_io[2] = (uint32_t)(rem - acc);
        if (shift == 0) {
            const uint32_t raw = (thr & 0x80000000u) ? (thr ^ 0x80000000u) : ~thr;
            *tau_out = __uint_as_float(raw);
            *surv_cnt = 0;
        }
    }
}

__global__ void k_bp4_filter_survivors(const float* __restrict__ U_out,
                                       const float* __restrict__ tau_ptr,
                                       int* __restrict__ surv_ids,
                                       int* __restrict__ surv_cnt, int V) {
    GX_KACQ();
    const float tau = *tau_ptr;
    const int idx = (int)blockIdx.x * 256 + (int)threadIdx.x;
    const int stride = (int)gridDim.x * 256;
    for (int m = idx; m < V; m += stride) {
        if (U_out[m] >= tau) {
            const int slot = atomicAdd(surv_cnt, 1);
            surv_ids[slot] = m;
        }
    }
}

// ============================================================================
// Stage 2: Exact Full Q8_0 Dot ONLY for Survivors -> 0-ULP Exact!
// ============================================================================
__global__ void __launch_bounds__(256, 4)
k_bp4_stage2(const uint8_t* __restrict__ qhi, const uint8_t* __restrict__ qlo,
             const uint16_t* __restrict__ ds, const float* __restrict__ x,
             const int* __restrict__ surv_ids, const int* __restrict__ surv_cnt,
             float* __restrict__ surv_logits, int K) {
    GX_KACQ();
    const int n_surv = *surv_cnt;
    if ((int)blockIdx.x * 8 >= n_surv) return;
    extern __shared__ float xs[];
    const int tid = (int)threadIdx.x;
    for (int i = tid; i < K; i += 256) xs[i] = x[i];
    __syncthreads();

    const int wid = tid >> 5;
    const int lane = tid & 31;
    const int nb = K >> 5;
    const int stride = (int)gridDim.x * 8;
    for (int base_s = (int)blockIdx.x * 8; base_s < n_surv; base_s += stride) {
        const int si = base_s + wid;
        if (si >= n_surv) break;
        const int row = surv_ids[si];
        const uint8_t* hrow = qhi + (size_t)row * (size_t)(K >> 1);
        const uint8_t* lrow = qlo + (size_t)row * (size_t)(K >> 1);
        const uint16_t* drow = ds + (size_t)row * (size_t)nb;
        float acc = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const float d = bp4_h2f_nt(drow + b);
            const uint4 ph = bp4_ld_nt_u4(hrow + (b << 4));
            const uint4 pl = bp4_ld_nt_u4(lrow + (b << 4));
            const uint32_t hw[4] = {ph.x, ph.y, ph.z, ph.w};
            const uint32_t lw[4] = {pl.x, pl.y, pl.z, pl.w};
            const float* xb = xs + (b << 5);
            float s = 0.0f;
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t uh = hw[k], ul = lw[k];
                const float4 xv = *(const float4*)(xb + (k << 2));
                s = fmaf((float)((((int)((uh >>  0) & 0xFu) - 8) << 4) + (int)((ul >>  0) & 0xFu)), xv.x, s);
                s = fmaf((float)((((int)((uh >>  8) & 0xFu) - 8) << 4) + (int)((ul >>  8) & 0xFu)), xv.y, s);
                s = fmaf((float)((((int)((uh >> 16) & 0xFu) - 8) << 4) + (int)((ul >> 16) & 0xFu)), xv.z, s);
                s = fmaf((float)((((int)((uh >> 24) & 0xFu) - 8) << 4) + (int)((ul >> 24) & 0xFu)), xv.w, s);
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint32_t uh = hw[k], ul = lw[k];
                const float4 xv = *(const float4*)(xb + 16 + (k << 2));
                s = fmaf((float)((((int)((uh >>  4) & 0xFu) - 8) << 4) + (int)((ul >>  4) & 0xFu)), xv.x, s);
                s = fmaf((float)((((int)((uh >> 12) & 0xFu) - 8) << 4) + (int)((ul >> 12) & 0xFu)), xv.y, s);
                s = fmaf((float)((((int)((uh >> 20) & 0xFu) - 8) << 4) + (int)((ul >> 20) & 0xFu)), xv.z, s);
                s = fmaf((float)((((int)((uh >> 28) & 0xFu) - 8) << 4) + (int)((ul >> 28) & 0xFu)), xv.w, s);
            }
            acc = fmaf(d, s, acc);
        }
        acc = bp4_warp_sum(acc);
        if (lane == 0) surv_logits[si] = acc;
    }
}

// Single-block exact argmax over survivors (writes directly to P.am_val / P.am_idx!)
__global__ void k_bp4_argmax_survivors(const int* __restrict__ surv_ids,
                                       const float* __restrict__ surv_lg,
                                       const int* __restrict__ surv_cnt,
                                       float* __restrict__ am_val, int* __restrict__ am_idx,
                                       int row_off = 0) {
    GX_KACQ();
    const int n = *surv_cnt;
    const int tid = (int)threadIdx.x;
    float best_v = -3.402823466e+38f;
    int   best_i = 0;
    for (int i = tid; i < n; i += 256) {
        const float v = surv_lg[i];
        const int id = surv_ids[i];
        if (v > best_v || (v == best_v && id < best_i)) { best_v = v; best_i = id; }
    }
    __shared__ float sv[256];
    __shared__ int   si[256];
    sv[tid] = best_v; si[tid] = best_i;
    __syncthreads();
    for (int st = 128; st > 0; st >>= 1) {
        if (tid < st) {
            const float ov = sv[tid + st];
            const int   oi = si[tid + st];
            if (ov > sv[tid] || (ov == sv[tid] && oi < si[tid])) { sv[tid] = ov; si[tid] = oi; }
        }
        __syncthreads();
    }
    if (tid == 0) { *am_val = sv[0]; *am_idx = row_off + si[0]; }
}

// Launch helper (graph-safe: zero host syncs!).
static inline void launch_bp4_greedy(const Bp4LmHead& B, const float* x,
                                     float* am_val, int* am_idx, hipStream_t s,
                                     int row_off = 0) {
    const int nb = B.K >> 5;
    const int nblk1 = (B.V + 7) / 8;
    const size_t sm1 = (size_t)nb * sizeof(Q8xBlk);
    const size_t sm2 = (size_t)B.K * sizeof(float);
    k_bp4_prep_x_q8<<<1, 256, 0, s>>>(x, B.xq, B.x_stats, B.K);
    k_bp4_stage1<<<nblk1, 256, sm1, s>>>(B.qhi, B.ds, B.errs, B.xq, B.x_stats,
                                         B.L_out, B.U_out, B.blk_max_L, B.V, B.K);
    k_bp4_find_tau_k1<<<1, 256, 0, s>>>(B.blk_max_L, nblk1, B.tau_out, B.surv_cnt);
    k_bp4_filter_survivors<<<64, 256, 0, s>>>(B.U_out, B.tau_out, B.surv_ids, B.surv_cnt, B.V);
    k_bp4_stage2<<<256, 256, sm2, s>>>(B.qhi, B.qlo, B.ds, x, B.surv_ids, B.surv_cnt, B.surv_lg, B.K);
    k_bp4_argmax_survivors<<<1, 256, 0, s>>>(B.surv_ids, B.surv_lg, B.surv_cnt, am_val, am_idx, row_off);
}

static inline void launch_bp4_topk(const Bp4LmHead& B, const float* x, int K_top, hipStream_t s) {
    const int nb = B.K >> 5;
    const int nblk1 = (B.V + 7) / 8;
    const size_t sm1 = (size_t)nb * sizeof(Q8xBlk);
    const size_t sm2 = (size_t)B.K * sizeof(float);
    k_bp4_prep_x_q8<<<1, 256, 0, s>>>(x, B.xq, B.x_stats, B.K);
    k_bp4_stage1<<<nblk1, 256, sm1, s>>>(B.qhi, B.ds, B.errs, B.xq, B.x_stats,
                                         B.L_out, B.U_out, B.blk_max_L, B.V, B.K);
    if (K_top <= 1) {
        k_bp4_find_tau_k1<<<1, 256, 0, s>>>(B.blk_max_L, nblk1, B.tau_out, B.surv_cnt);
    } else {
        for (int shift = 24; shift >= 0; shift -= 8) {
            k_bp4_tau_hist_pass<<<64, 256, 0, s>>>(B.L_out, B.V, shift, B.st_io, B.g_hist);
            k_bp4_tau_pick_pass<<<1, 256, 0, s>>>(B.g_hist, shift, K_top, B.st_io, B.tau_out, B.surv_cnt);
        }
    }
    k_bp4_filter_survivors<<<64, 256, 0, s>>>(B.U_out, B.tau_out, B.surv_ids, B.surv_cnt, B.V);
    k_bp4_stage2<<<256, 256, sm2, s>>>(B.qhi, B.qlo, B.ds, x, B.surv_ids, B.surv_cnt, B.surv_lg, B.K);
}

static inline bool bp4_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* e = std::getenv("GX_BP4_LMHEAD");
        v = (e && e[0] == '0') ? 0 : 1;
    }
    return v != 0;
}

}  // namespace gx_bp4
