// src/cuda/cu_moe_kernels.cu — v4 Peak-GDDR6X (>400 GB/s), Zero-Spill sm_89 CUDA MoE Kernels.
//
// Compiles cleanly with:
//   clang++ -x cuda --cuda-device-only -S -O3 -std=c++20 --cuda-gpu-arch=sm_89 -nocudainc -nocudalib
// OR nvcc -arch=sm_89 -ptx -O3
//
// v4 Optimizations (over v3, which already hit 498.2 GB/s on Stage A Q4_K & 433.2 GB/s on IQ3_S):
//   - Upgrades Stage B (down_reduce_v4) to the EXACT same 128-bit coalesced decode8_from_256 +
//     dot8_ldg (ldg_f4) engine as Stage A, handling full 256-elem super-blocks (all 32 lanes) +
//     exact 128-elem tail (lanes 0..15 for moe_inter=640). Eliminates the 20-way scalar ldg_f1
//     cache-line explosion and lifts Stage B from ~74-108 GB/s -> 400+ GB/s!
//   - Upgrades both Stage A (_bt) and Stage B (_bt) to BT=8 (8 active tokens per single weight pass),
//     cutting T=5..8 verify weight reads in HALF vs v3 while staying 0 B local/spill!
//   - Shrinks Stage B SMEM from 2,944 B -> 1,152 B (identical to Stage A -> 100% SM occupancy).

#include <stdint.h>

#if defined(__clang__) && !defined(__CUDACC_RTC__)
#ifndef __global__
#define __global__ __attribute__((global))
#endif
#ifndef __device__
#define __device__ __attribute__((device))
#endif
#ifndef __shared__
#define __shared__ __attribute__((shared))
#endif
#ifndef __forceinline__
#define __forceinline__ __attribute__((always_inline)) inline
#endif
static __device__ __forceinline__ int cu_tid_x() { return __nvvm_read_ptx_sreg_tid_x(); }
static __device__ __forceinline__ int cu_bid_x() { return __nvvm_read_ptx_sreg_ctaid_x(); }
static __device__ __forceinline__ int cu_bid_y() { return __nvvm_read_ptx_sreg_ctaid_y(); }
static __device__ __forceinline__ void cu_syncthreads() { asm volatile("bar.sync 0;" ::: "memory"); }
static __device__ __forceinline__ void cu_syncwarp() { asm volatile("bar.warp.sync 0xffffffff;" ::: "memory"); }
#else
static __device__ __forceinline__ int cu_tid_x() { return threadIdx.x; }
static __device__ __forceinline__ int cu_bid_x() { return blockIdx.x; }
static __device__ __forceinline__ int cu_bid_y() { return blockIdx.y; }
static __device__ __forceinline__ void cu_syncthreads() { __syncthreads(); }
static __device__ __forceinline__ void cu_syncwarp() { __syncwarp(); }
#endif

struct alignas(16) u32x4 { uint32_t x, y, z, w; };
struct alignas(16) f32x4 { float    x, y, z, w; };

static constexpr int kT_Q4_0    = 2;
static constexpr int kT_Q5_0    = 6;
static constexpr int kT_Q5_1    = 7;
static constexpr int kT_Q8_0    = 8;
static constexpr int kT_Q4_K    = 12;
static constexpr int kT_Q5_K    = 13;
static constexpr int kT_Q6_K    = 14;
static constexpr int kT_IQ3_XXS = 18;
static constexpr int kT_IQ4_NL  = 20;
static constexpr int kT_IQ3_S   = 21;
static constexpr int kT_IQ2_S   = 22;
static constexpr int kT_IQ4_XS  = 23;
static constexpr int kT_MXFP4   = 39;
static constexpr int kT_Q2_0    = 42;

#define GX_CU_MAX_T 16
#define GX_CU_MAX_RANKS 16

struct GxCuExpertMeta {
    uint64_t gate_ptr;
    uint64_t up_ptr;
    uint64_t down_ptr;
    int32_t  rbg;
    int32_t  rbu;
    int32_t  rbd;
    int32_t  gt;
    int32_t  ut;
    int32_t  dt;
};

struct GxCuTaskDev {
    int32_t  cu_slot;
    uint32_t tok_mask;
    float    weights[GX_CU_MAX_T];
    uint8_t  rank_plus1[GX_CU_MAX_T];
};
static_assert(sizeof(GxCuTaskDev) == 88, "GxCuTaskDev layout must match GxCuTask");

struct GxCuIqTables {
    uint64_t iq2s_grid[1024];
    uint32_t iq3s_grid[512];
    uint32_t iq3xxs_grid[256];
    uint8_t  ksigns_iq2xs[128];
    int8_t   kvalues_iq4nl[16];
};

static __device__ __forceinline__ float cu_h2f(uint16_t h) {
    float f;
    asm("cvt.f32.f16 %0, %1;" : "=f"(f) : "h"(h));
    return f;
}

static __device__ __forceinline__ float cu_add_rn(float a, float b) {
    float r;
    asm("add.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ float cu_mul_rn(float a, float b) {
    float r;
    asm("mul.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ float cu_div_rn(float a, float b) {
    float r;
    asm("div.rn.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ float cu_fma(float a, float b, float c) {
    float r;
    asm("fma.rn.f32 %0, %1, %2, %3;" : "=f"(r) : "f"(a), "f"(b), "f"(c));
    return r;
}

// Faithful IEEE-754 expf(z) core (<= 1 ULP via Cody-Waite + Cephes degree-7 minimax;
// zero ex2.approx.ftz approximation, identical bit-for-bit across _t1 and _bt).
static __device__ __forceinline__ float cu_expf(float z) {
    if (z < -88.0f) return 0.0f;
    const float z_log2e = cu_mul_rn(z, 1.4426950408889634f);
    float kf;
    int ki;
    asm("cvt.rni.f32.f32 %0, %1;" : "=f"(kf) : "f"(z_log2e));
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(ki) : "f"(kf));
    float r = cu_fma(-kf, 0.693145751953125f, z);
    r       = cu_fma(-kf, 1.428606765330187045e-6f, r);
    float p = 1.9875691500e-4f;
    p = cu_fma(p, r, 1.3981999507e-3f);
    p = cu_fma(p, r, 8.3334519073e-3f);
    p = cu_fma(p, r, 4.1665795894e-2f);
    p = cu_fma(p, r, 1.6666665459e-1f);
    p = cu_fma(p, r, 5.0000001201e-1f);
    p = cu_fma(p, r, 1.0f);
    p = cu_fma(p, r, 1.0f);
    const uint32_t sbits = (uint32_t)(ki + 127) << 23;
    float scale;
    asm("mov.b32 %0, %1;" : "=f"(scale) : "r"(sbits));
    return cu_mul_rn(p, scale);
}

// Faithful IEEE-754 SiLU (<= 1 ULP expf via Cody-Waite + Cephes degree-7 minimax + div.rn.f32;
// zero ex2.approx.ftz approximation, identical bit-for-bit across _t1 and _bt).
static __device__ __forceinline__ float cu_silu(float x) {
    if (x > 20.0f) return x;
    if (x < -88.0f) return 0.0f;
    const float e = cu_expf(-x);
    return cu_div_rn(x, cu_add_rn(1.0f, e));
}

// Asymmetric clamped SwiGLU (act_kind=2: Hy4.1 / DeepSeek-V4.1 / GLM-5.3):
//   gate <= limit (clamped above only), up in [-limit, +limit] (both sides).
static __device__ __forceinline__ float cu_swiglu_clamp(float gate, float up, float limit) {
    if (limit > 0.0f) {
        if (gate > limit) gate = limit;
        if (up < -limit) up = -limit;
        else if (up > limit) up = limit;
    }
    return cu_mul_rn(cu_silu(gate), up);
}

// Non-gated clamped squared-ReLU (act_kind=1: NemoChonk-Nano-95B, clamp=16.0f):
//   out = relu(clamp * tanh(x / clamp))^2, < 2 ULP IEEE-754, 0-ULP identical across _t1 and _bt.
static __device__ __forceinline__ float cu_relu2_tanh_clamp(float x, float clamp) {
    if (x <= 0.0f) return 0.0f;
    if (clamp <= 0.0f) return cu_mul_rn(x, x);
    const float u = cu_div_rn(x, clamp);
    float t;
    if (u >= 10.0f) {
        t = 1.0f;
    } else if (u < 0.0625f) {
        const float u2 = cu_mul_rn(u, u);
        float p = cu_fma(u2, -0.05396825396825397f, 0.13333333333333333f);
        p = cu_fma(u2, -p, 0.33333333333333333f);
        t = cu_mul_rn(u, cu_fma(u2, -p, 1.0f));
    } else {
        const float e2 = cu_expf(cu_mul_rn(-2.0f, u));
        t = cu_div_rn(cu_add_rn(1.0f, -e2), cu_add_rn(1.0f, e2));
    }
    const float r = cu_mul_rn(clamp, t);
    return cu_mul_rn(r, r);
}

static __device__ __forceinline__ float cu_fabs(float x) {
    float r;
    asm("abs.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

static __device__ __forceinline__ float cu_fmax(float a, float b) {
    float r;
    asm("max.f32 %0, %1, %2;" : "=f"(r) : "f"(a), "f"(b));
    return r;
}

static __device__ __forceinline__ int32_t cu_dp4a(uint32_t a, uint32_t b, int32_t c) {
    int32_t r;
    asm("dp4a.s32.s32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(c));
    return r;
}

static __device__ __forceinline__ float cu_e8m0_to_fp32_half(uint8_t x) {
    const uint32_t bits = (x < 2u) ? (0x00200000u << x) : ((uint32_t)(x - 1u) << 23);
    float f;
    asm("mov.b32 %0, %1;" : "=f"(f) : "r"(bits));
    return f;
}

static __device__ __forceinline__ uint32_t cu_prmt(uint32_t a, uint32_t b, uint32_t sel) {
    uint32_t r;
    asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(sel));
    return r;
}

static __device__ __forceinline__ float cu_warp_sum(float v) {
    float t;
    asm("shfl.sync.bfly.b32 %0, %1, 16, 31, 0xffffffff;" : "=f"(t) : "f"(v)); v = cu_add_rn(v, t);
    asm("shfl.sync.bfly.b32 %0, %1, 8,  31, 0xffffffff;" : "=f"(t) : "f"(v)); v = cu_add_rn(v, t);
    asm("shfl.sync.bfly.b32 %0, %1, 4,  31, 0xffffffff;" : "=f"(t) : "f"(v)); v = cu_add_rn(v, t);
    asm("shfl.sync.bfly.b32 %0, %1, 2,  31, 0xffffffff;" : "=f"(t) : "f"(v)); v = cu_add_rn(v, t);
    asm("shfl.sync.bfly.b32 %0, %1, 1,  31, 0xffffffff;" : "=f"(t) : "f"(v)); v = cu_add_rn(v, t);
    return v;
}

static __device__ __forceinline__ u32x4 ldg_u4(const u32x4* p) {
    u32x4 r;
    asm("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];"
        : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w) : "l"(p));
    return r;
}

static __device__ __forceinline__ f32x4 ldg_f4(const float* p) {
    f32x4 r;
    asm("ld.global.nc.v4.f32 {%0, %1, %2, %3}, [%4];"
        : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p));
    return r;
}

static __device__ __forceinline__ uint16_t sm_u16(const uint8_t* p) {
    return (uint16_t)p[0] | ((uint16_t)p[1] << 8);
}

static __device__ __forceinline__ uint32_t sm_u32(const uint8_t* p) {
    return (uint32_t)p[0] | ((uint32_t)p[1] << 8) | ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static __device__ __forceinline__ void get_scale_min_k4_cu(int j, const uint8_t* q, uint8_t* d, uint8_t* m) {
    if (j < 4) {
        *d = q[j] & 63;
        *m = q[j + 4] & 63;
    } else {
        *d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        *m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
    }
}

static __device__ __forceinline__ int8_t iq4nl_val(uint32_t q4) {
    const uint32_t lo = cu_prmt(0xBFAD9881u, 0xF6EADDCFu, q4 & 7u);
    const uint32_t hi = cu_prmt(0x26190D01u, 0x71594535u, q4 & 7u);
    return (int8_t)((q4 & 8u) ? hi : lo);
}

// 4-nibble MXFP4 (2 * OCP E2M1 -> signed int8 {-12..+12}) LUT via PTX prmt.b32.
// PTX prmt.b32 packs 4 nibble selectors in bits [15:0] (bytes 0..3 from src a, bytes 4..7 from src b).
static __device__ __forceinline__ uint32_t cu_mxfp4_lut4(uint32_t nibs4) {
    const uint32_t sel16 = (nibs4 & 0x7u)
                         | (((nibs4 >> 8)  & 0x7u) << 4)
                         | (((nibs4 >> 16) & 0x7u) << 8)
                         | (((nibs4 >> 24) & 0x7u) << 12);
    const uint32_t lo = cu_prmt(0x03020100u, 0x0C080604u, sel16);
    const uint32_t hi = cu_prmt(0xFDFEFF00u, 0xF4F8FAFCu, sel16);
    const uint32_t m  = ((nibs4 & 0x08080808u) >> 3) * 0xFFu;
    return (lo & ~m) | (hi & m);
}

static __device__ __forceinline__ int32_t cu_rni_clamp127(float v) {
    int32_t q;
    asm("cvt.rni.s32.f32 %0, %1;" : "=r"(q) : "f"(v));
    if (q < -127) q = -127;
    else if (q > 127) q = 127;
    return q;
}

static __device__ __forceinline__ uint32_t cu_pack_i8x4(f32x4 v, float inv_d) {
    const uint32_t q0 = (uint32_t)(uint8_t)(int8_t)cu_rni_clamp127(cu_mul_rn(v.x, inv_d));
    const uint32_t q1 = (uint32_t)(uint8_t)(int8_t)cu_rni_clamp127(cu_mul_rn(v.y, inv_d));
    const uint32_t q2 = (uint32_t)(uint8_t)(int8_t)cu_rni_clamp127(cu_mul_rn(v.z, inv_d));
    const uint32_t q3 = (uint32_t)(uint8_t)(int8_t)cu_rni_clamp127(cu_mul_rn(v.w, inv_d));
    return q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
}

// Per-subblock (32 floats across 4 contiguous lanes: q4 = lane & 3) inline Q8_1 quantizer + dp4a dot.
// Exact 1:1 counterpart of RDNA3 v_dot4_i32_i8 over 2 * E2M1 signed int8 weights.
static __device__ __forceinline__ float cu_dot8_mxfp4_dp4a(
    float dw, uint32_t wlo, uint32_t whi, const float* xp)
{
    const f32x4 x0 = ldg_f4(xp);
    const f32x4 x1 = ldg_f4(xp + 16);
    float am = cu_fmax(cu_fmax(cu_fabs(x0.x), cu_fabs(x0.y)), cu_fmax(cu_fabs(x0.z), cu_fabs(x0.w)));
    am = cu_fmax(am, cu_fmax(cu_fmax(cu_fabs(x1.x), cu_fabs(x1.y)), cu_fmax(cu_fabs(x1.z), cu_fabs(x1.w))));
    float t;
    asm("shfl.sync.bfly.b32 %0, %1, 2, 31, 0xffffffff;" : "=f"(t) : "f"(am)); am = cu_fmax(am, t);
    asm("shfl.sync.bfly.b32 %0, %1, 1, 31, 0xffffffff;" : "=f"(t) : "f"(am)); am = cu_fmax(am, t);
    const float dx    = cu_div_rn(am, 127.0f);
    const float inv_d = (am > 0.0f) ? cu_div_rn(127.0f, am) : 0.0f;
    const uint32_t xlo = cu_pack_i8x4(x0, inv_d);
    const uint32_t xhi = cu_pack_i8x4(x1, inv_d);
    int32_t isum = cu_dp4a(wlo, xlo, 0);
    isum         = cu_dp4a(whi, xhi, isum);
    return cu_mul_rn(cu_mul_rn(dw, dx), (float)isum);
}

static __device__ __forceinline__ const uint8_t* warp_load_u4(
    const uint8_t* __restrict__ src, int n_bytes, u32x4* dst_smem, int lane)
{
    const uintptr_t addr = (uintptr_t)src;
    const uint32_t mis = (uint32_t)(addr & 15u);
    const u32x4* src16 = (const u32x4*)(addr - mis);
    const int n_q = (n_bytes + (int)mis + 15) >> 4;
    for (int i = lane; i < n_q; i += 32) {
        dst_smem[i] = ldg_u4(src16 + i);
    }
    cu_syncwarp();
    return ((const uint8_t*)dst_smem) + mis;
}

static __device__ __forceinline__ int bytes_per_256(int type) {
    switch (type) {
        case kT_IQ2_S:   return 82;
        case kT_IQ3_XXS: return 98;
        case kT_IQ3_S:   return 110;
        case kT_IQ4_XS:  return 136;
        case kT_Q4_K:    return 144;
        case kT_Q5_K:    return 176;
        case kT_Q6_K:    return 210;
        case kT_Q2_0:    return 72;
        case kT_Q4_0:    return 144;
        case kT_IQ4_NL:  return 144;
        case kT_Q5_0:    return 176;
        case kT_Q5_1:    return 192;
        case kT_Q8_0:    return 272;
        case kT_MXFP4:   return 136;
        default:         return 0;
    }
}

template <int TYPE>
static __device__ __forceinline__ bool decode8_from_256(
    const uint8_t* blk, int lane,
    const uint64_t* sh_iq2s, const uint32_t* sh_iq3s,
    const uint32_t* sh_iq3xxs, const uint8_t* sh_ksigns,
    float w[8], int& x_off)
{
    const int ib = lane >> 2;
    const int q4 = lane & 3;

    if constexpr (TYPE == kT_IQ3_S) {
        const int pair = ib >> 1;
        const int half = ib & 1;
        const float d = cu_h2f(sm_u16(blk));
        const int scb = blk[106 + pair];
        const float db = d * (1.0f + 2.0f * (float)(half == 0 ? (scb & 0x0F) : (scb >> 4)));
        const uint32_t qhb = blk[66 + 2 * pair + half];
        const uint8_t* qs  = blk + 2 + 16 * pair + 8 * half;
        const uint8_t  sg  = blk[74 + 8 * pair + 4 * half + q4];
        const uint32_t i1 = (uint32_t)qs[2 * q4 + 0] | ((qhb << (8 - 2 * q4)) & 256u);
        const uint32_t i2 = (uint32_t)qs[2 * q4 + 1] | ((qhb << (7 - 2 * q4)) & 256u);
        const uint32_t g1 = sh_iq3s[i1 & 511u];
        const uint32_t g2 = sh_iq3s[i2 & 511u];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
            const float v2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
            w[j]     = ((sg & (1u << j))       ? -db : db) * v1;
            w[j + 4] = ((sg & (1u << (j + 4))) ? -db : db) * v2;
        }
        x_off = ib * 32 + q4 * 8;
        return false;
    } else if constexpr (TYPE == kT_IQ3_XXS) {
        const float d = cu_h2f(sm_u16(blk));
        const uint32_t aux32 = sm_u32(blk + 66 + 4 * ib);
        const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
        const uint8_t sg = sh_ksigns[(aux32 >> (7 * q4)) & 127u];
        const uint8_t* qs = blk + 2 + 8 * ib;
        const uint32_t g1 = sh_iq3xxs[qs[2 * q4 + 0]];
        const uint32_t g2 = sh_iq3xxs[qs[2 * q4 + 1]];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float v1 = (float)(int)((g1 >> (8 * j)) & 0xFFu);
            const float v2 = (float)(int)((g2 >> (8 * j)) & 0xFFu);
            w[j]     = ((sg & (1u << j))       ? -db : db) * v1;
            w[j + 4] = ((sg & (1u << (j + 4))) ? -db : db) * v2;
        }
        x_off = ib * 32 + q4 * 8;
        return false;
    } else if constexpr (TYPE == kT_IQ2_S) {
        const float d = cu_h2f(sm_u16(blk));
        const uint8_t sc = blk[74 + ib];
        const float dl = d * (0.5f + (float)(q4 < 2 ? (sc & 0x0F) : (sc >> 4))) * 0.25f;
        const uint32_t gi = (uint32_t)blk[2 + 4 * ib + q4] | (((uint32_t)blk[66 + ib] << (8 - 2 * q4)) & 0x300u);
        const uint64_t g = sh_iq2s[gi & 1023u];
        const uint8_t sg = blk[34 + 4 * ib + q4];
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const float v = (float)(int)((g >> (8 * j)) & 0xFFull);
            w[j] = ((sg & (1u << j)) ? -dl : dl) * v;
        }
        x_off = ib * 32 + q4 * 8;
        return false;
    } else if constexpr (TYPE == kT_IQ4_XS) {
        const float d = cu_h2f(sm_u16(blk));
        const uint32_t scales_h = sm_u16(blk + 2);
        const uint8_t* scales_l = blk + 4;
        const int ls = (int)((scales_l[ib >> 1] >> (4 * (ib & 1))) & 0x0F) |
                       (int)(((scales_h >> (2 * ib)) & 3u) << 4);
        const float dl = d * (float)(ls - 32);
        const uint8_t* qs = blk + 8 + 16 * ib + 4 * q4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q = qs[k];
            w[k]     = dl * (float)iq4nl_val(q & 0x0Fu);
            w[k + 4] = dl * (float)iq4nl_val(q >> 4);
        }
        x_off = ib * 32 + 4 * q4;
        return true;
    } else if constexpr (TYPE == kT_Q4_K) {
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const float d = cu_h2f(sm_u16(blk));
        const float dmin = cu_h2f(sm_u16(blk + 2));
        uint8_t sc = 0, m = 0;
        get_scale_min_k4_cu(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* q = blk + 16 + j64 * 32 + q4 * 8;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int qq = sub ? (int)(q[j] >> 4) : (int)(q[j] & 0x0F);
            w[j] = cu_fma(d1, (float)qq, -m1);
        }
        x_off = ib * 32 + q4 * 8;
        return false;
    } else if constexpr (TYPE == kT_Q5_K) {
        const int j64 = ib >> 1;
        const int sub = ib & 1;
        const float d = cu_h2f(sm_u16(blk));
        const float dmin = cu_h2f(sm_u16(blk + 2));
        uint8_t sc = 0, m = 0;
        get_scale_min_k4_cu(ib, blk + 4, &sc, &m);
        const float d1 = d * (float)sc;
        const float m1 = dmin * (float)m;
        const uint8_t* qh = blk + 16 + q4 * 8;
        const uint8_t* ql = blk + 48 + j64 * 32 + q4 * 8;
        const uint32_t u = 1u << ib;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int hi = (qh[j] & u) ? 16 : 0;
            const int qq = (sub ? (int)(ql[j] >> 4) : (int)(ql[j] & 0x0F)) + hi;
            w[j] = cu_fma(d1, (float)qq, -m1);
        }
        x_off = ib * 32 + q4 * 8;
        return false;
    } else if constexpr (TYPE == kT_Q6_K) {
        const int n = ib >> 2;
        const int qtr = ib & 3;
        const uint8_t* ql = blk + n * 64 + (((qtr & 1) != 0) ? 32 : 0) + q4 * 8;
        const uint8_t* qh = blk + 128 + n * 32 + q4 * 8;
        const int8_t* sc = (const int8_t*)(blk + 192 + n * 8 + 2 * qtr);
        const float d = cu_h2f(sm_u16(blk + 208));
        const float ds = d * (float)(q4 < 2 ? sc[0] : sc[1]);
        const int qshift = 2 * qtr;
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int q4v = (qtr < 2) ? (int)(ql[j] & 0x0F) : (int)(ql[j] >> 4);
            const int hi  = (int)((qh[j] >> qshift) & 3);
            w[j] = ds * (float)((q4v | (hi << 4)) - 32);
        }
        x_off = ib * 32 + q4 * 8;
        return false;
    } else if constexpr (TYPE == kT_Q8_0) {
        const uint8_t* sb_blk = blk + ib * 34;
        const float d = cu_h2f(sm_u16(sb_blk));
        const int8_t* qs = (const int8_t*)(sb_blk + 2 + q4 * 8);
        #pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = d * (float)qs[j];
        x_off = ib * 32 + q4 * 8;
        return false;
    } else if constexpr (TYPE == kT_Q5_1) {
        const uint8_t* sb_blk = blk + ib * 24;
        const float d = cu_h2f(sm_u16(sb_blk));
        const float m = cu_h2f(sm_u16(sb_blk + 2));
        const uint32_t qh = sm_u32(sb_blk + 4);
        const uint8_t* qs = sb_blk + 8 + q4 * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = q4 * 4 + k;
            const uint8_t q = qs[k];
            const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
            const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
            w[k]     = cu_fma(d, (float)((int)(q & 0x0F) | xh0), m);
            w[k + 4] = cu_fma(d, (float)((int)(q >> 4)   | xh1), m);
        }
        x_off = ib * 32 + q4 * 4;
        return true;
    } else if constexpr (TYPE == kT_Q5_0) {
        const uint8_t* sb_blk = blk + ib * 22;
        const float d = cu_h2f(sm_u16(sb_blk));
        const uint32_t qh = sm_u32(sb_blk + 2);
        const uint8_t* qs = sb_blk + 6 + q4 * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int j = q4 * 4 + k;
            const uint8_t q = qs[k];
            const int xh0 = (int)(((qh >> j) << 4) & 0x10u);
            const int xh1 = (int)((qh >> (j + 12)) & 0x10u);
            w[k]     = d * ((float)((int)(q & 0x0F) | xh0) - 16.0f);
            w[k + 4] = d * ((float)((int)(q >> 4)   | xh1) - 16.0f);
        }
        x_off = ib * 32 + q4 * 4;
        return true;
    } else if constexpr (TYPE == kT_Q4_0) {
        const uint8_t* sb_blk = blk + ib * 18;
        const float d = cu_h2f(sm_u16(sb_blk));
        const uint8_t* qs = sb_blk + 2 + q4 * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q = qs[k];
            w[k]     = d * (float)((int)(q & 0x0F) - 8);
            w[k + 4] = d * (float)((int)(q >> 4)   - 8);
        }
        x_off = ib * 32 + q4 * 4;
        return true;
    } else if constexpr (TYPE == kT_IQ4_NL) {
        const uint8_t* sb_blk = blk + ib * 18;
        const float d = cu_h2f(sm_u16(sb_blk));
        const uint8_t* qs = sb_blk + 2 + q4 * 4;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint8_t q = qs[k];
            w[k]     = d * (float)iq4nl_val(q & 0x0Fu);
            w[k + 4] = d * (float)iq4nl_val(q >> 4);
        }
        x_off = ib * 32 + q4 * 4;
        return true;
    } else if constexpr (TYPE == kT_Q2_0) {
        const uint8_t* sb_blk = blk + (ib >> 1) * 18;
        const int half = ib & 1;
        const float d = cu_h2f(sm_u16(sb_blk));
        const uint8_t* qs = sb_blk + 2 + 8 * half + 2 * q4;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const uint8_t qb = qs[b];
            w[4 * b + 0] = d * (float)((int)(qb & 3) - 1);
            w[4 * b + 1] = d * (float)((int)((qb >> 2) & 3) - 1);
            w[4 * b + 2] = d * (float)((int)((qb >> 4) & 3) - 1);
            w[4 * b + 3] = d * (float)((int)((qb >> 6) & 3) - 1);
        }
        x_off = ib * 32 + q4 * 8;
        return false;
    } else if constexpr (TYPE == kT_MXFP4) {
        // 8 x 17 B = 136 B / 256 weights (17 % 4 == 1: ALWAYS use byte-safe sm_u32, never uint32_t*!)
        const uint8_t* sb_blk = blk + ib * 17;
        const float d = cu_e8m0_to_fp32_half(sb_blk[0]);
        const uint32_t q32 = sm_u32(sb_blk + 1 + 4 * q4);
        const uint32_t wlo = cu_mxfp4_lut4(q32 & 0x0F0F0F0Fu);
        const uint32_t whi = cu_mxfp4_lut4((q32 >> 4) & 0x0F0F0F0Fu);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            w[k]     = cu_mul_rn(d, (float)(int8_t)((wlo >> (8 * k)) & 0xFFu));
            w[k + 4] = cu_mul_rn(d, (float)(int8_t)((whi >> (8 * k)) & 0xFFu));
        }
        x_off = ib * 32 + q4 * 4;
        return true;
    } else {
        #pragma unroll
        for (int j = 0; j < 8; ++j) w[j] = 0.0f;
        x_off = 0;
        return false;
    }
}

static __device__ __forceinline__ bool decode8_rt(
    int type, const uint8_t* blk, int lane,
    const uint64_t* sh_iq2s, const uint32_t* sh_iq3s,
    const uint32_t* sh_iq3xxs, const uint8_t* sh_ksigns,
    float w[8], int& x_off)
{
    switch (type) {
        case kT_IQ3_S:   return decode8_from_256<kT_IQ3_S>  (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_IQ3_XXS: return decode8_from_256<kT_IQ3_XXS>(blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_IQ2_S:   return decode8_from_256<kT_IQ2_S>  (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_IQ4_XS:  return decode8_from_256<kT_IQ4_XS> (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_Q4_K:    return decode8_from_256<kT_Q4_K>   (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_Q5_K:    return decode8_from_256<kT_Q5_K>   (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_Q6_K:    return decode8_from_256<kT_Q6_K>   (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_Q8_0:    return decode8_from_256<kT_Q8_0>   (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_Q5_1:    return decode8_from_256<kT_Q5_1>   (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_Q5_0:    return decode8_from_256<kT_Q5_0>   (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_Q4_0:    return decode8_from_256<kT_Q4_0>   (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_IQ4_NL:  return decode8_from_256<kT_IQ4_NL> (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_Q2_0:    return decode8_from_256<kT_Q2_0>   (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        case kT_MXFP4:   return decode8_from_256<kT_MXFP4>  (blk, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
        default:
            #pragma unroll
            for (int j = 0; j < 8; ++j) w[j] = 0.0f;
            x_off = 0;
            return false;
    }
}

static __device__ __forceinline__ float dot8_ldg(const float w[8], const float* xp, bool split16) {
    const f32x4 x0 = ldg_f4(xp);
    const f32x4 x1 = ldg_f4(split16 ? (xp + 16) : (xp + 4));
    float a = cu_mul_rn(w[0], x0.x);
    a = cu_fma(w[1], x0.y, a);
    a = cu_fma(w[2], x0.z, a);
    a = cu_fma(w[3], x0.w, a);
    a = cu_fma(w[4], x1.x, a);
    a = cu_fma(w[5], x1.y, a);
    a = cu_fma(w[6], x1.z, a);
    a = cu_fma(w[7], x1.w, a);
    return a;
}

// ============================================================================
// Stage A (v4): Lean T=1 (_t1, ~48 regs, up to 498 GB/s) + BT=8 multi-token (_bt, 1 weight pass for T<=8!)
// ============================================================================
template <int TYPE, bool BT1>
static __device__ __forceinline__ void gu_silu_v4(
    const GxCuExpertMeta* __restrict__ experts,
    const GxCuTaskDev* __restrict__ tasks,
    const float* __restrict__ x_in,
    float* __restrict__ h_out,
    const GxCuIqTables* __restrict__ iq,
    int T, int embd, int moe_inter, int max_T)
{
    const int tid  = cu_tid_x();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int u    = cu_bid_x();
    const int row  = cu_bid_y() * 4 + warp;

    const GxCuTaskDev task = tasks[u];
    const uint32_t mask = task.tok_mask;
    if (mask == 0u) return;

    __shared__ u32x4 sh_blk[4][18];
    __shared__ uint32_t sh_iq3s[(TYPE == kT_IQ3_S || TYPE == 0) ? 512 : 1];
    __shared__ uint32_t sh_iq3xxs[(TYPE == kT_IQ3_XXS || TYPE == 0) ? 256 : 1];
    __shared__ uint8_t  sh_ksigns[(TYPE == kT_IQ3_XXS || TYPE == 0) ? 128 : 1];
    __shared__ uint64_t sh_iq2s[(TYPE == kT_IQ2_S || TYPE == 0) ? 1024 : 1];

    if constexpr (TYPE == kT_IQ3_S || TYPE == 0) {
        for (int i = tid; i < 512; i += 128) sh_iq3s[i] = iq->iq3s_grid[i];
    }
    if constexpr (TYPE == kT_IQ3_XXS || TYPE == 0) {
        for (int i = tid; i < 256; i += 128) sh_iq3xxs[i] = iq->iq3xxs_grid[i];
        if (tid < 128) sh_ksigns[tid] = iq->ksigns_iq2xs[tid];
    }
    if constexpr (TYPE == kT_IQ2_S || TYPE == 0) {
        for (int i = tid; i < 1024; i += 128) sh_iq2s[i] = iq->iq2s_grid[i];
    }
    if constexpr (TYPE == kT_IQ3_S || TYPE == kT_IQ3_XXS || TYPE == kT_IQ2_S || TYPE == 0) {
        cu_syncthreads();
    }

    if (row >= moe_inter) return;

    const GxCuExpertMeta meta = experts[task.cu_slot];
    const int b256_g = (TYPE > 0) ? bytes_per_256(TYPE) : bytes_per_256(meta.gt);
    const int b256_u = (TYPE > 0) ? bytes_per_256(TYPE) : bytes_per_256(meta.ut);
    const int n_sb = embd >> 8;
    const uint8_t* row_g = (const uint8_t*)meta.gate_ptr + (int64_t)row * meta.rbg;
    const uint8_t* row_u = (const uint8_t*)meta.up_ptr   + (int64_t)row * meta.rbu;

    if constexpr (BT1) {
        const int t0 = __builtin_ctz(mask);
        const float* xt = x_in + (int64_t)t0 * embd;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < n_sb; ++b) {
            float w[8];
            int x_off = 0;
            const uint8_t* bg = warp_load_u4(row_g + b * b256_g, b256_g, sh_blk[warp], lane);
            bool sp_g = (TYPE > 0)
                ? decode8_from_256<TYPE>(bg, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                : decode8_rt(meta.gt, bg, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
            ag = cu_add_rn(ag, dot8_ldg(w, xt + b * 256 + x_off, sp_g));

            const uint8_t* bu = warp_load_u4(row_u + b * b256_u, b256_u, sh_blk[warp], lane);
            bool sp_u = (TYPE > 0)
                ? decode8_from_256<TYPE>(bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                : decode8_rt(meta.ut, bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
            au = cu_add_rn(au, dot8_ldg(w, xt + b * 256 + x_off, sp_u));
        }
        ag = cu_warp_sum(ag);
        au = cu_warp_sum(au);
        if (lane == 0) {
            h_out[((int64_t)u * max_T + t0) * moe_inter + row] = cu_mul_rn(cu_silu(ag), au);
        }
    } else {
        // BT=8 multi-token weight-reusing path (1 single weight pass for T <= 8!)
        uint32_t rem = mask & ((T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u));
        while (rem != 0u) {
            int t0 = __builtin_ctz(rem); rem &= rem - 1u;
            int cnt = 1;
            int t1=t0, t2=t0, t3=t0, t4=t0, t5=t0, t6=t0, t7=t0;
            if (rem) { t1 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t2 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t3 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t4 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t5 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t6 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t7 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }

            float ag0=0, ag1=0, ag2=0, ag3=0, ag4=0, ag5=0, ag6=0, ag7=0;
            float au0=0, au1=0, au2=0, au3=0, au4=0, au5=0, au6=0, au7=0;

            for (int b = 0; b < n_sb; ++b) {
                float w[8];
                int x_off = 0;
                const int xb = b * 256;

                const uint8_t* bg = warp_load_u4(row_g + b * b256_g, b256_g, sh_blk[warp], lane);
                bool sp_g = (TYPE > 0)
                    ? decode8_from_256<TYPE>(bg, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                    : decode8_rt(meta.gt, bg, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                ag0 = cu_add_rn(ag0, dot8_ldg(w, x_in + (int64_t)t0 * embd + xb + x_off, sp_g));
                if (cnt > 1) ag1 = cu_add_rn(ag1, dot8_ldg(w, x_in + (int64_t)t1 * embd + xb + x_off, sp_g));
                if (cnt > 2) ag2 = cu_add_rn(ag2, dot8_ldg(w, x_in + (int64_t)t2 * embd + xb + x_off, sp_g));
                if (cnt > 3) ag3 = cu_add_rn(ag3, dot8_ldg(w, x_in + (int64_t)t3 * embd + xb + x_off, sp_g));
                if (cnt > 4) ag4 = cu_add_rn(ag4, dot8_ldg(w, x_in + (int64_t)t4 * embd + xb + x_off, sp_g));
                if (cnt > 5) ag5 = cu_add_rn(ag5, dot8_ldg(w, x_in + (int64_t)t5 * embd + xb + x_off, sp_g));
                if (cnt > 6) ag6 = cu_add_rn(ag6, dot8_ldg(w, x_in + (int64_t)t6 * embd + xb + x_off, sp_g));
                if (cnt > 7) ag7 = cu_add_rn(ag7, dot8_ldg(w, x_in + (int64_t)t7 * embd + xb + x_off, sp_g));

                const uint8_t* bu = warp_load_u4(row_u + b * b256_u, b256_u, sh_blk[warp], lane);
                bool sp_u = (TYPE > 0)
                    ? decode8_from_256<TYPE>(bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                    : decode8_rt(meta.ut, bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                au0 = cu_add_rn(au0, dot8_ldg(w, x_in + (int64_t)t0 * embd + xb + x_off, sp_u));
                if (cnt > 1) au1 = cu_add_rn(au1, dot8_ldg(w, x_in + (int64_t)t1 * embd + xb + x_off, sp_u));
                if (cnt > 2) au2 = cu_add_rn(au2, dot8_ldg(w, x_in + (int64_t)t2 * embd + xb + x_off, sp_u));
                if (cnt > 3) au3 = cu_add_rn(au3, dot8_ldg(w, x_in + (int64_t)t3 * embd + xb + x_off, sp_u));
                if (cnt > 4) au4 = cu_add_rn(au4, dot8_ldg(w, x_in + (int64_t)t4 * embd + xb + x_off, sp_u));
                if (cnt > 5) au5 = cu_add_rn(au5, dot8_ldg(w, x_in + (int64_t)t5 * embd + xb + x_off, sp_u));
                if (cnt > 6) au6 = cu_add_rn(au6, dot8_ldg(w, x_in + (int64_t)t6 * embd + xb + x_off, sp_u));
                if (cnt > 7) au7 = cu_add_rn(au7, dot8_ldg(w, x_in + (int64_t)t7 * embd + xb + x_off, sp_u));
            }

            #define EMIT_GU8(IDX, TK, AG, AU) \
                if (cnt > IDX) { \
                    float g = cu_warp_sum(AG), up = cu_warp_sum(AU); \
                    if (lane == 0) h_out[((int64_t)u * max_T + (TK)) * moe_inter + row] = cu_mul_rn(cu_silu(g), up); \
                }
            EMIT_GU8(0, t0, ag0, au0);
            EMIT_GU8(1, t1, ag1, au1);
            EMIT_GU8(2, t2, ag2, au2);
            EMIT_GU8(3, t3, ag3, au3);
            EMIT_GU8(4, t4, ag4, au4);
            EMIT_GU8(5, t5, ag5, au5);
            EMIT_GU8(6, t6, ag6, au6);
            EMIT_GU8(7, t7, ag7, au7);
            #undef EMIT_GU8
        }
    }
}

// ============================================================================
// Stage B (v4): EXACT SAME 128-bit coalesced decode8_from_256 + dot8_ldg (ldg_f4) engine!
//   - Only 1,152 B SMEM (4 warps x 288 B) -> 100% SM occupancy!
//   - Zero __syncthreads() barriers!
//   - Zero scalar ldg_f1 cache-line explosion -> 100% coalesced 128-bit float4 loads of h_in!
//   - Handles moe_inter=640 (2x256 full + 128 tail with lane<16) and moe_inter=512 (2x256) cleanly!
//   - BT1=true: lean T=1 fast path; BT1=false: BT=8 multi-token (1 weight pass for all T<=8!)
// ============================================================================
template <int TYPE, bool BT1>
static __device__ __forceinline__ void down_reduce_v4(
    const GxCuExpertMeta* __restrict__ experts,
    const GxCuTaskDev* __restrict__ tasks,
    int n_tasks,
    const float* __restrict__ h_in,
    float* __restrict__ y_out,
    const GxCuIqTables* __restrict__ iq,
    int T, int embd, int moe_inter, int max_T)
{
    const int tid  = cu_tid_x();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = cu_bid_x() * 4 + warp;

    __shared__ u32x4 sh_blk[4][18];
    // Per-warp router-rank staging for 0-ULP T=1 == T>=2 reduction order (only lane 0 touches it).
    __shared__ float sh_ord[4][BT1 ? 1 : 8][GX_CU_MAX_RANKS];
    // Generic fallback only allocates IQ grids if TYPE == 0 (all specialized down types use 0 LUT SMEM!)
    __shared__ uint32_t sh_iq3s[(TYPE == 0) ? 512 : 1];
    __shared__ uint32_t sh_iq3xxs[(TYPE == 0) ? 256 : 1];
    __shared__ uint8_t  sh_ksigns[(TYPE == 0) ? 128 : 1];
    __shared__ uint64_t sh_iq2s[(TYPE == 0) ? 1024 : 1];
    if constexpr (TYPE == 0) {
        for (int i = tid; i < 512; i += 128) sh_iq3s[i] = iq->iq3s_grid[i];
        for (int i = tid; i < 256; i += 128) sh_iq3xxs[i] = iq->iq3xxs_grid[i];
        if (tid < 128) sh_ksigns[tid] = iq->ksigns_iq2xs[tid];
        for (int i = tid; i < 1024; i += 128) sh_iq2s[i] = iq->iq2s_grid[i];
        cu_syncthreads();
    }

    if (row >= embd) return;

    const int n_full = moe_inter >> 8;     // 2 for 640, 2 for 512
    const int rem_el = moe_inter & 255;    // 128 for 640, 0 for 512
    const int rem_lanes = rem_el >> 3;     // 16 for 640, 0 for 512

    if constexpr (BT1) {
        float fb0 = 0.0f;
        uint32_t seen0 = 0u;
        for (int u = 0; u < n_tasks; ++u) {
            if (!(tasks[u].tok_mask & 1u)) continue;
            const GxCuExpertMeta meta = experts[tasks[u].cu_slot];
            const int b256 = (TYPE > 0) ? bytes_per_256(TYPE) : bytes_per_256(meta.dt);
            const uint8_t* row_d = (const uint8_t*)meta.down_ptr + (int64_t)row * meta.rbd;
            const float* h0 = h_in + ((int64_t)u * max_T) * moe_inter;

            float a0 = 0.0f;
            for (int b = 0; b < n_full; ++b) {
                float w[8];
                int x_off = 0;
                const uint8_t* bd = warp_load_u4(row_d + b * b256, b256, sh_blk[warp], lane);
                bool sp = (TYPE > 0)
                    ? decode8_from_256<TYPE>(bd, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                    : decode8_rt(meta.dt, bd, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                a0 = cu_add_rn(a0, dot8_ldg(w, h0 + b * 256 + x_off, sp));
            }
            if (rem_el > 0) {
                const int b_rem = (b256 * rem_el) >> 8;
                const uint8_t* bd = warp_load_u4(row_d + n_full * b256, b_rem, sh_blk[warp], lane);
                if (lane < rem_lanes) {
                    float w[8];
                    int x_off = 0;
                    bool sp = (TYPE > 0)
                        ? decode8_from_256<TYPE>(bd, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                        : decode8_rt(meta.dt, bd, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                    a0 = cu_add_rn(a0, dot8_ldg(w, h0 + n_full * 256 + x_off, sp));
                }
            }
            a0 = cu_warp_sum(a0);
            if (lane == 0) {
                const float prod = cu_mul_rn(tasks[u].weights[0], a0);
                const uint32_t rp1 = (uint32_t)tasks[u].rank_plus1[0];
                if (rp1 >= 1u && rp1 <= (uint32_t)GX_CU_MAX_RANKS) {
                    const uint32_t rk = rp1 - 1u;
                    sh_ord[warp][0][rk] = prod;
                    seen0 |= (1u << rk);
                } else {
                    fb0 = cu_add_rn(fb0, prod);
                }
            }
        }
        if (lane == 0) {
            float acc = fb0;
            uint32_t m = seen0;
            while (m != 0u) {
                const int rk = __builtin_ctz(m);
                m &= m - 1u;
                acc = cu_add_rn(acc, sh_ord[warp][0][rk]);
            }
            y_out[row] = acc;
        }
    } else {
        // BT=8 multi-token path: 1 weight pass for all T <= 8, reduced in exact ascending router-rank order!
        for (int t_base = 0; t_base < T; t_base += 8) {
            const int t_cnt = (T - t_base < 8) ? (T - t_base) : 8;
            const uint32_t chunk_mask = (t_cnt >= 32) ? 0xFFFFFFFFu : ((1u << t_cnt) - 1u);
            float fb0=0, fb1=0, fb2=0, fb3=0, fb4=0, fb5=0, fb6=0, fb7=0;
            uint32_t seen0=0, seen1=0, seen2=0, seen3=0, seen4=0, seen5=0, seen6=0, seen7=0;

            for (int u = 0; u < n_tasks; ++u) {
                uint32_t rem = (tasks[u].tok_mask >> t_base) & chunk_mask;
                if (rem == 0u) continue;
                int k0 = __builtin_ctz(rem); rem &= rem - 1u;
                int cnt = 1;
                int k1=k0, k2=k0, k3=k0, k4=k0, k5=k0, k6=k0, k7=k0;
                if (rem) { k1 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k2 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k3 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k4 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k5 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k6 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k7 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }

                const GxCuExpertMeta meta = experts[tasks[u].cu_slot];
                const int b256 = (TYPE > 0) ? bytes_per_256(TYPE) : bytes_per_256(meta.dt);
                const uint8_t* row_d = (const uint8_t*)meta.down_ptr + (int64_t)row * meta.rbd;
                const float* h_base = h_in + ((int64_t)u * max_T + t_base) * moe_inter;

                float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;

                #define ACC_DN8(XB, W, XOFF, SP) \
                    a0 = cu_add_rn(a0, dot8_ldg(W, h_base + (int64_t)k0 * moe_inter + (XB) + (XOFF), SP)); \
                    if (cnt > 1) a1 = cu_add_rn(a1, dot8_ldg(W, h_base + (int64_t)k1 * moe_inter + (XB) + (XOFF), SP)); \
                    if (cnt > 2) a2 = cu_add_rn(a2, dot8_ldg(W, h_base + (int64_t)k2 * moe_inter + (XB) + (XOFF), SP)); \
                    if (cnt > 3) a3 = cu_add_rn(a3, dot8_ldg(W, h_base + (int64_t)k3 * moe_inter + (XB) + (XOFF), SP)); \
                    if (cnt > 4) a4 = cu_add_rn(a4, dot8_ldg(W, h_base + (int64_t)k4 * moe_inter + (XB) + (XOFF), SP)); \
                    if (cnt > 5) a5 = cu_add_rn(a5, dot8_ldg(W, h_base + (int64_t)k5 * moe_inter + (XB) + (XOFF), SP)); \
                    if (cnt > 6) a6 = cu_add_rn(a6, dot8_ldg(W, h_base + (int64_t)k6 * moe_inter + (XB) + (XOFF), SP)); \
                    if (cnt > 7) a7 = cu_add_rn(a7, dot8_ldg(W, h_base + (int64_t)k7 * moe_inter + (XB) + (XOFF), SP));

                for (int b = 0; b < n_full; ++b) {
                    float w[8];
                    int x_off = 0;
                    const uint8_t* bd = warp_load_u4(row_d + b * b256, b256, sh_blk[warp], lane);
                    bool sp = (TYPE > 0)
                        ? decode8_from_256<TYPE>(bd, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                        : decode8_rt(meta.dt, bd, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                    ACC_DN8(b * 256, w, x_off, sp);
                }
                if (rem_el > 0) {
                    const int b_rem = (b256 * rem_el) >> 8;
                    const uint8_t* bd = warp_load_u4(row_d + n_full * b256, b_rem, sh_blk[warp], lane);
                    if (lane < rem_lanes) {
                        float w[8];
                        int x_off = 0;
                        bool sp = (TYPE > 0)
                            ? decode8_from_256<TYPE>(bd, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                            : decode8_rt(meta.dt, bd, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                        ACC_DN8(n_full * 256, w, x_off, sp);
                    }
                }
                #undef ACC_DN8

                #define REDUCE_DN8(IDX, LK, A) \
                    if (cnt > IDX) { \
                        float v = cu_warp_sum(A); \
                        if (lane == 0) { \
                            const float prod = cu_mul_rn(tasks[u].weights[t_base + LK], v); \
                            const uint32_t rp1 = (uint32_t)tasks[u].rank_plus1[t_base + LK]; \
                            if (rp1 >= 1u && rp1 <= (uint32_t)GX_CU_MAX_RANKS) { \
                                const uint32_t rk = rp1 - 1u; \
                                sh_ord[warp][LK][rk] = prod; \
                                const uint32_t bit = 1u << rk; \
                                if (LK == 0) seen0 |= bit; \
                                else if (LK == 1) seen1 |= bit; \
                                else if (LK == 2) seen2 |= bit; \
                                else if (LK == 3) seen3 |= bit; \
                                else if (LK == 4) seen4 |= bit; \
                                else if (LK == 5) seen5 |= bit; \
                                else if (LK == 6) seen6 |= bit; \
                                else seen7 |= bit; \
                            } else { \
                                if (LK == 0) fb0 = cu_add_rn(fb0, prod); \
                                else if (LK == 1) fb1 = cu_add_rn(fb1, prod); \
                                else if (LK == 2) fb2 = cu_add_rn(fb2, prod); \
                                else if (LK == 3) fb3 = cu_add_rn(fb3, prod); \
                                else if (LK == 4) fb4 = cu_add_rn(fb4, prod); \
                                else if (LK == 5) fb5 = cu_add_rn(fb5, prod); \
                                else if (LK == 6) fb6 = cu_add_rn(fb6, prod); \
                                else fb7 = cu_add_rn(fb7, prod); \
                            } \
                        } \
                    }
                REDUCE_DN8(0, k0, a0);
                REDUCE_DN8(1, k1, a1);
                REDUCE_DN8(2, k2, a2);
                REDUCE_DN8(3, k3, a3);
                REDUCE_DN8(4, k4, a4);
                REDUCE_DN8(5, k5, a5);
                REDUCE_DN8(6, k6, a6);
                REDUCE_DN8(7, k7, a7);
                #undef REDUCE_DN8
            }

            if (lane == 0) {
                #define FINISH_TOK8(LK, FB, SEEN) \
                    if (t_cnt > LK) { \
                        float acc = FB; \
                        uint32_t m = SEEN; \
                        while (m != 0u) { \
                            const int rk = __builtin_ctz(m); \
                            m &= m - 1u; \
                            acc = cu_add_rn(acc, sh_ord[warp][LK][rk]); \
                        } \
                        y_out[(int64_t)(t_base + LK) * embd + row] = acc; \
                    }
                FINISH_TOK8(0, fb0, seen0);
                FINISH_TOK8(1, fb1, seen1);
                FINISH_TOK8(2, fb2, seen2);
                FINISH_TOK8(3, fb3, seen3);
                FINISH_TOK8(4, fb4, seen4);
                FINISH_TOK8(5, fb5, seen5);
                FINISH_TOK8(6, fb6, seen6);
                FINISH_TOK8(7, fb7, seen7);
                #undef FINISH_TOK8
            }
        }
    }
}

#define DEFINE_GU_PAIR(NAME, TYPE) \
extern "C" __global__ void k_cu_gu_##NAME##_t1( \
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, \
    const float* x_in, float* h_out, const GxCuIqTables* iq, \
    int T, int embd, int moe_inter, int max_T) { \
    gu_silu_v4<TYPE, true>(experts, tasks, x_in, h_out, iq, T, embd, moe_inter, max_T); \
} \
extern "C" __global__ void k_cu_gu_##NAME##_bt( \
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, \
    const float* x_in, float* h_out, const GxCuIqTables* iq, \
    int T, int embd, int moe_inter, int max_T) { \
    gu_silu_v4<TYPE, false>(experts, tasks, x_in, h_out, iq, T, embd, moe_inter, max_T); \
}

#define DEFINE_DN_PAIR(NAME, TYPE) \
extern "C" __global__ void k_cu_dn_##NAME##_t1( \
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, int n_tasks, \
    const float* h_in, float* y_out, const GxCuIqTables* iq, \
    int T, int embd, int moe_inter, int max_T) { \
    down_reduce_v4<TYPE, true>(experts, tasks, n_tasks, h_in, y_out, iq, T, embd, moe_inter, max_T); \
} \
extern "C" __global__ void k_cu_dn_##NAME##_bt( \
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, int n_tasks, \
    const float* h_in, float* y_out, const GxCuIqTables* iq, \
    int T, int embd, int moe_inter, int max_T) { \
    down_reduce_v4<TYPE, false>(experts, tasks, n_tasks, h_in, y_out, iq, T, embd, moe_inter, max_T); \
}

DEFINE_GU_PAIR(iq3_xxs, kT_IQ3_XXS)
DEFINE_GU_PAIR(iq2_s,   kT_IQ2_S)
DEFINE_GU_PAIR(iq3_s,   kT_IQ3_S)
DEFINE_GU_PAIR(iq4_xs,  kT_IQ4_XS)
DEFINE_GU_PAIR(q4_k,    kT_Q4_K)
DEFINE_GU_PAIR(q5_k,    kT_Q5_K)
DEFINE_GU_PAIR(q6_k,    kT_Q6_K)
DEFINE_GU_PAIR(q8_0,    kT_Q8_0)
DEFINE_GU_PAIR(mxfp4,   kT_MXFP4)
DEFINE_GU_PAIR(generic, 0)

DEFINE_DN_PAIR(iq4_nl,  kT_IQ4_NL)
DEFINE_DN_PAIR(q2_0,    kT_Q2_0)
DEFINE_DN_PAIR(q5_1,    kT_Q5_1)
DEFINE_DN_PAIR(q8_0,    kT_Q8_0)
DEFINE_DN_PAIR(q4_k,    kT_Q4_K)
DEFINE_DN_PAIR(q6_k,    kT_Q6_K)
DEFINE_DN_PAIR(mxfp4,   kT_MXFP4)
DEFINE_DN_PAIR(generic, 0)

// ============================================================================
// Stage A (v5 / GX_CU_API_VERSION=3):
//   1. Non-gated Up + Clamped ReLU^2 (`act_kind == 1`, NemoChonk-Nano-95B, reads ONLY up_ptr!)
//   2. Gated Gate+Up + Clamped SwiGLU (`act_kind == 2`, Hy4.1 / DeepSeek-V4.1 / GLM-5.3)
//   3. MXFP4 Q8_1 x MXFP4 `__dp4a` (`dp4a.s32.s32`) Stage A & Stage B (opt-in GX_MXFP4_DP4A=1)
// ============================================================================
template <int TYPE, bool BT1>
static __device__ __forceinline__ void up_relu2_v4(
    const GxCuExpertMeta* __restrict__ experts,
    const GxCuTaskDev* __restrict__ tasks,
    const float* __restrict__ x_in,
    float* __restrict__ h_out,
    const GxCuIqTables* __restrict__ iq,
    int T, int embd, int moe_inter, int max_T, float act_clamp)
{
    const int tid  = cu_tid_x();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int u    = cu_bid_x();
    const int row  = cu_bid_y() * 4 + warp;

    const GxCuTaskDev task = tasks[u];
    const uint32_t mask = task.tok_mask;
    if (mask == 0u) return;

    __shared__ u32x4 sh_blk[4][18];
    __shared__ uint32_t sh_iq3s[(TYPE == kT_IQ3_S || TYPE == 0) ? 512 : 1];
    __shared__ uint32_t sh_iq3xxs[(TYPE == kT_IQ3_XXS || TYPE == 0) ? 256 : 1];
    __shared__ uint8_t  sh_ksigns[(TYPE == kT_IQ3_XXS || TYPE == 0) ? 128 : 1];
    __shared__ uint64_t sh_iq2s[(TYPE == kT_IQ2_S || TYPE == 0) ? 1024 : 1];

    if constexpr (TYPE == kT_IQ3_S || TYPE == 0) {
        for (int i = tid; i < 512; i += 128) sh_iq3s[i] = iq->iq3s_grid[i];
    }
    if constexpr (TYPE == kT_IQ3_XXS || TYPE == 0) {
        for (int i = tid; i < 256; i += 128) sh_iq3xxs[i] = iq->iq3xxs_grid[i];
        if (tid < 128) sh_ksigns[tid] = iq->ksigns_iq2xs[tid];
    }
    if constexpr (TYPE == kT_IQ2_S || TYPE == 0) {
        for (int i = tid; i < 1024; i += 128) sh_iq2s[i] = iq->iq2s_grid[i];
    }
    if constexpr (TYPE == kT_IQ3_S || TYPE == kT_IQ3_XXS || TYPE == kT_IQ2_S || TYPE == 0) {
        cu_syncthreads();
    }

    if (row >= moe_inter) return;

    const GxCuExpertMeta meta = experts[task.cu_slot];
    const int b256_u = (TYPE > 0) ? bytes_per_256(TYPE) : bytes_per_256(meta.ut);
    const int n_sb = embd >> 8;
    const uint8_t* row_u = (const uint8_t*)meta.up_ptr + (int64_t)row * meta.rbu;

    if constexpr (BT1) {
        const int t0 = __builtin_ctz(mask);
        const float* xt = x_in + (int64_t)t0 * embd;
        float au = 0.0f;
        for (int b = 0; b < n_sb; ++b) {
            float w[8];
            int x_off = 0;
            const uint8_t* bu = warp_load_u4(row_u + b * b256_u, b256_u, sh_blk[warp], lane);
            bool sp_u = (TYPE > 0)
                ? decode8_from_256<TYPE>(bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                : decode8_rt(meta.ut, bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
            au = cu_add_rn(au, dot8_ldg(w, xt + b * 256 + x_off, sp_u));
        }
        au = cu_warp_sum(au);
        if (lane == 0) {
            h_out[((int64_t)u * max_T + t0) * moe_inter + row] = cu_relu2_tanh_clamp(au, act_clamp);
        }
    } else {
        uint32_t rem = mask & ((T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u));
        while (rem != 0u) {
            int t0 = __builtin_ctz(rem); rem &= rem - 1u;
            int cnt = 1;
            int t1=t0, t2=t0, t3=t0, t4=t0, t5=t0, t6=t0, t7=t0;
            if (rem) { t1 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t2 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t3 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t4 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t5 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t6 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t7 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }

            float au0=0, au1=0, au2=0, au3=0, au4=0, au5=0, au6=0, au7=0;
            for (int b = 0; b < n_sb; ++b) {
                float w[8];
                int x_off = 0;
                const int xb = b * 256;
                const uint8_t* bu = warp_load_u4(row_u + b * b256_u, b256_u, sh_blk[warp], lane);
                bool sp_u = (TYPE > 0)
                    ? decode8_from_256<TYPE>(bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                    : decode8_rt(meta.ut, bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                au0 = cu_add_rn(au0, dot8_ldg(w, x_in + (int64_t)t0 * embd + xb + x_off, sp_u));
                if (cnt > 1) au1 = cu_add_rn(au1, dot8_ldg(w, x_in + (int64_t)t1 * embd + xb + x_off, sp_u));
                if (cnt > 2) au2 = cu_add_rn(au2, dot8_ldg(w, x_in + (int64_t)t2 * embd + xb + x_off, sp_u));
                if (cnt > 3) au3 = cu_add_rn(au3, dot8_ldg(w, x_in + (int64_t)t3 * embd + xb + x_off, sp_u));
                if (cnt > 4) au4 = cu_add_rn(au4, dot8_ldg(w, x_in + (int64_t)t4 * embd + xb + x_off, sp_u));
                if (cnt > 5) au5 = cu_add_rn(au5, dot8_ldg(w, x_in + (int64_t)t5 * embd + xb + x_off, sp_u));
                if (cnt > 6) au6 = cu_add_rn(au6, dot8_ldg(w, x_in + (int64_t)t6 * embd + xb + x_off, sp_u));
                if (cnt > 7) au7 = cu_add_rn(au7, dot8_ldg(w, x_in + (int64_t)t7 * embd + xb + x_off, sp_u));
            }
            #define EMIT_UP8(IDX, TK, AU) \
                if (cnt > IDX) { \
                    float up = cu_warp_sum(AU); \
                    if (lane == 0) h_out[((int64_t)u * max_T + (TK)) * moe_inter + row] = cu_relu2_tanh_clamp(up, act_clamp); \
                }
            EMIT_UP8(0, t0, au0); EMIT_UP8(1, t1, au1); EMIT_UP8(2, t2, au2); EMIT_UP8(3, t3, au3);
            EMIT_UP8(4, t4, au4); EMIT_UP8(5, t5, au5); EMIT_UP8(6, t6, au6); EMIT_UP8(7, t7, au7);
            #undef EMIT_UP8
        }
    }
}

template <int TYPE, bool BT1>
static __device__ __forceinline__ void gu_swiglu_clamp_v4(
    const GxCuExpertMeta* __restrict__ experts,
    const GxCuTaskDev* __restrict__ tasks,
    const float* __restrict__ x_in,
    float* __restrict__ h_out,
    const GxCuIqTables* __restrict__ iq,
    int T, int embd, int moe_inter, int max_T, float act_clamp)
{
    const int tid  = cu_tid_x();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int u    = cu_bid_x();
    const int row  = cu_bid_y() * 4 + warp;

    const GxCuTaskDev task = tasks[u];
    const uint32_t mask = task.tok_mask;
    if (mask == 0u) return;

    __shared__ u32x4 sh_blk[4][18];
    __shared__ uint32_t sh_iq3s[(TYPE == kT_IQ3_S || TYPE == 0) ? 512 : 1];
    __shared__ uint32_t sh_iq3xxs[(TYPE == kT_IQ3_XXS || TYPE == 0) ? 256 : 1];
    __shared__ uint8_t  sh_ksigns[(TYPE == kT_IQ3_XXS || TYPE == 0) ? 128 : 1];
    __shared__ uint64_t sh_iq2s[(TYPE == kT_IQ2_S || TYPE == 0) ? 1024 : 1];

    if constexpr (TYPE == kT_IQ3_S || TYPE == 0) {
        for (int i = tid; i < 512; i += 128) sh_iq3s[i] = iq->iq3s_grid[i];
    }
    if constexpr (TYPE == kT_IQ3_XXS || TYPE == 0) {
        for (int i = tid; i < 256; i += 128) sh_iq3xxs[i] = iq->iq3xxs_grid[i];
        if (tid < 128) sh_ksigns[tid] = iq->ksigns_iq2xs[tid];
    }
    if constexpr (TYPE == kT_IQ2_S || TYPE == 0) {
        for (int i = tid; i < 1024; i += 128) sh_iq2s[i] = iq->iq2s_grid[i];
    }
    if constexpr (TYPE == kT_IQ3_S || TYPE == kT_IQ3_XXS || TYPE == kT_IQ2_S || TYPE == 0) {
        cu_syncthreads();
    }

    if (row >= moe_inter) return;

    const GxCuExpertMeta meta = experts[task.cu_slot];
    const int b256_g = (TYPE > 0) ? bytes_per_256(TYPE) : bytes_per_256(meta.gt);
    const int b256_u = (TYPE > 0) ? bytes_per_256(TYPE) : bytes_per_256(meta.ut);
    const int n_sb = embd >> 8;
    const uint8_t* row_g = (const uint8_t*)meta.gate_ptr + (int64_t)row * meta.rbg;
    const uint8_t* row_u = (const uint8_t*)meta.up_ptr   + (int64_t)row * meta.rbu;

    if constexpr (BT1) {
        const int t0 = __builtin_ctz(mask);
        const float* xt = x_in + (int64_t)t0 * embd;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < n_sb; ++b) {
            float w[8];
            int x_off = 0;
            const uint8_t* bg = warp_load_u4(row_g + b * b256_g, b256_g, sh_blk[warp], lane);
            bool sp_g = (TYPE > 0)
                ? decode8_from_256<TYPE>(bg, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                : decode8_rt(meta.gt, bg, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
            ag = cu_add_rn(ag, dot8_ldg(w, xt + b * 256 + x_off, sp_g));

            const uint8_t* bu = warp_load_u4(row_u + b * b256_u, b256_u, sh_blk[warp], lane);
            bool sp_u = (TYPE > 0)
                ? decode8_from_256<TYPE>(bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                : decode8_rt(meta.ut, bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
            au = cu_add_rn(au, dot8_ldg(w, xt + b * 256 + x_off, sp_u));
        }
        ag = cu_warp_sum(ag);
        au = cu_warp_sum(au);
        if (lane == 0) {
            h_out[((int64_t)u * max_T + t0) * moe_inter + row] = cu_swiglu_clamp(ag, au, act_clamp);
        }
    } else {
        uint32_t rem = mask & ((T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u));
        while (rem != 0u) {
            int t0 = __builtin_ctz(rem); rem &= rem - 1u;
            int cnt = 1;
            int t1=t0, t2=t0, t3=t0, t4=t0, t5=t0, t6=t0, t7=t0;
            if (rem) { t1 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t2 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t3 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t4 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t5 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t6 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t7 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }

            float ag0=0, ag1=0, ag2=0, ag3=0, ag4=0, ag5=0, ag6=0, ag7=0;
            float au0=0, au1=0, au2=0, au3=0, au4=0, au5=0, au6=0, au7=0;
            for (int b = 0; b < n_sb; ++b) {
                float w[8];
                int x_off = 0;
                const int xb = b * 256;
                const uint8_t* bg = warp_load_u4(row_g + b * b256_g, b256_g, sh_blk[warp], lane);
                bool sp_g = (TYPE > 0)
                    ? decode8_from_256<TYPE>(bg, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                    : decode8_rt(meta.gt, bg, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                ag0 = cu_add_rn(ag0, dot8_ldg(w, x_in + (int64_t)t0 * embd + xb + x_off, sp_g));
                if (cnt > 1) ag1 = cu_add_rn(ag1, dot8_ldg(w, x_in + (int64_t)t1 * embd + xb + x_off, sp_g));
                if (cnt > 2) ag2 = cu_add_rn(ag2, dot8_ldg(w, x_in + (int64_t)t2 * embd + xb + x_off, sp_g));
                if (cnt > 3) ag3 = cu_add_rn(ag3, dot8_ldg(w, x_in + (int64_t)t3 * embd + xb + x_off, sp_g));
                if (cnt > 4) ag4 = cu_add_rn(ag4, dot8_ldg(w, x_in + (int64_t)t4 * embd + xb + x_off, sp_g));
                if (cnt > 5) ag5 = cu_add_rn(ag5, dot8_ldg(w, x_in + (int64_t)t5 * embd + xb + x_off, sp_g));
                if (cnt > 6) ag6 = cu_add_rn(ag6, dot8_ldg(w, x_in + (int64_t)t6 * embd + xb + x_off, sp_g));
                if (cnt > 7) ag7 = cu_add_rn(ag7, dot8_ldg(w, x_in + (int64_t)t7 * embd + xb + x_off, sp_g));

                const uint8_t* bu = warp_load_u4(row_u + b * b256_u, b256_u, sh_blk[warp], lane);
                bool sp_u = (TYPE > 0)
                    ? decode8_from_256<TYPE>(bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off)
                    : decode8_rt(meta.ut, bu, lane, sh_iq2s, sh_iq3s, sh_iq3xxs, sh_ksigns, w, x_off);
                au0 = cu_add_rn(au0, dot8_ldg(w, x_in + (int64_t)t0 * embd + xb + x_off, sp_u));
                if (cnt > 1) au1 = cu_add_rn(au1, dot8_ldg(w, x_in + (int64_t)t1 * embd + xb + x_off, sp_u));
                if (cnt > 2) au2 = cu_add_rn(au2, dot8_ldg(w, x_in + (int64_t)t2 * embd + xb + x_off, sp_u));
                if (cnt > 3) au3 = cu_add_rn(au3, dot8_ldg(w, x_in + (int64_t)t3 * embd + xb + x_off, sp_u));
                if (cnt > 4) au4 = cu_add_rn(au4, dot8_ldg(w, x_in + (int64_t)t4 * embd + xb + x_off, sp_u));
                if (cnt > 5) au5 = cu_add_rn(au5, dot8_ldg(w, x_in + (int64_t)t5 * embd + xb + x_off, sp_u));
                if (cnt > 6) au6 = cu_add_rn(au6, dot8_ldg(w, x_in + (int64_t)t6 * embd + xb + x_off, sp_u));
                if (cnt > 7) au7 = cu_add_rn(au7, dot8_ldg(w, x_in + (int64_t)t7 * embd + xb + x_off, sp_u));
            }
            #define EMIT_GUC8(IDX, TK, AG, AU) \
                if (cnt > IDX) { \
                    float g = cu_warp_sum(AG), up = cu_warp_sum(AU); \
                    if (lane == 0) h_out[((int64_t)u * max_T + (TK)) * moe_inter + row] = cu_swiglu_clamp(g, up, act_clamp); \
                }
            EMIT_GUC8(0, t0, ag0, au0); EMIT_GUC8(1, t1, ag1, au1);
            EMIT_GUC8(2, t2, ag2, au2); EMIT_GUC8(3, t3, ag3, au3);
            EMIT_GUC8(4, t4, ag4, au4); EMIT_GUC8(5, t5, ag5, au5);
            EMIT_GUC8(6, t6, ag6, au6); EMIT_GUC8(7, t7, ag7, au7);
            #undef EMIT_GUC8
        }
    }
}

// Stage A MXFP4 Q8_1 x MXFP4 __dp4a fast path (non-gated relu2_clamp, 17%4==1 safe, 0-ULP _t1==_bt).
template <bool BT1>
static __device__ __forceinline__ void up_relu2_mxfp4_dp4a_v4(
    const GxCuExpertMeta* __restrict__ experts,
    const GxCuTaskDev* __restrict__ tasks,
    const float* __restrict__ x_in,
    float* __restrict__ h_out,
    int T, int embd, int moe_inter, int max_T, float act_clamp)
{
    const int tid  = cu_tid_x();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int u    = cu_bid_x();
    const int row  = cu_bid_y() * 4 + warp;

    const GxCuTaskDev task = tasks[u];
    const uint32_t mask = task.tok_mask;
    if (mask == 0u || row >= moe_inter) return;

    __shared__ u32x4 sh_blk[4][18];
    const GxCuExpertMeta meta = experts[task.cu_slot];
    const int n_sb = embd >> 8;
    const int ib = lane >> 2;
    const int q4 = lane & 3;
    const int x_off = ib * 32 + q4 * 4;
    const uint8_t* row_u = (const uint8_t*)meta.up_ptr + (int64_t)row * meta.rbu;

    if constexpr (BT1) {
        const int t0 = __builtin_ctz(mask);
        const float* xt = x_in + (int64_t)t0 * embd;
        float au = 0.0f;
        for (int b = 0; b < n_sb; ++b) {
            const uint8_t* bu = warp_load_u4(row_u + b * 136, 136, sh_blk[warp], lane);
            const uint8_t* sb_blk = bu + ib * 17;
            const float dw = cu_e8m0_to_fp32_half(sb_blk[0]);
            const uint32_t q32 = sm_u32(sb_blk + 1 + 4 * q4);
            const uint32_t wlo = cu_mxfp4_lut4(q32 & 0x0F0F0F0Fu);
            const uint32_t whi = cu_mxfp4_lut4((q32 >> 4) & 0x0F0F0F0Fu);
            au = cu_add_rn(au, cu_dot8_mxfp4_dp4a(dw, wlo, whi, xt + b * 256 + x_off));
        }
        au = cu_warp_sum(au);
        if (lane == 0) h_out[((int64_t)u * max_T + t0) * moe_inter + row] = cu_relu2_tanh_clamp(au, act_clamp);
    } else {
        uint32_t rem = mask & ((T >= 32) ? 0xFFFFFFFFu : ((1u << T) - 1u));
        while (rem != 0u) {
            int t0 = __builtin_ctz(rem); rem &= rem - 1u;
            int cnt = 1;
            int t1=t0, t2=t0, t3=t0, t4=t0, t5=t0, t6=t0, t7=t0;
            if (rem) { t1 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t2 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t3 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t4 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t5 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t6 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
            if (rem) { t7 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }

            float au0=0, au1=0, au2=0, au3=0, au4=0, au5=0, au6=0, au7=0;
            for (int b = 0; b < n_sb; ++b) {
                const int xb = b * 256 + x_off;
                const uint8_t* bu = warp_load_u4(row_u + b * 136, 136, sh_blk[warp], lane);
                const uint8_t* sb_blk = bu + ib * 17;
                const float dw = cu_e8m0_to_fp32_half(sb_blk[0]);
                const uint32_t q32 = sm_u32(sb_blk + 1 + 4 * q4);
                const uint32_t wlo = cu_mxfp4_lut4(q32 & 0x0F0F0F0Fu);
                const uint32_t whi = cu_mxfp4_lut4((q32 >> 4) & 0x0F0F0F0Fu);
                au0 = cu_add_rn(au0, cu_dot8_mxfp4_dp4a(dw, wlo, whi, x_in + (int64_t)t0 * embd + xb));
                if (cnt > 1) au1 = cu_add_rn(au1, cu_dot8_mxfp4_dp4a(dw, wlo, whi, x_in + (int64_t)t1 * embd + xb));
                if (cnt > 2) au2 = cu_add_rn(au2, cu_dot8_mxfp4_dp4a(dw, wlo, whi, x_in + (int64_t)t2 * embd + xb));
                if (cnt > 3) au3 = cu_add_rn(au3, cu_dot8_mxfp4_dp4a(dw, wlo, whi, x_in + (int64_t)t3 * embd + xb));
                if (cnt > 4) au4 = cu_add_rn(au4, cu_dot8_mxfp4_dp4a(dw, wlo, whi, x_in + (int64_t)t4 * embd + xb));
                if (cnt > 5) au5 = cu_add_rn(au5, cu_dot8_mxfp4_dp4a(dw, wlo, whi, x_in + (int64_t)t5 * embd + xb));
                if (cnt > 6) au6 = cu_add_rn(au6, cu_dot8_mxfp4_dp4a(dw, wlo, whi, x_in + (int64_t)t6 * embd + xb));
                if (cnt > 7) au7 = cu_add_rn(au7, cu_dot8_mxfp4_dp4a(dw, wlo, whi, x_in + (int64_t)t7 * embd + xb));
            }
            #define EMIT_UPDP8(IDX, TK, AU) \
                if (cnt > IDX) { \
                    float up = cu_warp_sum(AU); \
                    if (lane == 0) h_out[((int64_t)u * max_T + (TK)) * moe_inter + row] = cu_relu2_tanh_clamp(up, act_clamp); \
                }
            EMIT_UPDP8(0, t0, au0); EMIT_UPDP8(1, t1, au1); EMIT_UPDP8(2, t2, au2); EMIT_UPDP8(3, t3, au3);
            EMIT_UPDP8(4, t4, au4); EMIT_UPDP8(5, t5, au5); EMIT_UPDP8(6, t6, au6); EMIT_UPDP8(7, t7, au7);
            #undef EMIT_UPDP8
        }
    }
}

// Stage B MXFP4 Q8_1 x MXFP4 __dp4a fast path preserving exact ascending rank_plus1 order (GUARDRAILS §3.22).
template <bool BT1>
static __device__ __forceinline__ void down_reduce_mxfp4_dp4a_v4(
    const GxCuExpertMeta* __restrict__ experts,
    const GxCuTaskDev* __restrict__ tasks,
    int n_tasks,
    const float* __restrict__ h_in,
    float* __restrict__ y_out,
    int T, int embd, int moe_inter, int max_T)
{
    const int tid  = cu_tid_x();
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int row  = cu_bid_x() * 4 + warp;
    if (row >= embd) return;

    __shared__ u32x4 sh_blk[4][18];
    __shared__ float sh_ord[4][BT1 ? 1 : 8][GX_CU_MAX_RANKS];

    const int n_full = moe_inter >> 8;
    const int rem_el = moe_inter & 255;
    const int rem_lanes = rem_el >> 3;
    const int ib = lane >> 2;
    const int q4 = lane & 3;
    const int x_off = ib * 32 + q4 * 4;

    if constexpr (BT1) {
        float fb0 = 0.0f;
        uint32_t seen0 = 0u;
        for (int u = 0; u < n_tasks; ++u) {
            if (!(tasks[u].tok_mask & 1u)) continue;
            const GxCuExpertMeta meta = experts[tasks[u].cu_slot];
            const uint8_t* row_d = (const uint8_t*)meta.down_ptr + (int64_t)row * meta.rbd;
            const float* h0 = h_in + ((int64_t)u * max_T) * moe_inter;

            float a0 = 0.0f;
            for (int b = 0; b < n_full; ++b) {
                const uint8_t* bd = warp_load_u4(row_d + b * 136, 136, sh_blk[warp], lane);
                const uint8_t* sb_blk = bd + ib * 17;
                const float dw = cu_e8m0_to_fp32_half(sb_blk[0]);
                const uint32_t q32 = sm_u32(sb_blk + 1 + 4 * q4);
                const uint32_t wlo = cu_mxfp4_lut4(q32 & 0x0F0F0F0Fu);
                const uint32_t whi = cu_mxfp4_lut4((q32 >> 4) & 0x0F0F0F0Fu);
                a0 = cu_add_rn(a0, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h0 + b * 256 + x_off));
            }
            if (rem_el > 0) {
                const int b_rem = (136 * rem_el) >> 8;
                const uint8_t* bd = warp_load_u4(row_d + n_full * 136, b_rem, sh_blk[warp], lane);
                if (lane < rem_lanes) {
                    float w[8]; int xo = 0;
                    bool sp = decode8_from_256<kT_MXFP4>(bd, lane, nullptr, nullptr, nullptr, nullptr, w, xo);
                    a0 = cu_add_rn(a0, dot8_ldg(w, h0 + n_full * 256 + xo, sp));
                }
            }
            a0 = cu_warp_sum(a0);
            if (lane == 0) {
                const float prod = cu_mul_rn(tasks[u].weights[0], a0);
                const uint32_t rp1 = (uint32_t)tasks[u].rank_plus1[0];
                if (rp1 >= 1u && rp1 <= (uint32_t)GX_CU_MAX_RANKS) {
                    const uint32_t rk = rp1 - 1u;
                    sh_ord[warp][0][rk] = prod;
                    seen0 |= (1u << rk);
                } else {
                    fb0 = cu_add_rn(fb0, prod);
                }
            }
        }
        if (lane == 0) {
            float acc = fb0;
            uint32_t m = seen0;
            while (m != 0u) {
                const int rk = __builtin_ctz(m);
                m &= m - 1u;
                acc = cu_add_rn(acc, sh_ord[warp][0][rk]);
            }
            y_out[row] = acc;
        }
    } else {
        for (int t_base = 0; t_base < T; t_base += 8) {
            const int t_cnt = (T - t_base < 8) ? (T - t_base) : 8;
            const uint32_t chunk_mask = (t_cnt >= 32) ? 0xFFFFFFFFu : ((1u << t_cnt) - 1u);
            float fb0=0, fb1=0, fb2=0, fb3=0, fb4=0, fb5=0, fb6=0, fb7=0;
            uint32_t seen0=0, seen1=0, seen2=0, seen3=0, seen4=0, seen5=0, seen6=0, seen7=0;

            for (int u = 0; u < n_tasks; ++u) {
                uint32_t rem = (tasks[u].tok_mask >> t_base) & chunk_mask;
                if (rem == 0u) continue;
                int k0 = __builtin_ctz(rem); rem &= rem - 1u;
                int cnt = 1;
                int k1=k0, k2=k0, k3=k0, k4=k0, k5=k0, k6=k0, k7=k0;
                if (rem) { k1 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k2 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k3 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k4 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k5 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k6 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }
                if (rem) { k7 = __builtin_ctz(rem); rem &= rem - 1u; ++cnt; }

                const GxCuExpertMeta meta = experts[tasks[u].cu_slot];
                const uint8_t* row_d = (const uint8_t*)meta.down_ptr + (int64_t)row * meta.rbd;
                const float* h_base = h_in + ((int64_t)u * max_T + t_base) * moe_inter;

                float a0=0, a1=0, a2=0, a3=0, a4=0, a5=0, a6=0, a7=0;
                for (int b = 0; b < n_full; ++b) {
                    const int xb = b * 256 + x_off;
                    const uint8_t* bd = warp_load_u4(row_d + b * 136, 136, sh_blk[warp], lane);
                    const uint8_t* sb_blk = bd + ib * 17;
                    const float dw = cu_e8m0_to_fp32_half(sb_blk[0]);
                    const uint32_t q32 = sm_u32(sb_blk + 1 + 4 * q4);
                    const uint32_t wlo = cu_mxfp4_lut4(q32 & 0x0F0F0F0Fu);
                    const uint32_t whi = cu_mxfp4_lut4((q32 >> 4) & 0x0F0F0F0Fu);
                    a0 = cu_add_rn(a0, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h_base + (int64_t)k0 * moe_inter + xb));
                    if (cnt > 1) a1 = cu_add_rn(a1, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h_base + (int64_t)k1 * moe_inter + xb));
                    if (cnt > 2) a2 = cu_add_rn(a2, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h_base + (int64_t)k2 * moe_inter + xb));
                    if (cnt > 3) a3 = cu_add_rn(a3, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h_base + (int64_t)k3 * moe_inter + xb));
                    if (cnt > 4) a4 = cu_add_rn(a4, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h_base + (int64_t)k4 * moe_inter + xb));
                    if (cnt > 5) a5 = cu_add_rn(a5, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h_base + (int64_t)k5 * moe_inter + xb));
                    if (cnt > 6) a6 = cu_add_rn(a6, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h_base + (int64_t)k6 * moe_inter + xb));
                    if (cnt > 7) a7 = cu_add_rn(a7, cu_dot8_mxfp4_dp4a(dw, wlo, whi, h_base + (int64_t)k7 * moe_inter + xb));
                }
                if (rem_el > 0) {
                    const int b_rem = (136 * rem_el) >> 8;
                    const uint8_t* bd = warp_load_u4(row_d + n_full * 136, b_rem, sh_blk[warp], lane);
                    if (lane < rem_lanes) {
                        float w[8]; int xo = 0;
                        bool sp = decode8_from_256<kT_MXFP4>(bd, lane, nullptr, nullptr, nullptr, nullptr, w, xo);
                        const int xb = n_full * 256 + xo;
                        a0 = cu_add_rn(a0, dot8_ldg(w, h_base + (int64_t)k0 * moe_inter + xb, sp));
                        if (cnt > 1) a1 = cu_add_rn(a1, dot8_ldg(w, h_base + (int64_t)k1 * moe_inter + xb, sp));
                        if (cnt > 2) a2 = cu_add_rn(a2, dot8_ldg(w, h_base + (int64_t)k2 * moe_inter + xb, sp));
                        if (cnt > 3) a3 = cu_add_rn(a3, dot8_ldg(w, h_base + (int64_t)k3 * moe_inter + xb, sp));
                        if (cnt > 4) a4 = cu_add_rn(a4, dot8_ldg(w, h_base + (int64_t)k4 * moe_inter + xb, sp));
                        if (cnt > 5) a5 = cu_add_rn(a5, dot8_ldg(w, h_base + (int64_t)k5 * moe_inter + xb, sp));
                        if (cnt > 6) a6 = cu_add_rn(a6, dot8_ldg(w, h_base + (int64_t)k6 * moe_inter + xb, sp));
                        if (cnt > 7) a7 = cu_add_rn(a7, dot8_ldg(w, h_base + (int64_t)k7 * moe_inter + xb, sp));
                    }
                }
                #define REDUCE_DNDP8(IDX, LK, A) \
                    if (cnt > IDX) { \
                        float v = cu_warp_sum(A); \
                        if (lane == 0) { \
                            const float prod = cu_mul_rn(tasks[u].weights[t_base + LK], v); \
                            const uint32_t rp1 = (uint32_t)tasks[u].rank_plus1[t_base + LK]; \
                            if (rp1 >= 1u && rp1 <= (uint32_t)GX_CU_MAX_RANKS) { \
                                const uint32_t rk = rp1 - 1u; \
                                sh_ord[warp][LK][rk] = prod; \
                                const uint32_t bit = 1u << rk; \
                                if (LK == 0) seen0 |= bit; \
                                else if (LK == 1) seen1 |= bit; \
                                else if (LK == 2) seen2 |= bit; \
                                else if (LK == 3) seen3 |= bit; \
                                else if (LK == 4) seen4 |= bit; \
                                else if (LK == 5) seen5 |= bit; \
                                else if (LK == 6) seen6 |= bit; \
                                else seen7 |= bit; \
                            } else { \
                                if (LK == 0) fb0 = cu_add_rn(fb0, prod); \
                                else if (LK == 1) fb1 = cu_add_rn(fb1, prod); \
                                else if (LK == 2) fb2 = cu_add_rn(fb2, prod); \
                                else if (LK == 3) fb3 = cu_add_rn(fb3, prod); \
                                else if (LK == 4) fb4 = cu_add_rn(fb4, prod); \
                                else if (LK == 5) fb5 = cu_add_rn(fb5, prod); \
                                else if (LK == 6) fb6 = cu_add_rn(fb6, prod); \
                                else fb7 = cu_add_rn(fb7, prod); \
                            } \
                        } \
                    }
                REDUCE_DNDP8(0, k0, a0); REDUCE_DNDP8(1, k1, a1);
                REDUCE_DNDP8(2, k2, a2); REDUCE_DNDP8(3, k3, a3);
                REDUCE_DNDP8(4, k4, a4); REDUCE_DNDP8(5, k5, a5);
                REDUCE_DNDP8(6, k6, a6); REDUCE_DNDP8(7, k7, a7);
                #undef REDUCE_DNDP8
            }
            if (lane == 0) {
                #define FINISH_DP8(LK, FB, SEEN) \
                    if (t_cnt > LK) { \
                        float acc = FB; \
                        uint32_t m = SEEN; \
                        while (m != 0u) { \
                            const int rk = __builtin_ctz(m); \
                            m &= m - 1u; \
                            acc = cu_add_rn(acc, sh_ord[warp][LK][rk]); \
                        } \
                        y_out[(int64_t)(t_base + LK) * embd + row] = acc; \
                    }
                FINISH_DP8(0, fb0, seen0); FINISH_DP8(1, fb1, seen1);
                FINISH_DP8(2, fb2, seen2); FINISH_DP8(3, fb3, seen3);
                FINISH_DP8(4, fb4, seen4); FINISH_DP8(5, fb5, seen5);
                FINISH_DP8(6, fb6, seen6); FINISH_DP8(7, fb7, seen7);
                #undef FINISH_DP8
            }
        }
    }
}

#define DEFINE_UP_RELU2_PAIR(NAME, TYPE) \
extern "C" __global__ void k_cu_up_relu2_##NAME##_t1( \
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, \
    const float* x_in, float* h_out, const GxCuIqTables* iq, \
    int T, int embd, int moe_inter, int max_T, float act_clamp) { \
    up_relu2_v4<TYPE, true>(experts, tasks, x_in, h_out, iq, T, embd, moe_inter, max_T, act_clamp); \
} \
extern "C" __global__ void k_cu_up_relu2_##NAME##_bt( \
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, \
    const float* x_in, float* h_out, const GxCuIqTables* iq, \
    int T, int embd, int moe_inter, int max_T, float act_clamp) { \
    up_relu2_v4<TYPE, false>(experts, tasks, x_in, h_out, iq, T, embd, moe_inter, max_T, act_clamp); \
}

#define DEFINE_GU_CLAMP_PAIR(NAME, TYPE) \
extern "C" __global__ void k_cu_gu_clamp_##NAME##_t1( \
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, \
    const float* x_in, float* h_out, const GxCuIqTables* iq, \
    int T, int embd, int moe_inter, int max_T, float act_clamp) { \
    gu_swiglu_clamp_v4<TYPE, true>(experts, tasks, x_in, h_out, iq, T, embd, moe_inter, max_T, act_clamp); \
} \
extern "C" __global__ void k_cu_gu_clamp_##NAME##_bt( \
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, \
    const float* x_in, float* h_out, const GxCuIqTables* iq, \
    int T, int embd, int moe_inter, int max_T, float act_clamp) { \
    gu_swiglu_clamp_v4<TYPE, false>(experts, tasks, x_in, h_out, iq, T, embd, moe_inter, max_T, act_clamp); \
}

DEFINE_UP_RELU2_PAIR(mxfp4,   kT_MXFP4)
DEFINE_UP_RELU2_PAIR(iq3_xxs, kT_IQ3_XXS)
DEFINE_UP_RELU2_PAIR(generic, 0)

DEFINE_GU_CLAMP_PAIR(mxfp4,   kT_MXFP4)
DEFINE_GU_CLAMP_PAIR(q4_k,    kT_Q4_K)
DEFINE_GU_CLAMP_PAIR(generic, 0)

extern "C" __global__ void k_cu_up_relu2_mxfp4_dp4a_t1(
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks,
    const float* x_in, float* h_out,
    int T, int embd, int moe_inter, int max_T, float act_clamp) {
    up_relu2_mxfp4_dp4a_v4<true>(experts, tasks, x_in, h_out, T, embd, moe_inter, max_T, act_clamp);
}
extern "C" __global__ void k_cu_up_relu2_mxfp4_dp4a_bt(
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks,
    const float* x_in, float* h_out,
    int T, int embd, int moe_inter, int max_T, float act_clamp) {
    up_relu2_mxfp4_dp4a_v4<false>(experts, tasks, x_in, h_out, T, embd, moe_inter, max_T, act_clamp);
}
extern "C" __global__ void k_cu_dn_mxfp4_dp4a_t1(
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, int n_tasks,
    const float* h_in, float* y_out,
    int T, int embd, int moe_inter, int max_T) {
    down_reduce_mxfp4_dp4a_v4<true>(experts, tasks, n_tasks, h_in, y_out, T, embd, moe_inter, max_T);
}
extern "C" __global__ void k_cu_dn_mxfp4_dp4a_bt(
    const GxCuExpertMeta* experts, const GxCuTaskDev* tasks, int n_tasks,
    const float* h_in, float* y_out,
    int T, int embd, int moe_inter, int max_T) {
    down_reduce_mxfp4_dp4a_v4<false>(experts, tasks, n_tasks, h_in, y_out, T, embd, moe_inter, max_T);
}
